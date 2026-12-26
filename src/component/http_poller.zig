//! The connections of `wamr serve` that wait for their next request.
//!
//! A worker serves one request of a connection and gives the connection back
//! here. In between, a connection costs a buffer and a place in a `poll` set,
//! not a worker: a client that is idle, slow, or sends half a request holds
//! only its own connection. One thread polls the listener and every waiting
//! connection, accepts, reads request heads without blocking, and queues a
//! connection whose head is complete. It also ends connections as
//! `http_close` does, without blocking: it shuts down the sending side and
//! drops what the client still sends, within the same limits.
//!
//! The standard library has no `poll` for its sockets on Windows. There a
//! thread per connection, up to the connection limit, reads the heads instead
//! (`Mode.threads`). Its reads end after `idle_ms` without a byte, except on
//! Windows; a whole head has no time limit in this mode.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("../platform/platform.zig");
const parking_lot = @import("../platform/parking_lot.zig");
const http_close = @import("http_close.zig");
const streams = @import("../wasi/preview2/streams.zig");
const net_io = @import("../wasi/net_io.zig");
const Waker = @import("waker.zig").Waker;
const RunQueue = @import("run_queue.zig").RunQueue;

const posix = std.posix;
const is_windows = builtin.os.tag == .windows;
const PollFd = if (is_windows) void else posix.pollfd;

pub const Mode = enum {
    /// One thread polls every waiting connection.
    poll,
    /// A thread per connection reads its request heads.
    threads,
};

pub const Options = struct {
    pub const default_mode: Mode = if (is_windows) .threads else .poll;

    mode: Mode = default_mode,
    max_connections: usize = 1000,
    /// A longer head goes to a worker, which refuses it.
    max_head_bytes: usize = 64 * 1024,
    /// All half-read heads together. Above it the oldest one loses its
    /// connection; with `Mode.threads` the one whose bytes went above it.
    max_pending_head_bytes: usize = 16 * 1024 * 1024,
    /// Without a new byte from the client: an idle connection ends, a half head gets 408.
    idle_ms: u32 = 5000,
    /// For a whole head from its first byte, however slowly it comes.
    head_ms: u32 = 30_000,
    /// TLS: only the worker can read the records, so a connection goes to it
    /// when it is readable and stays to its end.
    whole_connections: bool = false,
    close: http_close.Limits = .{},
    /// Readable when the server is to stop. Only `Mode.poll` watches it;
    /// Windows has no SIGINT/SIGTERM handling of the server.
    stop_fd: ?posix.fd_t = null,
};

/// How a worker gives a connection back.
pub const End = enum {
    /// It may carry another request.
    keep,
    /// Close it; bytes of the client that wait are drained first.
    close,
    /// Close it; the request was not read to its end, so drain first.
    close_unread,
};

pub const Conn = struct {
    stream: std.Io.net.Stream,
    /// Bytes from the client that no request has taken: `buf.items[pos..]`.
    buf: std.ArrayListUnmanaged(u8) = .empty,
    pos: usize = 0,
    /// Requests that workers served on it.
    requests: u32 = 0,

    // Owned by the thread that waits for the next head.
    state: State = .waiting,
    last_ms: u64 = 0,
    head_ms: ?u64 = null,
    /// How much of `pending()` is known to hold no end of the head.
    scanned: usize = 0,
    drain_left: usize = 0,
    drain_until_ms: u64 = 0,

    /// How the last worker gave it back.
    end: End = .keep,
    /// The next connection that workers gave back (`Mode.poll`).
    returned_next: ?*Conn = null,

    // `Mode.threads`.
    turns: std.atomic.Value(u32) = .init(0),
    /// Its thread reads a head.
    reading: std.atomic.Value(bool) = .init(false),

    const State = enum { waiting, queued, draining };

    pub fn pending(self: *const Conn) []const u8 {
        return self.buf.items[self.pos..];
    }

    fn headComplete(self: *Conn) bool {
        const bytes = self.pending();
        const from = self.scanned -| 3;
        self.scanned = bytes.len;
        return std.mem.indexOfPos(u8, bytes, from, "\r\n\r\n") != null;
    }

    /// A waiting connection with nothing pending keeps no large buffer: the
    /// limit for half heads does not count the capacity of idle ones.
    fn releaseIdleBuffer(self: *Conn, allocator: std.mem.Allocator) void {
        if (self.pending().len == 0 and self.buf.capacity > 8 * 1024) self.buf.clearAndFree(allocator);
    }

    /// Drop the bytes that requests took.
    fn compact(self: *Conn) void {
        const left = self.buf.items.len - self.pos;
        std.mem.copyForwards(u8, self.buf.items[0..left], self.buf.items[self.pos..]);
        self.buf.shrinkRetainingCapacity(left);
        self.pos = 0;
        self.scanned = 0;
    }
};

const read_chunk = 4096;
const io = std.Io.Threaded.global_single_threaded.io();

fn nowMs() u64 {
    return platform.timeGetBootUs() / std.time.us_per_ms;
}

pub const Poller = struct {
    allocator: std.mem.Allocator,
    server: *std.Io.net.Server,
    options: Options,
    queue: RunQueue(*Conn) = .{},
    /// Open connections, wherever they are.
    live: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    mutex: platform.Mutex = .init,
    /// Connections that workers gave back, for the poll thread: a list through
    /// `Conn.returned_next`, so that `finish` allocates nothing.
    returned_head: ?*Conn = null,
    returned_tail: ?*Conn = null,
    /// The poll thread has ended; `finish` closes connections itself.
    ended: bool = false,
    waker: ?Waker = null,

    // The poll thread's.
    conns: std.ArrayListUnmanaged(*Conn) = .empty,
    kept: std.ArrayListUnmanaged(*Conn) = .empty,
    fds: std.ArrayListUnmanaged(PollFd) = .empty,
    pending_head_bytes: usize = 0,
    /// Out of descriptors or memory: no `accept` before this.
    accept_paused_until_ms: u64 = 0,

    // `Mode.threads`: connections with a thread, and the threads that still run.
    threaded: std.ArrayListUnmanaged(*Conn) = .empty,
    running: std.atomic.Value(u32) = .init(0),
    /// The heads that the threads read, together.
    threaded_head_bytes: std.atomic.Value(usize) = .init(0),
    parking: parking_lot.ParkingLot = .init(),

    pub fn init(allocator: std.mem.Allocator, server: *std.Io.net.Server, options: Options) Poller {
        return .{ .allocator = allocator, .server = server, .options = options };
    }

    /// Start accepting. The poller must not move from here on.
    pub fn start(self: *Poller) !void {
        switch (self.options.mode) {
            .poll => {
                if (comptime is_windows) return error.Unsupported;
                self.waker = try Waker.init();
                errdefer self.waker.?.deinit();
                try setNonBlocking(self.server.socket.handle, true);
                self.thread = try std.Thread.spawn(.{}, pollMain, .{self});
            },
            .threads => self.thread = try std.Thread.spawn(.{}, acceptMain, .{self}),
        }
    }

    /// The next connection with a request, or null once the poller stopped and none waits.
    pub fn next(self: *Poller) ?*Conn {
        return self.queue.pop();
    }

    /// A worker gives `conn` back after a request. `conn.buf` stays the
    /// poller's: the standard allocator keeps a freed block for the thread
    /// that frees it, so blocks that one thread takes and another frees pile up.
    pub fn finish(self: *Poller, conn: *Conn, end: End) void {
        conn.end = if (end == .close and conn.pending().len != 0) .close_unread else end;
        switch (self.options.mode) {
            .threads => {
                _ = conn.turns.fetchAdd(1, .release);
                _ = self.parking.notify(&conn.turns.raw, 1) catch {};
            },
            .poll => {
                self.mutex.lock();
                if (!self.ended) {
                    conn.returned_next = null;
                    if (self.returned_tail) |tail| tail.returned_next = conn else self.returned_head = conn;
                    self.returned_tail = conn;
                    self.mutex.unlock();
                    self.waker.?.signal();
                    return;
                }
                self.mutex.unlock();
                self.closeBlocking(conn, conn.end != .keep);
            },
        }
    }

    /// Stop accepting and reading heads; connections that already have a
    /// request are still handed out by `next`. Joins the threads of the poller.
    /// With `Mode.threads` a thread that waits in a read is woken by shutting
    /// down the receiving side; on Windows that does not wake it, so there
    /// `deinit` waits until its client sends or closes.
    pub fn stop(self: *Poller) void {
        if (self.stopping.swap(true, .acq_rel)) return;
        switch (self.options.mode) {
            .poll => if (self.waker) |w| w.signal(),
            .threads => {
                // A connection of its own wakes the blocking `accept`.
                if (loopback(self.server.socket.address).connect(io, .{ .mode = .stream })) |s| s.close(io) else |_| {}
                self.mutex.lock();
                for (self.threaded.items) |conn| {
                    if (conn.reading.load(.acquire)) conn.stream.shutdown(io, .recv) catch {};
                }
                self.mutex.unlock();
            },
        }
        if (self.thread) |t| t.join();
        self.thread = null;
    }

    /// After `stop`, and after the last `finish`.
    pub fn deinit(self: *Poller) void {
        std.debug.assert(self.stopping.load(.acquire));
        while (self.queue.tryPop()) |conn| self.finish(conn, .close);
        self.waitThreads();
        self.queue.deinit(self.allocator);
        self.conns.deinit(self.allocator);
        self.kept.deinit(self.allocator);
        self.fds.deinit(self.allocator);
        self.threaded.deinit(self.allocator);
        self.parking.deinit();
        if (self.waker) |*w| w.deinit();
        self.* = undefined;
    }

    fn newConn(self: *Poller, stream: std.Io.net.Stream) ?*Conn {
        setNoDelay(stream.socket.handle);
        const conn = self.allocator.create(Conn) catch {
            stream.close(io);
            return null;
        };
        conn.* = .{ .stream = stream, .last_ms = nowMs() };
        _ = self.live.fetchAdd(1, .acq_rel);
        return conn;
    }

    fn destroy(self: *Poller, conn: *Conn) void {
        conn.stream.close(io);
        conn.buf.deinit(self.allocator);
        self.allocator.destroy(conn);
        _ = self.live.fetchSub(1, .acq_rel);
        if (self.options.mode == .threads) _ = self.parking.notify(&self.live.raw, 1) catch {};
    }

    /// Close where nothing waits for the poll thread.
    fn closeBlocking(self: *Poller, conn: *Conn, unread: bool) void {
        http_close.close(io, conn.stream, unread or conn.pending().len != 0, self.options.close);
        conn.buf.deinit(self.allocator);
        self.allocator.destroy(conn);
        _ = self.live.fetchSub(1, .acq_rel);
        if (self.options.mode == .threads) _ = self.parking.notify(&self.live.raw, 1) catch {};
    }

    // ── Mode.poll ──────────────────────────────────────────────────────

    fn pollMain(self: *Poller) void {
        while (!self.stopping.load(.acquire)) {
            const now = nowMs();
            self.takeReturned(now);
            self.limitHeads();
            var timeout = self.expire(now);
            if (self.accept_paused_until_ms > now) {
                const pause: i32 = @intCast(self.accept_paused_until_ms - now);
                timeout = if (timeout < 0) pause else @min(timeout, pause);
            }
            self.pollOnce(timeout) catch platform.usleep(1000);
        }
        self.mutex.lock();
        self.ended = true;
        var item = self.takeReturnedList();
        self.mutex.unlock();
        while (item) |conn| {
            item = conn.returned_next;
            self.closeBlocking(conn, conn.end != .keep);
        }
        for (self.conns.items) |conn| self.destroy(conn);
        self.conns.clearRetainingCapacity();
        self.pending_head_bytes = 0;
        self.queue.close();
    }

    fn pollOnce(self: *Poller, timeout_ms: i32) !void {
        const base = 3;
        try self.fds.resize(self.allocator, base + self.conns.items.len);
        try self.kept.ensureTotalCapacity(self.allocator, self.conns.items.len + 64);
        const fds = self.fds.items;
        const accepting = self.live.load(.acquire) < self.options.max_connections and nowMs() >= self.accept_paused_until_ms;
        fds[0] = .{ .fd = self.waker.?.read_fd, .events = posix.POLL.IN, .revents = 0 };
        fds[1] = .{ .fd = self.options.stop_fd orelse -1, .events = posix.POLL.IN, .revents = 0 };
        fds[2] = .{ .fd = if (accepting) self.server.socket.handle else -1, .events = posix.POLL.IN, .revents = 0 };
        for (self.conns.items, fds[base..]) |conn, *fd| fd.* = .{ .fd = conn.stream.socket.handle, .events = posix.POLL.IN, .revents = 0 };

        if (try posix.poll(fds, timeout_ms) == 0) return;
        if (fds[0].revents != 0) {
            var sink: [256]u8 = undefined;
            _ = posix.read(fds[0].fd, &sink) catch {};
        }
        if (fds[1].revents != 0) self.stopping.store(true, .release);
        const now = nowMs();
        self.kept.clearRetainingCapacity();
        for (self.conns.items, fds[base..]) |conn, fd| {
            if (fd.revents == 0 or self.onReadable(conn, now)) self.kept.appendAssumeCapacity(conn);
        }
        std.mem.swap(std.ArrayListUnmanaged(*Conn), &self.conns, &self.kept);
        self.limitHeads();
        if (fds[2].revents != 0) self.acceptSome(now);
    }

    fn acceptSome(self: *Poller, now: u64) void {
        for (0..64) |_| {
            if (self.live.load(.acquire) >= self.options.max_connections) return;
            self.conns.ensureUnusedCapacity(self.allocator, 1) catch return;
            // `std.Io.net.Server.accept` takes a non-blocking listener for a bug.
            const fd = acceptNonBlocking(self.server.socket.handle) catch |err| switch (err) {
                error.WouldBlock => return,
                error.Exhausted => {
                    self.accept_paused_until_ms = now + 100;
                    return;
                },
                error.Failed => continue,
            };
            const stream: std.Io.net.Stream = .{ .socket = .{ .handle = fd, .address = self.server.socket.address } };
            // Elsewhere a connection inherits the listener's O_NONBLOCK.
            if (comptime builtin.os.tag != .linux) setNonBlocking(fd, false) catch {
                stream.close(io);
                continue;
            };
            const conn = self.newConn(stream) orelse continue;
            conn.last_ms = now;
            self.conns.appendAssumeCapacity(conn);
        }
    }

    /// Whether `conn` stays in the poll set.
    fn onReadable(self: *Poller, conn: *Conn, now: u64) bool {
        const fd = conn.stream.socket.handle;
        switch (conn.state) {
            .queued => unreachable,
            .draining => {
                var sink: [16 * 1024]u8 = undefined;
                const n = receiveNow(fd, sink[0..@min(sink.len, conn.drain_left)]) orelse return true;
                if (n == 0 or n >= conn.drain_left) {
                    self.destroy(conn);
                    return false;
                }
                conn.drain_left -= n;
                return true;
            },
            .waiting => {
                if (self.options.whole_connections) return self.enqueue(conn);
                conn.buf.ensureUnusedCapacity(self.allocator, read_chunk) catch {
                    self.dropHead(conn);
                    return false;
                };
                const n = receiveNow(fd, conn.buf.unusedCapacitySlice()) orelse return true;
                if (n == 0) {
                    // The client went away, or its connection failed.
                    self.dropHead(conn);
                    return false;
                }
                conn.buf.items.len += n;
                self.pending_head_bytes += n;
                conn.last_ms = now;
                if (conn.head_ms == null) conn.head_ms = now;
                if (conn.headComplete() or conn.pending().len > self.options.max_head_bytes) return self.enqueue(conn);
                return true;
            },
        }
    }

    fn enqueue(self: *Poller, conn: *Conn) bool {
        self.pending_head_bytes -= conn.pending().len;
        conn.state = .queued;
        self.queue.push(self.allocator, conn) catch self.destroy(conn);
        return false;
    }

    fn dropHead(self: *Poller, conn: *Conn) void {
        self.pending_head_bytes -= conn.pending().len;
        self.destroy(conn);
    }

    /// While half heads take more memory than allowed, the head that has taken
    /// longest loses its connection; it stays in the set as draining.
    fn limitHeads(self: *Poller) void {
        while (self.pending_head_bytes > self.options.max_pending_head_bytes) {
            var oldest: ?*Conn = null;
            for (self.conns.items) |conn| {
                if (conn.state != .waiting or conn.head_ms == null) continue;
                if (oldest == null or conn.head_ms.? < oldest.?.head_ms.?) oldest = conn;
            }
            const conn = oldest orelse return;
            self.pending_head_bytes -= conn.pending().len;
            conn.buf.clearAndFree(self.allocator);
            conn.pos = 0;
            self.startDrain(conn, nowMs());
        }
    }

    /// Under the mutex.
    fn takeReturnedList(self: *Poller) ?*Conn {
        const head = self.returned_head;
        self.returned_head = null;
        self.returned_tail = null;
        return head;
    }

    fn takeReturned(self: *Poller, now: u64) void {
        self.mutex.lock();
        var item = self.takeReturnedList();
        self.mutex.unlock();
        while (item) |conn| {
            item = conn.returned_next;
            switch (conn.end) {
                .close, .close_unread => {
                    conn.buf.clearAndFree(self.allocator);
                    conn.pos = 0;
                    if (conn.end == .close and !http_close.waiting(conn.stream.socket.handle)) {
                        self.destroy(conn);
                    } else {
                        self.conns.append(self.allocator, conn) catch {
                            self.destroy(conn);
                            continue;
                        };
                        self.startDrain(conn, now);
                    }
                },
                .keep => {
                    conn.compact();
                    conn.releaseIdleBuffer(self.allocator);
                    conn.state = .waiting;
                    conn.last_ms = now;
                    conn.head_ms = if (conn.pending().len != 0) now else null;
                    self.pending_head_bytes += conn.pending().len;
                    // A request that the client sent ahead is served after the others in the queue.
                    if (conn.pending().len != 0 and (conn.headComplete() or conn.pending().len > self.options.max_head_bytes)) {
                        _ = self.enqueue(conn);
                        continue;
                    }
                    self.conns.append(self.allocator, conn) catch {
                        self.dropHead(conn);
                        continue;
                    };
                },
            }
        }
    }

    fn startDrain(self: *Poller, conn: *Conn, now: u64) void {
        conn.state = .draining;
        conn.stream.shutdown(io, .send) catch {};
        conn.drain_left = self.options.close.bytes;
        conn.drain_until_ms = now + self.options.close.time_ns / std.time.ns_per_ms;
    }

    /// End connections whose time is up; the time until the next one ends, for `poll`.
    fn expire(self: *Poller, now: u64) i32 {
        var soonest: u64 = std.math.maxInt(u64);
        self.kept.clearRetainingCapacity();
        self.kept.ensureTotalCapacity(self.allocator, self.conns.items.len) catch return 100;
        for (self.conns.items) |conn| {
            const deadline = switch (conn.state) {
                .queued => unreachable,
                .draining => conn.drain_until_ms,
                .waiting => if (conn.head_ms) |head|
                    @min(conn.last_ms + self.options.idle_ms, head + self.options.head_ms)
                else
                    conn.last_ms + self.options.idle_ms,
            };
            if (now < deadline) {
                soonest = @min(soonest, deadline);
                self.kept.appendAssumeCapacity(conn);
                continue;
            }
            switch (conn.state) {
                .queued => unreachable,
                .draining => self.destroy(conn),
                .waiting => if (conn.head_ms == null) {
                    self.destroy(conn);
                } else {
                    self.pending_head_bytes -= conn.pending().len;
                    conn.buf.clearAndFree(self.allocator);
                    conn.pos = 0;
                    sendNonBlocking(conn.stream.socket.handle, request_timeout_response);
                    self.startDrain(conn, now);
                    soonest = @min(soonest, conn.drain_until_ms);
                    self.kept.appendAssumeCapacity(conn);
                },
            }
        }
        std.mem.swap(std.ArrayListUnmanaged(*Conn), &self.conns, &self.kept);
        if (soonest == std.math.maxInt(u64)) return -1;
        return @intCast(@min(soonest - now, std.math.maxInt(i32)));
    }

    // ── Mode.threads ───────────────────────────────────────────────────

    fn acceptMain(self: *Poller) void {
        while (!self.stopping.load(.acquire)) {
            const live = self.live.load(.acquire);
            if (live >= self.options.max_connections) {
                _ = self.parking.wait32(&self.live.raw, live, 100 * std.time.ns_per_ms) catch platform.usleep(1000);
                continue;
            }
            const stream = self.server.accept(io) catch {
                platform.usleep(1000);
                continue;
            };
            if (self.stopping.load(.acquire)) {
                stream.close(io);
                break;
            }
            const conn = self.newConn(stream) orelse continue;
            self.mutex.lock();
            self.threaded.append(self.allocator, conn) catch {
                self.mutex.unlock();
                self.destroy(conn);
                continue;
            };
            _ = self.running.fetchAdd(1, .acq_rel);
            const thread = std.Thread.spawn(.{ .stack_size = 256 * 1024 }, connMain, .{ self, conn }) catch {
                _ = self.running.fetchSub(1, .acq_rel);
                _ = self.threaded.pop();
                self.mutex.unlock();
                self.destroy(conn);
                continue;
            };
            self.mutex.unlock();
            thread.detach();
        }
        self.queue.close();
    }

    fn connMain(self: *Poller, conn: *Conn) void {
        defer self.endThread(conn);
        var input = streams.InputStream.fromTcpStream(conn.stream.socket.handle);
        input.read_timeout_ms = self.options.idle_ms;
        while (true) {
            if (!self.options.whole_connections) {
                if (self.readHead(conn, &input)) |unread| return self.closeThreaded(conn, unread);
            }
            if (self.stopping.load(.acquire)) return self.closeThreaded(conn, false);
            const seen = conn.turns.load(.acquire);
            conn.state = .queued;
            self.queue.push(self.allocator, conn) catch return self.closeThreaded(conn, false);
            while (conn.turns.load(.acquire) == seen) {
                _ = self.parking.wait32(&conn.turns.raw, seen, -1) catch platform.usleep(100);
            }
            if (conn.end != .keep or self.options.whole_connections) return self.closeThreaded(conn, conn.end == .close_unread);
            conn.compact();
            conn.releaseIdleBuffer(self.allocator);
            conn.state = .waiting;
        }
    }

    /// Read until the head of the next request is complete: null then, or
    /// whether the connection is to end with bytes of the client unread.
    fn readHead(self: *Poller, conn: *Conn, input: *streams.InputStream) ?bool {
        conn.reading.store(true, .release);
        defer conn.reading.store(false, .release);
        var counted: usize = 0;
        defer _ = self.threaded_head_bytes.fetchSub(counted, .acq_rel);
        while (!conn.headComplete() and conn.pending().len <= self.options.max_head_bytes) {
            if (self.stopping.load(.acquire)) return false;
            conn.buf.ensureUnusedCapacity(self.allocator, read_chunk) catch return true;
            const n = switch (input.read(conn.buf.unusedCapacitySlice())) {
                .ok => |n| n,
                .closed => 0,
                .err => {
                    // A half head gets 408 when its time is up; an idle connection just ends.
                    const half = conn.pending().len != 0;
                    if (half and input.cause == error.ConnectionTimedOut) writeBlocking(conn.stream, request_timeout_response);
                    return half;
                },
            };
            if (n == 0) return conn.pending().len != 0;
            conn.buf.items.len += n;
            counted += n;
            if (self.threaded_head_bytes.fetchAdd(n, .acq_rel) + n > self.options.max_pending_head_bytes) return true;
        }
        return null;
    }

    fn closeThreaded(self: *Poller, conn: *Conn, unread: bool) void {
        // `stop` shuts down the sockets that are read, under the mutex: not this one any more.
        self.mutex.lock();
        conn.reading.store(false, .release);
        self.mutex.unlock();
        http_close.close(io, conn.stream, unread or conn.pending().len != 0, self.options.close);
        conn.buf.deinit(self.allocator);
        conn.buf = .empty;
        conn.state = .draining;
    }

    /// The last thing that the thread of `conn` does.
    fn endThread(self: *Poller, conn: *Conn) void {
        self.mutex.lock();
        if (std.mem.indexOfScalar(*Conn, self.threaded.items, conn)) |i| _ = self.threaded.swapRemove(i);
        self.mutex.unlock();
        self.allocator.destroy(conn);
        _ = self.live.fetchSub(1, .acq_rel);
        _ = self.parking.notify(&self.live.raw, std.math.maxInt(u32)) catch {};
        // After this the poller may be gone.
        _ = self.running.fetchSub(1, .release);
    }

    /// Wait until the thread of every connection has ended. Nothing wakes this:
    /// a thread may not touch the poller after its last count.
    fn waitThreads(self: *Poller) void {
        while (self.running.load(.acquire) != 0) platform.usleep(1000);
    }
};

/// `address`, or the loopback address with its port when it is unspecified.
fn loopback(address: std.Io.net.IpAddress) std.Io.net.IpAddress {
    return switch (address) {
        .ip4 => |a| if (std.mem.allEqual(u8, &a.bytes, 0)) .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = a.port } } else address,
        .ip6 => |a| if (std.mem.allEqual(u8, &a.bytes, 0)) .{ .ip6 = .{ .bytes = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 }, .port = a.port } } else address,
    };
}

const request_timeout_response = "HTTP/1.1 408 Request Timeout\r\nContent-Length: 12\r\nConnection: close\r\n\r\nbad request\n";

/// What the client sent, without waiting: 0 at its end or after an error, null
/// if nothing is there after all (`poll` may report a socket readable when the
/// kernel then drops what it had, as for a bad checksum).
fn receiveNow(fd: posix.fd_t, buffer: []u8) ?usize {
    while (true) {
        const rc = posix.system.recvfrom(fd, buffer.ptr, buffer.len, posix.MSG.DONTWAIT, null, null);
        switch (posix.errno(rc)) {
            .SUCCESS => return @intCast(rc),
            .INTR => continue,
            .AGAIN => return null,
            else => return 0,
        }
    }
}

fn sendNonBlocking(fd: posix.fd_t, bytes: []const u8) void {
    if (comptime is_windows) return;
    const flags: u32 = posix.MSG.DONTWAIT | (if (@hasDecl(posix.MSG, "NOSIGNAL")) posix.MSG.NOSIGNAL else 0);
    _ = posix.system.sendto(fd, bytes.ptr, bytes.len, flags, null, 0);
}

fn writeBlocking(stream: std.Io.net.Stream, bytes: []const u8) void {
    var sent: usize = 0;
    while (sent < bytes.len) sent += net_io.write(io, stream.socket.handle, &.{}, &.{bytes[sent..]}, 1) catch return;
}

/// A connection from the non-blocking `listener`, with close-on-exec.
fn acceptNonBlocking(listener: posix.fd_t) error{ WouldBlock, Exhausted, Failed }!posix.fd_t {
    while (true) {
        const rc = if (comptime builtin.os.tag == .linux)
            posix.system.accept4(listener, null, null, posix.SOCK.CLOEXEC)
        else
            posix.system.accept(listener, null, null);
        switch (posix.errno(rc)) {
            .SUCCESS => {
                const fd: posix.fd_t = @intCast(rc);
                if (comptime builtin.os.tag != .linux) _ = posix.system.fcntl(fd, posix.F.SETFD, @as(usize, posix.FD_CLOEXEC));
                return fd;
            },
            .INTR => continue,
            .AGAIN => return error.WouldBlock,
            .MFILE, .NFILE, .NOBUFS, .NOMEM => return error.Exhausted,
            else => return error.Failed,
        }
    }
}

/// Answers leave at once: the writer sends a small answer in one write, but the
/// last part of a streamed one would otherwise wait for the client's delayed
/// acknowledgement. The standard library cannot set it on Windows.
fn setNoDelay(fd: posix.fd_t) void {
    if (comptime is_windows) return;
    const one: c_int = 1;
    // IPPROTO_TCP and TCP_NODELAY have these values on every POSIX system.
    _ = posix.system.setsockopt(fd, 6, 1, std.mem.asBytes(&one), @sizeOf(c_int));
}

fn setNonBlocking(fd: posix.fd_t, on: bool) !void {
    if (comptime is_windows) return;
    const flags = posix.system.fcntl(fd, posix.F.GETFL, @as(usize, 0));
    if (posix.errno(flags) != .SUCCESS) return error.Unexpected;
    const bit: usize = @as(u32, @bitCast(posix.O{ .NONBLOCK = true }));
    const wanted = if (on) @as(usize, @intCast(flags)) | bit else @as(usize, @intCast(flags)) & ~bit;
    if (posix.errno(posix.system.fcntl(fd, posix.F.SETFL, wanted)) != .SUCCESS) return error.Unexpected;
}
