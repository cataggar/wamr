//! `wamr serve`'s poller with real sockets and a worker that answers every head.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const http_poller = wamr.http_poller;
const net_io = wamr.net_io;

const testing = std.testing;
const io = std.Io.Threaded.global_single_threaded.io();
const Poller = http_poller.Poller;

/// A poller on 127.0.0.1 and one worker that answers `GET <path>` with the path;
/// a path that contains `close` ends the connection.
const Server = struct {
    listener: std.Io.net.Server,
    poller: Poller,
    worker: std.Thread,
    served: std.atomic.Value(u32) = .init(0),

    fn start(self: *Server, options: http_poller.Options) !void {
        var any: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
        self.listener = try any.listen(io, .{ .kernel_backlog = 128 });
        errdefer self.listener.deinit(io);
        self.poller = .init(testing.allocator, &self.listener, options);
        try self.poller.start();
        self.served = .init(0);
        self.worker = try std.Thread.spawn(.{}, work, .{self});
    }

    fn stop(self: *Server) void {
        self.poller.stop();
        self.worker.join();
        self.poller.deinit();
        self.listener.deinit(io);
    }

    fn address(self: *const Server) std.Io.net.IpAddress {
        return self.listener.socket.address;
    }

    fn work(self: *Server) void {
        while (self.poller.next()) |conn| {
            const pending = conn.pending();
            const end = std.mem.indexOf(u8, pending, "\r\n\r\n") orelse {
                self.poller.finish(conn, .close_unread);
                continue;
            };
            const line = pending[0 .. std.mem.indexOfScalar(u8, pending, '\r') orelse end];
            var parts = std.mem.splitScalar(u8, line, ' ');
            _ = parts.next();
            const path = parts.next() orelse "";
            var buffer: [256]u8 = undefined;
            const answer = std.fmt.bufPrint(&buffer, "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\n\r\n{s}", .{ path.len, path }) catch unreachable;
            conn.pos += end + 4;
            conn.requests += 1;
            _ = self.served.fetchAdd(1, .acq_rel);
            send(conn.stream, answer) catch {
                self.poller.finish(conn, .close);
                continue;
            };
            self.poller.finish(conn, if (std.mem.indexOf(u8, path, "close") != null) .close else .keep);
        }
    }
};

fn connect(address: std.Io.net.IpAddress) !std.Io.net.Stream {
    return address.connect(io, .{ .mode = .stream });
}

fn send(stream: std.Io.net.Stream, bytes: []const u8) !void {
    var sent: usize = 0;
    while (sent < bytes.len) sent += try net_io.write(io, stream.socket.handle, &.{}, &.{bytes[sent..]}, 1);
}

/// Read until `count` answers of the test worker are complete; returns their bodies joined.
fn receiveAnswers(stream: std.Io.net.Stream, count: usize, out: []u8) ![]const u8 {
    var have: usize = 0;
    var done: usize = 0;
    var start: usize = 0;
    var bodies: usize = 0;
    var body_buffer: [1024]u8 = undefined;
    while (done < count) {
        if (std.mem.indexOfPos(u8, out[0..have], start, "\r\n\r\n")) |head_end| {
            const head = out[start..head_end];
            const length_at = (std.mem.indexOf(u8, head, "Content-Length: ") orelse return error.BadAnswer) + "Content-Length: ".len;
            const length_end = std.mem.indexOfScalarPos(u8, head, length_at, '\r') orelse head.len;
            const length = try std.fmt.parseInt(usize, head[length_at..length_end], 10);
            if (have >= head_end + 4 + length) {
                @memcpy(body_buffer[bodies..][0..length], out[head_end + 4 ..][0..length]);
                bodies += length;
                start = head_end + 4 + length;
                done += 1;
                continue;
            }
        }
        var dests = [_][]u8{out[have..]};
        const n = try net_io.read(io, stream.socket.handle, &dests);
        if (n == 0) return error.EndOfStream;
        have += n;
    }
    @memcpy(out[0..bodies], body_buffer[0..bodies]);
    return out[0..bodies];
}

/// Everything until the server ends the connection.
fn receiveAll(stream: std.Io.net.Stream, out: []u8) ![]const u8 {
    var have: usize = 0;
    while (true) {
        var dests = [_][]u8{out[have..]};
        const n = net_io.read(io, stream.socket.handle, &dests) catch return out[0..have];
        if (n == 0) return out[0..have];
        have += n;
    }
}

fn nowMs() u64 {
    const now = std.Io.Clock.awake.now(io).nanoseconds;
    return @intCast(@divTrunc(now, std.time.ns_per_ms));
}

fn elapsedMs(start: u64) u64 {
    return nowMs() - start;
}

/// Whether bytes or the end of the connection wait to be read (POSIX).
fn readable(stream: std.Io.net.Stream) bool {
    var fds = [_]std.posix.pollfd{.{ .fd = stream.socket.handle, .events = std.posix.POLL.IN, .revents = 0 }};
    return (std.posix.poll(&fds, 0) catch return true) != 0;
}

const modes = [_]http_poller.Mode{ .poll, .threads };

fn skipMode(mode: http_poller.Mode) bool {
    return builtin.os.tag == .windows and mode == .poll;
}

/// One client: `requests` requests on one connection, each answered before the next.
fn keepAliveClient(address: std.Io.net.IpAddress, requests: usize, result: *anyerror!void) void {
    result.* = keepAliveClientInner(address, requests);
}

fn keepAliveClientInner(address: std.Io.net.IpAddress, requests: usize) !void {
    const stream = try connect(address);
    defer stream.close(io);
    var out: [4096]u8 = undefined;
    for (0..requests) |i| {
        var buffer: [64]u8 = undefined;
        const path = try std.fmt.bufPrint(&buffer, "/r{d}", .{i});
        var request: [128]u8 = undefined;
        try send(stream, try std.fmt.bufPrint(&request, "GET {s} HTTP/1.1\r\nHost: x\r\n\r\n", .{path}));
        try testing.expectEqualStrings(path, try receiveAnswers(stream, 1, &out));
    }
}

test "http poller: keep-alive clients are served while others idle, trickle, or send half a request" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    for (modes) |mode| {
        if (skipMode(mode)) continue;
        errdefer std.debug.print("mode {s}\n", .{@tagName(mode)});
        var server: Server = undefined;
        try server.start(.{ .mode = mode, .idle_ms = 400, .head_ms = 2000 });
        defer server.stop();
        const idle = try connect(server.address());
        defer idle.close(io);
        const half = try connect(server.address());
        defer half.close(io);
        try send(half, "GET /half HT");
        const start = nowMs();
        var results: [8]anyerror!void = @splat({});
        var clients: [8]std.Thread = undefined;
        for (&clients, &results) |*client, *result| client.* = try std.Thread.spawn(.{}, keepAliveClient, .{ server.address(), 25, result });
        for (clients) |client| client.join();
        for (results) |result| try result;
        // 200 requests are not held up by the half request or the idle connection.
        try testing.expect(elapsedMs(start) < 3000);
        try testing.expectEqual(200, server.served.load(.acquire));
        // Without time limits on Windows, the two wait there until they end.
        if (builtin.os.tag == .windows) continue;
        var out: [512]u8 = undefined;
        try testing.expectEqualStrings("", try receiveAll(idle, &out));
        try testing.expect(std.mem.startsWith(u8, try receiveAll(half, &out), "HTTP/1.1 408 Request Timeout\r\n"));
    }
}

test "http poller: a head that trickles in gets 408 at the head limit" {
    if (comptime builtin.single_threaded or builtin.os.tag == .windows) return error.SkipZigTest;
    var server: Server = undefined;
    try server.start(.{ .mode = .poll, .idle_ms = 300, .head_ms = 600 });
    defer server.stop();
    const stream = try connect(server.address());
    defer stream.close(io);
    const start = nowMs();
    // One byte every 100 ms keeps the connection from being idle.
    for ("GET /slow HTTP/1.1\r\n") |byte| {
        send(stream, &.{byte}) catch break;
        io.sleep(.fromMilliseconds(100), .awake) catch {};
        if (readable(stream)) break;
    }
    var out: [512]u8 = undefined;
    try testing.expect(std.mem.startsWith(u8, try receiveAll(stream, &out), "HTTP/1.1 408 Request Timeout\r\n"));
    try testing.expect(elapsedMs(start) < 1500);
}

test "http poller: requests sent ahead are answered in order" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    for (modes) |mode| {
        if (skipMode(mode)) continue;
        errdefer std.debug.print("mode {s}\n", .{@tagName(mode)});
        var server: Server = undefined;
        try server.start(.{ .mode = mode });
        defer server.stop();
        const stream = try connect(server.address());
        defer stream.close(io);
        try send(stream, "GET /a HTTP/1.1\r\n\r\nGET /b HTTP/1.1\r\n\r\nGET /c-close HTTP/1.1\r\n\r\nGET /d HTTP/1.1\r\n\r\n");
        var out: [1024]u8 = undefined;
        try testing.expectEqualStrings("/a/b/c-close", try receiveAnswers(stream, 3, &out));
        // The fourth request came after the end of the connection.
        try testing.expectEqualStrings("", try receiveAll(stream, &out));
        try testing.expectEqual(3, server.served.load(.acquire));
    }
}

test "http poller: clients that go away free their connections" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    for (modes) |mode| {
        if (skipMode(mode)) continue;
        errdefer std.debug.print("mode {s}\n", .{@tagName(mode)});
        var server: Server = undefined;
        try server.start(.{ .mode = mode });
        defer server.stop();
        for (0..20) |i| {
            const stream = try connect(server.address());
            if (i % 2 == 0) try send(stream, "GET /gone HT");
            stream.close(io);
        }
        const start = nowMs();
        while (server.poller.live.load(.acquire) != 0) {
            try testing.expect(elapsedMs(start) < 3000);
            io.sleep(.fromMilliseconds(5), .awake) catch {};
        }
        try testing.expectEqual(0, server.served.load(.acquire));
    }
}

test "http poller: half heads above the memory limit lose a connection" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    for (modes) |mode| {
        if (skipMode(mode)) continue;
        errdefer std.debug.print("mode {s}\n", .{@tagName(mode)});
        var server: Server = undefined;
        try server.start(.{ .mode = mode, .max_pending_head_bytes = 100 });
        defer server.stop();
        const first = try connect(server.address());
        defer first.close(io);
        try send(first, "GET /first HTTP/1.1\r\nX-Pad: 0123456789012345678901234567890123456789");
        if (mode == .threads) {
            const start = nowMs();
            while (server.poller.threaded_head_bytes.load(.acquire) == 0) {
                try testing.expect(elapsedMs(start) < 3000);
                io.sleep(.fromMilliseconds(1), .awake) catch {};
            }
        }
        const second = try connect(server.address());
        defer second.close(io);
        try send(second, "GET /second HTTP/1.1\r\nX-Pad: 0123456789012345678901234567890123456789");
        // The poll thread drops the oldest head, a thread its own: that one ends
        // without an answer, and the other can still finish its request.
        const lost, const kept, const path = if (mode == .poll) .{ first, second, "/second" } else .{ second, first, "/first" };
        var out: [512]u8 = undefined;
        try testing.expectEqualStrings("", try receiveAll(lost, &out));
        try send(kept, "\r\n\r\n");
        try testing.expectEqualStrings(path, try receiveAnswers(kept, 1, &out));
    }
}

test "http poller: at the connection limit a new client waits for a free place" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    for (modes) |mode| {
        if (skipMode(mode)) continue;
        errdefer std.debug.print("mode {s}\n", .{@tagName(mode)});
        var server: Server = undefined;
        try server.start(.{ .mode = mode, .max_connections = 2 });
        defer server.stop();
        var out: [512]u8 = undefined;
        const first = try connect(server.address());
        try send(first, "GET /1 HTTP/1.1\r\n\r\n");
        try testing.expectEqualStrings("/1", try receiveAnswers(first, 1, &out));
        const second = try connect(server.address());
        defer second.close(io);
        try send(second, "GET /2 HTTP/1.1\r\n\r\n");
        try testing.expectEqualStrings("/2", try receiveAnswers(second, 1, &out));
        // The kernel takes the third connection, the poller does not yet.
        const third = try connect(server.address());
        defer third.close(io);
        try send(third, "GET /3 HTTP/1.1\r\n\r\n");
        io.sleep(.fromMilliseconds(100), .awake) catch {};
        try testing.expectEqual(2, server.served.load(.acquire));
        first.close(io);
        try testing.expectEqualStrings("/3", try receiveAnswers(third, 1, &out));
    }
}

test "http poller: stop under load ends every connection" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    for (modes) |mode| {
        if (skipMode(mode)) continue;
        errdefer std.debug.print("mode {s}\n", .{@tagName(mode)});
        var server: Server = undefined;
        try server.start(.{ .mode = mode });
        var results: [8]anyerror!void = @splat({});
        var clients: [8]std.Thread = undefined;
        for (&clients, &results) |*client, *result| client.* = try std.Thread.spawn(.{}, keepAliveClient, .{ server.address(), 100_000, result });
        const half = try connect(server.address());
        var half_open = true;
        defer if (half_open) half.close(io);
        try send(half, "GET /half HT");
        const begin = nowMs();
        while (server.served.load(.acquire) < 100) {
            try testing.expect(elapsedMs(begin) < 3000);
            io.sleep(.fromMilliseconds(1), .awake) catch {};
        }
        // Windows cannot wake a thread that waits in a read (`Poller.stop`).
        if (builtin.os.tag == .windows) {
            half.close(io);
            half_open = false;
        }
        const start = nowMs();
        server.stop();
        try testing.expect(elapsedMs(start) < 3000);
        // Every client sees its connection end.
        for (clients) |client| client.join();
        for (results) |result| try testing.expect(std.meta.isError(result));
    }
}
