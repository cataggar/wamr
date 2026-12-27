//! The end of a connection of `zamr serve`.
//!
//! A socket that is closed while bytes from the client are still unread ends with a TCP
//! reset instead of a FIN, and the system of the client can then drop an answer that it
//! has not read yet. That happens after a request whose body the server did not read, a
//! request that it refused, and requests that a client sent ahead. In those cases the
//! server ends its side first, then reads and drops what still arrives until the client
//! closes as well, within a limit in time and in bytes that a slow client cannot extend.
//! A connection whose last request was read to its end, with nothing waiting, closes at
//! once: while one connection is served at a time, a wait is taken from every client.

const std = @import("std");
const builtin = @import("builtin");

pub const Limits = struct {
    /// From the end of the answer on, for all reads together.
    time_ns: u64 = std.time.ns_per_s,
    bytes: usize = 1 << 20,
};

/// Close `stream` after its last answer. `unread` if the server did not read the last
/// request to its end, or has bytes of the client that it did not use. Windows only ends
/// the sending side first: its sockets cannot wait for bytes with a time limit here.
pub fn close(io: std.Io, stream: std.Io.net.Stream, unread: bool, limits: Limits) void {
    defer stream.close(io);
    if (comptime builtin.os.tag == .windows) {
        if (unread) stream.shutdown(io, .send) catch {};
        return;
    }
    if (!unread and !waiting(stream.socket.handle)) return;
    stream.shutdown(io, .send) catch {};
    drain(io, stream.socket.handle, limits);
}

/// Whether bytes or the end of the client are there to read now.
pub fn waiting(fd: std.posix.fd_t) bool {
    var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
    return (std.posix.poll(&fds, 0) catch return true) != 0;
}

fn drain(io: std.Io, fd: std.posix.fd_t, limits: Limits) void {
    const start = std.Io.Clock.awake.now(io);
    var buffer: [16 * 1024]u8 = undefined;
    var dropped: usize = 0;
    while (dropped < limits.bytes) {
        const elapsed: u64 = @intCast(@max(0, start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds));
        if (elapsed >= limits.time_ns) return;
        const left_ms = std.math.divCeil(u64, limits.time_ns - elapsed, std.time.ns_per_ms) catch unreachable;
        var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        if ((std.posix.poll(&fds, @intCast(@min(left_ms, std.math.maxInt(i32)))) catch return) == 0) return;
        const n = std.posix.read(fd, buffer[0..@min(buffer.len, limits.bytes - dropped)]) catch return;
        if (n == 0) return;
        dropped += n;
    }
}

const testing = std.testing;
const net_io = @import("../wasi/net_io.zig");

/// A connection on 127.0.0.1: the client side and the side that the server accepted.
const Pair = struct {
    listener: std.Io.net.Server,
    client: std.Io.net.Stream,
    server: std.Io.net.Stream,

    fn init(io: std.Io) !Pair {
        var any: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
        var listener = std.Io.net.IpAddress.listen(&any, io, .{ .kernel_backlog = 1 }) catch return error.SkipZigTest;
        errdefer listener.deinit(io);
        const client = try listener.socket.address.connect(io, .{ .mode = .stream });
        errdefer client.close(io);
        return .{ .listener = listener, .client = client, .server = try listener.accept(io) };
    }

    fn deinit(self: *Pair, io: std.Io) void {
        self.client.close(io);
        self.listener.deinit(io);
    }
};

fn send(io: std.Io, stream: std.Io.net.Stream, bytes: []const u8) !void {
    var sent: usize = 0;
    while (sent < bytes.len) sent += try net_io.write(io, stream.socket.handle, &.{}, &.{bytes[sent..]}, 1);
}

/// What the client reads until the connection ends, and how it ends.
fn receive(io: std.Io, stream: std.Io.net.Stream, out: []u8) !usize {
    var used: usize = 0;
    while (true) {
        var dests = [_][]u8{out[used..]};
        const n = try net_io.read(io, stream.socket.handle, &dests);
        if (n == 0) return used;
        used += n;
    }
}

/// Writes to the server until it fails, one byte every `pause_ns`, or as fast as it can.
fn keepSending(io: std.Io, stream: std.Io.net.Stream, pause_ns: u64) void {
    const chunk: [64 * 1024]u8 = @splat('x');
    const pause: std.Io.Clock.Duration = .{ .raw = .fromNanoseconds(pause_ns), .clock = .awake };
    while (true) {
        _ = net_io.write(io, stream.socket.handle, &.{}, &.{if (pause_ns == 0) &chunk else chunk[0..1]}, 1) catch return;
        if (pause_ns != 0) pause.sleep(io) catch return;
    }
}

test "http close: the client reads the answer and the end, not a reset, when its bytes are unread" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const io = testing.io;
    var pair = try Pair.init(io);
    defer pair.deinit(io);
    try send(io, pair.server, "answer");
    // Bytes that the server never reads, such as the body of a request that it refused.
    try send(io, pair.client, "more of the request");
    // The server does not know of them; they are waiting when it closes.
    const thread = try std.Thread.spawn(.{}, close, .{ io, pair.server, false, Limits{} });
    var got: [64]u8 = undefined;
    const used = receive(io, pair.client, &got);
    // The client closes when it has the answer.
    pair.client.shutdown(io, .send) catch {};
    thread.join();
    try testing.expectEqualStrings("answer", got[0..try used]);
}

test "http close: a client that keeps sending cannot keep the connection" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const io = testing.io;
    for ([_]struct { u64, Limits }{
        // Slowly, until the time is up.
        .{ 5 * std.time.ns_per_ms, .{ .time_ns = 200 * std.time.ns_per_ms } },
        // Fast, until the bytes are used up, long before the time.
        .{ 0, .{ .time_ns = 60 * std.time.ns_per_s, .bytes = 256 * 1024 } },
    }) |case| {
        var pair = try Pair.init(io);
        defer pair.deinit(io);
        const sender = try std.Thread.spawn(.{}, keepSending, .{ io, pair.client, case[0] });
        const start = std.Io.Clock.awake.now(io);
        close(io, pair.server, true, case[1]);
        const took = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
        sender.join();
        try testing.expect(took < 10 * std.time.ns_per_s);
        if (case[0] != 0) try testing.expect(took >= case[1].time_ns);
    }
}

test "http close: a connection whose request was read to its end closes at once" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const io = testing.io;
    var pair = try Pair.init(io);
    defer pair.deinit(io);
    try send(io, pair.server, "answer");
    const start = std.Io.Clock.awake.now(io);
    // The client keeps its side open.
    close(io, pair.server, false, .{ .time_ns = 60 * std.time.ns_per_s });
    try testing.expect(start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds < std.time.ns_per_s);
    var got: [64]u8 = undefined;
    try testing.expectEqualStrings("answer", got[0..try receive(io, pair.client, &got)]);
}
