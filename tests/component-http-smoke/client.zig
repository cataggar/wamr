//! The HTTP/1.1 client of the serve smoke drivers: starts `wamr serve`, sends one
//! request per connection, and reads the response by its framing, as `wasmtime serve`
//! and `wamr serve` send it: a body of unknown length is chunked.

const std = @import("std");

pub const Response = struct {
    status: u16,
    body: []const u8,
};

pub const Server = struct {
    io: std.Io,
    child: std.process.Child,
    address: std.Io.net.IpAddress,

    /// Serve `component`, compiled to `manifest`, with `wamr serve`.
    pub fn start(io: std.Io, allocator: std.mem.Allocator, wamr: []const u8, manifest: []const u8, component: []const u8, port: u16) !Server {
        const addr_arg = try std.fmt.allocPrint(allocator, "--addr=127.0.0.1:{d}", .{port});
        defer allocator.free(addr_arg);
        var self: Server = .{
            .io = io,
            .child = try std.process.spawn(io, .{
                .argv = &.{ wamr, "serve", "--precompiled-manifest", manifest, addr_arg, component },
                .stdin = .ignore,
                .stdout = .inherit,
                .stderr = .inherit,
            }),
            .address = try std.Io.net.IpAddress.parse("127.0.0.1", port),
        };
        errdefer self.child.kill(io);
        for (0..600) |_| {
            const stream = self.address.connect(io, .{ .mode = .stream }) catch {
                try io.sleep(.fromMilliseconds(50), .awake);
                continue;
            };
            stream.close(io);
            return self;
        }
        std.debug.print("driver: server never came up on 127.0.0.1:{d}\n", .{port});
        return error.ServerNotListening;
    }

    pub fn stop(self: *Server) void {
        self.child.kill(self.io);
    }

    /// Send `request` on a new connection. The body of the result is in `buffer`.
    pub fn fetch(self: *Server, request: []const u8, buffer: []u8) !Response {
        const stream = try self.address.connect(self.io, .{ .mode = .stream });
        defer stream.close(self.io);
        var writer = stream.writer(self.io, &.{});
        try writer.interface.writeAll(request);
        var input: [16 * 1024]u8 = undefined;
        var reader = stream.reader(self.io, &input);
        while (true) {
            if (try parse(reader.interface.buffered(), buffer)) |response| return response;
            if (reader.interface.bufferedLen() == input.len) return error.ResponseTooLarge;
            reader.interface.fillMore() catch |err| switch (err) {
                error.EndOfStream => break,
                else => return err,
            };
        }
        // A body without a length ends with the connection.
        return try parse(reader.interface.buffered(), buffer) orelse closed(reader.interface.buffered(), buffer);
    }
};

const Head = struct { status: u16, chunked: bool, length: ?usize, body_start: usize };

fn head(bytes: []const u8) !?Head {
    const end = std.mem.indexOf(u8, bytes, "\r\n\r\n") orelse return null;
    var lines = std.mem.splitSequence(u8, bytes[0..end], "\r\n");
    const status_line = lines.first();
    if (!std.mem.startsWith(u8, status_line, "HTTP/1.1 ") or status_line.len < 12) {
        std.debug.print("driver: bad status line: {s}\n", .{status_line});
        return error.BadStatusLine;
    }
    var result: Head = .{
        .status = std.fmt.parseInt(u16, status_line[9..12], 10) catch return error.BadStatusLine,
        .chunked = false,
        .length = null,
        .body_start = end + 4,
    };
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.BadHeader;
        const name = line[0..colon];
        const value = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            result.chunked = std.ascii.findIgnoreCase(value, "chunked") != null;
        } else if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            result.length = std.fmt.parseInt(usize, value, 10) catch return error.BadHeader;
        }
    }
    return result;
}

/// The response in `bytes` if it is complete, with its body decoded into `buffer`.
fn parse(bytes: []const u8, buffer: []u8) !?Response {
    const h = try head(bytes) orelse return null;
    const rest = bytes[h.body_start..];
    if (h.chunked) {
        var at: usize = 0;
        var used: usize = 0;
        while (true) {
            const line_end = std.mem.indexOfPos(u8, rest, at, "\r\n") orelse return null;
            const size_text = rest[at..line_end];
            const size = std.fmt.parseInt(usize, size_text[0 .. std.mem.indexOfScalar(u8, size_text, ';') orelse size_text.len], 16) catch
                return error.BadChunk;
            at = line_end + 2;
            if (size == 0) {
                // Trailers, then an empty line.
                while (true) {
                    const trailer_end = std.mem.indexOfPos(u8, rest, at, "\r\n") orelse return null;
                    if (trailer_end == at) return .{ .status = h.status, .body = buffer[0..used] };
                    at = trailer_end + 2;
                }
            }
            if (rest.len < at + size + 2) return null;
            if (!std.mem.eql(u8, rest[at + size ..][0..2], "\r\n")) return error.BadChunk;
            if (buffer.len - used < size) return error.ResponseTooLarge;
            @memcpy(buffer[used..][0..size], rest[at..][0..size]);
            used += size;
            at += size + 2;
        }
    }
    const length = h.length orelse return null;
    if (rest.len < length) return null;
    if (buffer.len < length) return error.ResponseTooLarge;
    @memcpy(buffer[0..length], rest[0..length]);
    return .{ .status = h.status, .body = buffer[0..length] };
}

fn closed(bytes: []const u8, buffer: []u8) !Response {
    const h = try head(bytes) orelse return error.IncompleteResponse;
    if (h.chunked or h.length != null) return error.IncompleteResponse;
    const rest = bytes[h.body_start..];
    if (buffer.len < rest.len) return error.ResponseTooLarge;
    @memcpy(buffer[0..rest.len], rest);
    return .{ .status = h.status, .body = buffer[0..rest.len] };
}

pub fn expectStatus(response: Response, expected: u16) !void {
    if (response.status == expected) return;
    std.debug.print("driver: expected status {d}, got {d}\n", .{ expected, response.status });
    return error.WrongStatus;
}

pub fn expectBody(response: Response, expected: []const u8) !void {
    if (std.mem.eql(u8, response.body, expected)) return;
    std.debug.print("driver: body mismatch.\n  expected: {s}\n  got:      {s}\n", .{ expected, response.body });
    return error.BodyMismatch;
}

pub fn expectBodyContains(response: Response, needle: []const u8) !void {
    if (std.mem.indexOf(u8, response.body, needle) != null) return;
    std.debug.print("driver: body missing {s}\n  got: {s}\n", .{ needle, response.body });
    return error.BodyMissingNeedle;
}

pub fn expectBodyExcludes(response: Response, needle: []const u8) !void {
    if (std.mem.indexOf(u8, response.body, needle) == null) return;
    std.debug.print("driver: body unexpectedly contains {s}\n  got: {s}\n", .{ needle, response.body });
    return error.BodyHasNeedle;
}

test "a chunked body is decoded, with or without trailers" {
    var buffer: [64]u8 = undefined;
    const response = (try parse("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\ne\r\nHello, world!\n\r\n0\r\n\r\n", &buffer)).?;
    try std.testing.expectEqual(200, response.status);
    try std.testing.expectEqualStrings("Hello, world!\n", response.body);
    const two = (try parse("HTTP/1.1 404 Not Found\r\ntransfer-encoding: chunked\r\n\r\n3;x=y\r\nabc\r\n2\r\nde\r\n0\r\nx-t: 1\r\n\r\n", &buffer)).?;
    try std.testing.expectEqualStrings("abcde", two.body);
    try std.testing.expectEqual(null, try parse("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\ne\r\nHello", &buffer));
    try std.testing.expectEqual(null, try parse("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n", &buffer));
}

test "a body with a length ends after it" {
    var buffer: [64]u8 = undefined;
    const response = (try parse("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok", &buffer)).?;
    try std.testing.expectEqualStrings("ok", response.body);
    try std.testing.expectEqual(null, try parse("HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nok", &buffer));
    try std.testing.expectEqual(null, try parse("HTTP/1.1 200 OK\r\n\r\nok", &buffer));
    try std.testing.expectEqualStrings("ok", (try closed("HTTP/1.1 200 OK\r\n\r\nok", &buffer)).body);
}
