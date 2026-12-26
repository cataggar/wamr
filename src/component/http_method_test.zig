//! Outgoing requests with a method of their own: bodies, redirects and
//! heads far larger than the default write buffer, as a server sees them.
const std = @import("std");
const adapter = @import("wasi_cli_adapter.zig");
const http_method = @import("http_method.zig");
const net_io = @import("../wasi/net_io.zig");

const testing = std.testing;
const io = std.Io.Threaded.global_single_threaded.io();
const Method = http_method.Method;

/// Answers one request per entry of `replies` (status line and headers) on
/// 127.0.0.1 and keeps each request as it arrived.
const Server = struct {
    listener: std.Io.net.Server,
    port: u16,
    replies: []const []const u8,
    requests: [4]std.ArrayList(u8) = @splat(.empty),
    thread: std.Thread = undefined,

    fn start(s: *Server, replies: []const []const u8) !void {
        var any: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
        const listener = std.Io.net.IpAddress.listen(&any, io, .{ .kernel_backlog = 4 }) catch return error.SkipZigTest;
        s.* = .{ .listener = listener, .port = listener.socket.address.getPort(), .replies = replies };
        s.thread = try std.Thread.spawn(.{}, run, .{s});
    }

    fn run(s: *Server) void {
        for (s.replies, 0..) |reply, i| {
            const stream = s.listener.accept(io) catch return;
            defer stream.close(io);
            readRequest(stream, &s.requests[i]) catch return;
            var buf: [256]u8 = undefined;
            const response = std.fmt.bufPrint(&buf, "HTTP/1.1 {s}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n", .{reply}) catch return;
            _ = net_io.write(io, stream.socket.handle, &.{}, &.{response}, 1) catch return;
        }
    }

    fn finish(s: *Server) void {
        s.thread.join();
        s.listener.deinit(io);
    }

    fn deinit(s: *Server) void {
        for (&s.requests) |*r| r.deinit(testing.allocator);
    }

    fn url(s: *const Server, buf: []u8, path: []const u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "http://127.0.0.1:{d}{s}", .{ s.port, path });
    }
};

fn readRequest(stream: std.Io.net.Stream, out: *std.ArrayList(u8)) !void {
    var buf: [16 * 1024]u8 = undefined;
    while (true) {
        if (try requestComplete(out.items)) return;
        var dests = [_][]u8{&buf};
        const n = try net_io.read(io, stream.socket.handle, &dests);
        if (n == 0) return;
        try out.appendSlice(testing.allocator, buf[0..n]);
    }
}

fn headEnd(bytes: []const u8) ?usize {
    return (std.mem.indexOf(u8, bytes, "\r\n\r\n") orelse return null) + 4;
}

fn header(head: []const u8, name: []const u8) ?[]const u8 {
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (std.ascii.eqlIgnoreCase(line[0..colon], name)) return std.mem.trim(u8, line[colon + 1 ..], " ");
    }
    return null;
}

const Chunked = struct {
    data: std.ArrayList(u8) = .empty,
    trailers: []const u8 = "",
};

/// Decodes a chunked body; null while it is incomplete.
fn decodeChunked(rest: []const u8) !?Chunked {
    var decoded: Chunked = .{};
    var complete = false;
    defer if (!complete) decoded.data.deinit(testing.allocator);
    var pos: usize = 0;
    while (true) {
        const line_end = std.mem.indexOfPos(u8, rest, pos, "\r\n") orelse return null;
        const size = try std.fmt.parseInt(usize, rest[pos..line_end], 16);
        pos = line_end + 2;
        if (size == 0) break;
        if (rest.len < pos + size + 2) return null;
        try decoded.data.appendSlice(testing.allocator, rest[pos..][0..size]);
        pos += size + 2;
    }
    if (!std.mem.startsWith(u8, rest[pos..], "\r\n")) {
        const end = std.mem.indexOfPos(u8, rest, pos, "\r\n\r\n") orelse return null;
        decoded.trailers = rest[pos .. end + 2];
    }
    complete = true;
    return decoded;
}

fn requestComplete(bytes: []const u8) !bool {
    const end = headEnd(bytes) orelse return false;
    if (header(bytes[0..end], "content-length")) |len|
        return bytes.len >= end + try std.fmt.parseInt(usize, len, 10);
    if (header(bytes[0..end], "transfer-encoding") == null) return true;
    var decoded = (try decodeChunked(bytes[end..])) orelse return false;
    decoded.data.deinit(testing.allocator);
    return true;
}

fn fetch(url: []const u8, method: Method, headers: []const std.http.Header, payload: ?[]const u8, trailers: []const std.http.Header, chunked: bool) !u16 {
    var worker: std.Io.Threaded = .init(testing.allocator, .{});
    defer worker.deinit();
    const result = try adapter.httpClientLowLevelFetchWithTrailers(testing.allocator, worker.io(), url, method, headers, payload, trailers, chunked, null, null, null, .{}, null);
    testing.allocator.free(result.body);
    adapter.freeOwnedHttpHeaders(testing.allocator, result.headers);
    if (result.trailers.len > 0) adapter.freeOwnedHttpHeaders(testing.allocator, result.trailers);
    return result.status;
}

test "http method: a method of its own carries a body by length and in chunks with trailers" {
    var server: Server = undefined;
    try server.start(&.{ "200 OK", "200 OK" });
    defer server.deinit();
    var buf: [64]u8 = undefined;
    const url = try server.url(&buf, "/dav");
    const propfind = try fetch(url, .{ .known = .GET, .other = "PROPFIND" }, &.{.{ .name = "depth", .value = "1" }}, "<propfind/>", &.{}, false);
    const report = try fetch(url, .{ .known = .GET, .other = "REPORT" }, &.{}, "<report>12345</report>", &.{.{ .name = "x-checksum", .value = "abc" }}, true);
    server.finish();
    try testing.expectEqual(@as(u16, 200), propfind);
    try testing.expectEqual(@as(u16, 200), report);

    const first = server.requests[0].items;
    const first_end = headEnd(first).?;
    try testing.expectStringStartsWith(first, "PROPFIND /dav HTTP/1.1\r\n");
    try testing.expectEqualStrings("11", header(first[0..first_end], "content-length").?);
    try testing.expectEqualStrings("1", header(first[0..first_end], "depth").?);
    try testing.expectEqualStrings("<propfind/>", first[first_end..]);

    const second = server.requests[1].items;
    const second_end = headEnd(second).?;
    try testing.expectStringStartsWith(second, "REPORT /dav HTTP/1.1\r\n");
    try testing.expectEqualStrings("chunked", header(second[0..second_end], "transfer-encoding").?);
    var decoded = (try decodeChunked(second[second_end..])).?;
    defer decoded.data.deinit(testing.allocator);
    try testing.expectEqualStrings("<report>12345</report>", decoded.data.items);
    try testing.expectEqualStrings("x-checksum: abc\r\n", decoded.trailers);
}

test "http method: a redirect keeps a method of its own except after 303, and never sends a body again" {
    const Case = struct { replies: []const []const u8, payload: ?[]const u8, status: u16, second: ?[]const u8 };
    for ([_]Case{
        .{ .replies = &.{ "307 Temporary Redirect\r\nlocation: /hop1", "200 OK" }, .payload = null, .status = 200, .second = "PROPFIND /hop1 HTTP/1.1\r\n" },
        .{ .replies = &.{ "308 Permanent Redirect\r\nlocation: /hop1", "200 OK" }, .payload = null, .status = 200, .second = "PROPFIND /hop1 HTTP/1.1\r\n" },
        .{ .replies = &.{ "303 See Other\r\nlocation: /hop1", "200 OK" }, .payload = null, .status = 200, .second = "GET /hop1 HTTP/1.1\r\n" },
        .{ .replies = &.{"307 Temporary Redirect\r\nlocation: /hop1"}, .payload = "<propfind/>", .status = 307, .second = null },
    }) |case| {
        var server: Server = undefined;
        try server.start(case.replies);
        defer server.deinit();
        var buf: [64]u8 = undefined;
        const status = try fetch(try server.url(&buf, "/dav"), .{ .known = .GET, .other = "PROPFIND" }, &.{}, case.payload, &.{}, false);
        server.finish();
        errdefer std.debug.print("reply: {s}\n", .{case.replies[0]});
        try testing.expectEqual(case.status, status);
        try testing.expectStringStartsWith(server.requests[0].items, "PROPFIND /dav HTTP/1.1\r\n");
        if (case.payload) |payload| try testing.expectStringEndsWith(server.requests[0].items, payload);
        if (case.second) |line| try testing.expectStringStartsWith(server.requests[1].items, line);
    }
}

test "http method: a long method before 100 headers of 1 KiB is never sent as GET" {
    var server: Server = undefined;
    try server.start(&.{"200 OK"});
    defer server.deinit();

    const token: [3000]u8 = @splat('M');
    const path_tail: [4000]u8 = @splat('p');
    const path = "/" ++ path_tail;
    const value: [1024]u8 = @splat('v');
    var names: [100][6]u8 = undefined;
    var headers: [100]std.http.Header = undefined;
    for (&names, &headers, 0..) |*name, *h, i| {
        _ = try std.fmt.bufPrint(name, "x-h{d:0>3}", .{i});
        h.* = .{ .name = name, .value = &value };
    }
    var buf: [4200]u8 = undefined;
    const url = try server.url(&buf, path);
    const method: Method = .{ .known = .GET, .other = &token };
    try testing.expectEqual(@as(u16, 200), try fetch(url, method, &headers, null, &.{}, false));
    server.finish();

    const request = server.requests[0].items;
    const end = headEnd(request).?;
    try testing.expectStringStartsWith(request, token ++ " " ++ path ++ " HTTP/1.1\r\n");
    try testing.expectEqual(@as(usize, 100), std.mem.count(u8, request[0..end], ": " ++ value ++ "\r\n"));
    try testing.expect(end <= (try method.headBufferSize(url.len, &headers)).?);
}

test "http method: a head that could need more than 1 MiB is refused before connecting" {
    const value: [1024]u8 = @splat('v');
    var headers: [1100]std.http.Header = undefined;
    for (&headers) |*h| h.* = .{ .name = "x-h", .value = &value };
    const token = "PROPFIND";
    const other: Method = .{ .known = .GET, .other = token };
    try testing.expectError(error.HttpRequestUriTooLong, other.headBufferSize(200 * 1024, &.{}));
    try testing.expectError(error.HttpRequestUriTooLong, other.headBufferSize(std.math.maxInt(usize) / 4, &.{}));
    try testing.expectError(error.HttpRequestHeaderTooLarge, other.headBufferSize(100, &headers));
    // `std.http.Client` writes a known method through its own buffer.
    try testing.expectEqual(@as(?usize, null), try Method.fromWit(2, null).headBufferSize(200 * 1024, &headers));

    // Nothing listens on port 1: an attempt to connect would fail otherwise.
    var buf: [300 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.writeAll("http://127.0.0.1:1/");
    _ = try w.splatByteAll('p', 200 * 1024);
    try testing.expectError(error.HttpRequestUriTooLong, fetch(w.buffered(), other, &.{}, null, &.{}, false));
    try testing.expectError(error.HttpRequestHeaderTooLarge, fetch("http://127.0.0.1:1/", other, &headers, null, &.{}, false));
}

test "http method: the largest head Wasmtime can send goes out with its own method" {
    var server: Server = undefined;
    try server.start(&.{"200 OK"});
    defer server.deinit();

    // Wasmtime's `set-path-with-query` takes at most 65,534 bytes.
    const path_tail: [65533]u8 = @splat('p');
    const path = "/" ++ path_tail;
    const value: [1024]u8 = @splat('v');
    var names: [100][6]u8 = undefined;
    var headers: [100]std.http.Header = undefined;
    for (&names, &headers, 0..) |*name, *h, i| {
        _ = try std.fmt.bufPrint(name, "x-h{d:0>3}", .{i});
        h.* = .{ .name = name, .value = &value };
    }
    var buf: [65600]u8 = undefined;
    const url = try server.url(&buf, path);
    try testing.expectEqual(@as(u16, 200), try fetch(url, .{ .known = .GET, .other = "REPORT" }, &headers, null, &.{}, false));
    server.finish();
    try testing.expectStringStartsWith(server.requests[0].items, "REPORT " ++ path ++ " HTTP/1.1\r\n");
}
