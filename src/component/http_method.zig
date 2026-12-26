//! The method of an outgoing request, including one that `std.http.Method`
//! does not know (`method.other` of `wasi:http`).
//!
//! `std.http.Client` writes the request line first, into the buffer of the
//! connection's writer, and sends nothing before a flush while that buffer
//! holds the whole head. A request with a method of its own is therefore
//! written as `GET` into a buffer large enough for any head and its token
//! replaces `GET` before the head is flushed.
const std = @import("std");

pub const Method = struct {
    /// What `std.http.Client` writes and how it reads the response; `GET`
    /// when `other` is set.
    known: std.http.Method,
    /// The token of `method.other`, sent instead of `known`.
    other: ?[]const u8 = null,

    /// The `wasi:http` `method` case `disc` (0 = get ... 8 = patch,
    /// 9 = other with text `other`).
    pub fn fromWit(disc: u32, other: ?[]const u8) Method {
        return switch (disc) {
            0 => .{ .known = .GET },
            1 => .{ .known = .HEAD },
            2 => .{ .known = .POST },
            3 => .{ .known = .PUT },
            4 => .{ .known = .DELETE },
            5 => .{ .known = .CONNECT },
            6 => .{ .known = .OPTIONS },
            7 => .{ .known = .TRACE },
            8 => .{ .known = .PATCH },
            else => .{ .known = .GET, .other = other },
        };
    }

    /// The write buffer each connection needs so that the head of a
    /// request to a URL of at most `uri_bytes` bytes with `headers` is not
    /// sent before `replace` ran, or null when `std.http.Client` writes
    /// the method itself. Percent-encoding can triple the target and the
    /// host, and basic authorization from the URL adds a base64 copy.
    /// A head that could need more than `max_head_bytes` is refused.
    pub fn headBufferSize(m: Method, uri_bytes: usize, headers: []const std.http.Header) HeadError!?usize {
        const token = m.other orelse return null;
        const target = std.math.mul(usize, 8, uri_bytes) catch return error.HttpRequestUriTooLong;
        var size = std.math.add(usize, token.len + 1024, target) catch return error.HttpRequestUriTooLong;
        if (size > max_head_bytes) return error.HttpRequestUriTooLong;
        for (headers) |h| {
            size += h.name.len + h.value.len + 4;
            if (size > max_head_bytes) return error.HttpRequestHeaderTooLarge;
        }
        return size;
    }
};

/// The largest buffer for the head of a request with a method of its own.
/// Wasmtime never sends a head near this size: its `set-path-with-query`
/// refuses more than 65,534 bytes (the limit of the `http` crate) and its
/// fields hold 128 KiB by default.
pub const max_head_bytes: usize = 1 << 20;

pub const HeadError = error{ HttpRequestUriTooLong, HttpRequestHeaderTooLarge };

pub const ReplaceError = error{HttpHeadNotBuffered};
pub const SendError = std.Io.Writer.Error || ReplaceError;

/// Replaces the `GET` that `std.http.Client` wrote at `start` of `w`'s
/// buffer by `token`.
pub fn replace(w: *std.Io.Writer, start: usize, token: []const u8) ReplaceError!void {
    const placeholder = "GET";
    if (w.end < start + placeholder.len + 1 or !std.mem.startsWith(u8, w.buffer[start..w.end], placeholder ++ " "))
        return error.HttpHeadNotBuffered;
    const rest_len = w.end - start - placeholder.len;
    const end = start + token.len + rest_len;
    if (end > w.buffer.len) return error.HttpHeadNotBuffered;
    const rest = w.buffer[start + placeholder.len .. w.end];
    const dest = w.buffer[start + token.len .. end];
    @memmove(dest, rest);
    @memcpy(w.buffer[start..][0..token.len], token);
    w.end = end;
}

/// `Request.sendBodiless`, sending `other` as the method when set.
pub fn sendBodiless(req: *std.http.Client.Request, other: ?[]const u8) SendError!void {
    const token = other orelse return req.sendBodiless();
    const w = req.connection.?.writer();
    const start = w.end;
    try req.sendBodilessUnflushed();
    try replace(w, start, token);
    try req.connection.?.flush();
}

/// `Request.sendBodyUnflushed`, sending `other` as the method when set.
pub fn sendBodyUnflushed(req: *std.http.Client.Request, buffer: []u8, other: ?[]const u8) SendError!std.http.BodyWriter {
    const w = req.connection.?.writer();
    const start = w.end;
    const body = try req.sendBodyUnflushed(buffer);
    if (other) |token| try replace(w, start, token);
    return body;
}

test "http method: replace the placeholder by a longer or shorter token" {
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.writeAll("GET / HTTP/1.1\r\n\r\n");
    try replace(&w, 0, "PROPFIND");
    try std.testing.expectEqualStrings("PROPFIND / HTTP/1.1\r\n\r\n", w.buffered());

    w = .fixed(&buf);
    try w.writeAll("xGET /a HTTP/1.1\r\n");
    try replace(&w, 1, "M");
    try std.testing.expectEqualStrings("xM /a HTTP/1.1\r\n", w.buffered());
}

test "http method: refuse to patch a head that is not in the buffer" {
    var buf: [20]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.writeAll("GET / HTTP/1.1\r\n");
    try std.testing.expectError(error.HttpHeadNotBuffered, replace(&w, 0, "LONGERTHANTHEBUFFER"));
    try std.testing.expectError(error.HttpHeadNotBuffered, replace(&w, 1, "PUT"));
}
