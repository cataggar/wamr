//! Native Zig HTTP/1.1 mock endpoint servers for upstream wasi-testsuite
//! `servers` sidecar configurations (outbound `wasi:http/client` fixtures).
const std = @import("std");
const builtin = @import("builtin");
const fixture = @import("wasi_fixture_config.zig");
const Allocator = std.mem.Allocator;

const ECHO_HEADER_PREFIX = "x-echo-";
const TRAILER_HEADER_PREFIX = "x-trailer-";

const HeaderEntry = struct {
    name: []const u8,
    value: []const u8,
};

const ParsedRequest = struct {
    method: []const u8,
    path: []const u8,
    headers: []const HeaderEntry,
    body: []const u8,
    trailers: []const HeaderEntry,
};

const ListeningServer = struct {
    allocator: Allocator,
    io: std.Io,
    spec: fixture.Server,
    server: std.Io.net.Server,
    port: u16,
    stopping: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    fn serveLoop(self: *ListeningServer) void {
        while (!self.stopping.load(.acquire)) {
            var stream = self.server.accept(self.io) catch {
                if (self.stopping.load(.acquire)) break;
                continue;
            };
            if (self.stopping.load(.acquire)) {
                stream.close(self.io);
                break;
            }
            setConnectionReadTimeout(stream);
            handleConnection(self.allocator, self.io, stream, self.spec.endpoints);
        }
    }

    fn stop(self: *ListeningServer) void {
        self.stopping.store(true, .release);
        // Self-connect to wake blocking `accept` cleanly across platforms.
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port) };
        if (addr.connect(self.io, .{ .mode = .stream })) |wake| {
            wake.close(self.io);
        } else |_| {}
        if (self.thread) |t| {
            t.join();
            self.thread = null;
        }
        self.server.deinit(self.io);
    }
};

pub const ServerPool = struct {
    allocator: Allocator,
    io: std.Io,
    env_entries: std.ArrayList(fixture.Env) = .empty,
    listeners: std.ArrayList(*ListeningServer) = .empty,
    /// Bound, non-listening TCP sockets retained for `kind == .closed` servers:
    /// the kernel holds each port exclusively (no bind-close race) and replies
    /// with TCP RST (`ConnectionRefused`) to every incoming `connect()`.
    closed_sockets: std.ArrayList(std.Io.net.Socket) = .empty,

    pub fn init(allocator: Allocator, io: std.Io) ServerPool {
        return .{ .allocator = allocator, .io = io };
    }

    pub fn start(self: *ServerPool, specs: []const fixture.Server) !void {
        if (self.env_entries.items.len != 0 or specs.len == 0) return;
        try self.env_entries.ensureUnusedCapacity(self.allocator, specs.len);
        for (specs) |spec| {
            const env_name = try std.fmt.allocPrint(self.allocator, "HTTP_SERVER_{s}", .{spec.name});
            _ = std.ascii.upperString(env_name["HTTP_SERVER_".len..], spec.name);
            if (spec.kind == .closed) {
                const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
                const port: u16 = if (comptime !builtin.os.tag.isDarwin() and builtin.os.tag != .windows) blk: {
                    // Linux/BSD: retain a bound, non-listening socket so the
                    // kernel holds the port exclusively and sends immediate RST.
                    var sock = try addr.bind(self.io, .{ .mode = .stream });
                    var sock_owned = true;
                    errdefer if (sock_owned) sock.close(self.io);
                    const p = sock.address.getPort();
                    try self.closed_sockets.append(self.allocator, sock);
                    sock_owned = false;
                    break :blk p;
                } else blk: {
                    // macOS drops SYNs (Timeout) on bound-unlistening sockets;
                    // bind-and-release an ephemeral port so connect() gets RST.
                    var tmp = try addr.listen(self.io, .{});
                    const p = tmp.socket.address.getPort();
                    tmp.deinit(self.io);
                    break :blk p;
                };
                const val = try std.fmt.allocPrint(self.allocator, "127.0.0.1:{d}", .{port});
                self.env_entries.appendAssumeCapacity(.{ .name = env_name, .value = val });
                continue;
            }
            const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
            var server = try addr.listen(self.io, .{ .kernel_backlog = 64 });
            var server_owned = true;
            errdefer if (server_owned) server.deinit(self.io);
            const port = server.socket.address.getPort();
            const val = try std.fmt.allocPrint(self.allocator, "127.0.0.1:{d}", .{port});
            const listener = try self.allocator.create(ListeningServer);
            var listener_owned = true;
            errdefer if (listener_owned) self.allocator.destroy(listener);
            listener.* = .{
                .allocator = self.allocator,
                .io = self.io,
                .spec = spec,
                .server = server,
                .port = port,
            };
            server_owned = false;
            try self.listeners.append(self.allocator, listener);
            listener_owned = false;
            errdefer {
                _ = self.listeners.pop();
                listener.server.deinit(self.io);
                self.allocator.destroy(listener);
            }
            listener.thread = try std.Thread.spawn(.{}, ListeningServer.serveLoop, .{listener});
            self.env_entries.appendAssumeCapacity(.{ .name = env_name, .value = val });
        }
    }

    pub fn deinit(self: *ServerPool) void {
        for (self.listeners.items) |listener| {
            listener.stop();
            self.allocator.destroy(listener);
        }
        for (self.closed_sockets.items) |*sock| {
            sock.close(self.io);
        }
        self.closed_sockets.deinit(self.allocator);
        self.listeners.deinit(self.allocator);
        self.env_entries.deinit(self.allocator);
    }
};

fn readMore(io: std.Io, stream: std.Io.net.Stream, buf: *std.ArrayList(u8), allocator: Allocator) !usize {
    var tmp: [4096]u8 = undefined;
    var r = stream.reader(io, &.{});
    var slices = [_][]u8{&tmp};
    const n = r.interface.readVec(&slices) catch |err| switch (err) {
        error.EndOfStream => return 0,
        else => return err,
    };
    if (n > 0) try buf.appendSlice(allocator, tmp[0..n]);
    return n;
}

fn readLineFromBuf(
    io: std.Io,
    stream: std.Io.net.Stream,
    buf: *std.ArrayList(u8),
    pos: *usize,
    allocator: Allocator,
) !?[]const u8 {
    while (true) {
        if (std.mem.indexOfScalarPos(u8, buf.items, pos.*, '\n')) |nl| {
            const line = buf.items[pos.* .. nl + 1];
            pos.* = nl + 1;
            return line;
        }
        const n = try readMore(io, stream, buf, allocator);
        if (n == 0) {
            if (pos.* < buf.items.len) {
                const line = buf.items[pos.*..];
                pos.* = buf.items.len;
                return line;
            }
            return null;
        }
    }
}

fn readExactFromBuf(
    io: std.Io,
    stream: std.Io.net.Stream,
    buf: *std.ArrayList(u8),
    pos: *usize,
    count: usize,
    allocator: Allocator,
) ![]const u8 {
    while (buf.items.len - pos.* < count) {
        const n = try readMore(io, stream, buf, allocator);
        if (n == 0) break;
    }
    const avail = @min(count, buf.items.len - pos.*);
    const slice = buf.items[pos.* .. pos.* + avail];
    pos.* += avail;
    return slice;
}

fn parseRequest(allocator: Allocator, io: std.Io, stream: std.Io.net.Stream) !?ParsedRequest {
    var buf: std.ArrayList(u8) = .empty;
    var pos: usize = 0;

    const req_line_raw = (try readLineFromBuf(io, stream, &buf, &pos, allocator)) orelse return null;
    const req_line = std.mem.trimEnd(u8, req_line_raw, "\r\n");
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = try allocator.dupe(u8, parts.next() orelse return null);
    const path = try allocator.dupe(u8, parts.next() orelse return null);

    var headers: std.ArrayList(HeaderEntry) = .empty;
    var is_chunked = false;
    var content_length: usize = 0;
    while (try readLineFromBuf(io, stream, &buf, &pos, allocator)) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r\n");
        if (line.len == 0) break;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const raw_name = std.mem.trim(u8, line[0..colon], " \t");
        const raw_val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        const lower_name = try allocator.alloc(u8, raw_name.len);
        _ = std.ascii.lowerString(lower_name, raw_name);
        const val_copy = try allocator.dupe(u8, raw_val);
        try headers.append(allocator, .{ .name = lower_name, .value = val_copy });
        if (std.mem.eql(u8, lower_name, "transfer-encoding")) {
            const low_val = try allocator.alloc(u8, val_copy.len);
            _ = std.ascii.lowerString(low_val, val_copy);
            if (std.mem.indexOf(u8, low_val, "chunked") != null) is_chunked = true;
        } else if (std.mem.eql(u8, lower_name, "content-length")) {
            content_length = std.fmt.parseInt(usize, val_copy, 10) catch 0;
        }
    }

    var body: std.ArrayList(u8) = .empty;
    var trailers: std.ArrayList(HeaderEntry) = .empty;
    if (is_chunked) {
        while (try readLineFromBuf(io, stream, &buf, &pos, allocator)) |size_line_raw| {
            const size_line = std.mem.trimEnd(u8, size_line_raw, "\r\n");
            const semi = std.mem.indexOfScalar(u8, size_line, ';') orelse size_line.len;
            const hex_str = std.mem.trim(u8, size_line[0..semi], " \t");
            const size = std.fmt.parseInt(usize, hex_str, 16) catch break;
            if (size == 0) break;
            const chunk = try readExactFromBuf(io, stream, &buf, &pos, size, allocator);
            try body.appendSlice(allocator, chunk);
            _ = try readExactFromBuf(io, stream, &buf, &pos, 2, allocator); // CRLF
        }
        while (try readLineFromBuf(io, stream, &buf, &pos, allocator)) |tline_raw| {
            const tline = std.mem.trimEnd(u8, tline_raw, "\r\n");
            if (tline.len == 0) break;
            const colon = std.mem.indexOfScalar(u8, tline, ':') orelse continue;
            const raw_name = std.mem.trim(u8, tline[0..colon], " \t");
            const raw_val = std.mem.trim(u8, tline[colon + 1 ..], " \t");
            const lower_name = try allocator.alloc(u8, raw_name.len);
            _ = std.ascii.lowerString(lower_name, raw_name);
            const val_copy = try allocator.dupe(u8, raw_val);
            try trailers.append(allocator, .{ .name = lower_name, .value = val_copy });
        }
    } else if (content_length > 0) {
        const bytes = try readExactFromBuf(io, stream, &buf, &pos, content_length, allocator);
        try body.appendSlice(allocator, bytes);
    }

    return .{
        .method = method,
        .path = path,
        .headers = try headers.toOwnedSlice(allocator),
        .body = try body.toOwnedSlice(allocator),
        .trailers = try trailers.toOwnedSlice(allocator),
    };
}

fn statusPhrase(status: i64) []const u8 {
    return switch (status) {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        418 => "I'm a teapot",
        500 => "Internal Server Error",
        else => "OK",
    };
}

fn writeAll(io: std.Io, stream: std.Io.net.Stream, data: []const u8) !void {
    var w = stream.writer(io, &.{});
    try w.interface.writeAll(data);
    try w.interface.flush();
}

fn handleConnection(
    parent_allocator: Allocator,
    io: std.Io,
    stream: std.Io.net.Stream,
    endpoints: []const fixture.Endpoint,
) void {
    defer stream.close(io);
    var arena = std.heap.ArenaAllocator.init(parent_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const req = (parseRequest(allocator, io, stream) catch return) orelse return;
    var matched: ?fixture.Endpoint = null;
    for (endpoints) |ep| {
        if (std.ascii.eqlIgnoreCase(ep.method, req.method) and std.mem.eql(u8, ep.path, req.path)) {
            matched = ep;
            break;
        }
    }

    var out: std.ArrayList(u8) = .empty;
    const is_head = std.ascii.eqlIgnoreCase(req.method, "HEAD");

    if (matched == null) {
        out.appendSlice(allocator, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch return;
    } else switch (matched.?.mode) {
        .echo_body => {
            const head = std.fmt.allocPrint(
                allocator,
                "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
                .{req.body.len},
            ) catch return;
            out.appendSlice(allocator, head) catch return;
            if (!is_head) out.appendSlice(allocator, req.body) catch return;
        },
        .echo_headers => {
            out.appendSlice(allocator, "HTTP/1.1 200 OK\r\n") catch return;
            out.appendSlice(allocator, std.fmt.allocPrint(allocator, "x-request-method: {s}\r\n", .{req.method}) catch return) catch return;
            out.appendSlice(allocator, std.fmt.allocPrint(allocator, "x-request-path: {s}\r\n", .{req.path}) catch return) catch return;
            for (req.headers) |h| {
                out.appendSlice(allocator, std.fmt.allocPrint(allocator, "{s}{s}: {s}\r\n", .{ ECHO_HEADER_PREFIX, h.name, h.value }) catch return) catch return;
            }
            for (req.trailers) |t| {
                out.appendSlice(allocator, std.fmt.allocPrint(allocator, "{s}{s}: {s}\r\n", .{ TRAILER_HEADER_PREFIX, t.name, t.value }) catch return) catch return;
            }
            out.appendSlice(allocator, "Content-Length: 0\r\nConnection: close\r\n\r\n") catch return;
        },
        .static => {
            const resp = matched.?.response orelse fixture.EndpointResponse{};
            out.appendSlice(allocator, std.fmt.allocPrint(allocator, "HTTP/1.1 {d} {s}\r\n", .{ resp.status, statusPhrase(resp.status) }) catch return) catch return;
            for (resp.headers) |h| {
                out.appendSlice(allocator, std.fmt.allocPrint(allocator, "{s}: {s}\r\n", .{ h.name, h.value }) catch return) catch return;
            }
            if (resp.chunks) |chunks| {
                out.appendSlice(allocator, "Transfer-Encoding: chunked\r\n") catch return;
                if (resp.trailers.len > 0) {
                    out.appendSlice(allocator, "Trailer: ") catch return;
                    for (resp.trailers, 0..) |t, i| {
                        if (i > 0) out.appendSlice(allocator, ", ") catch return;
                        out.appendSlice(allocator, t.name) catch return;
                    }
                    out.appendSlice(allocator, "\r\n") catch return;
                }
                out.appendSlice(allocator, "Connection: close\r\n\r\n") catch return;
                if (!is_head) {
                    for (chunks) |chunk| {
                        out.appendSlice(allocator, std.fmt.allocPrint(allocator, "{x}\r\n", .{chunk.len}) catch return) catch return;
                        out.appendSlice(allocator, chunk) catch return;
                        out.appendSlice(allocator, "\r\n") catch return;
                    }
                    out.appendSlice(allocator, "0\r\n") catch return;
                    for (resp.trailers) |t| {
                        out.appendSlice(allocator, std.fmt.allocPrint(allocator, "{s}: {s}\r\n", .{ t.name, t.value }) catch return) catch return;
                    }
                    out.appendSlice(allocator, "\r\n") catch return;
                }
            } else {
                out.appendSlice(allocator, std.fmt.allocPrint(allocator, "Content-Length: {d}\r\nConnection: close\r\n\r\n", .{resp.body.len}) catch return) catch return;
                if (!is_head) out.appendSlice(allocator, resp.body) catch return;
            }
        },
    }

    writeAll(io, stream, out.items) catch {};
}

fn setConnectionReadTimeout(stream: std.Io.net.Stream) void {
    if (comptime builtin.os.tag == .windows) {
        const ws2 = std.os.windows.ws2_32;
        const timeout_ms: u32 = 2000;
        const bytes = std.mem.asBytes(&timeout_ms);
        _ = ws2.setsockopt(stream.socket.handle, ws2.SOL.SOCKET, ws2.SO.RCVTIMEO, bytes.ptr, @intCast(bytes.len));
        _ = ws2.setsockopt(stream.socket.handle, ws2.SOL.SOCKET, ws2.SO.SNDTIMEO, bytes.ptr, @intCast(bytes.len));
        return;
    }
    const tv = std.posix.timeval{ .sec = 2, .usec = 0 };
    std.posix.setsockopt(
        stream.socket.handle,
        std.posix.SOL.SOCKET,
        std.posix.SO.RCVTIMEO,
        std.mem.asBytes(&tv),
    ) catch {};
    std.posix.setsockopt(
        stream.socket.handle,
        std.posix.SOL.SOCKET,
        std.posix.SO.SNDTIMEO,
        std.mem.asBytes(&tv),
    ) catch {};
}

test "closed mock server retains bound port exclusively and refuses connections" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const io = std.testing.io;

    var pool = ServerPool.init(alloc, io);
    defer pool.deinit();

    const specs = [_]fixture.Server{
        .{ .name = "dead", .kind = .closed, .endpoints = &.{} },
    };
    try pool.start(&specs);
    try std.testing.expectEqual(@as(usize, 1), pool.env_entries.items.len);
    try std.testing.expectEqualStrings("HTTP_SERVER_DEAD", pool.env_entries.items[0].name);
    const val = pool.env_entries.items[0].value;
    const colon = std.mem.lastIndexOfScalar(u8, val, ':').?;
    const port = try std.fmt.parseInt(u16, val[colon + 1 ..], 10);

    // 1. Connecting to the reserved port must deterministically fail with ConnectionRefused.
    const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    try std.testing.expectError(error.ConnectionRefused, addr.connect(io, .{ .mode = .stream }));

    // 2. On Linux/BSD, the retained bound socket blocks another process from stealing the port.
    if (comptime !builtin.os.tag.isDarwin() and builtin.os.tag != .windows) {
        try std.testing.expectError(error.AddressInUse, addr.bind(io, .{ .mode = .stream }));
    }
}
