//! `wamr serve`: one instance answers many requests, and HTTP/1.0 clients get bodies
//! that they can read.

const std = @import("std");
const wamr = @import("wamr");

const adapter_mod = wamr.wasi_cli_adapter;
const http2 = adapter_mod.http2;
const streams = wamr.wasi_p2_streams;
const instance_mod = wamr.component_instance;
const HttpInstance = wamr.component_http_instance.HttpInstance;

const handler_wasm = @embedFile("serve_p3_handler");
const handler_name = "wasi:http/handler@0.3.0/handle";
const p2_handler_name = "wasi:http/incoming-handler@0.2.6/handle";

test "a serve instance uses the memory of the requests that it answered again" {
    if (comptime !wamr.config.interp) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const component = try wamr.component_loader.load(handler_wasm, arena.allocator());
    var adapter: adapter_mod.WasiCliAdapter = .init(gpa);
    defer adapter.deinit();
    const listen: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
    var served = try HttpInstance.init(&component, &adapter, .{ .listen_address = listen }, .{});
    defer served.deinit(&adapter);

    const request = "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const requests: [50][request.len]u8 = @splat(request.*);
    var held: [12]usize = undefined;
    for (&held) |*bytes| {
        var input = streams.InputStream.fromBuffer(@ptrCast(&requests));
        var output = streams.OutputStream.toBuffer();
        defer output.deinit(gpa);
        adapter.serveOneHttpConnectionP3Stream(served.inst, handler_name, &input, &output);
        try std.testing.expectEqual(requests.len, std.mem.count(u8, output.getBufferContents(), "HTTP/1.1 200 OK\r\n"));
        bytes.* = served.heldBytes();
    }
    // The first requests fill the memory that every later one uses again.
    try std.testing.expect(std.mem.max(usize, held[6..]) <= std.mem.max(usize, held[0..6]));
}

const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    adapter: adapter_mod.WasiCliAdapter,
    providers: std.StringHashMapUnmanaged(instance_mod.ImportBinding) = .empty,
    inst: *instance_mod.ComponentInstance,

    fn init(self: *Fixture) !void {
        return self.initWith(handler_wasm);
    }

    fn initWith(self: *Fixture, wasm: []const u8) !void {
        const gpa = std.testing.allocator;
        self.* = .{ .arena = .init(gpa), .adapter = .init(gpa), .inst = undefined };
        errdefer {
            self.providers.deinit(gpa);
            self.adapter.deinit();
            self.arena.deinit();
        }
        const component = try self.arena.allocator().create(wamr.component_types.Component);
        component.* = try wamr.component_loader.load(wasm, self.arena.allocator());
        self.inst = try instance_mod.instantiate(component, gpa);
        errdefer self.inst.deinit();
        try adapter_mod.populateWasiProviders(&self.adapter, component, &self.providers);
        try self.inst.linkImports(self.providers);
    }

    fn deinit(self: *Fixture) void {
        wamr.http_message_ends.releaseInstance(&self.adapter, self.inst);
        self.inst.deinit();
        self.providers.deinit(std.testing.allocator);
        self.adapter.deinit();
        self.arena.deinit();
    }

    /// What the server answers to `wire`, which is all that a client sends.
    fn serve(self: *Fixture, wire: []const u8) streams.OutputStream {
        var input = streams.InputStream.fromBuffer(wire);
        var output = streams.OutputStream.toBuffer();
        self.adapter.serveOneHttpConnectionP3Stream(self.inst, handler_name, &input, &output);
        return output;
    }

    fn serveP2(self: *Fixture, wire: []const u8) streams.OutputStream {
        var input = streams.InputStream.fromBuffer(wire);
        var output = streams.OutputStream.toBuffer();
        self.adapter.serveOneHttpConnectionStream(self.inst, p2_handler_name, &input, &output);
        return output;
    }
};

test "an HTTP/2 client gets an answer if the response is invalid" {
    if (comptime !wamr.config.interp) return error.SkipZigTest;
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    const arena = fixture.arena.allocator();

    var wire: std.ArrayList(u8) = .empty;
    try wire.appendSlice(arena, http2.client_preface);
    try wire.appendSlice(arena, try http2.encodeSettings(arena, &.{}));
    var encoder = http2.Encoder.init(arena);
    for ([_]u31{ 1, 3, 5 }) |id| {
        const block = try encoder.encodeRequestHeaders("GET", "http", "localhost", "/", &.{});
        try wire.appendSlice(arena, try http2.encodeHeadersFrame(arena, id, block, true, true));
    }
    var output = fixture.serve(wire.items);
    defer output.deinit(std.testing.allocator);

    var decoder = http2.Decoder.init(arena);
    var answers: std.ArrayList(struct { u31, []const u8 }) = .empty;
    var rest = output.getBufferContents();
    while (rest.len > 0) {
        const header = http2.FrameHeader.decode(rest[0..http2.frame_header_len].*);
        const payload = rest[http2.frame_header_len..][0..header.length];
        rest = rest[http2.frame_header_len + payload.len ..];
        if (header.frame_type != .headers) continue;
        const fields = try decoder.decodeHeaderList(payload);
        try std.testing.expectEqualStrings(":status", fields.items[0].name);
        try answers.append(arena, .{ header.stream_id, fields.items[0].value });
    }
    try std.testing.expectEqualDeep(&[_]struct { u31, []const u8 }{ .{ 1, "200" }, .{ 3, "500" }, .{ 5, "200" } }, answers.items);
    try std.testing.expectEqual(0, fixture.inst.futures.count());
}

test "an HTTP/1.0 client gets a body of unknown length without chunks, and the connection ends" {
    if (comptime !wamr.config.interp) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for ([_][]const u8{ @embedFile("serve_p3_body"), @embedFile("serve_p3_body-p2") }, [_]bool{ true, false }) |wasm, p3| {
        errdefer std.debug.print("{s}\n", .{if (p3) "WASI 0.3" else "WASI 0.2"});
        var fixture: Fixture = undefined;
        try fixture.initWith(wasm);
        defer fixture.deinit();
        const serve = if (p3) &Fixture.serve else &Fixture.serveP2;
        {
            // The second request asks to keep the connection, which the body ends.
            var output = serve(&fixture, "GET / HTTP/1.0\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n" ++
                "GET / HTTP/1.0\r\nHost: localhost\r\n\r\n");
            defer output.deinit(gpa);
            const answer = output.getBufferContents();
            const head_end = (std.mem.indexOf(u8, answer, "\r\n\r\n") orelse return error.TestUnexpectedResult) + 4;
            const head = answer[0..head_end];
            try std.testing.expect(std.mem.startsWith(u8, head, "HTTP/1.1 200 OK\r\n"));
            try std.testing.expect(std.ascii.findIgnoreCase(head, "transfer-encoding") == null);
            try std.testing.expect(std.ascii.findIgnoreCase(head, "content-length") == null);
            try std.testing.expect(std.mem.indexOf(u8, head, "Connection: close\r\n") != null);
            try std.testing.expectEqualStrings("hello\n", answer[head_end..]);
        }
        {
            var output = serve(&fixture, "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            defer output.deinit(gpa);
            const answer = output.getBufferContents();
            try std.testing.expect(std.mem.indexOf(u8, answer, "Transfer-Encoding: chunked\r\n") != null);
            try std.testing.expect(std.mem.endsWith(u8, answer, "\r\n\r\n6\r\nhello\n\r\n0\r\n\r\n"));
        }
        // HTTP/1.0 has no transfer codings: a request with one is refused, and the connection
        // ends, as `wasmtime serve` does it.
        inline for (.{
            "POST / HTTP/1.0\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
            "POST / HTTP/1.0\r\nHost: localhost\r\nTransfer-Encoding: identity\r\nContent-Length: 5\r\nConnection: keep-alive\r\n\r\nhello",
        }) |request| {
            errdefer std.debug.print("{s}\n", .{request});
            var output = serve(&fixture, request ++ "GET / HTTP/1.0\r\nHost: localhost\r\n\r\n");
            defer output.deinit(gpa);
            const answer = output.getBufferContents();
            try std.testing.expect(std.mem.startsWith(u8, answer, "HTTP/1.1 400 Bad Request\r\n"));
            try std.testing.expect(std.mem.indexOf(u8, answer, "Connection: close\r\n") != null);
            try std.testing.expectEqual(1, std.mem.count(u8, answer, "HTTP/1.1 "));
        }
    }
    // A body of known length keeps it although its trailers are settled after the response,
    // and the connection stays for the next request.
    var fixture: Fixture = undefined;
    try fixture.initWith(@embedFile("serve_p3_length"));
    defer fixture.deinit();
    var output = fixture.serve("GET / HTTP/1.0\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n" ++
        "GET / HTTP/1.0\r\nHost: localhost\r\n\r\n");
    defer output.deinit(gpa);
    try std.testing.expectEqualStrings("HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: keep-alive\r\n\r\nhello\n" ++
        "HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nhello\n", output.getBufferContents());
}
