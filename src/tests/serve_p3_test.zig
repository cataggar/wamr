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
    // One thread wrote all 600 responses.
    try std.testing.expectEqual(1, adapter.response_writers.threadCount());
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

test "a request whose body has no known end gets 400, and the connection ends" {
    if (comptime !wamr.config.interp) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for ([_][]const u8{ @embedFile("serve_p3_body"), @embedFile("serve_p3_body-p2") }, [_]bool{ true, false }) |wasm, p3| {
        errdefer std.debug.print("{s}\n", .{if (p3) "WASI 0.3" else "WASI 0.2"});
        var fixture: Fixture = undefined;
        try fixture.initWith(wasm);
        defer fixture.deinit();
        const serve = if (p3) &Fixture.serve else &Fixture.serveP2;
        // `chunked` is not the last transfer coding, as Wasmtime refuses it.
        var output = serve(&fixture, "POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: identity\r\nContent-Length: 5\r\n\r\nhello" ++
            "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        defer output.deinit(gpa);
        const answer = output.getBufferContents();
        try std.testing.expect(std.mem.startsWith(u8, answer, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, answer, "Connection: close\r\n") != null);
        try std.testing.expectEqual(1, std.mem.count(u8, answer, "HTTP/1.1 "));
        // A chunked body, which both handlers get decoded.
        var chunked = serve(&fixture, "POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\nhello\r\n0\r\n\r\n");
        defer chunked.deinit(gpa);
        try std.testing.expect(std.mem.startsWith(u8, chunked.getBufferContents(), "HTTP/1.1 200 OK\r\n"));
    }
    // A chunked body with a `Content-Length` as well is answered, and nothing after it on the
    // connection: the request can be an attempt to smuggle the next one past a proxy.
    var fixture: Fixture = undefined;
    try fixture.initWith(@embedFile("serve_p3_body"));
    defer fixture.deinit();
    var output = fixture.serve("POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n5\r\nhello\r\n0\r\n\r\n" ++
        "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer output.deinit(gpa);
    const answer = output.getBufferContents();
    try std.testing.expect(std.mem.startsWith(u8, answer, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, answer, "Connection: close\r\n") != null);
    try std.testing.expectEqual(1, std.mem.count(u8, answer, "HTTP/1.1 "));
}

test "an HTTP/2 request with a field for one connection gets its stream reset, and the next one an answer" {
    if (comptime !wamr.config.interp) return error.SkipZigTest;
    const Answer = struct { u31, []const u8 };
    const bad: []const http2.HeaderField = &.{.{ .name = "transfer-encoding", .value = "chunked" }};
    const check: []const http2.HeaderField = &.{.{ .name = "x-check", .value = "yes" }};
    // As Wasmtime: RFC 9113 §8.2.2 makes such a request malformed. The DATA and the
    // header blocks that the client sent before it saw the reset are ignored (§5.1); the
    // blocks still change the HPACK table that the next request uses.
    const cases = [_]struct { first_good: bool, late: enum { data, trailers, headers }, expected: []const Answer }{
        .{ .first_good = false, .late = .data, .expected = &.{ .{ 1, "protocol_error" }, .{ 3, "200" } } },
        // The handler answers the second request of an instance with 500.
        .{ .first_good = true, .late = .data, .expected = &.{ .{ 1, "200" }, .{ 3, "protocol_error" }, .{ 5, "500" } } },
        .{ .first_good = false, .late = .trailers, .expected = &.{ .{ 1, "protocol_error" }, .{ 3, "200" } } },
        // Not trailers: pseudo-header fields, and the stream does not end.
        .{ .first_good = false, .late = .headers, .expected = &.{ .{ 1, "protocol_error" }, .{ 3, "200" } } },
    };
    for (cases) |case| {
        var fixture: Fixture = undefined;
        try fixture.init();
        defer fixture.deinit();
        const arena = fixture.arena.allocator();
        var wire: std.ArrayList(u8) = .empty;
        try wire.appendSlice(arena, http2.client_preface);
        try wire.appendSlice(arena, try http2.encodeSettings(arena, &.{}));
        var encoder = http2.Encoder.init(arena);
        var id: u31 = 1;
        if (case.first_good) {
            try wire.appendSlice(arena, try http2.encodeHeadersFrame(arena, id, try encoder.encodeRequestHeaders("GET", "http", "localhost", "/", &.{}), true, true));
            id += 2;
        }
        try wire.appendSlice(arena, try http2.encodeHeadersFrame(arena, id, try encoder.encodeRequestHeaders("POST", "http", "localhost", "/", bad), false, true));
        try wire.appendSlice(arena, try http2.encodeDataFrame(arena, id, "hello", case.late == .data));
        switch (case.late) {
            .data => {},
            .trailers => try wire.appendSlice(arena, try http2.encodeHeadersFrame(arena, id, try encoder.encodeTrailerHeaders(check), true, true)),
            .headers => try wire.appendSlice(arena, try http2.encodeHeadersFrame(arena, id, try encoder.encodeRequestHeaders("GET", "http", "localhost", "/", check), false, true)),
        }
        const next = try encoder.encodeRequestHeaders("GET", "http", "localhost", "/", if (case.late == .data) &.{} else check);
        try wire.appendSlice(arena, try http2.encodeHeadersFrame(arena, id + 2, next, true, true));
        var output = fixture.serve(wire.items);
        defer output.deinit(std.testing.allocator);

        var decoder = http2.Decoder.init(arena);
        var frames: std.ArrayList(Answer) = .empty;
        var rest = output.getBufferContents();
        while (rest.len > 0) {
            const header = http2.FrameHeader.decode(rest[0..http2.frame_header_len].*);
            const payload = rest[http2.frame_header_len..][0..header.length];
            rest = rest[http2.frame_header_len + payload.len ..];
            switch (header.frame_type) {
                .headers => try frames.append(arena, .{ header.stream_id, (try decoder.decodeHeaderList(payload)).items[0].value }),
                .rst_stream => try frames.append(arena, .{ header.stream_id, @tagName(try http2.decodeRstStream(payload, header.stream_id)) }),
                .goaway => try frames.append(arena, .{ 0, "goaway" }),
                else => {},
            }
        }
        try std.testing.expectEqualDeep(case.expected, frames.items);
    }
}

test "a connection that stays idle ends without an answer, and a request that stops gets 408" {
    if (comptime !wamr.config.interp or @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    const saved = adapter_mod.http_p3_keep_alive_idle_ms;
    adapter_mod.http_p3_keep_alive_idle_ms = 200;
    defer adapter_mod.http_p3_keep_alive_idle_ms = saved;
    var any: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
    var listener = try std.Io.net.IpAddress.listen(&any, io, .{ .kernel_backlog = 2 });
    defer listener.deinit(io);
    // A keep-alive request and nothing after it, then half a request.
    for ([_][]const u8{ "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n", "GET / HTTP/1.1\r\nHost: loc" }, [_][]const u8{ "HTTP/1.1 200 ", "HTTP/1.1 408 Request Timeout\r\n" }) |request, status| {
        errdefer std.debug.print("{s}\n", .{request});
        const client = try listener.socket.address.connect(io, .{ .mode = .stream });
        defer client.close(io);
        const accepted = try listener.accept(io);
        defer accepted.close(io);
        var write_buffer: [256]u8 = undefined;
        var writer = client.writer(io, &write_buffer);
        try writer.interface.writeAll(request);
        try writer.interface.flush();
        const server = try std.Thread.spawn(.{}, serveAndEnd, .{ &fixture, accepted });
        var read_buffer: [4096]u8 = undefined;
        var reader = client.reader(io, &read_buffer);
        const answer = reader.interface.allocRemaining(gpa, .unlimited);
        server.join();
        const bytes = try answer;
        defer gpa.free(bytes);
        try std.testing.expect(std.mem.startsWith(u8, bytes, status));
        try std.testing.expectEqual(1, std.mem.count(u8, bytes, "HTTP/1.1 "));
    }
}

/// Serve one connection as `wamr serve` does, and end it for the client.
fn serveAndEnd(fixture: *Fixture, accepted: std.Io.net.Stream) void {
    _ = adapter_mod.serveOneHttpConnectionP3(&fixture.adapter, fixture.inst, handler_name, accepted, null);
    accepted.shutdown(std.testing.io, .send) catch {};
}

/// `wamr serve` in a thread, until it has answered `max_requests`.
const Serving = struct {
    arena: std.heap.ArenaAllocator,
    component: wamr.component_types.Component,
    adapter: adapter_mod.WasiCliAdapter,
    options: adapter_mod.ServeHttpOptions,
    result: anyerror!void = {},
    thread: std.Thread,

    fn start(self: *Serving, wasm: []const u8, max_requests: usize, mode: wamr.http_poller.Mode) !void {
        const io = std.testing.io;
        self.arena = .init(std.testing.allocator);
        errdefer self.arena.deinit();
        self.component = try wamr.component_loader.load(wasm, self.arena.allocator());
        var any: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 } };
        var probe = try std.Io.net.IpAddress.listen(&any, io, .{});
        const address = probe.socket.address;
        probe.deinit(io);
        self.adapter = .init(std.testing.allocator);
        self.options = .{ .listen_address = address, .max_requests = max_requests, .connection_mode = mode };
        self.result = {};
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    fn run(self: *Serving) void {
        self.result = adapter_mod.serveLoadedHttpComponent(&self.component, self.arena.allocator(), &self.adapter, self.options, .{});
    }

    fn finish(self: *Serving) !void {
        self.thread.join();
        self.adapter.deinit();
        self.arena.deinit();
        try self.result;
    }

    fn connect(self: *const Serving) !std.Io.net.Stream {
        const io = std.testing.io;
        for (0..500) |_| {
            return self.options.listen_address.connect(io, .{ .mode = .stream }) catch {
                try io.sleep(.fromMilliseconds(10), .awake);
                continue;
            };
        }
        return error.ServerNotListening;
    }
};

fn sendAll(stream: std.Io.net.Stream, bytes: []const u8) !void {
    var writer = stream.writer(std.testing.io, &.{});
    try writer.interface.writeAll(bytes);
}

/// Read one answer, framed by its length or by chunks, from `stream` into `buffer`.
fn readAnswer(stream: std.Io.net.Stream, buffer: []u8, have: *usize) ![]const u8 {
    while (true) {
        if (std.mem.indexOf(u8, buffer[0..have.*], "\r\n\r\n")) |head_end| {
            const head = buffer[0..head_end];
            const end: ?usize = if (std.mem.indexOf(u8, head, "Transfer-Encoding: chunked") != null)
                if (std.mem.indexOfPos(u8, buffer[0..have.*], head_end, "\r\n0\r\n\r\n")) |at| at + 7 else null
            else if (std.mem.indexOf(u8, head, "Content-Length: ")) |at| length: {
                const digits = head[at + "Content-Length: ".len ..];
                const length = try std.fmt.parseInt(usize, digits[0 .. std.mem.indexOfScalar(u8, digits, '\r') orelse digits.len], 10);
                break :length if (have.* >= head_end + 4 + length) head_end + 4 + length else null;
            } else head_end + 4;
            if (end) |e| {
                const status = buffer[0..@min(e, 12)];
                std.mem.copyForwards(u8, buffer[0 .. have.* - e], buffer[e..have.*]);
                have.* -= e;
                return status;
            }
        }
        var dests = [_][]u8{buffer[have.*..]};
        const n = try wamr.net_io.read(std.testing.io, stream.socket.handle, &dests);
        if (n == 0) return error.EndOfStream;
        have.* += n;
    }
}

fn keepAliveRequests(serving: *const Serving, count: usize, result: *anyerror!void) void {
    result.* = keepAliveRequestsInner(serving, count);
}

fn keepAliveRequestsInner(serving: *const Serving, count: usize) !void {
    const stream = try serving.connect();
    defer stream.close(std.testing.io);
    var buffer: [4096]u8 = undefined;
    var have: usize = 0;
    for (0..count) |_| {
        try sendAll(stream, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        try std.testing.expectEqualStrings("HTTP/1.1 200", try readAnswer(stream, &buffer, &have));
    }
}

test "the server answers keep-alive clients while others idle, send half a request, or stop in a body" {
    if (comptime !wamr.config.interp) return error.SkipZigTest;
    const builtin = @import("builtin");
    const saved = adapter_mod.http_p3_keep_alive_idle_ms;
    adapter_mod.http_p3_keep_alive_idle_ms = 500;
    defer adapter_mod.http_p3_keep_alive_idle_ms = saved;
    for ([_][]const u8{ handler_wasm, @embedFile("serve_p3_body-p2") }, [_][]const u8{ "WASI 0.3", "WASI 0.2" }) |wasm, kind| {
        for ([_]wamr.http_poller.Mode{ .poll, .threads }) |mode| {
            if (builtin.os.tag == .windows and mode == .poll) continue;
            errdefer std.debug.print("{s}, {s}\n", .{ kind, @tagName(mode) });
            var serving: Serving = undefined;
            const clients = 6;
            const each = 20;
            // The body that stops is one more request: it gets 408. Windows has no
            // time limit for reads, so there it would hold the server.
            const stops = builtin.os.tag != .windows;
            try serving.start(wasm, clients * each + @as(usize, @intFromBool(stops)), mode);
            const idle = try serving.connect();
            const half = try serving.connect();
            var waiting = true;
            defer if (waiting) for ([_]std.Io.net.Stream{ idle, half }) |stream| stream.close(std.testing.io);
            try sendAll(half, "GET / HTTP/1.1\r\nHost: loc");
            const stopped = if (stops) try serving.connect() else undefined;
            defer if (stops) stopped.close(std.testing.io);
            if (stops) try sendAll(stopped, "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n\r\nabc");
            const start = std.Io.Clock.awake.now(std.testing.io);
            var results: [clients]anyerror!void = @splat({});
            var threads: [clients]std.Thread = undefined;
            for (&threads, &results) |*thread, *result| thread.* = try std.Thread.spawn(.{}, keepAliveRequests, .{ &serving, each, result });
            for (threads) |thread| thread.join();
            const took = start.durationTo(std.Io.Clock.awake.now(std.testing.io)).nanoseconds;
            for (results) |result| try result;
            if (stops) {
                var buffer: [512]u8 = undefined;
                var have: usize = 0;
                try std.testing.expectEqualStrings("HTTP/1.1 408", try readAnswer(stopped, &buffer, &have));
            }
            // Windows cannot wake a thread that waits in a read (`Poller.stop`).
            if (builtin.os.tag == .windows) {
                for ([_]std.Io.net.Stream{ idle, half }) |stream| stream.close(std.testing.io);
                waiting = false;
            }
            // The server stops after the last answer, and ends the other connections.
            try serving.finish();
            try std.testing.expect(took < 5 * std.time.ns_per_s);
        }
    }
}
