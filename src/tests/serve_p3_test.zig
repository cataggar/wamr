//! `wamr serve` with a WASI P3 handler: one instance answers many requests.

const std = @import("std");
const wamr = @import("wamr");

const adapter_mod = wamr.wasi_cli_adapter;
const streams = wamr.wasi_p2_streams;
const HttpInstance = wamr.component_http_instance.HttpInstance;

const handler_wasm = @embedFile("serve_p3_handler");
const handler_name = "wasi:http/handler@0.3.0/handle";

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
