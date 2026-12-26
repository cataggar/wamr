//! End-to-end smoke driver for `examples/zig-http`.
//!
//! Spawns `<wamr> serve --precompiled-manifest <manifest>
//! --addr=127.0.0.1:<port> <component.wasm>` as a subprocess and verifies
//! the canonical HTTP-tutorial behaviour:
//!
//!   GET /         -> 200 "Hello, world!\n"
//!   GET /missing  -> 404 ""
//!
//! Usage: `component-http-smoke-driver <wamr> <manifest> <component.wasm> <port>`
//!
//! Exit 0 on success; non-zero (with a message on stderr) on any
//! mismatch or RPC failure.

const std = @import("std");
const client = @import("client");

const usage = "usage: component-http-smoke-driver <wamr> <manifest> <component.wasm> <port>\n";

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 5) {
        std.debug.print(usage, .{});
        std.process.exit(2);
    }
    const port = std.fmt.parseInt(u16, args[4], 10) catch |err| {
        std.debug.print("invalid port '{s}': {t}\n", .{ args[4], err });
        std.process.exit(2);
    };
    var server = try client.Server.start(init.io, init.gpa, args[1], args[2], args[3], port);
    defer server.stop();
    var buffer: [4096]u8 = undefined;

    {
        const response = try server.fetch("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n", &buffer);
        try client.expectStatus(response, 200);
        try client.expectBody(response, "Hello, world!\n");
    }
    {
        const response = try server.fetch("GET /missing HTTP/1.1\r\nHost: localhost\r\n\r\n", &buffer);
        try client.expectStatus(response, 404);
        try client.expectBody(response, "");
    }
}
