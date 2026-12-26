//! End-to-end smoke driver for `examples/zig-http-petstore`.
//!
//! Spawns `<wamr> serve --precompiled-manifest <manifest>
//! --addr=127.0.0.1:<port> <component.wasm>` as a subprocess and verifies
//! the TypeSpec petstore API behaviour:
//!
//!   GET    /pets          -> 200, JSON list containing "Fluffy" + "Rex"
//!   GET    /pets/1        -> 200 {"name":"Fluffy","tag":"cat","age":3}
//!   GET    /pets/99       -> 404 Error ("code":404)
//!   POST   /pets          -> 200, echoes the created pet
//!   GET    /pets/1/toys   -> 200, JSON list containing "Ball"
//!   DELETE /pets/2        -> 200 (empty body)
//!
//! Mirrors `tests/component-http-smoke/driver.zig` (the zig-http
//! driver). Exit 0 on success; non-zero (with a message on stderr) on
//! any mismatch or RPC failure.
//!
//! Usage: `component-http-petstore-smoke-driver <wamr> <manifest> <component.wasm> <port>`

const std = @import("std");
const client = @import("client");

const usage = "usage: component-http-petstore-smoke-driver <wamr> <manifest> <component.wasm> <port>\n";

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 5) {
        std.debug.print(usage, .{});
        std.process.exit(2);
    }
    const port = std.fmt.parseInt(u16, args[4], 10) catch |err| {
        std.debug.print("invalid port '{s}': {t}\n", .{ args[4], err });
        std.process.exit(2);
    };
    var server = try client.Server.start(init.io, allocator, args[1], args[2], args[3], port);
    defer server.stop();

    // ── GET /pets -> 200, list with both seeded pets ──────────────
    {
        var buf: [4096]u8 = undefined;
        const resp = try server.fetch("GET /pets HTTP/1.1\r\nHost: localhost\r\n\r\n", &buf);
        try client.expectStatus(resp, 200);
        try client.expectBodyContains(resp, "\"Fluffy\"");
        try client.expectBodyContains(resp, "\"Rex\"");
    }

    // ── GET /pets/1 -> 200 exact Pet ──────────────────────────────
    {
        var buf: [4096]u8 = undefined;
        const resp = try server.fetch("GET /pets/1 HTTP/1.1\r\nHost: localhost\r\n\r\n", &buf);
        try client.expectStatus(resp, 200);
        try client.expectBody(resp, "{\"name\":\"Fluffy\",\"tag\":\"cat\",\"age\":3}");
    }

    // ── GET /pets/99 -> 404 Error ─────────────────────────────────
    {
        var buf: [4096]u8 = undefined;
        const resp = try server.fetch("GET /pets/99 HTTP/1.1\r\nHost: localhost\r\n\r\n", &buf);
        try client.expectStatus(resp, 404);
        try client.expectBodyContains(resp, "\"code\":404");
    }

    // ── POST /pets -> 200, echoes created pet ─────────────────────
    {
        var buf: [4096]u8 = undefined;
        const body = "{\"name\":\"Buddy\",\"tag\":\"dog\",\"age\":2}";
        const req = try std.fmt.allocPrint(
            allocator,
            "POST /pets HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer allocator.free(req);
        const resp = try server.fetch(req, &buf);
        try client.expectStatus(resp, 200);
        try client.expectBody(resp, "{\"name\":\"Buddy\",\"tag\":\"dog\",\"age\":2}");
    }

    // ── GET /pets/1/toys -> 200, list with "Ball" ─────────────────
    {
        var buf: [4096]u8 = undefined;
        const resp = try server.fetch("GET /pets/1/toys HTTP/1.1\r\nHost: localhost\r\n\r\n", &buf);
        try client.expectStatus(resp, 200);
        try client.expectBodyContains(resp, "\"Ball\"");
    }

    // ── GET /pets/1/toys?nameFilter=Mouse -> 200, only "Mouse" ────
    {
        var buf: [4096]u8 = undefined;
        const resp = try server.fetch("GET /pets/1/toys?nameFilter=Mouse HTTP/1.1\r\nHost: localhost\r\n\r\n", &buf);
        try client.expectStatus(resp, 200);
        try client.expectBodyContains(resp, "\"Mouse\"");
        try client.expectBodyExcludes(resp, "\"Ball\"");
    }

    // ── DELETE /pets/2 -> 200 (empty body) ────────────────────────
    {
        var buf: [4096]u8 = undefined;
        const resp = try server.fetch("DELETE /pets/2 HTTP/1.1\r\nHost: localhost\r\n\r\n", &buf);
        try client.expectStatus(resp, 200);
        try client.expectBody(resp, "");
    }
}
