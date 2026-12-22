//! `wamr serve --addr <ip:port>` bind-address parsing.

const std = @import("std");

/// Parse a `--addr <ip:port>` bind spec into an `IpAddress`. Matches
/// `wasmtime serve --addr`: an IP literal + port (no hostname
/// resolution). IPv6 is bracketed, e.g. `[::1]:8080`.
pub fn parse(spec: []const u8) !std.Io.net.IpAddress {
    if (spec.len == 0) return error.InvalidAddress;

    var host: []const u8 = undefined;
    var port_text: []const u8 = undefined;
    if (spec[0] == '[') {
        const close = std.mem.indexOfScalar(u8, spec, ']') orelse return error.InvalidAddress;
        if (close + 1 >= spec.len or spec[close + 1] != ':') return error.InvalidAddress;
        host = spec[1..close];
        port_text = spec[close + 2 ..];
    } else {
        var colon: ?usize = null;
        var i = spec.len;
        while (i > 0) {
            i -= 1;
            if (spec[i] == ':') {
                colon = i;
                break;
            }
        }
        const c = colon orelse return error.InvalidAddress;
        host = spec[0..c];
        port_text = spec[c + 1 ..];
    }

    if (host.len == 0 or port_text.len == 0) return error.InvalidAddress;
    const port = try std.fmt.parseInt(u16, port_text, 10);
    return std.Io.net.IpAddress.parse(host, port);
}

test "parse accepts ipv4/ipv6 literals and rejects junk" {
    const a = try parse("127.0.0.1:8080");
    try std.testing.expectEqual(@as(u16, 8080), a.getPort());
    const eph = try parse("127.0.0.1:0");
    try std.testing.expectEqual(@as(u16, 0), eph.getPort());
    const v6 = try parse("[::1]:8080");
    try std.testing.expectEqual(@as(u16, 8080), v6.getPort());
    try std.testing.expectError(error.InvalidAddress, parse(""));
    try std.testing.expectError(error.InvalidAddress, parse("127.0.0.1"));
    try std.testing.expectError(error.InvalidAddress, parse(":8080"));
}
