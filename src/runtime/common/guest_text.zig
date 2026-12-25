//! Names from a module in messages.
//!
//! A module chooses its names, so they can hold control characters and be of any
//! length. Every message that shows one goes through `guestText`.

const std = @import("std");

const max_len = 128;

pub const GuestText = struct {
    bytes: []const u8,

    pub fn format(self: GuestText, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try std.zig.stringEscape(self.bytes[0..@min(self.bytes.len, max_len)], writer);
        if (self.bytes.len > max_len) try writer.writeAll("...");
    }
};

/// Format with `{f}`: escaped, and cut off after 128 bytes.
pub fn guestText(bytes: []const u8) GuestText {
    return .{ .bytes = bytes };
}

test "guestText: control characters are escaped and long names are cut off" {
    const testing = std.testing;
    try testing.expectFmt("wasi:http/types@0.2.6", "{f}", .{guestText("wasi:http/types@0.2.6")});
    try testing.expectFmt("a\\n\\x1b[2Jb", "{f}", .{guestText("a\n\x1b[2Jb")});
    const longest: [max_len]u8 = @splat('x');
    try testing.expectFmt(&longest, "{f}", .{guestText(&longest)});
    try testing.expectFmt(&longest ++ "...", "{f}", .{guestText(&longest ++ "y")});
}
