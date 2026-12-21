//! Shared zero-dependency WASI stdout, checksum, and anti-folding helpers for
//! pure-Zig `wasm32-wasi` benchmark fixtures.
const std = @import("std");

pub fn writeStdout(bytes: []const u8) void {
    var offset: usize = 0;
    while (offset < bytes.len) {
        var nwritten: usize = 0;
        const slice = bytes[offset..];
        const errno = std.os.wasi.fd_write(
            1,
            &.{.{ .base = slice.ptr, .len = slice.len }},
            1,
            &nwritten,
        );
        if (errno != .SUCCESS or nwritten == 0) break;
        offset += nwritten;
    }
}

pub fn printChecksum(comptime name: []const u8, value: u64) void {
    const hex = "0123456789abcdef";
    const prefix = name ++ " checksum=0x";
    var buf: [prefix.len + 17]u8 = undefined;
    @memcpy(buf[0..prefix.len], prefix);
    var pos: usize = prefix.len;
    var shift: u6 = 60;
    while (true) {
        buf[pos] = hex[@intCast((value >> shift) & 0xf)];
        pos += 1;
        if (shift == 0) break;
        shift -= 4;
    }
    buf[pos] = '\n';
    writeStdout(&buf);
}

pub inline fn blackBox(comptime T: type, value: T) T {
    var slot: T = value;
    const ptr: *volatile T = &slot;
    return ptr.*;
}

pub inline fn mix64(state: u64, value: u64) u64 {
    var h = state ^ (value +% 0x9e3779b97f4a7c15);
    h = (h ^ (h >> 30)) *% 0xbf58476d1ce4e5b9;
    h = (h ^ (h >> 27)) *% 0x94d049bb133111eb;
    return h ^ (h >> 31);
}
