//! Bulk-memory benchmark exercising dynamic-length overlapping @memmove (memory.copy)
//! and @memset (memory.fill) to directly track wazig-dev/zamr#1139.
const guest = @import("guest.zig");

const buf_len: usize = 256 * 1024;
var buf: [buf_len]u8 = undefined;

noinline fn copyRegion(dst: []u8, src: []const u8) void {
    @memmove(dst, src);
}

noinline fn fillRegion(dst: []u8, value: u8) void {
    @memset(dst, value);
}

export fn _start() void {
    const iters = guest.blackBox(u32, 3000);
    const large_len = guest.blackBox(usize, 192 * 1024);
    const med_len = guest.blackBox(usize, 4 * 1024);
    const fill_len = guest.blackBox(usize, 32 * 1024);

    for (&buf, 0..) |*slot, i| {
        slot.* = @truncate((i * 31 + 17) & 0xff);
    }

    var checksum: u64 = 0x1139_c097_0000_0001;
    var iter: u32 = 0;
    while (iter < iters) : (iter += 1) {
        const shift: usize = 17 + ((@as(usize, iter) * 97) & 4095);
        const fill_off: usize = (@as(usize, iter) * 251) & (buf_len - fill_len - 1);
        const fill_byte: u8 = @truncate(iter *% 19 +% 7);

        // memory.fill on dynamic offset/length
        fillRegion(buf[fill_off..][0..fill_len], fill_byte);

        // Backward overlapping copy (dst > src) — highlighted in #1139
        copyRegion(buf[shift..][0..large_len], buf[0..large_len]);

        // Forward overlapping copy (dst < src)
        copyRegion(buf[0..large_len], buf[shift..][0..large_len]);

        // Medium non-overlapping copy
        const src_off = (@as(usize, iter) * 53) & 4095;
        copyRegion(buf[buf_len - med_len .. buf_len], buf[src_off..][0..med_len]);

        checksum = guest.mix64(
            checksum,
            (@as(u64, buf[0]) << 24) |
                (@as(u64, buf[shift]) << 16) |
                (@as(u64, buf[large_len - 1]) << 8) |
                @as(u64, buf[buf_len - 1]),
        );
    }

    var i: usize = 0;
    while (i < buf_len) : (i += 1021) {
        checksum = guest.mix64(checksum, buf[i]);
    }
    guest.printChecksum("memmove", checksum);
}
