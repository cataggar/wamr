//! FIPS 202 Keccak-f[1600] 24-round permutation kernel exercising 64-bit rotates and state spilling.
const std = @import("std");
const guest = @import("guest.zig");

const round_constants = [24]u64{
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
};

const pi_lanes = [24]usize{
    10, 7,  11, 17, 18, 3, 5,  16, 8,  21, 24, 4,
    15, 23, 19, 13, 12, 2, 20, 14, 22, 9,  6,  1,
};

const rho_offsets = [24]u6{
    1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
    27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44,
};

fn keccakF1600(st: *[25]u64) void {
    var bc: [5]u64 = undefined;
    for (round_constants) |rc| {
        // Theta
        for (0..5) |i| {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for (0..5) |i| {
            const t = bc[(i + 4) % 5] ^ std.math.rotl(u64, bc[(i + 1) % 5], 1);
            st[i] ^= t;
            st[i + 5] ^= t;
            st[i + 10] ^= t;
            st[i + 15] ^= t;
            st[i + 20] ^= t;
        }
        // Rho and Pi
        var t = st[1];
        for (0..24) |i| {
            const j = pi_lanes[i];
            const tmp = st[j];
            st[j] = std.math.rotl(u64, t, rho_offsets[i]);
            t = tmp;
        }
        // Chi
        var row: usize = 0;
        while (row < 25) : (row += 5) {
            for (0..5) |i| bc[i] = st[row + i];
            for (0..5) |i| {
                st[row + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
            }
        }
        // Iota
        st[0] ^= rc;
    }
}

export fn _start() void {
    const iters = guest.blackBox(u32, 40_000);
    var state: [25]u64 = @splat(0);
    for (&state, 0..) |*lane, i| {
        lane.* = 0x0123_4567_89ab_cdef ^ (@as(u64, i) *% 0x9e37_79b9_7f4a_7c15);
    }

    var iter: u32 = 0;
    while (iter < iters) : (iter += 1) {
        state[0] ^= iter;
        keccakF1600(&state);
    }

    var checksum: u64 = 0x54a3_1600_0000_0001;
    for (state) |lane| {
        checksum = guest.mix64(checksum, lane);
    }
    guest.printChecksum("keccak", checksum);
}
