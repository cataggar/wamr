//! RFC 8439 ChaCha20 stream cipher kernel exercising 32-bit rotates and register pressure.
const std = @import("std");
const guest = @import("guest.zig");

const word_count: usize = 16_384; // 64 KiB
var buffer: [word_count]u32 = undefined;

inline fn quarterRound(state: *[16]u32, a: usize, b: usize, c: usize, d: usize) void {
    state[a] +%= state[b];
    state[d] ^= state[a];
    state[d] = std.math.rotl(u32, state[d], 16);

    state[c] +%= state[d];
    state[b] ^= state[c];
    state[b] = std.math.rotl(u32, state[b], 12);

    state[a] +%= state[b];
    state[d] ^= state[a];
    state[d] = std.math.rotl(u32, state[d], 8);

    state[c] +%= state[d];
    state[b] ^= state[c];
    state[b] = std.math.rotl(u32, state[b], 7);
}

fn chachaBlock(initial: [16]u32, out: *[16]u32) void {
    var x = initial;
    var round: usize = 0;
    while (round < 10) : (round += 1) {
        quarterRound(&x, 0, 4, 8, 12);
        quarterRound(&x, 1, 5, 9, 13);
        quarterRound(&x, 2, 6, 10, 14);
        quarterRound(&x, 3, 7, 11, 15);

        quarterRound(&x, 0, 5, 10, 15);
        quarterRound(&x, 1, 6, 11, 12);
        quarterRound(&x, 2, 7, 8, 13);
        quarterRound(&x, 3, 4, 9, 14);
    }
    for (0..16) |i| {
        out[i] = x[i] +% initial[i];
    }
}

export fn _start() void {
    const iters = guest.blackBox(u32, 500);
    for (&buffer, 0..) |*slot, i| {
        slot.* = @as(u32, @truncate(i)) *% 0x9e37_79b1 +% 0x85eb_ca77;
    }

    var state = [16]u32{
        0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574,
        0x0302_0100, 0x0706_0504, 0x0b0a_0908, 0x0f0e_0d0c,
        0x1312_1110, 0x1716_1514, 0x1b1a_1918, 0x1f1e_1d1c,
        0x0000_0001, 0x0900_0000, 0x4a00_0000, 0x0000_0000,
    };

    var keystream: [16]u32 = undefined;
    var iter: u32 = 0;
    while (iter < iters) : (iter += 1) {
        state[15] = iter;
        var offset: usize = 0;
        while (offset < word_count) : (offset += 16) {
            chachaBlock(state, &keystream);
            state[12] +%= 1;
            for (0..16) |lane| {
                buffer[offset + lane] ^= keystream[lane];
            }
        }
    }

    var checksum: u64 = 0x2020_c4ac_0000_0001;
    var idx: usize = 0;
    while (idx < word_count) : (idx += 17) {
        checksum = guest.mix64(checksum, buffer[idx]);
    }
    guest.printChecksum("chacha20", checksum);
}
