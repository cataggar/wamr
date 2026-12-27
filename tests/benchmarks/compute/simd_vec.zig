//! Opt-in SIMD-128 (v128) benchmark using Zig @Vector to track wazig-dev/zamr#1143.
//! Uses exact integer-valued f32 lanes alongside u32 and u8 vectors so checksums
//! are bit-identical across x86_64 and AArch64 runtimes.
const guest = @import("guest.zig");

const Vec4f = @Vector(4, f32);
const Vec4u = @Vector(4, u32);
const Vec16b = @Vector(16, u8);

const vec_count: usize = 1024;
var fa: [vec_count]Vec4f align(16) = undefined;
var fb: [vec_count]Vec4f align(16) = undefined;
var fc: [vec_count]Vec4f align(16) = undefined;
var ua: [vec_count]Vec4u align(16) = undefined;
var ub: [vec_count]Vec4u align(16) = undefined;
var ba: [vec_count]Vec16b align(16) = undefined;
var bb: [vec_count]Vec16b align(16) = undefined;

export fn _start() void {
    const iters = guest.blackBox(u32, 3000);

    for (0..vec_count) |i| {
        var vf_a: [4]f32 = undefined;
        var vf_b: [4]f32 = undefined;
        var vu_a: [4]u32 = undefined;
        var vu_b: [4]u32 = undefined;
        for (0..4) |lane| {
            const idx = i * 4 + lane;
            const a_int: i32 = @as(i32, @intCast((idx * 7 + 3) % 17)) - 8;
            const b_int: i32 = @as(i32, @intCast((idx * 11 + 5) % 17)) - 8;
            vf_a[lane] = @floatFromInt(a_int);
            vf_b[lane] = @floatFromInt(b_int);
            vu_a[lane] = @as(u32, @intCast(idx)) *% 2654435761 +% 17;
            vu_b[lane] = @as(u32, @intCast(idx)) *% 2246822519 +% 31;
        }
        fa[i] = vf_a;
        fb[i] = vf_b;
        fc[i] = @splat(0.0);
        ua[i] = vu_a;
        ub[i] = vu_b;

        var vb_a: [16]u8 = undefined;
        var vb_b: [16]u8 = undefined;
        for (0..16) |lane| {
            vb_a[lane] = @truncate((i * 17 + lane * 13 + 1) & 0xff);
            vb_b[lane] = @truncate((i * 29 + lane * 7 + 5) & 0xff);
        }
        ba[i] = vb_a;
        bb[i] = vb_b;
    }

    var f_checksum: u64 = 0x1143_f324_0000_0001;
    var acc_u: Vec4u = @splat(0x1143_516d);
    var acc_b: Vec16b = @splat(0x5a);
    const scale_f: Vec4f = .{ 1.0, -1.0, 2.0, -2.0 };
    const mul_u: Vec4u = .{ 0x9e37_79b1, 0x85eb_ca77, 0xc2b2_ae3d, 0x27d4_eb2f };
    const bias_b: Vec16b = @splat(0x1d);

    var iter: u32 = 0;
    while (iter < iters) : (iter += 1) {
        const iv: Vec4u = @splat(iter);
        const bv: Vec16b = @splat(@truncate(iter));
        const iter_bias: i32 = @as(i32, @intCast(iter % 5)) - 2;
        const bias_f: Vec4f = @splat(@floatFromInt(iter_bias));
        const shift: usize = iter & (vec_count - 1);
        var iter_f: Vec4f = @splat(0.0);
        for (0..vec_count) |i| {
            const j = (i + shift) & (vec_count - 1);
            const prod = (fa[j] + bias_f) * fb[i];
            fc[i] = prod + scale_f;
            iter_f = iter_f + prod;

            const u_next = (ua[i] *% mul_u) +% (ub[i] ^ iv);
            ua[i] = u_next;
            acc_u = (acc_u +% u_next) ^ ub[i];

            const b_next = (ba[i] +% bb[i]) ^ (bv +% bias_b);
            ba[i] = b_next;
            acc_b = (acc_b +% b_next) ^ bb[i];
        }
        // Each iter_f lane is an exact integer in [-81920, 81920] (well within f32's 2^24 exact range).
        const fl: [4]f32 = iter_f + scale_f;
        inline for (0..4) |lane| {
            const lane_i: i64 = @intFromFloat(fl[lane]);
            f_checksum = guest.mix64(f_checksum, @bitCast(lane_i));
        }
    }

    var checksum: u64 = guest.mix64(0x1143_0000_0000_0001, f_checksum);
    const u_lanes: [4]u32 = acc_u;
    const b_lanes: [16]u8 = acc_b;
    for (u_lanes) |v| checksum = guest.mix64(checksum, v);
    for (b_lanes) |v| checksum = guest.mix64(checksum, v);
    const last_fc: [4]f32 = fc[vec_count - 1];
    for (last_fc) |v| {
        const iv: i64 = @intFromFloat(v);
        checksum = guest.mix64(checksum, @bitCast(iv));
    }
    guest.printChecksum("simd_vec", checksum);
}
