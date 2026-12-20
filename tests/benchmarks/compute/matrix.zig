//! Dense 128x128 f64 matrix multiplication with exact integer-valued inputs
//! so results are bit-identical across architectures and FMA modes.
const guest = @import("guest.zig");

const dim: usize = 128;
var mat_a: [dim * dim]f64 = undefined;
var mat_b: [dim * dim]f64 = undefined;
var mat_c: [dim * dim]f64 = undefined;

export fn _start() void {
    const iters = guest.blackBox(u32, 60);

    for (0..dim) |r| {
        for (0..dim) |c| {
            const va: i32 = @as(i32, @intCast((r * 13 + c * 7 + 3) % 17)) - 8;
            const vb: i32 = @as(i32, @intCast((r * 5 + c * 11 + 1) % 17)) - 8;
            mat_a[r * dim + c] = @floatFromInt(va);
            mat_b[r * dim + c] = @floatFromInt(vb);
        }
    }

    var checksum: u64 = 0x6a72_1280_0000_0001;
    var iter: u32 = 0;
    while (iter < iters) : (iter += 1) {
        const diag = iter % dim;
        const delta: i32 = @as(i32, @intCast((iter * 3 + 5) % 17)) - 8;
        mat_a[diag * dim + diag] = @floatFromInt(delta);

        for (&mat_c) |*slot| slot.* = 0.0;
        for (0..dim) |i| {
            const a_row = mat_a[i * dim ..][0..dim];
            const c_row = mat_c[i * dim ..][0..dim];
            for (0..dim) |k| {
                const aik = a_row[k];
                const b_row = mat_b[k * dim ..][0..dim];
                for (0..dim) |j| {
                    c_row[j] += aik * b_row[j];
                }
            }
        }

        var trace_sum: i64 = 0;
        for (0..dim) |i| {
            const idx = (i * 17 + iter) % dim;
            trace_sum +%= @intFromFloat(mat_c[i * dim + idx]);
        }
        checksum = guest.mix64(checksum, @bitCast(trace_sum));
    }

    guest.printChecksum("matrix", checksum);
}
