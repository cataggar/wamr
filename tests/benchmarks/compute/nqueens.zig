//! Recursive bitmask N-Queens solver exercising bitops, recursion, and branch prediction.
const guest = @import("guest.zig");

noinline fn solve(all_cols: u32, cols: u32, diag1: u32, diag2: u32) u64 {
    if (cols == all_cols) return 1;
    var solutions: u64 = 0;
    var avail = all_cols & ~(cols | diag1 | diag2);
    while (avail != 0) {
        const bit = avail & (0 -% avail);
        avail ^= bit;
        solutions += solve(all_cols, cols | bit, (diag1 | bit) << 1, (diag2 | bit) >> 1);
    }
    return solutions;
}

export fn _start() void {
    const n = guest.blackBox(u5, 14);
    const all_cols: u32 = (@as(u32, 1) << n) - 1;
    const count = solve(all_cols, 0, 0, 0);
    guest.printChecksum("nqueens", count);
}
