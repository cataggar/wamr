//! Recursive Fibonacci kernel exercising call/return overhead and frame traffic.
const guest = @import("guest.zig");

noinline fn fib(n: u32) u32 {
    if (n < 2) return n;
    return fib(n - 1) +% fib(n - 2);
}

export fn _start() void {
    const n = guest.blackBox(u32, 36);
    const result = fib(n);
    guest.printChecksum("fib_rec", result);
}
