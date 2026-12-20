//! Compact WASI cold-start and compile-latency fixture (iterative Fibonacci).
const guest = @import("guest.zig");

export fn _start() void {
    const n = guest.blackBox(u32, 45);
    var a: u64 = 0;
    var b: u64 = 1;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const next = a +% b;
        a = b;
        b = next;
    }
    guest.printChecksum("small_fib", a);
}
