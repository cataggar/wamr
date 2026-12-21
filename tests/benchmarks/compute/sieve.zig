//! Sieve of Eratosthenes kernel exercising strided byte stores and bounds checks.
const guest = @import("guest.zig");

const limit: usize = 100_000;
var composite: [limit + 1]u8 = undefined;

export fn _start() void {
    const iters = guest.blackBox(u32, 400);
    var checksum: u64 = 0x51e7_0000_0000_0001;

    var iter: u32 = 0;
    while (iter < iters) : (iter += 1) {
        for (&composite) |*slot| slot.* = 0;
        composite[0] = 1;
        composite[1] = 1;

        var p: usize = 2;
        while (p * p <= limit) : (p += 1) {
            if (composite[p] == 0) {
                var multiple = p * p;
                while (multiple <= limit) : (multiple += p) {
                    composite[multiple] = 1;
                }
            }
        }

        var count: u64 = 0;
        var weighted: u64 = 0;
        var i: usize = 2;
        while (i <= limit) : (i += 1) {
            if (composite[i] == 0) {
                count += 1;
                weighted +%= @as(u64, i) *% count;
            }
        }
        checksum = guest.mix64(checksum, count ^ weighted ^ @as(u64, iter));
    }

    guest.printChecksum("sieve", checksum);
}
