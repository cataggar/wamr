//! In-place binary heapsort over 65,536 u32 keys exercising branchy sift-down loops.
const guest = @import("guest.zig");

const count: usize = 65_536;
var items: [count]u32 = undefined;

fn siftDown(arr: []u32, start: usize, end: usize) void {
    var root = start;
    while (root * 2 + 1 < end) {
        var child = root * 2 + 1;
        if (child + 1 < end and arr[child] < arr[child + 1]) {
            child += 1;
        }
        if (arr[root] < arr[child]) {
            const tmp = arr[root];
            arr[root] = arr[child];
            arr[child] = tmp;
            root = child;
        } else {
            return;
        }
    }
}

fn heapsort(arr: []u32) void {
    var i: usize = arr.len / 2;
    while (i > 0) {
        i -= 1;
        siftDown(arr, i, arr.len);
    }
    var end: usize = arr.len;
    while (end > 1) {
        end -= 1;
        const tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        siftDown(arr, 0, end);
    }
}

export fn _start() void {
    const iters = guest.blackBox(u32, 20);
    var seed: u32 = guest.blackBox(u32, 0x1234_5678);
    var checksum: u64 = 0x4ea9_5047_0000_0001;

    var iter: u32 = 0;
    while (iter < iters) : (iter += 1) {
        for (&items) |*slot| {
            seed = seed *% 1664525 +% 1013904223;
            slot.* = seed;
        }
        heapsort(&items);

        var sorted_ok: u64 = 1;
        for (1..count) |idx| {
            if (items[idx - 1] > items[idx]) {
                sorted_ok = 0xdead_beef;
                break;
            }
        }
        checksum = guest.mix64(checksum, sorted_ok);
        var idx: usize = 0;
        while (idx < count) : (idx += 257) {
            checksum = guest.mix64(checksum, items[idx]);
        }
        checksum = guest.mix64(checksum, items[count - 1]);
    }

    guest.printChecksum("heapsort", checksum);
}
