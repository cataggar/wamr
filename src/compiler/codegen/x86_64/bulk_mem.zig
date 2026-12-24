//! x86-64 code for `memory.fill`, and for `memory.copy` of a short constant
//! length. The caller has checked the bounds of every range and passes host
//! addresses in the registers named below, all of which are never allocated.
//!
//! `rep stosb` takes 20 to 100 cycles for the shortest lengths, more than
//! storing a few hundred bytes takes, so only long fills use it. Short lengths
//! are covered by pairs of stores that may overlap in the middle: no loop over
//! the last bytes, and few branches when the length varies.

const std = @import("std");
const builtin = @import("builtin");
const emit = @import("emit.zig");
const se = @import("simd_emit.zig");
const code_layout = @import("code_layout.zig");

const CodeBuffer = emit.CodeBuffer;
const Reg = emit.Reg;
const Xmm = se.Xmm;

/// Host address of the first byte to write.
pub const dst: Reg = .rax;
/// Length of a fill that is not constant, zero-extended to 64 bits.
pub const fill_len: Reg = .rcx;
/// Value of a fill that is not constant; only the low byte counts.
pub const fill_value: Reg = .r10;
/// Host address of the first byte to copy.
pub const copy_src: Reg = .rcx;

/// From this length on `rep stosb` stores more bytes per cycle than a loop of
/// 16-byte stores saves by starting at once.
const rep_stosb_min = 2048;
/// Constant lengths up to this are filled without a loop.
const max_unrolled_fill = 256;
const fill_loop_size = 18;

/// XMM registers a constant copy may use: the two that are never allocated and
/// allocatable ones that calls destroy. `gpr_constraints` reserves those.
const copy_xmms: []const Xmm = if (builtin.os.tag == .windows)
    &.{ .xmm0, .xmm1, .xmm2, .xmm3, .xmm4, .xmm5 }
else
    &.{ .xmm0, .xmm1, .xmm2, .xmm3, .xmm4, .xmm5, .xmm6, .xmm7 };

/// Longest constant length `copyConstant` accepts.
pub const max_inline_copy = 16 * copy_xmms.len;

/// Whether copying `len` bytes inline destroys `xmm<number>`.
pub fn copyUsesXmm(len: u32, number: u8) bool {
    return len >= 16 and number < std.math.divCeil(u32, len, 16) catch unreachable;
}

const Condition = enum(u4) { below = 2, above_equal = 3, equal = 4, below_equal = 6 };

/// Position of a displacement that `land` fills in.
const Jump = struct { at: usize, size: enum(u3) { near = 1, far = 4 } };

fn jumpIf(code: *CodeBuffer, condition: Condition) !Jump {
    try code.emitSlice(&.{ 0x70 | @as(u8, @backingInt(condition)), 0 });
    return .{ .at = code.len() - 1, .size = .near };
}

fn farJumpIf(code: *CodeBuffer, condition: Condition) !Jump {
    try code.emitSlice(&.{ 0x0F, 0x80 | @as(u8, @backingInt(condition)), 0, 0, 0, 0 });
    return .{ .at = code.len() - 4, .size = .far };
}

fn jump(code: *CodeBuffer) !Jump {
    try code.jmpRel8(0);
    return .{ .at = code.len() - 1, .size = .near };
}

fn land(code: *CodeBuffer, from: Jump) error{JumpTooFar}!void {
    const distance = code.len() - (from.at + @backingInt(from.size));
    switch (from.size) {
        .near => code.bytes.items[from.at] = std.math.cast(u7, distance) orelse return error.JumpTooFar,
        .far => code.patchI32(from.at, @intCast(distance)),
    }
}

/// The widest general-purpose access that fits `len` bytes.
fn scalarWidth(len: u32) u8 {
    return @intCast(std.math.floorPowerOfTwo(u32, @min(len, 8)));
}

/// Fill with `value`, or with the low byte of `fill_value`. The length is
/// `len`, or in `fill_len`. Destroys rax, rcx, r10, r11 and xmm0.
pub fn fill(code: *CodeBuffer, len: ?u32, value: ?u8) !void {
    const n = len orelse return fillVariable(code, value);
    if (n == 0) return;
    if (n >= rep_stosb_min) {
        if (value) |v| try code.movRegImm32_32(fill_value, v);
        try code.movRegImm32_32(fill_len, n);
        return repStosb(code);
    }
    if (n < 16 or value != 0) try splatScalar(code, value);
    if (n < 16) {
        const width = scalarWidth(n);
        try code.movMemRegSized(dst, 0, fill_value, width);
        if (n > width) try code.movMemRegSized(dst, @intCast(n - width), fill_value, width);
        return;
    }
    try splatVector(code, value);
    if (n > max_unrolled_fill) {
        for ([_]u32{ 0, 16, n - 32, n - 16 }) |at| try se.movdquStore(code, dst, @intCast(at), .xmm0);
        try code.movRegReg(.r11, dst);
        try code.addRegImm32(.r11, @intCast(n - 64));
        return fillLoop(code);
    }
    // One-byte displacements reach 128 bytes to either side.
    const bias: u32 = if (n > 144) 128 else 0;
    if (bias != 0) try code.subRegImm32(dst, -@as(i32, @intCast(bias)));
    var at: u32 = 0;
    while (at < n) : (at += 16) {
        try se.movdquStore(code, dst, @as(i32, @intCast(@min(at, n - 16))) - @as(i32, @intCast(bias)), .xmm0);
    }
}

fn fillVariable(code: *CodeBuffer, value: ?u8) !void {
    try splatScalar(code, value);
    try code.cmpRegImm32(fill_len, 16);
    const short = try farJumpIf(code, .below);
    try splatVector(code, value);
    try se.movdquStore(code, dst, 0, .xmm0);
    try se.movdquStoreSIB(code, dst, fill_len, -16, .xmm0);
    try code.cmpRegImm32(fill_len, 32);
    const to_32 = try farJumpIf(code, .below_equal);
    try se.movdquStore(code, dst, 16, .xmm0);
    try se.movdquStoreSIB(code, dst, fill_len, -32, .xmm0);
    try code.cmpRegImm32(fill_len, 64);
    const to_64 = try farJumpIf(code, .below_equal);
    try code.cmpRegImm32(fill_len, rep_stosb_min);
    const long = try jumpIf(code, .above_equal);
    try code.leaRegBaseIndexScaleDisp64(.r11, dst, fill_len, 0, -64);
    try fillLoop(code);
    const looped = try jump(code);

    try land(code, long);
    try repStosb(code);
    const repeated = try jump(code);

    try land(code, short);
    try code.cmpRegImm32(fill_len, 4);
    const tiny = try jumpIf(code, .below);
    // 4 to 15 bytes: the first and last 8, or 4 twice. No branch tells them
    // apart, because lengths in this range tend to vary.
    try halfOfEight(code, .r11, fill_len);
    try code.movMemRegSized(dst, 0, fill_value, 4);
    try code.movMemSIBRegSized(dst, .r11, 0, 0, fill_value, 4);
    try code.movMemSIBRegSized(dst, fill_len, 0, -4, fill_value, 4);
    try code.subRegReg(fill_len, .r11);
    try code.movMemSIBRegSized(dst, fill_len, 0, -4, fill_value, 4);
    const scalar = try jump(code);

    try land(code, tiny);
    try code.testRegReg(fill_len, fill_len);
    const empty = try jumpIf(code, .equal);
    // One to three bytes: the first, the last, and the one at half the length.
    try code.movMemRegSized(dst, 0, fill_value, 1);
    try code.movMemSIBRegSized(dst, fill_len, 0, -1, fill_value, 1);
    try code.shiftRegImm8(fill_len, 5, 1, false);
    try code.movMemSIBRegSized(dst, fill_len, 0, 0, fill_value, 1);

    for ([_]Jump{ to_32, to_64, looped, repeated, scalar, empty }) |done| try land(code, done);
}

/// Repeat the fill value in all eight bytes of `fill_value`.
fn splatScalar(code: *CodeBuffer, value: ?u8) !void {
    const ones = 0x0101010101010101;
    if (value) |v| {
        if (v == 0) return code.xorReg32(fill_value);
        return code.movRegImm64(fill_value, @as(u64, v) * ones);
    }
    try code.movzxByte(fill_value, fill_value);
    try code.movRegImm64(.r11, ones);
    try code.imulRegReg(fill_value, .r11);
}

/// Repeat it in all bytes of xmm0, after `splatScalar`.
fn splatVector(code: *CodeBuffer, value: ?u8) !void {
    if (value == 0) return se.pxor(code, .xmm0, .xmm0);
    try se.movqFromGpr(code, .xmm0, fill_value);
    try se.punpcklqdq(code, .xmm0, .xmm0);
}

/// Store xmm0 to every byte between the first 32 and the last 32, which are
/// stored already. There is at least one. `r11` is the end minus 64.
fn fillLoop(code: *CodeBuffer) !void {
    // Stores that cross a cache line cost twice as much, so round down to a
    // multiple of 32. The first round starts behind that.
    try code.andRegImm32(dst, -32);
    // The loop runs at half the speed if it straddles two fetch blocks.
    if (code.len() % code_layout.block_size + fill_loop_size > code_layout.block_size) try code_layout.alignLoop(code);
    const start = code.len();
    try code.addRegImm32(dst, 32);
    try se.movdquStore(code, dst, 0, .xmm0);
    try se.movdquStore(code, dst, 16, .xmm0);
    try code.cmpRegReg(dst, .r11);
    const again = try jumpIf(code, .below);
    code.bytes.items[again.at] = @bitCast(-@as(i8, @intCast(code.len() - start)));
    std.debug.assert(code.len() - start == fill_loop_size);
}

/// `to` = 4 if `len`, at most 15, is 8 or more, otherwise 0.
fn halfOfEight(code: *CodeBuffer, to: Reg, len: Reg) !void {
    try code.movRegReg32(to, len);
    try code.andRegImm32_32(to, 8);
    try code.shiftRegImm8(to, 5, 1, false);
}

fn repStosb(code: *CodeBuffer) !void {
    try code.movRegReg(.r11, .rdi);
    try code.movRegReg(.rdi, dst);
    try code.movRegReg32(.rax, fill_value);
    try code.emitSlice(&.{ 0xF3, 0xAA });
    try code.movRegReg(.rdi, .r11);
}

/// Copy `len` bytes from `copy_src` to `dst`. The ranges may overlap: all bytes
/// are loaded before the first is stored. Destroys r10, r11 and the registers
/// `copyUsesXmm` names.
pub fn copyConstant(code: *CodeBuffer, len: u32) !void {
    std.debug.assert(len <= max_inline_copy);
    if (len == 0) return;
    if (len < 16) {
        const width = scalarWidth(len);
        const last: i32 = @intCast(len - width);
        try code.movRegMemSized(.r11, copy_src, 0, width);
        if (last != 0) try code.movRegMemSized(.r10, copy_src, last, width);
        try code.movMemRegSized(dst, 0, .r11, width);
        if (last != 0) try code.movMemRegSized(dst, last, .r10, width);
        return;
    }
    const count = std.math.divCeil(u32, len, 16) catch unreachable;
    for (copy_xmms[0..count], 0..) |x, i| try se.movdquLoad(code, x, copy_src, @intCast(@min(i * 16, len - 16)));
    for (copy_xmms[0..count], 0..) |x, i| try se.movdquStore(code, dst, @intCast(@min(i * 16, len - 16)), x);
}

// ── Tests ───────────────────────────────────────────────────────────────

const testing = std.testing;
const platform = @import("../../../platform/platform.zig");

const can_execute = builtin.cpu.arch == .x86_64 and builtin.os.tag != .windows and
    builtin.os.tag != .freestanding;

const margin = 64;

/// The code `body` emits, as a function of the registers its caller has to load.
const Function = struct {
    page: [*]u8,
    size: usize,

    fn init(body: anytype, args: anytype) !Function {
        var code = CodeBuffer.init(testing.allocator);
        defer code.deinit();
        try code.movRegReg(.rax, .rdi);
        try code.movRegReg(.rcx, .rsi);
        try code.movRegReg(.r10, .rdx);
        try @call(.auto, body, .{&code} ++ args);
        try code.movRegReg(.rax, .rdi);
        try code.ret();
        const size = std.mem.alignForward(usize, code.len(), std.heap.pageSize());
        const page = platform.mmap(null, size, .{ .read = true, .write = true }, .{}) orelse return error.OutOfMemory;
        errdefer platform.munmap(page, size);
        @memcpy(page[0..code.len()], code.getCode());
        try platform.mprotect(page, size, .{ .read = true, .exec = true });
        return .{ .page = page, .size = size };
    }

    fn deinit(self: Function) void {
        platform.munmap(self.page, self.size);
    }

    fn call(self: Function, rax: usize, rcx: usize, r10: u64) !void {
        const f: *const fn (usize, usize, u64) callconv(.c) usize = @ptrCast(@alignCast(self.page));
        // The code must leave rdi alone, where the first argument still is.
        try testing.expectEqual(rax, f(rax, rcx, r10));
    }
};

test "fill writes exactly the range, for every kind of length and value" {
    if (!can_execute) return error.SkipZigTest;
    const lengths = comptime blk: {
        var list: [303]u32 = undefined;
        for (list[0..290], 0..) |*n, i| n.* = @intCast(i);
        list[290..].* = .{ 383, 511, 512, 513, 1000, 1024, 2016, 2047, 2048, 2049, 3000, 4096, 5001 };
        break :blk list;
    };
    const buffer = try testing.allocator.alignedAlloc(u8, .@"64", 2 * margin + 5001 + 40);
    defer testing.allocator.free(buffer);

    for ([_]?u8{ null, 0, 0xA5 }) |value| {
        const any_length = try Function.init(fill, .{ null, value });
        defer any_length.deinit();
        for (lengths) |n| {
            const one_length = try Function.init(fill, .{ n, value });
            defer one_length.deinit();
            for ([_]usize{ 0, 1, 15, 16, 31, 33 }) |offset| for ([_]Function{ any_length, one_length }) |f| {
                @memset(buffer, 0x33);
                const at = margin + offset;
                try f.call(@intFromPtr(buffer.ptr) + at, n, 0xFFFF_FFFF_1234_56C7);
                try testing.expect(std.mem.allEqual(u8, buffer[0..at], 0x33));
                try testing.expect(std.mem.allEqual(u8, buffer[at..][0..n], value orelse 0xC7));
                try testing.expect(std.mem.allEqual(u8, buffer[at + n ..], 0x33));
            };
        }
    }
}

test "a fill fits its jumps wherever it starts" {
    // The distance depends on how the loop inside is aligned.
    for (0..code_layout.block_size) |start| {
        var code = CodeBuffer.init(testing.allocator);
        defer code.deinit();
        for (0..start) |_| try code.nop();
        try fill(&code, null, null);
    }
}

test "a variable fill compares all 64 length bits" {
    var code = CodeBuffer.init(testing.allocator);
    defer code.deinit();
    try fill(&code, null, null);
    for ([_][]const u8{
        &.{ 0x48, 0x83, 0xF9, 16 },
        &.{ 0x48, 0x83, 0xF9, 32 },
        &.{ 0x48, 0x83, 0xF9, 64 },
        &.{ 0x48, 0x81, 0xF9, 0x00, 0x08, 0x00, 0x00 },
        &.{ 0x48, 0x83, 0xF9, 4 },
        &.{ 0x48, 0x85, 0xC9 },
    }) |instruction| {
        try testing.expect(std.mem.indexOf(u8, code.getCode(), instruction) != null);
    }
}

test "copy of a constant length moves overlapping ranges both ways" {
    if (!can_execute) return error.SkipZigTest;
    var buffer: [512]u8 = undefined;
    for (0..max_inline_copy + 1) |n| {
        const f = try Function.init(copyConstant, .{@as(u32, @intCast(n))});
        defer f.deinit();
        for ([_]usize{ 64, 65, 72, 79, 80, 81, 100, 128, 129, 192, 193, 250 }) |from| for ([_]usize{ 64, 80, 95, 129, 200, 251 }) |to| {
            for (&buffer, 0..) |*b, i| b.* = @truncate(i *% 37 +% 11);
            var expected = buffer;
            for (0..n) |i| expected[to + i] = buffer[from + i];
            try f.call(@intFromPtr(&buffer) + to, @intFromPtr(&buffer) + from, 0);
            try testing.expectEqualSlices(u8, &expected, &buffer);
        };
    }
}
