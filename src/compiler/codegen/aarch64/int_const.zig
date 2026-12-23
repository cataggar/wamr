//! Short instruction sequences for integer constants.

const std = @import("std");
const emit = @import("emit.zig");

const CodeBuffer = emit.CodeBuffer;

/// Sets all 64 bits of `rd` to `value`.
pub fn materialize(code: *CodeBuffer, rd: emit.Reg, value: u64) !void {
    const halves: [4]u16 = @bitCast(value);
    if (value == std.math.maxInt(u64)) {
        // Longer than it has to be. Mostly this is one side of `x ^ -1`.
        // Measured with a Keccak kernel on Neoverse N2: one MVN in place of
        // this and the EOR costs 8% run time, one MOVN in place of this
        // costs 10%. On Neoverse V3 all three take the same time.
        try code.movz(rd, 0xFFFF, 0);
        for (1..4) |i| try code.movk(rd, 0xFFFF, @intCast(i));
        return;
    }
    var zeros: usize = 0;
    var ones: usize = 0;
    for (halves) |h| {
        zeros += @intFromBool(h == 0);
        ones += @intFromBool(h == 0xFFFF);
    }
    if (zeros < 3 and ones < 3) {
        // A write to the 32-bit register clears the upper half.
        const low: u32 = @truncate(value);
        if (value == low) {
            if (halves[0] == 0xFFFF) return moveNot(code, rd, 0, 1, ~halves[1]);
            if (halves[1] == 0xFFFF) return moveNot(code, rd, 0, 0, ~halves[0]);
            if (CodeBuffer.encodeLogicalImm32(low)) |imm| return orrZero(code, rd, 0, imm);
        }
        if (CodeBuffer.encodeLogicalImm64(value)) |imm| return orrZero(code, rd, 1, imm);
    }

    const invert = ones > zeros;
    const background: u16 = if (invert) 0xFFFF else 0;
    const first: u2 = for (halves, 0..) |h, i| {
        if (h != background) break @intCast(i);
    } else 0;
    if (invert)
        try moveNot(code, rd, 1, first, ~halves[first])
    else
        try code.movz(rd, halves[first], first);
    for (halves[@as(usize, first) + 1 ..], @as(usize, first) + 1..) |h, i| {
        if (h != background) try code.movk(rd, h, @intCast(i));
    }
}

/// ORR (immediate) with the zero register
fn orrZero(code: *CodeBuffer, rd: emit.Reg, sf: u1, imm: CodeBuffer.LogicalImm) !void {
    try code.emit32(0x32000000 | (@as(u32, sf) << 31) | imm.bits() | (31 << 5) | rd.encoding());
}

/// MOVN
fn moveNot(code: *CodeBuffer, rd: emit.Reg, sf: u1, half: u2, imm: u16) !void {
    try code.emit32(0x12800000 | (@as(u32, sf) << 31) | (@as(u32, half) << 21) | (@as(u32, imm) << 5) | rd.encoding());
}

const testing = std.testing;

/// Value that a sequence of moves leaves in its register.
fn evaluate(code: []const u8) !u64 {
    var value: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    var i: usize = 0;
    while (i < code.len) : (i += 4) {
        const word = std.mem.readInt(u32, code[i..][0..4], .little);
        const wide = word >> 31 == 1;
        const shift: u6 = @intCast(((word >> 21) & 3) * 16);
        const imm: u64 = (word >> 5) & 0xFFFF;
        value = switch ((word >> 23) & 0xFF) {
            0xA5 => imm << shift,
            0x25 => ~(imm << shift),
            0xE5 => (value & ~(@as(u64, 0xFFFF) << shift)) | (imm << shift),
            0x64 => try logicalImmediate((word >> 10) & 0x1FFF),
            else => return error.UnexpectedInstruction,
        };
        if (!wide) value &= 0xFFFF_FFFF;
    }
    return value;
}

/// The architecture manual's DecodeBitMasks.
fn logicalImmediate(encoded: u32) !u64 {
    const imms = encoded & 0x3F;
    const immr = (encoded >> 6) & 0x3F;
    const combined = ((encoded >> 12) << 6) | (~imms & 0x3F);
    const len: u5 = @intCast(31 - @clz(combined));
    const size = @as(u32, 1) << len;
    const ones = (imms & (size - 1)) + 1;
    if (ones == size) return error.ReservedEncoding;
    const rotation = immr & (size - 1);
    var result: u64 = 0;
    for (0..64) |bit| {
        if ((bit + rotation) % size < ones) result |= @as(u64, 1) << @intCast(bit);
    }
    return result;
}

test "int_const: every sequence yields its value, in no more instructions than MOVZ and MOVK need" {
    var prng = std.Random.DefaultPrng.init(0xC0457);
    const random = prng.random();
    const halves = [_]u16{ 0, 0xFFFF, 1, 0x8000, 0x7FFF, 0xFF00, 0x5555, 0x1234 };
    var code = CodeBuffer.init(testing.allocator);
    defer code.deinit();
    for (0..20_000) |_| {
        var parts: [4]u16 = undefined;
        for (&parts) |*h| h.* = halves[random.uintLessThan(usize, halves.len)];
        if (random.boolean()) parts[2..].* = @splat(0);
        const value: u64 = @bitCast(parts);
        code.bytes.clearRetainingCapacity();
        try materialize(&code, .x3, value);
        try testing.expectEqual(value, try evaluate(code.getCode()));
        var needed: usize = 0;
        for (parts) |h| needed += @intFromBool(h != 0);
        try testing.expect(code.len() / 4 <= @max(needed, 1));
    }
}

test "int_const: one instruction where one is enough" {
    var code = CodeBuffer.init(testing.allocator);
    defer code.deinit();
    for ([_]u64{
        0,                     1,                      0xFFFF_0000,           0x1234_0000_0000,
        0xFFFF_FFFF,           @bitCast(@as(i64, -7)), 0xFFFF_FFF9,           0xFFFF_FFFE,
        0xFF00_FF00_FF00_FF00, 0x0101_0101,            0x7FFF_FFFF_FFFF_FFFF, 0x1234_FFFF,
    }) |value| {
        code.bytes.clearRetainingCapacity();
        try materialize(&code, .x3, value);
        try testing.expectEqual(value, try evaluate(code.getCode()));
        try testing.expectEqual(@as(usize, 4), code.len());
    }
}
