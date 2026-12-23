//! Encoders for scalar f32/f64 instructions on AArch64 V registers, and for
//! loads and stores of any V register.

const std = @import("std");
const emit = @import("emit.zig");
const ir = @import("../../ir/ir.zig");

const CodeBuffer = emit.CodeBuffer;

pub const Width = enum {
    f32,
    f64,

    pub fn of(ty: ir.IrType) Width {
        return if (ty == .f64) .f64 else .f32;
    }

    fn typeBit(w: Width) u32 {
        return if (w == .f64) 1 << 22 else 0;
    }
};

/// Whether the destination field of `word` can only name a V register: float
/// loads and stores, and scalar float instructions other than conversions and
/// moves to a general-purpose register.
pub fn onlyWritesVector(word: u32) bool {
    if ((word & 0x3F000000) == 0x3D000000 or (word & 0x3F200C00) == 0x3C200800) return true;
    if ((word & 0x5F200000) != 0x1E200000) return false;
    const opcode = (word >> 16) & 7;
    return word & 0xFC00 != 0 or opcode == 0b010 or opcode == 0b011 or opcode == 0b111;
}

/// Where a linear-memory or frame access goes.
pub const Address = union(enum) {
    /// `[base, #disp * access size]`
    scaled: struct { base: emit.Reg, disp: u12 },
    /// `[base, index]`
    index: struct { base: emit.Reg, index: emit.Reg },
    /// `[base, index, uxtw]`
    index32: struct { base: emit.Reg, index: emit.Reg },
};

fn access(code: *CodeBuffer, class: u32, vt: u5, at: Address) !void {
    const op = class | vt;
    try code.emit32(switch (at) {
        .scaled => |a| op | 0x01000000 | (@as(u32, a.disp) << 10) | (@as(u32, a.base.encoding()) << 5),
        .index => |a| op | 0x00206800 | (@as(u32, a.index.encoding()) << 16) | (@as(u32, a.base.encoding()) << 5),
        .index32 => |a| op | 0x00204800 | (@as(u32, a.index.encoding()) << 16) | (@as(u32, a.base.encoding()) << 5),
    });
}

pub fn load(code: *CodeBuffer, w: Width, vt: u5, at: Address) !void {
    try access(code, if (w == .f64) 0xFC400000 else 0xBC400000, vt, at);
}

pub fn store(code: *CodeBuffer, w: Width, vt: u5, at: Address) !void {
    try access(code, if (w == .f64) 0xFC000000 else 0xBC000000, vt, at);
}

pub fn loadVector(code: *CodeBuffer, vt: u5, at: Address) !void {
    try access(code, 0x3CC00000, vt, at);
}

pub fn storeVector(code: *CodeBuffer, vt: u5, at: Address) !void {
    try access(code, 0x3C800000, vt, at);
}

/// Copies the low 64 bits.
pub fn mov(code: *CodeBuffer, vd: u5, vn: u5) !void {
    if (vd != vn) try code.emit32(0x1E604000 | (@as(u32, vn) << 5) | vd);
}

pub fn neg(code: *CodeBuffer, w: Width, vd: u5, vn: u5) !void {
    try code.emit32(0x1E214000 | w.typeBit() | (@as(u32, vn) << 5) | vd);
}

pub fn abs(code: *CodeBuffer, w: Width, vd: u5, vn: u5) !void {
    try code.emit32(0x1E20C000 | w.typeBit() | (@as(u32, vn) << 5) | vd);
}

/// `vd = cond ? vn : vm`
pub fn csel(code: *CodeBuffer, w: Width, vd: u5, vn: u5, vm: u5, cond: emit.Cond) !void {
    try code.emit32(0x1E200C00 | w.typeBit() | (@as(u32, vm) << 16) |
        (@as(u32, @backingInt(cond)) << 12) | (@as(u32, vn) << 5) | vd);
}

/// The bits of `vn` where `mask` is set replace those of `vd`.
pub fn insertMasked(code: *CodeBuffer, vd: u5, vn: u5, mask: u5) !void {
    try code.emit32(0x2EA01C00 | (@as(u32, mask) << 16) | (@as(u32, vn) << 5) | vd);
}

pub fn fromGpr(code: *CodeBuffer, w: Width, vd: u5, rn: emit.Reg) !void {
    if (w == .f64) try code.fmovDFromGp64(vd, rn) else try code.fmovSFromGp32(vd, rn);
}

pub fn toGpr(code: *CodeBuffer, w: Width, rd: emit.Reg, vn: u5) !void {
    if (w == .f64) try code.fmovGpFromD64(rd, vn) else try code.fmovGpFromS32(rd, vn);
}

/// The 8-bit immediate of `FMOV` that stands for `bits`.
fn encodeImm8(w: Width, bits: u64) ?u8 {
    const low: u6, const exponent_len: u4 = if (w == .f64) .{ 48, 9 } else .{ 19, 6 };
    if (bits & ((@as(u64, 1) << low) - 1) != 0) return null;
    const exponent = (bits >> (low + 6)) & ((@as(u64, 1) << exponent_len) - 1);
    const high = @as(u64, 1) << (exponent_len - 1);
    if (exponent != high and exponent != high - 1) return null;
    const sign = (bits >> (if (w == .f64) 63 else 31)) & 1;
    return @intCast((sign << 7) | (@as(u64, @intFromBool(exponent != high)) << 6) | ((bits >> low) & 0x3F));
}

/// Materializes a constant; `scratch` is only written if it takes more than
/// one instruction.
pub fn constant(code: *CodeBuffer, w: Width, vd: u5, bits: u64, scratch: emit.Reg) !void {
    if (bits == 0) return code.movi2dZero(vd);
    if (encodeImm8(w, bits)) |imm| return code.emit32(0x1E201000 | w.typeBit() | (@as(u32, imm) << 13) | vd);
    try code.movImm64(scratch, bits);
    try fromGpr(code, w, vd, scratch);
}

test "fp_emit: every 8-bit immediate round-trips, other constants are refused" {
    for (0..256) |i| {
        const imm: u64 = i;
        const sign = imm >> 7;
        const b = (imm >> 6) & 1;
        const rest = imm & 0x3F;
        const double = (sign << 63) | ((if (b == 1) @as(u64, 0xFF) else 0x100) << 54) | (rest << 48);
        const single = (sign << 31) | ((if (b == 1) @as(u64, 0x1F) else 0x20) << 25) | (rest << 19);
        try std.testing.expectEqual(@as(u8, @intCast(i)), encodeImm8(.f64, double).?);
        try std.testing.expectEqual(@as(u8, @intCast(i)), encodeImm8(.f32, single).?);
    }
    try std.testing.expectEqual(@as(?u8, 0x70), encodeImm8(.f64, @bitCast(@as(f64, 1.0))));
    try std.testing.expectEqual(@as(?u8, 0x70), encodeImm8(.f32, @as(u32, @bitCast(@as(f32, 1.0)))));
    for ([_]f64{ 0.1, 1e10, 33.0, 0.0625, std.math.inf(f64) }) |v| {
        try std.testing.expectEqual(@as(?u8, null), encodeImm8(.f64, @bitCast(v)));
        try std.testing.expectEqual(@as(?u8, null), encodeImm8(.f32, @as(u32, @bitCast(@as(f32, @floatCast(v))))));
    }
}

test "fp_emit: encodings" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try load(&code, .f64, 3, .{ .index32 = .{ .base = .x20, .index = .x6 } });
    try load(&code, .f32, 3, .{ .index = .{ .base = .x20, .index = .x15 } });
    try store(&code, .f64, 9, .{ .scaled = .{ .base = .fp, .disp = 5 } });
    try store(&code, .f32, 31, .{ .scaled = .{ .base = .x16, .disp = 1 } });
    try loadVector(&code, 9, .{ .index32 = .{ .base = .x20, .index = .x6 } });
    try storeVector(&code, 9, .{ .index = .{ .base = .x20, .index = .x6 } });
    try loadVector(&code, 9, .{ .scaled = .{ .base = .fp, .disp = 2 } });
    try storeVector(&code, 9, .{ .scaled = .{ .base = .fp, .disp = 2 } });
    try mov(&code, 4, 17);
    try neg(&code, .f64, 1, 2);
    try abs(&code, .f32, 1, 2);
    try csel(&code, .f64, 1, 2, 3, .mi);
    try insertMasked(&code, 1, 2, 3);
    try constant(&code, .f64, 5, @bitCast(@as(f64, 1.0)), .x16);
    const expected = [_]u32{
        0xFC664A83, 0xBC6F6A83, 0xFD0017A9, 0xBD00061F, 0x3CE64A89, 0x3CA66A89, 0x3DC00BA9,
        0x3D800BA9, 0x1E604224, 0x1E614041, 0x1E20C041, 0x1E634C41, 0x2EA31C41, 0x1E6E1005,
    };
    for (expected, 0..) |word, i| {
        try std.testing.expectEqual(word, std.mem.readInt(u32, code.getCode()[4 * i ..][0..4], .little));
    }
}
