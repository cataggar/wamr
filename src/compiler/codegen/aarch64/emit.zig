//! AArch64 Machine Code Emitter
//!
//! Translates compiler IR into AArch64 (ARM64) machine code.
//! AArch64 uses fixed 4-byte instruction encoding, which is simpler
//! than x86-64's variable-length encoding.

const std = @import("std");
const int_const = @import("int_const.zig");
const fp_emit = @import("fp_emit.zig");
const FrameReuse = @import("frame_reuse.zig").FrameReuse;
const peephole = @import("peephole.zig");

/// AArch64 general-purpose registers (64-bit X registers).
pub const Reg = enum(u5) {
    x0 = 0,
    x1 = 1,
    x2 = 2,
    x3 = 3,
    x4 = 4,
    x5 = 5,
    x6 = 6,
    x7 = 7,
    x8 = 8,
    x9 = 9,
    x10 = 10,
    x11 = 11,
    x12 = 12,
    x13 = 13,
    x14 = 14,
    x15 = 15,
    x16 = 16,
    x17 = 17,
    x18 = 18,
    x19 = 19,
    x20 = 20,
    x21 = 21,
    x22 = 22,
    x23 = 23,
    x24 = 24,
    x25 = 25,
    x26 = 26,
    x27 = 27,
    x28 = 28,
    fp = 29, // frame pointer (x29)
    lr = 30, // link register (x30)
    sp = 31, // stack pointer (also encodes as XZR in some contexts)

    pub const xzr: Reg = .sp;

    pub fn encoding(self: Reg) u5 {
        return @backingInt(self);
    }
};

pub const FrameAccessKind = enum {
    load,
    store,
};

pub const FrameAddressingMode = enum {
    unsigned_scaled,
    signed_unscaled,
    signed_pair,
    pre_index,
    post_index,
    simd_zero_offset,
    materialized,
};

pub const FrameDataRegisterClass = enum {
    gpr,
    simd,
};

pub const FrameAccessComponent = struct {
    /// Effective frame base after resolving an address materialized from FP
    /// or SP. Only `.fp` and `.sp` are produced here.
    base: Reg,
    displacement: i32,
    width: u8,
    data_register: u5,
    data_register_class: FrameDataRegisterClass,
};

/// One final emitted AArch64 instruction that accesses compiler frame state.
/// Pair instructions carry two components under the same native range.
pub const FrameAccess = struct {
    native_start: u32,
    native_end: u32,
    kind: FrameAccessKind,
    encoded_base: Reg,
    encoded_displacement: i32,
    addressing_mode: FrameAddressingMode,
    components: [2]FrameAccessComponent,
    component_count: u2,
};

/// Condition codes for B.cond instructions.
pub const Cond = enum(u4) {
    eq = 0b0000, // equal (Z=1)
    ne = 0b0001, // not equal (Z=0)
    hs = 0b0010, // unsigned higher or same (C=1)
    lo = 0b0011, // unsigned lower (C=0)
    mi = 0b0100, // negative (N=1)
    pl = 0b0101, // positive or zero (N=0)
    vs = 0b0110, // overflow (V=1)
    vc = 0b0111, // no overflow (V=0)
    hi = 0b1000, // unsigned higher (C=1 & Z=0)
    ls = 0b1001, // unsigned lower or same (C=0 | Z=1)
    ge = 0b1010, // signed greater or equal (N=V)
    lt = 0b1011, // signed less than (N≠V)
    gt = 0b1100, // signed greater than (Z=0 & N=V)
    le = 0b1101, // signed less or equal (Z=1 | N≠V)
    al = 0b1110, // always

    pub fn invert(self: Cond) Cond {
        return @fromBackingInt(@intCast(@backingInt(self) ^ 1));
    }
};

/// Machine code buffer with AArch64 instruction encoding helpers.
pub const CodeBuffer = struct {
    bytes: std.ArrayListUnmanaged(u8) = .empty,
    allocator: std.mem.Allocator,
    peephole_options: peephole.Options = .{ .enabled = false },
    peephole_barrier: usize = 0,
    tmp0_write_epoch: u32 = 0,
    frame_reuse: FrameReuse = .{},

    pub fn init(allocator: std.mem.Allocator) CodeBuffer {
        return .{ .allocator = allocator };
    }

    pub fn initWithPeephole(allocator: std.mem.Allocator, options: peephole.Options) CodeBuffer {
        return .{ .allocator = allocator, .peephole_options = options };
    }

    pub fn deinit(self: *CodeBuffer) void {
        self.bytes.deinit(self.allocator);
    }

    pub fn len(self: *const CodeBuffer) usize {
        return self.bytes.items.len;
    }

    pub fn getCode(self: *const CodeBuffer) []const u8 {
        return self.bytes.items;
    }

    pub fn peepholeBarrier(self: *CodeBuffer) void {
        self.peephole_barrier = self.bytes.items.len;
        self.tmp0_write_epoch +%= 1;
    }

    /// Emit a 4-byte AArch64 instruction word (little-endian).
    pub fn emit32(self: *CodeBuffer, word: u32) !void {
        self.frame_reuse.observe(word);
        if (((word & 0x1F) == Reg.x16.encoding() and !fp_emit.onlyWritesVector(word)) or
            (word & 0xFC000000) == 0x94000000 or
            (word & 0xFFFFFC1F) == 0xD63F0000)
        {
            self.tmp0_write_epoch +%= 1;
        }
        if (self.peephole_options.enabled) {
            const prev1: ?u32 = if (self.bytes.items.len >= self.peephole_barrier + 4)
                std.mem.readInt(u32, self.bytes.items[self.bytes.items.len - 4 ..][0..4], .little)
            else
                null;
            const prev2: ?u32 = if (self.bytes.items.len >= self.peephole_barrier + 8)
                std.mem.readInt(u32, self.bytes.items[self.bytes.items.len - 8 ..][0..4], .little)
            else
                null;
            const result = peephole.optimizeWindow(prev2, prev1, word, self.peephole_options);
            if (result.replace_last) |replacement| {
                const bytes = std.mem.toBytes(std.mem.nativeToLittle(u32, replacement));
                @memcpy(self.bytes.items[self.bytes.items.len - 4 ..][0..4], &bytes);
                if (result.append_word == null) return;
            }
            if (result.append_word) |append| {
                const bytes = std.mem.toBytes(std.mem.nativeToLittle(u32, append));
                try self.bytes.appendSlice(self.allocator, &bytes);
                return;
            }
            return;
        }

        const bytes = std.mem.toBytes(std.mem.nativeToLittle(u32, word));
        try self.bytes.appendSlice(self.allocator, &bytes);
    }

    // ── Data Processing (Register) ──────────────────────────────────

    /// ADD Xd, Xn, Xm (64-bit register add)
    pub fn addRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // 1|00|01011|00|0|Rm|000000|Rn|Rd
        try self.emit32(0x8B000000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SUB Xd, Xn, Xm (64-bit register sub)
    pub fn subRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // 1|10|01011|00|0|Rm|000000|Rn|Rd
        try self.emit32(0xCB000000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// AArch64 logical immediate encoding (`N:immr:imms`) for `AND`, `ORR`,
    /// and `EOR` immediate instructions.
    pub const LogicalImm = struct {
        n: u1,
        immr: u6,
        imms: u6,

        pub fn bits(self: LogicalImm) u32 {
            return (@as(u32, self.n) << 22) |
                (@as(u32, self.immr) << 16) |
                (@as(u32, self.imms) << 10);
        }
    };

    /// Encode a 64-bit bitmask as an AArch64 logical immediate (`N:immr:imms`),
    /// or return `null` if `val` cannot be represented as a repeating rotated
    /// contiguous run of ones.
    pub fn encodeLogicalImm64(val: u64) ?LogicalImm {
        if (val == 0 or val == std.math.maxInt(u64)) return null;

        // Find the smallest repeating power-of-two element width in {2, 4, 8, 16, 32, 64}.
        var size: u7 = 64;
        while (size > 2) {
            const half: u6 = @intCast(size / 2);
            const mask: u64 = (@as(u64, 1) << half) - 1;
            if ((val & mask) != ((val >> half) & mask)) break;
            size = half;
        }

        const elem_mask: u64 = if (size == 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(size)) - 1;
        const elem: u64 = val & elem_mask;

        var ones: u7 = 0;
        var immr: u6 = 0;
        if ((elem & 1) == 0) {
            // Ones do not wrap around bit 0: must be a single contiguous run.
            const tz: u6 = @intCast(@ctz(elem));
            const shifted = elem >> tz;
            if ((shifted & (shifted + 1)) != 0) return null;
            ones = @intCast(@popCount(elem));
            immr = @intCast(size - tz);
        } else {
            // Bit 0 is 1: zeros in the element must form a single contiguous run.
            const inv = (~elem) & elem_mask;
            const tz0: u6 = @intCast(@ctz(inv));
            const shifted_inv = inv >> tz0;
            if ((shifted_inv & (shifted_inv + 1)) != 0) return null;
            const zeros: u7 = @intCast(@popCount(inv));
            ones = size - zeros;
            immr = @intCast(ones - tz0);
        }

        const n: u1 = if (size == 64) 1 else 0;
        const size_prefix: u6 = if (size == 64)
            0
        else
            @truncate(~(@as(u7, size) * 2 - 1));
        const imms: u6 = size_prefix | @as(u6, @intCast(ones - 1));
        return .{ .n = n, .immr = immr, .imms = imms };
    }

    /// Encode a 32-bit bitmask as an AArch64 32-bit logical immediate (`N=0, immr, imms`),
    /// or return `null` if `val` cannot be represented.
    pub fn encodeLogicalImm32(val: u32) ?LogicalImm {
        if (val == 0 or val == std.math.maxInt(u32)) return null;
        const rep: u64 = (@as(u64, val) << 32) | @as(u64, val);
        return encodeLogicalImm64(rep);
    }

    /// AND Xd, Xn, #imm (64-bit logical immediate)
    pub fn andImm64(self: *CodeBuffer, rd: Reg, rn: Reg, imm: LogicalImm) !void {
        std.debug.assert(rd != .sp and rn != .sp);
        try self.emit32(0x92000000 | imm.bits() | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// AND Wd, Wn, #imm (32-bit logical immediate)
    pub fn andImm32(self: *CodeBuffer, rd: Reg, rn: Reg, imm: LogicalImm) !void {
        std.debug.assert(rd != .sp and rn != .sp and imm.n == 0);
        try self.emit32(0x12000000 | imm.bits() | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ORR Xd, Xn, #imm (64-bit logical immediate)
    pub fn orrImm64(self: *CodeBuffer, rd: Reg, rn: Reg, imm: LogicalImm) !void {
        std.debug.assert(rd != .sp and rn != .sp);
        try self.emit32(0xB2000000 | imm.bits() | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ORR Wd, Wn, #imm (32-bit logical immediate)
    pub fn orrImm32(self: *CodeBuffer, rd: Reg, rn: Reg, imm: LogicalImm) !void {
        std.debug.assert(rd != .sp and rn != .sp and imm.n == 0);
        try self.emit32(0x32000000 | imm.bits() | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// EOR Xd, Xn, #imm (64-bit logical immediate)
    pub fn eorImm64(self: *CodeBuffer, rd: Reg, rn: Reg, imm: LogicalImm) !void {
        std.debug.assert(rd != .sp and rn != .sp);
        try self.emit32(0xD2000000 | imm.bits() | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// EOR Wd, Wn, #imm (32-bit logical immediate)
    pub fn eorImm32(self: *CodeBuffer, rd: Reg, rn: Reg, imm: LogicalImm) !void {
        std.debug.assert(rd != .sp and rn != .sp and imm.n == 0);
        try self.emit32(0x52000000 | imm.bits() | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ANDS Xd, Xn, #imm (64-bit logical immediate; rd == .xzr encodes TST Xn, #imm)
    pub fn andsImm64(self: *CodeBuffer, rd: Reg, rn: Reg, imm: LogicalImm) !void {
        std.debug.assert(rn != .sp);
        try self.emit32(0xF2000000 | imm.bits() | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ANDS Wd, Wn, #imm (32-bit logical immediate; rd == .xzr encodes TST Wn, #imm)
    pub fn andsImm32(self: *CodeBuffer, rd: Reg, rn: Reg, imm: LogicalImm) !void {
        std.debug.assert(rn != .sp and imm.n == 0);
        try self.emit32(0x72000000 | imm.bits() | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ANDS Xd, Xn, Xm (64-bit; rd == .xzr encodes TST Xn, Xm)
    pub fn andsRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        try self.emit32(0xEA000000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ANDS Wd, Wn, Wm (32-bit; rd == .xzr encodes TST Wn, Wm)
    pub fn andsRegReg32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        try self.emit32(0x6A000000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// UBFM Xd, Xn, #immr, #imms (64-bit unsigned bitfield move / UBFX)
    pub fn ubfm64(self: *CodeBuffer, rd: Reg, rn: Reg, immr: u6, imms: u6) !void {
        try self.emit32(0xD3400000 | (@as(u32, immr) << 16) |
            (@as(u32, imms) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// UBFM Wd, Wn, #immr, #imms (32-bit unsigned bitfield move / UBFX)
    pub fn ubfm32(self: *CodeBuffer, rd: Reg, rn: Reg, immr: u5, imms: u5) !void {
        try self.emit32(0x53000000 | (@as(u32, immr) << 16) |
            (@as(u32, imms) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SBFM Xd, Xn, #immr, #imms (64-bit signed bitfield move / SBFX)
    pub fn sbfm64(self: *CodeBuffer, rd: Reg, rn: Reg, immr: u6, imms: u6) !void {
        try self.emit32(0x93400000 | (@as(u32, immr) << 16) |
            (@as(u32, imms) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SBFM Wd, Wn, #immr, #imms (32-bit signed bitfield move / SBFX)
    pub fn sbfm32(self: *CodeBuffer, rd: Reg, rn: Reg, immr: u5, imms: u5) !void {
        try self.emit32(0x13000000 | (@as(u32, immr) << 16) |
            (@as(u32, imms) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    fn shiftOpBits(shift: ShiftOp) u32 {
        return switch (shift) {
            .lsl => 0,
            .lsr => 1,
            .asr => 2,
            .ror => 3,
        };
    }

    /// ADD Xd, Xn, Xm, <shift> #amount
    pub fn addRegShifted64(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        std.debug.assert(shift != .ror);
        try self.emit32(0x8B000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ADD Wd, Wn, Wm, <shift> #amount
    pub fn addRegShifted32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        std.debug.assert(shift != .ror and amount < 32);
        try self.emit32(0x0B000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SUB Xd, Xn, Xm, <shift> #amount
    pub fn subRegShifted64(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        std.debug.assert(shift != .ror);
        try self.emit32(0xCB000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SUB Wd, Wn, Wm, <shift> #amount
    pub fn subRegShifted32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        std.debug.assert(shift != .ror and amount < 32);
        try self.emit32(0x4B000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// AND Xd, Xn, Xm, <shift> #amount
    pub fn andRegShifted64(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        try self.emit32(0x8A000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// AND Wd, Wn, Wm, <shift> #amount
    pub fn andRegShifted32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        std.debug.assert(amount < 32);
        try self.emit32(0x0A000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ORR Xd, Xn, Xm, <shift> #amount
    pub fn orrRegShifted64(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        try self.emit32(0xAA000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ORR Wd, Wn, Wm, <shift> #amount
    pub fn orrRegShifted32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        std.debug.assert(amount < 32);
        try self.emit32(0x2A000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// EOR Xd, Xn, Xm, <shift> #amount
    pub fn eorRegShifted64(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        try self.emit32(0xCA000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// EOR Wd, Wn, Wm, <shift> #amount
    pub fn eorRegShifted32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amount: u6) !void {
        std.debug.assert(amount < 32);
        try self.emit32(0x4A000000 | (shiftOpBits(shift) << 22) | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, amount) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// AND Xd, Xn, Xm
    pub fn andRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // 1|00|01010|00|0|Rm|000000|Rn|Rd
        try self.emit32(0x8A000000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// AND Wd, Wn, #0x1f — mask a scalar i32x4 shift count modulo 32.
    pub fn andImm32Mask31(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        try self.emit32(0x12001000 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// AND Wd, Wn, #0x3f — mask a scalar i64x2 shift count modulo 64.
    pub fn andImm32Mask63(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        try self.emit32(0x12001400 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// AND Wd, Wn, #0xf — mask a scalar i16x8 shift count modulo 16.
    pub fn andImm32Mask15(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        try self.emit32(0x12000C00 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// AND Wd, Wn, #0x7 — mask a scalar i8x16 shift count modulo 8.
    pub fn andImm32Mask7(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        try self.emit32(0x12000800 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ORR Xd, Xn, Xm
    pub fn orrRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // 1|01|01010|00|0|Rm|000000|Rn|Rd
        try self.emit32(0xAA000000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// EOR Xd, Xn, Xm (exclusive or)
    pub fn eorRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // 1|10|01010|00|0|Rm|000000|Rn|Rd
        try self.emit32(0xCA000000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// MUL Xd, Xn, Xm (alias for MADD Xd, Xn, Xm, XZR)
    pub fn mulRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // 1|00|11011|000|Rm|0|11111|Rn|Rd  (Ra=XZR=31)
        try self.emit32(0x9B007C00 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SMULH / UMULH Xd, Xn, Xm: the high 64 bits of the 128-bit product.
    pub fn mulHigh(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, signed: bool) !void {
        try self.emit32(@as(u32, if (signed) 0x9B407C00 else 0x9BC07C00) | (@as(u32, rm.encoding()) << 16) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SUBS XZR, Xn, Xm (CMP alias — sets condition flags)
    pub fn cmpRegReg(self: *CodeBuffer, rn: Reg, rm: Reg) !void {
        // 1|11|01011|00|0|Rm|000000|Rn|11111
        try self.emit32(0xEB00001F | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5));
    }

    // ── Data Processing (Immediate) ─────────────────────────────────

    /// ADD Xd, Xn, #imm12 (64-bit immediate add). Rn may be SP.
    pub fn addImm(self: *CodeBuffer, rd: Reg, rn: Reg, imm12: u12) !void {
        // 1|00|100010|0|imm12|Rn|Rd
        try self.emit32(0x91000000 | (@as(u32, imm12) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ADD Xd, Xn, #imm12, LSL #12 (imm scaled by 4096).
    pub fn addImmShift12(self: *CodeBuffer, rd: Reg, rn: Reg, imm12: u12) !void {
        // sh=1 (bit 22) shifts the imm12 left by 12.
        try self.emit32(0x91400000 | (@as(u32, imm12) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SUB Xd, Xn, #imm12 (64-bit immediate sub). Rn may be SP.
    pub fn subImm(self: *CodeBuffer, rd: Reg, rn: Reg, imm12: u12) !void {
        // 1|10|100010|0|imm12|Rn|Rd
        try self.emit32(0xD1000000 | (@as(u32, imm12) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SUB Xd, Xn, #imm12, LSL #12 (imm scaled by 4096).
    pub fn subImmShift12(self: *CodeBuffer, rd: Reg, rn: Reg, imm12: u12) !void {
        try self.emit32(0xD1400000 | (@as(u32, imm12) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SUBS Xd, Xn, #imm12 — sets flags. Alias CMP when rd=XZR.
    pub fn subsImm(self: *CodeBuffer, rd: Reg, rn: Reg, imm12: u12) !void {
        try self.emit32(0xF1000000 | (@as(u32, imm12) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// CMP Xn, #imm12 (alias SUBS XZR, Xn, #imm12)
    pub fn cmpImm(self: *CodeBuffer, rn: Reg, imm12: u12) !void {
        try self.subsImm(.sp, rn, imm12); // reg 31 in SUBS = XZR
    }

    /// CMP Wn, #imm12 — 32-bit variant (alias SUBS WZR, Wn, #imm12)
    pub fn cmpImm32(self: *CodeBuffer, rn: Reg, imm12: u12) !void {
        // 0|11|100010|0|imm12|Rn|11111
        try self.emit32(0x7100001F | (@as(u32, imm12) << 10) |
            (@as(u32, rn.encoding()) << 5));
    }

    /// CMN Xn, #imm12 (alias ADDS XZR, Xn, #imm12)
    pub fn cmnImm(self: *CodeBuffer, rn: Reg, imm12: u12) !void {
        // 1|01|100010|0|imm12|Rn|11111
        try self.emit32(0xB100001F | (@as(u32, imm12) << 10) |
            (@as(u32, rn.encoding()) << 5));
    }

    /// CMN Wn, #imm12 — 32-bit variant (alias ADDS WZR, Wn, #imm12)
    pub fn cmnImm32(self: *CodeBuffer, rn: Reg, imm12: u12) !void {
        // 0|01|100010|0|imm12|Rn|11111
        try self.emit32(0x3100001F | (@as(u32, imm12) << 10) |
            (@as(u32, rn.encoding()) << 5));
    }

    /// SUBS WZR, Wn, Wm (32-bit CMP — sets flags)
    pub fn cmpRegReg32(self: *CodeBuffer, rn: Reg, rm: Reg) !void {
        // 0|11|01011|00|0|Rm|000000|Rn|11111
        try self.emit32(0x6B00001F | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5));
    }

    // ── Move ────────────────────────────────────────────────────────

    /// MOV Xd, Xn (alias for ORR Xd, XZR, Xn)
    /// NOTE: reg 31 in logical ops encodes XZR, *not* SP. Use `movFromSp`
    /// for `mov Xd, sp` (that's ADD Xd, SP, #0).
    pub fn movRegReg(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        try self.orrRegReg(rd, .sp, rn); // sp encodes as XZR in logic ops
    }

    /// MOV Xd, SP  (alias for ADD Xd, SP, #0). Needed because ORR treats
    /// reg 31 as XZR, not SP.
    pub fn movFromSp(self: *CodeBuffer, rd: Reg) !void {
        try self.addImm(rd, .sp, 0);
    }

    /// MOV SP, Xn  (alias for ADD SP, Xn, #0).
    pub fn movToSp(self: *CodeBuffer, rn: Reg) !void {
        try self.addImm(.sp, rn, 0);
    }

    /// MOV Wd, Wn (32-bit — zero-extends into Xd)
    pub fn movRegReg32(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        // ORR Wd, WZR, Wn: 0|01|01010|00|0|Rm|000000|11111|Rd
        try self.emit32(0x2A0003E0 | (@as(u32, rn.encoding()) << 16) | rd.encoding());
    }

    /// MOVZ Xd, #imm16 (move wide with zero, optionally shifted)
    pub fn movz(self: *CodeBuffer, rd: Reg, imm16: u16, shift: u2) !void {
        // 1|10|100101|hw|imm16|Rd
        try self.emit32(0xD2800000 | (@as(u32, shift) << 21) |
            (@as(u32, imm16) << 5) | rd.encoding());
    }

    /// MOVK Xd, #imm16, LSL #shift (move wide with keep)
    pub fn movk(self: *CodeBuffer, rd: Reg, imm16: u16, shift: u2) !void {
        // 1|11|100101|hw|imm16|Rd
        try self.emit32(0xF2800000 | (@as(u32, shift) << 21) |
            (@as(u32, imm16) << 5) | rd.encoding());
    }

    /// Set Xd to the zero-extended 32-bit value.
    pub fn movImm32(self: *CodeBuffer, rd: Reg, val: i32) !void {
        try int_const.materialize(self, rd, @as(u32, @bitCast(val)));
    }

    pub fn movImm64(self: *CodeBuffer, rd: Reg, val: u64) !void {
        try int_const.materialize(self, rd, val);
    }

    // ── Control Flow ────────────────────────────────────────────────

    /// B imm26 (unconditional branch, PC-relative ±128MB)
    pub fn b(self: *CodeBuffer, offset_words: i26) !void {
        const imm: u32 = @as(u32, @as(u26, @bitCast(offset_words)));
        try self.emit32(0x14000000 | imm);
    }

    /// BL imm26 (branch with link / call)
    pub fn bl(self: *CodeBuffer, offset_words: i26) !void {
        const imm: u32 = @as(u32, @as(u26, @bitCast(offset_words)));
        try self.emit32(0x94000000 | imm);
    }

    /// B.cond imm19 (conditional branch)
    pub fn bCond(self: *CodeBuffer, cond: Cond, offset_words: i19) !void {
        const imm: u32 = @as(u32, @as(u19, @bitCast(offset_words)));
        try self.emit32(0x54000000 | (imm << 5) | @backingInt(cond));
    }

    /// BLR Xn (branch to register with link / indirect call)
    pub fn blr(self: *CodeBuffer, rn: Reg) !void {
        try self.emit32(0xD63F0000 | (@as(u32, rn.encoding()) << 5));
    }

    /// BR Xn (branch to register, no link — used for tail calls)
    pub fn br(self: *CodeBuffer, rn: Reg) !void {
        try self.emit32(0xD61F0000 | (@as(u32, rn.encoding()) << 5));
    }

    /// ADR Xd, #offset_bytes (PC-relative address within ±1 MiB)
    pub fn adr(self: *CodeBuffer, rd: Reg, offset_bytes: i21) !void {
        const uoff: u21 = @bitCast(offset_bytes);
        const immlo: u32 = @as(u32, uoff & 0b11) << 29;
        const immhi: u32 = @as(u32, uoff >> 2) << 5;
        try self.emit32(0x10000000 | immlo | immhi | rd.encoding());
    }

    /// RET (return via LR, alias for BR X30)
    pub fn ret(self: *CodeBuffer) !void {
        try self.emit32(0xD65F03C0);
    }

    /// BRK #imm16 (breakpoint — trap)
    pub fn brk(self: *CodeBuffer, imm16: u16) !void {
        try self.emit32(0xD4200000 | (@as(u32, imm16) << 5));
    }

    /// NOP
    pub fn nop(self: *CodeBuffer) !void {
        try self.emit32(0xD503201F);
    }

    // ── Memory Access ───────────────────────────────────────────────

    /// LDR Xt, [Xn, #imm12*8] (64-bit load, unsigned offset scaled by 8)
    pub fn ldrImm(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        // 11|111|00|11|0|imm12|Rn|Rt
        try self.emit32(0xF9400000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// STR Xt, [Xn, #imm12*8] (64-bit store, unsigned offset scaled by 8)
    pub fn strImm(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        // 11|111|00|10|0|imm12|Rn|Rt
        try self.emit32(0xF9000000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDR Wt, [Xn, #imm12*4] (32-bit load, unsigned offset scaled by 4)
    pub fn ldrImm32(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0xB9400000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// STR Wt, [Xn, #imm12*4] (32-bit store, unsigned offset scaled by 4)
    pub fn strImm32(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0xB9000000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDRB Wt, [Xn, #imm12] (zero-extended byte load, unscaled offset).
    pub fn ldrbImm(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0x39400000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// STRB Wt, [Xn, #imm12] (byte store, unscaled offset).
    pub fn strbImm(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0x39000000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDRH Wt, [Xn, #imm12*2] (zero-extended halfword load, scaled by 2).
    pub fn ldrhImm(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0x79400000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// STRH Wt, [Xn, #imm12*2] (halfword store, scaled by 2).
    pub fn strhImm(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0x79000000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDRSB Xt, [Xn, #imm12] (sign-extend byte → 64-bit).
    pub fn ldrsbImm64(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0x39800000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDRSB Wt, [Xn, #imm12] (sign-extend byte → 32-bit, zero-ext upper).
    pub fn ldrsbImm32(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0x39C00000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDRSH Xt, [Xn, #imm12*2] (sign-extend halfword → 64-bit).
    pub fn ldrshImm64(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0x79800000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDRSH Wt, [Xn, #imm12*2] (sign-extend halfword → 32-bit, zero-ext upper).
    pub fn ldrshImm32(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0x79C00000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDRSW Xt, [Xn, #imm12*4] (sign-extend word → 64-bit).
    pub fn ldrswImm(self: *CodeBuffer, rt: Reg, rn: Reg, offset: u12) !void {
        try self.emit32(0xB9800000 | (@as(u32, offset) << 10) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    fn loadStoreRegOffset(self: *CodeBuffer, opcode: u32, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.emit32(opcode | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDR Xt, [Xn, Xm] (64-bit load, unshifted register offset).
    pub fn ldrRegOffset(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xF8606800, rt, rn, rm);
    }

    /// STR Xt, [Xn, Xm] (64-bit store, unshifted register offset).
    pub fn strRegOffset(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xF8206800, rt, rn, rm);
    }

    /// LDR Wt, [Xn, Xm] (32-bit load, unshifted register offset).
    pub fn ldrRegOffset32(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xB8606800, rt, rn, rm);
    }

    /// STR Wt, [Xn, Xm] (32-bit store, unshifted register offset).
    pub fn strRegOffset32(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xB8206800, rt, rn, rm);
    }

    /// LDRB Wt, [Xn, Xm] (zero-extended byte load).
    pub fn ldrbRegOffset(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x38606800, rt, rn, rm);
    }

    /// STRB Wt, [Xn, Xm] (byte store).
    pub fn strbRegOffset(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x38206800, rt, rn, rm);
    }

    /// LDRH Wt, [Xn, Xm] (zero-extended halfword load).
    pub fn ldrhRegOffset(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x78606800, rt, rn, rm);
    }

    /// STRH Wt, [Xn, Xm] (halfword store).
    pub fn strhRegOffset(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x78206800, rt, rn, rm);
    }

    /// LDRSB Xt, [Xn, Xm] (sign-extend byte → 64-bit).
    pub fn ldrsbRegOffset64(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x38A06800, rt, rn, rm);
    }

    /// LDRSB Wt, [Xn, Xm] (sign-extend byte → 32-bit).
    pub fn ldrsbRegOffset32(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x38E06800, rt, rn, rm);
    }

    /// LDRSH Xt, [Xn, Xm] (sign-extend halfword → 64-bit).
    pub fn ldrshRegOffset64(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x78A06800, rt, rn, rm);
    }

    /// LDRSH Wt, [Xn, Xm] (sign-extend halfword → 32-bit).
    pub fn ldrshRegOffset32(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x78E06800, rt, rn, rm);
    }

    /// LDRSW Xt, [Xn, Xm] (sign-extend word → 64-bit).
    pub fn ldrswRegOffset(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xB8A06800, rt, rn, rm);
    }

    /// LDR Xt, [Xn, Wm, UXTW] (64-bit load, zero-extended 32-bit register offset).
    pub fn ldrRegOffsetUxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xF8604800, rt, rn, rm);
    }

    /// STR Xt, [Xn, Wm, UXTW] (64-bit store, zero-extended 32-bit register offset).
    pub fn strRegOffsetUxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xF8204800, rt, rn, rm);
    }

    /// LDR Wt, [Xn, Wm, UXTW] (32-bit load, zero-extended 32-bit register offset).
    pub fn ldrRegOffset32Uxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xB8604800, rt, rn, rm);
    }

    /// STR Wt, [Xn, Wm, UXTW] (32-bit store, zero-extended 32-bit register offset).
    pub fn strRegOffset32Uxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xB8204800, rt, rn, rm);
    }

    /// LDRB Wt, [Xn, Wm, UXTW] (zero-extended byte load, UXTW register offset).
    pub fn ldrbRegOffsetUxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x38604800, rt, rn, rm);
    }

    /// STRB Wt, [Xn, Wm, UXTW] (byte store, UXTW register offset).
    pub fn strbRegOffsetUxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x38204800, rt, rn, rm);
    }

    /// LDRH Wt, [Xn, Wm, UXTW] (zero-extended halfword load, UXTW register offset).
    pub fn ldrhRegOffsetUxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x78604800, rt, rn, rm);
    }

    /// STRH Wt, [Xn, Wm, UXTW] (halfword store, UXTW register offset).
    pub fn strhRegOffsetUxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x78204800, rt, rn, rm);
    }

    /// LDRSB Xt, [Xn, Wm, UXTW] (sign-extend byte → 64-bit, UXTW register offset).
    pub fn ldrsbRegOffset64Uxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x38A04800, rt, rn, rm);
    }

    /// LDRSB Wt, [Xn, Wm, UXTW] (sign-extend byte → 32-bit, UXTW register offset).
    pub fn ldrsbRegOffset32Uxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x38E04800, rt, rn, rm);
    }

    /// LDRSH Xt, [Xn, Wm, UXTW] (sign-extend halfword → 64-bit, UXTW register offset).
    pub fn ldrshRegOffset64Uxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x78A04800, rt, rn, rm);
    }

    /// LDRSH Wt, [Xn, Wm, UXTW] (sign-extend halfword → 32-bit, UXTW register offset).
    pub fn ldrshRegOffset32Uxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0x78E04800, rt, rn, rm);
    }

    /// LDRSW Xt, [Xn, Wm, UXTW] (sign-extend word → 64-bit, UXTW register offset).
    pub fn ldrswRegOffsetUxtw(self: *CodeBuffer, rt: Reg, rn: Reg, rm: Reg) !void {
        try self.loadStoreRegOffset(0xB8A04800, rt, rn, rm);
    }

    /// STP Xt1, Xt2, [Xn, #imm7*8]! (store pair, pre-index)
    pub fn stpPre(self: *CodeBuffer, rt1: Reg, rt2: Reg, rn: Reg, imm7: i7) !void {
        const imm: u32 = @as(u32, @as(u7, @bitCast(imm7)));
        try self.emit32(0xA9800000 | (imm << 15) |
            (@as(u32, rt2.encoding()) << 10) | (@as(u32, rn.encoding()) << 5) | rt1.encoding());
    }

    /// LDP Xt1, Xt2, [Xn], #imm7*8 (load pair, post-index)
    pub fn ldpPost(self: *CodeBuffer, rt1: Reg, rt2: Reg, rn: Reg, imm7: i7) !void {
        const imm: u32 = @as(u32, @as(u7, @bitCast(imm7)));
        try self.emit32(0xA8C00000 | (imm << 15) |
            (@as(u32, rt2.encoding()) << 10) | (@as(u32, rn.encoding()) << 5) | rt1.encoding());
    }

    /// STP Xt1, Xt2, [Xn, #imm7*8] (signed-offset, no writeback)
    pub fn stpImm(self: *CodeBuffer, rt1: Reg, rt2: Reg, rn: Reg, imm7: i7) !void {
        const imm: u32 = @as(u32, @as(u7, @bitCast(imm7)));
        try self.emit32(0xA9000000 | (imm << 15) |
            (@as(u32, rt2.encoding()) << 10) | (@as(u32, rn.encoding()) << 5) | rt1.encoding());
    }

    /// LDP Xt1, Xt2, [Xn, #imm7*8] (signed-offset, no writeback)
    pub fn ldpImm(self: *CodeBuffer, rt1: Reg, rt2: Reg, rn: Reg, imm7: i7) !void {
        const imm: u32 = @as(u32, @as(u7, @bitCast(imm7)));
        try self.emit32(0xA9400000 | (imm << 15) |
            (@as(u32, rt2.encoding()) << 10) | (@as(u32, rn.encoding()) << 5) | rt1.encoding());
    }

    // ── Conditional / Shift / Bit Ops ───────────────────────────────

    /// CSET Xd, cond — set Xd = 1 if cond else 0 (alias CSINC Xd, XZR, XZR, !cond).
    pub fn cset(self: *CodeBuffer, rd: Reg, cond: Cond) !void {
        const inv: u4 = @backingInt(cond) ^ 1; // invert condition
        // CSINC Xd, XZR, XZR, !cond: 1|0|0|11010100|Rm(11111)|cond|01|Rn(11111)|Rd
        try self.emit32(0x9A9F07E0 | (@as(u32, inv) << 12) | rd.encoding());
    }

    /// CSET Wd, cond — 32-bit variant (zero-extends into Xd).
    pub fn cset32(self: *CodeBuffer, rd: Reg, cond: Cond) !void {
        const inv: u4 = @backingInt(cond) ^ 1;
        try self.emit32(0x1A9F07E0 | (@as(u32, inv) << 12) | rd.encoding());
    }

    /// CSEL Xd, Xn, Xm, cond — Xd = (cond) ? Xn : Xm
    pub fn csel(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, cond: Cond) !void {
        // 1|0|0|11010100|Rm|cond|00|Rn|Rd
        try self.emit32(0x9A800000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, @backingInt(cond)) << 12) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// CSEL Wd, Wn, Wm, cond — 32-bit variant.
    pub fn csel32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, cond: Cond) !void {
        try self.emit32(0x1A800000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, @backingInt(cond)) << 12) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// CSINC Xd, Xn, Xm, cond — Xd = (cond) ? Xn : (Xm + 1)
    pub fn csinc(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, cond: Cond) !void {
        try self.emit32(0x9A800400 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, @backingInt(cond)) << 12) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// CSINC Wd, Wn, Wm, cond — 32-bit variant.
    pub fn csinc32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, cond: Cond) !void {
        try self.emit32(0x1A800400 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, @backingInt(cond)) << 12) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// LSLV/LSRV/ASRV/RORV Xd, Xn, Xm (variable shift, 64-bit)
    pub fn shiftRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, op: ShiftOp) !void {
        // 1|0|0|11010110|Rm|0010|op|Rn|Rd
        const opc: u2 = switch (op) {
            .lsl => 0b00,
            .lsr => 0b01,
            .asr => 0b10,
            .ror => 0b11,
        };
        try self.emit32(0x9AC02000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, opc) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// 32-bit variable shift (mask count by 5 per AArch64 semantics — matches wasm i32).
    pub fn shiftRegReg32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, op: ShiftOp) !void {
        const opc: u2 = switch (op) {
            .lsl => 0b00,
            .lsr => 0b01,
            .asr => 0b10,
            .ror => 0b11,
        };
        try self.emit32(0x1AC02000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, opc) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    pub const ShiftOp = enum { lsl, lsr, asr, ror };

    /// SDIV Xd, Xn, Xm (signed divide, 64-bit). Rounds toward zero. Divide
    /// by zero yields 0 (no trap); INT_MIN/-1 yields INT_MIN (no trap) —
    /// caller must emit wasm traps.
    pub fn sdivRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // 1|0|0|11010110|Rm|000011|Rn|Rd
        try self.emit32(0x9AC00C00 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SDIV Wd, Wn, Wm (signed divide, 32-bit).
    pub fn sdivRegReg32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        try self.emit32(0x1AC00C00 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// UDIV Xd, Xn, Xm (unsigned divide, 64-bit).
    pub fn udivRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // 1|0|0|11010110|Rm|000010|Rn|Rd
        try self.emit32(0x9AC00800 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// UDIV Wd, Wn, Wm (unsigned divide, 32-bit).
    pub fn udivRegReg32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        try self.emit32(0x1AC00800 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// MADD Xd, Xn, Xm, Xa — Xd = Xa + Xn*Xm (64-bit).
    pub fn maddRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, ra: Reg) !void {
        // 1|00|11011|000|Rm|0|Ra|Rn|Rd
        try self.emit32(0x9B000000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, ra.encoding()) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// MADD Wd, Wn, Wm, Wa (32-bit).
    pub fn maddRegReg32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, ra: Reg) !void {
        try self.emit32(0x1B000000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, ra.encoding()) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// MSUB Xd, Xn, Xm, Xa — Xd = Xa - Xn*Xm (64-bit).
    pub fn msubRegReg(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, ra: Reg) !void {
        // 1|00|11011|000|Rm|1|Ra|Rn|Rd
        try self.emit32(0x9B008000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, ra.encoding()) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// MSUB Wd, Wn, Wm, Wa (32-bit).
    pub fn msubRegReg32(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg, ra: Reg) !void {
        try self.emit32(0x1B008000 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, ra.encoding()) << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    // ── Scalar FPU ops ──────────────────────────────────────────────
    // The AArch64 backend currently has no V-register allocator; float
    // values flow through the integer register file (matching the
    // don't-care upper-bits convention used by sub-word integer ops).
    // For the actual FPU computation we shuttle values through scratch
    // V-regs V0/V1 (non-allocatable) via FMOV. This mirrors the way
    // emitFSignBit uses integer EOR/AND on the raw bit pattern, but
    // gives us access to the hardware's rounding / denormal / NaN
    // semantics for add/sub/mul/div/sqrt/min/max and the various
    // float→int conversions.

    /// FMOV Sd, Wn — copy bits from a W register into the low 32 bits
    /// of a scalar V register (other lanes zeroed).
    pub fn fmovSFromGp32(self: *CodeBuffer, vd: u5, rn: Reg) !void {
        // sf=0 type=00 rmode=00 opcode=111 : 0001 1110 0010 0111 0000 00 Rn Rd
        try self.emit32(0x1E270000 | (@as(u32, rn.encoding()) << 5) | vd);
    }

    /// FMOV Wd, Sn — copy low 32 bits of a scalar V register into a W
    /// register. Upper 32 bits of the destination X register are zeroed.
    pub fn fmovGpFromS32(self: *CodeBuffer, rd: Reg, vn: u5) !void {
        // sf=0 type=00 rmode=00 opcode=110
        try self.emit32(0x1E260000 | (@as(u32, vn) << 5) | rd.encoding());
    }

    /// FMOV Dd, Xn — copy bits from an X register into the low 64 bits
    /// of a scalar V register.
    pub fn fmovDFromGp64(self: *CodeBuffer, vd: u5, rn: Reg) !void {
        // sf=1 type=01 rmode=00 opcode=111
        try self.emit32(0x9E670000 | (@as(u32, rn.encoding()) << 5) | vd);
    }

    /// FMOV Xd, Dn — copy low 64 bits of a scalar V register into an X
    /// register.
    pub fn fmovGpFromD64(self: *CodeBuffer, rd: Reg, vn: u5) !void {
        // sf=1 type=01 rmode=00 opcode=110
        try self.emit32(0x9E660000 | (@as(u32, vn) << 5) | rd.encoding());
    }

    /// Kind of scalar FPU binary op. Values are the opcode bits [15:12]
    /// in the `Floating-point data-processing (2 source)` encoding.
    pub const FBinOp = enum(u4) {
        mul = 0b0000,
        div = 0b0001,
        add = 0b0010,
        sub = 0b0011,
        max = 0b0100,
        min = 0b0101,
    };

    fn emitFBinOp(self: *CodeBuffer, is_f64: bool, op: FBinOp, vd: u5, vn: u5, vm: u5) !void {
        // 0001 1110 0 ty 1 Rm opcode 10 Rn Rd
        //   ty: 00 = single (f32), 01 = double (f64), bit 22
        const ty: u32 = if (is_f64) 1 else 0;
        const base: u32 = 0x1E200800 | (ty << 22);
        const opcode_bits: u32 = @as(u32, @backingInt(op)) << 12;
        try self.emit32(base | opcode_bits |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    pub fn faddScalar(self: *CodeBuffer, is_f64: bool, vd: u5, vn: u5, vm: u5) !void {
        return self.emitFBinOp(is_f64, .add, vd, vn, vm);
    }

    pub fn fsubScalar(self: *CodeBuffer, is_f64: bool, vd: u5, vn: u5, vm: u5) !void {
        return self.emitFBinOp(is_f64, .sub, vd, vn, vm);
    }

    pub fn fmulScalar(self: *CodeBuffer, is_f64: bool, vd: u5, vn: u5, vm: u5) !void {
        return self.emitFBinOp(is_f64, .mul, vd, vn, vm);
    }

    pub fn fdivScalar(self: *CodeBuffer, is_f64: bool, vd: u5, vn: u5, vm: u5) !void {
        return self.emitFBinOp(is_f64, .div, vd, vn, vm);
    }

    /// FSQRT Sd, Sn / FSQRT Dd, Dn (floating-point data-processing 1 source).
    pub fn fsqrtScalar(self: *CodeBuffer, is_f64: bool, vd: u5, vn: u5) !void {
        // 0001 1110 0 ty 1 00001 10000 Rn Rd
        const ty: u32 = if (is_f64) 1 else 0;
        try self.emit32(0x1E21C000 | (ty << 22) | (@as(u32, vn) << 5) | vd);
    }

    /// FMIN Sd, Sn, Sm / FMIN Dd, Dn, Dm — IEEE-754 minNum.
    /// NaN-propagating (matches wasm's f.min for non-NaN inputs).
    pub fn fminScalar(self: *CodeBuffer, is_f64: bool, vd: u5, vn: u5, vm: u5) !void {
        return self.emitFBinOp(is_f64, .min, vd, vn, vm);
    }

    /// FMAX Sd, Sn, Sm / FMAX Dd, Dn, Dm — IEEE-754 maxNum.
    pub fn fmaxScalar(self: *CodeBuffer, is_f64: bool, vd: u5, vn: u5, vm: u5) !void {
        return self.emitFBinOp(is_f64, .max, vd, vn, vm);
    }

    /// Rounding mode for FRINT* (floating-point round to integral).
    /// Values are opcode[2:0] at bits [17:15] in the 1-source FP encoding;
    /// opcode[5:3] is the fixed prefix `001` already present in the base.
    pub const FRoundMode = enum(u3) {
        /// FRINTN — round to nearest, ties to even (wasm f.nearest).
        nearest = 0b000,
        /// FRINTP — round toward +inf (wasm f.ceil).
        ceil = 0b001,
        /// FRINTM — round toward -inf (wasm f.floor).
        floor = 0b010,
        /// FRINTZ — round toward zero, a.k.a. truncate (wasm f.trunc).
        trunc = 0b011,
    };

    /// FRINTN/P/M/Z Sd, Sn / FRINTN/P/M/Z Dd, Dn — round to integral.
    pub fn frintScalar(self: *CodeBuffer, is_f64: bool, mode: FRoundMode, vd: u5, vn: u5) !void {
        // 0001 1110 0 ty 1 001 <mode:3> 10000 Rn Rd
        const ty: u32 = if (is_f64) 1 else 0;
        const m: u32 = @backingInt(mode);
        try self.emit32(0x1E244000 | (ty << 22) | (m << 15) |
            (@as(u32, vn) << 5) | vd);
    }

    /// CNT Vd.8B, Vn.8B — population count per byte in the low 64 bits of
    /// a V register. Each destination byte holds popcount(0..=8) of the
    /// corresponding source byte. Used to implement wasm i32/i64.popcnt
    /// by following with ADDV B, Bd, Vn.8B to sum all bytes.
    pub fn cnt8b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        // 0 Q 1 01110 size 10000 00101 10 Rn Rd, Q=0 (8B), size=00
        try self.emit32(0x0E205800 | (@as(u32, vn) << 5) | vd);
    }

    /// CNT Vd.16B, Vn.16B — population count per byte in a 128-bit vector.
    /// Each destination byte holds popcount(0..=8) of the corresponding source byte.
    pub fn cnt16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        // 0 Q 1 01110 size 10000 00101 10 Rn Rd, Q=1 (16B), size=00
        try self.emit32(0x4E205800 | (@as(u32, vn) << 5) | vd);
    }

    /// ADDV Bd, Vn.8B — sum all 8 bytes of Vn into the low byte of Vd.
    pub fn addvB8b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        // 0 Q 0 01110 size 11000 11011 10 Rn Rd, Q=0, size=00
        try self.emit32(0x0E31B800 | (@as(u32, vn) << 5) | vd);
    }

    /// ADDP Vd.16B, Vn.16B, Vm.16B — pairwise add bytes.
    pub fn addp16b(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4E20BC00 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// ADDP Vd.4S, Vn.4S, Vm.4S — pairwise add words.
    pub fn addp4s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4EA0BC00 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// ADDV Hd, Vn.8H — sum all 8 halfwords into the low halfword of Vd.
    pub fn addvH8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4E71B800 | (@as(u32, vn) << 5) | vd);
    }

    /// ADDV Sd, Vn.4S — sum all 4 words into the low word of Vd.
    pub fn addvS4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4EB1B800 | (@as(u32, vn) << 5) | vd);
    }

    /// ADDP Dd, Vn.2D — pairwise add two doublewords into scalar Dd.
    pub fn addpDScalar(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x5EF1B800 | (@as(u32, vn) << 5) | vd);
    }

    /// UMAXV Bd, Vn.16B — unsigned maximum across all 16 bytes.
    pub fn umaxvB16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E30A800 | (@as(u32, vn) << 5) | vd);
    }

    /// SSHR Vd.16B, Vn.16B, #7 — copy each byte sign bit to all lane bits.
    pub fn sshr16b7(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4F090400 | (@as(u32, vn) << 5) | vd);
    }

    /// SSHR Vd.8H, Vn.8H, #15 — copy each halfword sign bit to all lane bits.
    pub fn sshr8h15(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4F110400 | (@as(u32, vn) << 5) | vd);
    }

    /// SSHR Vd.4S, Vn.4S, #31 — copy each word sign bit to all lane bits.
    pub fn sshr4s31(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4F210400 | (@as(u32, vn) << 5) | vd);
    }

    /// SSHR Vd.2D, Vn.2D, #63 — copy each doubleword sign bit to all lane bits.
    pub fn sshr2d63(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4F410400 | (@as(u32, vn) << 5) | vd);
    }

    /// UMINV Bd, Vn.16B — unsigned minimum across all 16 bytes.
    pub fn uminvB16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E31A800 | (@as(u32, vn) << 5) | vd);
    }

    /// UMINV Hd, Vn.8H — unsigned minimum across all 8 halfwords.
    pub fn uminvH8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E71A800 | (@as(u32, vn) << 5) | vd);
    }

    /// UMINV Sd, Vn.4S — unsigned minimum across all 4 words.
    pub fn uminvS4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6EB1A800 | (@as(u32, vn) << 5) | vd);
    }

    /// LDR Qt, [Xn] — full-width 128-bit vector load.
    pub fn ldrQ(self: *CodeBuffer, vt: u5, rn: Reg) !void {
        try self.emit32(0x3DC00000 | (@as(u32, rn.encoding()) << 5) | vt);
    }

    /// LDR St, [Xn] — 32-bit SIMD&FP scalar load; upper Q bits are zeroed.
    pub fn ldrS(self: *CodeBuffer, vt: u5, rn: Reg) !void {
        try self.emit32(0xBD400000 | (@as(u32, rn.encoding()) << 5) | vt);
    }

    /// LDR Dt, [Xn] — 64-bit SIMD&FP scalar load; upper Q bits are zeroed.
    pub fn ldrD(self: *CodeBuffer, vt: u5, rn: Reg) !void {
        try self.emit32(0xFD400000 | (@as(u32, rn.encoding()) << 5) | vt);
    }

    fn ld1r(self: *CodeBuffer, vt: u5, rn: Reg, size: u2) !void {
        try self.emit32(0x4D40C000 |
            (@as(u32, size) << 10) |
            (@as(u32, rn.encoding()) << 5) |
            vt);
    }

    /// LD1R { Vt.16B }, [Xn] — load one byte and broadcast to all lanes.
    pub fn ld1r16b(self: *CodeBuffer, vt: u5, rn: Reg) !void {
        try self.ld1r(vt, rn, 0);
    }

    /// LD1R { Vt.8H }, [Xn] — load one halfword and broadcast to all lanes.
    pub fn ld1r8h(self: *CodeBuffer, vt: u5, rn: Reg) !void {
        try self.ld1r(vt, rn, 1);
    }

    /// LD1R { Vt.4S }, [Xn] — load one word and broadcast to all lanes.
    pub fn ld1r4s(self: *CodeBuffer, vt: u5, rn: Reg) !void {
        try self.ld1r(vt, rn, 2);
    }

    /// LD1R { Vt.2D }, [Xn] — load one doubleword and broadcast to all lanes.
    pub fn ld1r2d(self: *CodeBuffer, vt: u5, rn: Reg) !void {
        try self.ld1r(vt, rn, 3);
    }

    const Ld1LaneWidth = enum { b, h, s, d };

    fn ld1Lane(self: *CodeBuffer, vt: u5, width: Ld1LaneWidth, lane: u8, rn: Reg) !void {
        const lane_u32: u32 = @intCast(lane);
        const q: u32 = switch (width) {
            .b => lane_u32 >> 3,
            .h => lane_u32 >> 2,
            .s => lane_u32 >> 1,
            .d => lane_u32,
        };
        const index_bits: u32 = switch (width) {
            .b => (lane_u32 & 0x7) << 10,
            .h => 0x4000 | ((lane_u32 & 0x3) << 11),
            .s => 0x8000 | ((lane_u32 & 0x1) << 12),
            .d => 0x8400,
        };
        try self.emit32(0x0D400000 |
            (q << 30) |
            index_bits |
            (@as(u32, rn.encoding()) << 5) |
            vt);
    }

    /// LD1 { Vt.B }[lane], [Xn] — load one byte lane, preserving other lanes.
    pub fn ld1LaneB(self: *CodeBuffer, vt: u5, lane: u4, rn: Reg) !void {
        try self.ld1Lane(vt, .b, lane, rn);
    }

    /// LD1 { Vt.H }[lane], [Xn] — load one halfword lane, preserving other lanes.
    pub fn ld1LaneH(self: *CodeBuffer, vt: u5, lane: u3, rn: Reg) !void {
        try self.ld1Lane(vt, .h, lane, rn);
    }

    /// LD1 { Vt.S }[lane], [Xn] — load one word lane, preserving other lanes.
    pub fn ld1LaneS(self: *CodeBuffer, vt: u5, lane: u2, rn: Reg) !void {
        try self.ld1Lane(vt, .s, lane, rn);
    }

    /// LD1 { Vt.D }[lane], [Xn] — load one doubleword lane, preserving other lanes.
    pub fn ld1LaneD(self: *CodeBuffer, vt: u5, lane: u1, rn: Reg) !void {
        try self.ld1Lane(vt, .d, lane, rn);
    }

    const St1LaneWidth = enum { b, h, s, d };

    fn st1Lane(self: *CodeBuffer, vt: u5, width: St1LaneWidth, lane: u8, rn: Reg) !void {
        const lane_u32: u32 = @intCast(lane);
        const q: u32 = switch (width) {
            .b => lane_u32 >> 3,
            .h => lane_u32 >> 2,
            .s => lane_u32 >> 1,
            .d => lane_u32,
        };
        const index_bits: u32 = switch (width) {
            .b => (lane_u32 & 0x7) << 10,
            .h => 0x4000 | ((lane_u32 & 0x3) << 11),
            .s => 0x8000 | ((lane_u32 & 0x1) << 12),
            .d => 0x8400,
        };
        try self.emit32(0x0D000000 |
            (q << 30) |
            index_bits |
            (@as(u32, rn.encoding()) << 5) |
            vt);
    }

    /// ST1 { Vt.B }[lane], [Xn] — store one byte lane.
    pub fn st1LaneB(self: *CodeBuffer, vt: u5, lane: u4, rn: Reg) !void {
        try self.st1Lane(vt, .b, lane, rn);
    }

    /// ST1 { Vt.H }[lane], [Xn] — store one halfword lane.
    pub fn st1LaneH(self: *CodeBuffer, vt: u5, lane: u3, rn: Reg) !void {
        try self.st1Lane(vt, .h, lane, rn);
    }

    /// ST1 { Vt.S }[lane], [Xn] — store one word lane.
    pub fn st1LaneS(self: *CodeBuffer, vt: u5, lane: u2, rn: Reg) !void {
        try self.st1Lane(vt, .s, lane, rn);
    }

    /// ST1 { Vt.D }[lane], [Xn] — store one doubleword lane.
    pub fn st1LaneD(self: *CodeBuffer, vt: u5, lane: u1, rn: Reg) !void {
        try self.st1Lane(vt, .d, lane, rn);
    }

    /// STR Qt, [Xn] — full-width 128-bit vector store.
    pub fn strQ(self: *CodeBuffer, vt: u5, rn: Reg) !void {
        try self.emit32(0x3D800000 | (@as(u32, rn.encoding()) << 5) | vt);
    }

    /// INS Vd.D[lane], Xn (alias: MOV Vd.D[lane], Xn).
    pub fn insDFromGp64(self: *CodeBuffer, vd: u5, lane: u1, rn: Reg) !void {
        try self.emit32(0x4E081C00 |
            (@as(u32, lane) << 20) |
            (@as(u32, rn.encoding()) << 5) |
            vd);
    }

    /// DUP Vd.4S, Wn.
    pub fn dup4sFromGp32(self: *CodeBuffer, vd: u5, rn: Reg) !void {
        try self.emit32(0x4E040C00 | (@as(u32, rn.encoding()) << 5) | vd);
    }

    /// DUP Vd.2D, Xn.
    pub fn dup2dFromGp64(self: *CodeBuffer, vd: u5, rn: Reg) !void {
        try self.emit32(0x4E080C00 | (@as(u32, rn.encoding()) << 5) | vd);
    }

    /// DUP Vd.8H, Wn.
    pub fn dup8hFromGp32(self: *CodeBuffer, vd: u5, rn: Reg) !void {
        try self.emit32(0x4E020C00 | (@as(u32, rn.encoding()) << 5) | vd);
    }

    /// DUP Vd.16B, Wn.
    pub fn dup16bFromGp32(self: *CodeBuffer, vd: u5, rn: Reg) !void {
        try self.emit32(0x4E010C00 | (@as(u32, rn.encoding()) << 5) | vd);
    }

    /// INS Vd.S[lane], Wn (alias: MOV Vd.S[lane], Wn).
    pub fn insSFromGp32(self: *CodeBuffer, vd: u5, lane: u2, rn: Reg) !void {
        try self.emit32(0x4E041C00 |
            (@as(u32, lane) << 19) |
            (@as(u32, rn.encoding()) << 5) |
            vd);
    }

    /// INS Vd.B[lane], Wn (alias: MOV Vd.B[lane], Wn).
    pub fn insBFromGp32(self: *CodeBuffer, vd: u5, lane: u4, rn: Reg) !void {
        const imm5 = (@as(u32, lane) << 1) | 1;
        try self.emit32(0x4E001C00 |
            (imm5 << 16) |
            (@as(u32, rn.encoding()) << 5) |
            vd);
    }

    /// INS Vd.H[lane], Wn (alias: MOV Vd.H[lane], Wn).
    pub fn insHFromGp32(self: *CodeBuffer, vd: u5, lane: u3, rn: Reg) !void {
        try self.emit32(0x4E021C00 |
            (@as(u32, lane) << 18) |
            (@as(u32, rn.encoding()) << 5) |
            vd);
    }

    /// MVN Vd.16B, Vn.16B (alias for NOT).
    pub fn mvn16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E205800 | (@as(u32, vn) << 5) | vd);
    }

    pub const V128BitwiseOp = enum(u32) {
        @"and" = 0x4E201C00,
        bic = 0x4E601C00,
        orr = 0x4EA01C00,
        eor = 0x6E201C00,
    };

    /// AND/BIC/ORR/EOR Vd.16B, Vn.16B, Vm.16B.
    pub fn bitwise16b(self: *CodeBuffer, op: V128BitwiseOp, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(@backingInt(op) |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// BSL Vd.16B, Vn.16B, Vm.16B — bitwise select using Vd as mask.
    pub fn bsl16b(self: *CodeBuffer, vd_mask: u5, vn_true: u5, vm_false: u5) !void {
        try self.emit32(0x6E601C00 |
            (@as(u32, vm_false) << 16) |
            (@as(u32, vn_true) << 5) |
            vd_mask);
    }

    /// TBL Vd.16B, { Vn.16B }, Vm.16B.
    pub fn tbl1_16b(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4E000000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// TBL Vd.16B, { Vn.16B, Vn+1.16B }, Vm.16B.
    pub fn tbl2_16b(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4E002000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    pub const I32x4Op = enum(u32) {
        add = 0x4EA08400,
        sub = 0x6EA08400,
        mul = 0x4EA09C00,
        smin = 0x4EA06C00,
        umin = 0x6EA06C00,
        smax = 0x4EA06400,
        umax = 0x6EA06400,
        cmeq = 0x6EA08C00,
        cmgt = 0x4EA03400,
        cmge = 0x4EA03C00,
        cmhi = 0x6EA03400,
        cmhs = 0x6EA03C00,
    };

    /// Integer 4S binary vector op: ADD/SUB/MUL/SMIN/UMIN/SMAX/UMAX/CMEQ/CMGT/CMGE/CMHI/CMHS.
    pub fn i32x4Op(self: *CodeBuffer, op: I32x4Op, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(@backingInt(op) |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    pub const I8x16Op = enum(u32) {
        add = 0x4E208400,
        sub = 0x6E208400,
        sqadd = 0x4E200C00,
        uqadd = 0x6E200C00,
        sqsub = 0x4E202C00,
        uqsub = 0x6E202C00,
        cmeq = 0x6E208C00,
        cmgt = 0x4E203400,
        cmge = 0x4E203C00,
        cmhi = 0x6E203400,
        cmhs = 0x6E203C00,
        smin = 0x4E206C00,
        umin = 0x6E206C00,
        smax = 0x4E206400,
        umax = 0x6E206400,
        urhadd = 0x6E201400,
    };

    /// Integer 16B binary vector op.
    pub fn i8x16Op(self: *CodeBuffer, op: I8x16Op, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(@backingInt(op) |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    pub const I16x8Op = enum(u32) {
        add = 0x4E608400,
        sub = 0x6E608400,
        mul = 0x4E609C00,
        sqrdmulh = 0x6E60B400,
        sqadd = 0x4E600C00,
        uqadd = 0x6E600C00,
        sqsub = 0x4E602C00,
        uqsub = 0x6E602C00,
        cmeq = 0x6E608C00,
        cmgt = 0x4E603400,
        cmge = 0x4E603C00,
        cmhi = 0x6E603400,
        cmhs = 0x6E603C00,
        smin = 0x4E606C00,
        umin = 0x6E606C00,
        smax = 0x4E606400,
        umax = 0x6E606400,
        urhadd = 0x6E601400,
    };

    /// Integer 8H binary vector op.
    pub fn i16x8Op(self: *CodeBuffer, op: I16x8Op, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(@backingInt(op) |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    pub const I64x2Op = enum(u32) {
        add = 0x4EE08400,
        sub = 0x6EE08400,
        cmeq = 0x6EE08C00,
        cmgt = 0x4EE03400,
        cmge = 0x4EE03C00,
    };

    /// Integer 2D binary vector op: ADD/SUB/CMEQ/CMGT/CMGE.
    pub fn i64x2Op(self: *CodeBuffer, op: I64x2Op, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(@backingInt(op) |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    pub const F32x4Op = enum(u32) {
        add = 0x4E20D400,
        sub = 0x4EA0D400,
        mul = 0x6E20DC00,
        div = 0x6E20FC00,
        max = 0x4E20F400,
        min = 0x4EA0F400,
    };

    /// Floating-point 4S binary vector op: FADD/FSUB/FMUL/FDIV/FMAX/FMIN.
    pub fn f32x4Op(self: *CodeBuffer, op: F32x4Op, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(@backingInt(op) |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FMLA/FMLS Vd.4S, Vn.4S, Vm.4S.
    pub fn fmla4s(self: *CodeBuffer, subtract: bool, vd: u5, vn: u5, vm: u5) !void {
        const base: u32 = if (subtract) 0x4EA0CC00 else 0x4E20CC00;
        try self.emit32(base |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    pub const F32x4UnaryOp = enum(u32) {
        abs = 0x4EA0F800,
        neg = 0x6EA0F800,
        sqrt = 0x6EA1F800,
        frintn = 0x4E218800,
        frintp = 0x4EA18800,
        frintm = 0x4E219800,
        frintz = 0x4EA19800,
    };

    /// Floating-point 4S unary vector op: FABS/FNEG/FSQRT/FRINT*.
    pub fn f32x4UnOp(self: *CodeBuffer, op: F32x4UnaryOp, vd: u5, vn: u5) !void {
        try self.emit32(@backingInt(op) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FABS Vd.4S, Vn.4S.
    pub fn fabs4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.f32x4UnOp(.abs, vd, vn);
    }

    /// FNEG Vd.4S, Vn.4S.
    pub fn fneg4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.f32x4UnOp(.neg, vd, vn);
    }

    /// FSQRT Vd.4S, Vn.4S.
    pub fn fsqrt4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.f32x4UnOp(.sqrt, vd, vn);
    }

    /// FRINTN/P/M/Z Vd.4S, Vn.4S — round each f32 lane to integral.
    pub fn frint4s(self: *CodeBuffer, mode: FRoundMode, vd: u5, vn: u5) !void {
        const op: F32x4UnaryOp = switch (mode) {
            .nearest => .frintn,
            .ceil => .frintp,
            .floor => .frintm,
            .trunc => .frintz,
        };
        return self.f32x4UnOp(op, vd, vn);
    }

    /// FRINTP Vd.4S, Vn.4S.
    pub fn frintp4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.frint4s(.ceil, vd, vn);
    }

    /// FRINTM Vd.4S, Vn.4S.
    pub fn frintm4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.frint4s(.floor, vd, vn);
    }

    /// FRINTZ Vd.4S, Vn.4S.
    pub fn frintz4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.frint4s(.trunc, vd, vn);
    }

    /// FRINTN Vd.4S, Vn.4S.
    pub fn frintn4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.frint4s(.nearest, vd, vn);
    }

    /// FCMEQ Vd.4S, Vn.4S, Vm.4S — floating-point compare equal per lane.
    pub fn fcmeq4s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4E20E400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCMGT Vd.4S, Vn.4S, Vm.4S — floating-point compare greater-than per lane.
    pub fn fcmgt4s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6EA0E400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCMGE Vd.4S, Vn.4S, Vm.4S — floating-point compare greater-or-equal per lane.
    pub fn fcmge4s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6E20E400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    pub const F64x2Op = enum(u32) {
        add = 0x4E60D400,
        sub = 0x4EE0D400,
        mul = 0x6E60DC00,
        div = 0x6E60FC00,
        max = 0x4E60F400,
        min = 0x4EE0F400,
    };

    pub const F64x2UnaryOp = enum(u32) {
        abs = 0x4EE0F800,
        neg = 0x6EE0F800,
        sqrt = 0x6EE1F800,
        frintn = 0x4E618800,
        frintp = 0x4EE18800,
        frintm = 0x4E619800,
        frintz = 0x4EE19800,
    };

    /// Floating-point 2D unary vector op: FABS/FNEG/FSQRT/FRINT*.
    pub fn f64x2UnOp(self: *CodeBuffer, op: F64x2UnaryOp, vd: u5, vn: u5) !void {
        try self.emit32(@backingInt(op) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FABS Vd.2D, Vn.2D.
    pub fn fabs2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.f64x2UnOp(.abs, vd, vn);
    }

    /// FNEG Vd.2D, Vn.2D.
    pub fn fneg2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.f64x2UnOp(.neg, vd, vn);
    }

    /// FSQRT Vd.2D, Vn.2D.
    pub fn fsqrt2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.f64x2UnOp(.sqrt, vd, vn);
    }

    /// FRINTN/P/M/Z Vd.2D, Vn.2D — round each f64 lane to integral.
    pub fn frint2d(self: *CodeBuffer, mode: FRoundMode, vd: u5, vn: u5) !void {
        const op: F64x2UnaryOp = switch (mode) {
            .nearest => .frintn,
            .ceil => .frintp,
            .floor => .frintm,
            .trunc => .frintz,
        };
        return self.f64x2UnOp(op, vd, vn);
    }

    /// FRINTP Vd.2D, Vn.2D.
    pub fn frintp2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.frint2d(.ceil, vd, vn);
    }

    /// FRINTM Vd.2D, Vn.2D.
    pub fn frintm2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.frint2d(.floor, vd, vn);
    }

    /// FRINTZ Vd.2D, Vn.2D.
    pub fn frintz2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.frint2d(.trunc, vd, vn);
    }

    /// FRINTN Vd.2D, Vn.2D.
    pub fn frintn2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        return self.frint2d(.nearest, vd, vn);
    }

    /// Floating-point 2D binary vector op: FADD/FSUB/FMUL/FDIV/FMAX/FMIN.
    pub fn f64x2Op(self: *CodeBuffer, op: F64x2Op, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(@backingInt(op) |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FMLA/FMLS Vd.2D, Vn.2D, Vm.2D.
    pub fn fmla2d(self: *CodeBuffer, subtract: bool, vd: u5, vn: u5, vm: u5) !void {
        const base: u32 = if (subtract) 0x4EE0CC00 else 0x4E60CC00;
        try self.emit32(base |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCMEQ Vd.2D, Vn.2D, Vm.2D — floating-point compare equal per lane.
    pub fn fcmeq2d(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4E60E400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCMGT Vd.2D, Vn.2D, Vm.2D — floating-point compare greater-than per lane.
    pub fn fcmgt2d(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6EE0E400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCMGE Vd.2D, Vn.2D, Vm.2D — floating-point compare greater-or-equal per lane.
    pub fn fcmge2d(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6E60E400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHL Vd.2D, Vn.2D, Vm.2D — signed variable shift.
    pub fn sshl2d(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4EE04400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHL Vd.2D, Vn.2D, Vm.2D — unsigned variable shift.
    pub fn ushl2d(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6EE04400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// ABS Vd.2D, Vn.2D.
    pub fn abs2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4EE0B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// NEG Vd.2D, Vn.2D.
    pub fn neg2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6EE0B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHL Vd.4S, Vn.4S, Vm.4S — signed variable shift.
    pub fn sshl4s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4EA04400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHL Vd.4S, Vn.4S, Vm.4S — unsigned variable shift.
    pub fn ushl4s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6EA04400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// ABS Vd.4S, Vn.4S.
    pub fn abs4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4EA0B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// NEG Vd.4S, Vn.4S.
    pub fn neg4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6EA0B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SADDLP Vd.4S, Vn.8H.
    pub fn saddlp4s8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4E602800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UADDLP Vd.4S, Vn.8H.
    pub fn uaddlp4s8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E602800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHLL Vd.4S, Vn.4H, #0 — sign-extend low half (i32x4 <- low i16x8).
    pub fn sshll4s4h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x0F10A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHLL Vd.4S, Vn.4H, #0 — zero-extend low half (i32x4 <- low i16x8).
    pub fn ushll4s4h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x2F10A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHLL2 Vd.4S, Vn.8H, #0 — sign-extend high half (i32x4 <- high i16x8).
    pub fn sshll2_4s8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4F10A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHLL2 Vd.4S, Vn.8H, #0 — zero-extend high half (i32x4 <- high i16x8).
    pub fn ushll2_4s8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6F10A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SMULL Vd.8H, Vn.8B, Vm.8B — signed widening multiply low (i16x8 <- low i8x16 * low i8x16).
    pub fn smull8h8b(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x0E20C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UMULL Vd.8H, Vn.8B, Vm.8B — unsigned widening multiply low (i16x8 <- low i8x16 * low i8x16).
    pub fn umull8h8b(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x2E20C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SMULL2 Vd.8H, Vn.16B, Vm.16B — signed widening multiply high (i16x8 <- high i8x16 * high i8x16).
    pub fn smull2_8h16b(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4E20C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UMULL2 Vd.8H, Vn.16B, Vm.16B — unsigned widening multiply high.
    pub fn umull2_8h16b(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6E20C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SMULL Vd.4S, Vn.4H, Vm.4H — signed widening multiply low (i32x4 <- low i16x8 * low i16x8).
    pub fn smull4s4h(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x0E60C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UMULL Vd.4S, Vn.4H, Vm.4H — unsigned widening multiply low.
    pub fn umull4s4h(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x2E60C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SMULL2 Vd.4S, Vn.8H, Vm.8H — signed widening multiply high.
    pub fn smull2_4s8h(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4E60C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UMULL2 Vd.4S, Vn.8H, Vm.8H — unsigned widening multiply high.
    pub fn umull2_4s8h(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6E60C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SMULL Vd.2D, Vn.2S, Vm.2S — signed widening multiply low (i64x2 <- low i32x4 * low i32x4).
    pub fn smull2d2s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x0EA0C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UMULL Vd.2D, Vn.2S, Vm.2S — unsigned widening multiply low.
    pub fn umull2d2s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x2EA0C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SMULL2 Vd.2D, Vn.4S, Vm.4S — signed widening multiply high.
    pub fn smull2_2d4s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4EA0C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UMULL2 Vd.2D, Vn.4S, Vm.4S — unsigned widening multiply high.
    pub fn umull2_2d4s(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6EA0C000 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SQXTN Vd.8B, Vn.8H — signed saturating narrow (lower half).
    pub fn sqxtn8b8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x0E214800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SQXTN2 Vd.16B, Vn.8H — signed saturating narrow (upper half).
    pub fn sqxtn2_16b8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4E214800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SQXTUN Vd.8B, Vn.8H — signed-to-unsigned saturating narrow (lower half).
    pub fn sqxtun8b8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x2E212800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SQXTUN2 Vd.16B, Vn.8H — signed-to-unsigned saturating narrow (upper half).
    pub fn sqxtun2_16b8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E212800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SQXTN Vd.4H, Vn.4S — signed saturating narrow (lower half).
    pub fn sqxtn4h4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x0E614800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SQXTN2 Vd.8H, Vn.4S — signed saturating narrow (upper half).
    pub fn sqxtn2_8h4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4E614800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SQXTUN Vd.4H, Vn.4S — signed-to-unsigned saturating narrow (lower half).
    pub fn sqxtun4h4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x2E612800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SQXTUN2 Vd.8H, Vn.4S — signed-to-unsigned saturating narrow (upper half).
    pub fn sqxtun2_8h4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E612800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHL Vd.8H, Vn.8H, Vm.8H — signed variable shift.
    pub fn sshl8h(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4E604400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHL Vd.8H, Vn.8H, Vm.8H — unsigned variable shift.
    pub fn ushl8h(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6E604400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// ABS Vd.8H, Vn.8H.
    pub fn abs8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4E60B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// NEG Vd.8H, Vn.8H.
    pub fn neg8h(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E60B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SADDLP Vd.8H, Vn.16B.
    pub fn saddlp8h16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4E202800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UADDLP Vd.8H, Vn.16B.
    pub fn uaddlp8h16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E202800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHLL Vd.8H, Vn.8B, #0 — sign-extend low half (i16x8 <- low i8x16).
    pub fn sshll8h8b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x0F08A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHLL Vd.8H, Vn.8B, #0 — zero-extend low half (i16x8 <- low i8x16).
    pub fn ushll8h8b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x2F08A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHLL2 Vd.8H, Vn.16B, #0 — sign-extend high half (i16x8 <- high i8x16).
    pub fn sshll2_8h16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4F08A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHLL2 Vd.8H, Vn.16B, #0 — zero-extend high half (i16x8 <- high i8x16).
    pub fn ushll2_8h16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6F08A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHLL Vd.2D, Vn.2S, #0 — sign-extend low half (i64x2 <- low i32x4).
    pub fn sshll2d2s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x0F20A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHLL Vd.2D, Vn.2S, #0 — zero-extend low half (i64x2 <- low i32x4).
    pub fn ushll2d2s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x2F20A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHLL2 Vd.2D, Vn.4S, #0 — sign-extend high half (i64x2 <- high i32x4).
    pub fn sshll2_2d4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4F20A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHLL2 Vd.2D, Vn.4S, #0 — zero-extend high half (i64x2 <- high i32x4).
    pub fn ushll2_2d4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6F20A400 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SSHL Vd.16B, Vn.16B, Vm.16B — signed variable shift.
    pub fn sshl16b(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x4E204400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// USHL Vd.16B, Vn.16B, Vm.16B — unsigned variable shift.
    pub fn ushl16b(self: *CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
        try self.emit32(0x6E204400 |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// ABS Vd.16B, Vn.16B.
    pub fn abs16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4E20B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// NEG Vd.16B, Vn.16B.
    pub fn neg16b(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E20B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UMOV Wd, Vn.S[lane] (alias: MOV Wd, Vn.S[lane]).
    pub fn umovWFromS(self: *CodeBuffer, rd: Reg, vn: u5, lane: u2) !void {
        try self.emit32(0x0E043C00 |
            (@as(u32, lane) << 19) |
            (@as(u32, vn) << 5) |
            rd.encoding());
    }

    /// UMOV Xd, Vn.D[lane] (alias: MOV Xd, Vn.D[lane]).
    pub fn umovXFromD(self: *CodeBuffer, rd: Reg, vn: u5, lane: u1) !void {
        try self.emit32(0x4E083C00 |
            (@as(u32, lane) << 20) |
            (@as(u32, vn) << 5) |
            rd.encoding());
    }

    /// UMOV Wd, Vn.H[lane] (alias: MOV Wd, Vn.H[lane]).
    pub fn umovWFromH(self: *CodeBuffer, rd: Reg, vn: u5, lane: u3) !void {
        try self.emit32(0x0E023C00 |
            (@as(u32, lane) << 18) |
            (@as(u32, vn) << 5) |
            rd.encoding());
    }

    /// UMOV Wd, Vn.B[lane] (alias: MOV Wd, Vn.B[lane]).
    pub fn umovWFromB(self: *CodeBuffer, rd: Reg, vn: u5, lane: u4) !void {
        const imm5 = (@as(u32, lane) << 1) | 1;
        try self.emit32(0x0E003C00 |
            (imm5 << 16) |
            (@as(u32, vn) << 5) |
            rd.encoding());
    }

    /// SMOV Wd, Vn.H[lane].
    pub fn smovWFromH(self: *CodeBuffer, rd: Reg, vn: u5, lane: u3) !void {
        try self.emit32(0x0E022C00 |
            (@as(u32, lane) << 18) |
            (@as(u32, vn) << 5) |
            rd.encoding());
    }

    /// SMOV Wd, Vn.B[lane].
    pub fn smovWFromB(self: *CodeBuffer, rd: Reg, vn: u5, lane: u4) !void {
        const imm5 = (@as(u32, lane) << 1) | 1;
        try self.emit32(0x0E002C00 |
            (imm5 << 16) |
            (@as(u32, vn) << 5) |
            rd.encoding());
    }

    /// DMB ISH — full data memory barrier (inner shareable domain).
    /// Provides seq-cst ordering when paired around plain loads/stores.
    pub fn dmbIsh(self: *CodeBuffer) !void {
        try self.emit32(0xD5033BBF);
    }

    /// LDAR / LDARB / LDARH — load-acquire (seq-cst), no offset.
    /// size: 1 → LDARB Wt, 2 → LDARH Wt, 4 → LDAR Wt, 8 → LDAR Xt.
    pub fn ldarSized(self: *CodeBuffer, rt: Reg, rn: Reg, size: u8) !void {
        const base: u32 = switch (size) {
            1 => 0x08DFFC00,
            2 => 0x48DFFC00,
            4 => 0x88DFFC00,
            8 => 0xC8DFFC00,
            else => return error.BadLdarSize,
        };
        try self.emit32(base | (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// STLR / STLRB / STLRH — store-release (seq-cst), no offset.
    /// size: 1 → STLRB Wt, 2 → STLRH Wt, 4 → STLR Wt, 8 → STLR Xt.
    pub fn stlrSized(self: *CodeBuffer, rt: Reg, rn: Reg, size: u8) !void {
        const base: u32 = switch (size) {
            1 => 0x089FFC00,
            2 => 0x489FFC00,
            4 => 0x889FFC00,
            8 => 0xC89FFC00,
            else => return error.BadStlrSize,
        };
        try self.emit32(base | (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// LDAXR / LDAXRB / LDAXRH — load-acquire exclusive (CAS loop entry).
    pub fn ldaxrSized(self: *CodeBuffer, rt: Reg, rn: Reg, size: u8) !void {
        const base: u32 = switch (size) {
            1 => 0x085FFC00,
            2 => 0x485FFC00,
            4 => 0x885FFC00,
            8 => 0xC85FFC00,
            else => return error.BadLdaxrSize,
        };
        try self.emit32(base | (@as(u32, rn.encoding()) << 5) | rt.encoding());
    }

    /// STLXR / STLXRB / STLXRH — store-release exclusive. `rs` receives
    /// the status (0 = success). rs must differ from rt and rn.
    pub fn stlxrSized(self: *CodeBuffer, rs: Reg, rt: Reg, rn: Reg, size: u8) !void {
        const base: u32 = switch (size) {
            1 => 0x0800FC00,
            2 => 0x4800FC00,
            4 => 0x8800FC00,
            8 => 0xC800FC00,
            else => return error.BadStlxrSize,
        };
        try self.emit32(base |
            (@as(u32, rs.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) |
            rt.encoding());
    }

    /// CBNZ Wt, #imm19 — branch if 32-bit reg is non-zero (word offset).
    pub fn cbnz32(self: *CodeBuffer, rt: Reg, offset_words: i19) !void {
        const imm19: u19 = @bitCast(offset_words);
        try self.emit32(0x35000000 | (@as(u32, imm19) << 5) | rt.encoding());
    }

    /// CBZ Wt, #imm19 — branch if 32-bit reg is zero (word offset).
    pub fn cbz32(self: *CodeBuffer, rt: Reg, offset_words: i19) !void {
        const imm19: u19 = @bitCast(offset_words);
        try self.emit32(0x34000000 | (@as(u32, imm19) << 5) | rt.encoding());
    }

    /// CBZ Xt, #imm19 — branch if 64-bit reg is zero (word offset).
    pub fn cbz64(self: *CodeBuffer, rt: Reg, offset_words: i19) !void {
        const imm19: u19 = @bitCast(offset_words);
        try self.emit32(0xB4000000 | (@as(u32, imm19) << 5) | rt.encoding());
    }

    /// CBNZ Xt, #imm19 — branch if 64-bit reg is non-zero (word offset).
    pub fn cbnz64(self: *CodeBuffer, rt: Reg, offset_words: i19) !void {
        const imm19: u19 = @bitCast(offset_words);
        try self.emit32(0xB5000000 | (@as(u32, imm19) << 5) | rt.encoding());
    }

    /// LSE atomic read-modify-write ops (ARMv8.1-A). All variants emit a
    /// single seq-cst instruction (acquire + release) that atomically
    /// loads the old value at [Rn] into Rt and writes a derived value.
    /// Size selects the base opcode (byte/half/word/dword); opcode12 is
    /// the operation selector in bits [15:12].
    pub const LseOp = enum(u32) {
        add = 0x0000, // LDADD  — new = old + Rs
        clr = 0x1000, // LDCLR  — new = old & ~Rs
        eor = 0x2000, // LDEOR  — new = old ^ Rs
        set = 0x3000, // LDSET  — new = old | Rs
        swp = 0x8000, // SWP    — new = Rs
    };

    pub fn lseAtomic(
        self: *CodeBuffer,
        op: LseOp,
        rs: Reg,
        rt: Reg,
        rn: Reg,
        size: u8,
    ) !void {
        // A=1, R=1 (acquire+release) — "AL" suffix.
        const size_base: u32 = switch (size) {
            1 => 0x38E00000,
            2 => 0x78E00000,
            4 => 0xB8E00000,
            8 => 0xF8E00000,
            else => return error.BadLseSize,
        };
        try self.emit32(size_base | @backingInt(op) |
            (@as(u32, rs.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) |
            rt.encoding());
    }

    /// LSE CAS (AL variant): atomically, if [Rn] == Rs then [Rn] := Rt;
    /// Rs is updated to the old value of [Rn] unconditionally. Size picks
    /// the variant (CASALB/H/W/X).
    pub fn casAl(self: *CodeBuffer, rs: Reg, rt: Reg, rn: Reg, size: u8) !void {
        const size_base: u32 = switch (size) {
            1 => 0x08E0FC00,
            2 => 0x48E0FC00,
            4 => 0x88E0FC00,
            8 => 0xC8E0FC00,
            else => return error.BadCasSize,
        };
        try self.emit32(size_base |
            (@as(u32, rs.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) |
            rt.encoding());
    }

    /// NEG Xd, Xm — 64-bit negation via SUB Xd, XZR, Xm.
    pub fn negReg64(self: *CodeBuffer, rd: Reg, rm: Reg) !void {
        try self.emit32(0xCB0003E0 | (@as(u32, rm.encoding()) << 16) | rd.encoding());
    }

    /// MVN Xd, Xm — 64-bit bitwise NOT via ORN Xd, XZR, Xm.
    pub fn mvnReg64(self: *CodeBuffer, rd: Reg, rm: Reg) !void {
        try self.emit32(0xAA2003E0 | (@as(u32, rm.encoding()) << 16) | rd.encoding());
    }

    /// FCMP Sn, Sm / FCMP Dn, Dm — set NZCV from float compare.
    /// Unordered (NaN involved) sets NZCV = 0011 (N=0, Z=0, C=1, V=1).
    pub fn fcmpScalar(self: *CodeBuffer, is_f64: bool, vn: u5, vm: u5) !void {
        // 0001 1110 0 ty 1 Rm 00 1000 Rn 0 0000
        const ty: u32 = if (is_f64) 1 else 0;
        try self.emit32(0x1E202000 | (ty << 22) |
            (@as(u32, vm) << 16) |
            (@as(u32, vn) << 5));
    }

    // ── Float <-> int conversions (scalar, non-trapping) ────────────
    // Integer→float conversions always succeed. `sf` selects whether
    // the source integer reg is W (32-bit) or X (64-bit); `is_f64_dst`
    // selects whether the destination V reg is interpreted as D or S.

    /// SCVTF Sd/Dd, Wn/Xn — signed integer to float.
    pub fn scvtfFromGp(
        self: *CodeBuffer,
        is_f64_dst: bool,
        src_is_x: bool,
        vd: u5,
        rn: Reg,
    ) !void {
        // sf 0 0 11110 type 1 00 010 00000 Rn Rd
        //   sf bit 31, type bit 22, opcode 010 at bits 18:16
        const sf: u32 = if (src_is_x) 1 else 0;
        const ty: u32 = if (is_f64_dst) 1 else 0;
        try self.emit32(0x1E220000 | (sf << 31) | (ty << 22) |
            (@as(u32, rn.encoding()) << 5) | vd);
    }

    /// UCVTF Sd/Dd, Wn/Xn — unsigned integer to float.
    pub fn ucvtfFromGp(
        self: *CodeBuffer,
        is_f64_dst: bool,
        src_is_x: bool,
        vd: u5,
        rn: Reg,
    ) !void {
        // opcode 011 at bits 18:16 (bit 16 set vs SCVTF)
        const sf: u32 = if (src_is_x) 1 else 0;
        const ty: u32 = if (is_f64_dst) 1 else 0;
        try self.emit32(0x1E230000 | (sf << 31) | (ty << 22) |
            (@as(u32, rn.encoding()) << 5) | vd);
    }

    /// SCVTF Vd.4S, Vn.4S — signed i32 lanes to f32 lanes.
    pub fn scvtf4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4E21D800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UCVTF Vd.4S, Vn.4S — unsigned i32 lanes to f32 lanes.
    pub fn ucvtf4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E21D800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SCVTF Vd.2D, Vn.2D — signed i64 lanes to f64 lanes.
    pub fn scvtf2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4E61D800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UCVTF Vd.2D, Vn.2D — unsigned i64 lanes to f64 lanes.
    pub fn ucvtf2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6E61D800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCVTN Vd.2S, Vn.2D — demote low two f64 lanes to f32 lanes.
    pub fn fcvtn2s2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x0E616800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCVTL Vd.2D, Vn.2S — promote low two f32 lanes to f64 lanes.
    pub fn fcvtl2d2s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x0E617800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCVTZS Vd.4S, Vn.4S — f32 lanes to signed i32 lanes, round toward zero.
    pub fn fcvtzs4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4EA1B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCVTZU Vd.4S, Vn.4S — f32 lanes to unsigned i32 lanes, round toward zero.
    pub fn fcvtzu4s(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6EA1B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCVTZS Vd.2D, Vn.2D — f64 lanes to signed i64 lanes, round toward zero.
    pub fn fcvtzs2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x4EE1B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// FCVTZU Vd.2D, Vn.2D — f64 lanes to unsigned i64 lanes, round toward zero.
    pub fn fcvtzu2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x6EE1B800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// SQXTN Vd.2S, Vn.2D — signed saturating narrow i64 lanes to i32.
    pub fn sqxtn2s2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x0EA14800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// UQXTN Vd.2S, Vn.2D — unsigned saturating narrow u64 lanes to u32.
    pub fn uqxtn2s2d(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x2EA14800 |
            (@as(u32, vn) << 5) |
            vd);
    }

    /// MOVI Vd.2D, #0 — zero all 128 bits of a vector register.
    pub fn movi2dZero(self: *CodeBuffer, vd: u5) !void {
        try self.emit32(0x6F00E400 | @as(u32, vd));
    }

    /// FCVT Dd, Sn — promote single-precision to double-precision.
    pub fn fcvtPromoteSToD(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x1E22C000 | (@as(u32, vn) << 5) | vd);
    }

    /// FCVT Sd, Dn — demote double-precision to single-precision.
    pub fn fcvtDemoteDToS(self: *CodeBuffer, vd: u5, vn: u5) !void {
        try self.emit32(0x1E624000 | (@as(u32, vn) << 5) | vd);
    }

    /// FCVTZS Wd/Xd, Sn/Dn — float to signed integer, round toward zero.
    /// Saturates on overflow and returns 0 for NaN (useful for trunc_sat;
    /// the trapping wasm form requires callers to bounds-check first).
    pub fn fcvtzsToGp(
        self: *CodeBuffer,
        dst_is_x: bool,
        src_is_d: bool,
        rd: Reg,
        vn: u5,
    ) !void {
        // sf 0 0 11110 type 1 rmode=11 opcode=000 00000 Rn Rd
        // Base (W<-S): 0x1E380000
        const sf: u32 = if (dst_is_x) 1 else 0;
        const ty: u32 = if (src_is_d) 1 else 0;
        try self.emit32(0x1E380000 | (sf << 31) | (ty << 22) |
            (@as(u32, vn) << 5) | rd.encoding());
    }

    /// FCVTZU Wd/Xd, Sn/Dn — float to unsigned integer, round toward zero.
    pub fn fcvtzuToGp(
        self: *CodeBuffer,
        dst_is_x: bool,
        src_is_d: bool,
        rd: Reg,
        vn: u5,
    ) !void {
        // Same as FCVTZS but opcode=001 (bit 16 set).
        const sf: u32 = if (dst_is_x) 1 else 0;
        const ty: u32 = if (src_is_d) 1 else 0;
        try self.emit32(0x1E390000 | (sf << 31) | (ty << 22) |
            (@as(u32, vn) << 5) | rd.encoding());
    }

    /// NEG Xd, Xn (alias SUB Xd, XZR, Xn)
    pub fn negReg(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        // SUB Xd, XZR, Xn: 1|10|01011|00|0|Rm(Rn)|000000|Rn(11111)|Rd
        try self.emit32(0xCB0003E0 | (@as(u32, rn.encoding()) << 16) | rd.encoding());
    }

    /// NEG Wd, Wn (32-bit)
    pub fn negReg32(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        try self.emit32(0x4B0003E0 | (@as(u32, rn.encoding()) << 16) | rd.encoding());
    }

    /// CLZ Xd, Xn (count leading zeros, 64-bit — returns 64 for 0)
    pub fn clzReg(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        // 1|1|0|11010110|00000|00010|0|Rn|Rd
        try self.emit32(0xDAC01000 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// CLZ Wd, Wn (32-bit — returns 32 for 0)
    pub fn clzReg32(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        try self.emit32(0x5AC01000 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// RBIT Xd, Xn (reverse bits, 64-bit) — combine with CLZ for CTZ
    pub fn rbitReg(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        // 1|1|0|11010110|00000|00000|0|Rn|Rd
        try self.emit32(0xDAC00000 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// RBIT Wd, Wn (32-bit)
    pub fn rbitReg32(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        try self.emit32(0x5AC00000 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SXTB Xd, Wn (sign-extend byte — alias SBFM Xd, Xn, #0, #7)
    pub fn sxtb(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        // SBFM Xd, Xn, #0, #7: 1|00|100110|1|000000|000111|Rn|Rd
        try self.emit32(0x93401C00 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SXTH Xd, Wn (sign-extend halfword — alias SBFM Xd, Xn, #0, #15)
    pub fn sxth(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        // SBFM Xd, Xn, #0, #15
        try self.emit32(0x93403C00 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// SXTW Xd, Wn (sign-extend word — alias SBFM Xd, Xn, #0, #31)
    pub fn sxtw(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        // SBFM Xd, Xn, #0, #31
        try self.emit32(0x93407C00 | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// UXTW Xd, Wn — zero-extend low 32 bits. Implemented as AND Wd, Wn, Wn
    /// (equivalent to MOV Wd, Wn, which zero-extends to Xd).
    pub fn uxtw(self: *CodeBuffer, rd: Reg, rn: Reg) !void {
        try self.movRegReg32(rd, rn);
    }

    /// LSL Xd, Xn, #shift (64-bit). Alias of UBFM Xd, Xn, #-shift mod 64,
    /// #63-shift. Use for scaling an index by a power of 2 at the emit
    /// level without materializing the shift amount into a register.
    pub fn lslImm(self: *CodeBuffer, rd: Reg, rn: Reg, shift: u6) !void {
        const immr: u32 = (@as(u32, 64) - @as(u32, shift)) & 0x3F;
        const imms: u32 = 63 - @as(u32, shift);
        // sf=1, N=1, UBFM: 1|10|100110|1|immr(6)|imms(6)|Rn|Rd
        try self.emit32(0xD3400000 | (immr << 16) | (imms << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// LSL Wd, Wn, #shift (32-bit). Alias of UBFM Wd, Wn, #-shift mod 32,
    /// #31-shift.
    pub fn lslImm32(self: *CodeBuffer, rd: Reg, rn: Reg, shift: u5) !void {
        const immr: u32 = (@as(u32, 32) - @as(u32, shift)) & 0x1F;
        const imms: u32 = 31 - @as(u32, shift);
        // sf=0, N=0, UBFM: 0|10|100110|0|immr(6)|imms(6)|Rn|Rd
        try self.emit32(0x53000000 | (immr << 16) | (imms << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// LSR Xd, Xn, #shift (64-bit). Alias of UBFM Xd, Xn, #shift, #63.
    pub fn lsrImm(self: *CodeBuffer, rd: Reg, rn: Reg, shift: u6) !void {
        const immr: u32 = @as(u32, shift);
        const imms: u32 = 63;
        try self.emit32(0xD3400000 | (immr << 16) | (imms << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// LSR Wd, Wn, #shift (32-bit). Alias of UBFM Wd, Wn, #shift, #31.
    pub fn lsrImm32(self: *CodeBuffer, rd: Reg, rn: Reg, shift: u5) !void {
        const immr: u32 = @as(u32, shift);
        const imms: u32 = 31;
        try self.emit32(0x53000000 | (immr << 16) | (imms << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ASR Xd, Xn, #shift (64-bit). Alias of SBFM Xd, Xn, #shift, #63.
    pub fn asrImm(self: *CodeBuffer, rd: Reg, rn: Reg, shift: u6) !void {
        const immr: u32 = @as(u32, shift);
        const imms: u32 = 63;
        // sf=1, N=1, SBFM: 1|00|100110|1|immr(6)|imms(6)|Rn|Rd
        try self.emit32(0x93400000 | (immr << 16) | (imms << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ASR Wd, Wn, #shift (32-bit). Alias of SBFM Wd, Wn, #shift, #31.
    pub fn asrImm32(self: *CodeBuffer, rd: Reg, rn: Reg, shift: u5) !void {
        const immr: u32 = @as(u32, shift);
        const imms: u32 = 31;
        // sf=0, N=0, SBFM: 0|00|100110|0|immr(6)|imms(6)|Rn|Rd
        try self.emit32(0x13000000 | (immr << 16) | (imms << 10) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ROR Xd, Xn, #shift (64-bit). Alias of EXTR Xd, Xn, Xn, #shift.
    pub fn rorImm(self: *CodeBuffer, rd: Reg, rn: Reg, shift: u6) !void {
        // sf=1, op21=00, 100111, N=1, o0=0, Rm=Rn, imms=shift, Rn=Rn, Rd=Rd
        try self.emit32(0x93C00000 | (@as(u32, rn.encoding()) << 16) |
            (@as(u32, shift) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ROR Wd, Wn, #shift (32-bit). Alias of EXTR Wd, Wn, Wn, #shift.
    pub fn rorImm32(self: *CodeBuffer, rd: Reg, rn: Reg, shift: u5) !void {
        // sf=0, op21=00, 100111, N=0, o0=0, Rm=Rn, imms=shift, Rn=Rn, Rd=Rd
        try self.emit32(0x13800000 | (@as(u32, rn.encoding()) << 16) |
            (@as(u32, shift) << 10) | (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ADD Xd, Xn, Wm, UXTW #0 — add Xn + zero_extend_32(Wm).
    pub fn addExtUxtw(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        const inst: u32 = (0b10001011001 << 21) |
            (@as(u32, rm.encoding()) << 16) |
            (0b010 << 13) |
            (@as(u32, rn.encoding()) << 5) |
            @as(u32, rd.encoding());
        try self.emit32(inst);
    }

    /// ADD Xd, Xn, Wm, UXTW #2 — add Xn + (zero_extend_32(Wm) << 2).
    /// Convenient for computing `base + idx*4` in one instruction when the
    /// index is a 32-bit wasm table or signature index.
    pub fn addExtUxtw2(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // ADD (extended register) 64-bit: 1|0|0|01011|00|1|Rm|option(010)|imm3(2)|Rn|Rd
        try self.emit32(0x8B204800 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    /// ADD Xd, Xn, Wm, UXTW #3 — add Xn + (zero_extend_32(Wm) << 3).
    /// Convenient for computing `base + idx*8` in one instruction when the
    /// index is a 32-bit wasm table or memory index.
    pub fn addExtUxtw3(self: *CodeBuffer, rd: Reg, rn: Reg, rm: Reg) !void {
        // ADD (extended register) 64-bit: 1|0|0|01011|00|1|Rm|option(010)|imm3(3)|Rn|Rd
        try self.emit32(0x8B204C00 | (@as(u32, rm.encoding()) << 16) |
            (@as(u32, rn.encoding()) << 5) | rd.encoding());
    }

    // ── Prologue / Epilogue ─────────────────────────────────────────

    /// Emit function prologue: STP FP, LR, [SP, #-frame_size]!; MOV FP, SP
    /// For frames that exceed the STP pre-index immediate range (±512), a
    /// two-step sequence is used: SUB SP, SP, #frame_size; STP FP, LR, [SP].
    pub fn emitPrologue(self: *CodeBuffer, frame_size: u32) !void {
        if (frame_size / 8 <= 63) {
            // STP x29, x30, [sp, #-frame_size]!
            const scaled: i7 = @intCast(-@as(i8, @intCast(frame_size / 8)));
            try self.stpPre(.fp, .lr, .sp, scaled);
        } else {
            try self.emitSpAdjust(frame_size, .sub);
            // STP x29, x30, [sp, #0]
            try self.stpImm(.fp, .lr, .sp, 0);
        }
        // MOV x29, sp  (ADD x29, sp, #0 — NOT ORR, which would use XZR)
        try self.movFromSp(.fp);
    }

    /// Emit function epilogue: LDP FP, LR, [SP], #frame_size; RET
    /// Matching large-frame fallback for emitPrologue.
    pub fn emitEpilogue(self: *CodeBuffer, frame_size: u32) !void {
        try self.emitEpilogueNoRet(frame_size);
        try self.ret();
    }

    /// Same as emitEpilogue but without the trailing RET — used by tail
    /// calls, which tear down the frame and then branch (B / BR) directly
    /// to the target function.
    pub fn emitEpilogueNoRet(self: *CodeBuffer, frame_size: u32) !void {
        if (frame_size / 8 <= 63) {
            const scaled: i7 = @intCast(@as(i8, @intCast(frame_size / 8)));
            try self.ldpPost(.fp, .lr, .sp, scaled);
        } else {
            try self.ldpImm(.fp, .lr, .sp, 0);
            try self.emitSpAdjust(frame_size, .add);
        }
    }

    /// Shared SP adjustment used by both prologue and epilogue for
    /// frames that exceed the STP pre-/post-index scaled-immediate range.
    /// Covers the full 24-bit range by splitting into high 12 bits
    /// (LSL #12) and low 12 bits where needed — i.e. frames up to
    /// ~16 MB, well beyond any plausible wasm function. Larger frames
    /// return `error.FrameTooLarge`.
    pub fn emitSpAdjust(self: *CodeBuffer, size: u32, comptime op: enum { add, sub }) !void {
        if (size > 0xFFFFFF) return error.FrameTooLarge;
        const high: u12 = @intCast(size >> 12);
        const low: u12 = @intCast(size & 0xFFF);
        if (high != 0) {
            switch (op) {
                .add => try self.addImmShift12(.sp, .sp, high),
                .sub => try self.subImmShift12(.sp, .sp, high),
            }
        }
        if (low != 0) {
            switch (op) {
                .add => try self.addImm(.sp, .sp, low),
                .sub => try self.subImm(.sp, .sp, low),
            }
        }
    }

    /// Patch a 32-bit value at a given offset (for branch fixups).
    pub fn patch32(self: *CodeBuffer, offset: usize, val: u32) void {
        self.frame_reuse.join();
        const bytes = std.mem.toBytes(std.mem.nativeToLittle(u32, val));
        @memcpy(self.bytes.items[offset..][0..4], &bytes);
    }
};

const DecodedFrameMemory = struct {
    kind: FrameAccessKind,
    encoded_base: Reg,
    encoded_displacement: i32,
    addressing_mode: FrameAddressingMode,
    width: u8,
    pair: bool = false,
    data_rt1: u5,
    data_rt2: ?u5 = null,
    data_register_class: FrameDataRegisterClass,
    load_rt1: ?Reg = null,
    load_rt2: ?Reg = null,
    writeback_delta: ?i32 = null,
};

const FrameRelation = struct {
    base: Reg,
    displacement: i64,
};

fn signedBits(value: u32, comptime bits: comptime_int) i32 {
    const Shift = std.math.Log2Int(u32);
    const shift: Shift = @intCast(32 - bits);
    return @as(i32, @bitCast(value << shift)) >> shift;
}

fn decodeFrameMemory(word: u32) ?DecodedFrameMemory {
    const rn: Reg = @fromBackingInt(@intCast(@as(u5, @truncate(word >> 5))));
    const rt: Reg = @fromBackingInt(@intCast(@as(u5, @truncate(word))));
    const top = word & 0xFFC00000;
    const unsigned = switch (top) {
        0xF9400000 => .{ FrameAccessKind.load, @as(u8, 8), @as(u8, 8) },
        0xF9000000 => .{ FrameAccessKind.store, @as(u8, 8), @as(u8, 8) },
        0xB9400000, 0xB9800000 => .{ FrameAccessKind.load, @as(u8, 4), @as(u8, 4) },
        0xB9000000 => .{ FrameAccessKind.store, @as(u8, 4), @as(u8, 4) },
        0x39400000, 0x39800000, 0x39C00000 => .{ FrameAccessKind.load, @as(u8, 1), @as(u8, 1) },
        0x39000000 => .{ FrameAccessKind.store, @as(u8, 1), @as(u8, 1) },
        0x79400000, 0x79800000, 0x79C00000 => .{ FrameAccessKind.load, @as(u8, 2), @as(u8, 2) },
        0x79000000 => .{ FrameAccessKind.store, @as(u8, 2), @as(u8, 2) },
        else => null,
    };
    const imm12 = (word >> 10) & 0xFFF;
    if (unsigned) |decoded| {
        return .{
            .kind = decoded[0],
            .encoded_base = rn,
            .encoded_displacement = @intCast(imm12 * decoded[2]),
            .addressing_mode = .unsigned_scaled,
            .width = decoded[1],
            .data_rt1 = @backingInt(rt),
            .data_register_class = .gpr,
            .load_rt1 = if (decoded[0] == .load) rt else null,
        };
    }

    const unscaled_top = word & 0xFFE00C00;
    const unscaled = switch (unscaled_top) {
        0xF8000000 => .{ FrameAccessKind.store, @as(u8, 8) },
        0xF8400000 => .{ FrameAccessKind.load, @as(u8, 8) },
        0xB8000000 => .{ FrameAccessKind.store, @as(u8, 4) },
        0xB8400000, 0xB8800000 => .{ FrameAccessKind.load, @as(u8, 4) },
        0x38000000 => .{ FrameAccessKind.store, @as(u8, 1) },
        0x38400000, 0x38800000, 0x38C00000 => .{ FrameAccessKind.load, @as(u8, 1) },
        0x78000000 => .{ FrameAccessKind.store, @as(u8, 2) },
        0x78400000, 0x78800000, 0x78C00000 => .{ FrameAccessKind.load, @as(u8, 2) },
        0x3C800000 => .{ FrameAccessKind.store, @as(u8, 16) },
        0x3CC00000 => .{ FrameAccessKind.load, @as(u8, 16) },
        0xBC000000 => .{ FrameAccessKind.store, @as(u8, 4) },
        0xBC400000 => .{ FrameAccessKind.load, @as(u8, 4) },
        0xFC000000 => .{ FrameAccessKind.store, @as(u8, 8) },
        0xFC400000 => .{ FrameAccessKind.load, @as(u8, 8) },
        else => null,
    };
    if (unscaled) |decoded| {
        const is_vector = word & (1 << 26) != 0;
        return .{
            .kind = decoded[0],
            .encoded_base = rn,
            .encoded_displacement = signedBits((word >> 12) & 0x1FF, 9),
            .addressing_mode = .signed_unscaled,
            .width = decoded[1],
            .data_rt1 = @backingInt(rt),
            .data_register_class = if (is_vector) .simd else .gpr,
            .load_rt1 = if (decoded[0] == .load and !is_vector) rt else null,
        };
    }

    const pair = switch (top) {
        0xA9000000 => .{ FrameAccessKind.store, @as(u8, 8), FrameAddressingMode.signed_pair, @as(?i32, null) },
        0xA9400000 => .{ FrameAccessKind.load, @as(u8, 8), FrameAddressingMode.signed_pair, @as(?i32, null) },
        0xA9800000 => .{ FrameAccessKind.store, @as(u8, 8), FrameAddressingMode.pre_index, @as(?i32, 0) },
        0xA8C00000 => .{ FrameAccessKind.load, @as(u8, 8), FrameAddressingMode.post_index, @as(?i32, 0) },
        0x29000000 => .{ FrameAccessKind.store, @as(u8, 4), FrameAddressingMode.signed_pair, @as(?i32, null) },
        0x29400000 => .{ FrameAccessKind.load, @as(u8, 4), FrameAddressingMode.signed_pair, @as(?i32, null) },
        else => null,
    };
    if (pair) |decoded| {
        const byte_displacement = signedBits((word >> 15) & 0x7F, 7) * decoded[1];
        const memory_displacement = if (decoded[2] == .post_index)
            0
        else
            byte_displacement;
        const rt2: Reg = @fromBackingInt(@intCast(@as(u5, @truncate(word >> 10))));
        return .{
            .kind = decoded[0],
            .encoded_base = rn,
            .encoded_displacement = memory_displacement,
            .addressing_mode = decoded[2],
            .width = decoded[1],
            .pair = true,
            .data_rt1 = @backingInt(rt),
            .data_rt2 = @backingInt(rt2),
            .data_register_class = .gpr,
            .load_rt1 = if (decoded[0] == .load) rt else null,
            .load_rt2 = if (decoded[0] == .load) rt2 else null,
            .writeback_delta = if (decoded[3] != null) byte_displacement else null,
        };
    }

    const simd = switch (top) {
        0x3DC00000 => .{ FrameAccessKind.load, @as(u8, 16) },
        0x3D800000 => .{ FrameAccessKind.store, @as(u8, 16) },
        0xBD400000 => .{ FrameAccessKind.load, @as(u8, 4) },
        0xBD000000 => .{ FrameAccessKind.store, @as(u8, 4) },
        0xFD400000 => .{ FrameAccessKind.load, @as(u8, 8) },
        0xFD000000 => .{ FrameAccessKind.store, @as(u8, 8) },
        else => null,
    };
    if (simd) |decoded| {
        return .{
            .kind = decoded[0],
            .encoded_base = rn,
            .encoded_displacement = @intCast(imm12 * decoded[1]),
            .addressing_mode = if (imm12 == 0) .simd_zero_offset else .unsigned_scaled,
            .width = decoded[1],
            .data_rt1 = @backingInt(rt),
            .data_register_class = .simd,
        };
    }
    return null;
}

fn decodeMoveWide(word: u32) ?struct { reg: Reg, value: u64, keep: bool, shift: u6 } {
    const top = word & 0xFF800000;
    if (top != 0xD2800000 and top != 0xF2800000) return null;
    return .{
        .reg = @fromBackingInt(@intCast(@as(u5, @truncate(word)))),
        .value = @as(u64, (word >> 5) & 0xFFFF),
        .keep = top == 0xF2800000,
        .shift = @intCast(((word >> 21) & 0x3) * 16),
    };
}

fn decodeAddSubImmediate(word: u32) ?struct {
    rd: Reg,
    rn: Reg,
    displacement: i64,
} {
    if ((word & 0x1F000000) != 0x11000000 or ((word >> 31) & 1) == 0) return null;
    const shift: u6 = if (((word >> 22) & 1) != 0) 12 else 0;
    const imm = @as(i64, (word >> 10) & 0xFFF) << shift;
    return .{
        .rd = @fromBackingInt(@intCast(@as(u5, @truncate(word)))),
        .rn = @fromBackingInt(@intCast(@as(u5, @truncate(word >> 5)))),
        .displacement = if (((word >> 30) & 1) != 0) -imm else imm,
    };
}

fn decodeAddRegister(word: u32) ?struct { rd: Reg, rn: Reg, rm: Reg } {
    if ((word & 0xFFE0FC00) != 0x8B000000) return null;
    return .{
        .rd = @fromBackingInt(@intCast(@as(u5, @truncate(word)))),
        .rn = @fromBackingInt(@intCast(@as(u5, @truncate(word >> 5)))),
        .rm = @fromBackingInt(@intCast(@as(u5, @truncate(word >> 16)))),
    };
}

fn isControlTransfer(word: u32) bool {
    return (word & 0x7C000000) == 0x14000000 or // B/BL immediate
        (word & 0xFF000010) == 0x54000000 or // B.cond
        (word & 0x7E000000) == 0x34000000 or // CBZ/CBNZ
        (word & 0x7E000000) == 0x36000000 or // TBZ/TBNZ
        (word & 0xFFFFFC1F) == 0xD61F0000 or // BR
        (word & 0xFFFFFC1F) == 0xD63F0000 or // BLR
        (word & 0xFFFFFC1F) == 0xD65F0000; // RET
}

fn relationForBase(
    reg: Reg,
    relations: *const [32]?FrameRelation,
    sp_from_fp: ?i64,
) ?FrameRelation {
    _ = sp_from_fp;
    if (reg == .fp) return .{ .base = .fp, .displacement = 0 };
    if (reg == .sp) return .{ .base = .sp, .displacement = 0 };
    return relations[@backingInt(reg)];
}

/// Decode final emitted words, after peepholes, NOP patching, post-emission
/// coalescing, and branch relaxation. This makes diagnostics observe exactly
/// the code that will be stored in the AOT text section.
pub fn traceFrameAccesses(
    allocator: std.mem.Allocator,
    code: []const u8,
) ![]FrameAccess {
    if (code.len % 4 != 0) return error.MisalignedAarch64Code;
    var accesses: std.ArrayList(FrameAccess) = .empty;
    errdefer accesses.deinit(allocator);

    var relations: [32]?FrameRelation = @splat(null);
    var constants: [32]?u64 = @splat(null);
    var sp_from_fp: ?i64 = null;

    var native_start: usize = 0;
    while (native_start < code.len) : (native_start += 4) {
        const word = std.mem.readInt(u32, code[native_start..][0..4], .little);
        if (decodeFrameMemory(word)) |memory| {
            if (relationForBase(memory.encoded_base, &relations, sp_from_fp)) |relation| {
                const component_count: u2 = if (memory.pair) 2 else 1;
                var components: [2]FrameAccessComponent = undefined;
                components[0] = .{
                    .base = relation.base,
                    .displacement = @intCast(relation.displacement + memory.encoded_displacement),
                    .width = memory.width,
                    .data_register = memory.data_rt1,
                    .data_register_class = memory.data_register_class,
                };
                components[1] = if (memory.pair) .{
                    .base = relation.base,
                    .displacement = @intCast(
                        relation.displacement + memory.encoded_displacement + memory.width,
                    ),
                    .width = memory.width,
                    .data_register = memory.data_rt2.?,
                    .data_register_class = memory.data_register_class,
                } else components[0];
                try accesses.append(allocator, .{
                    .native_start = @intCast(native_start),
                    .native_end = @intCast(native_start + 4),
                    .kind = memory.kind,
                    .encoded_base = memory.encoded_base,
                    .encoded_displacement = memory.encoded_displacement,
                    .addressing_mode = if (memory.encoded_base == .fp or memory.encoded_base == .sp)
                        memory.addressing_mode
                    else
                        .materialized,
                    .components = components,
                    .component_count = component_count,
                });
            }
            if (memory.load_rt1) |rt| {
                relations[@backingInt(rt)] = null;
                constants[@backingInt(rt)] = null;
            }
            if (memory.load_rt2) |rt| {
                relations[@backingInt(rt)] = null;
                constants[@backingInt(rt)] = null;
            }
            if (memory.writeback_delta) |delta| {
                if (memory.encoded_base == .sp and sp_from_fp != null) {
                    sp_from_fp.? += delta;
                }
                relations[@backingInt(memory.encoded_base)] = null;
                constants[@backingInt(memory.encoded_base)] = null;
            }
            continue;
        }

        if (decodeMoveWide(word)) |move| {
            const idx = @backingInt(move.reg);
            if (move.keep) {
                if (constants[idx]) |prior| {
                    const mask = ~(@as(u64, 0xFFFF) << move.shift);
                    constants[idx] = (prior & mask) | (move.value << move.shift);
                } else {
                    constants[idx] = null;
                }
            } else {
                constants[idx] = move.value << move.shift;
            }
            relations[idx] = null;
            continue;
        }

        if (decodeAddSubImmediate(word)) |add| {
            const rd_idx = @backingInt(add.rd);
            if (add.rd == .fp and add.rn == .sp and add.displacement == 0) {
                relations[rd_idx] = .{ .base = .fp, .displacement = 0 };
                sp_from_fp = 0;
            } else if (relationForBase(add.rn, &relations, sp_from_fp)) |relation| {
                relations[rd_idx] = .{
                    .base = relation.base,
                    .displacement = relation.displacement + add.displacement,
                };
            } else {
                relations[rd_idx] = null;
            }
            constants[rd_idx] = null;
            if (add.rd == .sp and add.rn == .sp) {
                if (sp_from_fp) |delta| sp_from_fp = delta + add.displacement;
            }
            continue;
        }

        if (decodeAddRegister(word)) |add| {
            const rd_idx = @backingInt(add.rd);
            const rn_relation = relationForBase(add.rn, &relations, sp_from_fp);
            const rm_relation = relationForBase(add.rm, &relations, sp_from_fp);
            if (rn_relation != null and constants[@backingInt(add.rm)] != null) {
                relations[rd_idx] = .{
                    .base = rn_relation.?.base,
                    .displacement = rn_relation.?.displacement +
                        @as(i64, @intCast(constants[@backingInt(add.rm)].?)),
                };
            } else if (rm_relation != null and constants[@backingInt(add.rn)] != null) {
                relations[rd_idx] = .{
                    .base = rm_relation.?.base,
                    .displacement = rm_relation.?.displacement +
                        @as(i64, @intCast(constants[@backingInt(add.rn)].?)),
                };
            } else {
                relations[rd_idx] = null;
            }
            constants[rd_idx] = null;
            continue;
        }

        if (isControlTransfer(word)) {
            for (0..29) |idx| {
                relations[idx] = null;
                constants[idx] = null;
            }
            continue;
        }

        // Conservatively forget the architectural Rd field for unrecognized
        // data-processing instructions. Store instructions were handled
        // above; clearing extra state only turns uncertain derived addresses
        // into explicit non-attribution.
        const rd: usize = @truncate(word);
        if (rd < 29) {
            relations[rd] = null;
            constants[rd] = null;
        }
    }
    return accesses.toOwnedSlice(allocator);
}

// ── Tests ───────────────────────────────────────────────────────────────────

test "emit: ADD x0, x1, x2" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.addRegReg(.x0, .x1, .x2);
    try std.testing.expectEqual(@as(usize, 4), code.len());
    const word = std.mem.readInt(u32, code.getCode()[0..4], .little);
    try std.testing.expectEqual(@as(u32, 0x8B020020), word);
}

test "frame trace preserves paired accesses as one native instruction" {
    const allocator = std.testing.allocator;
    var code = CodeBuffer.initWithPeephole(allocator, .{ .enabled = true });
    defer code.deinit();

    try code.ldrImm(.x0, .fp, 3);
    try code.ldrImm(.x1, .fp, 4);
    const accesses = try traceFrameAccesses(allocator, code.getCode());
    defer allocator.free(accesses);

    try std.testing.expectEqual(@as(usize, 4), code.len());
    try std.testing.expectEqual(@as(usize, 1), accesses.len);
    try std.testing.expectEqual(FrameAccessKind.load, accesses[0].kind);
    try std.testing.expectEqual(@as(u2, 2), accesses[0].component_count);
    try std.testing.expectEqual(@as(i32, 24), accesses[0].components[0].displacement);
    try std.testing.expectEqual(@as(i32, 32), accesses[0].components[1].displacement);
    try std.testing.expectEqual(@as(u5, 0), accesses[0].components[0].data_register);
    try std.testing.expectEqual(@as(u5, 1), accesses[0].components[1].data_register);
}

test "frame trace resolves materialized large vector offsets" {
    const allocator = std.testing.allocator;
    var code = CodeBuffer.init(allocator);
    defer code.deinit();

    try code.movz(.x16, 0x9000, 0);
    try code.addRegReg(.x16, .x16, .fp);
    try code.ldrQ(0, .x16);
    const accesses = try traceFrameAccesses(allocator, code.getCode());
    defer allocator.free(accesses);

    try std.testing.expectEqual(@as(usize, 1), accesses.len);
    try std.testing.expectEqual(Reg.x16, accesses[0].encoded_base);
    try std.testing.expectEqual(FrameAddressingMode.materialized, accesses[0].addressing_mode);
    try std.testing.expectEqual(Reg.fp, accesses[0].components[0].base);
    try std.testing.expectEqual(@as(i32, 0x9000), accesses[0].components[0].displacement);
    try std.testing.expectEqual(@as(u8, 16), accesses[0].components[0].width);
}

test "frame trace decodes signed unscaled scalar and vector offsets" {
    const allocator = std.testing.allocator;
    var code = CodeBuffer.init(allocator);
    defer code.deinit();

    try code.emit32(0xF85F83A1); // ldur x1, [x29, #-8]
    try code.emit32(0x3C9F03A0); // stur q0, [x29, #-16]
    const accesses = try traceFrameAccesses(allocator, code.getCode());
    defer allocator.free(accesses);

    try std.testing.expectEqual(@as(usize, 2), accesses.len);
    try std.testing.expectEqual(FrameAddressingMode.signed_unscaled, accesses[0].addressing_mode);
    try std.testing.expectEqual(@as(i32, -8), accesses[0].components[0].displacement);
    try std.testing.expectEqual(@as(u8, 8), accesses[0].components[0].width);
    try std.testing.expectEqual(FrameAddressingMode.signed_unscaled, accesses[1].addressing_mode);
    try std.testing.expectEqual(@as(i32, -16), accesses[1].components[0].displacement);
    try std.testing.expectEqual(@as(u8, 16), accesses[1].components[0].width);
}

test "frame trace distinguishes prologue and epilogue SP addressing" {
    const allocator = std.testing.allocator;
    var code = CodeBuffer.init(allocator);
    defer code.deinit();

    try code.stpPre(.fp, .lr, .sp, -8);
    try code.movFromSp(.fp);
    try code.ldpPost(.fp, .lr, .sp, 8);
    const accesses = try traceFrameAccesses(allocator, code.getCode());
    defer allocator.free(accesses);

    try std.testing.expectEqual(@as(usize, 2), accesses.len);
    try std.testing.expectEqual(FrameAddressingMode.pre_index, accesses[0].addressing_mode);
    try std.testing.expectEqual(@as(i32, -64), accesses[0].encoded_displacement);
    try std.testing.expectEqual(FrameAddressingMode.post_index, accesses[1].addressing_mode);
    try std.testing.expectEqual(@as(i32, 0), accesses[1].encoded_displacement);
    try std.testing.expectEqual(@as(i32, 0), accesses[1].components[0].displacement);
}

test "frame trace forgets materialized addresses at compare-and-branch control flow" {
    const allocator = std.testing.allocator;
    var code = CodeBuffer.init(allocator);
    defer code.deinit();

    try code.movImm64(.x16, 64);
    try code.addRegReg(.x16, .x16, .fp);
    try code.cbz64(.x0, 1);
    try code.ldrImm(.x1, .x16, 0);
    const accesses = try traceFrameAccesses(allocator, code.getCode());
    defer allocator.free(accesses);

    try std.testing.expectEqual(@as(usize, 0), accesses.len);
    try std.testing.expect(isControlTransfer(0x36000000));
    try std.testing.expect(isControlTransfer(0x37000000));
}

test "emit: SUB x3, x4, x5" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.subRegReg(.x3, .x4, .x5);
    const word = std.mem.readInt(u32, code.getCode()[0..4], .little);
    try std.testing.expectEqual(@as(u32, 0xCB050083), word);
}

test "emit: MOVZ x0, #42" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.movz(.x0, 42, 0);
    const word = std.mem.readInt(u32, code.getCode()[0..4], .little);
    // MOVZ x0, #42 = 0xD2800000 | (42 << 5) | 0 = 0xD2800540
    try std.testing.expectEqual(@as(u32, 0xD2800540), word);
}

test "emit: RET" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.ret();
    const word = std.mem.readInt(u32, code.getCode()[0..4], .little);
    try std.testing.expectEqual(@as(u32, 0xD65F03C0), word);
}

test "emit: BRK #0" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.brk(0);
    const word = std.mem.readInt(u32, code.getCode()[0..4], .little);
    try std.testing.expectEqual(@as(u32, 0xD4200000), word);
}

test "emit: NOP" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.nop();
    const word = std.mem.readInt(u32, code.getCode()[0..4], .little);
    try std.testing.expectEqual(@as(u32, 0xD503201F), word);
}

test "emit: movImm32 small value" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.movImm32(.x0, 100);
    // Small value: just MOVZ (4 bytes)
    try std.testing.expectEqual(@as(usize, 4), code.len());
}

test "emit: movImm32 large value needs MOVZ+MOVK" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.movImm32(.x0, @bitCast(@as(u32, 0x00010064))); // hi != 0
    // MOVZ + MOVK = 8 bytes
    try std.testing.expectEqual(@as(usize, 8), code.len());
}

test "emit: prologue + epilogue roundtrip" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.emitPrologue(16);
    try code.emitEpilogue(16);
    // prologue: STP(4) + MOV(4) = 8; epilogue: LDP(4) + RET(4) = 8
    try std.testing.expectEqual(@as(usize, 16), code.len());
}

test "emit: MUL, SMULH and UMULH x0, x1, x2" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.mulRegReg(.x0, .x1, .x2);
    try code.mulHigh(.x0, .x1, .x2, true);
    try code.mulHigh(.x0, .x1, .x2, false);
    // MADD x0, x1, x2, xzr = 0x9B027C20
    for ([_]u32{ 0x9B027C20, 0x9B427C20, 0x9BC27C20 }, 0..) |expected, i| {
        try std.testing.expectEqual(expected, std.mem.readInt(u32, code.getCode()[i * 4 ..][0..4], .little));
    }
}

test "emit: SDIV x0, x1, x2" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.sdivRegReg(.x0, .x1, .x2);
    try expectWord(0x9AC20C20, &code);
}

test "emit: SDIV w0, w1, w2" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.sdivRegReg32(.x0, .x1, .x2);
    try expectWord(0x1AC20C20, &code);
}

test "emit: UDIV x3, x4, x5" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.udivRegReg(.x3, .x4, .x5);
    try expectWord(0x9AC50883, &code);
}

test "emit: UDIV w3, w4, w5" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.udivRegReg32(.x3, .x4, .x5);
    try expectWord(0x1AC50883, &code);
}

test "emit: MSUB x0, x1, x2, x3" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.msubRegReg(.x0, .x1, .x2, .x3);
    try expectWord(0x9B028C20, &code);
}

test "emit: MSUB w0, w1, w2, w3" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.msubRegReg32(.x0, .x1, .x2, .x3);
    try expectWord(0x1B028C20, &code);
}

test "emit: MADD x0, x1, x2, x3" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.maddRegReg(.x0, .x1, .x2, .x3);
    try expectWord(0x9B020C20, &code);
}

test "emit: MADD w0, w1, w2, w3" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.maddRegReg32(.x0, .x1, .x2, .x3);
    try expectWord(0x1B020C20, &code);
}

test "emit: LSL x3, x4, #3 (UBFM alias)" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.lslImm(.x3, .x4, 3);
    // LSL Xd, Xn, #3 = UBFM Xd, Xn, #61, #60.
    // sf=1 N=1 UBFM base=0xD3400000. immr=61=0x3D -> <<16 = 0x3D0000.
    // imms=60=0x3C -> <<10 = 0xF000. Rn=4<<5=0x80. Rd=3.
    try expectWord(0xD37DF083, &code);
}

test "emit: ADD x3, x4, w5, UXTW #2" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.addExtUxtw2(.x3, .x4, .x5);
    // Base 0x8B204800. Rm=5<<16=0x50000. Rn=4<<5=0x80. Rd=3.
    try expectWord(0x8B254883, &code);
}

test "emit: ADD x3, x4, w5, UXTW #3" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.addExtUxtw3(.x3, .x4, .x5);
    // Base 0x8B204C00. Rm=5<<16=0x50000. Rn=4<<5=0x80. Rd=3.
    try expectWord(0x8B254C83, &code);
}

test "emit: AND w3, w4, #31" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.andImm32Mask31(.x3, .x4);
    try expectWord(0x12001083, &code);
}

test "emit: AND w16, w17, #63" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.andImm32Mask63(.x16, .x17);
    try expectWord(0x12001630, &code);
}

test "emit: AND w3, w4, #15" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.andImm32Mask15(.x3, .x4);
    try expectWord(0x12000C83, &code);
}

test "emit: AND w3, w4, #7" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.andImm32Mask7(.x3, .x4);
    try expectWord(0x12000883, &code);
}

fn expectWord(expected: u32, code: *const CodeBuffer) !void {
    try std.testing.expectEqual(expected, std.mem.readInt(u32, code.getCode()[0..4], .little));
}

test "emit: prologue sets FP via ADD (not ORR-XZR)" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.emitPrologue(16);
    // Second word should be ADD x29, sp, #0 = 0x910003FD
    const w2 = std.mem.readInt(u32, code.getCode()[4..8], .little);
    try std.testing.expectEqual(@as(u32, 0x910003FD), w2);
}

test "emit: CSET Xd, EQ" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.cset(.x0, .eq);
    // CSINC Xd, XZR, XZR, NE (inverted): 0x9A9F17E0
    try expectWord(0x9A9F17E0, &code);
}

test "emit: CSET Wd, NE" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.cset32(.x0, .ne);
    // 32-bit CSET, inverted cond = EQ(0000): 0x1A9F07E0
    try expectWord(0x1A9F07E0, &code);
}

test "emit: CSEL x0, x1, x2, eq" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.csel(.x0, .x1, .x2, .eq);
    // 64-bit CSEL: 0x9A820020
    try expectWord(0x9A820020, &code);
}

test "emit: LSLV x0, x1, x2" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.shiftRegReg(.x0, .x1, .x2, .lsl);
    // LSLV X0, X1, X2 = 0x9AC22020
    try expectWord(0x9AC22020, &code);
}

test "emit: RORV w0, w1, w2" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.shiftRegReg32(.x0, .x1, .x2, .ror);
    // RORV W0, W1, W2 = 0x1AC22C20
    try expectWord(0x1AC22C20, &code);
}

test "emit: NEG X0, X1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.negReg(.x0, .x1);
    // NEG X0, X1 (alias SUB X0, XZR, X1) = 0xCB0103E0
    try expectWord(0xCB0103E0, &code);
}

test "emit: CLZ X0, X1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.clzReg(.x0, .x1);
    // CLZ X0, X1 = 0xDAC01020
    try expectWord(0xDAC01020, &code);
}

test "emit: CLZ W0, W1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.clzReg32(.x0, .x1);
    try expectWord(0x5AC01020, &code);
}

test "emit: RBIT X0, X1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.rbitReg(.x0, .x1);
    try expectWord(0xDAC00020, &code);
}

test "emit: SXTB X0, W1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.sxtb(.x0, .x1);
    // SBFM X0, X1, #0, #7 = 0x93401C20
    try expectWord(0x93401C20, &code);
}

test "emit: SXTW X0, W1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.sxtw(.x0, .x1);
    // SBFM X0, X1, #0, #31 = 0x93407C20
    try expectWord(0x93407C20, &code);
}

test "emit: CMP Xn, #imm" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.cmpImm(.x0, 42);
    // SUBS XZR, X0, #42 = 0xF100A81F
    try expectWord(0xF100A81F, &code);
}

test "emit: CMP Wn, Wm" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.cmpRegReg32(.x0, .x1);
    // SUBS WZR, W0, W1 = 0x6B01001F
    try expectWord(0x6B01001F, &code);
}

test "emit: MOV W0, W1 (zero-extends)" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.movRegReg32(.x0, .x1);
    // ORR W0, WZR, W1 = 0x2A0103E0
    try expectWord(0x2A0103E0, &code);
}

test "emit: MOV Xd, SP (ADD xd, sp, #0)" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.movFromSp(.fp);
    // ADD FP (X29), SP, #0 = 0x910003FD
    try expectWord(0x910003FD, &code);
}

test "emit: LDRB W0, [X1, #0]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.ldrbImm(.x0, .x1, 0);
    try expectWord(0x39400020, &code);
}

test "emit: STRB W0, [X1, #0]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.strbImm(.x0, .x1, 0);
    try expectWord(0x39000020, &code);
}

test "emit: LDRH W0, [X1, #0]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.ldrhImm(.x0, .x1, 0);
    try expectWord(0x79400020, &code);
}

test "emit: STRH W0, [X1, #0]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.strhImm(.x0, .x1, 0);
    try expectWord(0x79000020, &code);
}

test "emit: LDRSB X0, [X1, #0]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.ldrsbImm64(.x0, .x1, 0);
    try expectWord(0x39800020, &code);
}

test "emit: LDRSB W0, [X1, #0]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.ldrsbImm32(.x0, .x1, 0);
    try expectWord(0x39C00020, &code);
}

test "emit: LDRSH X0, [X1, #0]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.ldrshImm64(.x0, .x1, 0);
    try expectWord(0x79800020, &code);
}

test "emit: LDRSH W0, [X1, #0]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.ldrshImm32(.x0, .x1, 0);
    try expectWord(0x79C00020, &code);
}

test "emit: LDRSW X0, [X1, #0]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.ldrswImm(.x0, .x1, 0);
    try expectWord(0xB9800020, &code);
}

test "emit: scalar register-offset load/store encodings" {
    const Kind = enum {
        ldrb,
        strb,
        ldrh,
        strh,
        ldr32,
        str32,
        ldr64,
        str64,
        ldrsb32,
        ldrsb64,
        ldrsh32,
        ldrsh64,
        ldrsw,
    };
    const cases = [_]struct {
        kind: Kind,
        rt: Reg,
        rn: Reg,
        rm: Reg,
        expected: u32,
    }{
        .{ .kind = .ldrb, .rt = .x0, .rn = .x1, .rm = .x2, .expected = 0x38626820 },
        .{ .kind = .strb, .rt = .x3, .rn = .x4, .rm = .x5, .expected = 0x38256883 },
        .{ .kind = .ldrh, .rt = .x6, .rn = .x7, .rm = .x8, .expected = 0x786868E6 },
        .{ .kind = .strh, .rt = .x9, .rn = .x10, .rm = .x11, .expected = 0x782B6949 },
        .{ .kind = .ldr32, .rt = .x12, .rn = .x13, .rm = .x14, .expected = 0xB86E69AC },
        .{ .kind = .str32, .rt = .x15, .rn = .x16, .rm = .x17, .expected = 0xB8316A0F },
        .{ .kind = .ldr64, .rt = .x18, .rn = .x19, .rm = .x20, .expected = 0xF8746A72 },
        .{ .kind = .str64, .rt = .x21, .rn = .x22, .rm = .x23, .expected = 0xF8376AD5 },
        .{ .kind = .ldrsb32, .rt = .x24, .rn = .x25, .rm = .x26, .expected = 0x38FA6B38 },
        .{ .kind = .ldrsb64, .rt = .x27, .rn = .x28, .rm = .x0, .expected = 0x38A06B9B },
        .{ .kind = .ldrsh32, .rt = .x1, .rn = .x2, .rm = .x3, .expected = 0x78E36841 },
        .{ .kind = .ldrsh64, .rt = .x4, .rn = .x5, .rm = .x6, .expected = 0x78A668A4 },
        .{ .kind = .ldrsw, .rt = .x7, .rn = .x8, .rm = .x9, .expected = 0xB8A96907 },
    };

    for (cases) |case| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        switch (case.kind) {
            .ldrb => try code.ldrbRegOffset(case.rt, case.rn, case.rm),
            .strb => try code.strbRegOffset(case.rt, case.rn, case.rm),
            .ldrh => try code.ldrhRegOffset(case.rt, case.rn, case.rm),
            .strh => try code.strhRegOffset(case.rt, case.rn, case.rm),
            .ldr32 => try code.ldrRegOffset32(case.rt, case.rn, case.rm),
            .str32 => try code.strRegOffset32(case.rt, case.rn, case.rm),
            .ldr64 => try code.ldrRegOffset(case.rt, case.rn, case.rm),
            .str64 => try code.strRegOffset(case.rt, case.rn, case.rm),
            .ldrsb32 => try code.ldrsbRegOffset32(case.rt, case.rn, case.rm),
            .ldrsb64 => try code.ldrsbRegOffset64(case.rt, case.rn, case.rm),
            .ldrsh32 => try code.ldrshRegOffset32(case.rt, case.rn, case.rm),
            .ldrsh64 => try code.ldrshRegOffset64(case.rt, case.rn, case.rm),
            .ldrsw => try code.ldrswRegOffset(case.rt, case.rn, case.rm),
        }
        try expectWord(case.expected, &code);
    }

    for (cases) |case| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        switch (case.kind) {
            .ldrb => try code.ldrbRegOffsetUxtw(case.rt, case.rn, case.rm),
            .strb => try code.strbRegOffsetUxtw(case.rt, case.rn, case.rm),
            .ldrh => try code.ldrhRegOffsetUxtw(case.rt, case.rn, case.rm),
            .strh => try code.strhRegOffsetUxtw(case.rt, case.rn, case.rm),
            .ldr32 => try code.ldrRegOffset32Uxtw(case.rt, case.rn, case.rm),
            .str32 => try code.strRegOffset32Uxtw(case.rt, case.rn, case.rm),
            .ldr64 => try code.ldrRegOffsetUxtw(case.rt, case.rn, case.rm),
            .str64 => try code.strRegOffsetUxtw(case.rt, case.rn, case.rm),
            .ldrsb32 => try code.ldrsbRegOffset32Uxtw(case.rt, case.rn, case.rm),
            .ldrsb64 => try code.ldrsbRegOffset64Uxtw(case.rt, case.rn, case.rm),
            .ldrsh32 => try code.ldrshRegOffset32Uxtw(case.rt, case.rn, case.rm),
            .ldrsh64 => try code.ldrshRegOffset64Uxtw(case.rt, case.rn, case.rm),
            .ldrsw => try code.ldrswRegOffsetUxtw(case.rt, case.rn, case.rm),
        }
        try expectWord((case.expected & ~@as(u32, 0x00002000)), &code);
    }
}

test "emit: FMIN s0, s1, s2" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.fminScalar(false, 0, 1, 2);
    try expectWord(0x1E225820, &code);
}

test "emit: FMAX d0, d1, d2" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.fmaxScalar(true, 0, 1, 2);
    try expectWord(0x1E624820, &code);
}

test "emit: FRINTN s0, s1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.frintScalar(false, .nearest, 0, 1);
    try expectWord(0x1E244020, &code);
}

test "emit: FRINTP d0, d1 (ceil)" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.frintScalar(true, .ceil, 0, 1);
    try expectWord(0x1E64C020, &code);
}

test "emit: FRINTM s0, s1 (floor)" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.frintScalar(false, .floor, 0, 1);
    try expectWord(0x1E254020, &code);
}

test "emit: FRINTZ d0, d1 (trunc)" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.frintScalar(true, .trunc, 0, 1);
    try expectWord(0x1E65C020, &code);
}

test "emit: CNT v0.8b, v1.8b" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.cnt8b(0, 1);
    try expectWord(0x0E205820, &code);
}

test "emit: CNT v0.16b, v1.16b" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.cnt16b(0, 1);
    try expectWord(0x4E205820, &code);
}

test "emit: ADDV b0, v1.8b" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.addvB8b(0, 1);
    try expectWord(0x0E31B820, &code);
}

test "emit: ADDP v16.4s, v17.4s, v30.4s" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.addp4s(16, 17, 30);
    try expectWord(0x4EBEBE30, &code);
}

test "emit: UMAXV b0, v1.16b" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.umaxvB16b(0, 1);
    try expectWord(0x6E30A820, &code);
}

test "emit: SIMD bitmask reduction helpers" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.sshr16b7(0, 1);
        try expectWord(0x4F090420, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.sshr8h15(2, 3);
        try expectWord(0x4F110462, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.sshr4s31(4, 5);
        try expectWord(0x4F2104A4, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.sshr2d63(6, 7);
        try expectWord(0x4F4104E6, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.addp16b(0, 0, 0);
        try expectWord(0x4E20BC00, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.addvH8h(0, 1);
        try expectWord(0x4E71B820, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.addvS4s(2, 3);
        try expectWord(0x4EB1B862, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.addpDScalar(4, 5);
        try expectWord(0x5EF1B8A4, &code);
    }
}

test "emit: UMINV lane-width all_true reductions" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.uminvB16b(0, 1);
        try expectWord(0x6E31A820, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.uminvH8h(2, 3);
        try expectWord(0x6E71A862, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.uminvS4s(4, 5);
        try expectWord(0x6EB1A8A4, &code);
    }
}

test "emit: LDR q0, [x1]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.ldrQ(0, .x1);
    try expectWord(0x3DC00020, &code);
}

test "emit: LDR s0 and d2 scalar vector loads" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ldrS(0, .x1);
        try expectWord(0xBD400020, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ldrD(2, .x3);
        try expectWord(0xFD400062, &code);
    }
}

test "emit: LD1R vector broadcast load forms" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1r16b(0, .x9);
        try expectWord(0x4D40C120, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1r8h(1, .x10);
        try expectWord(0x4D40C541, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1r4s(2, .x11);
        try expectWord(0x4D40C962, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1r2d(3, .x12);
        try expectWord(0x4D40CD83, &code);
    }
}

test "emit: LD1 lane loads" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1LaneB(0, 0, .x1);
        try expectWord(0x0D400020, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1LaneB(0, 15, .x1);
        try expectWord(0x4D401C20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1LaneH(2, 0, .x3);
        try expectWord(0x0D404062, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1LaneH(2, 7, .x3);
        try expectWord(0x4D405862, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1LaneS(4, 0, .x5);
        try expectWord(0x0D4080A4, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1LaneS(4, 3, .x5);
        try expectWord(0x4D4090A4, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1LaneD(6, 0, .x7);
        try expectWord(0x0D4084E6, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ld1LaneD(6, 1, .x7);
        try expectWord(0x4D4084E6, &code);
    }
}

test "emit: ST1 lane stores" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.st1LaneB(0, 0, .x1);
        try expectWord(0x0D000020, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.st1LaneB(0, 15, .x1);
        try expectWord(0x4D001C20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.st1LaneH(2, 0, .x3);
        try expectWord(0x0D004062, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.st1LaneH(2, 7, .x3);
        try expectWord(0x4D005862, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.st1LaneS(4, 0, .x5);
        try expectWord(0x0D0080A4, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.st1LaneS(4, 3, .x5);
        try expectWord(0x4D0090A4, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.st1LaneD(6, 0, .x7);
        try expectWord(0x0D0084E6, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.st1LaneD(6, 1, .x7);
        try expectWord(0x4D0084E6, &code);
    }
}

test "emit: STR q0, [x1]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.strQ(0, .x1);
    try expectWord(0x3D800020, &code);
}

test "emit: MOV v0.d[1], x17" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.insDFromGp64(0, 1, .x17);
    try expectWord(0x4E181E20, &code);
}

test "emit: MOV v20.d lanes from x4" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.insDFromGp64(20, 0, .x4);
        try expectWord(0x4E081C94, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.insDFromGp64(20, 1, .x4);
        try expectWord(0x4E181C94, &code);
    }
}

test "emit: DUP v0.4s, w1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.dup4sFromGp32(0, .x1);
    try expectWord(0x4E040C20, &code);
}

test "emit: DUP v0.2d, x3" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.dup2dFromGp64(0, .x3);
    try expectWord(0x4E080C60, &code);
}

test "emit: DUP v0.8h, w1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.dup8hFromGp32(0, .x1);
    try expectWord(0x4E020C20, &code);
}

test "emit: DUP v0.16b, w3" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.dup16bFromGp32(0, .x3);
    try expectWord(0x4E010C60, &code);
}

test "emit: MOV v0.s[2], w17" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.insSFromGp32(0, 2, .x17);
    try expectWord(0x4E141E20, &code);
}

test "emit: MOV v0.h[5], w17" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.insHFromGp32(0, 5, .x17);
    try expectWord(0x4E161E20, &code);
}

test "emit: MOV v20.b[13], w4" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.insBFromGp32(20, 13, .x4);
    try expectWord(0x4E1B1C94, &code);
}

test "emit: MVN v0.16b, v1.16b" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.mvn16b(0, 1);
    try expectWord(0x6E205820, &code);
}

test "emit: EOR v0.16b, v1.16b, v2.16b" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.bitwise16b(.eor, 0, 1, 2);
    try expectWord(0x6E221C20, &code);
}

test "emit: BSL v0.16b, v1.16b, v2.16b" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.bsl16b(0, 1, 2);
    try expectWord(0x6E621C20, &code);
}

test "emit: ADD v0.4s, v1.4s, v2.4s" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.i32x4Op(.add, 0, 1, 2);
    try expectWord(0x4EA28420, &code);
}

test "emit: CMEQ v0.4s, v1.4s, v2.4s" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.i32x4Op(.cmeq, 0, 1, 2);
    try expectWord(0x6EA28C20, &code);
}

test "emit: MUL v0.4s, v1.4s, v2.4s" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.i32x4Op(.mul, 0, 1, 2);
    try expectWord(0x4EA29C20, &code);
}

test "emit: vector FMLA/FMLS" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fmla4s(false, 0, 1, 2);
        try expectWord(0x4E22CC20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fmla4s(true, 0, 1, 2);
        try expectWord(0x4EA2CC20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fmla2d(false, 0, 1, 2);
        try expectWord(0x4E62CC20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fmla2d(true, 0, 1, 2);
        try expectWord(0x4EE2CC20, &code);
    }
}

test "emit: i32x4 min/max vector ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i32x4Op(.smin, 16, 17, 30);
        try expectWord(0x4EBE6E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i32x4Op(.umin, 16, 17, 30);
        try expectWord(0x6EBE6E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i32x4Op(.smax, 16, 17, 30);
        try expectWord(0x4EBE6630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i32x4Op(.umax, 16, 17, 30);
        try expectWord(0x6EBE6630, &code);
    }
}

test "emit: i8x16 vector ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.add, 16, 17, 30);
        try expectWord(0x4E3E8630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.sub, 16, 17, 30);
        try expectWord(0x6E3E8630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.sqadd, 16, 17, 30);
        try expectWord(0x4E3E0E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.uqadd, 16, 17, 30);
        try expectWord(0x6E3E0E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.sqsub, 16, 17, 30);
        try expectWord(0x4E3E2E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.uqsub, 16, 17, 30);
        try expectWord(0x6E3E2E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.cmeq, 16, 17, 30);
        try expectWord(0x6E3E8E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.cmgt, 16, 17, 30);
        try expectWord(0x4E3E3630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.cmge, 16, 17, 30);
        try expectWord(0x4E3E3E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.cmhi, 16, 17, 30);
        try expectWord(0x6E3E3630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.cmhs, 16, 17, 30);
        try expectWord(0x6E3E3E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.smin, 16, 17, 30);
        try expectWord(0x4E3E6E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.umin, 16, 17, 30);
        try expectWord(0x6E3E6E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.smax, 16, 17, 30);
        try expectWord(0x4E3E6630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.umax, 16, 17, 30);
        try expectWord(0x6E3E6630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i8x16Op(.urhadd, 16, 17, 30);
        try expectWord(0x6E3E1630, &code);
    }
}

test "emit: i16x8 vector ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.add, 0, 1, 2);
        try expectWord(0x4E628420, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.sub, 3, 4, 5);
        try expectWord(0x6E658483, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.mul, 6, 7, 8);
        try expectWord(0x4E689CE6, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.sqrdmulh, 16, 17, 30);
        try expectWord(0x6E7EB630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.sqadd, 16, 17, 30);
        try expectWord(0x4E7E0E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.uqadd, 16, 17, 30);
        try expectWord(0x6E7E0E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.sqsub, 16, 17, 30);
        try expectWord(0x4E7E2E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.uqsub, 16, 17, 30);
        try expectWord(0x6E7E2E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.cmeq, 9, 10, 11);
        try expectWord(0x6E6B8D49, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.cmgt, 12, 13, 14);
        try expectWord(0x4E6E35AC, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.cmge, 15, 16, 17);
        try expectWord(0x4E713E0F, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.cmhi, 18, 19, 20);
        try expectWord(0x6E743672, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.cmhs, 21, 22, 23);
        try expectWord(0x6E773ED5, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.smin, 16, 17, 30);
        try expectWord(0x4E7E6E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.umin, 16, 17, 30);
        try expectWord(0x6E7E6E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.smax, 16, 17, 30);
        try expectWord(0x4E7E6630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.umax, 16, 17, 30);
        try expectWord(0x6E7E6630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i16x8Op(.urhadd, 16, 17, 30);
        try expectWord(0x6E7E1630, &code);
    }
}

test "emit: i64x2 vector ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i64x2Op(.add, 16, 17, 30);
        try expectWord(0x4EFE8630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i64x2Op(.sub, 16, 17, 30);
        try expectWord(0x6EFE8630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i64x2Op(.cmeq, 16, 17, 30);
        try expectWord(0x6EFE8E30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i64x2Op(.cmgt, 16, 17, 30);
        try expectWord(0x4EFE3630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i64x2Op(.cmge, 16, 17, 30);
        try expectWord(0x4EFE3E30, &code);
    }
}

test "emit: f32x4 vector arithmetic/minmax ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f32x4Op(.add, 16, 17, 30);
        try expectWord(0x4E3ED630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f32x4Op(.sub, 16, 17, 30);
        try expectWord(0x4EBED630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f32x4Op(.mul, 16, 17, 30);
        try expectWord(0x6E3EDE30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f32x4Op(.div, 16, 17, 30);
        try expectWord(0x6E3EFE30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f32x4Op(.min, 16, 17, 30);
        try expectWord(0x4EBEF630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f32x4Op(.max, 16, 17, 30);
        try expectWord(0x4E3EF630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fcmeq4s(16, 17, 30);
        try expectWord(0x4E3EE630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fcmgt4s(16, 17, 30);
        try expectWord(0x6EBEE630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fcmge4s(16, 17, 30);
        try expectWord(0x6E3EE630, &code);
    }
}

test "emit: f32x4 vector unary ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fabs4s(16, 17);
        try expectWord(0x4EA0FA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fneg4s(16, 17);
        try expectWord(0x6EA0FA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fsqrt4s(16, 17);
        try expectWord(0x6EA1FA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.frintp4s(16, 17);
        try expectWord(0x4EA18A30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.frintm4s(16, 17);
        try expectWord(0x4E219A30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.frintz4s(16, 17);
        try expectWord(0x4EA19A30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.frintn4s(16, 17);
        try expectWord(0x4E218A30, &code);
    }
}

test "emit: f64x2 vector arithmetic ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f64x2Op(.add, 16, 17, 30);
        try expectWord(0x4E7ED630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f64x2Op(.sub, 16, 17, 30);
        try expectWord(0x4EFED630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f64x2Op(.mul, 16, 17, 30);
        try expectWord(0x6E7EDE30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f64x2Op(.div, 16, 17, 30);
        try expectWord(0x6E7EFE30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f64x2Op(.min, 16, 17, 30);
        try expectWord(0x4EFEF630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.f64x2Op(.max, 16, 17, 30);
        try expectWord(0x4E7EF630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fcmeq2d(16, 17, 30);
        try expectWord(0x4E7EE630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fcmgt2d(16, 17, 30);
        try expectWord(0x6EFEE630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fcmge2d(16, 17, 30);
        try expectWord(0x6E7EE630, &code);
    }
}

test "emit: f64x2 vector unary ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fabs2d(16, 17);
        try expectWord(0x4EE0FA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fneg2d(16, 17);
        try expectWord(0x6EE0FA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.fsqrt2d(16, 17);
        try expectWord(0x6EE1FA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.frintp2d(16, 17);
        try expectWord(0x4EE18A30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.frintm2d(16, 17);
        try expectWord(0x4E619A30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.frintz2d(16, 17);
        try expectWord(0x4EE19A30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.frintn2d(16, 17);
        try expectWord(0x4E618A30, &code);
    }
}

test "emit: SIMD float-to-int trunc_sat building blocks" {
    const cases = [_]struct { name: []const u8, expected: u32 }{
        .{ .name = "fcvtzs4s", .expected = 0x4EA1BA30 },
        .{ .name = "fcvtzu4s", .expected = 0x6EA1BA30 },
        .{ .name = "fcvtzs2d", .expected = 0x4EE1BA30 },
        .{ .name = "fcvtzu2d", .expected = 0x6EE1BA30 },
        .{ .name = "sqxtn2s2d", .expected = 0x0EA14A30 },
        .{ .name = "uqxtn2s2d", .expected = 0x2EA14A30 },
    };
    inline for (cases) |c| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try @field(CodeBuffer, c.name)(&code, 16, 17);
        try expectWord(c.expected, &code);
    }

    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.movi2dZero(16);
    try expectWord(0x6F00E410, &code);
}

test "emit: i32x4 variable shifts" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.sshl4s(16, 17, 30);
        try expectWord(0x4EBE4630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.neg4s(30, 30);
        try expectWord(0x6EA0BBDE, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ushl4s(20, 21, 30);
        try expectWord(0x6EBE46B4, &code);
    }
}

test "emit: i64x2 variable shifts" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.sshl2d(16, 17, 30);
        try expectWord(0x4EFE4630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.neg2d(16, 17);
        try expectWord(0x6EE0BA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ushl2d(20, 21, 30);
        try expectWord(0x6EFE46B4, &code);
    }
}

test "emit: i16x8 variable shifts" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.sshl8h(16, 17, 30);
        try expectWord(0x4E7E4630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.neg8h(30, 30);
        try expectWord(0x6E60BBDE, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ushl8h(20, 21, 30);
        try expectWord(0x6E7E46B4, &code);
    }
}

test "emit: i8x16 variable shifts" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.sshl16b(16, 17, 30);
        try expectWord(0x4E3E4630, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.neg16b(16, 17);
        try expectWord(0x6E20BA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ushl16b(20, 21, 30);
        try expectWord(0x6E3E46B4, &code);
    }
}

test "emit: integer SIMD abs and neg ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.abs16b(16, 17);
        try expectWord(0x4E20BA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.neg16b(16, 17);
        try expectWord(0x6E20BA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.abs8h(16, 17);
        try expectWord(0x4E60BA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.neg8h(16, 17);
        try expectWord(0x6E60BA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.abs4s(16, 17);
        try expectWord(0x4EA0BA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.neg4s(16, 17);
        try expectWord(0x6EA0BA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.abs2d(16, 17);
        try expectWord(0x4EE0BA30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.neg2d(16, 17);
        try expectWord(0x6EE0BA30, &code);
    }
}

test "emit: integer SIMD pairwise extended add ops" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.saddlp8h16b(16, 17);
        try expectWord(0x4E202A30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.uaddlp8h16b(16, 17);
        try expectWord(0x6E202A30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.saddlp4s8h(16, 17);
        try expectWord(0x4E602A30, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.uaddlp4s8h(16, 17);
        try expectWord(0x6E602A30, &code);
    }
}

test "emit: integer SIMD widening extend low/high ops" {
    const cases = [_]struct { name: []const u8, expected: u32 }{
        .{ .name = "sshll8h8b", .expected = 0x0F08A630 },
        .{ .name = "ushll8h8b", .expected = 0x2F08A630 },
        .{ .name = "sshll2_8h16b", .expected = 0x4F08A630 },
        .{ .name = "ushll2_8h16b", .expected = 0x6F08A630 },
        .{ .name = "sshll4s4h", .expected = 0x0F10A630 },
        .{ .name = "ushll4s4h", .expected = 0x2F10A630 },
        .{ .name = "sshll2_4s8h", .expected = 0x4F10A630 },
        .{ .name = "ushll2_4s8h", .expected = 0x6F10A630 },
        .{ .name = "sshll2d2s", .expected = 0x0F20A630 },
        .{ .name = "ushll2d2s", .expected = 0x2F20A630 },
        .{ .name = "sshll2_2d4s", .expected = 0x4F20A630 },
        .{ .name = "ushll2_2d4s", .expected = 0x6F20A630 },
    };
    inline for (cases) |c| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try @field(CodeBuffer, c.name)(&code, 16, 17);
        try expectWord(c.expected, &code);
    }
}

test "emit: SIMD int-to-float conversion ops" {
    const cases = [_]struct { name: []const u8, expected: u32 }{
        .{ .name = "scvtf4s", .expected = 0x4E21DA30 },
        .{ .name = "ucvtf4s", .expected = 0x6E21DA30 },
        .{ .name = "scvtf2d", .expected = 0x4E61DA30 },
        .{ .name = "ucvtf2d", .expected = 0x6E61DA30 },
    };
    inline for (cases) |c| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try @field(CodeBuffer, c.name)(&code, 16, 17);
        try expectWord(c.expected, &code);
    }
}

test "emit: SIMD float precision conversion ops" {
    const cases = [_]struct { name: []const u8, expected: u32 }{
        .{ .name = "fcvtn2s2d", .expected = 0x0E616A30 },
        .{ .name = "fcvtl2d2s", .expected = 0x0E617A30 },
    };
    inline for (cases) |c| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try @field(CodeBuffer, c.name)(&code, 16, 17);
        try expectWord(c.expected, &code);
    }
}

test "emit: integer SIMD widening multiply low/high ops" {
    const cases = [_]struct { name: []const u8, expected: u32 }{
        .{ .name = "smull8h8b", .expected = 0x0E32C230 },
        .{ .name = "umull8h8b", .expected = 0x2E32C230 },
        .{ .name = "smull2_8h16b", .expected = 0x4E32C230 },
        .{ .name = "umull2_8h16b", .expected = 0x6E32C230 },
        .{ .name = "smull4s4h", .expected = 0x0E72C230 },
        .{ .name = "umull4s4h", .expected = 0x2E72C230 },
        .{ .name = "smull2_4s8h", .expected = 0x4E72C230 },
        .{ .name = "umull2_4s8h", .expected = 0x6E72C230 },
        .{ .name = "smull2d2s", .expected = 0x0EB2C230 },
        .{ .name = "umull2d2s", .expected = 0x2EB2C230 },
        .{ .name = "smull2_2d4s", .expected = 0x4EB2C230 },
        .{ .name = "umull2_2d4s", .expected = 0x6EB2C230 },
    };
    inline for (cases) |c| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try @field(CodeBuffer, c.name)(&code, 16, 17, 18);
        try expectWord(c.expected, &code);
    }
}

test "emit: integer SIMD narrow saturating ops" {
    const cases = [_]struct { name: []const u8, expected: u32 }{
        .{ .name = "sqxtn8b8h", .expected = 0x0E214A30 },
        .{ .name = "sqxtn2_16b8h", .expected = 0x4E214A30 },
        .{ .name = "sqxtun8b8h", .expected = 0x2E212A30 },
        .{ .name = "sqxtun2_16b8h", .expected = 0x6E212A30 },
        .{ .name = "sqxtn4h4s", .expected = 0x0E614A30 },
        .{ .name = "sqxtn2_8h4s", .expected = 0x4E614A30 },
        .{ .name = "sqxtun4h4s", .expected = 0x2E612A30 },
        .{ .name = "sqxtun2_8h4s", .expected = 0x6E612A30 },
    };
    inline for (cases) |c| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try @field(CodeBuffer, c.name)(&code, 16, 17);
        try expectWord(c.expected, &code);
    }
}

test "emit: signed i32x4 comparisons" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i32x4Op(.cmgt, 0, 1, 2);
        try expectWord(0x4EA23420, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i32x4Op(.cmge, 0, 1, 2);
        try expectWord(0x4EA23C20, &code);
    }
}

test "emit: unsigned i32x4 comparisons" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i32x4Op(.cmhi, 0, 1, 2);
        try expectWord(0x6EA23420, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.i32x4Op(.cmhs, 0, 1, 2);
        try expectWord(0x6EA23C20, &code);
    }
}

test "emit: UMOV w0, v1.s[3]" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.umovWFromS(.x0, 1, 3);
    try expectWord(0x0E1C3C20, &code);
}

test "emit: UMOV x from d lane" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.umovXFromD(.x5, 6, 0);
        try expectWord(0x4E083CC5, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.umovXFromD(.x5, 6, 1);
        try expectWord(0x4E183CC5, &code);
    }
}

test "emit: UMOV/SMOV w from h lane" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.umovWFromH(.x2, 3, 6);
        try expectWord(0x0E1A3C62, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.smovWFromH(.x4, 5, 7);
        try expectWord(0x0E1E2CA4, &code);
    }
}

test "emit: UMOV/SMOV w from b lane" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.umovWFromB(.x5, 6, 15);
        try expectWord(0x0E1F3CC5, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.smovWFromB(.x5, 6, 15);
        try expectWord(0x0E1F2CC5, &code);
    }
}

test "emit: DMB ISH" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.dmbIsh();
    try expectWord(0xD5033BBF, &code);
}

test "emit: LDAR Wt/Xt + LDARB/LDARH" {
    const sizes = [_]u8{ 1, 2, 4, 8 };
    const expected = [_]u32{ 0x08DFFC20, 0x48DFFC20, 0x88DFFC20, 0xC8DFFC20 };
    for (sizes, expected) |size, want| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ldarSized(.x0, .x1, size);
        try expectWord(want, &code);
    }
}

test "emit: STLR Wt/Xt + STLRB/STLRH" {
    const sizes = [_]u8{ 1, 2, 4, 8 };
    const expected = [_]u32{ 0x089FFC20, 0x489FFC20, 0x889FFC20, 0xC89FFC20 };
    for (sizes, expected) |size, want| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.stlrSized(.x0, .x1, size);
        try expectWord(want, &code);
    }
}

test "emit: LDAXR sized" {
    const sizes = [_]u8{ 1, 2, 4, 8 };
    const expected = [_]u32{ 0x085FFC20, 0x485FFC20, 0x885FFC20, 0xC85FFC20 };
    for (sizes, expected) |size, want| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.ldaxrSized(.x0, .x1, size);
        try expectWord(want, &code);
    }
}

test "emit: STLXR sized" {
    const sizes = [_]u8{ 1, 2, 4, 8 };
    // STLXR Ws=w2, Wt=w0, [x1]
    const expected = [_]u32{ 0x0802FC20, 0x4802FC20, 0x8802FC20, 0xC802FC20 };
    for (sizes, expected) |size, want| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.stlxrSized(.x2, .x0, .x1, size);
        try expectWord(want, &code);
    }
}

test "emit: CBNZ W offset" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.cbnz32(.x2, 0);
    try expectWord(0x35000002, &code);
    var code2 = CodeBuffer.init(std.testing.allocator);
    defer code2.deinit();
    try code2.cbnz32(.x0, 1);
    try expectWord(0x35000020, &code2);
}

test "emit: CBZ X offset" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.cbz64(.x5, 4);
    try expectWord(0xB4000085, &code);
    var code2 = CodeBuffer.init(std.testing.allocator);
    defer code2.deinit();
    try code2.cbz64(.lr, 1);
    try expectWord(0xB400003E, &code2);
}

test "emit: CBNZ X offset" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.cbnz64(.x5, 4);
    try expectWord(0xB5000085, &code);
    var code2 = CodeBuffer.init(std.testing.allocator);
    defer code2.deinit();
    try code2.cbnz64(.x0, 1);
    try expectWord(0xB5000020, &code2);
}

test "emit: CMN immediate 32-bit and 64-bit" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.cmnImm32(.x0, 1);
        try expectWord(0x3100041F, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.cmnImm(.x1, 4095);
        try expectWord(0xB13FFC3F, &code);
    }
}

test "emit: SBFM 32-bit and 64-bit" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        // SBFM w0, w1, #8, #23 (SBFX w0, w1, #8, #16)
        try code.sbfm32(.x0, .x1, 8, 23);
        try expectWord(0x13085C20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        // SBFM x0, x1, #12, #43 (SBFX x0, x1, #12, #32)
        try code.sbfm64(.x0, .x1, 12, 43);
        try expectWord(0x934CAC20, &code);
    }
}

test "emit: LSE LDADDAL W" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.lseAtomic(.add, .x1, .x0, .x2, 4);
    try expectWord(0xB8E10040, &code);
}

test "emit: LSE LDCLRAL W" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.lseAtomic(.clr, .x1, .x0, .x2, 4);
    try expectWord(0xB8E11040, &code);
}

test "emit: LSE LDSETAL W" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.lseAtomic(.set, .x1, .x0, .x2, 4);
    try expectWord(0xB8E13040, &code);
}

test "emit: LSE LDEORAL W" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.lseAtomic(.eor, .x1, .x0, .x2, 4);
    try expectWord(0xB8E12040, &code);
}

test "emit: LSE SWPAL W" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.lseAtomic(.swp, .x1, .x0, .x2, 4);
    try expectWord(0xB8E18040, &code);
}

test "emit: LSE CASAL sizes" {
    const sizes = [_]u8{ 1, 2, 4, 8 };
    const expected = [_]u32{ 0x08E1FC40, 0x48E1FC40, 0x88E1FC40, 0xC8E1FC40 };
    for (sizes, expected) |size, want| {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.casAl(.x1, .x0, .x2, size);
        try expectWord(want, &code);
    }
}

test "emit: NEG x0, x1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.negReg64(.x0, .x1);
    try expectWord(0xCB0103E0, &code);
}

test "emit: MVN x0, x1" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try code.mvnReg64(.x0, .x1);
    try expectWord(0xAA2103E0, &code);
}

test "emit: encodeLogicalImm32 and encodeLogicalImm64" {
    // 0 and all-ones are never valid AArch64 logical immediates.
    try std.testing.expect(CodeBuffer.encodeLogicalImm32(0) == null);
    try std.testing.expect(CodeBuffer.encodeLogicalImm32(0xFFFFFFFF) == null);
    try std.testing.expect(CodeBuffer.encodeLogicalImm64(0) == null);
    try std.testing.expect(CodeBuffer.encodeLogicalImm64(0xFFFFFFFFFFFFFFFF) == null);
    // Non-contiguous non-repeating pattern (e.g. 0b101 = 5) is invalid.
    try std.testing.expect(CodeBuffer.encodeLogicalImm32(5) == null);
    try std.testing.expect(CodeBuffer.encodeLogicalImm64(5) == null);

    // 32-bit 0xFF (8 contiguous low ones): N=0, immr=0, imms=7
    const imm_ff_32 = CodeBuffer.encodeLogicalImm32(0xFF).?;
    try std.testing.expectEqual(@as(u1, 0), imm_ff_32.n);
    try std.testing.expectEqual(@as(u6, 0), imm_ff_32.immr);
    try std.testing.expectEqual(@as(u6, 7), imm_ff_32.imms);

    // 64-bit 0xFFFF (16 contiguous low ones): N=1, immr=0, imms=15
    const imm_ffff_64 = CodeBuffer.encodeLogicalImm64(0xFFFF).?;
    try std.testing.expectEqual(@as(u1, 1), imm_ffff_64.n);
    try std.testing.expectEqual(@as(u6, 0), imm_ffff_64.immr);
    try std.testing.expectEqual(@as(u6, 15), imm_ffff_64.imms);

    // 32-bit rotated mask ~7 (0xFFFFFFF8): 29 ones rotated left by 3 -> ROR by 29 (immr=29, imms=28)
    const imm_not7_32 = CodeBuffer.encodeLogicalImm32(0xFFFFFFF8).?;
    try std.testing.expectEqual(@as(u1, 0), imm_not7_32.n);
    try std.testing.expectEqual(@as(u6, 29), imm_not7_32.immr);
    try std.testing.expectEqual(@as(u6, 28), imm_not7_32.imms);

    // Sub-element repeating pattern: 0x00FF00FF in 32-bit (element size 16, 8 ones):
    // N=0, immr=0, imms=0b100111 = 39.
    const imm_rep16 = CodeBuffer.encodeLogicalImm32(0x00FF00FF).?;
    try std.testing.expectEqual(@as(u1, 0), imm_rep16.n);
    try std.testing.expectEqual(@as(u6, 0), imm_rep16.immr);
    try std.testing.expectEqual(@as(u6, 0b100111), imm_rep16.imms);
}

test "emit: AND/ORR/EOR logical immediate 32-bit and 64-bit" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.andImm32(.x0, .x1, CodeBuffer.encodeLogicalImm32(0xFF).?);
        // AND w0, w1, #0xff -> 0x12001C20
        try expectWord(0x12001C20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.andImm64(.x0, .x1, CodeBuffer.encodeLogicalImm64(0xFFFF).?);
        // AND x0, x1, #0xffff -> 0x92403C20
        try expectWord(0x92403C20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.orrImm32(.x2, .x3, CodeBuffer.encodeLogicalImm32(1).?);
        // ORR w2, w3, #1 -> 0x32000062
        try expectWord(0x32000062, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.eorImm64(.x4, .x5, CodeBuffer.encodeLogicalImm64(1).?);
        // EOR x4, x5, #1 -> 0xD24000A4
        try expectWord(0xD24000A4, &code);
    }
}

test "emit: 32-bit and 64-bit immediate shifts and rotates" {
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.lslImm32(.x0, .x1, 4);
        // UBFM w0, w1, #28, #27 -> 0x531C6C20
        try expectWord(0x531C6C20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.lsrImm32(.x0, .x1, 4);
        // UBFM w0, w1, #4, #31 -> 0x53047C20
        try expectWord(0x53047C20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.asrImm32(.x0, .x1, 4);
        // SBFM w0, w1, #4, #31 -> 0x13047C20
        try expectWord(0x13047C20, &code);
    }
    {
        var code = CodeBuffer.init(std.testing.allocator);
        defer code.deinit();
        try code.rorImm32(.x0, .x1, 5);
        // EXTR w0, w1, w1, #5 -> 0x13811420
        try expectWord(0x13811420, &code);
    }
}
