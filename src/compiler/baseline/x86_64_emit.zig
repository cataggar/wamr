//! Self-contained x86-64 machine code emitter for the single-pass baseline JIT.
//!
//! Intentionally isolated from `src/compiler/codegen/x86_64/` to keep the
//! `compiler_baseline` layer self-contained and acyclic.

const std = @import("std");

pub const Reg = enum(u4) {
    rax = 0,
    rcx = 1,
    rdx = 2,
    rbx = 3,
    rsp = 4,
    rbp = 5,
    rsi = 6,
    rdi = 7,
    r8 = 8,
    r9 = 9,
    r10 = 10,
    r11 = 11,
    r12 = 12,
    r13 = 13,
    r14 = 14,
    r15 = 15,

    pub inline fn low3(self: Reg) u3 {
        return @truncate(@backingInt(self));
    }

    pub inline fn isExt(self: Reg) bool {
        return @backingInt(self) >= 8;
    }
};

pub const Cc = enum(u4) {
    b = 0x2, // below (unsigned <)
    ae = 0x3, // above or equal (unsigned >=)
    e = 0x4, // equal (==)
    ne = 0x5, // not equal (!=)
    be = 0x6, // below or equal (unsigned <=)
    a = 0x7, // above (unsigned >)
    s = 0x8, // sign (negative)
    ns = 0x9, // not sign
    p = 0xA, // parity (unordered)
    np = 0xB, // not parity (ordered)
    l = 0xC, // less (signed <)
    ge = 0xD, // greater or equal (signed >=)
    le = 0xE, // less or equal (signed <=)
    g = 0xF, // greater (signed >)

    pub inline fn invert(self: Cc) Cc {
        return @fromBackingInt(@backingInt(self) ^ 1);
    }
};

pub const CodeBuffer = struct {
    bytes: std.ArrayList(u8) = .empty,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) CodeBuffer {
        return .{ .bytes = .empty, .allocator = allocator };
    }

    pub fn deinit(self: *CodeBuffer) void {
        self.bytes.deinit(self.allocator);
    }

    pub inline fn len(self: *const CodeBuffer) usize {
        return self.bytes.items.len;
    }

    pub inline fn emitByte(self: *CodeBuffer, b: u8) !void {
        try self.bytes.append(self.allocator, b);
    }

    pub inline fn emitSlice(self: *CodeBuffer, s: []const u8) !void {
        try self.bytes.appendSlice(self.allocator, s);
    }

    pub inline fn emitU32(self: *CodeBuffer, v: u32) !void {
        var buf: [4]u8 = undefined;
        std.mem.writeInt(u32, &buf, v, .little);
        try self.emitSlice(&buf);
    }

    pub inline fn emitI32(self: *CodeBuffer, v: i32) !void {
        try self.emitU32(@bitCast(v));
    }

    pub inline fn emitU64(self: *CodeBuffer, v: u64) !void {
        var buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &buf, v, .little);
        try self.emitSlice(&buf);
    }

    pub inline fn patchI32(self: *CodeBuffer, offset: usize, v: i32) void {
        std.mem.writeInt(i32, self.bytes.items[offset..][0..4], v, .little);
    }

    pub inline fn patchRel32(self: *CodeBuffer, patch_off: usize, target_off: usize) void {
        const rel: i32 = @intCast(@as(i64, @intCast(target_off)) - @as(i64, @intCast(patch_off + 4)));
        self.patchI32(patch_off, rel);
    }

    inline fn emitRex(self: *CodeBuffer, w: bool, r: bool, x: bool, b: bool) !void {
        const rex: u8 = 0x40 |
            (@as(u8, @intFromBool(w)) << 3) |
            (@as(u8, @intFromBool(r)) << 2) |
            (@as(u8, @intFromBool(x)) << 1) |
            @as(u8, @intFromBool(b));
        if (rex != 0x40) try self.emitByte(rex);
    }

    inline fn emitRexForce(self: *CodeBuffer, w: bool, r: bool, x: bool, b: bool) !void {
        const rex: u8 = 0x40 |
            (@as(u8, @intFromBool(w)) << 3) |
            (@as(u8, @intFromBool(r)) << 2) |
            (@as(u8, @intFromBool(x)) << 1) |
            @as(u8, @intFromBool(b));
        try self.emitByte(rex);
    }

    inline fn modrm(mod: u2, reg: u3, rm: u3) u8 {
        return (@as(u8, mod) << 6) | (@as(u8, reg) << 3) | @as(u8, rm);
    }

    inline fn sib(scale: u2, index: u3, base: u3) u8 {
        return (@as(u8, scale) << 6) | (@as(u8, index) << 3) | @as(u8, base);
    }

    fn emitMemModRM(self: *CodeBuffer, reg_field: u3, base: Reg, disp: i32) !void {
        const b3 = base.low3();
        if (disp == 0 and b3 != 5) {
            try self.emitByte(modrm(0, reg_field, b3));
            if (b3 == 4) try self.emitByte(0x24);
        } else if (disp >= -128 and disp <= 127) {
            try self.emitByte(modrm(1, reg_field, b3));
            if (b3 == 4) try self.emitByte(0x24);
            try self.emitByte(@bitCast(@as(i8, @intCast(disp))));
        } else {
            try self.emitByte(modrm(2, reg_field, b3));
            if (b3 == 4) try self.emitByte(0x24);
            try self.emitI32(disp);
        }
    }

    fn emitSibModRM(self: *CodeBuffer, reg_field: u3, base: Reg, index: Reg, scale: u2, disp: i32) !void {
        std.debug.assert(index != .rsp);
        const b3 = base.low3();
        const idx3 = index.low3();
        if (disp == 0 and b3 != 5) {
            try self.emitByte(modrm(0, reg_field, 4));
            try self.emitByte(sib(scale, idx3, b3));
        } else if (disp >= -128 and disp <= 127) {
            try self.emitByte(modrm(1, reg_field, 4));
            try self.emitByte(sib(scale, idx3, b3));
            try self.emitByte(@bitCast(@as(i8, @intCast(disp))));
        } else {
            try self.emitByte(modrm(2, reg_field, 4));
            try self.emitByte(sib(scale, idx3, b3));
            try self.emitI32(disp);
        }
    }

    // ── Stack / Prologue / Epilogue ─────────────────────────────────────

    pub fn pushReg(self: *CodeBuffer, reg: Reg) !void {
        if (reg.isExt()) try self.emitByte(0x41);
        try self.emitByte(0x50 + @as(u8, reg.low3()));
    }

    pub fn popReg(self: *CodeBuffer, reg: Reg) !void {
        if (reg.isExt()) try self.emitByte(0x41);
        try self.emitByte(0x58 + @as(u8, reg.low3()));
    }

    pub fn ret(self: *CodeBuffer) !void {
        try self.emitByte(0xC3);
    }

    pub fn leaRegMem(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32) !void {
        try self.emitRex(true, dst.isExt(), false, base.isExt());
        try self.emitByte(0x8D);
        try self.emitMemModRM(dst.low3(), base, disp);
    }

    // ── Moves & Immediates ──────────────────────────────────────────────

    pub fn movRegReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst == src) return;
        try self.emitRex(true, src.isExt(), false, dst.isExt());
        try self.emitByte(0x89);
        try self.emitByte(modrm(3, src.low3(), dst.low3()));
    }

    /// 32-bit move (always emitted even when dst == src to zero-extend upper 32 bits).
    pub fn movRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.emitRex(false, src.isExt(), false, dst.isExt());
        try self.emitByte(0x89);
        try self.emitByte(modrm(3, src.low3(), dst.low3()));
    }

    /// Zero-extended 32-bit immediate into 64-bit reg (`mov r32, imm32` or `xor r32, r32`).
    pub fn movRegImm32Zero(self: *CodeBuffer, dst: Reg, val: u32) !void {
        if (val == 0) {
            try self.xorRegReg32(dst, dst);
            return;
        }
        if (dst.isExt()) try self.emitByte(0x41);
        try self.emitByte(0xB8 + @as(u8, dst.low3()));
        try self.emitU32(val);
    }

    /// 64-bit immediate into 64-bit reg (uses compact 32-bit forms when possible).
    pub fn movRegImm64(self: *CodeBuffer, dst: Reg, val: u64) !void {
        if (val == 0) {
            try self.xorRegReg32(dst, dst);
            return;
        }
        if (val <= 0xFFFF_FFFF) {
            try self.movRegImm32Zero(dst, @truncate(val));
            return;
        }
        const sval: i64 = @bitCast(val);
        if (sval >= std.math.minInt(i32) and sval <= std.math.maxInt(i32)) {
            try self.emitRex(true, false, false, dst.isExt());
            try self.emitByte(0xC7);
            try self.emitByte(modrm(3, 0, dst.low3()));
            try self.emitI32(@intCast(sval));
            return;
        }
        try self.emitRex(true, false, false, dst.isExt());
        try self.emitByte(0xB8 + @as(u8, dst.low3()));
        try self.emitU64(val);
    }

    /// Flag-preserving 64-bit immediate move (never uses `xor`).
    pub fn movRegImm64PreserveFlags(self: *CodeBuffer, dst: Reg, val: u64) !void {
        if (val <= 0xFFFF_FFFF) {
            if (dst.isExt()) try self.emitByte(0x41);
            try self.emitByte(0xB8 + @as(u8, dst.low3()));
            try self.emitU32(@truncate(val));
            return;
        }
        try self.emitRex(true, false, false, dst.isExt());
        try self.emitByte(0xB8 + @as(u8, dst.low3()));
        try self.emitU64(val);
    }

    pub fn movRegMem64(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32) !void {
        try self.emitRex(true, dst.isExt(), false, base.isExt());
        try self.emitByte(0x8B);
        try self.emitMemModRM(dst.low3(), base, disp);
    }

    pub fn movRegMem32(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32) !void {
        try self.emitRex(false, dst.isExt(), false, base.isExt());
        try self.emitByte(0x8B);
        try self.emitMemModRM(dst.low3(), base, disp);
    }

    pub fn movMemReg64(self: *CodeBuffer, base: Reg, disp: i32, src: Reg) !void {
        try self.emitRex(true, src.isExt(), false, base.isExt());
        try self.emitByte(0x89);
        try self.emitMemModRM(src.low3(), base, disp);
    }

    pub fn movMemReg32(self: *CodeBuffer, base: Reg, disp: i32, src: Reg) !void {
        try self.emitRex(false, src.isExt(), false, base.isExt());
        try self.emitByte(0x89);
        try self.emitMemModRM(src.low3(), base, disp);
    }

    pub fn movMemImm32SignExt64(self: *CodeBuffer, base: Reg, disp: i32, imm: i32) !void {
        try self.emitRex(true, false, false, base.isExt());
        try self.emitByte(0xC7);
        try self.emitMemModRM(0, base, disp);
        try self.emitI32(imm);
    }

    pub fn movMemImm32(self: *CodeBuffer, base: Reg, disp: i32, imm: u32) !void {
        try self.emitRex(false, false, false, base.isExt());
        try self.emitByte(0xC7);
        try self.emitMemModRM(0, base, disp);
        try self.emitU32(imm);
    }

    // ── Sized Memory Load / Store ([base + disp] and [base + idx + disp]) ──

    pub fn loadMem(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32, size: u8, sign_ext: bool, is64_dest: bool) !void {
        switch (size) {
            1 => {
                if (sign_ext) {
                    try self.emitRex(is64_dest, dst.isExt(), false, base.isExt());
                    try self.emitSlice(&.{ 0x0F, 0xBE });
                } else {
                    try self.emitRex(false, dst.isExt(), false, base.isExt());
                    try self.emitSlice(&.{ 0x0F, 0xB6 });
                }
                try self.emitMemModRM(dst.low3(), base, disp);
            },
            2 => {
                if (sign_ext) {
                    try self.emitRex(is64_dest, dst.isExt(), false, base.isExt());
                    try self.emitSlice(&.{ 0x0F, 0xBF });
                } else {
                    try self.emitRex(false, dst.isExt(), false, base.isExt());
                    try self.emitSlice(&.{ 0x0F, 0xB7 });
                }
                try self.emitMemModRM(dst.low3(), base, disp);
            },
            4 => {
                if (sign_ext and is64_dest) {
                    try self.emitRex(true, dst.isExt(), false, base.isExt());
                    try self.emitByte(0x63); // movsxd
                } else {
                    try self.emitRex(false, dst.isExt(), false, base.isExt());
                    try self.emitByte(0x8B);
                }
                try self.emitMemModRM(dst.low3(), base, disp);
            },
            8 => try self.movRegMem64(dst, base, disp),
            else => unreachable,
        }
    }

    pub fn loadMemSib(self: *CodeBuffer, dst: Reg, base: Reg, idx: Reg, disp: i32, size: u8, sign_ext: bool, is64_dest: bool) !void {
        switch (size) {
            1 => {
                if (sign_ext) {
                    try self.emitRex(is64_dest, dst.isExt(), idx.isExt(), base.isExt());
                    try self.emitSlice(&.{ 0x0F, 0xBE });
                } else {
                    try self.emitRex(false, dst.isExt(), idx.isExt(), base.isExt());
                    try self.emitSlice(&.{ 0x0F, 0xB6 });
                }
                try self.emitSibModRM(dst.low3(), base, idx, 0, disp);
            },
            2 => {
                if (sign_ext) {
                    try self.emitRex(is64_dest, dst.isExt(), idx.isExt(), base.isExt());
                    try self.emitSlice(&.{ 0x0F, 0xBF });
                } else {
                    try self.emitRex(false, dst.isExt(), idx.isExt(), base.isExt());
                    try self.emitSlice(&.{ 0x0F, 0xB7 });
                }
                try self.emitSibModRM(dst.low3(), base, idx, 0, disp);
            },
            4 => {
                if (sign_ext and is64_dest) {
                    try self.emitRex(true, dst.isExt(), idx.isExt(), base.isExt());
                    try self.emitByte(0x63);
                } else {
                    try self.emitRex(false, dst.isExt(), idx.isExt(), base.isExt());
                    try self.emitByte(0x8B);
                }
                try self.emitSibModRM(dst.low3(), base, idx, 0, disp);
            },
            8 => {
                try self.emitRex(true, dst.isExt(), idx.isExt(), base.isExt());
                try self.emitByte(0x8B);
                try self.emitSibModRM(dst.low3(), base, idx, 0, disp);
            },
            else => unreachable,
        }
    }

    pub fn storeMem(self: *CodeBuffer, base: Reg, disp: i32, src: Reg, size: u8) !void {
        switch (size) {
            1 => {
                if (src.isExt() or base.isExt() or src.low3() >= 4) {
                    try self.emitRexForce(false, src.isExt(), false, base.isExt());
                }
                try self.emitByte(0x88);
                try self.emitMemModRM(src.low3(), base, disp);
            },
            2 => {
                try self.emitByte(0x66);
                try self.emitRex(false, src.isExt(), false, base.isExt());
                try self.emitByte(0x89);
                try self.emitMemModRM(src.low3(), base, disp);
            },
            4 => try self.movMemReg32(base, disp, src),
            8 => try self.movMemReg64(base, disp, src),
            else => unreachable,
        }
    }

    pub fn storeMemSib(self: *CodeBuffer, base: Reg, idx: Reg, disp: i32, src: Reg, size: u8) !void {
        switch (size) {
            1 => {
                if (src.isExt() or idx.isExt() or base.isExt() or src.low3() >= 4) {
                    try self.emitRexForce(false, src.isExt(), idx.isExt(), base.isExt());
                }
                try self.emitByte(0x88);
                try self.emitSibModRM(src.low3(), base, idx, 0, disp);
            },
            2 => {
                try self.emitByte(0x66);
                try self.emitRex(false, src.isExt(), idx.isExt(), base.isExt());
                try self.emitByte(0x89);
                try self.emitSibModRM(src.low3(), base, idx, 0, disp);
            },
            4 => {
                try self.emitRex(false, src.isExt(), idx.isExt(), base.isExt());
                try self.emitByte(0x89);
                try self.emitSibModRM(src.low3(), base, idx, 0, disp);
            },
            8 => {
                try self.emitRex(true, src.isExt(), idx.isExt(), base.isExt());
                try self.emitByte(0x89);
                try self.emitSibModRM(src.low3(), base, idx, 0, disp);
            },
            else => unreachable,
        }
    }

    // ── Integer ALU ─────────────────────────────────────────────────────

    pub fn aluRegReg(self: *CodeBuffer, opcode: u8, dst: Reg, src: Reg, is64: bool) !void {
        try self.emitRex(is64, src.isExt(), false, dst.isExt());
        try self.emitByte(opcode);
        try self.emitByte(modrm(3, src.low3(), dst.low3()));
    }

    pub fn aluRegImm32(self: *CodeBuffer, digit: u3, dst: Reg, imm: i32, is64: bool) !void {
        try self.emitRex(is64, false, false, dst.isExt());
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.emitByte(modrm(3, digit, dst.low3()));
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.emitByte(modrm(3, digit, dst.low3()));
            try self.emitI32(imm);
        }
    }

    pub fn aluRegMem(self: *CodeBuffer, opcode: u8, dst: Reg, base: Reg, disp: i32, is64: bool) !void {
        try self.emitRex(is64, dst.isExt(), false, base.isExt());
        try self.emitByte(opcode);
        try self.emitMemModRM(dst.low3(), base, disp);
    }

    pub fn addRegReg(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.aluRegReg(0x01, dst, src, is64);
    }
    pub fn subRegReg(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.aluRegReg(0x29, dst, src, is64);
    }
    pub fn andRegReg(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.aluRegReg(0x21, dst, src, is64);
    }
    pub fn orRegReg(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.aluRegReg(0x09, dst, src, is64);
    }
    pub fn xorRegReg(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.aluRegReg(0x31, dst, src, is64);
    }
    pub fn xorRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.aluRegReg(0x31, dst, src, false);
    }
    pub fn cmpRegReg(self: *CodeBuffer, lhs: Reg, rhs: Reg, is64: bool) !void {
        try self.aluRegReg(0x39, lhs, rhs, is64);
    }
    pub fn testRegReg(self: *CodeBuffer, a: Reg, b: Reg, is64: bool) !void {
        try self.aluRegReg(0x85, a, b, is64);
    }

    pub fn addRegImm32(self: *CodeBuffer, dst: Reg, imm: i32, is64: bool) !void {
        try self.aluRegImm32(0, dst, imm, is64);
    }
    pub fn subRegImm32(self: *CodeBuffer, dst: Reg, imm: i32, is64: bool) !void {
        try self.aluRegImm32(5, dst, imm, is64);
    }
    /// Always 4-byte imm32 encoding (for patchable prologue `sub rsp, frame_size`).
    pub fn subRspImm32Fixed(self: *CodeBuffer, imm: i32) !usize {
        try self.emitSlice(&.{ 0x48, 0x81, 0xEC });
        const patch_off = self.len();
        try self.emitI32(imm);
        return patch_off;
    }
    pub fn andRegImm32(self: *CodeBuffer, dst: Reg, imm: i32, is64: bool) !void {
        try self.aluRegImm32(4, dst, imm, is64);
    }
    pub fn orRegImm32(self: *CodeBuffer, dst: Reg, imm: i32, is64: bool) !void {
        try self.aluRegImm32(1, dst, imm, is64);
    }
    pub fn xorRegImm32(self: *CodeBuffer, dst: Reg, imm: i32, is64: bool) !void {
        try self.aluRegImm32(6, dst, imm, is64);
    }
    pub fn cmpRegImm32(self: *CodeBuffer, dst: Reg, imm: i32, is64: bool) !void {
        try self.aluRegImm32(7, dst, imm, is64);
    }

    pub fn subMem32Imm8(self: *CodeBuffer, base: Reg, disp: i32, imm: i8) !void {
        try self.emitRex(false, false, false, base.isExt());
        try self.emitByte(0x83);
        try self.emitMemModRM(5, base, disp);
        try self.emitByte(@bitCast(imm));
    }

    /// Atomic `lock sub dword ptr [base + disp], imm8` for concurrent hotness counters.
    pub fn lockSubMem32Imm8(self: *CodeBuffer, base: Reg, disp: i32, imm: i8) !void {
        try self.emitByte(0xF0);
        try self.subMem32Imm8(base, disp, imm);
    }

    /// Unsigned 32-bit `cmp dword ptr [base + disp], imm32` (never sign-extends imm8).
    pub fn cmpMem32Imm32(self: *CodeBuffer, base: Reg, disp: i32, imm: u32) !void {
        try self.emitRex(false, false, false, base.isExt());
        try self.emitByte(0x81);
        try self.emitMemModRM(7, base, disp);
        try self.emitU32(imm);
    }

    pub fn cmpMem32Imm8(self: *CodeBuffer, base: Reg, disp: i32, imm: i8) !void {
        try self.emitRex(false, false, false, base.isExt());
        try self.emitByte(0x83);
        try self.emitMemModRM(7, base, disp);
        try self.emitByte(@bitCast(imm));
    }

    pub fn imulRegReg(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.emitRex(is64, dst.isExt(), false, src.isExt());
        try self.emitSlice(&.{ 0x0F, 0xAF });
        try self.emitByte(modrm(3, dst.low3(), src.low3()));
    }

    pub fn imulRegImm32(self: *CodeBuffer, dst: Reg, src: Reg, imm: i32, is64: bool) !void {
        try self.emitRex(is64, dst.isExt(), false, src.isExt());
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x6B);
            try self.emitByte(modrm(3, dst.low3(), src.low3()));
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x69);
            try self.emitByte(modrm(3, dst.low3(), src.low3()));
            try self.emitI32(imm);
        }
    }

    pub fn shiftRegCl(self: *CodeBuffer, digit: u3, dst: Reg, is64: bool) !void {
        try self.emitRex(is64, false, false, dst.isExt());
        try self.emitByte(0xD3);
        try self.emitByte(modrm(3, digit, dst.low3()));
    }

    pub fn shiftRegImm8(self: *CodeBuffer, digit: u3, dst: Reg, imm: u8, is64: bool) !void {
        if (imm == 0) return;
        try self.emitRex(is64, false, false, dst.isExt());
        if (imm == 1) {
            try self.emitByte(0xD1);
            try self.emitByte(modrm(3, digit, dst.low3()));
        } else {
            try self.emitByte(0xC1);
            try self.emitByte(modrm(3, digit, dst.low3()));
            try self.emitByte(imm);
        }
    }

    pub fn lzcnt(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.emitByte(0xF3);
        try self.emitRex(is64, dst.isExt(), false, src.isExt());
        try self.emitSlice(&.{ 0x0F, 0xBD });
        try self.emitByte(modrm(3, dst.low3(), src.low3()));
    }

    pub fn tzcnt(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.emitByte(0xF3);
        try self.emitRex(is64, dst.isExt(), false, src.isExt());
        try self.emitSlice(&.{ 0x0F, 0xBC });
        try self.emitByte(modrm(3, dst.low3(), src.low3()));
    }

    pub fn popcnt(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.emitByte(0xF3);
        try self.emitRex(is64, dst.isExt(), false, src.isExt());
        try self.emitSlice(&.{ 0x0F, 0xB8 });
        try self.emitByte(modrm(3, dst.low3(), src.low3()));
    }

    pub fn setcc(self: *CodeBuffer, cc: Cc, dst: Reg) !void {
        if (dst.isExt() or dst.low3() >= 4) {
            try self.emitRexForce(false, false, false, dst.isExt());
        }
        try self.emitSlice(&.{ 0x0F, 0x90 | @as(u8, @backingInt(cc)) });
        try self.emitByte(modrm(3, 0, dst.low3()));
    }

    pub fn movzxByte(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst.isExt() or src.isExt() or src.low3() >= 4) {
            try self.emitRexForce(false, dst.isExt(), false, src.isExt());
        }
        try self.emitSlice(&.{ 0x0F, 0xB6 });
        try self.emitByte(modrm(3, dst.low3(), src.low3()));
    }

    pub fn movsxByte(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        if (is64 or dst.isExt() or src.isExt() or src.low3() >= 4) {
            try self.emitRexForce(is64, dst.isExt(), false, src.isExt());
        }
        try self.emitSlice(&.{ 0x0F, 0xBE });
        try self.emitByte(modrm(3, dst.low3(), src.low3()));
    }

    pub fn movsxWord(self: *CodeBuffer, dst: Reg, src: Reg, is64: bool) !void {
        try self.emitRex(is64, dst.isExt(), false, src.isExt());
        try self.emitSlice(&.{ 0x0F, 0xBF });
        try self.emitByte(modrm(3, dst.low3(), src.low3()));
    }

    pub fn movsxd(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.emitRex(true, dst.isExt(), false, src.isExt());
        try self.emitByte(0x63);
        try self.emitByte(modrm(3, dst.low3(), src.low3()));
    }

    pub fn cmovcc(self: *CodeBuffer, cc: Cc, dst: Reg, src: Reg, is64: bool) !void {
        try self.emitRex(is64, dst.isExt(), false, src.isExt());
        try self.emitSlice(&.{ 0x0F, 0x40 | @as(u8, @backingInt(cc)) });
        try self.emitByte(modrm(3, dst.low3(), src.low3()));
    }

    // ── Branches & Calls ────────────────────────────────────────────────

    pub fn jmpRel32(self: *CodeBuffer) !usize {
        try self.emitByte(0xE9);
        const off = self.len();
        try self.emitI32(0);
        return off;
    }

    pub fn jccRel32(self: *CodeBuffer, cc: Cc) !usize {
        try self.emitSlice(&.{ 0x0F, 0x80 | @as(u8, @backingInt(cc)) });
        const off = self.len();
        try self.emitI32(0);
        return off;
    }

    pub fn callRel32(self: *CodeBuffer) !usize {
        try self.emitByte(0xE8);
        const off = self.len();
        try self.emitI32(0);
        return off;
    }

    pub fn callReg(self: *CodeBuffer, reg: Reg) !void {
        if (reg.isExt()) try self.emitByte(0x41);
        try self.emitByte(0xFF);
        try self.emitByte(modrm(3, 2, reg.low3()));
    }

    pub fn jmpReg(self: *CodeBuffer, reg: Reg) !void {
        if (reg.isExt()) try self.emitByte(0x41);
        try self.emitByte(0xFF);
        try self.emitByte(modrm(3, 4, reg.low3()));
    }

    // ── SSE2 / SSE4.1 Scalar Floating-Point (xmm0 / xmm1) ───────────────

    pub fn movdToXmm(self: *CodeBuffer, xmm: u3, src: Reg) !void {
        try self.emitByte(0x66);
        try self.emitRex(false, false, false, src.isExt());
        try self.emitSlice(&.{ 0x0F, 0x6E });
        try self.emitByte(modrm(3, xmm, src.low3()));
    }

    pub fn movqToXmm(self: *CodeBuffer, xmm: u3, src: Reg) !void {
        try self.emitByte(0x66);
        try self.emitRex(true, false, false, src.isExt());
        try self.emitSlice(&.{ 0x0F, 0x6E });
        try self.emitByte(modrm(3, xmm, src.low3()));
    }

    pub fn movdFromXmm(self: *CodeBuffer, dst: Reg, xmm: u3) !void {
        try self.emitByte(0x66);
        try self.emitRex(false, false, false, dst.isExt());
        try self.emitSlice(&.{ 0x0F, 0x7E });
        try self.emitByte(modrm(3, xmm, dst.low3()));
    }

    pub fn movqFromXmm(self: *CodeBuffer, dst: Reg, xmm: u3) !void {
        try self.emitByte(0x66);
        try self.emitRex(true, false, false, dst.isExt());
        try self.emitSlice(&.{ 0x0F, 0x7E });
        try self.emitByte(modrm(3, xmm, dst.low3()));
    }

    pub fn sseBin(self: *CodeBuffer, op: u8, is_f32: bool, dst_xmm: u3, src_xmm: u3) !void {
        try self.emitSlice(&.{ if (is_f32) @as(u8, 0xF3) else 0xF2, 0x0F, op, modrm(3, dst_xmm, src_xmm) });
    }

    pub fn ucomi(self: *CodeBuffer, is_f32: bool, a_xmm: u3, b_xmm: u3) !void {
        if (!is_f32) try self.emitByte(0x66);
        try self.emitSlice(&.{ 0x0F, 0x2E, modrm(3, a_xmm, b_xmm) });
    }

    pub fn roundScalar(self: *CodeBuffer, is_f32: bool, mode: u8) !void {
        try self.emitSlice(&.{ 0x66, 0x0F, 0x3A, if (is_f32) @as(u8, 0x0A) else 0x0B, 0xC0, mode });
    }

    pub fn cvttToInt(self: *CodeBuffer, dst: Reg, src_xmm: u3, is_f32: bool, dst_is64: bool) !void {
        try self.emitByte(if (is_f32) 0xF3 else 0xF2);
        try self.emitRex(dst_is64, dst.isExt(), false, false);
        try self.emitSlice(&.{ 0x0F, 0x2C, modrm(3, dst.low3(), src_xmm) });
    }

    pub fn cvtIntToFloat(self: *CodeBuffer, dst_xmm: u3, src: Reg, dst_is_f32: bool, src_is64: bool) !void {
        try self.emitByte(if (dst_is_f32) 0xF3 else 0xF2);
        try self.emitRex(src_is64, false, false, src.isExt());
        try self.emitSlice(&.{ 0x0F, 0x2A, modrm(3, dst_xmm, src.low3()) });
    }

    pub fn cvtFloatWidth(self: *CodeBuffer, dst_is_f32: bool) !void {
        // dst_is_f32 => cvtsd2ss xmm0, xmm0 (F2 0F 5A C0)
        // !dst_is_f32 => cvtss2sd xmm0, xmm0 (F3 0F 5A C0)
        try self.emitSlice(&.{ if (dst_is_f32) @as(u8, 0xF2) else 0xF3, 0x0F, 0x5A, 0xC0 });
    }
};
