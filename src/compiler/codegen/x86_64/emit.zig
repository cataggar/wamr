//! x86-64 Machine Code Emitter
//!
//! Translates compiler IR into x86-64 machine code.
//! Uses a simple linear-scan register allocator and direct
//! byte emission into a growable code buffer.

const std = @import("std");

/// x86-64 general-purpose registers.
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

    /// Returns the low 3 bits of the register encoding.
    pub fn low3(self: Reg) u3 {
        return @truncate(@backingInt(self));
    }

    /// Returns true if the register requires a REX prefix (r8–r15).
    pub fn isExtended(self: Reg) bool {
        return @backingInt(self) >= 8;
    }
};

pub const FrameAccessKind = enum {
    load,
    store,
};

/// Raw machine-level frame access captured by the x86 emitter. Semantics are
/// assigned later by the compiler, which knows the frame layout, allocation,
/// and owning IR instruction. Offsets are function-relative byte ranges.
pub const FrameAccess = struct {
    native_start: u32,
    native_end: u32,
    kind: FrameAccessKind,
    base: Reg,
    displacement: i32,
    width: u8,
    /// The operand in the instruction, if it is another form of this address.
    encoded: ?StackOperand = null,
};

pub const StackOperand = struct { base: Reg, disp: i32 };

pub const FrameTrace = struct {
    accesses: std.ArrayList(FrameAccess) = .empty,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) FrameTrace {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *FrameTrace) void {
        self.accesses.deinit(self.allocator);
    }

    fn record(
        self: *FrameTrace,
        native_start: usize,
        native_end: usize,
        kind: FrameAccessKind,
        base: Reg,
        displacement: i32,
        width: u8,
        encoded: ?StackOperand,
    ) !void {
        if (base != .rbp and base != .rsp) return;
        try self.accesses.append(self.allocator, .{
            .native_start = @intCast(native_start),
            .native_end = @intCast(native_end),
            .kind = kind,
            .base = base,
            .displacement = displacement,
            .width = width,
            .encoded = encoded,
        });
    }
};

/// Machine code buffer with x86-64 instruction encoding helpers.
pub const CodeBuffer = struct {
    bytes: std.ArrayList(u8),
    allocator: std.mem.Allocator,
    frame_trace: ?*FrameTrace = null,
    /// How far `rsp` is below `rbp` in the body of the function. When set,
    /// operands based on `rbp` that lie within `near_rsp` bytes above `rsp` are
    /// encoded relative to `rsp`: AMD Zen 3 hands a value stored there to a load
    /// from the same place at once, without the latency of going through memory.
    /// It goes by the displacement, so a slot must always have the same one;
    /// while `rsp` is lowered for a call, its `rbp` form is used.
    frame_depth: ?i32 = null,
    /// How far `rsp` is below that at the end of `bytes`. This follows the order
    /// of emission, so code must not branch while it has `rsp` lowered.
    lowered: i32 = 0,

    /// What the prologue subtracted from `rsp`, for `leaveFrame`.
    frame_size: ?u32 = null,

    /// Zen 3 tells displacements apart modulo 1024 only. A load that got the
    /// value of the wrong slot is repeated, at several times the usual cost.
    const near_rsp = 1024;

    pub fn init(allocator: std.mem.Allocator) CodeBuffer {
        return .{ .bytes = .empty, .allocator = allocator };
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

    /// Truncate the buffer to `new_len`. Used by block-level peepholes
    /// (e.g. dropping a trailing fall-through jmp). Must not be called
    /// with a length greater than current len.
    pub fn truncate(self: *CodeBuffer, new_len: usize) void {
        std.debug.assert(new_len <= self.bytes.items.len);
        if (self.frame_trace) |trace| {
            while (trace.accesses.items.len > 0) {
                const last = trace.accesses.items[trace.accesses.items.len - 1];
                if (last.native_start < new_len) {
                    std.debug.assert(last.native_end <= new_len);
                    break;
                }
                _ = trace.accesses.pop();
            }
        }
        self.bytes.shrinkRetainingCapacity(new_len);
    }

    pub fn recordFrameAccess(
        self: *CodeBuffer,
        native_start: usize,
        kind: FrameAccessKind,
        base: Reg,
        displacement: i32,
        width: u8,
    ) !void {
        if (self.frame_trace) |trace| {
            const operand = self.stackOperand(base, displacement);
            const encoded = if (operand.base == base) null else operand;
            try trace.record(native_start, self.len(), kind, base, displacement, width, encoded);
        }
    }

    // ── Raw byte emission ─────────────────────────────────────────────

    pub fn emitByte(self: *CodeBuffer, byte: u8) !void {
        try self.bytes.append(self.allocator, byte);
    }

    pub fn emitSlice(self: *CodeBuffer, data: []const u8) !void {
        try self.bytes.appendSlice(self.allocator, data);
    }

    pub fn emitU32(self: *CodeBuffer, val: u32) !void {
        const b: [4]u8 = @bitCast(val);
        try self.emitSlice(&b);
    }

    pub fn emitI32(self: *CodeBuffer, val: i32) !void {
        const b: [4]u8 = @bitCast(val);
        try self.emitSlice(&b);
    }

    pub fn emitU64(self: *CodeBuffer, val: u64) !void {
        const b: [8]u8 = @bitCast(val);
        try self.emitSlice(&b);
    }

    // ── REX prefix ────────────────────────────────────────────────────

    /// Emit a REX prefix. `w` sets REX.W (64-bit operand size).
    /// `r` and `b` supply the extension bits from the register operands.
    fn rex(self: *CodeBuffer, w: bool, r: Reg, b: Reg) !void {
        const val: u8 = 0x40 |
            (@as(u8, if (w) 1 else 0) << 3) |
            (@as(u8, @backingInt(r) >> 3) << 2) |
            (@as(u8, @backingInt(b) >> 3));
        if (val != 0x40) try self.emitByte(val);
    }

    /// Emit REX.W prefix (64-bit operand size).
    pub fn rexW(self: *CodeBuffer, r: Reg, b: Reg) !void {
        try self.rex(true, r, b);
    }

    // ── ModR/M byte ───────────────────────────────────────────────────

    pub fn modrm(self: *CodeBuffer, mod: u2, reg_op: u3, rm: u3) !void {
        try self.emitByte(@as(u8, mod) << 6 | @as(u8, reg_op) << 3 | rm);
    }

    // ── Common x86-64 instructions ────────────────────────────────────

    /// MOV reg, imm32 (sign-extended to 64-bit via REX.W + C7 /0).
    pub fn movRegImm32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        try self.rexW(.rax, dst);
        try self.emitByte(0xC7);
        try self.modrm(0b11, 0, dst.low3());
        try self.emitI32(imm);
    }

    /// MOV reg32, imm32 (zero-extended to 64-bit via [REX.B] B8+rd id).
    pub fn movRegImm32_32(self: *CodeBuffer, dst: Reg, imm: u32) !void {
        try self.rex(false, .rax, dst);
        try self.emitByte(0xB8 | @as(u8, dst.low3()));
        try self.emitU32(imm);
    }

    /// MOV reg, imm64 (REX.W + B8+rd io).
    pub fn movRegImm64(self: *CodeBuffer, dst: Reg, imm: u64) !void {
        try self.rex(true, .rax, dst);
        try self.emitByte(0xB8 | @as(u8, dst.low3()));
        try self.emitU64(imm);
    }

    /// MOV dst, src (64-bit register-to-register).
    pub fn movRegReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst == .rsp) self.frame_depth = null;
        // Post-allocation peephole (B3): a self-move is a semantic no-op —
        // the 64-bit mov doesn't even clear upper bits (that's the 32-bit
        // form). Skip emission so allocator-introduced identity moves
        // vanish.
        if (dst == src) return;
        try self.rexW(src, dst);
        try self.emitByte(0x89);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// ADD dst, src (64-bit).
    pub fn addRegReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(src, dst);
        try self.emitByte(0x01);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// SUB dst, src (64-bit).
    pub fn subRegReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(src, dst);
        try self.emitByte(0x29);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// IMUL dst, src (64-bit, two-operand form: dst = dst * src).
    pub fn imulRegReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xAF);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// AND dst, src (64-bit).
    pub fn andRegReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(src, dst);
        try self.emitByte(0x21);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// OR dst, src (64-bit).
    pub fn orRegReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(src, dst);
        try self.emitByte(0x09);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// XOR dst, src (64-bit).
    pub fn xorRegReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(src, dst);
        try self.emitByte(0x31);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// CMP dst, src (64-bit).
    pub fn cmpRegReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(src, dst);
        try self.emitByte(0x39);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// CMP r32, r32 (32-bit compare, sets flags for i32 signed semantics).
    pub fn cmpRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, src, dst);
        try self.emitByte(0x39);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// ADD r32, r32 (32-bit). Result is the low-32 sum, zero-extended to 64
    /// — matching Wasm `i32.add` wrap semantics, so no separate zero-extend
    /// is needed (#393 zero-extension elimination).
    pub fn addRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, src, dst);
        try self.emitByte(0x01);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// SUB r32, r32 (32-bit; low-32 result zero-extended).
    pub fn subRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, src, dst);
        try self.emitByte(0x29);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// IMUL r32, r32 (32-bit two-operand; low-32 result zero-extended).
    pub fn imulRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xAF);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// AND r32, r32 (32-bit; low-32 result zero-extended).
    pub fn andRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, src, dst);
        try self.emitByte(0x21);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// OR r32, r32 (32-bit; low-32 result zero-extended).
    pub fn orRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, src, dst);
        try self.emitByte(0x09);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// XOR r32, r32 (32-bit; low-32 result zero-extended).
    pub fn xorRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, src, dst);
        try self.emitByte(0x31);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// INC r32 (FF /0 without REX.W; implicitly zero-extends to 64 bits).
    pub fn incReg32(self: *CodeBuffer, dst: Reg) !void {
        if (dst.isExtended()) try self.rex(false, .rax, dst);
        try self.emitByte(0xFF);
        try self.modrm(0b11, 0, dst.low3());
    }

    /// DEC r32 (FF /1 without REX.W; implicitly zero-extends to 64 bits).
    pub fn decReg32(self: *CodeBuffer, dst: Reg) !void {
        if (dst.isExtended()) try self.rex(false, .rax, dst);
        try self.emitByte(0xFF);
        try self.modrm(0b11, 1, dst.low3());
    }

    /// ADD r32, imm32 (83 /0 ib or 81 /0 id without REX.W; implicitly zero-extends to 64 bits).
    pub fn addRegImm32_32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        if (imm == 0) {
            try self.movRegReg32(dst, dst);
            return;
        }
        if (dst.isExtended()) try self.rex(false, .rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 0, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 0, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// SUB r32, imm32 (83 /5 ib or 81 /5 id without REX.W; implicitly zero-extends to 64 bits).
    pub fn subRegImm32_32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        if (imm == 0) {
            try self.movRegReg32(dst, dst);
            return;
        }
        if (dst.isExtended()) try self.rex(false, .rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 5, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 5, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// AND r32, imm32 (83 /4 ib or 81 /4 id without REX.W; implicitly zero-extends to 64 bits).
    pub fn andRegImm32_32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        if (dst.isExtended()) try self.rex(false, .rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 4, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 4, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// OR r32, imm32 (83 /1 ib or 81 /1 id without REX.W; implicitly zero-extends to 64 bits).
    pub fn orRegImm32_32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        if (dst.isExtended()) try self.rex(false, .rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 1, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 1, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// XOR r32, imm32 (83 /6 ib or 81 /6 id without REX.W; implicitly zero-extends to 64 bits).
    pub fn xorRegImm32_32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        if (dst.isExtended()) try self.rex(false, .rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 6, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 6, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// IMUL r64, r/m64, imm32 (REX.W + 6B /r ib or 69 /r id).
    pub fn imulRegImm32(self: *CodeBuffer, dst: Reg, src: Reg, imm: i32) !void {
        try self.rexW(dst, src);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x6B);
            try self.modrm(0b11, dst.low3(), src.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x69);
            try self.modrm(0b11, dst.low3(), src.low3());
            try self.emitI32(imm);
        }
    }

    /// IMUL r32, r/m32, imm32 (6B /r ib or 69 /r id without REX.W; implicitly zero-extends to 64 bits).
    pub fn imulRegImm32_32(self: *CodeBuffer, dst: Reg, src: Reg, imm: i32) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, dst, src);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x6B);
            try self.modrm(0b11, dst.low3(), src.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x69);
            try self.modrm(0b11, dst.low3(), src.low3());
            try self.emitI32(imm);
        }
    }

    /// PUSH reg (uses REX prefix only for r8–r15).
    pub fn pushReg(self: *CodeBuffer, reg: Reg) !void {
        const native_start = self.len();
        if (reg.isExtended()) try self.emitByte(0x41);
        try self.emitByte(0x50 | @as(u8, reg.low3()));
        self.lowered += 8;
        try self.recordFrameAccess(native_start, .store, .rsp, -8, 8);
    }

    /// POP reg (uses REX prefix only for r8–r15).
    pub fn popReg(self: *CodeBuffer, reg: Reg) !void {
        const native_start = self.len();
        if (reg.isExtended()) try self.emitByte(0x41);
        try self.emitByte(0x58 | @as(u8, reg.low3()));
        self.lowered -= 8;
        try self.recordFrameAccess(native_start, .load, .rsp, 0, 8);
    }

    /// RET (near return).
    pub fn ret(self: *CodeBuffer) !void {
        try self.emitByte(0xC3);
    }

    /// NOP (single-byte).
    pub fn nop(self: *CodeBuffer) !void {
        try self.emitByte(0x90);
    }

    /// INT3 (software breakpoint).
    pub fn int3(self: *CodeBuffer) !void {
        try self.emitByte(0xCC);
    }

    /// CALL rel32 — emits a 5-byte near call with a 32-bit relative offset.
    pub fn callRel32(self: *CodeBuffer, rel: i32) !void {
        try self.emitByte(0xE8);
        try self.emitI32(rel);
    }

    /// CALL reg — emits an indirect call through a register.
    pub fn callReg(self: *CodeBuffer, reg: Reg) !void {
        if (reg.isExtended()) try self.emitByte(0x41); // REX.B
        try self.emitByte(0xFF);
        try self.modrm(0b11, 2, reg.low3());
    }

    /// JMP reg — emits an indirect jump through a register (FF /4).
    pub fn jmpReg(self: *CodeBuffer, reg: Reg) !void {
        if (reg.isExtended()) try self.emitByte(0x41); // REX.B
        try self.emitByte(0xFF);
        try self.modrm(0b11, 4, reg.low3());
    }

    /// JMP rel32 — emits a 5-byte near jump with a 32-bit relative offset.
    pub fn jmpRel32(self: *CodeBuffer, rel: i32) !void {
        try self.emitByte(0xE9);
        try self.emitI32(rel);
    }

    /// JMP rel8 — emits a 2-byte short jump with an 8-bit relative offset.
    pub fn jmpRel8(self: *CodeBuffer, rel: i8) !void {
        try self.emitByte(0xEB);
        try self.emitByte(@bitCast(rel));
    }

    // ── Conditional jumps (Jcc rel32) ─────────────────────────────────

    /// JE/JZ rel32.
    pub fn je(self: *CodeBuffer, rel: i32) !void {
        try self.emitByte(0x0F);
        try self.emitByte(0x84);
        try self.emitI32(rel);
    }

    /// JNE/JNZ rel32.
    pub fn jne(self: *CodeBuffer, rel: i32) !void {
        try self.emitByte(0x0F);
        try self.emitByte(0x85);
        try self.emitI32(rel);
    }

    /// JL rel32 (signed less than).
    pub fn jl(self: *CodeBuffer, rel: i32) !void {
        try self.emitByte(0x0F);
        try self.emitByte(0x8C);
        try self.emitI32(rel);
    }

    /// JGE rel32 (signed greater or equal).
    pub fn jge(self: *CodeBuffer, rel: i32) !void {
        try self.emitByte(0x0F);
        try self.emitByte(0x8D);
        try self.emitI32(rel);
    }

    /// JBE rel32 (unsigned below or equal).
    pub fn jbe(self: *CodeBuffer, rel: i32) !void {
        try self.emitByte(0x0F);
        try self.emitByte(0x86);
        try self.emitI32(rel);
    }

    // ── Memory access ─────────────────────────────────────────────────

    /// MOV reg, [base + disp] (64-bit load from memory).
    pub fn movRegMem(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32) !void {
        const native_start = self.len();
        try self.rexW(dst, base);
        try self.emitByte(0x8B);
        try self.emitMemOperand(dst.low3(), base, disp);
        try self.recordFrameAccess(native_start, .load, base, disp, 8);
    }

    /// CMP dword ptr [base + disp], imm8 (sign-extended). Sets flags
    /// without touching any register — used by the #616 loop-header
    /// group-cancel poll, which must not disturb the allocator's state.
    pub fn cmpMem32Imm8(self: *CodeBuffer, base: Reg, disp: i32, imm: i8) !void {
        if (@backingInt(base) >= 8) try self.emitByte(0x41);
        try self.emitByte(0x83);
        try self.emitMemOperand(7, base, disp);
        try self.emitByte(@bitCast(imm));
    }

    /// MOV reg, [base + disp] (32-bit load; zero-extends to 64). For i32
    /// values the low 32 bits are the value, so this both loads and
    /// zero-extends — no separate `mov eXX,eXX` needed (#393).
    pub fn movRegMem32(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32) !void {
        const native_start = self.len();
        try self.rex(false, dst, base);
        try self.emitByte(0x8B);
        try self.emitMemOperand(dst.low3(), base, disp);
        try self.recordFrameAccess(native_start, .load, base, disp, 4);
    }

    /// MOV [base + disp], reg (64-bit store to memory).
    pub fn movMemReg(self: *CodeBuffer, base: Reg, disp: i32, src: Reg) !void {
        const native_start = self.len();
        try self.rexW(src, base);
        try self.emitByte(0x89);
        try self.emitMemOperand(src.low3(), base, disp);
        try self.recordFrameAccess(native_start, .store, base, disp, 8);
    }

    // ── SETcc / MOVZX / TEST / CQO / DIV / CMOV ──────────────────────

    /// SETcc r/m8 — set byte based on condition code.
    /// Byte-register access requires a REX prefix for SPL/BPL/SIL/DIL
    /// (encodings 4–7) to distinguish them from AH/CH/DH/BH. We force
    /// the REX emission in that case even when no extension bits are set.
    pub fn setcc(self: *CodeBuffer, cc: u4, dst: Reg) !void {
        const idx = @backingInt(dst);
        if (idx >= 4 and idx < 8) {
            try self.emitByte(0x40); // mandatory REX for SPL/BPL/SIL/DIL
        } else {
            try self.rex(false, .rax, dst);
        }
        try self.emitByte(0x0F);
        try self.emitByte(0x90 | @as(u8, cc));
        try self.modrm(0b11, 0, dst.low3());
    }

    /// MOVZX r64, r/m8 — zero-extend byte to 64-bit.
    pub fn movzxByte(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xB6);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// TEST reg, reg (64-bit).
    pub fn testRegReg(self: *CodeBuffer, a: Reg, b: Reg) !void {
        try self.rexW(b, a);
        try self.emitByte(0x85);
        try self.modrm(0b11, b.low3(), a.low3());
    }

    /// TEST reg, reg (32-bit). Emits REX only if either reg is extended.
    pub fn testRegReg32(self: *CodeBuffer, a: Reg, b: Reg) !void {
        if (a.isExtended() or b.isExtended()) {
            var rex_byte: u8 = 0x40;
            if (b.isExtended()) rex_byte |= 0x04; // REX.R
            if (a.isExtended()) rex_byte |= 0x01; // REX.B
            try self.emitByte(rex_byte);
        }
        try self.emitByte(0x85);
        try self.modrm(0b11, b.low3(), a.low3());
    }

    /// TEST reg64, imm32.
    pub fn testRegImm32(self: *CodeBuffer, reg: Reg, imm: i32) !void {
        try self.rexW(.rax, reg);
        try self.emitByte(0xF7);
        try self.modrm(0b11, 0, reg.low3());
        try self.emitI32(imm);
    }

    /// TEST reg32, imm32 (F7 /0 id without REX.W).
    pub fn testRegImm32_32(self: *CodeBuffer, reg: Reg, imm: u32) !void {
        if (reg.isExtended()) try self.rex(false, .rax, reg);
        try self.emitByte(0xF7);
        try self.modrm(0b11, 0, reg.low3());
        try self.emitI32(@bitCast(imm));
    }

    /// CQO — sign-extend RAX into RDX:RAX (REX.W + 99).
    pub fn cqo(self: *CodeBuffer) !void {
        try self.emitByte(0x48); // REX.W
        try self.emitByte(0x99);
    }

    /// CDQ — sign-extend EAX into EDX:EAX (0x99, no REX.W).
    pub fn cdq(self: *CodeBuffer) !void {
        try self.emitByte(0x99);
    }

    /// IDIV r/m64 — signed divide RDX:RAX by reg.
    pub fn idivReg(self: *CodeBuffer, src: Reg) !void {
        try self.rexW(.rax, src);
        try self.emitByte(0xF7);
        try self.modrm(0b11, 7, src.low3());
    }

    /// IDIV r/m32 — signed divide EDX:EAX by reg32.
    pub fn idivReg32(self: *CodeBuffer, src: Reg) !void {
        if (src.isExtended()) try self.emitByte(0x41); // REX.B for r8-r15
        try self.emitByte(0xF7);
        try self.modrm(0b11, 7, src.low3());
    }

    /// ADC / SBB dst, src (64-bit): add the carry flag, or subtract it.
    pub fn adcSbbRegReg(self: *CodeBuffer, dst: Reg, src: Reg, subtract: bool) !void {
        try self.rexW(src, dst);
        try self.emitByte(if (subtract) 0x19 else 0x11);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// MUL / IMUL r/m64 — RDX:RAX = RAX * reg, unsigned or signed.
    pub fn mulWideReg(self: *CodeBuffer, src: Reg, signed: bool) !void {
        try self.rexW(.rax, src);
        try self.emitByte(0xF7);
        try self.modrm(0b11, if (signed) 5 else 4, src.low3());
    }

    /// DIV r/m64 — unsigned divide RDX:RAX by reg.
    pub fn divReg(self: *CodeBuffer, src: Reg) !void {
        try self.rexW(.rax, src);
        try self.emitByte(0xF7);
        try self.modrm(0b11, 6, src.low3());
    }

    /// DIV r/m32 — unsigned divide EDX:EAX by reg32.
    pub fn divReg32(self: *CodeBuffer, src: Reg) !void {
        if (src.isExtended()) try self.emitByte(0x41); // REX.B for r8-r15
        try self.emitByte(0xF7);
        try self.modrm(0b11, 6, src.low3());
    }

    /// CMOVNZ dst, src (64-bit conditional move if not zero).
    pub fn cmovnz(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0x45);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// CMOVcc dst, src (64-bit conditional move on condition code `cc`).
    pub fn cmovcc(self: *CodeBuffer, cc: u4, dst: Reg, src: Reg) !void {
        try self.rexW(dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(@as(u8, 0x40) | @as(u8, cc));
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// CMOVcc r32, r/m32 (32-bit conditional move on `cc`; unconditionally zero-extends `dst` to 64 bits).
    pub fn cmovcc32(self: *CodeBuffer, cc: u4, dst: Reg, src: Reg) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(@as(u8, 0x40) | @as(u8, cc));
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// LZCNT dst, src — count leading zeros (BMI1).
    pub fn lzcnt(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.emitByte(0xF3); // mandatory prefix
        try self.rexW(dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xBD);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// TZCNT dst, src — count trailing zeros (BMI1).
    pub fn tzcnt(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.emitByte(0xF3); // mandatory prefix
        try self.rexW(dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xBC);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// POPCNT dst, src — population count.
    pub fn popcntReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.emitByte(0xF3); // mandatory prefix
        try self.rexW(dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xB8);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// LZCNT r32, r/m32 — 32-bit leading zero count (no REX.W).
    pub fn lzcnt32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.emitByte(0xF3);
        if (dst.isExtended() or src.isExtended()) try self.rex(false, dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xBD);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// TZCNT r32, r/m32 — 32-bit trailing zero count (no REX.W).
    pub fn tzcnt32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.emitByte(0xF3);
        if (dst.isExtended() or src.isExtended()) try self.rex(false, dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xBC);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// POPCNT r32, r/m32 — 32-bit population count (no REX.W).
    pub fn popcnt32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.emitByte(0xF3);
        if (dst.isExtended() or src.isExtended()) try self.rex(false, dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xB8);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// MOV r32, r/m32 — 32-bit reg-reg move. Implicitly zero-extends to 64.
    pub fn movRegReg32(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        if (dst.isExtended() or src.isExtended()) try self.rex(false, src, dst);
        try self.emitByte(0x89);
        try self.modrm(0b11, src.low3(), dst.low3());
    }

    /// MOVSXD r64, r/m32 — sign-extend 32→64.
    pub fn movsxd(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(dst, src);
        try self.emitByte(0x63);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// MOVSX r64, r/m8 — sign-extend 8→64.
    pub fn movsxByteToReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xBE);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// MOVSX r64, r/m16 — sign-extend 16→64.
    pub fn movsxWordToReg(self: *CodeBuffer, dst: Reg, src: Reg) !void {
        try self.rexW(dst, src);
        try self.emitByte(0x0F);
        try self.emitByte(0xBF);
        try self.modrm(0b11, dst.low3(), src.low3());
    }

    /// LEA dst, [base + index] — 3-operand 64-bit add without touching flags.
    /// Used for non-destructive `dst = base + index` when dst != base, saving
    /// a `mov dst, base` compared to the mov+add sequence.
    /// Precondition: index must not be RSP (SIB encodes rsp as "no index").
    pub fn leaRegBaseIndex64(self: *CodeBuffer, dst: Reg, base: Reg, index: Reg) !void {
        try self.leaRegBaseIndexScaleDisp64(dst, base, index, 0, 0);
    }

    /// LEA r32, [base + index] (32-bit operand size). The address is computed
    /// in 64 bits but the result is truncated to 32 and zero-extended — and
    /// since add-mod-2^32 depends only on the low 32 bits of each operand,
    /// this is exactly Wasm `i32.add` (#393), with no separate zero-extend.
    pub fn leaRegBaseIndex32(self: *CodeBuffer, dst: Reg, base: Reg, index: Reg) !void {
        try self.leaRegBaseIndexScaleDisp32(dst, base, index, 0, 0);
    }

    /// LEA dst, [base + index*scale + disp] — 64-bit compound address
    /// computation folded into a single flag-free instruction (#543).
    /// `scale_log2` is the SIB scale exponent (0/1/2/3 → scale 1/2/4/8);
    /// `disp` is a signed 32-bit displacement. Precondition: index != RSP.
    pub fn leaRegBaseIndexScaleDisp64(self: *CodeBuffer, dst: Reg, base: Reg, index: Reg, scale_log2: u2, disp: i32) !void {
        std.debug.assert(index != .rsp);
        const rex_byte: u8 = 0x48 |
            (@as(u8, @backingInt(dst) >> 3) << 2) |
            (@as(u8, @backingInt(index) >> 3) << 1) |
            (@as(u8, @backingInt(base) >> 3));
        try self.emitByte(rex_byte);
        try self.emitSibLeaBody(dst, base, index, scale_log2, disp);
    }

    /// LEA r32, [base + index*scale + disp] (32-bit operand size). See the
    /// 64-bit variant; the 32-bit form truncates+zero-extends the address,
    /// which is exactly Wasm i32 wrapping arithmetic (#393/#543).
    pub fn leaRegBaseIndexScaleDisp32(self: *CodeBuffer, dst: Reg, base: Reg, index: Reg, scale_log2: u2, disp: i32) !void {
        std.debug.assert(index != .rsp);
        const rex_byte: u8 = 0x40 |
            (@as(u8, @backingInt(dst) >> 3) << 2) |
            (@as(u8, @backingInt(index) >> 3) << 1) |
            (@as(u8, @backingInt(base) >> 3));
        if (rex_byte != 0x40) try self.emitByte(rex_byte);
        try self.emitSibLeaBody(dst, base, index, scale_log2, disp);
    }

    /// Shared opcode + ModRM/SIB + displacement encoding for the scaled LEA
    /// forms. The caller has already emitted any REX prefix.
    fn emitSibLeaBody(self: *CodeBuffer, dst: Reg, base: Reg, index: Reg, scale_log2: u2, disp: i32) !void {
        try self.emitByte(0x8D); // LEA
        // base.low3 == 5 (rbp/r13) cannot use mod=00 (that encodes a
        // disp32-only form with no base), so force at least a disp8=0.
        const base_is_bp = base.low3() == 5;
        const mod: u2 = if (disp == 0 and !base_is_bp)
            0b00
        else if (disp >= -128 and disp <= 127)
            0b01
        else
            0b10;
        try self.modrm(mod, dst.low3(), 0b100); // rm=100 → SIB follows
        const sib: u8 = (@as(u8, scale_log2) << 6) | (@as(u8, index.low3()) << 3) | @as(u8, base.low3());
        try self.emitByte(sib);
        switch (mod) {
            0b00 => {},
            0b01 => try self.emitByte(@bitCast(@as(i8, @intCast(disp)))),
            0b10 => try self.emitI32(disp),
            else => unreachable,
        }
    }

    /// ADD reg, imm32 (64-bit).
    /// ADD reg, imm (64-bit). Uses the imm8 form (opcode 0x83) when imm fits
    /// in a signed byte, saving 3 bytes vs the imm32 form (opcode 0x81).
    pub fn addRegImm32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        if (dst == .rsp) self.lowered -= imm;
        try self.rexW(.rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 0, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 0, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// SUB reg, imm (64-bit). Uses imm8 form when possible.
    pub fn subRegImm32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        if (dst == .rsp) self.lowered += imm;
        try self.rexW(.rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 5, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 5, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// INC reg (64-bit). REX.W FF /0. 1 byte shorter than ADD reg, 1.
    pub fn incReg(self: *CodeBuffer, dst: Reg) !void {
        try self.rexW(.rax, dst);
        try self.emitByte(0xFF);
        try self.modrm(0b11, 0, dst.low3());
    }

    /// DEC reg (64-bit). REX.W FF /1. 1 byte shorter than SUB reg, 1.
    pub fn decReg(self: *CodeBuffer, dst: Reg) !void {
        try self.rexW(.rax, dst);
        try self.emitByte(0xFF);
        try self.modrm(0b11, 1, dst.low3());
    }

    /// AND reg, imm (64-bit, sign-extended). Uses imm8 form when possible.
    pub fn andRegImm32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        try self.rexW(.rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 4, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 4, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// OR reg, imm (64-bit, sign-extended). Uses imm8 form when possible.
    pub fn orRegImm32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        try self.rexW(.rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 1, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 1, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// XOR reg, imm (64-bit, sign-extended). Uses imm8 form when possible.
    pub fn xorRegImm32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        try self.rexW(.rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 6, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 6, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// CMP reg, imm (64-bit, sign-extended). Uses imm8 form when possible.
    pub fn cmpRegImm32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        try self.rexW(.rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 7, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 7, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// CMP reg32, imm (32-bit, sign-extended). Uses imm8 form when possible.
    pub fn cmpReg32Imm32(self: *CodeBuffer, dst: Reg, imm: i32) !void {
        if (dst.isExtended()) try self.rex(false, .rax, dst);
        if (imm >= -128 and imm <= 127) {
            try self.emitByte(0x83);
            try self.modrm(0b11, 7, dst.low3());
            try self.emitByte(@bitCast(@as(i8, @intCast(imm))));
        } else {
            try self.emitByte(0x81);
            try self.modrm(0b11, 7, dst.low3());
            try self.emitI32(imm);
        }
    }

    /// Emit a shift/rotate with an immediate count: `SHL/SHR/SAR/ROL/ROR reg, imm8`.
    /// `digit` selects the operation via the ModR/M /r extension:
    /// 0=ROL, 1=ROR, 4=SHL, 5=SHR, 7=SAR. If `is64` is true, emits REX.W for
    /// 64-bit operand size; otherwise 32-bit (zero-extended to 64 as usual).
    /// The caller is responsible for masking `imm` to wasm-correct bits
    /// (& 0x1f for i32, & 0x3f for i64); this helper just encodes the byte.
    /// Uses the 1-byte form `D1 /digit` when `imm == 1` to save an immediate byte.
    pub fn shiftRegImm8(self: *CodeBuffer, dst: Reg, digit: u3, imm: u8, is64: bool) !void {
        if (is64) {
            try self.rexW(.rax, dst);
        } else if (dst.isExtended()) {
            try self.rex(false, .rax, dst);
        }
        if (imm == 1) {
            try self.emitByte(0xD1);
            try self.modrm(0b11, digit, dst.low3());
        } else {
            try self.emitByte(0xC1);
            try self.modrm(0b11, digit, dst.low3());
            try self.emitByte(imm);
        }
    }

    /// XOR r32, r32 — zero register without REX.W (2 bytes, zero idiom).
    pub fn xorReg32(self: *CodeBuffer, reg: Reg) !void {
        if (reg.isExtended()) try self.rex(false, reg, reg);
        try self.emitByte(0x31);
        try self.modrm(0b11, reg.low3(), reg.low3());
    }

    /// MOV r32, r32 — zero-extend a 32-bit value to 64 bits by clearing
    /// the upper 32 bits. On x86-64, writing to a 32-bit register
    /// implicitly zeroes bits 63:32.
    pub fn zeroExtend32(self: *CodeBuffer, reg: Reg) !void {
        if (reg.isExtended()) try self.rex(false, reg, reg);
        try self.emitByte(0x89);
        try self.modrm(0b11, reg.low3(), reg.low3());
    }

    /// MOV r32, [base + disp] — 32-bit load (no REX.W, zero-extends to 64).
    pub fn movRegMemNoRex(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32) !void {
        const native_start = self.len();
        if (dst.isExtended() or base.isExtended()) {
            try self.rex(false, dst, base);
        }
        try self.emitByte(0x8B);
        try self.emitMemOperand(dst.low3(), base, disp);
        try self.recordFrameAccess(native_start, .load, base, disp, 4);
    }

    /// MOV [base + disp], r32 — 32-bit store (no REX.W).
    pub fn movMemRegNoRex(self: *CodeBuffer, base: Reg, disp: i32, src: Reg) !void {
        const native_start = self.len();
        if (src.isExtended() or base.isExtended()) {
            try self.rex(false, src, base);
        }
        try self.emitByte(0x89);
        try self.emitMemOperand(src.low3(), base, disp);
        try self.recordFrameAccess(native_start, .store, base, disp, 4);
    }

    // ── Atomic / LOCK-prefix instructions ─────────────────────────────

    /// Emit the LOCK prefix byte (0xF0) for atomic memory operations.
    pub fn lockPrefix(self: *CodeBuffer) !void {
        try self.emitByte(0xF0);
    }

    /// MFENCE — full memory barrier (0F AE /6).
    pub fn mfence(self: *CodeBuffer) !void {
        try self.emitSlice(&.{ 0x0F, 0xAE, 0xF0 });
    }

    /// Emit prefix bytes for sized operations: operand-size override (0x66)
    /// for 16-bit, REX for extended registers, REX.W for 64-bit.
    fn emitSizedPrefix(self: *CodeBuffer, r: Reg, b: Reg, size: u8) !void {
        switch (size) {
            1 => {
                const need_byte_rex = (@backingInt(r) >= 4 and @backingInt(r) < 8);
                if (r.isExtended() or b.isExtended() or need_byte_rex) try self.rex(false, r, b);
            },
            4 => {
                if (r.isExtended() or b.isExtended()) try self.rex(false, r, b);
            },
            2 => {
                try self.emitByte(0x66);
                if (r.isExtended() or b.isExtended()) try self.rex(false, r, b);
            },
            8 => try self.rexW(r, b),
            else => unreachable,
        }
    }

    /// The operand to encode for `[base + disp]`, see `frame_depth`.
    pub fn stackOperand(self: *const CodeBuffer, base: Reg, disp: i32) StackOperand {
        const depth = self.frame_depth orelse return .{ .base = base, .disp = disp };
        const near = base == .rbp and self.lowered == 0 and disp >= -depth and disp + depth < near_rsp;
        return if (near) .{ .base = .rsp, .disp = disp + depth } else .{ .base = base, .disp = disp };
    }

    /// Emit ModR/M + optional SIB + shortest valid displacement (none / disp8 / disp32)
    /// for a [base + disp] memory operand.
    pub fn emitMemOperand(self: *CodeBuffer, reg_op: u3, frame_base: Reg, frame_disp: i32) !void {
        const encoded = self.stackOperand(frame_base, frame_disp);
        const base = encoded.base;
        const disp = encoded.disp;
        if (disp == 0 and base.low3() != 5) {
            try self.modrm(0b00, reg_op, base.low3());
            if (base.low3() == 4) try self.emitByte(0x24); // SIB for RSP/R12-based
        } else if (disp >= -128 and disp <= 127) {
            try self.modrm(0b01, reg_op, base.low3());
            if (base.low3() == 4) try self.emitByte(0x24); // SIB for RSP/R12-based
            try self.emitByte(@bitCast(@as(i8, @intCast(disp))));
        } else {
            try self.modrm(0b10, reg_op, base.low3());
            if (base.low3() == 4) try self.emitByte(0x24); // SIB for RSP/R12-based
            try self.emitI32(disp);
        }
    }

    /// Emit ModR/M + SIB + shortest valid displacement (none / disp8 / disp32)
    /// for a [base + index*(1<<scale_log2) + disp] memory operand.
    /// Precondition: index != .rsp (SIB index=100 without REX.X encodes "no index").
    pub fn emitMemSIBOperand(self: *CodeBuffer, reg_op: u3, base: Reg, index: Reg, scale_log2: u2, disp: i32) !void {
        std.debug.assert(index != .rsp);
        const mod: u2 = if (disp == 0 and base.low3() != 5)
            0b00
        else if (disp >= -128 and disp <= 127)
            0b01
        else
            0b10;
        try self.modrm(mod, reg_op, 0b100); // rm=100 → SIB follows
        const sib: u8 = (@as(u8, scale_log2) << 6) | (@as(u8, index.low3()) << 3) | @as(u8, base.low3());
        try self.emitByte(sib);
        switch (mod) {
            0b00 => {},
            0b01 => try self.emitByte(@bitCast(@as(i8, @intCast(disp)))),
            0b10 => try self.emitI32(disp),
            else => unreachable,
        }
    }

    /// Sized MOV load with SIB addressing: load `size` bytes from [base + index*(1<<scale_log2) + disp] into dst.
    /// Sub-word sizes (1, 2) are zero-extended via MOVZX.
    /// Size 4 uses 32-bit MOV (implicit zero-extend to 64-bit).
    /// Size 8 uses 64-bit MOV (REX.W).
    pub fn movRegMemSIBSized(self: *CodeBuffer, dst: Reg, base: Reg, index: Reg, scale_log2: u2, disp: i32, size: u8) !void {
        const rex_byte: u8 = (if (size == 8) @as(u8, 0x48) else @as(u8, 0x40)) |
            (@as(u8, @backingInt(dst) >> 3) << 2) |
            (@as(u8, @backingInt(index) >> 3) << 1) |
            (@as(u8, @backingInt(base) >> 3));
        if (rex_byte != 0x40) try self.emitByte(rex_byte);
        switch (size) {
            1 => try self.emitSlice(&.{ 0x0F, 0xB6 }),
            2 => try self.emitSlice(&.{ 0x0F, 0xB7 }),
            4, 8 => try self.emitByte(0x8B),
            else => unreachable,
        }
        try self.emitMemSIBOperand(dst.low3(), base, index, scale_log2, disp);
    }

    /// Sized MOV store with SIB addressing: store `size` bytes from src into [base + index*(1<<scale_log2) + disp].
    pub fn movMemSIBRegSized(self: *CodeBuffer, base: Reg, index: Reg, scale_log2: u2, disp: i32, src: Reg, size: u8) !void {
        if (size == 2) try self.emitByte(0x66);
        const rex_byte: u8 = (if (size == 8) @as(u8, 0x48) else @as(u8, 0x40)) |
            (@as(u8, @backingInt(src) >> 3) << 2) |
            (@as(u8, @backingInt(index) >> 3) << 1) |
            (@as(u8, @backingInt(base) >> 3));
        const need_byte_rex = (size == 1 and @backingInt(src) >= 4 and @backingInt(src) < 8);
        if (rex_byte != 0x40 or need_byte_rex) try self.emitByte(rex_byte);
        const opcode: u8 = if (size == 1) 0x88 else 0x89;
        try self.emitByte(opcode);
        try self.emitMemSIBOperand(src.low3(), base, index, scale_log2, disp);
    }

    pub const emitLoadSIB = movRegMemSIBSized;
    pub const emitStoreSIB = movMemSIBRegSized;

    /// Sized MOV load: load `size` bytes from [base + disp] into dst.
    /// Sub-word sizes (1, 2) are zero-extended via MOVZX.
    /// Size 4 uses 32-bit MOV (implicit zero-extend to 64-bit).
    /// Size 8 uses 64-bit MOV (REX.W).
    pub fn movRegMemSized(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32, size: u8) !void {
        const native_start = self.len();
        switch (size) {
            1 => {
                // MOVZX r32, BYTE PTR [base+disp]: [REX] 0F B6 /r
                if (dst.isExtended() or base.isExtended()) try self.rex(false, dst, base);
                try self.emitSlice(&.{ 0x0F, 0xB6 });
            },
            2 => {
                // MOVZX r32, WORD PTR [base+disp]: [REX] 0F B7 /r
                if (dst.isExtended() or base.isExtended()) try self.rex(false, dst, base);
                try self.emitSlice(&.{ 0x0F, 0xB7 });
            },
            4 => {
                // MOV r32, [base+disp]: [REX] 8B /r
                if (dst.isExtended() or base.isExtended()) try self.rex(false, dst, base);
                try self.emitByte(0x8B);
            },
            8 => {
                // MOV r64, [base+disp]: REX.W 8B /r
                try self.rexW(dst, base);
                try self.emitByte(0x8B);
            },
            else => unreachable,
        }
        try self.emitMemOperand(dst.low3(), base, disp);
        try self.recordFrameAccess(native_start, .load, base, disp, size);
    }

    /// Sized MOV store: store `size` bytes from src into [base + disp].
    pub fn movMemRegSized(self: *CodeBuffer, base: Reg, disp: i32, src: Reg, size: u8) !void {
        const native_start = self.len();
        const opcode: u8 = if (size == 1) 0x88 else 0x89;
        try self.emitSizedPrefix(src, base, size);
        try self.emitByte(opcode);
        try self.emitMemOperand(src.low3(), base, disp);
        try self.recordFrameAccess(native_start, .store, base, disp, size);
    }

    /// LOCK XADD [base + disp], src — atomic exchange-and-add.
    /// After execution, src contains the old memory value.
    pub fn lockXadd(self: *CodeBuffer, base: Reg, disp: i32, src: Reg, size: u8) !void {
        try self.emitByte(0xF0); // LOCK
        try self.emitSizedPrefix(src, base, size);
        const opcode: u8 = if (size == 1) 0xC0 else 0xC1;
        try self.emitSlice(&.{ 0x0F, opcode });
        try self.emitMemOperand(src.low3(), base, disp);
    }

    /// LOCK CMPXCHG [base + disp], src — atomic compare-and-exchange.
    /// Compares RAX with [base + disp]; if equal, stores src; otherwise loads into RAX.
    pub fn lockCmpxchg(self: *CodeBuffer, base: Reg, disp: i32, src: Reg, size: u8) !void {
        try self.emitByte(0xF0); // LOCK
        try self.emitSizedPrefix(src, base, size);
        const opcode: u8 = if (size == 1) 0xB0 else 0xB1;
        try self.emitSlice(&.{ 0x0F, opcode });
        try self.emitMemOperand(src.low3(), base, disp);
    }

    /// XCHG [base + disp], reg — atomic exchange (implicit LOCK for memory operands).
    pub fn xchgMemReg(self: *CodeBuffer, base: Reg, disp: i32, src: Reg, size: u8) !void {
        const opcode: u8 = if (size == 1) 0x86 else 0x87;
        try self.emitSizedPrefix(src, base, size);
        try self.emitByte(opcode);
        try self.emitMemOperand(src.low3(), base, disp);
    }

    /// NEG reg — two's complement negate.
    pub fn negReg(self: *CodeBuffer, reg: Reg, size: u8) !void {
        const opcode: u8 = if (size == 1) 0xF6 else 0xF7;
        try self.emitSizedPrefix(.rax, reg, size);
        try self.emitByte(opcode);
        try self.modrm(0b11, 3, reg.low3());
    }

    /// Zero-extend register value to 64-bit based on operand size.
    /// No-op for sizes 4 and 8 (32-bit writes auto-zero-extend; 64-bit is full width).
    pub fn zeroExtendReg(self: *CodeBuffer, reg: Reg, size: u8) !void {
        switch (size) {
            1 => {
                // MOVZX r32, r8: [REX] 0F B6 /r
                if (reg.isExtended()) try self.rex(false, reg, reg);
                try self.emitSlice(&.{ 0x0F, 0xB6 });
                try self.modrm(0b11, reg.low3(), reg.low3());
            },
            2 => {
                // MOVZX r32, r16: [REX] 0F B7 /r
                if (reg.isExtended()) try self.rex(false, reg, reg);
                try self.emitSlice(&.{ 0x0F, 0xB7 });
                try self.modrm(0b11, reg.low3(), reg.low3());
            },
            4, 8 => {}, // 32-bit writes auto-zero-extend; 64-bit is full width
            else => unreachable,
        }
    }

    // ── SSE/SSE2 floating-point instructions ─────────────────────────

    /// MOVSD xmm, [base + disp] — load f64 from memory
    pub fn movsdLoad(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32) !void {
        try self.emitByte(0xF2);
        if (dst.isExtended() or base.isExtended()) try self.rex(false, dst, base);
        try self.emitSlice(&.{ 0x0F, 0x10 });
        try self.emitMemOperand(dst.low3(), base, disp);
    }

    /// MOVSD [base + disp], xmm — store f64 to memory
    pub fn movsdStore(self: *CodeBuffer, base: Reg, disp: i32, src: Reg) !void {
        try self.emitByte(0xF2);
        if (src.isExtended() or base.isExtended()) try self.rex(false, src, base);
        try self.emitSlice(&.{ 0x0F, 0x11 });
        try self.emitMemOperand(src.low3(), base, disp);
    }

    /// MOVSS xmm, [base + disp] — load f32 from memory
    pub fn movssLoad(self: *CodeBuffer, dst: Reg, base: Reg, disp: i32) !void {
        try self.emitByte(0xF3);
        if (dst.isExtended() or base.isExtended()) try self.rex(false, dst, base);
        try self.emitSlice(&.{ 0x0F, 0x10 });
        try self.emitMemOperand(dst.low3(), base, disp);
    }

    /// MOVSS [base + disp], xmm — store f32 to memory
    pub fn movssStore(self: *CodeBuffer, base: Reg, disp: i32, src: Reg) !void {
        try self.emitByte(0xF3);
        if (src.isExtended() or base.isExtended()) try self.rex(false, src, base);
        try self.emitSlice(&.{ 0x0F, 0x11 });
        try self.emitMemOperand(src.low3(), base, disp);
    }

    /// MOVQ xmm, r64 — move GPR to XMM (for bitcast/reinterpret)
    pub fn movqToXmm(self: *CodeBuffer, xmm: Reg, gpr: Reg) !void {
        try self.emitByte(0x66);
        try self.rexW(xmm, gpr);
        try self.emitSlice(&.{ 0x0F, 0x6E });
        try self.modrm(0b11, xmm.low3(), gpr.low3());
    }

    /// MOVQ r64, xmm — move XMM to GPR
    pub fn movqFromXmm(self: *CodeBuffer, gpr: Reg, xmm: Reg) !void {
        try self.emitByte(0x66);
        try self.rexW(xmm, gpr);
        try self.emitSlice(&.{ 0x0F, 0x7E });
        try self.modrm(0b11, xmm.low3(), gpr.low3());
    }

    /// MOVD xmm, r32 — move 32-bit GPR to XMM
    pub fn movdToXmm(self: *CodeBuffer, xmm: Reg, gpr: Reg) !void {
        try self.emitByte(0x66);
        if (xmm.isExtended() or gpr.isExtended()) try self.rex(false, xmm, gpr);
        try self.emitSlice(&.{ 0x0F, 0x6E });
        try self.modrm(0b11, xmm.low3(), gpr.low3());
    }

    /// MOVD r32, xmm — move XMM to 32-bit GPR
    pub fn movdFromXmm(self: *CodeBuffer, gpr: Reg, xmm: Reg) !void {
        try self.emitByte(0x66);
        if (xmm.isExtended() or gpr.isExtended()) try self.rex(false, xmm, gpr);
        try self.emitSlice(&.{ 0x0F, 0x7E });
        try self.modrm(0b11, xmm.low3(), gpr.low3());
    }

    // ── Function prologue / epilogue ──────────────────────────────────

    /// Emit standard function prologue: push rbp; mov rbp, rsp; sub rsp, frame_size.
    pub fn emitPrologue(self: *CodeBuffer, frame_size: u32) !void {
        try self.pushReg(.rbp);
        try self.movRegReg(.rbp, .rsp);
        if (frame_size > 0) {
            // SUB rsp, imm32
            try self.rexW(.rax, .rsp);
            try self.emitByte(0x81);
            try self.modrm(0b11, 5, Reg.rsp.low3());
            try self.emitU32(frame_size);
        }
    }

    /// Take the frame down once the callee-saved registers are popped. After
    /// `mov rsp, rbp` AMD Zen 3 has lost track of `rsp`, and the next load from
    /// a slot of the caller goes through memory.
    pub fn leaveFrame(self: *CodeBuffer) !void {
        if (self.frame_size) |size| {
            try self.addRegImm32(.rsp, @intCast(size));
        } else {
            try self.movRegReg(.rsp, .rbp);
        }
        try self.popReg(.rbp);
    }

    /// Emit standard function epilogue: leave the frame; ret.
    pub fn emitEpilogue(self: *CodeBuffer) !void {
        try self.leaveFrame();
        try self.ret();
    }

    /// Patch a previously emitted 32-bit value at `offset` in the buffer.
    pub fn patchI32(self: *CodeBuffer, offset: usize, val: i32) void {
        const b: [4]u8 = @bitCast(val);
        @memcpy(self.bytes.items[offset..][0..4], &b);
    }
};

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

fn hexEqual(actual: []const u8, expected: []const u8) !void {
    try std.testing.expectEqualSlices(u8, expected, actual);
}

test "CodeBuffer init and deinit lifecycle" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try std.testing.expectEqual(@as(usize, 0), buf.len());
    try std.testing.expectEqualSlices(u8, &[_]u8{}, buf.getCode());
}

test "emit raw bytes and verify contents" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.emitByte(0x90);
    try buf.emitByte(0xCC);
    try buf.emitSlice(&.{ 0x48, 0x89 });

    try std.testing.expectEqual(@as(usize, 4), buf.len());
    try hexEqual(buf.getCode(), &.{ 0x90, 0xCC, 0x48, 0x89 });
}

test "emitPrologue with zero frame size" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.emitPrologue(0);
    // push rbp = 55
    // REX.W mov rbp, rsp = 48 89 E5
    try hexEqual(buf.getCode(), &.{ 0x55, 0x48, 0x89, 0xE5 });
}

test "emitPrologue with nonzero frame size" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.emitPrologue(32);
    // push rbp = 55
    // mov rbp, rsp = 48 89 E5
    // REX.W sub rsp, 32 = 48 81 EC 20 00 00 00
    try hexEqual(buf.getCode(), &.{
        0x55, 0x48, 0x89, 0xE5,
        0x48, 0x81, 0xEC, 0x20,
        0x00, 0x00, 0x00,
    });
}

test "emitEpilogue" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.emitEpilogue();
    // mov rsp, rbp = 48 89 EC
    // pop rbp = 5D
    // ret = C3
    try hexEqual(buf.getCode(), &.{ 0x48, 0x89, 0xEC, 0x5D, 0xC3 });

    // add rsp, 24 = 48 83 C4 18
    buf.bytes.clearRetainingCapacity();
    buf.frame_size = 24;
    try buf.emitEpilogue();
    try hexEqual(buf.getCode(), &.{ 0x48, 0x83, 0xC4, 0x18, 0x5D, 0xC3 });
}

test "movRegImm32 rax, 42" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.movRegImm32(.rax, 42);
    // REX.W C7 /0 rax, imm32
    // 48 C7 C0 2A 00 00 00
    try hexEqual(buf.getCode(), &.{ 0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00 });
}

test "movRegImm32 r8, -1" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.movRegImm32(.r8, -1);
    // REX.WB C7 /0 r8, 0xFFFFFFFF
    // 49 C7 C0 FF FF FF FF
    try hexEqual(buf.getCode(), &.{ 0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF });
}

test "movRegImm64" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.movRegImm64(.rax, 0x123456789ABCDEF0);
    // REX.W B8 + rax, imm64
    // 48 B8 F0 DE BC 9A 78 56 34 12
    try hexEqual(buf.getCode(), &.{
        0x48, 0xB8,
        0xF0, 0xDE,
        0xBC, 0x9A,
        0x78, 0x56,
        0x34, 0x12,
    });
}

test "movRegReg" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.movRegReg(.rbx, .rcx);
    // REX.W MOV rbx, rcx = 48 89 CB
    try hexEqual(buf.getCode(), &.{ 0x48, 0x89, 0xCB });
}

test "addRegReg rax, rcx" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.addRegReg(.rax, .rcx);
    // REX.W ADD rax, rcx = 48 01 C8
    try hexEqual(buf.getCode(), &.{ 0x48, 0x01, 0xC8 });
}

test "subRegReg" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.subRegReg(.rax, .rdx);
    // REX.W SUB rax, rdx = 48 29 D0
    try hexEqual(buf.getCode(), &.{ 0x48, 0x29, 0xD0 });
}

test "imulRegReg" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.imulRegReg(.rax, .rcx);
    // REX.W 0F AF /r: 48 0F AF C1
    try hexEqual(buf.getCode(), &.{ 0x48, 0x0F, 0xAF, 0xC1 });
}

test "mulWideReg" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.mulWideReg(.rcx, false);
    try buf.mulWideReg(.r9, true);
    // REX.W F7 /4 (mul rcx), REX.WB F7 /5 (imul r9)
    try hexEqual(buf.getCode(), &.{ 0x48, 0xF7, 0xE1, 0x49, 0xF7, 0xE9 });
}

test "adcSbbRegReg" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.adcSbbRegReg(.rcx, .r10, false);
    try buf.adcSbbRegReg(.rcx, .rdx, true);
    // REX.WR 11 /r (adc rcx, r10), REX.W 19 /r (sbb rcx, rdx)
    try hexEqual(buf.getCode(), &.{ 0x4C, 0x11, 0xD1, 0x48, 0x19, 0xD1 });
}

test "andRegReg" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.andRegReg(.rax, .rbx);
    // REX.W AND rax, rbx = 48 21 D8
    try hexEqual(buf.getCode(), &.{ 0x48, 0x21, 0xD8 });
}

test "orRegReg" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.orRegReg(.rax, .rcx);
    // REX.W OR rax, rcx = 48 09 C8
    try hexEqual(buf.getCode(), &.{ 0x48, 0x09, 0xC8 });
}

test "xorRegReg" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.xorRegReg(.rax, .rax);
    // REX.W XOR rax, rax = 48 31 C0
    try hexEqual(buf.getCode(), &.{ 0x48, 0x31, 0xC0 });
}

test "cmpRegReg" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.cmpRegReg(.rax, .rcx);
    // REX.W CMP rax, rcx = 48 39 C8
    try hexEqual(buf.getCode(), &.{ 0x48, 0x39, 0xC8 });
}

test "ret" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.ret();
    try hexEqual(buf.getCode(), &.{0xC3});
}

test "nop and int3" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.nop();
    try buf.int3();
    try hexEqual(buf.getCode(), &.{ 0x90, 0xCC });
}

test "pushReg / popReg low registers" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.pushReg(.rax);
    try buf.pushReg(.rbp);
    try buf.popReg(.rbp);
    try buf.popReg(.rax);
    try hexEqual(buf.getCode(), &.{ 0x50, 0x55, 0x5D, 0x58 });
}

test "pushReg / popReg extended registers (r8+)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.pushReg(.r8);
    try buf.pushReg(.r12);
    try buf.pushReg(.r15);
    try buf.popReg(.r15);
    try buf.popReg(.r12);
    try buf.popReg(.r8);
    try hexEqual(buf.getCode(), &.{
        0x41, 0x50, // push r8
        0x41, 0x54, // push r12
        0x41, 0x57, // push r15
        0x41, 0x5F, // pop r15
        0x41, 0x5C, // pop r12
        0x41, 0x58, // pop r8
    });
}

test "callRel32 and jmpRel32" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.callRel32(0x100);
    try buf.jmpRel32(-5);
    try hexEqual(buf.getCode(), &.{
        0xE8, 0x00, 0x01, 0x00, 0x00, // call +256
        0xE9, 0xFB, 0xFF, 0xFF, 0xFF, // jmp -5
    });
}

test "conditional jumps (je, jne)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.je(0x10);
    try buf.jne(0x20);
    try hexEqual(buf.getCode(), &.{
        0x0F, 0x84, 0x10, 0x00, 0x00, 0x00,
        0x0F, 0x85, 0x20, 0x00, 0x00, 0x00,
    });
}

test "testRegImm32 emits TEST r64, imm32" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.testRegImm32(.rax, 3);
    try hexEqual(buf.getCode(), &.{ 0x48, 0xF7, 0xC0, 0x03, 0x00, 0x00, 0x00 });
}

test "patchI32 overwrites previously emitted bytes" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.jmpRel32(0); // placeholder
    try std.testing.expectEqual(@as(usize, 5), buf.len());

    buf.patchI32(1, 42);
    try hexEqual(buf.getCode(), &.{ 0xE9, 0x2A, 0x00, 0x00, 0x00 });
}

test "addRegReg with extended registers (r8, r9)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.addRegReg(.r8, .r9);
    // REX.WRB ADD r8, r9 = 4D 01 C8
    try hexEqual(buf.getCode(), &.{ 0x4D, 0x01, 0xC8 });
}

test "full prologue + epilogue round-trip" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    try buf.emitPrologue(0);
    try buf.nop();
    try buf.emitEpilogue();

    try hexEqual(buf.getCode(), &.{
        0x55, 0x48, 0x89, 0xE5, // prologue
        0x90, // nop
        0x48, 0x89, 0xEC, 0x5D, 0xC3, // epilogue
    });
}

// ═══════════════════════════════════════════════════════════════════════
// Atomic instruction tests
// ═══════════════════════════════════════════════════════════════════════

test "lockPrefix" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.lockPrefix();
    try hexEqual(buf.getCode(), &.{0xF0});
}

test "mfence" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.mfence();
    // 0F AE F0
    try hexEqual(buf.getCode(), &.{ 0x0F, 0xAE, 0xF0 });
}

test "movRegMemSized 8-bit (MOVZX byte)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movRegMemSized(.rax, .rcx, 0x10, 1);
    // MOVZX eax, BYTE PTR [rcx+0x10] (disp8): 0F B6 41 10
    try hexEqual(buf.getCode(), &.{ 0x0F, 0xB6, 0x41, 0x10 });
}

test "movRegMemSized 16-bit (MOVZX word)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movRegMemSized(.rax, .rcx, 0x10, 2);
    // MOVZX eax, WORD PTR [rcx+0x10] (disp8): 0F B7 41 10
    try hexEqual(buf.getCode(), &.{ 0x0F, 0xB7, 0x41, 0x10 });
}

test "movRegMemSized 32-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movRegMemSized(.rax, .rcx, 0x10, 4);
    // MOV eax, [rcx+0x10] (disp8): 8B 41 10
    try hexEqual(buf.getCode(), &.{ 0x8B, 0x41, 0x10 });
}

test "movRegMemSized 64-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movRegMemSized(.rax, .rcx, 0x10, 8);
    // REX.W MOV rax, [rcx+0x10] (disp8): 48 8B 41 10
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8B, 0x41, 0x10 });
}

test "movMemRegSized 8-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movMemRegSized(.rcx, 0x10, .rax, 1);
    // MOV BYTE PTR [rcx+0x10], al (disp8): 88 41 10
    try hexEqual(buf.getCode(), &.{ 0x88, 0x41, 0x10 });
}

test "setcc on legacy byte reg (al) omits REX" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.setcc(0x4, .rax); // sete al
    try hexEqual(buf.getCode(), &.{ 0x0F, 0x94, 0xC0 });
}

test "setcc on rsi emits mandatory REX for sil" {
    // Without the REX prefix, 0F 94 C6 encodes `sete DH`, which would be
    // incorrect — we need `sete SIL`. Ensure the 0x40 REX is emitted.
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.setcc(0x4, .rsi);
    try hexEqual(buf.getCode(), &.{ 0x40, 0x0F, 0x94, 0xC6 });
}

test "setcc on rdi emits mandatory REX for dil" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.setcc(0x5, .rdi); // setne dil
    try hexEqual(buf.getCode(), &.{ 0x40, 0x0F, 0x95, 0xC7 });
}

test "setcc on extended reg r8 uses REX.B" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.setcc(0x4, .r8); // sete r8b
    // REX.B = 0x41
    try hexEqual(buf.getCode(), &.{ 0x41, 0x0F, 0x94, 0xC0 });
}

test "lzcnt32 on rdx encodes without REX.W" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.lzcnt32(.rdx, .rdx);
    // F3 0F BD /r with ModR/M 11_010_010 = 0xD2 (no REX)
    try hexEqual(buf.getCode(), &.{ 0xF3, 0x0F, 0xBD, 0xD2 });
}

test "tzcnt32 on r9 emits REX.RB" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.tzcnt32(.r9, .r9);
    // F3 REX.RB(0x45) 0F BC /r with ModR/M 11_001_001 = 0xC9
    try hexEqual(buf.getCode(), &.{ 0xF3, 0x45, 0x0F, 0xBC, 0xC9 });
}

test "popcnt32 between different regs" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.popcnt32(.rsi, .rdi);
    // F3 0F B8 /r with ModR/M 11_110_111 = 0xF7 (no REX: both legacy)
    try hexEqual(buf.getCode(), &.{ 0xF3, 0x0F, 0xB8, 0xF7 });
}

test "movRegReg32 rdx to rsi" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movRegReg32(.rsi, .rdx);
    // MOV r/m32, r32 opcode 0x89 with reg=src=rdx=2, rm=dst=rsi=6 → 11_010_110 = D6
    try hexEqual(buf.getCode(), &.{ 0x89, 0xD6 });
}

test "movsxd rsi, edx" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movsxd(.rsi, .rdx);
    // REX.W 63 /r with ModR/M 11_110_010 = 0xF2
    try hexEqual(buf.getCode(), &.{ 0x48, 0x63, 0xF2 });
}

test "movsxByteToReg rdi, dl" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movsxByteToReg(.rdi, .rdx);
    // REX.W 0F BE /r with ModR/M 11_111_010 = 0xFA
    try hexEqual(buf.getCode(), &.{ 0x48, 0x0F, 0xBE, 0xFA });
}

test "movsxWordToReg r8, si" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movsxWordToReg(.r8, .rsi);
    // REX.WR (0x4C) 0F BF /r with ModR/M 11_000_110 = 0xC6
    try hexEqual(buf.getCode(), &.{ 0x4C, 0x0F, 0xBF, 0xC6 });
}

test "movMemRegSized 16-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movMemRegSized(.rcx, 0x10, .rax, 2);
    // MOV WORD PTR [rcx+0x10], ax (disp8): 66 89 41 10
    try hexEqual(buf.getCode(), &.{ 0x66, 0x89, 0x41, 0x10 });
}

test "movMemRegSized 32-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movMemRegSized(.rcx, 0x10, .rax, 4);
    // MOV DWORD PTR [rcx+0x10], eax (disp8): 89 41 10
    try hexEqual(buf.getCode(), &.{ 0x89, 0x41, 0x10 });
}

test "movMemRegSized 64-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movMemRegSized(.rcx, 0x10, .rax, 8);
    // REX.W MOV [rcx+0x10], rax (disp8): 48 89 41 10
    try hexEqual(buf.getCode(), &.{ 0x48, 0x89, 0x41, 0x10 });
}

test "lockXadd 32-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.lockXadd(.rax, 0, .rcx, 4);
    // LOCK XADD [rax], ecx (mod=00): F0 0F C1 08
    try hexEqual(buf.getCode(), &.{ 0xF0, 0x0F, 0xC1, 0x08 });
}

test "lockXadd 64-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.lockXadd(.rax, 0x10, .rcx, 8);
    // LOCK REX.W XADD [rax+0x10], rcx (disp8): F0 48 0F C1 48 10
    try hexEqual(buf.getCode(), &.{ 0xF0, 0x48, 0x0F, 0xC1, 0x48, 0x10 });
}

test "lockXadd 8-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.lockXadd(.rax, 0, .rcx, 1);
    // LOCK XADD BYTE PTR [rax], cl (mod=00): F0 0F C0 08
    try hexEqual(buf.getCode(), &.{ 0xF0, 0x0F, 0xC0, 0x08 });
}

test "lockCmpxchg 32-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.lockCmpxchg(.rax, 0, .rcx, 4);
    // LOCK CMPXCHG [rax], ecx (mod=00): F0 0F B1 08
    try hexEqual(buf.getCode(), &.{ 0xF0, 0x0F, 0xB1, 0x08 });
}

test "lockCmpxchg 64-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.lockCmpxchg(.rax, 0x10, .rcx, 8);
    // LOCK REX.W CMPXCHG [rax+0x10], rcx (disp8): F0 48 0F B1 48 10
    try hexEqual(buf.getCode(), &.{ 0xF0, 0x48, 0x0F, 0xB1, 0x48, 0x10 });
}

test "xchgMemReg 32-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.xchgMemReg(.rax, 0, .rcx, 4);
    // XCHG [rax], ecx (mod=00): 87 08
    try hexEqual(buf.getCode(), &.{ 0x87, 0x08 });
}

test "xchgMemReg 64-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.xchgMemReg(.rax, 0x10, .rcx, 8);
    // REX.W XCHG [rax+0x10], rcx (disp8): 48 87 48 10
    try hexEqual(buf.getCode(), &.{ 0x48, 0x87, 0x48, 0x10 });
}

test "emitMemOperand selects mod=00, mod=01 (disp8), and mod=10 (disp32)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    // [rax] (disp == 0): mod=00, reg=0, rm=0 -> 48 8B 00
    try buf.movRegMem(.rax, .rax, 0);
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8B, 0x00 });

    // [r15] (disp == 0): mod=00, reg=0, rm=7 -> 49 8B 07
    buf.bytes.clearRetainingCapacity();
    try buf.movRegMem(.rax, .r15, 0);
    try hexEqual(buf.getCode(), &.{ 0x49, 0x8B, 0x07 });

    // [rbp - 8] (disp8): mod=01, reg=0, rm=5, disp8=0xF8 -> 48 8B 45 F8
    buf.bytes.clearRetainingCapacity();
    try buf.movRegMem(.rax, .rbp, -8);
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8B, 0x45, 0xF8 });

    // [rbx + 16] (disp8): mod=01, reg=0, rm=3, disp8=0x10 -> 48 8B 43 10
    buf.bytes.clearRetainingCapacity();
    try buf.movRegMem(.rax, .rbx, 16);
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8B, 0x43, 0x10 });

    // [rbp - 256] (disp32): mod=10, reg=0, rm=5, disp32=-256 -> 48 8B 85 00 FF FF FF
    buf.bytes.clearRetainingCapacity();
    try buf.movRegMem(.rax, .rbp, -256);
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8B, 0x85, 0x00, 0xFF, 0xFF, 0xFF });

    // [rsp] (disp == 0, base.low3() == 4): mod=00 + SIB 0x24 -> 48 8B 04 24
    buf.bytes.clearRetainingCapacity();
    try buf.movRegMem(.rax, .rsp, 0);
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8B, 0x04, 0x24 });

    // [rbp] (disp == 0, base.low3() == 5): must use mod=01 + disp8=0 -> 48 8B 45 00
    buf.bytes.clearRetainingCapacity();
    try buf.movRegMem(.rax, .rbp, 0);
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8B, 0x45, 0x00 });
}

test "emitLoadSIB and emitStoreSIB encode [r15 + rax + disp]" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();

    // 32-bit load: mov edx, [r15 + rax] -> 41 8B 14 07
    try buf.emitLoadSIB(.rdx, .r15, .rax, 0, 0, 4);
    try hexEqual(buf.getCode(), &.{ 0x41, 0x8B, 0x14, 0x07 });

    // 32-bit load with disp8: mov edx, [r15 + rax + 16] -> 41 8B 54 07 10
    buf.bytes.clearRetainingCapacity();
    try buf.emitLoadSIB(.rdx, .r15, .rax, 0, 16, 4);
    try hexEqual(buf.getCode(), &.{ 0x41, 0x8B, 0x54, 0x07, 0x10 });

    // 64-bit store with disp32: mov [r15 + rax + 256], rcx -> 49 89 8C 07 00 01 00 00
    buf.bytes.clearRetainingCapacity();
    try buf.emitStoreSIB(.r15, .rax, 0, 256, .rcx, 8);
    try hexEqual(buf.getCode(), &.{ 0x49, 0x89, 0x8C, 0x07, 0x00, 0x01, 0x00, 0x00 });
}

test "negReg 64-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.negReg(.rcx, 8);
    // REX.W NEG rcx: 48 F7 D9
    try hexEqual(buf.getCode(), &.{ 0x48, 0xF7, 0xD9 });
}

test "negReg 32-bit" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.negReg(.rcx, 4);
    // NEG ecx: F7 D9
    try hexEqual(buf.getCode(), &.{ 0xF7, 0xD9 });
}

test "negReg extended register (r8, 64-bit)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.negReg(.r8, 8);
    // REX.WB NEG r8: 49 F7 D8
    try hexEqual(buf.getCode(), &.{ 0x49, 0xF7, 0xD8 });
}

test "zeroExtendReg 8-bit (MOVZX r32, r8)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.zeroExtendReg(.rax, 1);
    // MOVZX eax, al: 0F B6 C0
    try hexEqual(buf.getCode(), &.{ 0x0F, 0xB6, 0xC0 });
}

test "zeroExtendReg 16-bit (MOVZX r32, r16)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.zeroExtendReg(.rax, 2);
    // MOVZX eax, ax: 0F B7 C0
    try hexEqual(buf.getCode(), &.{ 0x0F, 0xB7, 0xC0 });
}

test "zeroExtendReg 32-bit (no-op)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.zeroExtendReg(.rax, 4);
    try hexEqual(buf.getCode(), &.{});
}

test "zeroExtendReg 64-bit (no-op)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.zeroExtendReg(.rax, 8);
    try hexEqual(buf.getCode(), &.{});
}

// ═══════════════════════════════════════════════════════════════════════
// Immediate-form instruction tests
// ═══════════════════════════════════════════════════════════════════════

test "subRegImm32 rax, 10 uses imm8 form" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.subRegImm32(.rax, 10);
    // REX.W 83 /5 rax, imm8: 48 83 E8 0A
    try hexEqual(buf.getCode(), &.{ 0x48, 0x83, 0xE8, 0x0A });
}

test "subRegImm32 rax, 1000 uses imm32 form" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.subRegImm32(.rax, 1000);
    // REX.W 81 /5 rax, imm32: 48 81 E8 E8 03 00 00
    try hexEqual(buf.getCode(), &.{ 0x48, 0x81, 0xE8, 0xE8, 0x03, 0x00, 0x00 });
}

test "andRegImm32 rax, 0xFF uses imm32 form (0xFF > i8 max)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.andRegImm32(.rax, 0xFF);
    // REX.W 81 /4 rax: 48 81 E0 FF 00 00 00 (0xFF doesn't fit in i8)
    try hexEqual(buf.getCode(), &.{ 0x48, 0x81, 0xE0, 0xFF, 0x00, 0x00, 0x00 });
}

test "andRegImm32 rax, 0x0F uses imm8 form" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.andRegImm32(.rax, 0x0F);
    // REX.W 83 /4 rax, imm8: 48 83 E0 0F
    try hexEqual(buf.getCode(), &.{ 0x48, 0x83, 0xE0, 0x0F });
}

test "orRegImm32 rax, 1 uses imm8 form" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.orRegImm32(.rax, 1);
    // REX.W 83 /1 rax, imm8: 48 83 C8 01
    try hexEqual(buf.getCode(), &.{ 0x48, 0x83, 0xC8, 0x01 });
}

test "xorRegImm32 rax, 0x55 uses imm8 form" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.xorRegImm32(.rax, 0x55);
    // REX.W 83 /6 rax, imm8: 48 83 F0 55
    try hexEqual(buf.getCode(), &.{ 0x48, 0x83, 0xF0, 0x55 });
}

test "cmpRegImm32 rax, 42 uses imm8 form" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.cmpRegImm32(.rax, 42);
    // REX.W 83 /7 rax, imm8: 48 83 F8 2A
    try hexEqual(buf.getCode(), &.{ 0x48, 0x83, 0xF8, 0x2A });
}

test "addRegImm32 rax, -1 uses imm8 form (sign-extended)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.addRegImm32(.rax, -1);
    // REX.W 83 /0 rax, imm8=0xFF: 48 83 C0 FF
    try hexEqual(buf.getCode(), &.{ 0x48, 0x83, 0xC0, 0xFF });
}

test "addRegImm32 rax, 128 uses imm32 form (boundary)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.addRegImm32(.rax, 128);
    // 128 doesn't fit in i8 — must use imm32: 48 81 C0 80 00 00 00
    try hexEqual(buf.getCode(), &.{ 0x48, 0x81, 0xC0, 0x80, 0x00, 0x00, 0x00 });
}

test "xorReg32 rax (zero idiom, 2 bytes)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.xorReg32(.rax);
    // XOR eax, eax: 31 C0
    try hexEqual(buf.getCode(), &.{ 0x31, 0xC0 });
}

test "xorReg32 r8 (extended, 3 bytes)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.xorReg32(.r8);
    // REX 45 31 C0 (XOR r8d, r8d)
    try hexEqual(buf.getCode(), &.{ 0x45, 0x31, 0xC0 });
}

test "leaRegBaseIndex64 rdx, rsi, rdi" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndex64(.rdx, .rsi, .rdi);
    // REX.W=0x48 (no extension), opcode 0x8D, ModR/M 00_010_100=0x14,
    // SIB 00_111_110=0x3E (scale=0, index=rdi=7, base=rsi=6).
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8D, 0x14, 0x3E });
}

test "leaRegBaseIndex64 r12, r13, rdx (base r13 needs disp8=0)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndex64(.r12, .r13, .rdx);
    // REX: W=1, R=1 (r12), X=0 (rdx low), B=1 (r13) → 0x4D.
    // Opcode 0x8D.
    // ModR/M: mod=01 (disp8), reg=r12.low3=4, rm=100 → 01_100_100 = 0x64.
    // SIB: scale=0, index=rdx=2, base=r13.low3=5 → 00_010_101 = 0x15.
    // disp8: 0x00.
    try hexEqual(buf.getCode(), &.{ 0x4D, 0x8D, 0x64, 0x15, 0x00 });
}

test "leaRegBaseIndex64 rax, r8, r9" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndex64(.rax, .r8, .r9);
    // REX: W=1, R=0, X=1 (r9), B=1 (r8) → 0x4B.
    // Opcode 0x8D. ModR/M mod=00, reg=0, rm=100 → 0x04.
    // SIB scale=0, index=r9.low3=1, base=r8.low3=0 → 00_001_000 = 0x08.
    try hexEqual(buf.getCode(), &.{ 0x4B, 0x8D, 0x04, 0x08 });
}

test "leaRegBaseIndexScaleDisp64 rdx, [rsi + rdi*4]" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndexScaleDisp64(.rdx, .rsi, .rdi, 2, 0);
    // REX.W 0x48. 0x8D. mod=00 reg=rdx=2 rm=100 → 0x14.
    // SIB scale=2(→*4) index=rdi=7 base=rsi=6 → 10_111_110 = 0xBE.
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8D, 0x14, 0xBE });
}

test "leaRegBaseIndexScaleDisp64 rdx, [rsi + rdi*2 + 16] (disp8)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndexScaleDisp64(.rdx, .rsi, .rdi, 1, 16);
    // mod=01 (disp8) → 0x54. SIB scale=1(→*2) → 01_111_110 = 0x7E. disp8=0x10.
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8D, 0x54, 0x7E, 0x10 });
}

test "leaRegBaseIndexScaleDisp64 rdx, [rsi + rdi*8 + 0x1000] (disp32)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndexScaleDisp64(.rdx, .rsi, .rdi, 3, 0x1000);
    // mod=10 (disp32) → 0x94. SIB scale=3(→*8) → 11_111_110 = 0xFE.
    // disp32 little-endian: 00 10 00 00.
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8D, 0x94, 0xFE, 0x00, 0x10, 0x00, 0x00 });
}

test "leaRegBaseIndexScaleDisp64 base rbp forces disp8=0" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndexScaleDisp64(.rdx, .rbp, .rdi, 2, 0);
    // base rbp (low3=5) can't use mod=00 → mod=01 with disp8=0.
    // modrm 01_010_100 = 0x54. SIB 10_111_101 = 0xBD. disp8 = 0x00.
    try hexEqual(buf.getCode(), &.{ 0x48, 0x8D, 0x54, 0xBD, 0x00 });
}

test "leaRegBaseIndexScaleDisp64 index r12 is a valid index (REX.X)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndexScaleDisp64(.rdx, .rsi, .r12, 2, 0);
    // REX.W + REX.X(index=r12) = 0x4A. SIB index=r12.low3=4 → 10_100_110 = 0xA6.
    try hexEqual(buf.getCode(), &.{ 0x4A, 0x8D, 0x14, 0xA6 });
}

test "leaRegBaseIndexScaleDisp32 rdx, [rsi + rdi*4] (no REX)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndexScaleDisp32(.rdx, .rsi, .rdi, 2, 0);
    // 32-bit form, no register needs REX → REX omitted.
    try hexEqual(buf.getCode(), &.{ 0x8D, 0x14, 0xBE });
}

test "leaRegBaseIndexScaleDisp32 r8d, [rsi + rdi*4] (REX.R only)" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.leaRegBaseIndexScaleDisp32(.r8, .rsi, .rdi, 2, 0);
    // REX.R for r8 dst → 0x44. modrm reg=r8.low3=0 → 0x04.
    try hexEqual(buf.getCode(), &.{ 0x44, 0x8D, 0x04, 0xBE });
}

test "movRegReg elides self-move" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movRegReg(.rax, .rax);
    try buf.movRegReg(.r12, .r12);
    // Both self-moves must produce zero bytes.
    try std.testing.expectEqual(@as(usize, 0), buf.getCode().len);
}

test "movRegReg still emits for distinct regs" {
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    try buf.movRegReg(.rax, .rdx);
    // REX.W 89 /r: 48 89 D0 (mov rax, rdx)
    try hexEqual(buf.getCode(), &.{ 0x48, 0x89, 0xD0 });
}

test "slots near rsp are addressed through it, at one displacement each" {
    const near = [_]u8{ 0x48, 0x8B, 0x44, 0x24, 0x08 }; // mov rax, [rsp + 8]
    const same = [_]u8{ 0x48, 0x8B, 0x85, 0x08, 0xF0, 0xFF, 0xFF }; // mov rax, [rbp - 0xff8]
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    const Load = struct {
        fn expect(b: *CodeBuffer, disp: i32, bytes: []const u8) !void {
            const start = b.len();
            try b.movRegMem(.rax, .rbp, disp);
            try hexEqual(b.getCode()[start..], bytes);
        }
    };
    try Load.expect(&buf, 8 - 0x1000, &same);
    buf.frame_depth = 0x1000;
    try Load.expect(&buf, 8 - 0x1000, &near);

    // The first and the last slot in range, and their neighbors.
    try Load.expect(&buf, -0x1008, &.{ 0x48, 0x8B, 0x85, 0xF8, 0xEF, 0xFF, 0xFF });
    try Load.expect(&buf, -0x1000, &.{ 0x48, 0x8B, 0x04, 0x24 });
    try Load.expect(&buf, 1016 - 0x1000, &.{ 0x48, 0x8B, 0x84, 0x24, 0xF8, 0x03, 0x00, 0x00 });
    try Load.expect(&buf, 1024 - 0x1000, &.{ 0x48, 0x8B, 0x85, 0x00, 0xF4, 0xFF, 0xFF });

    try buf.subRegImm32(.rsp, 32);
    try Load.expect(&buf, 8 - 0x1000, &same);
    try buf.addRegImm32(.rsp, 32);
    try Load.expect(&buf, 8 - 0x1000, &near);
    try buf.pushReg(.rcx);
    try Load.expect(&buf, 8 - 0x1000, &same);
    try buf.popReg(.rcx);
    try Load.expect(&buf, 8 - 0x1000, &near);
    try buf.movRegReg(.rsp, .rbp);
    try Load.expect(&buf, 8 - 0x1000, &same);
}

test "FrameTrace records positive and negative rbp offsets plus rsp accesses" {
    var trace = FrameTrace.init(std.testing.allocator);
    defer trace.deinit();
    var buf = CodeBuffer.init(std.testing.allocator);
    defer buf.deinit();
    buf.frame_trace = &trace;

    try buf.movRegMem(.rax, .rbp, -24);
    try buf.movMemReg(.rbp, 48, .rdx);
    try buf.movRegMem32(.r8, .rsp, 32);
    try buf.pushReg(.r12);
    try buf.popReg(.r12);
    try buf.movRegMem(.rax, .rbx, 8); // Non-frame memory is deliberately ignored.

    try std.testing.expectEqual(@as(usize, 5), trace.accesses.items.len);
    try std.testing.expectEqual(FrameAccessKind.load, trace.accesses.items[0].kind);
    try std.testing.expectEqual(Reg.rbp, trace.accesses.items[0].base);
    try std.testing.expectEqual(@as(i32, -24), trace.accesses.items[0].displacement);
    try std.testing.expectEqual(@as(u8, 8), trace.accesses.items[0].width);
    try std.testing.expectEqual(FrameAccessKind.store, trace.accesses.items[1].kind);
    try std.testing.expectEqual(@as(i32, 48), trace.accesses.items[1].displacement);
    try std.testing.expectEqual(Reg.rsp, trace.accesses.items[2].base);
    try std.testing.expectEqual(@as(u8, 4), trace.accesses.items[2].width);
    try std.testing.expectEqual(FrameAccessKind.store, trace.accesses.items[3].kind);
    try std.testing.expectEqual(@as(i32, -8), trace.accesses.items[3].displacement);
    try std.testing.expectEqual(FrameAccessKind.load, trace.accesses.items[4].kind);
    try std.testing.expectEqual(@as(i32, 0), trace.accesses.items[4].displacement);
    try std.testing.expect(trace.accesses.items[0].native_end <= trace.accesses.items[1].native_start);
    for (trace.accesses.items) |access| try std.testing.expectEqual(null, access.encoded);

    buf.frame_depth = 64;
    try buf.movRegMem(.rax, .rbp, -24);
    const near = trace.accesses.items[5];
    try std.testing.expectEqual(Reg.rbp, near.base);
    try std.testing.expectEqual(@as(i32, -24), near.displacement);
    try std.testing.expectEqual(StackOperand{ .base = .rsp, .disp = 40 }, near.encoded.?);
}
