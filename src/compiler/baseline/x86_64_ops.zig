//! Integer, memory, table, global, select, and call emitters for the
//! x86-64 single-pass baseline JIT (self-validating on every operand pop).

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../../runtime/common/types.zig");
const GlobalSlot = @import("../../runtime/common/global_slots.zig").GlobalSlot;
const emit = @import("x86_64_emit.zig");
const stk = @import("x86_64_stack.zig");

const Reg = emit.Reg;
const Cc = emit.Cc;
const CodeBuffer = emit.CodeBuffer;
const ValueStack = stk.ValueStack;
const StackEntry = stk.StackEntry;
const ValKind = stk.ValKind;
const BaselineError = stk.BaselineError;

pub const CallPatch = struct {
    patch_offset: usize,
    target_func_idx: u32,
};

pub const LocalCallLowering = enum {
    direct_rel32,
    via_funcptrs,
};

// ── Traps, Cancel Points, Hotness Probes, Bounds Checks ─────────────────────

pub fn emitTrapHelperCall(code: *CodeBuffer, field_offset: i32) !void {
    if (comptime builtin.os.tag == .windows) {
        try code.subRegImm32(.rsp, 32, true);
    }
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegMem64(.rax, stk.param_regs[0], field_offset);
    try code.callReg(.rax);
}

pub fn emitCancelPoint(code: *CodeBuffer) !void {
    try code.cmpMem32Imm8(.rbx, stk.vmctx_cancel_flag_field, 0);
    try code.emitByte(0x74); // je rel8
    const disp_off = code.len();
    try code.emitByte(0);
    const trap_start = code.len();
    try emitTrapHelperCall(code, stk.vmctx_cancel_point_fn_field);
    code.bytes.items[disp_off] = @intCast(code.len() - trap_start);
}

/// Emit a bounds-checked atomic hotness decrement + cold trigger call.
/// Bounds-checks `local_idx < vmctx.tier_counters_len` (which also covers
/// `len == 0` / disabled tiering and cross-instance `call_indirect` with a
/// foreign `VmCtx`), and uses `LOCK SUB` so concurrent callers cannot tear
/// or clobber runtime counter disarm.
pub fn emitHotnessCheck(code: *CodeBuffer, local_idx: u32) !void {
    try code.cmpMem32Imm32(.rbx, stk.vmctx_tier_counters_len_field, local_idx);
    const skip_oob = try code.jccRel32(.be); // len <= local_idx => OOB or disabled
    try code.movRegMem64(.r10, .rbx, stk.vmctx_tier_counters_field);
    const counter_disp: i32 = @intCast(@as(u64, local_idx) * 4);
    try code.lockSubMem32Imm8(.r10, counter_disp, 1);
    const jg_hot = try code.jccRel32(.g);
    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    if (shadow > 0) try code.subRegImm32(.rsp, @intCast(shadow), true);
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegImm32Zero(stk.param_regs[1], local_idx);
    try code.movRegMem64(.rax, .rbx, stk.vmctx_tier_trigger_fn_field);
    try code.callReg(.rax);
    if (shadow > 0) try code.addRegImm32(.rsp, @intCast(shadow), true);
    const skip_off = code.len();
    code.patchRel32(skip_oob, skip_off);
    code.patchRel32(jg_hot, skip_off);
}

pub fn emitMemBoundsCheck(code: *CodeBuffer, end_offset: u64) !void {
    if (end_offset == 0) {
        try code.movRegReg(.r11, .rax);
    } else if (end_offset <= 0x7FFF_FFFF) {
        try code.leaRegMem(.r11, .rax, @intCast(end_offset));
    } else {
        try code.movRegImm64(.r11, end_offset);
        try code.addRegReg(.r11, .rax, true);
    }
    try code.aluRegMem(0x3B, .r11, .rbx, stk.vmctx_memsize_field, true);
    try code.emitByte(0x76); // jbe rel8
    const jbe_disp = code.len();
    try code.emitByte(0);
    const trap_start = code.len();
    try emitTrapHelperCall(code, stk.vmctx_trap_oob_fn_field);
    code.bytes.items[jbe_disp] = @intCast(code.len() - trap_start);
}

// ── Integer Binary Arithmetic ───────────────────────────────────────────────

pub const IntBinOp = enum { add, sub, mul, @"and", @"or", xor };

pub fn emitIntBinOp(code: *CodeBuffer, stack: *ValueStack, op: IntBinOp, is64: bool) BaselineError!void {
    const kind: ValKind = if (is64) .i64 else .i32;
    var rhs = try stack.popKind(kind);
    var lhs = try stack.popKind(kind);

    if (!is64 and lhs.loc == .const_i32 and rhs.loc == .const_i32) {
        const a = lhs.loc.const_i32;
        const b = rhs.loc.const_i32;
        const res: i32 = switch (op) {
            .add => a +% b,
            .sub => a -% b,
            .mul => a *% b,
            .@"and" => a & b,
            .@"or" => a | b,
            .xor => a ^ b,
        };
        try stack.pushConstI32(res);
        return;
    }
    if (is64 and lhs.loc == .const_i64 and rhs.loc == .const_i64) {
        const a = lhs.loc.const_i64;
        const b = rhs.loc.const_i64;
        const res: i64 = switch (op) {
            .add => a +% b,
            .sub => a -% b,
            .mul => a *% b,
            .@"and" => a & b,
            .@"or" => a | b,
            .xor => a ^ b,
        };
        try stack.pushConstI64(res);
        return;
    }

    if (op != .sub) {
        const lhs_const = (!is64 and lhs.loc == .const_i32) or (is64 and lhs.loc == .const_i64);
        const rhs_const = (!is64 and rhs.loc == .const_i32) or (is64 and rhs.loc == .const_i64);
        if (lhs_const and !rhs_const) {
            const tmp = lhs;
            lhs = rhs;
            rhs = tmp;
        }
    }

    const rhs_imm: ?i32 = switch (rhs.loc) {
        .const_i32 => |v| if (!is64) v else null,
        .const_i64 => |v| if (is64 and v >= std.math.minInt(i32) and v <= std.math.maxInt(i32)) @intCast(v) else null,
        else => null,
    };

    const rhs_reg_opt: ?Reg = if (rhs.loc == .reg) rhs.loc.reg else null;
    const dst: Reg = if (lhs.loc == .reg) lhs.loc.reg else blk: {
        const r = try stack.allocRegExcluding(code, rhs_reg_opt);
        try stack.loadLocToReg(code, lhs.loc, kind, r);
        break :blk r;
    };

    if (rhs_imm) |imm| {
        switch (op) {
            .add => if (imm != 0) try code.addRegImm32(dst, imm, is64) else if (!is64) try code.movRegReg32(dst, dst),
            .sub => if (imm != 0) try code.subRegImm32(dst, imm, is64) else if (!is64) try code.movRegReg32(dst, dst),
            .mul => try code.imulRegImm32(dst, dst, imm, is64),
            .@"and" => try code.andRegImm32(dst, imm, is64),
            .@"or" => if (imm != 0) try code.orRegImm32(dst, imm, is64) else if (!is64) try code.movRegReg32(dst, dst),
            .xor => if (imm != 0) try code.xorRegImm32(dst, imm, is64) else if (!is64) try code.movRegReg32(dst, dst),
        }
        try stack.pushReg(dst, kind);
        return;
    }

    const rhs_mem_off: ?i32 = if (op != .mul) switch (rhs.loc) {
        .local => |idx| stack.frame.localOffset(idx),
        .spill => |off| off,
        else => null,
    } else null;

    if (rhs_mem_off) |off| {
        const mem_op: u8 = switch (op) {
            .add => 0x03,
            .sub => 0x2B,
            .@"and" => 0x23,
            .@"or" => 0x0B,
            .xor => 0x33,
            .mul => unreachable,
        };
        try code.aluRegMem(mem_op, dst, .rbp, off, is64);
        try stack.pushReg(dst, kind);
        return;
    }

    const rreg: Reg = if (rhs_reg_opt) |r| r else blk: {
        try stack.loadLocToReg(code, rhs.loc, kind, .rax);
        break :blk .rax;
    };
    switch (op) {
        .add => try code.addRegReg(dst, rreg, is64),
        .sub => try code.subRegReg(dst, rreg, is64),
        .mul => try code.imulRegReg(dst, rreg, is64),
        .@"and" => try code.andRegReg(dst, rreg, is64),
        .@"or" => try code.orRegReg(dst, rreg, is64),
        .xor => try code.xorRegReg(dst, rreg, is64),
    }
    try stack.pushReg(dst, kind);
}

// ── Division & Remainder ────────────────────────────────────────────────────

pub const DivOp = enum { div_s, div_u, rem_s, rem_u };

pub fn emitIntDivRem(code: *CodeBuffer, stack: *ValueStack, op: DivOp, is64: bool) BaselineError!void {
    const kind: ValKind = if (is64) .i64 else .i32;
    const rhs = try stack.popKind(kind);
    const lhs = try stack.popKind(kind);

    try stack.spillRegIfUsed(code, .rdx);
    try stack.loadLocToReg(code, rhs.loc, kind, .rcx);
    try stack.loadLocToReg(code, lhs.loc, kind, .rax);

    try code.testRegReg(.rcx, .rcx, is64);
    const not_zero = try code.jccRel32(.ne);
    try emitTrapHelperCall(code, stk.vmctx_trap_idivz_fn_field);
    code.patchRel32(not_zero, code.len());

    const is_rem = (op == .rem_s or op == .rem_u);
    switch (op) {
        .div_s, .rem_s => {
            if (!is64) {
                try code.cmpRegImm32(.rcx, -1, false);
                const do_div1 = try code.jccRel32(.ne);
                try code.cmpRegImm32(.rax, @bitCast(@as(u32, 0x8000_0000)), false);
                const do_div2 = try code.jccRel32(.ne);
                var after_ovf: usize = 0;
                if (is_rem) {
                    try code.xorRegReg32(.rdx, .rdx);
                    after_ovf = try code.jmpRel32();
                } else {
                    try emitTrapHelperCall(code, stk.vmctx_trap_iovf_fn_field);
                }
                const do_div_off = code.len();
                code.patchRel32(do_div1, do_div_off);
                code.patchRel32(do_div2, do_div_off);
                try code.emitSlice(&.{ 0x99, 0xF7, 0xF9 });
                if (is_rem) code.patchRel32(after_ovf, code.len());
            } else {
                try code.cmpRegImm32(.rcx, -1, true);
                const do_div1 = try code.jccRel32(.ne);
                try code.movRegImm64(.r11, 0x8000_0000_0000_0000);
                try code.cmpRegReg(.rax, .r11, true);
                const do_div2 = try code.jccRel32(.ne);
                var after_ovf: usize = 0;
                if (is_rem) {
                    try code.xorRegReg32(.rdx, .rdx);
                    after_ovf = try code.jmpRel32();
                } else {
                    try emitTrapHelperCall(code, stk.vmctx_trap_iovf_fn_field);
                }
                const do_div_off = code.len();
                code.patchRel32(do_div1, do_div_off);
                code.patchRel32(do_div2, do_div_off);
                try code.emitSlice(&.{ 0x48, 0x99, 0x48, 0xF7, 0xF9 });
                if (is_rem) code.patchRel32(after_ovf, code.len());
            }
        },
        .div_u, .rem_u => {
            try code.xorRegReg32(.rdx, .rdx);
            if (!is64) {
                try code.emitSlice(&.{ 0xF7, 0xF1 });
            } else {
                try code.emitSlice(&.{ 0x48, 0xF7, 0xF1 });
            }
        },
    }

    const res_src: Reg = if (is_rem) .rdx else .rax;
    const dst = try stack.allocReg(code);
    if (!is64) try code.movRegReg32(dst, res_src) else try code.movRegReg(dst, res_src);
    try stack.pushReg(dst, kind);
}

// ── Shifts, Rotates, Bit Counts ─────────────────────────────────────────────

pub const ShiftOp = enum { shl, shr_s, shr_u, rotl, rotr };

pub fn emitIntShift(code: *CodeBuffer, stack: *ValueStack, op: ShiftOp, is64: bool) BaselineError!void {
    const kind: ValKind = if (is64) .i64 else .i32;
    const rhs = try stack.popKind(kind);
    const lhs = try stack.popKind(kind);

    if (!is64 and lhs.loc == .const_i32 and rhs.loc == .const_i32) {
        const a: u32 = @bitCast(lhs.loc.const_i32);
        const s: u5 = @truncate(@as(u32, @bitCast(rhs.loc.const_i32)));
        const r: u32 = switch (op) {
            .shl => a << s,
            .shr_u => a >> s,
            .shr_s => @bitCast(lhs.loc.const_i32 >> s),
            .rotl => std.math.rotl(u32, a, s),
            .rotr => std.math.rotr(u32, a, s),
        };
        try stack.pushConstI32(@bitCast(r));
        return;
    }
    if (is64 and lhs.loc == .const_i64 and rhs.loc == .const_i64) {
        const a: u64 = @bitCast(lhs.loc.const_i64);
        const s: u6 = @truncate(@as(u64, @bitCast(rhs.loc.const_i64)));
        const r: u64 = switch (op) {
            .shl => a << s,
            .shr_u => a >> s,
            .shr_s => @bitCast(lhs.loc.const_i64 >> s),
            .rotl => std.math.rotl(u64, a, s),
            .rotr => std.math.rotr(u64, a, s),
        };
        try stack.pushConstI64(@bitCast(r));
        return;
    }

    const digit: u3 = switch (op) {
        .rotl => 0,
        .rotr => 1,
        .shl => 4,
        .shr_u => 5,
        .shr_s => 7,
    };

    const const_cnt: ?u8 = switch (rhs.loc) {
        .const_i32 => |v| if (!is64) @intCast(@as(u32, @bitCast(v)) & 31) else null,
        .const_i64 => |v| if (is64) @intCast(@as(u64, @bitCast(v)) & 63) else null,
        else => null,
    };

    const rhs_reg_opt: ?Reg = if (rhs.loc == .reg) rhs.loc.reg else null;
    const dst: Reg = if (lhs.loc == .reg) lhs.loc.reg else blk: {
        const r = try stack.allocRegExcluding(code, rhs_reg_opt);
        try stack.loadLocToReg(code, lhs.loc, kind, r);
        break :blk r;
    };

    if (const_cnt) |cnt| {
        if (cnt != 0) try code.shiftRegImm8(digit, dst, cnt, is64) else if (!is64) try code.movRegReg32(dst, dst);
    } else {
        try stack.loadLocToReg(code, rhs.loc, kind, .rcx);
        try code.shiftRegCl(digit, dst, is64);
    }
    try stack.pushReg(dst, kind);
}

pub const BitCountOp = enum { clz, ctz, popcnt };

pub fn emitBitCount(code: *CodeBuffer, stack: *ValueStack, op: BitCountOp, is64: bool) BaselineError!void {
    const kind: ValKind = if (is64) .i64 else .i32;
    const src = try stack.popKind(kind);

    if (!is64 and src.loc == .const_i32) {
        const v: u32 = @bitCast(src.loc.const_i32);
        const r: i32 = switch (op) {
            .clz => @intCast(@clz(v)),
            .ctz => @intCast(@ctz(v)),
            .popcnt => @intCast(@popCount(v)),
        };
        try stack.pushConstI32(r);
        return;
    }
    if (is64 and src.loc == .const_i64) {
        const v: u64 = @bitCast(src.loc.const_i64);
        const r: i64 = switch (op) {
            .clz => @intCast(@clz(v)),
            .ctz => @intCast(@ctz(v)),
            .popcnt => @intCast(@popCount(v)),
        };
        try stack.pushConstI64(r);
        return;
    }

    const dst: Reg = if (src.loc == .reg) src.loc.reg else blk: {
        const r = try stack.allocReg(code);
        try stack.loadLocToReg(code, src.loc, kind, r);
        break :blk r;
    };
    switch (op) {
        .clz => try code.lzcnt(dst, dst, is64),
        .ctz => try code.tzcnt(dst, dst, is64),
        .popcnt => try code.popcnt(dst, dst, is64),
    }
    try stack.pushReg(dst, kind);
}

// ── Integer Comparisons ─────────────────────────────────────────────────────

pub const IntCmpOp = enum { eqz, eq, ne, lt_s, lt_u, gt_s, gt_u, le_s, le_u, ge_s, ge_u };

fn intCmpToCc(op: IntCmpOp) Cc {
    return switch (op) {
        .eqz, .eq => .e,
        .ne => .ne,
        .lt_s => .l,
        .lt_u => .b,
        .gt_s => .g,
        .gt_u => .a,
        .le_s => .le,
        .le_u => .be,
        .ge_s => .ge,
        .ge_u => .ae,
    };
}

fn flipCmpOp(op: IntCmpOp) IntCmpOp {
    return switch (op) {
        .eq => .eq,
        .ne => .ne,
        .lt_s => .gt_s,
        .gt_s => .lt_s,
        .lt_u => .gt_u,
        .gt_u => .lt_u,
        .le_s => .ge_s,
        .ge_s => .le_s,
        .le_u => .ge_u,
        .ge_u => .le_u,
        .eqz => unreachable,
    };
}

pub fn emitIntCmpFlags(code: *CodeBuffer, stack: *ValueStack, op: IntCmpOp, is64: bool) BaselineError!Cc {
    const kind: ValKind = if (is64) .i64 else .i32;
    if (op == .eqz) {
        const v = try stack.popKind(kind);
        const r = if (v.loc == .reg) v.loc.reg else blk: {
            try stack.loadLocToReg(code, v.loc, kind, .rax);
            break :blk .rax;
        };
        try code.testRegReg(r, r, is64);
        return .e;
    }

    var rhs = try stack.popKind(kind);
    var lhs = try stack.popKind(kind);
    var cur_op = op;

    const lhs_is_imm = (!is64 and lhs.loc == .const_i32) or
        (is64 and lhs.loc == .const_i64 and lhs.loc.const_i64 >= std.math.minInt(i32) and lhs.loc.const_i64 <= std.math.maxInt(i32));
    const rhs_is_imm = (!is64 and rhs.loc == .const_i32) or
        (is64 and rhs.loc == .const_i64 and rhs.loc.const_i64 >= std.math.minInt(i32) and rhs.loc.const_i64 <= std.math.maxInt(i32));
    if (lhs_is_imm and !rhs_is_imm) {
        const tmp = lhs;
        lhs = rhs;
        rhs = tmp;
        cur_op = flipCmpOp(cur_op);
    }

    const lreg: Reg = if (lhs.loc == .reg) lhs.loc.reg else blk: {
        try stack.loadLocToReg(code, lhs.loc, kind, .rax);
        break :blk .rax;
    };

    const rhs_imm: ?i32 = switch (rhs.loc) {
        .const_i32 => |v| if (!is64) v else null,
        .const_i64 => |v| if (is64 and v >= std.math.minInt(i32) and v <= std.math.maxInt(i32)) @intCast(v) else null,
        else => null,
    };

    if (rhs_imm) |imm| {
        if (imm == 0 and (cur_op == .eq or cur_op == .ne)) {
            try code.testRegReg(lreg, lreg, is64);
        } else {
            try code.cmpRegImm32(lreg, imm, is64);
        }
        return intCmpToCc(cur_op);
    }

    switch (rhs.loc) {
        .local => |idx| try code.aluRegMem(0x3B, lreg, .rbp, stack.frame.localOffset(idx), is64),
        .spill => |off| try code.aluRegMem(0x3B, lreg, .rbp, off, is64),
        .reg => |rr| try code.cmpRegReg(lreg, rr, is64),
        else => {
            try stack.loadLocToReg(code, rhs.loc, kind, .rcx);
            try code.cmpRegReg(lreg, .rcx, is64);
        },
    }
    return intCmpToCc(cur_op);
}

pub fn emitIntCmp(code: *CodeBuffer, stack: *ValueStack, op: IntCmpOp, is64: bool) BaselineError!void {
    const kind: ValKind = if (is64) .i64 else .i32;
    if (op == .eqz) {
        const top = try stack.peek();
        if (top.kind != kind) return error.InvalidBytecode;
        if (!is64 and top.loc == .const_i32) {
            _ = try stack.popKind(.i32);
            try stack.pushConstI32(@intFromBool(top.loc.const_i32 == 0));
            return;
        }
        if (is64 and top.loc == .const_i64) {
            _ = try stack.popKind(.i64);
            try stack.pushConstI32(@intFromBool(top.loc.const_i64 == 0));
            return;
        }
    } else if (stack.avail() >= 2) {
        const a = stack.entries.items[stack.depth() - 2];
        const b = stack.entries.items[stack.depth() - 1];
        if (!is64 and a.kind == .i32 and b.kind == .i32 and a.loc == .const_i32 and b.loc == .const_i32) {
            _ = try stack.popKind(.i32);
            _ = try stack.popKind(.i32);
            const x = a.loc.const_i32;
            const y = b.loc.const_i32;
            const ux: u32 = @bitCast(x);
            const uy: u32 = @bitCast(y);
            const res: bool = switch (op) {
                .eq => x == y,
                .ne => x != y,
                .lt_s => x < y,
                .lt_u => ux < uy,
                .gt_s => x > y,
                .gt_u => ux > uy,
                .le_s => x <= y,
                .le_u => ux <= uy,
                .ge_s => x >= y,
                .ge_u => ux >= uy,
                .eqz => unreachable,
            };
            try stack.pushConstI32(@intFromBool(res));
            return;
        }
    }

    const cc = try emitIntCmpFlags(code, stack, op, is64);
    try code.setcc(cc, .rax);
    try code.movzxByte(.rax, .rax);
    const dst = try stack.allocReg(code);
    try code.movRegReg32(dst, .rax);
    try stack.pushReg(dst, .i32);
}

// ── Integer Extensions & Wraps ──────────────────────────────────────────────

pub fn emitWrapI64(code: *CodeBuffer, stack: *ValueStack) BaselineError!void {
    const v = try stack.popKind(.i64);
    if (v.loc == .const_i64) {
        try stack.pushConstI32(@truncate(v.loc.const_i64));
        return;
    }
    const dst: Reg = if (v.loc == .reg) v.loc.reg else blk: {
        const r = try stack.allocReg(code);
        try stack.loadLocToReg(code, v.loc, .i32, r);
        break :blk r;
    };
    try code.movRegReg32(dst, dst);
    try stack.pushReg(dst, .i32);
}

pub fn emitExtendI32(code: *CodeBuffer, stack: *ValueStack, signed: bool) BaselineError!void {
    const v = try stack.popKind(.i32);
    if (v.loc == .const_i32) {
        const res: i64 = if (signed) @as(i64, v.loc.const_i32) else @as(i64, @as(u32, @bitCast(v.loc.const_i32)));
        try stack.pushConstI64(res);
        return;
    }
    const dst: Reg = if (v.loc == .reg) v.loc.reg else blk: {
        const r = try stack.allocReg(code);
        try stack.loadLocToReg(code, v.loc, .i32, r);
        break :blk r;
    };
    if (signed) try code.movsxd(dst, dst) else try code.movRegReg32(dst, dst);
    try stack.pushReg(dst, .i64);
}

pub fn emitSignExtendNarrow(code: *CodeBuffer, stack: *ValueStack, bits: u8, is64: bool) BaselineError!void {
    const kind: ValKind = if (is64) .i64 else .i32;
    const v = try stack.popKind(kind);
    const dst: Reg = if (v.loc == .reg) v.loc.reg else blk: {
        const r = try stack.allocReg(code);
        try stack.loadLocToReg(code, v.loc, kind, r);
        break :blk r;
    };
    switch (bits) {
        8 => try code.movsxByte(dst, dst, is64),
        16 => try code.movsxWord(dst, dst, is64),
        32 => try code.movsxd(dst, dst),
        else => unreachable,
    }
    try stack.pushReg(dst, kind);
}

// ── Memory Loads & Stores ───────────────────────────────────────────────────

pub fn emitMemLoad(
    code: *CodeBuffer,
    stack: *ValueStack,
    offset: u32,
    size: u8,
    sign_ext: bool,
    dst_kind: ValKind,
    guard_page: bool,
) BaselineError!void {
    const base = try stack.popKind(.i32);
    const is64 = dst_kind.is64();

    if (guard_page and base.loc == .const_i32) {
        const addr64: u64 = @as(u64, @as(u32, @bitCast(base.loc.const_i32))) + @as(u64, offset);
        if (addr64 <= 0x7FFF_FFFF) {
            const dst = try stack.allocReg(code);
            try code.loadMem(dst, .r15, @intCast(addr64), size, sign_ext, is64);
            try stack.pushReg(dst, dst_kind);
            return;
        }
    }

    if (guard_page and offset <= 0x7FFF_FFFF and base.loc == .reg) {
        // Explicit 32-bit zero-extension before SIB indexing guarantees the
        // effective address stays inside the 4 GiB + 4 GiB guard-page sandbox.
        const idx = base.loc.reg;
        try code.movRegReg32(idx, idx);
        try code.loadMemSib(idx, .r15, idx, @intCast(offset), size, sign_ext, is64);
        try stack.pushReg(idx, dst_kind);
        return;
    }

    try stack.loadLocToReg(code, base.loc, .i32, .rax);
    try code.movRegReg32(.rax, .rax);
    if (!guard_page) {
        try emitMemBoundsCheck(code, @as(u64, offset) + @as(u64, size));
    }
    var disp: i32 = 0;
    if (offset <= 0x7FFF_FFFF) {
        disp = @intCast(offset);
    } else {
        try code.movRegImm64(.r10, offset);
        try code.addRegReg(.rax, .r10, true);
    }
    const dst = try stack.allocReg(code);
    try code.loadMemSib(dst, .r15, .rax, disp, size, sign_ext, is64);
    try stack.pushReg(dst, dst_kind);
}

pub fn emitMemStore(
    code: *CodeBuffer,
    stack: *ValueStack,
    offset: u32,
    size: u8,
    val_kind: ValKind,
    guard_page: bool,
) BaselineError!void {
    const val = try stack.popKind(val_kind);
    const base = try stack.popKind(.i32);

    if (guard_page and base.loc == .const_i32) {
        const addr64: u64 = @as(u64, @as(u32, @bitCast(base.loc.const_i32))) + @as(u64, offset);
        if (addr64 <= 0x7FFF_FFFF) {
            const vreg: Reg = if (val.loc == .reg) val.loc.reg else blk: {
                try stack.loadLocToReg(code, val.loc, val_kind, .rcx);
                break :blk .rcx;
            };
            try code.storeMem(.r15, @intCast(addr64), vreg, size);
            return;
        }
    }

    if (guard_page and offset <= 0x7FFF_FFFF and base.loc == .reg) {
        const idx = base.loc.reg;
        try code.movRegReg32(idx, idx);
        const vreg: Reg = if (val.loc == .reg) val.loc.reg else blk: {
            try stack.loadLocToReg(code, val.loc, val_kind, .rcx);
            break :blk .rcx;
        };
        try code.storeMemSib(.r15, idx, @intCast(offset), vreg, size);
        return;
    }

    try stack.loadLocToReg(code, base.loc, .i32, .rax);
    try code.movRegReg32(.rax, .rax);
    if (!guard_page) {
        try emitMemBoundsCheck(code, @as(u64, offset) + @as(u64, size));
    }
    const vreg: Reg = if (val.loc == .reg) val.loc.reg else blk: {
        try stack.loadLocToReg(code, val.loc, val_kind, .rcx);
        break :blk .rcx;
    };
    var disp: i32 = 0;
    if (offset <= 0x7FFF_FFFF) {
        disp = @intCast(offset);
    } else {
        try code.movRegImm64(.r10, offset);
        try code.addRegReg(.rax, .r10, true);
    }
    try code.storeMemSib(.r15, .rax, disp, vreg, size);
}

// ── Memory Management & Bulk Memory ─────────────────────────────────────────

pub fn emitMemorySize(code: *CodeBuffer, stack: *ValueStack) BaselineError!void {
    const dst = try stack.allocReg(code);
    try code.movRegMem32(dst, .rbx, stk.vmctx_mem_pages_field);
    try stack.pushReg(dst, .i32);
}

pub fn emitMemoryGrow(code: *CodeBuffer, stack: *ValueStack) BaselineError!void {
    const delta = try stack.popKind(.i32);
    try stack.spillCallerSavedBelow(code, stack.depth());
    try stack.loadLocToReg(code, delta.loc, .i32, stk.param_regs[1]);
    try code.movRegReg32(stk.param_regs[1], stk.param_regs[1]);
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegMem64(.rax, .rbx, stk.vmctx_mem_grow_fn_field);
    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    if (shadow > 0) try code.subRegImm32(.rsp, @intCast(shadow), true);
    try code.callReg(.rax);
    if (shadow > 0) try code.addRegImm32(.rsp, @intCast(shadow), true);
    try code.movRegMem64(.r15, .rbx, stk.vmctx_membase_field);
    const dst = try stack.allocReg(code);
    try code.movRegReg32(dst, .rax);
    try stack.pushReg(dst, .i32);
}

pub fn emitMemoryBulk3(code: *CodeBuffer, stack: *ValueStack, helper_field: i32) BaselineError!void {
    const len_e = try stack.popKind(.i32);
    const arg2_e = try stack.popKind(.i32);
    const dst_e = try stack.popKind(.i32);
    try stack.spillCallerSavedBelow(code, stack.depth());
    const entries = [_]StackEntry{ dst_e, arg2_e, len_e };
    try emitParallelArgMoves(code, stack, &entries, 3);
    try code.movRegReg32(stk.param_regs[1], stk.param_regs[1]);
    try code.movRegReg32(stk.param_regs[2], stk.param_regs[2]);
    try code.movRegReg32(stk.param_regs[3], stk.param_regs[3]);
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegMem64(.rax, .rbx, helper_field);
    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    if (shadow > 0) try code.subRegImm32(.rsp, @intCast(shadow), true);
    try code.callReg(.rax);
    if (shadow > 0) try code.addRegImm32(.rsp, @intCast(shadow), true);
}

pub fn emitMemoryOrTableInit(code: *CodeBuffer, stack: *ValueStack, seg_idx: u32, idx_hi: u32, helper_field: i32) BaselineError!void {
    const len_e = try stack.popKind(.i32);
    const src_e = try stack.popKind(.i32);
    const dst_e = try stack.popKind(.i32);
    try stack.spillCallerSavedBelow(code, stack.depth());

    try stack.loadLocToReg(code, len_e.loc, .i32, .rax);
    try code.movRegReg32(.rax, .rax);
    try stack.loadLocToReg(code, src_e.loc, .i32, .r11);
    try code.movRegReg32(.r11, .r11);
    try code.shiftRegImm8(4, .r11, 32, true);
    try stack.loadLocToReg(code, dst_e.loc, .i32, .r10);
    try code.movRegReg32(.r10, .r10);
    try code.orRegReg(.r10, .r11, true);

    try code.movRegReg(stk.param_regs[3], .rax);
    try code.movRegReg(stk.param_regs[2], .r10);
    const packed_sm: u64 = @as(u64, seg_idx) | (@as(u64, idx_hi) << 32);
    try code.movRegImm64(stk.param_regs[1], packed_sm);
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegMem64(.rax, .rbx, helper_field);
    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    if (shadow > 0) try code.subRegImm32(.rsp, @intCast(shadow), true);
    try code.callReg(.rax);
    if (shadow > 0) try code.addRegImm32(.rsp, @intCast(shadow), true);
}

pub fn emitDropSeg(code: *CodeBuffer, stack: *ValueStack, seg_idx: u32, helper_field: i32) BaselineError!void {
    try stack.spillCallerSavedBelow(code, stack.depth());
    try code.movRegImm32Zero(stk.param_regs[1], seg_idx);
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegMem64(.rax, .rbx, helper_field);
    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    if (shadow > 0) try code.subRegImm32(.rsp, @intCast(shadow), true);
    try code.callReg(.rax);
    if (shadow > 0) try code.addRegImm32(.rsp, @intCast(shadow), true);
}

// ── Globals, Tables, References, Select ─────────────────────────────────────

/// Load the address of a global into r10, and return the offset that is left.
fn emitGlobalAddress(code: *CodeBuffer, global_offsets: []const GlobalSlot, idx: u32) BaselineError!i32 {
    if (idx >= global_offsets.len) return error.BaselineUnsupported;
    const slot = global_offsets[idx];
    const off: i32 = @intCast(slot.offset());
    try code.movRegMem64(.r10, .rbx, stk.vmctx_globals_field);
    if (slot.kind != .address) return off;
    try code.movRegMem64(.r10, .r10, off);
    return 0;
}

pub fn emitGlobalGet(code: *CodeBuffer, stack: *ValueStack, global_offsets: []const GlobalSlot, idx: u32, kind: ValKind) BaselineError!void {
    const off = try emitGlobalAddress(code, global_offsets, idx);
    const dst = try stack.allocReg(code);
    if (kind.is64()) try code.movRegMem64(dst, .r10, off) else try code.movRegMem32(dst, .r10, off);
    try stack.pushReg(dst, kind);
}

pub fn emitGlobalSet(code: *CodeBuffer, stack: *ValueStack, global_offsets: []const GlobalSlot, idx: u32, kind: ValKind) BaselineError!void {
    const val = try stack.popKind(kind);
    const off = try emitGlobalAddress(code, global_offsets, idx);
    try stack.storeLocToMem(code, .r10, off, val.loc, kind, .rax);
}

pub fn emitTableSize(code: *CodeBuffer, stack: *ValueStack, table_idx: u32) BaselineError!void {
    try code.movRegMem64(.r10, .rbx, stk.vmctx_tables_info_field);
    const len_off: i32 = @as(i32, @intCast(table_idx)) * stk.table_info_stride + stk.table_info_len_off;
    const dst = try stack.allocReg(code);
    try code.movRegMem32(dst, .r10, len_off);
    try stack.pushReg(dst, .i32);
}

pub fn emitTableGet(code: *CodeBuffer, stack: *ValueStack, table_idx: u32, elem_kind: ValKind) BaselineError!void {
    const idx = try stack.popKind(.i32);
    try stack.loadLocToReg(code, idx.loc, .i32, .rax);
    try code.movRegReg32(.rax, .rax);
    try code.movRegMem64(.r10, .rbx, stk.vmctx_tables_info_field);
    const len_off: i32 = @as(i32, @intCast(table_idx)) * stk.table_info_stride + stk.table_info_len_off;
    try code.aluRegMem(0x3B, .rax, .r10, len_off, false);
    const ok_j = try code.jccRel32(.b);
    try emitTrapHelperCall(code, stk.vmctx_trap_unreachable_fn_field);
    code.patchRel32(ok_j, code.len());
    const ptr_off: i32 = @as(i32, @intCast(table_idx)) * stk.table_info_stride + stk.table_info_reference_backing_off;
    try code.movRegMem64(.r10, .r10, ptr_off);
    try code.shiftRegImm8(4, .rax, 3, true);
    try code.addRegReg(.r10, .rax, true);
    const dst = try stack.allocReg(code);
    try code.movRegMem64(dst, .r10, 0);
    try stack.pushReg(dst, elem_kind);
}

pub fn emitTableSet(code: *CodeBuffer, stack: *ValueStack, table_idx: u32, elem_kind: ValKind) BaselineError!void {
    const val = try stack.popKind(elem_kind);
    const idx = try stack.popKind(.i32);
    try stack.spillCallerSavedBelow(code, stack.depth());
    try stack.loadLocToReg(code, val.loc, elem_kind, .r11);
    try stack.loadLocToReg(code, idx.loc, .i32, .rax);
    try code.movRegReg32(.rax, .rax);
    try code.movRegReg(stk.param_regs[3], .r11);
    try code.movRegReg(stk.param_regs[2], .rax);
    try code.movRegImm32Zero(stk.param_regs[1], table_idx);
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegMem64(.rax, .rbx, stk.vmctx_table_set_fn_field);
    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    if (shadow > 0) try code.subRegImm32(.rsp, @intCast(shadow), true);
    try code.callReg(.rax);
    if (shadow > 0) try code.addRegImm32(.rsp, @intCast(shadow), true);
}

pub fn emitTableGrow(code: *CodeBuffer, stack: *ValueStack, table_idx: u32, elem_kind: ValKind) BaselineError!void {
    const delta = try stack.popKind(.i32);
    const init_val = try stack.popKind(elem_kind);
    try stack.spillCallerSavedBelow(code, stack.depth());
    try stack.loadLocToReg(code, delta.loc, .i32, .r11);
    try code.movRegReg32(.r11, .r11);
    try stack.loadLocToReg(code, init_val.loc, elem_kind, .rax);
    try code.movRegImm32Zero(stk.param_regs[3], table_idx);
    try code.movRegReg(stk.param_regs[2], .r11);
    try code.movRegReg(stk.param_regs[1], .rax);
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegMem64(.rax, .rbx, stk.vmctx_table_grow_fn_field);
    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    if (shadow > 0) try code.subRegImm32(.rsp, @intCast(shadow), true);
    try code.callReg(.rax);
    if (shadow > 0) try code.addRegImm32(.rsp, @intCast(shadow), true);
    const dst = try stack.allocReg(code);
    try code.movRegReg32(dst, .rax);
    try stack.pushReg(dst, .i32);
}

pub fn emitTableFill(code: *CodeBuffer, stack: *ValueStack, table_idx: u32, elem_kind: ValKind) BaselineError!void {
    const len = try stack.popKind(.i32);
    const val = try stack.popKind(elem_kind);
    const offset = try stack.popKind(.i32);
    try stack.spillCallerSavedBelow(code, stack.depth());
    const entries = [_]StackEntry{ offset, val, len };
    try emitParallelArgMoves(code, stack, &entries, 3);
    try code.movRegReg32(stk.param_regs[1], stk.param_regs[1]);
    try code.movRegReg32(stk.param_regs[3], stk.param_regs[3]);
    try code.movRegImm32Zero(.r10, table_idx);
    try code.shiftRegImm8(4, .r10, 32, true);
    try code.orRegReg(stk.param_regs[1], .r10, true);
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegMem64(.rax, .rbx, stk.vmctx_table_fill_fn_field);
    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    if (shadow > 0) try code.subRegImm32(.rsp, @intCast(shadow), true);
    try code.callReg(.rax);
    if (shadow > 0) try code.addRegImm32(.rsp, @intCast(shadow), true);
}

pub fn emitRefFunc(code: *CodeBuffer, stack: *ValueStack, func_idx: u32) BaselineError!void {
    try code.movRegMem64(.r10, .rbx, stk.vmctx_funcref_ptrs_field);
    const dst = try stack.allocReg(code);
    try code.movRegMem64(dst, .r10, @intCast(@as(u64, func_idx) * 8));
    try stack.pushReg(dst, .funcref);
}

pub fn emitRefIsNull(code: *CodeBuffer, stack: *ValueStack) BaselineError!void {
    const v = try stack.popRef();
    const r = if (v.loc == .reg) v.loc.reg else blk: {
        try stack.loadLocToReg(code, v.loc, v.kind, .rax);
        break :blk .rax;
    };
    try code.testRegReg(r, r, true);
    try code.setcc(.e, .rax);
    try code.movzxByte(.rax, .rax);
    const dst = try stack.allocReg(code);
    try code.movRegReg32(dst, .rax);
    try stack.pushReg(dst, .i32);
}

pub fn emitSelect(code: *CodeBuffer, stack: *ValueStack, expected_kind: ?ValKind) BaselineError!void {
    const cond = try stack.popKind(.i32);
    const if_false = try stack.pop();
    const if_true = try stack.pop();
    if (if_true.kind != if_false.kind) return error.InvalidBytecode;
    if (expected_kind) |ek| {
        if (if_true.kind != ek) return error.InvalidBytecode;
    } else if (if_true.kind.isRef()) {
        // Untyped `select` (0x1B) is only valid for numeric types in WebAssembly.
        return error.InvalidBytecode;
    }
    const kind = if_true.kind;
    const is64 = kind.is64();

    try stack.loadLocToReg(code, if_true.loc, kind, .r10);
    try stack.loadLocToReg(code, if_false.loc, kind, .r11);
    const creg: Reg = if (cond.loc == .reg) cond.loc.reg else blk: {
        try stack.loadLocToReg(code, cond.loc, .i32, .rax);
        break :blk .rax;
    };
    try code.testRegReg(creg, creg, false);
    const dst = try stack.allocReg(code);
    if (is64) {
        try code.movRegReg(dst, .r11);
        try code.cmovcc(.ne, dst, .r10, true);
    } else {
        try code.movRegReg32(dst, .r11);
        try code.cmovcc(.ne, dst, .r10, false);
    }
    try stack.pushReg(dst, kind);
}

// ── Function Calls & Multi-Value Return ─────────────────────────────────────

fn emitParallelArgMoves(
    code: *CodeBuffer,
    stack: *const ValueStack,
    args: []const StackEntry,
    max_reg_args: u32,
) !void {
    const Move = struct { src: Reg, dst: Reg, active: bool };
    var moves: [6]Move = undefined;
    for (0..max_reg_args) |i| {
        const target = stk.param_regs[i + 1];
        if (args[i].loc == .reg and args[i].loc.reg != target) {
            moves[i] = .{ .src = args[i].loc.reg, .dst = target, .active = true };
        } else {
            moves[i] = .{ .src = target, .dst = target, .active = false };
        }
    }

    while (true) {
        var progress = false;
        for (0..max_reg_args) |k| {
            if (!moves[k].active) continue;
            var blocked = false;
            for (0..max_reg_args) |m| {
                if (m != k and moves[m].active and moves[m].src == moves[k].dst) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                try code.movRegReg(moves[k].dst, moves[k].src);
                moves[k].active = false;
                progress = true;
            }
        }
        var any = false;
        for (0..max_reg_args) |p| {
            if (moves[p].active) {
                any = true;
                break;
            }
        }
        if (!any) break;
        if (!progress) {
            var first: usize = 0;
            while (first < max_reg_args and !moves[first].active) : (first += 1) {}
            const old = moves[first].src;
            try code.movRegReg(.r10, old);
            for (0..max_reg_args) |u| {
                if (moves[u].active and moves[u].src == old) moves[u].src = .r10;
            }
        }
    }

    for (0..max_reg_args) |i| {
        if (args[i].loc != .reg) {
            try stack.loadLocToReg(code, args[i].loc, args[i].kind, stk.param_regs[i + 1]);
        }
    }
}

pub const CallTarget = union(enum) {
    direct: struct { func_idx: u32, import_count: u32, lowering: LocalCallLowering },
    indirect_r11: void,
};

pub fn emitCallCommon(
    code: *CodeBuffer,
    stack: *ValueStack,
    ft: types.FuncType,
    target: CallTarget,
    call_patches: *std.ArrayList(CallPatch),
    uses_memory: bool,
) BaselineError!void {
    const n_args: u32 = @intCast(ft.params.len);
    const n_res: u32 = @intCast(ft.results.len);
    if (n_res > stk.max_multi_results) return error.BaselineUnsupported;

    var res_kinds: [stk.max_multi_results]ValKind = undefined;
    for (ft.results, 0..) |rt, i| res_kinds[i] = try stk.valTypeToKind(rt);

    const args = try stack.popParams(ft.params);

    try stack.spillCallerSavedBelow(code, stack.depth());

    const has_hrp = n_res > 1;
    const max_reg_slots: u32 = @as(u32, @intCast(stk.param_regs.len)) - 1;
    const hrp_in_reg = has_hrp and (n_args < max_reg_slots);
    const max_reg_args: u32 = @min(n_args, max_reg_slots);
    const extra_stack_args: u32 = n_args - max_reg_args;
    const hrp_on_stack = has_hrp and !hrp_in_reg;
    const hrp_stack_idx: u32 = if (hrp_on_stack) n_args - max_reg_slots else 0;
    const total_stack_args: u32 = extra_stack_args + @as(u32, if (hrp_on_stack) 1 else 0);
    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    const stack_need: u32 = shadow + total_stack_args * 8;
    // Bounded by `max_baseline_frame_bytes`: the frame has a slot per argument.
    const stack_adjust: u32 = (stack_need + 15) & ~@as(u32, 15);

    if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust), true);

    for (0..extra_stack_args) |j| {
        const ae = args[max_reg_args + j];
        try stack.storeLocToMem(code, .rsp, @intCast(shadow + j * 8), ae.loc, ae.kind, .r10);
    }

    try emitParallelArgMoves(code, stack, args, max_reg_args);

    if (has_hrp) {
        const scratch_off = stack.frame.callHrpScratchOffset();
        if (hrp_in_reg) {
            try code.leaRegMem(stk.param_regs[1 + n_args], .rbp, scratch_off);
        } else {
            try code.leaRegMem(.r10, .rbp, scratch_off);
            try code.movMemReg64(.rsp, @intCast(shadow + hrp_stack_idx * 8), .r10);
        }
    }

    try code.movRegReg(stk.param_regs[0], .rbx);

    switch (target) {
        .direct => |d| {
            if (d.func_idx < d.import_count) {
                try code.movRegMem64(.r11, .rbx, stk.vmctx_host_functions_field);
                try code.movRegMem64(.r11, .r11, @intCast(@as(u64, d.func_idx) * 8));
                try code.callReg(.r11);
            } else if (d.lowering == .via_funcptrs) {
                try code.movRegMem64(.r11, .rbx, stk.vmctx_funcptrs_field);
                try code.movRegMem64(.r11, .r11, @intCast(@as(u64, d.func_idx) * 8));
                try code.callReg(.r11);
            } else {
                const patch_off = try code.callRel32();
                try call_patches.append(code.allocator, .{
                    .patch_offset = patch_off,
                    .target_func_idx = d.func_idx - d.import_count,
                });
            }
        },
        .indirect_r11 => try code.callReg(.r11),
    }

    if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust), true);
    if (uses_memory) try code.movRegMem64(.r15, .rbx, stk.vmctx_membase_field);

    if (n_res > 0) {
        const dst0 = try stack.allocReg(code);
        if (res_kinds[0].is64()) try code.movRegReg(dst0, .rax) else try code.movRegReg32(dst0, .rax);
        try stack.pushReg(dst0, res_kinds[0]);

        if (n_res > 1) {
            const scratch_off = stack.frame.callHrpScratchOffset();
            for (1..n_res) |ri| {
                const r_dst = try stack.allocReg(code);
                const off: i32 = scratch_off + @as(i32, @intCast((ri - 1) * 8));
                if (res_kinds[ri].is64()) try code.movRegMem64(r_dst, .rbp, off) else try code.movRegMem32(r_dst, .rbp, off);
                try stack.pushReg(r_dst, res_kinds[ri]);
            }
        }
    }
}

fn emitCallIndirectSigCheck(code: *CodeBuffer, type_idx: u32, table_idx: u32) !void {
    if (table_idx == 0) {
        try code.movRegMem64(.rcx, .rbx, stk.vmctx_func_table_type_backing_field);
    } else {
        const tb_off: i32 = @as(i32, @intCast(table_idx)) * stk.table_info_stride + stk.table_info_type_backing_off;
        try code.movRegMem64(.rcx, .r11, tb_off);
    }
    try code.movRegMem64(.r11, .rbx, stk.vmctx_sig_table_field);
    try code.movRegMem32(.r11, .r11, @intCast(@as(u64, type_idx) * 4));
    try code.emitSlice(&.{ 0x44, 0x3B, 0x1C, 0x81 });
    const ok_j = try code.jccRel32(.e);
    try emitTrapHelperCall(code, stk.vmctx_trap_unreachable_fn_field);
    code.patchRel32(ok_j, code.len());
}

pub fn emitCallIndirect(
    code: *CodeBuffer,
    stack: *ValueStack,
    ft: types.FuncType,
    type_idx: u32,
    table_idx: u32,
    call_patches: *std.ArrayList(CallPatch),
    uses_memory: bool,
) BaselineError!void {
    const idx = try stack.popKind(.i32);
    try stack.loadLocToReg(code, idx.loc, .i32, .rax);
    try code.movRegReg32(.rax, .rax);

    if (table_idx == 0) {
        try code.aluRegMem(0x3B, .rax, .rbx, stk.vmctx_func_table_len_field, false);
        const ok_j = try code.jccRel32(.b);
        try emitTrapHelperCall(code, stk.vmctx_trap_unreachable_fn_field);
        code.patchRel32(ok_j, code.len());

        try emitCallIndirectSigCheck(code, type_idx, 0);
        try code.movRegMem64(.r10, .rbx, stk.vmctx_func_table_field);
    } else {
        try code.movRegMem64(.r11, .rbx, stk.vmctx_tables_info_field);
        const len_off: i32 = @as(i32, @intCast(table_idx)) * stk.table_info_stride + stk.table_info_len_off;
        try code.aluRegMem(0x3B, .rax, .r11, len_off, false);
        const ok_j = try code.jccRel32(.b);
        try emitTrapHelperCall(code, stk.vmctx_trap_unreachable_fn_field);
        code.patchRel32(ok_j, code.len());

        try emitCallIndirectSigCheck(code, type_idx, table_idx);
        try code.movRegMem64(.r11, .rbx, stk.vmctx_tables_info_field);
        const ptr_off: i32 = @as(i32, @intCast(table_idx)) * stk.table_info_stride + stk.table_info_ptr_off;
        try code.movRegMem64(.r10, .r11, ptr_off);
    }

    try code.emitSlice(&.{ 0x4D, 0x8B, 0x1C, 0xC2 }); // mov r11, [r10 + rax*8]
    try code.testRegReg(.r11, .r11, true);
    const nn_j = try code.jccRel32(.ne);
    try emitTrapHelperCall(code, stk.vmctx_trap_unreachable_fn_field);
    code.patchRel32(nn_j, code.len());

    try emitCallCommon(code, stack, ft, .indirect_r11, call_patches, uses_memory);
}

pub fn emitReturnEpilogue(
    code: *CodeBuffer,
    stack: *const ValueStack,
    result_kinds: []const ValKind,
) BaselineError!void {
    try stack.expectTopKinds(result_kinds);
    if (result_kinds.len > 0) {
        const base = stack.depth() - result_kinds.len;
        if (result_kinds.len > 1) {
            try code.movRegMem64(.r11, .rbp, stack.frame.hrpSaveOffset());
            for (1..result_kinds.len) |ri| {
                const entry = stack.entries.items[base + ri];
                const off: i32 = @intCast((ri - 1) * 8);
                try stack.storeLocToMem(code, .r11, off, entry.loc, result_kinds[ri], .rcx);
            }
        }
        const first = stack.entries.items[base];
        try stack.loadLocToReg(code, first.loc, result_kinds[0], .rax);
    }
    try emitFrameTeardown(code);
}

/// Restore the callee-saved registers, pop the frame and return, leaving `rax`
/// (the first result) untouched. Valid at any `rsp` inside the frame.
pub fn emitFrameTeardown(code: *CodeBuffer) !void {
    try code.leaRegMem(.rsp, .rbp, -@as(i32, @intCast(stk.callee_save_bytes)));
    var i: usize = stk.callee_saved_regs.len;
    while (i > 0) {
        i -= 1;
        try code.popReg(stk.callee_saved_regs[i]);
    }
    try code.popReg(.rbp);
    try code.ret();
}
