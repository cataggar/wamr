//! Floating-point arithmetic, comparisons, and float<->int conversion emitters
//! for the x86-64 single-pass baseline JIT.

const std = @import("std");
const builtin = @import("builtin");
const emit = @import("x86_64_emit.zig");
const stk = @import("x86_64_stack.zig");

const Reg = emit.Reg;
const Cc = emit.Cc;
const CodeBuffer = emit.CodeBuffer;
const ValueStack = stk.ValueStack;
const ValKind = stk.ValKind;
const BaselineError = stk.BaselineError;

pub const FloatBinOp = enum { add, sub, mul, div, min, max, copysign };
pub const FloatUnOp = enum { abs, neg, ceil, floor, trunc, nearest, sqrt };
pub const FloatCmpOp = enum { eq, ne, lt, gt, le, ge };

fn emitTrapIvc(code: *CodeBuffer) !void {
    if (comptime builtin.os.tag == .windows) {
        try code.subRegImm32(.rsp, 32, true);
    }
    try code.movRegReg(stk.param_regs[0], .rbx);
    try code.movRegMem64(.rax, stk.param_regs[0], stk.vmctx_trap_ivc_fn_field);
    try code.callReg(.rax);
}

fn emitSkipIvcOnCond(code: *CodeBuffer, cc: Cc) !void {
    const skip = try code.jccRel32(cc);
    try emitTrapIvc(code);
    code.patchRel32(skip, code.len());
}

pub fn emitFloatUnOp(code: *CodeBuffer, stack: *ValueStack, op: FloatUnOp, is_f32: bool) BaselineError!void {
    const kind: ValKind = if (is_f32) .f32 else .f64;
    const v = try stack.popKind(kind);
    const dst: Reg = if (v.loc == .reg) v.loc.reg else blk: {
        const r = try stack.allocReg(code);
        try stack.loadLocToReg(code, v.loc, kind, r);
        break :blk r;
    };
    switch (op) {
        .neg => {
            if (is_f32) {
                try code.movRegImm32Zero(.r10, 0x8000_0000);
                try code.xorRegReg(dst, .r10, false);
            } else {
                try code.movRegImm64(.r10, 0x8000_0000_0000_0000);
                try code.xorRegReg(dst, .r10, true);
            }
        },
        .abs => {
            if (is_f32) {
                try code.movRegImm32Zero(.r10, 0x7FFF_FFFF);
                try code.andRegReg(dst, .r10, false);
            } else {
                try code.movRegImm64(.r10, 0x7FFF_FFFF_FFFF_FFFF);
                try code.andRegReg(dst, .r10, true);
            }
        },
        .sqrt => {
            if (is_f32) {
                try code.movdToXmm(0, dst);
                try code.sseBin(0x51, true, 0, 0);
                try code.movdFromXmm(dst, 0);
            } else {
                try code.movqToXmm(0, dst);
                try code.sseBin(0x51, false, 0, 0);
                try code.movqFromXmm(dst, 0);
            }
        },
        .ceil, .floor, .trunc, .nearest => {
            const mode: u8 = switch (op) {
                .nearest => 0x08,
                .floor => 0x09,
                .ceil => 0x0A,
                .trunc => 0x0B,
                else => unreachable,
            };
            if (is_f32) {
                try code.movdToXmm(0, dst);
                try code.roundScalar(true, mode);
                try code.movdFromXmm(dst, 0);
            } else {
                try code.movqToXmm(0, dst);
                try code.roundScalar(false, mode);
                try code.movqFromXmm(dst, 0);
            }
        },
    }
    try stack.pushReg(dst, kind);
}

pub fn emitFloatBinOp(code: *CodeBuffer, stack: *ValueStack, op: FloatBinOp, is_f32: bool) BaselineError!void {
    const kind: ValKind = if (is_f32) .f32 else .f64;
    const rhs = try stack.popKind(kind);
    const lhs = try stack.popKind(kind);

    switch (op) {
        .add, .sub, .mul, .div => {
            const sse_op: u8 = switch (op) {
                .add => 0x58,
                .sub => 0x5C,
                .mul => 0x59,
                .div => 0x5E,
                else => unreachable,
            };
            const rhs_reg_opt: ?Reg = if (rhs.loc == .reg) rhs.loc.reg else null;
            const lreg: Reg = if (lhs.loc == .reg) lhs.loc.reg else blk: {
                try stack.loadLocToReg(code, lhs.loc, kind, .rax);
                break :blk .rax;
            };
            const rreg: Reg = if (rhs_reg_opt) |r| r else blk: {
                try stack.loadLocToReg(code, rhs.loc, kind, .rcx);
                break :blk .rcx;
            };
            if (is_f32) {
                try code.movdToXmm(0, lreg);
                try code.movdToXmm(1, rreg);
                try code.sseBin(sse_op, true, 0, 1);
            } else {
                try code.movqToXmm(0, lreg);
                try code.movqToXmm(1, rreg);
                try code.sseBin(sse_op, false, 0, 1);
            }
            const dst: Reg = if (lhs.loc == .reg) lhs.loc.reg else try stack.allocReg(code);
            if (is_f32) try code.movdFromXmm(dst, 0) else try code.movqFromXmm(dst, 0);
            try stack.pushReg(dst, kind);
        },
        .copysign => {
            try stack.loadLocToReg(code, rhs.loc, kind, .rcx);
            try stack.loadLocToReg(code, lhs.loc, kind, .rax);
            if (is_f32) {
                try code.movRegImm32Zero(.r10, 0x7FFF_FFFF);
                try code.andRegReg(.rax, .r10, false);
                try code.movRegImm32Zero(.r10, 0x8000_0000);
                try code.andRegReg(.rcx, .r10, false);
                try code.orRegReg(.rax, .rcx, false);
            } else {
                try code.movRegImm64(.r10, 0x7FFF_FFFF_FFFF_FFFF);
                try code.andRegReg(.rax, .r10, true);
                try code.movRegImm64(.r10, 0x8000_0000_0000_0000);
                try code.andRegReg(.rcx, .r10, true);
                try code.orRegReg(.rax, .rcx, true);
            }
            const dst = try stack.allocReg(code);
            if (is_f32) try code.movRegReg32(dst, .rax) else try code.movRegReg(dst, .rax);
            try stack.pushReg(dst, kind);
        },
        .min, .max => {
            try stack.loadLocToReg(code, rhs.loc, kind, .rcx);
            try stack.loadLocToReg(code, lhs.loc, kind, .rax);
            const is_min = (op == .min);
            const sse_op: u8 = if (is_min) 0x5D else 0x5F;
            if (is_f32) {
                try code.movRegReg32(.r10, .rax);
                try code.andRegImm32(.r10, 0x7FFF_FFFF, false);
                try code.cmpRegImm32(.r10, 0x7F80_0000, false);
                const nan1 = try code.jccRel32(.a);
                try code.movRegReg32(.r10, .rcx);
                try code.andRegImm32(.r10, 0x7FFF_FFFF, false);
                try code.cmpRegImm32(.r10, 0x7F80_0000, false);
                const nan2 = try code.jccRel32(.a);
                try code.movdToXmm(0, .rax);
                try code.movdToXmm(1, .rcx);
                try code.ucomi(true, 0, 1);
                const eq_j = try code.jccRel32(.e);
                try code.sseBin(sse_op, true, 0, 1);
                try code.movdFromXmm(.rax, 0);
                const done1 = try code.jmpRel32();
                code.patchRel32(eq_j, code.len());
                if (is_min) try code.orRegReg(.rax, .rcx, false) else try code.andRegReg(.rax, .rcx, false);
                const done2 = try code.jmpRel32();
                const nan_off = code.len();
                code.patchRel32(nan1, nan_off);
                code.patchRel32(nan2, nan_off);
                try code.movRegImm32Zero(.rax, 0x7FC0_0000);
                const done_off = code.len();
                code.patchRel32(done1, done_off);
                code.patchRel32(done2, done_off);
            } else {
                try code.movRegImm64(.r11, 0x7FFF_FFFF_FFFF_FFFF);
                try code.movRegImm64(.r10, 0x7FF0_0000_0000_0000);
                try code.andRegReg(.r11, .rax, true);
                try code.cmpRegReg(.r11, .r10, true);
                const nan1 = try code.jccRel32(.a);
                try code.movRegImm64(.r11, 0x7FFF_FFFF_FFFF_FFFF);
                try code.andRegReg(.r11, .rcx, true);
                try code.cmpRegReg(.r11, .r10, true);
                const nan2 = try code.jccRel32(.a);
                try code.movqToXmm(0, .rax);
                try code.movqToXmm(1, .rcx);
                try code.ucomi(false, 0, 1);
                const eq_j = try code.jccRel32(.e);
                try code.sseBin(sse_op, false, 0, 1);
                try code.movqFromXmm(.rax, 0);
                const done1 = try code.jmpRel32();
                code.patchRel32(eq_j, code.len());
                if (is_min) try code.orRegReg(.rax, .rcx, true) else try code.andRegReg(.rax, .rcx, true);
                const done2 = try code.jmpRel32();
                const nan_off = code.len();
                code.patchRel32(nan1, nan_off);
                code.patchRel32(nan2, nan_off);
                try code.movRegImm64(.rax, 0x7FF8_0000_0000_0000);
                const done_off = code.len();
                code.patchRel32(done1, done_off);
                code.patchRel32(done2, done_off);
            }
            const dst = try stack.allocReg(code);
            if (is_f32) try code.movRegReg32(dst, .rax) else try code.movRegReg(dst, .rax);
            try stack.pushReg(dst, kind);
        },
    }
}

pub fn emitFloatCmp(code: *CodeBuffer, stack: *ValueStack, op: FloatCmpOp, is_f32: bool) BaselineError!void {
    const kind: ValKind = if (is_f32) .f32 else .f64;
    const rhs = try stack.popKind(kind);
    const lhs = try stack.popKind(kind);

    try stack.loadLocToReg(code, rhs.loc, kind, .rcx);
    try stack.loadLocToReg(code, lhs.loc, kind, .rax);
    if (is_f32) {
        try code.movdToXmm(0, .rax);
        try code.movdToXmm(1, .rcx);
    } else {
        try code.movqToXmm(0, .rax);
        try code.movqToXmm(1, .rcx);
    }
    try code.ucomi(is_f32, 0, 1);
    switch (op) {
        .eq => {
            try code.setcc(.e, .rax);
            try code.setcc(.np, .r11);
            try code.andRegReg(.rax, .r11, false);
        },
        .ne => {
            try code.setcc(.ne, .rax);
            try code.setcc(.p, .r11);
            try code.orRegReg(.rax, .r11, false);
        },
        .lt => {
            try code.setcc(.b, .rax);
            try code.setcc(.np, .r11);
            try code.andRegReg(.rax, .r11, false);
        },
        .gt => try code.setcc(.a, .rax),
        .le => {
            try code.setcc(.be, .rax);
            try code.setcc(.np, .r11);
            try code.andRegReg(.rax, .r11, false);
        },
        .ge => try code.setcc(.ae, .rax),
    }
    try code.movzxByte(.rax, .rax);
    const dst = try stack.allocReg(code);
    try code.movRegReg32(dst, .rax);
    try stack.pushReg(dst, .i32);
}

fn emitTruncRangeCheck(code: *CodeBuffer, dst_is_i32: bool, is_signed: bool, is_f32: bool) !void {
    try code.ucomi(is_f32, 0, 0);
    try emitSkipIvcOnCond(code, .np);

    const MinInfo = struct { bits: u64, inclusive: bool };
    const min_info: MinInfo = if (is_signed) blk: {
        if (dst_is_i32) {
            break :blk if (is_f32) .{ .bits = 0xCF00_0000, .inclusive = false } else .{ .bits = 0xC1E0_0000_0020_0000, .inclusive = true };
        } else {
            break :blk if (is_f32) .{ .bits = 0xDF00_0000, .inclusive = false } else .{ .bits = 0xC3E0_0000_0000_0000, .inclusive = false };
        }
    } else if (is_f32) .{ .bits = 0xBF80_0000, .inclusive = true } else .{ .bits = 0xBFF0_0000_0000_0000, .inclusive = true };

    if (is_f32) {
        try code.movRegImm32Zero(.r11, @truncate(min_info.bits));
        try code.movdToXmm(1, .r11);
    } else {
        try code.movRegImm64(.r11, min_info.bits);
        try code.movqToXmm(1, .r11);
    }
    try code.ucomi(is_f32, 0, 1);
    try emitSkipIvcOnCond(code, if (min_info.inclusive) .a else .ae);

    const max_bits: u64 = if (is_signed) blk: {
        if (dst_is_i32) break :blk if (is_f32) @as(u64, 0x4F00_0000) else 0x41E0_0000_0000_0000;
        break :blk if (is_f32) @as(u64, 0x5F00_0000) else 0x43E0_0000_0000_0000;
    } else blk: {
        if (dst_is_i32) break :blk if (is_f32) @as(u64, 0x4F80_0000) else 0x41F0_0000_0000_0000;
        break :blk if (is_f32) @as(u64, 0x5F80_0000) else 0x43F0_0000_0000_0000;
    };

    if (is_f32) {
        try code.movRegImm32Zero(.r11, @truncate(max_bits));
        try code.movdToXmm(1, .r11);
    } else {
        try code.movRegImm64(.r11, max_bits);
        try code.movqToXmm(1, .r11);
    }
    try code.ucomi(is_f32, 0, 1);
    try emitSkipIvcOnCond(code, .b);
}

fn emitUnsignedI64TruncFromXmm0(code: *CodeBuffer, is_f32: bool) !void {
    const split_bits: u64 = if (is_f32) 0x5F00_0000 else 0x43E0_0000_0000_0000;
    if (is_f32) {
        try code.movRegImm32Zero(.r11, @truncate(split_bits));
        try code.movdToXmm(1, .r11);
    } else {
        try code.movRegImm64(.r11, split_bits);
        try code.movqToXmm(1, .r11);
    }
    try code.ucomi(is_f32, 0, 1);
    const direct_j = try code.jccRel32(.b);
    try code.sseBin(0x5C, is_f32, 0, 1);
    try code.cvttToInt(.rax, 0, is_f32, true);
    try code.movRegImm64(.r11, 0x8000_0000_0000_0000);
    try code.addRegReg(.rax, .r11, true);
    const done_j = try code.jmpRel32();
    code.patchRel32(direct_j, code.len());
    try code.cvttToInt(.rax, 0, is_f32, true);
    code.patchRel32(done_j, code.len());
}

pub fn emitTruncFloatToInt(code: *CodeBuffer, stack: *ValueStack, dst_is_i32: bool, is_signed: bool, is_f32: bool) BaselineError!void {
    const src_kind: ValKind = if (is_f32) .f32 else .f64;
    const dst_kind: ValKind = if (dst_is_i32) .i32 else .i64;
    const src = try stack.popKind(src_kind);

    try stack.loadLocToReg(code, src.loc, src_kind, .rax);
    if (is_f32) try code.movdToXmm(0, .rax) else try code.movqToXmm(0, .rax);
    try emitTruncRangeCheck(code, dst_is_i32, is_signed, is_f32);

    if (dst_is_i32) {
        if (is_signed) {
            try code.cvttToInt(.rax, 0, is_f32, false);
        } else {
            try code.cvttToInt(.rax, 0, is_f32, true);
            try code.movRegReg32(.rax, .rax);
        }
    } else if (is_signed) {
        try code.cvttToInt(.rax, 0, is_f32, true);
    } else {
        try emitUnsignedI64TruncFromXmm0(code, is_f32);
    }

    const dst = try stack.allocReg(code);
    if (dst_is_i32) try code.movRegReg32(dst, .rax) else try code.movRegReg(dst, .rax);
    try stack.pushReg(dst, dst_kind);
}

pub fn emitTruncSatFloatToInt(code: *CodeBuffer, stack: *ValueStack, dst_is_i32: bool, is_signed: bool, is_f32: bool) BaselineError!void {
    const src_kind: ValKind = if (is_f32) .f32 else .f64;
    const dst_kind: ValKind = if (dst_is_i32) .i32 else .i64;
    const src = try stack.popKind(src_kind);

    try stack.loadLocToReg(code, src.loc, src_kind, .rax);
    if (is_f32) try code.movdToXmm(0, .rax) else try code.movqToXmm(0, .rax);

    try code.ucomi(is_f32, 0, 0);
    const nan_j = try code.jccRel32(.p);

    const min_f: u64 = if (is_signed) blk: {
        if (dst_is_i32) break :blk if (is_f32) @as(u64, 0xCF00_0000) else 0xC1E0_0000_0000_0000;
        break :blk if (is_f32) @as(u64, 0xDF00_0000) else 0xC3E0_0000_0000_0000;
    } else 0;
    if (is_f32) {
        try code.movRegImm32Zero(.r11, @truncate(min_f));
        try code.movdToXmm(1, .r11);
    } else {
        try code.movRegImm64(.r11, min_f);
        try code.movqToXmm(1, .r11);
    }
    try code.ucomi(is_f32, 0, 1);
    const min_j = try code.jccRel32(if (is_signed) .b else .be);

    const max_f: u64 = if (is_signed) blk: {
        if (dst_is_i32) break :blk if (is_f32) @as(u64, 0x4F00_0000) else 0x41E0_0000_0000_0000;
        break :blk if (is_f32) @as(u64, 0x5F00_0000) else 0x43E0_0000_0000_0000;
    } else blk: {
        if (dst_is_i32) break :blk if (is_f32) @as(u64, 0x4F80_0000) else 0x41F0_0000_0000_0000;
        break :blk if (is_f32) @as(u64, 0x5F80_0000) else 0x43F0_0000_0000_0000;
    };
    if (is_f32) {
        try code.movRegImm32Zero(.r11, @truncate(max_f));
        try code.movdToXmm(1, .r11);
    } else {
        try code.movRegImm64(.r11, max_f);
        try code.movqToXmm(1, .r11);
    }
    try code.ucomi(is_f32, 0, 1);
    const max_j = try code.jccRel32(.ae);

    if (!is_signed and !dst_is_i32) {
        try emitUnsignedI64TruncFromXmm0(code, is_f32);
    } else if (dst_is_i32) {
        try code.cvttToInt(.rax, 0, is_f32, !is_signed);
        if (!is_signed) try code.movRegReg32(.rax, .rax);
    } else {
        try code.cvttToInt(.rax, 0, is_f32, true);
    }
    const done1 = try code.jmpRel32();

    code.patchRel32(nan_j, code.len());
    try code.xorRegReg32(.rax, .rax);
    const done2 = try code.jmpRel32();

    code.patchRel32(min_j, code.len());
    if (!is_signed) {
        try code.xorRegReg32(.rax, .rax);
    } else if (dst_is_i32) {
        try code.movRegImm32Zero(.rax, 0x8000_0000);
    } else {
        try code.movRegImm64(.rax, 0x8000_0000_0000_0000);
    }
    const done3 = try code.jmpRel32();

    code.patchRel32(max_j, code.len());
    if (!is_signed) {
        if (dst_is_i32) try code.movRegImm32Zero(.rax, 0xFFFF_FFFF) else try code.movRegImm64(.rax, 0xFFFF_FFFF_FFFF_FFFF);
    } else if (dst_is_i32) {
        try code.movRegImm32Zero(.rax, 0x7FFF_FFFF);
    } else {
        try code.movRegImm64(.rax, 0x7FFF_FFFF_FFFF_FFFF);
    }

    const done_off = code.len();
    code.patchRel32(done1, done_off);
    code.patchRel32(done2, done_off);
    code.patchRel32(done3, done_off);

    const dst = try stack.allocReg(code);
    if (dst_is_i32) try code.movRegReg32(dst, .rax) else try code.movRegReg(dst, .rax);
    try stack.pushReg(dst, dst_kind);
}

pub fn emitConvertIntToFloat(code: *CodeBuffer, stack: *ValueStack, dst_is_f32: bool, src_is_i64: bool, is_signed: bool) BaselineError!void {
    const src_kind: ValKind = if (src_is_i64) .i64 else .i32;
    const dst_kind: ValKind = if (dst_is_f32) .f32 else .f64;
    const src = try stack.popKind(src_kind);

    try stack.loadLocToReg(code, src.loc, src_kind, .rax);
    if (!src_is_i64) {
        if (is_signed) {
            try code.cvtIntToFloat(0, .rax, dst_is_f32, false);
        } else {
            try code.movRegReg32(.rax, .rax);
            try code.cvtIntToFloat(0, .rax, dst_is_f32, true);
        }
    } else if (is_signed) {
        try code.cvtIntToFloat(0, .rax, dst_is_f32, true);
    } else {
        try code.testRegReg(.rax, .rax, true);
        const large_j = try code.jccRel32(.s);
        try code.cvtIntToFloat(0, .rax, dst_is_f32, true);
        const done_j = try code.jmpRel32();
        code.patchRel32(large_j, code.len());
        try code.movRegReg(.rcx, .rax);
        try code.shiftRegImm8(5, .rax, 1, true);
        try code.andRegImm32(.rcx, 1, true);
        try code.orRegReg(.rax, .rcx, true);
        try code.cvtIntToFloat(0, .rax, dst_is_f32, true);
        try code.sseBin(0x58, dst_is_f32, 0, 0);
        code.patchRel32(done_j, code.len());
    }

    const dst = try stack.allocReg(code);
    if (dst_is_f32) try code.movdFromXmm(dst, 0) else try code.movqFromXmm(dst, 0);
    try stack.pushReg(dst, dst_kind);
}

pub fn emitFloatWidthConv(code: *CodeBuffer, stack: *ValueStack, dst_is_f32: bool) BaselineError!void {
    const src_kind: ValKind = if (dst_is_f32) .f64 else .f32;
    const src = try stack.popKind(src_kind);
    try stack.loadLocToReg(code, src.loc, src_kind, .rax);
    if (dst_is_f32) try code.movqToXmm(0, .rax) else try code.movdToXmm(0, .rax);
    try code.cvtFloatWidth(dst_is_f32);
    const dst = try stack.allocReg(code);
    if (dst_is_f32) try code.movdFromXmm(dst, 0) else try code.movqFromXmm(dst, 0);
    try stack.pushReg(dst, if (dst_is_f32) .f32 else .f64);
}

pub fn emitReinterpret(code: *CodeBuffer, stack: *ValueStack, src_kind: ValKind, dst_kind: ValKind) BaselineError!void {
    const src = try stack.popKind(src_kind);
    switch (src.loc) {
        .const_i32 => |v| if (dst_kind == .f32) {
            try stack.pushConstF32(@bitCast(v));
            return;
        },
        .const_f32 => |bits| if (dst_kind == .i32) {
            try stack.pushConstI32(@bitCast(bits));
            return;
        },
        .const_i64 => |v| if (dst_kind == .f64) {
            try stack.pushConstF64(@bitCast(v));
            return;
        },
        .const_f64 => |bits| if (dst_kind == .i64) {
            try stack.pushConstI64(@bitCast(bits));
            return;
        },
        else => {},
    }
    const dst: Reg = if (src.loc == .reg) src.loc.reg else blk: {
        const r = try stack.allocReg(code);
        try stack.loadLocToReg(code, src.loc, dst_kind, r);
        break :blk r;
    };
    if (!dst_kind.is64()) try code.movRegReg32(dst, dst);
    try stack.pushReg(dst, dst_kind);
}
