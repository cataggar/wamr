//! Per-instruction GPR constraints for the x86-64 split allocator.
//!
//! `traits` is the single description of which allocatable registers an
//! emitter in `compile.zig` / `simd*.zig` may write besides its destination.
//! It is deliberately deny-by-default: an op that is not listed is assumed to
//! use every shared scratch register while reading its operands and while
//! writing its result. Moving an op into the permissive arms requires reading
//! its emitter for uses of anything other than rax, rcx and the destination.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const emit = @import("emit.zig");
const range_split = @import("../../ir/range_split.zig");

/// Set of registers, one bit per index into the allocatable register list.
pub const RegMask = u32;

pub const max_arg_regs = 5;

/// Register-file description plus the lowering options that decide which
/// path an emitter takes.
pub const Env = struct {
    /// Allocatable registers by allocator index.
    regs: []const u8,
    /// Registers a call preserves / destroys. A register in neither set is
    /// never allocated.
    callee_saved: RegMask,
    call_clobbered: RegMask,
    /// Registers holding wasm call arguments 0.., or null when the ABI
    /// register is not allocatable.
    arg_regs: [max_arg_regs]?u8 = @splat(null),
    /// Loads and stores need no inline bounds check.
    guard_page_bounds_elision: bool,
    /// Bulk-memory lengths at or below this are expanded inline.
    small_bulk_len: i64,

    pub fn index(self: *const Env, reg: emit.Reg) ?u8 {
        for (self.regs, 0..) |r, i| if (r == @backingInt(reg)) return @intCast(i);
        return null;
    }

    pub fn mask(self: *const Env, regs: []const emit.Reg) RegMask {
        var m: RegMask = 0;
        for (regs) |r| if (self.index(r)) |i| {
            m |= bit(i);
        };
        return m;
    }
};

pub fn bit(i: u8) RegMask {
    return @as(RegMask, 1) << @intCast(i);
}

pub const Late = enum { none, rhs, all };

pub const Traits = struct {
    /// Written while operands are still being read: neither an operand, nor
    /// the result, nor a value live across the instruction may be there.
    scratch: RegMask = 0,
    /// Written after every operand has been consumed and before the result is
    /// stored (a call): only values live across the instruction must avoid it.
    clobber: RegMask = 0,
    /// Operands still read after the emitter starts writing the destination,
    /// which therefore cannot share its register.
    late: Late = .none,
    /// The emitter is two-address: reusing a dying operand's register for the
    /// result saves a copy.
    reuse: enum { none, lhs, any } = .none,
};

/// True when `len` selects the inline bulk-memory expansion.
fn smallLen(env: *const Env, consts: anytype, len: ir.VReg) bool {
    const v = consts.get(len) orelse return false;
    return v >= 0 and v <= env.small_bulk_len;
}

/// `consts.get(vreg) ?i64` must return the value of a constant vreg.
pub fn traits(env: *const Env, consts: anytype, inst: ir.Inst) Traits {
    const tmp = env.mask(&.{ .r10, .r11 });
    const float = inst.type == .f32 or inst.type == .f64;
    const opaque_op: Traits = .{ .scratch = tmp, .late = .all };
    return switch (inst.op) {
        .iconst_32,
        .iconst_64,
        .fconst_32,
        .fconst_64,
        .br,
        .br_if,
        .parallel_copy,
        => .{},
        .local_get, .local_set, .ret, .memory_size => if (inst.type == .v128) opaque_op else .{},

        .add, .mul, .@"and", .@"or", .xor => if (float or inst.type == .v128) opaque_op else .{ .reuse = .any },
        .sub => if (float or inst.type == .v128) opaque_op else .{ .late = .rhs, .reuse = .lhs },
        .shl, .shr_s, .shr_u, .rotl, .rotr => |b| .{ .reuse = if (consts.get(b.rhs) != null) .lhs else .none },
        .clz, .ctz, .popcnt => .{},
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .reinterpret,
        => .{ .reuse = .any },
        .eqz => .{},
        // A spilled left operand is staged in r11.
        .eq, .ne, .lt_s, .lt_u, .gt_s, .gt_u, .le_s, .le_u, .ge_s, .ge_u => .{ .scratch = env.mask(&.{.r11}) },
        .lea => .{ .scratch = tmp },
        .select => .{ .scratch = tmp, .reuse = .any },
        .global_get, .global_set, .table_size, .ref_func => .{ .scratch = env.mask(&.{.r10}) },

        .load => |ld| if ((ld.bounds_known or env.guard_page_bounds_elision) and ld.offset <= std.math.maxInt(i32))
            .{}
        else
            opaque_op,
        .store => |st| if ((st.bounds_known or env.guard_page_bounds_elision) and st.offset <= std.math.maxInt(i32))
            .{}
        else
            opaque_op,

        // rdx:rax is the implicit dividend; r11 stages INT64_MIN.
        .div_s, .div_u, .rem_s, .rem_u => if (float)
            opaque_op
        else
            .{ .scratch = tmp | env.mask(&.{.rdx}), .late = .all },

        .atomic_rmw, .atomic_cmpxchg => .{ .scratch = tmp | env.mask(&.{ .rdx, .r8 }), .late = .all },

        // Arguments are moved by a parallel copy before anything is
        // clobbered, so they may sit in call-clobbered registers.
        .call, .call_indirect, .call_ref => .{ .scratch = tmp, .clobber = env.call_clobbered },
        .memory_copy => |mc| if (smallLen(env, consts, mc.len))
            opaque_op
        else
            .{ .scratch = tmp, .clobber = env.call_clobbered },
        .memory_fill => |mf| if (smallLen(env, consts, mf.len))
            opaque_op
        else
            .{ .scratch = tmp | env.mask(&.{.rdi}), .late = .all },

        // Host helpers that marshal operands one at a time: keep operands out
        // of every register the marshalling sequence may overwrite.
        .memory_grow,
        .table_grow,
        .table_set,
        .table_init,
        .elem_drop,
        .memory_init,
        .data_drop,
        .atomic_notify,
        .atomic_wait,
        => .{ .scratch = tmp | env.call_clobbered, .late = .all },

        else => opaque_op,
    };
}

/// Whether `v`'s register is still read after the destination is written.
pub fn isLate(t: Traits, inst: ir.Inst, v: ir.VReg) bool {
    return switch (t.late) {
        .none => false,
        .all => true,
        .rhs => switch (inst.op) {
            .sub => |b| b.rhs == v,
            else => true,
        },
    };
}

/// The operand whose register a two-address result may take over.
pub fn reuseCandidates(t: Traits, inst: ir.Inst) [2]?ir.VReg {
    if (t.reuse == .none) return .{ null, null };
    return switch (inst.op) {
        .add, .sub, .mul, .@"and", .@"or", .xor, .shl, .shr_s, .shr_u, .rotl, .rotr => |b| .{
            b.lhs,
            if (t.reuse == .any) b.rhs else null,
        },
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .reinterpret,
        => |v| .{ v, null },
        .select => |s| .{ s.if_true, s.if_false },
        else => .{ null, null },
    };
}

/// Allocator index of the ABI register `v` is passed in by `inst`.
pub fn argHint(env: *const Env, inst: ir.Inst, v: ir.VReg) ?u8 {
    const args = switch (inst.op) {
        .call => |c| c.args,
        .call_indirect => |c| c.args,
        .call_ref => |c| c.args,
        else => return null,
    };
    for (args[0..@min(args.len, max_arg_regs)], 0..) |a, i| {
        if (a == v) return env.arg_regs[i];
    }
    return null;
}

/// True when every use of the constant `v` in `inst` is encoded as an
/// immediate. The allocator does not count such a use, so the emitter must
/// not consult `v`'s location for it: that may be stale. Mirrors the
/// `const_vals` lookups in `compileInstRA`; a false negative only costs a
/// register or a rematerialization.
pub fn foldsConst(env: *const Env, inst: ir.Inst, v: ir.VReg, val: i64) bool {
    const imm32 = val >= std.math.minInt(i32) and val <= std.math.maxInt(i32);
    const int = inst.type == .i32 or inst.type == .i64;
    switch (inst.op) {
        .add,
        .sub,
        .mul,
        .@"and",
        .@"or",
        .xor,
        .eq,
        .ne,
        .lt_s,
        .lt_u,
        .gt_s,
        .gt_u,
        .le_s,
        .le_u,
        .ge_s,
        .ge_u,
        => |b| return int and imm32 and b.rhs == v and b.lhs != v,
        .shl, .shr_s, .shr_u, .rotl, .rotr => |b| return b.rhs == v and b.lhs != v,
        .memory_copy => |mc| return mc.len == v and mc.dst != v and mc.src != v and val >= 0 and val <= env.small_bulk_len,
        .memory_fill => |mf| return mf.len == v and mf.dst != v and mf.val != v and val >= 0 and val <= env.small_bulk_len,
        .load => |ld| return (ld.bounds_known or env.guard_page_bounds_elision) and foldsAddress(val, ld.offset),
        .store => |st| return st.val != v and (st.bounds_known or env.guard_page_bounds_elision) and foldsAddress(val, st.offset),
        .parallel_copy => return movImm(val),
        else => return false,
    }
}

fn foldsAddress(base: i64, offset: u32) bool {
    return @as(u64, @as(u32, @truncate(@as(u64, @bitCast(base))))) + offset <= std.math.maxInt(i32);
}

/// Constants a single `mov r, imm32` materializes.
fn movImm(val: i64) bool {
    return val >= std.math.minInt(i32) and val <= std.math.maxInt(u32);
}

/// Calls `visit(ctx, vreg)` for each operand whose location `inst` reads.
pub const forEachUse = range_split.forEachUseInst;
