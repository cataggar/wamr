//! Virtual operand stack, frame layout, self-validating kind/floor checks,
//! and fast greedy register/slot allocator for the x86-64 baseline JIT.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../../runtime/common/types.zig");
const emit = @import("x86_64_emit.zig");

pub const Reg = emit.Reg;
pub const CodeBuffer = emit.CodeBuffer;

pub const BaselineError = error{
    OutOfMemory,
    InvalidBytecode,
    BaselineUnsupported,
};

/// Platform ABI parameter registers (`param_regs[0]` is hidden `*VmCtx`).
pub const param_regs = if (builtin.os.tag == .windows)
    [_]Reg{ .rcx, .rdx, .r8, .r9 }
else
    [_]Reg{ .rdi, .rsi, .rdx, .rcx, .r8, .r9 };

/// Fixed callee-saved registers pushed in prologue (before `sub rsp, frame`).
pub const callee_saved_regs = if (builtin.os.tag == .windows)
    [_]Reg{ .rbx, .rsi, .rdi, .r12, .r13, .r14, .r15 }
else
    [_]Reg{ .rbx, .r12, .r13, .r14, .r15 };

pub const callee_save_bytes: u32 = @intCast(callee_saved_regs.len * 8);

/// Allocatable GPRs for virtual operand stack values (callee-saved first).
/// `rax`, `rcx`, `r10`, `r11` are permanently reserved as instruction scratch.
pub const alloc_regs = [_]Reg{ .r12, .r13, .r14, .r8, .r9, .rsi, .rdi, .rdx };

/// Holds the OSR countdown in functions that poll at loop headers, which must
/// cost no more than one fused `sub`/`jcc`; not allocatable there.
pub const osr_countdown_reg: Reg = .r14;

pub inline fn isCallerSaved(reg: Reg) bool {
    if (comptime builtin.os.tag == .windows) {
        return reg == .r8 or reg == .r9 or reg == .rdx;
    } else {
        return reg == .r8 or reg == .r9 or reg == .rsi or reg == .rdi or reg == .rdx;
    }
}

// ── VmCtx field offsets (must match src/runtime/aot/runtime.zig & native_abi.zig) ──

pub const vmctx_membase_field: i32 = 0;
pub const vmctx_memsize_field: i32 = 8;
pub const vmctx_globals_field: i32 = 16;
pub const vmctx_host_functions_field: i32 = 24;
pub const vmctx_func_table_field: i32 = 40;
pub const vmctx_mem_pages_field: i32 = 56;
pub const vmctx_func_table_len_field: i32 = 60;
pub const vmctx_mem_grow_fn_field: i32 = 64;
pub const vmctx_trap_oob_fn_field: i32 = 80;
pub const vmctx_trap_unreachable_fn_field: i32 = 88;
pub const vmctx_trap_idivz_fn_field: i32 = 96;
pub const vmctx_trap_iovf_fn_field: i32 = 104;
pub const vmctx_trap_ivc_fn_field: i32 = 112;
pub const vmctx_funcptrs_field: i32 = 120;
pub const vmctx_funcref_ptrs_field: i32 = 512;
pub const vmctx_table_fill_fn_field: i32 = 520;
pub const vmctx_table_grow_fn_field: i32 = 128;
pub const vmctx_tables_info_field: i32 = 136;
pub const vmctx_table_init_fn_field: i32 = 144;
pub const vmctx_elem_drop_fn_field: i32 = 152;
pub const vmctx_sig_table_field: i32 = 160;
pub const vmctx_table_set_fn_field: i32 = 192;
pub const vmctx_mem_fill_fn_field: i32 = 224;
pub const vmctx_mem_copy_fn_field: i32 = 232;
pub const vmctx_lazy_compile_fn_field: i32 = 408;
pub const vmctx_cancel_flag_field: i32 = 432;
pub const vmctx_cancel_point_fn_field: i32 = 440;
pub const vmctx_memory_init_fn_field: i32 = 448;
pub const vmctx_data_drop_fn_field: i32 = 456;
pub const vmctx_func_table_type_backing_field: i32 = 472;
pub const vmctx_tier_counters_field: i32 = 480;
pub const vmctx_tier_trigger_fn_field: i32 = 488;
pub const vmctx_tier_counters_len_field: i32 = 496;
pub const vmctx_osr_countdown_field: i32 = 500;
pub const vmctx_osr_poll_fn_field: i32 = 504;

pub const table_info_ptr_off: i32 = 0;
pub const table_info_len_off: i32 = 8;
pub const table_info_type_backing_off: i32 = 16;
pub const table_info_reference_backing_off: i32 = 24;
pub const table_info_stride: i32 = 32;

pub const max_multi_results: u32 = 16;
/// Matches `loader.zig`'s validated local-type buffer limit so Tier-0 never
/// compiles functions that bypassed loader validation.
pub const max_baseline_locals: u32 = 1024;
/// Strict stack-clash ceiling: never emit a single `sub rsp, >= 4096` that
/// could jump past an OS 4 KiB thread stack guard page without probing.
pub const max_baseline_frame_bytes: u32 = 3584;

pub const ValKind = enum(u8) {
    i32,
    i64,
    f32,
    f64,
    funcref,
    externref,

    pub inline fn is64(self: ValKind) bool {
        return switch (self) {
            .i32, .f32 => false,
            .i64, .f64, .funcref, .externref => true,
        };
    }

    pub inline fn isRef(self: ValKind) bool {
        return self == .funcref or self == .externref;
    }
};

pub fn valTypeToKind(vt: types.ValType) BaselineError!ValKind {
    return switch (vt) {
        .i32 => .i32,
        .i64 => .i64,
        .f32 => .f32,
        .f64 => .f64,
        .funcref => .funcref,
        .externref => .externref,
        else => error.BaselineUnsupported,
    };
}

pub const Loc = union(enum) {
    const_i32: i32,
    const_i64: i64,
    const_f32: u32,
    const_f64: u64,
    local: u32,
    reg: Reg,
    spill: i32,
};

pub const StackEntry = struct {
    loc: Loc,
    kind: ValKind,
};

pub const FrameLayout = struct {
    local_count: u32,
    has_hrp: bool,
    has_call_hrp_scratch: bool,
    /// Reserve `osr_countdown_reg` and its frame slot (see `x86_64_osr.zig`).
    has_osr_state: bool = false,

    pub const osr_state_offset: i32 = -@as(i32, @intCast(callee_save_bytes + 8));

    inline fn fixedBytes(self: FrameLayout) u32 {
        return callee_save_bytes + @as(u32, if (self.has_osr_state) 8 else 0);
    }

    pub inline fn localOffset(self: FrameLayout, idx: u32) i32 {
        return -@as(i32, @intCast(self.fixedBytes())) - @as(i32, @intCast(idx + 1)) * 8;
    }

    pub inline fn hrpSaveOffset(self: FrameLayout) i32 {
        return -@as(i32, @intCast(self.fixedBytes())) - @as(i32, @intCast(self.local_count + 1)) * 8;
    }

    pub inline fn localsEndBytes(self: FrameLayout) u32 {
        const extra: u32 = if (self.has_hrp) 1 else 0;
        return self.fixedBytes() + (self.local_count + extra) * 8;
    }

    pub inline fn callHrpScratchEndBytes(self: FrameLayout) u32 {
        const scratch: u32 = if (self.has_call_hrp_scratch) max_multi_results * 8 else 0;
        return self.localsEndBytes() + scratch;
    }

    pub inline fn callHrpScratchOffset(self: FrameLayout) i32 {
        return -@as(i32, @intCast(self.callHrpScratchEndBytes()));
    }

    pub inline fn stackSlotOffset(self: FrameLayout, depth: usize) i32 {
        return -@as(i32, @intCast(self.callHrpScratchEndBytes())) - @as(i32, @intCast(depth + 1)) * 8;
    }

    pub fn frameSize(self: FrameLayout, max_stack_depth: usize) u32 {
        const total_below_rbp: u32 = self.callHrpScratchEndBytes() + @as(u32, @intCast(max_stack_depth)) * 8;
        const aligned_total: u32 = (total_below_rbp + 15) & ~@as(u32, 15);
        return aligned_total - callee_save_bytes;
    }
};

pub const ValueStack = struct {
    entries: std.ArrayList(StackEntry) = .empty,
    reg_owner: [16]?usize = @splat(null),
    max_depth: usize = 0,
    /// Minimum stack depth for the current structured control frame.
    /// Prevents any instruction inside a block/loop/if from popping outer values.
    ctrl_floor: usize = 0,
    frame: FrameLayout,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, frame: FrameLayout) ValueStack {
        return .{
            .entries = .empty,
            .reg_owner = @splat(null),
            .max_depth = 0,
            .ctrl_floor = 0,
            .frame = frame,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *ValueStack) void {
        self.entries.deinit(self.allocator);
    }

    pub inline fn depth(self: *const ValueStack) usize {
        return self.entries.items.len;
    }

    pub inline fn avail(self: *const ValueStack) usize {
        return if (self.entries.items.len >= self.ctrl_floor)
            self.entries.items.len - self.ctrl_floor
        else
            0;
    }

    pub fn push(self: *ValueStack, entry: StackEntry) BaselineError!void {
        const idx = self.entries.items.len;
        try self.entries.append(self.allocator, entry);
        if (entry.loc == .reg) {
            const r = entry.loc.reg;
            std.debug.assert(self.reg_owner[@backingInt(r)] == null);
            self.reg_owner[@backingInt(r)] = idx;
        }
        if (self.entries.items.len > self.max_depth) {
            self.max_depth = self.entries.items.len;
            if (self.frame.frameSize(self.max_depth) >= max_baseline_frame_bytes) {
                return error.BaselineUnsupported;
            }
        }
    }

    pub fn pushReg(self: *ValueStack, reg: Reg, kind: ValKind) BaselineError!void {
        try self.push(.{ .loc = .{ .reg = reg }, .kind = kind });
    }

    pub fn pushConstI32(self: *ValueStack, v: i32) BaselineError!void {
        try self.push(.{ .loc = .{ .const_i32 = v }, .kind = .i32 });
    }

    pub fn pushConstI64(self: *ValueStack, v: i64) BaselineError!void {
        try self.push(.{ .loc = .{ .const_i64 = v }, .kind = .i64 });
    }

    pub fn pushConstF32(self: *ValueStack, bits: u32) BaselineError!void {
        try self.push(.{ .loc = .{ .const_f32 = bits }, .kind = .f32 });
    }

    pub fn pushConstF64(self: *ValueStack, bits: u64) BaselineError!void {
        try self.push(.{ .loc = .{ .const_f64 = bits }, .kind = .f64 });
    }

    pub fn pushLocal(self: *ValueStack, local_idx: u32, kind: ValKind) BaselineError!void {
        try self.push(.{ .loc = .{ .local = local_idx }, .kind = kind });
    }

    /// Pop the top entry, refusing to underflow past the active control frame's floor.
    pub fn pop(self: *ValueStack) BaselineError!StackEntry {
        if (self.entries.items.len <= self.ctrl_floor) return error.InvalidBytecode;
        const entry = self.entries.pop().?;
        if (entry.loc == .reg) {
            self.reg_owner[@backingInt(entry.loc.reg)] = null;
        }
        return entry;
    }

    /// Self-validating pop requiring an exact `ValKind`.
    pub fn popKind(self: *ValueStack, expected: ValKind) BaselineError!StackEntry {
        if (self.entries.items.len <= self.ctrl_floor) return error.InvalidBytecode;
        const top = self.entries.items[self.entries.items.len - 1];
        if (top.kind != expected) return error.InvalidBytecode;
        return self.pop();
    }

    /// Self-validating pop accepting either `.funcref` or `.externref`.
    pub fn popRef(self: *ValueStack) BaselineError!StackEntry {
        if (self.entries.items.len <= self.ctrl_floor) return error.InvalidBytecode;
        const top = self.entries.items[self.entries.items.len - 1];
        if (!top.kind.isRef()) return error.InvalidBytecode;
        return self.pop();
    }

    /// Pop the arguments of a call. They stay readable until the next push.
    pub fn popParams(self: *ValueStack, params: []const types.ValType) BaselineError![]const StackEntry {
        if (self.avail() < params.len) return error.InvalidBytecode;
        const base = self.entries.items.len - params.len;
        const args = self.entries.items[base..];
        for (params, args) |param, arg| {
            if (arg.kind != try valTypeToKind(param)) return error.InvalidBytecode;
        }
        for (args) |arg| {
            if (arg.loc == .reg) self.reg_owner[@backingInt(arg.loc.reg)] = null;
        }
        self.entries.items.len = base;
        return args;
    }

    /// Discard entries down to `new_len` (used when entering unreachable code or exiting frames).
    pub fn truncateTo(self: *ValueStack, new_len: usize) void {
        while (self.entries.items.len > new_len) {
            const entry = self.entries.pop().?;
            if (entry.loc == .reg) {
                self.reg_owner[@backingInt(entry.loc.reg)] = null;
            }
        }
    }

    pub fn peek(self: *const ValueStack) BaselineError!StackEntry {
        if (self.entries.items.len <= self.ctrl_floor) return error.InvalidBytecode;
        return self.entries.items[self.entries.items.len - 1];
    }

    /// Verify that at least `kinds.len` values are available in the current control
    /// frame and their types match `kinds` in order (bottom -> top).
    pub fn expectTopKinds(self: *const ValueStack, kinds: []const ValKind) BaselineError!void {
        if (self.avail() < kinds.len) return error.InvalidBytecode;
        const base = self.entries.items.len - kinds.len;
        for (kinds, 0..) |k, i| {
            if (self.entries.items[base + i].kind != k) return error.InvalidBytecode;
        }
    }

    pub fn allocRegExcluding(self: *ValueStack, code: *CodeBuffer, excluded: ?Reg) !Reg {
        for (alloc_regs) |r| {
            if (excluded != null and r == excluded.?) continue;
            if (r == osr_countdown_reg and self.frame.has_osr_state) continue;
            if (self.reg_owner[@backingInt(r)] == null) return r;
        }
        var victim_idx: ?usize = null;
        var victim_reg: Reg = undefined;
        for (alloc_regs) |r| {
            if (excluded != null and r == excluded.?) continue;
            if (r == osr_countdown_reg and self.frame.has_osr_state) continue;
            if (self.reg_owner[@backingInt(r)]) |owner| {
                if (victim_idx == null or owner < victim_idx.?) {
                    victim_idx = owner;
                    victim_reg = r;
                }
            }
        }
        const idx = victim_idx orelse unreachable;
        const slot = self.frame.stackSlotOffset(idx);
        try code.movMemReg64(.rbp, slot, victim_reg);
        self.entries.items[idx].loc = .{ .spill = slot };
        self.reg_owner[@backingInt(victim_reg)] = null;
        return victim_reg;
    }

    pub fn allocReg(self: *ValueStack, code: *CodeBuffer) !Reg {
        return self.allocRegExcluding(code, null);
    }

    pub fn spillRegIfUsed(self: *ValueStack, code: *CodeBuffer, reg: Reg) !void {
        if (self.reg_owner[@backingInt(reg)]) |idx| {
            const slot = self.frame.stackSlotOffset(idx);
            try code.movMemReg64(.rbp, slot, reg);
            self.entries.items[idx].loc = .{ .spill = slot };
            self.reg_owner[@backingInt(reg)] = null;
        }
    }

    pub fn spillCallerSavedBelow(self: *ValueStack, code: *CodeBuffer, limit: usize) !void {
        const end = @min(limit, self.entries.items.len);
        for (0..end) |i| {
            if (self.entries.items[i].loc == .reg) {
                const r = self.entries.items[i].loc.reg;
                if (isCallerSaved(r)) {
                    const slot = self.frame.stackSlotOffset(i);
                    try code.movMemReg64(.rbp, slot, r);
                    self.entries.items[i].loc = .{ .spill = slot };
                    self.reg_owner[@backingInt(r)] = null;
                }
            }
        }
    }

    pub fn flushLocalBelow(self: *ValueStack, code: *CodeBuffer, local_idx: u32, limit: usize) !void {
        const end = @min(limit, self.entries.items.len);
        for (0..end) |i| {
            if (self.entries.items[i].loc == .local and self.entries.items[i].loc.local == local_idx) {
                const r = try self.allocReg(code);
                const off = self.frame.localOffset(local_idx);
                if (self.entries.items[i].kind.is64()) {
                    try code.movRegMem64(r, .rbp, off);
                } else {
                    try code.movRegMem32(r, .rbp, off);
                }
                self.entries.items[i].loc = .{ .reg = r };
                self.reg_owner[@backingInt(r)] = i;
            }
        }
    }

    pub fn loadLocToReg(self: *const ValueStack, code: *CodeBuffer, loc: Loc, kind: ValKind, dst: Reg) !void {
        switch (loc) {
            .const_i32 => |v| try code.movRegImm32Zero(dst, @bitCast(v)),
            .const_i64 => |v| try code.movRegImm64(dst, @bitCast(v)),
            .const_f32 => |bits| try code.movRegImm32Zero(dst, bits),
            .const_f64 => |bits| try code.movRegImm64(dst, bits),
            .local => |idx| {
                const off = self.frame.localOffset(idx);
                if (kind.is64()) try code.movRegMem64(dst, .rbp, off) else try code.movRegMem32(dst, .rbp, off);
            },
            .reg => |r| {
                if (r != dst) try code.movRegReg(dst, r);
            },
            .spill => |off| {
                if (kind.is64()) try code.movRegMem64(dst, .rbp, off) else try code.movRegMem32(dst, .rbp, off);
            },
        }
    }

    pub fn storeLocToMem(self: *const ValueStack, code: *CodeBuffer, base: Reg, disp: i32, loc: Loc, kind: ValKind, scratch: Reg) !void {
        switch (loc) {
            .const_i32 => |v| {
                if (v >= 0) {
                    try code.movMemImm32SignExt64(base, disp, v);
                } else {
                    try code.movRegImm32Zero(scratch, @bitCast(v));
                    try code.movMemReg64(base, disp, scratch);
                }
            },
            .const_i64 => |v| {
                if (v >= std.math.minInt(i32) and v <= std.math.maxInt(i32)) {
                    try code.movMemImm32SignExt64(base, disp, @intCast(v));
                } else {
                    try code.movRegImm64(scratch, @bitCast(v));
                    try code.movMemReg64(base, disp, scratch);
                }
            },
            .const_f32 => |bits| {
                if (bits <= 0x7FFF_FFFF) {
                    try code.movMemImm32SignExt64(base, disp, @intCast(bits));
                } else {
                    try code.movRegImm32Zero(scratch, bits);
                    try code.movMemReg64(base, disp, scratch);
                }
            },
            .const_f64 => |bits| {
                const sv: i64 = @bitCast(bits);
                if (sv >= std.math.minInt(i32) and sv <= std.math.maxInt(i32)) {
                    try code.movMemImm32SignExt64(base, disp, @intCast(sv));
                } else {
                    try code.movRegImm64(scratch, bits);
                    try code.movMemReg64(base, disp, scratch);
                }
            },
            .reg => |r| try code.movMemReg64(base, disp, r),
            .local => |idx| {
                const src_off = self.frame.localOffset(idx);
                if (base == .rbp and src_off == disp) return;
                if (kind.is64()) try code.movRegMem64(scratch, .rbp, src_off) else try code.movRegMem32(scratch, .rbp, src_off);
                try code.movMemReg64(base, disp, scratch);
            },
            .spill => |src_off| {
                if (base == .rbp and src_off == disp) return;
                if (kind.is64()) try code.movRegMem64(scratch, .rbp, src_off) else try code.movRegMem32(scratch, .rbp, src_off);
                try code.movMemReg64(base, disp, scratch);
            },
        }
    }

    pub fn spillBelow(self: *ValueStack, code: *CodeBuffer, height: usize) !void {
        const end = @min(height, self.entries.items.len);
        for (0..end) |i| {
            const target_off = self.frame.stackSlotOffset(i);
            const entry = self.entries.items[i];
            if (entry.loc == .spill and entry.loc.spill == target_off) continue;
            try self.storeLocToMem(code, .rbp, target_off, entry.loc, entry.kind, .rax);
            if (entry.loc == .reg) {
                self.reg_owner[@backingInt(entry.loc.reg)] = null;
            }
            self.entries.items[i].loc = .{ .spill = target_off };
        }
    }

    /// Non-destructively validate and copy top `expected_kinds.len` values to
    /// canonical slots `target_base .. target_base + expected_kinds.len`.
    pub fn copyTopToCanonicalSlots(
        self: *const ValueStack,
        code: *CodeBuffer,
        expected_kinds: []const ValKind,
        target_base: usize,
    ) BaselineError!void {
        try self.expectTopKinds(expected_kinds);
        if (expected_kinds.len == 0) return;
        const src_base = self.entries.items.len - expected_kinds.len;
        for (expected_kinds, 0..) |kind, k| {
            const entry = self.entries.items[src_base + k];
            const dst_off = self.frame.stackSlotOffset(target_base + k);
            try self.storeLocToMem(code, .rbp, dst_off, entry.loc, kind, .rax);
        }
    }

    pub fn moveTopToCanonicalSlots(
        self: *ValueStack,
        code: *CodeBuffer,
        expected_kinds: []const ValKind,
        target_base: usize,
    ) BaselineError!void {
        try self.copyTopToCanonicalSlots(code, expected_kinds, target_base);
        for (0..expected_kinds.len) |_| {
            _ = try self.pop();
        }
    }

    pub fn resetToCanonical(
        self: *ValueStack,
        base_depth: usize,
        result_kinds: []const ValKind,
        new_floor: usize,
    ) BaselineError!void {
        self.truncateTo(base_depth);
        self.ctrl_floor = new_floor;
        for (result_kinds, 0..) |kind, k| {
            const slot = self.frame.stackSlotOffset(base_depth + k);
            try self.push(.{ .loc = .{ .spill = slot }, .kind = kind });
        }
    }

    pub fn popToRegKind(self: *ValueStack, code: *CodeBuffer, expected: ValKind, scratch: Reg) BaselineError!Reg {
        const entry = try self.popKind(expected);
        if (entry.loc == .reg) return entry.loc.reg;
        try self.loadLocToReg(code, entry.loc, expected, scratch);
        return scratch;
    }
};
