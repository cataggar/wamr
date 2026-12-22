//! Single-pass x86-64 baseline JIT compiler (Tier 0).
//!
//! Self-validating direct bytecode lowering: enforces operand `ValKind`
//! matching (including `.funcref` vs `.externref`), structured control-frame
//! stack floors, post-loop frame/br_table closure, and a strict `< 4096`-byte
//! stack-clash frame guard while conforming 100% to the `AotInstance`/`VmCtx`
//! ABI.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../../runtime/common/types.zig");
const opcode_mod = @import("../../runtime/interpreter/opcode.zig");
const leb128 = @import("../../shared/utils/leb128.zig");
const emit = @import("x86_64_emit.zig");
const stk = @import("x86_64_stack.zig");
const ops = @import("x86_64_ops.zig");
const flt = @import("x86_64_float.zig");
const osr = @import("x86_64_osr.zig");

const Opcode = opcode_mod.Opcode;
const MiscOpcode = opcode_mod.MiscOpcode;
const Cc = emit.Cc;
const CodeBuffer = emit.CodeBuffer;
const ValueStack = stk.ValueStack;
const ValKind = stk.ValKind;

pub const BaselineError = stk.BaselineError;
pub const CallPatch = ops.CallPatch;
pub const LocalCallLowering = ops.LocalCallLowering;

pub const FunctionOptions = struct {
    local_call_lowering: LocalCallLowering = .direct_rel32,
    guard_page_bounds_elision: bool = false,
    cancel_points: bool = false,
    hotness_tracking: bool = false,
    /// Poll for on-stack replacement at every loop header through a countdown
    /// in the frame, instead of the shared counter at outermost headers.
    osr: bool = false,
    /// Report the frame state at one loop header instead of keeping the code.
    osr_capture: ?*OsrCapture = null,
};

/// Structured control frame enclosing a captured loop header.
pub const OsrCaptureFrame = struct {
    kind: CtrlKind,
    /// Bytecode offset of the opcode that opened the frame.
    start: usize,
    /// Operand-stack height below the frame's parameters.
    base_height: usize,
    params: []const ValKind,
    results: []const ValKind,
};

/// Abstract frame state at the loop header whose `loop` opcode sits at
/// `loop_offset`. Slices are allocated with `allocator`.
pub const OsrCapture = struct {
    allocator: std.mem.Allocator,
    loop_offset: usize,
    state: ?osr.FrameState = null,
    /// Enclosing frames, outermost (the function) first.
    frames: []const OsrCaptureFrame = &.{},

    fn record(
        self: *OsrCapture,
        frame: stk.FrameLayout,
        local_kinds: []const ValKind,
        stack: *const ValueStack,
        ctrl: []const CtrlFrame,
    ) !void {
        const a = self.allocator;
        const stack_kinds = try a.alloc(ValKind, stack.depth());
        for (stack_kinds, stack.entries.items) |*kind, entry| kind.* = entry.kind;
        const frames = try a.alloc(OsrCaptureFrame, ctrl.len);
        for (frames, ctrl) |*out, cf| out.* = .{
            .kind = cf.kind,
            .start = cf.start,
            .base_height = cf.base_height,
            .params = try a.dupe(ValKind, cf.params),
            .results = try a.dupe(ValKind, cf.results),
        };
        self.frames = frames;
        self.state = .{ .frame = frame, .locals = try a.dupe(ValKind, local_kinds), .stack = stack_kinds };
    }
};

pub const FuncResult = struct {
    code: []u8,
    call_patches: []CallPatch,
};

pub fn computeGlobalOffsets(module: *const types.WasmModule, allocator: std.mem.Allocator) ![]u32 {
    var count: usize = 0;
    for (module.imports) |imp| {
        if (imp.kind == .global and imp.global_type != null) count += 1;
    }
    count += module.globals.len;
    if (count == 0) return &.{};

    const offsets = try allocator.alloc(u32, count);
    var next: u32 = 0;
    var i: usize = 0;
    for (module.imports) |imp| {
        if (imp.kind != .global) continue;
        const gt = imp.global_type orelse continue;
        const align_b: u32 = if (gt.val_type == .v128) 16 else 8;
        next = (next + align_b - 1) & ~(align_b - 1);
        offsets[i] = next;
        next += align_b;
        i += 1;
    }
    for (module.globals) |g| {
        const align_b: u32 = if (g.global_type.val_type == .v128) 16 else 8;
        next = (next + align_b - 1) & ~(align_b - 1);
        offsets[i] = next;
        next += align_b;
        i += 1;
    }
    return offsets;
}

/// Emit a lazy-JIT entry stub matching `x86_64/compile.zig`'s exact ABI.
pub fn compileLazyEntryStub(local_idx: u32, allocator: std.mem.Allocator) ![]u8 {
    var code = CodeBuffer.init(allocator);
    errdefer code.deinit();

    const shadow: i32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    const save_bytes: i32 = @intCast(stk.param_regs.len * 8);
    const stack_adjust: i32 = shadow + save_bytes + 8;

    try code.subRegImm32(.rsp, stack_adjust, true);
    inline for (stk.param_regs, 0..) |reg, i| {
        try code.movMemReg64(.rsp, shadow + @as(i32, @intCast(i * 8)), reg);
    }

    try code.movRegMem64(.r11, stk.param_regs[0], stk.vmctx_lazy_compile_fn_field);
    try code.movRegImm32Zero(stk.param_regs[1], local_idx);
    try code.callReg(.r11);

    try code.testRegReg(.rax, .rax, true);
    const ok_j = try code.jccRel32(.ne);

    try code.movRegMem64(stk.param_regs[0], .rsp, shadow);
    try code.movRegMem64(.r11, stk.param_regs[0], stk.vmctx_trap_unreachable_fn_field);
    try code.callReg(.r11);

    code.patchRel32(ok_j, code.len());

    inline for (stk.param_regs, 0..) |reg, i| {
        try code.movRegMem64(reg, .rsp, shadow + @as(i32, @intCast(i * 8)));
    }
    try code.addRegImm32(.rsp, stack_adjust, true);
    try code.jmpReg(.rax);

    return code.bytes.toOwnedSlice(allocator);
}

// ── Bytecode Reading Helpers ────────────────────────────────────────────────

inline fn readU32(bytes: []const u8, ip: *usize) BaselineError!u32 {
    const r = leb128.readUnsigned(u32, bytes[ip.*..]) catch return error.InvalidBytecode;
    ip.* += r.bytes_read;
    return r.value;
}

inline fn readI32(bytes: []const u8, ip: *usize) BaselineError!i32 {
    const r = leb128.readSigned(i32, bytes[ip.*..]) catch return error.InvalidBytecode;
    ip.* += r.bytes_read;
    return r.value;
}

inline fn readI64(bytes: []const u8, ip: *usize) BaselineError!i64 {
    const r = leb128.readSigned(i64, bytes[ip.*..]) catch return error.InvalidBytecode;
    ip.* += r.bytes_read;
    return r.value;
}

inline fn readS33(bytes: []const u8, ip: *usize) BaselineError!i64 {
    const r = leb128.readSigned(i64, bytes[ip.*..]) catch return error.InvalidBytecode;
    ip.* += r.bytes_read;
    return r.value;
}

inline fn readMemArg(bytes: []const u8, ip: *usize) BaselineError!u32 {
    const align_flags = try readU32(bytes, ip);
    if ((align_flags & 0x40) != 0) {
        const mem_idx = try readU32(bytes, ip);
        if (mem_idx != 0) return error.BaselineUnsupported;
    }
    return readU32(bytes, ip);
}

fn globalKindByIdx(module: *const types.WasmModule, idx: u32) BaselineError!ValKind {
    var imp_idx: u32 = 0;
    for (module.imports) |imp| {
        if (imp.kind != .global) continue;
        const gt = imp.global_type orelse continue;
        if (imp_idx == idx) return stk.valTypeToKind(gt.val_type);
        imp_idx += 1;
    }
    const local_idx = std.math.sub(u32, idx, imp_idx) catch return error.InvalidBytecode;
    if (local_idx >= module.globals.len) return error.InvalidBytecode;
    return stk.valTypeToKind(module.globals[local_idx].global_type.val_type);
}

fn tableElemKindByIdx(module: *const types.WasmModule, idx: u32) BaselineError!ValKind {
    var imp_idx: u32 = 0;
    for (module.imports) |imp| {
        if (imp.kind != .table) continue;
        const tt = imp.table_type orelse continue;
        if (imp_idx == idx) return stk.valTypeToKind(tt.elem_type);
        imp_idx += 1;
    }
    const local_idx = std.math.sub(u32, idx, imp_idx) catch return error.InvalidBytecode;
    if (local_idx >= module.tables.len) return error.InvalidBytecode;
    return stk.valTypeToKind(module.tables[local_idx].elem_type);
}

// ── Block Types & Control Frames ────────────────────────────────────────────

const NO_KINDS: []const ValKind = &.{};
const ONE_I32: []const ValKind = &.{.i32};
const ONE_I64: []const ValKind = &.{.i64};
const ONE_F32: []const ValKind = &.{.f32};
const ONE_F64: []const ValKind = &.{.f64};
const ONE_FUNCREF: []const ValKind = &.{.funcref};
const ONE_EXTERNREF: []const ValKind = &.{.externref};

const BlockSig = struct {
    params: []const ValKind,
    results: []const ValKind,
};

fn readBlockSig(
    bytes: []const u8,
    ip: *usize,
    module: *const types.WasmModule,
    frame_alloc: std.mem.Allocator,
) BaselineError!BlockSig {
    if (ip.* >= bytes.len) return error.InvalidBytecode;
    const b = bytes[ip.*];
    if (b == 0x40) {
        ip.* += 1;
        return .{ .params = NO_KINDS, .results = NO_KINDS };
    }
    if (b == 0x7F) {
        ip.* += 1;
        return .{ .params = NO_KINDS, .results = ONE_I32 };
    }
    if (b == 0x7E) {
        ip.* += 1;
        return .{ .params = NO_KINDS, .results = ONE_I64 };
    }
    if (b == 0x7D) {
        ip.* += 1;
        return .{ .params = NO_KINDS, .results = ONE_F32 };
    }
    if (b == 0x7C) {
        ip.* += 1;
        return .{ .params = NO_KINDS, .results = ONE_F64 };
    }
    if (b == 0x70) {
        ip.* += 1;
        return .{ .params = NO_KINDS, .results = ONE_FUNCREF };
    }
    if (b == 0x6F) {
        ip.* += 1;
        return .{ .params = NO_KINDS, .results = ONE_EXTERNREF };
    }
    if (b == 0x7B) return error.BaselineUnsupported;
    const raw = try readS33(bytes, ip);
    if (raw < 0) return error.BaselineUnsupported;
    const tidx: usize = @intCast(raw);
    if (tidx >= module.types.len) return error.InvalidBytecode;
    const ft = module.types[tidx];
    if (ft.kind != .func) return error.BaselineUnsupported;
    const params = try frame_alloc.alloc(ValKind, ft.params.len);
    for (ft.params, 0..) |pt, i| params[i] = try stk.valTypeToKind(pt);
    const results = try frame_alloc.alloc(ValKind, ft.results.len);
    for (ft.results, 0..) |rt, i| results[i] = try stk.valTypeToKind(rt);
    return .{ .params = params, .results = results };
}

pub const CtrlKind = enum(u8) { func, block, loop, @"if" };

const TablePatch = struct {
    entry_off: usize,
    base_off: usize,
    target_frame_idx: usize,
};

const CtrlFrame = struct {
    kind: CtrlKind,
    /// Bytecode offset of the opcode that opened the frame.
    start: usize = 0,
    params: []const ValKind,
    results: []const ValKind,
    base_height: usize,
    parent_floor: usize = 0,
    loop_start: usize = 0,
    else_patch: ?usize = null,
    end_patches: std.ArrayList(usize) = .empty,
    has_else: bool = false,
    entered_unreachable: bool = false,
    is_unreachable: bool = false,
    has_branch_to_end: bool = false,
    then_fell_through: bool = false,

    inline fn branchKinds(self: *const CtrlFrame) []const ValKind {
        return if (self.kind == .loop) self.params else self.results;
    }
};

fn kindsEqual(a: []const ValKind, b: []const ValKind) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x != y) return false;
    }
    return true;
}

fn decodeIntCmpOpcode(op: Opcode) ?struct { cmp: ops.IntCmpOp, is64: bool } {
    return switch (op) {
        .i32_eqz => .{ .cmp = .eqz, .is64 = false },
        .i32_eq => .{ .cmp = .eq, .is64 = false },
        .i32_ne => .{ .cmp = .ne, .is64 = false },
        .i32_lt_s => .{ .cmp = .lt_s, .is64 = false },
        .i32_lt_u => .{ .cmp = .lt_u, .is64 = false },
        .i32_gt_s => .{ .cmp = .gt_s, .is64 = false },
        .i32_gt_u => .{ .cmp = .gt_u, .is64 = false },
        .i32_le_s => .{ .cmp = .le_s, .is64 = false },
        .i32_le_u => .{ .cmp = .le_u, .is64 = false },
        .i32_ge_s => .{ .cmp = .ge_s, .is64 = false },
        .i32_ge_u => .{ .cmp = .ge_u, .is64 = false },
        .i64_eqz => .{ .cmp = .eqz, .is64 = true },
        .i64_eq => .{ .cmp = .eq, .is64 = true },
        .i64_ne => .{ .cmp = .ne, .is64 = true },
        .i64_lt_s => .{ .cmp = .lt_s, .is64 = true },
        .i64_lt_u => .{ .cmp = .lt_u, .is64 = true },
        .i64_gt_s => .{ .cmp = .gt_s, .is64 = true },
        .i64_gt_u => .{ .cmp = .gt_u, .is64 = true },
        .i64_le_s => .{ .cmp = .le_s, .is64 = true },
        .i64_le_u => .{ .cmp = .le_u, .is64 = true },
        .i64_ge_s => .{ .cmp = .ge_s, .is64 = true },
        .i64_ge_u => .{ .cmp = .ge_u, .is64 = true },
        else => null,
    };
}

// ── Single-Pass Function Compiler ───────────────────────────────────────────

pub fn compileFunction(
    module: *const types.WasmModule,
    local_idx: u32,
    global_offsets: []const u32,
    allocator: std.mem.Allocator,
    opts: FunctionOptions,
) BaselineError!FuncResult {
    // Reject memory64, shared memory, and GC/multi-type rec-group modules.
    for (module.imports) |imp| {
        if (imp.kind == .memory) {
            if (imp.memory_type) |mt| {
                if (mt.is_memory64 or mt.is_shared) return error.BaselineUnsupported;
            }
        }
    }
    for (module.memories) |mt| {
        if (mt.is_memory64 or mt.is_shared) return error.BaselineUnsupported;
    }
    for (module.types) |t| {
        if (t.kind != .func or t.supertype_idx != 0xFFFFFFFF) return error.BaselineUnsupported;
    }
    for (module.imports) |imp| {
        if (imp.kind == .table) {
            if (imp.table_type) |tt| if (tt.is_table64) return error.BaselineUnsupported;
        }
    }
    for (module.tables) |tt| {
        if (tt.is_table64) return error.BaselineUnsupported;
    }
    for (module.rec_groups) |rg| {
        if (rg.group_size > 1) return error.BaselineUnsupported;
    }

    if (local_idx >= module.functions.len) return error.InvalidBytecode;
    const func = &module.functions[local_idx];
    if (func.type_idx >= module.types.len) return error.InvalidBytecode;
    const ft = module.types[func.type_idx];
    if (ft.kind != .func) return error.BaselineUnsupported;

    const param_count: u32 = @intCast(ft.params.len);
    const result_count: u32 = @intCast(ft.results.len);
    if (param_count > stk.max_baseline_params or result_count > stk.max_multi_results) {
        return error.BaselineUnsupported;
    }

    var total_locals: u32 = param_count;
    for (func.locals) |decl| total_locals +|= decl.count;
    if (total_locals > stk.max_baseline_locals) return error.BaselineUnsupported;

    var frame_arena = std.heap.ArenaAllocator.init(allocator);
    defer frame_arena.deinit();
    const fa = frame_arena.allocator();

    const local_kinds = try fa.alloc(ValKind, total_locals);
    for (ft.params, 0..) |pt, i| local_kinds[i] = try stk.valTypeToKind(pt);
    {
        var li: usize = param_count;
        for (func.locals) |decl| {
            const k = try stk.valTypeToKind(decl.val_type);
            for (0..decl.count) |_| {
                local_kinds[li] = k;
                li += 1;
            }
        }
    }

    const result_kinds = try fa.alloc(ValKind, result_count);
    for (ft.results, 0..) |rt, i| result_kinds[i] = try stk.valTypeToKind(rt);

    const uses_memory = (module.import_memory_count + module.memories.len) > 0;
    var has_call_hrp_scratch = false;
    for (module.types) |t| {
        if (t.kind == .func and t.results.len > 1) {
            has_call_hrp_scratch = true;
            break;
        }
    }

    const frame = stk.FrameLayout{
        .local_count = total_locals,
        .has_hrp = result_count > 1,
        .has_call_hrp_scratch = has_call_hrp_scratch,
        .has_osr_state = opts.osr and hasLoop(func.code),
    };
    // Stack-clash guard upfront: even empty operand stack must stay < 4096 B.
    if (frame.frameSize(0) >= stk.max_baseline_frame_bytes) return error.BaselineUnsupported;

    var code = CodeBuffer.init(allocator);
    errdefer code.deinit();
    try code.bytes.ensureTotalCapacity(allocator, @max(func.code.len * 4 + 128, 128));

    var stack = ValueStack.init(allocator, frame);
    defer stack.deinit();

    var call_patches: std.ArrayList(CallPatch) = .empty;
    errdefer call_patches.deinit(allocator);

    var ctrl: std.ArrayList(CtrlFrame) = .empty;
    defer {
        for (ctrl.items) |*cf| cf.end_patches.deinit(allocator);
        ctrl.deinit(allocator);
    }

    var table_patches: std.ArrayList(TablePatch) = .empty;
    defer table_patches.deinit(allocator);

    var osr_polls: osr.LoopPolls = .{};
    defer osr_polls.deinit(allocator);

    // ── Prologue ────────────────────────────────────────────────────────
    try code.pushReg(.rbp);
    try code.movRegReg(.rbp, .rsp);
    inline for (stk.callee_saved_regs) |reg| {
        try code.pushReg(reg);
    }
    const frame_patch_off = try code.subRspImm32Fixed(0);
    try code.movRegMem32(.rax, .rsp, 0);

    try code.movRegReg(.rbx, stk.param_regs[0]);

    const max_reg_params: u32 = @as(u32, @intCast(stk.param_regs.len)) - 1;
    const reg_param_count: u32 = @min(param_count, max_reg_params);
    for (0..reg_param_count) |i| {
        const dst_off = frame.localOffset(@intCast(i));
        const preg = stk.param_regs[i + 1];
        if (!local_kinds[i].is64()) {
            try code.movRegReg32(.rax, preg);
            try code.movMemReg64(.rbp, dst_off, .rax);
        } else {
            try code.movMemReg64(.rbp, dst_off, preg);
        }
    }

    const stack_arg_base: i32 = if (comptime builtin.os.tag == .windows) 48 else 16;
    if (param_count > max_reg_params) {
        var k: u32 = max_reg_params;
        while (k < param_count) : (k += 1) {
            const src_off = stack_arg_base + @as(i32, @intCast((k - max_reg_params) * 8));
            const dst_off = frame.localOffset(k);
            if (!local_kinds[k].is64()) {
                try code.movRegMem32(.rax, .rbp, src_off);
            } else {
                try code.movRegMem64(.rax, .rbp, src_off);
            }
            try code.movMemReg64(.rbp, dst_off, .rax);
        }
    }

    if (result_count > 1) {
        const hrp_off = frame.hrpSaveOffset();
        if (param_count < max_reg_params) {
            try code.movMemReg64(.rbp, hrp_off, stk.param_regs[1 + param_count]);
        } else {
            const src_off = stack_arg_base + @as(i32, @intCast((param_count - max_reg_params) * 8));
            try code.movRegMem64(.rax, .rbp, src_off);
            try code.movMemReg64(.rbp, hrp_off, .rax);
        }
    }

    if (total_locals > param_count) {
        try code.xorRegReg32(.rax, .rax);
        var li: u32 = param_count;
        while (li < total_locals) : (li += 1) {
            try code.movMemReg64(.rbp, frame.localOffset(li), .rax);
        }
    }

    if (uses_memory) {
        try code.movRegMem64(.r15, .rbx, stk.vmctx_membase_field);
    }
    if (opts.cancel_points) {
        try ops.emitCancelPoint(&code);
    }
    if (opts.hotness_tracking) {
        try ops.emitHotnessCheck(&code, local_idx);
    }
    if (frame.has_osr_state) try osr.emitCountdownInit(&code);

    try ctrl.append(allocator, .{
        .kind = .func,
        .params = NO_KINDS,
        .results = result_kinds,
        .base_height = 0,
        .parent_floor = 0,
    });

    // ── Single-Pass Bytecode Loop ───────────────────────────────────────
    const bytes = func.code;
    var ip: usize = 0;
    var loop_depth: u32 = 0;
    var fused_cc: ?Cc = null;
    var func_closed = false;

    while (ip < bytes.len) {
        if (ctrl.items.len == 0) return error.InvalidBytecode;
        const op_offset = ip;
        const raw_op = bytes[ip];
        ip += 1;
        const op: Opcode = @fromBackingInt(raw_op);
        const cur = &ctrl.items[ctrl.items.len - 1];

        const active_fused_cc = fused_cc;
        fused_cc = null;
        if (active_fused_cc != null and op != .br_if and op != .@"if") {
            return error.InvalidBytecode;
        }

        if (cur.is_unreachable) {
            switch (op) {
                .block, .loop, .@"if" => {
                    if (ctrl.items.len >= stk.max_baseline_ctrl_depth) return error.BaselineUnsupported;
                    const sig = try readBlockSig(bytes, &ip, module, fa);
                    try ctrl.append(allocator, .{
                        .kind = switch (op) {
                            .block => .block,
                            .loop => .loop,
                            .@"if" => .@"if",
                            else => unreachable,
                        },
                        .params = sig.params,
                        .results = sig.results,
                        .base_height = stack.depth(),
                        .parent_floor = stack.ctrl_floor,
                        .entered_unreachable = true,
                        .is_unreachable = true,
                    });
                },
                .@"else" => {
                    if (cur.kind != .@"if" or cur.has_else) return error.InvalidBytecode;
                    if (!cur.entered_unreachable) {
                        if (cur.else_patch) |ep| {
                            code.patchRel32(ep, code.len());
                            cur.else_patch = null;
                        }
                        cur.has_else = true;
                        cur.is_unreachable = false;
                        try stack.resetToCanonical(cur.base_height, cur.params, cur.base_height);
                    } else {
                        cur.has_else = true;
                    }
                },
                .end => {
                    var finished = ctrl.pop().?;
                    defer finished.end_patches.deinit(allocator);
                    if (finished.kind == .loop and !finished.entered_unreachable) loop_depth -= 1;
                    if (finished.kind == .func) {
                        func_closed = true;
                        break;
                    }
                    if (finished.entered_unreachable) continue;

                    // An `if` without `else` must have `params == results`.
                    if (finished.kind == .@"if" and !finished.has_else and !kindsEqual(finished.params, finished.results)) {
                        return error.InvalidBytecode;
                    }

                    var reaches_end = finished.then_fell_through or finished.has_branch_to_end;
                    if (finished.else_patch) |ep| {
                        code.patchRel32(ep, code.len());
                        reaches_end = true;
                    }
                    const end_off = code.len();
                    for (finished.end_patches.items) |po| code.patchRel32(po, end_off);
                    patchTableEntries(&code, &table_patches, ctrl.items.len, end_off);

                    if (reaches_end) {
                        try stack.resetToCanonical(finished.base_height, finished.results, finished.parent_floor);
                        ctrl.items[ctrl.items.len - 1].is_unreachable = false;
                    } else {
                        stack.truncateTo(finished.base_height);
                        stack.ctrl_floor = finished.parent_floor;
                        ctrl.items[ctrl.items.len - 1].is_unreachable = true;
                    }
                },
                else => try skipDeadOpImmediates(op, bytes, &ip),
            }
            continue;
        }

        // Compare + `br_if` / `if` fusion check.
        if (decodeIntCmpOpcode(op)) |cmp_info| {
            if (ip < bytes.len) {
                const next_op = bytes[ip];
                if (next_op == @backingInt(Opcode.br_if)) {
                    fused_cc = try ops.emitIntCmpFlags(&code, &stack, cmp_info.cmp, cmp_info.is64);
                    continue;
                }
                const op_arity: usize = if (cmp_info.cmp == .eqz) 1 else 2;
                if (next_op == @backingInt(Opcode.@"if") and stack.depth() == op_arity and stack.ctrl_floor == 0 and
                    ip + 1 < bytes.len and (bytes[ip + 1] == 0x40 or bytes[ip + 1] >= 0x6F))
                {
                    fused_cc = try ops.emitIntCmpFlags(&code, &stack, cmp_info.cmp, cmp_info.is64);
                    continue;
                }
            }
            try ops.emitIntCmp(&code, &stack, cmp_info.cmp, cmp_info.is64);
            continue;
        }

        switch (op) {
            .@"unreachable" => {
                try ops.emitTrapHelperCall(&code, stk.vmctx_trap_unreachable_fn_field);
                cur.is_unreachable = true;
                stack.truncateTo(cur.base_height);
            },
            .nop => {},

            .block => {
                if (ctrl.items.len >= stk.max_baseline_ctrl_depth) return error.BaselineUnsupported;
                const sig = try readBlockSig(bytes, &ip, module, fa);
                try stack.expectTopKinds(sig.params);
                const base_h = stack.depth() - sig.params.len;
                const prev_floor = stack.ctrl_floor;
                try stack.spillBelow(&code, stack.depth());
                stack.ctrl_floor = base_h;
                try ctrl.append(allocator, .{
                    .kind = .block,
                    .start = op_offset,
                    .params = sig.params,
                    .results = sig.results,
                    .base_height = base_h,
                    .parent_floor = prev_floor,
                });
            },
            .loop => {
                if (ctrl.items.len >= stk.max_baseline_ctrl_depth) return error.BaselineUnsupported;
                const sig = try readBlockSig(bytes, &ip, module, fa);
                try stack.expectTopKinds(sig.params);
                const base_h = stack.depth() - sig.params.len;
                const prev_floor = stack.ctrl_floor;
                try stack.spillBelow(&code, stack.depth());
                const loop_start = code.len();
                loop_depth += 1;
                if (opts.cancel_points) try ops.emitCancelPoint(&code);
                if (opts.osr_capture) |capture| if (capture.loop_offset == op_offset) {
                    try capture.record(frame, local_kinds, &stack, ctrl.items);
                };
                if (frame.has_osr_state) {
                    try osr_polls.emitHeader(&code, @intCast(op_offset));
                } else if (opts.hotness_tracking and loop_depth == 1) {
                    try ops.emitHotnessCheck(&code, local_idx);
                }
                stack.ctrl_floor = base_h;
                try ctrl.append(allocator, .{
                    .kind = .loop,
                    .start = op_offset,
                    .params = sig.params,
                    .results = sig.results,
                    .base_height = base_h,
                    .parent_floor = prev_floor,
                    .loop_start = loop_start,
                });
            },
            .@"if" => {
                if (ctrl.items.len >= stk.max_baseline_ctrl_depth) return error.BaselineUnsupported;
                const sig = try readBlockSig(bytes, &ip, module, fa);
                var else_patch: usize = undefined;
                var base_h: usize = undefined;
                const prev_floor = stack.ctrl_floor;
                if (active_fused_cc) |cc| {
                    if (sig.params.len != 0) return error.InvalidBytecode;
                    base_h = stack.depth();
                    else_patch = try code.jccRel32(cc.invert());
                } else {
                    const cond_e = try stack.popKind(.i32);
                    try stack.expectTopKinds(sig.params);
                    base_h = stack.depth() - sig.params.len;
                    // Materialize condition in `.rax` AFTER spilling entries below it?
                    // Note: `cond_e` is already popped, so if `cond_e` was in a reg,
                    // copy it to `.r11` (never touched by `spillBelow`) before spilling!
                    try stack.loadLocToReg(&code, cond_e.loc, .i32, .r11);
                    try stack.spillBelow(&code, stack.depth());
                    try code.testRegReg(.r11, .r11, false);
                    else_patch = try code.jccRel32(.e);
                }
                stack.ctrl_floor = base_h;
                try ctrl.append(allocator, .{
                    .kind = .@"if",
                    .start = op_offset,
                    .params = sig.params,
                    .results = sig.results,
                    .base_height = base_h,
                    .parent_floor = prev_floor,
                    .else_patch = else_patch,
                });
            },
            .@"else" => {
                if (cur.kind != .@"if" or cur.has_else) return error.InvalidBytecode;
                if (stack.depth() != cur.base_height + cur.results.len) return error.InvalidBytecode;
                try stack.moveTopToCanonicalSlots(&code, cur.results, cur.base_height);
                const jmp_end = try code.jmpRel32();
                try cur.end_patches.append(allocator, jmp_end);
                cur.then_fell_through = true;
                if (cur.else_patch) |ep| {
                    code.patchRel32(ep, code.len());
                    cur.else_patch = null;
                }
                cur.has_else = true;
                try stack.resetToCanonical(cur.base_height, cur.params, cur.base_height);
            },
            .end => {
                var finished = ctrl.pop().?;
                defer finished.end_patches.deinit(allocator);
                if (finished.kind == .loop) loop_depth -= 1;
                if (finished.kind == .@"if" and !finished.has_else and !kindsEqual(finished.params, finished.results)) {
                    return error.InvalidBytecode;
                }
                if (stack.depth() != finished.base_height + finished.results.len) {
                    return error.InvalidBytecode;
                }
                if (finished.kind == .func) {
                    try ops.emitReturnEpilogue(&code, &stack, finished.results);
                    func_closed = true;
                    break;
                }
                try stack.moveTopToCanonicalSlots(&code, finished.results, finished.base_height);
                if (finished.else_patch) |ep| code.patchRel32(ep, code.len());
                const end_off = code.len();
                for (finished.end_patches.items) |po| code.patchRel32(po, end_off);
                patchTableEntries(&code, &table_patches, ctrl.items.len, end_off);
                try stack.resetToCanonical(finished.base_height, finished.results, finished.parent_floor);
            },

            .br => {
                const depth = try readU32(bytes, &ip);
                if (depth >= ctrl.items.len) return error.InvalidBytecode;
                const target_idx = ctrl.items.len - 1 - depth;
                const target = &ctrl.items[target_idx];
                if (target.kind == .func) {
                    try ops.emitReturnEpilogue(&code, &stack, target.results);
                } else if (target.kind == .loop) {
                    try stack.moveTopToCanonicalSlots(&code, target.params, target.base_height);
                    const j = try code.jmpRel32();
                    code.patchRel32(j, target.loop_start);
                } else {
                    try stack.moveTopToCanonicalSlots(&code, target.results, target.base_height);
                    target.has_branch_to_end = true;
                    try target.end_patches.append(allocator, try code.jmpRel32());
                }
                cur.is_unreachable = true;
                stack.truncateTo(cur.base_height);
            },
            .br_if => {
                const depth = try readU32(bytes, &ip);
                if (depth >= ctrl.items.len) return error.InvalidBytecode;
                const target_idx = ctrl.items.len - 1 - depth;
                const target = &ctrl.items[target_idx];

                const cc: Cc = if (active_fused_cc) |fcc| fcc else blk: {
                    const creg = try stack.popToRegKind(&code, .i32, .rax);
                    try code.testRegReg(creg, creg, false);
                    break :blk .ne;
                };

                const bkinds = target.branchKinds();
                try stack.expectTopKinds(bkinds);

                if (bkinds.len == 0 and target.kind != .func) {
                    const j = try code.jccRel32(cc);
                    if (target.kind == .loop) {
                        code.patchRel32(j, target.loop_start);
                    } else {
                        target.has_branch_to_end = true;
                        try target.end_patches.append(allocator, j);
                    }
                } else {
                    const skip_j = try code.jccRel32(cc.invert());
                    if (target.kind == .func) {
                        try ops.emitReturnEpilogue(&code, &stack, target.results);
                    } else if (target.kind == .loop) {
                        try stack.copyTopToCanonicalSlots(&code, bkinds, target.base_height);
                        const j = try code.jmpRel32();
                        code.patchRel32(j, target.loop_start);
                    } else {
                        try stack.copyTopToCanonicalSlots(&code, bkinds, target.base_height);
                        target.has_branch_to_end = true;
                        try target.end_patches.append(allocator, try code.jmpRel32());
                    }
                    code.patchRel32(skip_j, code.len());
                }
            },
            .br_table => {
                const count = try readU32(bytes, &ip);
                const targets = try fa.alloc(u32, count);
                for (0..count) |ti| targets[ti] = try readU32(bytes, &ip);
                const default_depth = try readU32(bytes, &ip);
                if (default_depth >= ctrl.items.len) return error.InvalidBytecode;

                const def_frame_idx = ctrl.items.len - 1 - default_depth;
                const def_frame = &ctrl.items[def_frame_idx];
                const expected_bkinds = def_frame.branchKinds();
                for (targets) |d| {
                    if (d >= ctrl.items.len) return error.InvalidBytecode;
                    if (!kindsEqual(ctrl.items[ctrl.items.len - 1 - d].branchKinds(), expected_bkinds)) {
                        return error.InvalidBytecode;
                    }
                }

                const idx_e = try stack.popKind(.i32);
                try stack.expectTopKinds(expected_bkinds);
                try stack.loadLocToReg(&code, idx_e.loc, .i32, .r11);
                try code.movRegReg32(.r11, .r11);

                var fast_direct = (expected_bkinds.len == 0 and count > 0 and def_frame.kind != .func);
                if (fast_direct) {
                    for (targets) |d| {
                        if (ctrl.items[ctrl.items.len - 1 - d].kind == .func) {
                            fast_direct = false;
                            break;
                        }
                    }
                }

                if (fast_direct) {
                    try code.cmpRegImm32(.r11, @intCast(count), false);
                    const def_j = try code.jccRel32(.ae);
                    if (def_frame.kind == .loop) {
                        code.patchRel32(def_j, def_frame.loop_start);
                    } else {
                        def_frame.has_branch_to_end = true;
                        try def_frame.end_patches.append(allocator, def_j);
                    }

                    try code.emitSlice(&.{ 0x4C, 0x8D, 0x15 });
                    const lea_disp = code.len();
                    try code.emitI32(0);
                    try code.emitSlice(&.{ 0x4F, 0x63, 0x1C, 0x9A });
                    try code.addRegReg(.r10, .r11, true);
                    try code.jmpReg(.r10);

                    const table_off = code.len();
                    code.patchRel32(lea_disp, table_off);
                    for (targets) |d| {
                        const tf_idx = ctrl.items.len - 1 - d;
                        const tf = &ctrl.items[tf_idx];
                        const entry_off = code.len();
                        try code.emitI32(0);
                        if (tf.kind == .loop) {
                            const rel: i32 = @intCast(@as(i64, @intCast(tf.loop_start)) - @as(i64, @intCast(table_off)));
                            code.patchI32(entry_off, rel);
                        } else {
                            tf.has_branch_to_end = true;
                            try table_patches.append(allocator, .{
                                .entry_off = entry_off,
                                .base_off = table_off,
                                .target_frame_idx = tf_idx,
                            });
                        }
                    }
                } else {
                    if (count > 0) {
                        try code.cmpRegImm32(.r11, @intCast(count), false);
                        const def_j = try code.jccRel32(.ae);

                        try code.emitSlice(&.{ 0x4C, 0x8D, 0x15 });
                        const lea_disp = code.len();
                        try code.emitI32(0);
                        try code.emitSlice(&.{ 0x4F, 0x63, 0x1C, 0x9A });
                        try code.addRegReg(.r10, .r11, true);
                        try code.jmpReg(.r10);

                        const table_off = code.len();
                        code.patchRel32(lea_disp, table_off);
                        const entry_offs = try fa.alloc(usize, count);
                        for (0..count) |ti| {
                            entry_offs[ti] = code.len();
                            try code.emitI32(0);
                        }

                        code.patchRel32(def_j, code.len());
                        try emitBranchStub(&code, &stack, def_frame, allocator);

                        var emitted_depth = std.AutoHashMap(u32, usize).init(fa);
                        for (targets, 0..) |d, ti| {
                            const stub_off = if (emitted_depth.get(d)) |off| off else blk: {
                                const off = code.len();
                                try emitted_depth.put(d, off);
                                const tf = &ctrl.items[ctrl.items.len - 1 - d];
                                try emitBranchStub(&code, &stack, tf, allocator);
                                break :blk off;
                            };
                            const rel: i32 = @intCast(@as(i64, @intCast(stub_off)) - @as(i64, @intCast(table_off)));
                            code.patchI32(entry_offs[ti], rel);
                        }
                    } else {
                        try emitBranchStub(&code, &stack, def_frame, allocator);
                    }
                }

                cur.is_unreachable = true;
                stack.truncateTo(cur.base_height);
            },
            .@"return" => {
                try ops.emitReturnEpilogue(&code, &stack, result_kinds);
                cur.is_unreachable = true;
                stack.truncateTo(cur.base_height);
            },

            .call => {
                const fidx = try readU32(bytes, &ip);
                const callee_ft = module.getFuncType(fidx) orelse return error.InvalidBytecode;
                try ops.emitCallCommon(
                    &code,
                    &stack,
                    callee_ft,
                    .{ .direct = .{
                        .func_idx = fidx,
                        .import_count = module.import_function_count,
                        .lowering = opts.local_call_lowering,
                    } },
                    &call_patches,
                    uses_memory,
                );
            },
            .call_indirect => {
                const tidx = try readU32(bytes, &ip);
                const table_idx = try readU32(bytes, &ip);
                if (tidx >= module.types.len) return error.InvalidBytecode;
                if ((try tableElemKindByIdx(module, table_idx)) != .funcref) return error.InvalidBytecode;
                const callee_ft = module.types[tidx];
                try ops.emitCallIndirect(&code, &stack, callee_ft, tidx, table_idx, &call_patches, uses_memory);
            },
            .call_ref => return error.BaselineUnsupported,

            // ── Parametric ──────────────────────────────────────────────
            .drop => _ = try stack.pop(),
            .select => try ops.emitSelect(&code, &stack, null),
            .select_t => {
                const vec_len = try readU32(bytes, &ip);
                if (vec_len != 1 or ip >= bytes.len) return error.BaselineUnsupported;
                const raw_vt = bytes[ip];
                ip += 1;
                const ek: ValKind = switch (raw_vt) {
                    0x7F => .i32,
                    0x7E => .i64,
                    0x7D => .f32,
                    0x7C => .f64,
                    0x70 => .funcref,
                    0x6F => .externref,
                    else => return error.BaselineUnsupported,
                };
                try ops.emitSelect(&code, &stack, ek);
            },

            // ── Locals & Globals ────────────────────────────────────────
            .local_get => {
                const idx = try readU32(bytes, &ip);
                if (idx >= total_locals) return error.InvalidBytecode;
                try stack.pushLocal(idx, local_kinds[idx]);
            },
            .local_set => {
                const idx = try readU32(bytes, &ip);
                if (idx >= total_locals) return error.InvalidBytecode;
                const top = try stack.peek();
                if (top.kind != local_kinds[idx]) return error.InvalidBytecode;
                // CRITICAL: flush pending `.local(idx)` entries BELOW top BEFORE
                // popping `val` so `flushLocalBelow` cannot reuse `val`'s register!
                try stack.flushLocalBelow(&code, idx, stack.depth() - 1);
                const val = try stack.popKind(local_kinds[idx]);
                try stack.storeLocToMem(&code, .rbp, frame.localOffset(idx), val.loc, local_kinds[idx], .rax);
            },
            .local_tee => {
                const idx = try readU32(bytes, &ip);
                if (idx >= total_locals) return error.InvalidBytecode;
                const top = try stack.peek();
                if (top.kind != local_kinds[idx]) return error.InvalidBytecode;
                try stack.flushLocalBelow(&code, idx, stack.depth() - 1);
                const top_after = stack.entries.items[stack.depth() - 1];
                const dst_off = frame.localOffset(idx);
                if (!(top_after.loc == .local and top_after.loc.local == idx)) {
                    try stack.storeLocToMem(&code, .rbp, dst_off, top_after.loc, local_kinds[idx], .rax);
                }
            },
            .global_get => {
                const idx = try readU32(bytes, &ip);
                const kind = try globalKindByIdx(module, idx);
                try ops.emitGlobalGet(&code, &stack, global_offsets, idx, kind);
            },
            .global_set => {
                const idx = try readU32(bytes, &ip);
                const kind = try globalKindByIdx(module, idx);
                try ops.emitGlobalSet(&code, &stack, global_offsets, idx, kind);
            },

            // ── Tables & References ─────────────────────────────────────
            .table_get => {
                const tidx = try readU32(bytes, &ip);
                try ops.emitTableGet(&code, &stack, tidx, try tableElemKindByIdx(module, tidx));
            },
            .table_set => {
                const tidx = try readU32(bytes, &ip);
                try ops.emitTableSet(&code, &stack, tidx, try tableElemKindByIdx(module, tidx));
            },
            .ref_null => {
                const ht = try readS33(bytes, &ip);
                const rk: ValKind = switch (ht) {
                    -16 => .funcref,
                    -17 => .externref,
                    else => return error.BaselineUnsupported,
                };
                try stack.push(.{ .loc = .{ .const_i64 = 0 }, .kind = rk });
            },
            .ref_is_null => try ops.emitRefIsNull(&code, &stack),
            .ref_func => try ops.emitRefFunc(&code, &stack, try readU32(bytes, &ip)),

            // ── Memory ──────────────────────────────────────────────────
            .i32_load => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 4, false, .i32, opts.guard_page_bounds_elision),
            .i64_load => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 8, false, .i64, opts.guard_page_bounds_elision),
            .f32_load => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 4, false, .f32, opts.guard_page_bounds_elision),
            .f64_load => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 8, false, .f64, opts.guard_page_bounds_elision),
            .i32_load8_s => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 1, true, .i32, opts.guard_page_bounds_elision),
            .i32_load8_u => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 1, false, .i32, opts.guard_page_bounds_elision),
            .i32_load16_s => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 2, true, .i32, opts.guard_page_bounds_elision),
            .i32_load16_u => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 2, false, .i32, opts.guard_page_bounds_elision),
            .i64_load8_s => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 1, true, .i64, opts.guard_page_bounds_elision),
            .i64_load8_u => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 1, false, .i64, opts.guard_page_bounds_elision),
            .i64_load16_s => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 2, true, .i64, opts.guard_page_bounds_elision),
            .i64_load16_u => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 2, false, .i64, opts.guard_page_bounds_elision),
            .i64_load32_s => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 4, true, .i64, opts.guard_page_bounds_elision),
            .i64_load32_u => try ops.emitMemLoad(&code, &stack, try readMemArg(bytes, &ip), 4, false, .i64, opts.guard_page_bounds_elision),

            .i32_store => try ops.emitMemStore(&code, &stack, try readMemArg(bytes, &ip), 4, .i32, opts.guard_page_bounds_elision),
            .i64_store => try ops.emitMemStore(&code, &stack, try readMemArg(bytes, &ip), 8, .i64, opts.guard_page_bounds_elision),
            .f32_store => try ops.emitMemStore(&code, &stack, try readMemArg(bytes, &ip), 4, .f32, opts.guard_page_bounds_elision),
            .f64_store => try ops.emitMemStore(&code, &stack, try readMemArg(bytes, &ip), 8, .f64, opts.guard_page_bounds_elision),
            .i32_store8 => try ops.emitMemStore(&code, &stack, try readMemArg(bytes, &ip), 1, .i32, opts.guard_page_bounds_elision),
            .i32_store16 => try ops.emitMemStore(&code, &stack, try readMemArg(bytes, &ip), 2, .i32, opts.guard_page_bounds_elision),
            .i64_store8 => try ops.emitMemStore(&code, &stack, try readMemArg(bytes, &ip), 1, .i64, opts.guard_page_bounds_elision),
            .i64_store16 => try ops.emitMemStore(&code, &stack, try readMemArg(bytes, &ip), 2, .i64, opts.guard_page_bounds_elision),
            .i64_store32 => try ops.emitMemStore(&code, &stack, try readMemArg(bytes, &ip), 4, .i64, opts.guard_page_bounds_elision),

            .memory_size => {
                if ((try readU32(bytes, &ip)) != 0) return error.BaselineUnsupported;
                try ops.emitMemorySize(&code, &stack);
            },
            .memory_grow => {
                if ((try readU32(bytes, &ip)) != 0) return error.BaselineUnsupported;
                try ops.emitMemoryGrow(&code, &stack);
            },

            // ── Constants ───────────────────────────────────────────────
            .i32_const => try stack.pushConstI32(try readI32(bytes, &ip)),
            .i64_const => try stack.pushConstI64(try readI64(bytes, &ip)),
            .f32_const => {
                if (ip + 4 > bytes.len) return error.InvalidBytecode;
                const bits = std.mem.readInt(u32, bytes[ip..][0..4], .little);
                ip += 4;
                try stack.pushConstF32(bits);
            },
            .f64_const => {
                if (ip + 8 > bytes.len) return error.InvalidBytecode;
                const bits = std.mem.readInt(u64, bytes[ip..][0..8], .little);
                ip += 8;
                try stack.pushConstF64(bits);
            },

            // ── Float Comparisons ───────────────────────────────────────
            .f32_eq => try flt.emitFloatCmp(&code, &stack, .eq, true),
            .f32_ne => try flt.emitFloatCmp(&code, &stack, .ne, true),
            .f32_lt => try flt.emitFloatCmp(&code, &stack, .lt, true),
            .f32_gt => try flt.emitFloatCmp(&code, &stack, .gt, true),
            .f32_le => try flt.emitFloatCmp(&code, &stack, .le, true),
            .f32_ge => try flt.emitFloatCmp(&code, &stack, .ge, true),
            .f64_eq => try flt.emitFloatCmp(&code, &stack, .eq, false),
            .f64_ne => try flt.emitFloatCmp(&code, &stack, .ne, false),
            .f64_lt => try flt.emitFloatCmp(&code, &stack, .lt, false),
            .f64_gt => try flt.emitFloatCmp(&code, &stack, .gt, false),
            .f64_le => try flt.emitFloatCmp(&code, &stack, .le, false),
            .f64_ge => try flt.emitFloatCmp(&code, &stack, .ge, false),

            // ── Integer Arithmetic ──────────────────────────────────────
            .i32_clz => try ops.emitBitCount(&code, &stack, .clz, false),
            .i32_ctz => try ops.emitBitCount(&code, &stack, .ctz, false),
            .i32_popcnt => try ops.emitBitCount(&code, &stack, .popcnt, false),
            .i32_add => try ops.emitIntBinOp(&code, &stack, .add, false),
            .i32_sub => try ops.emitIntBinOp(&code, &stack, .sub, false),
            .i32_mul => try ops.emitIntBinOp(&code, &stack, .mul, false),
            .i32_div_s => try ops.emitIntDivRem(&code, &stack, .div_s, false),
            .i32_div_u => try ops.emitIntDivRem(&code, &stack, .div_u, false),
            .i32_rem_s => try ops.emitIntDivRem(&code, &stack, .rem_s, false),
            .i32_rem_u => try ops.emitIntDivRem(&code, &stack, .rem_u, false),
            .i32_and => try ops.emitIntBinOp(&code, &stack, .@"and", false),
            .i32_or => try ops.emitIntBinOp(&code, &stack, .@"or", false),
            .i32_xor => try ops.emitIntBinOp(&code, &stack, .xor, false),
            .i32_shl => try ops.emitIntShift(&code, &stack, .shl, false),
            .i32_shr_s => try ops.emitIntShift(&code, &stack, .shr_s, false),
            .i32_shr_u => try ops.emitIntShift(&code, &stack, .shr_u, false),
            .i32_rotl => try ops.emitIntShift(&code, &stack, .rotl, false),
            .i32_rotr => try ops.emitIntShift(&code, &stack, .rotr, false),

            .i64_clz => try ops.emitBitCount(&code, &stack, .clz, true),
            .i64_ctz => try ops.emitBitCount(&code, &stack, .ctz, true),
            .i64_popcnt => try ops.emitBitCount(&code, &stack, .popcnt, true),
            .i64_add => try ops.emitIntBinOp(&code, &stack, .add, true),
            .i64_sub => try ops.emitIntBinOp(&code, &stack, .sub, true),
            .i64_mul => try ops.emitIntBinOp(&code, &stack, .mul, true),
            .i64_div_s => try ops.emitIntDivRem(&code, &stack, .div_s, true),
            .i64_div_u => try ops.emitIntDivRem(&code, &stack, .div_u, true),
            .i64_rem_s => try ops.emitIntDivRem(&code, &stack, .rem_s, true),
            .i64_rem_u => try ops.emitIntDivRem(&code, &stack, .rem_u, true),
            .i64_and => try ops.emitIntBinOp(&code, &stack, .@"and", true),
            .i64_or => try ops.emitIntBinOp(&code, &stack, .@"or", true),
            .i64_xor => try ops.emitIntBinOp(&code, &stack, .xor, true),
            .i64_shl => try ops.emitIntShift(&code, &stack, .shl, true),
            .i64_shr_s => try ops.emitIntShift(&code, &stack, .shr_s, true),
            .i64_shr_u => try ops.emitIntShift(&code, &stack, .shr_u, true),
            .i64_rotl => try ops.emitIntShift(&code, &stack, .rotl, true),
            .i64_rotr => try ops.emitIntShift(&code, &stack, .rotr, true),

            // ── Float Arithmetic ────────────────────────────────────────
            .f32_abs => try flt.emitFloatUnOp(&code, &stack, .abs, true),
            .f32_neg => try flt.emitFloatUnOp(&code, &stack, .neg, true),
            .f32_ceil => try flt.emitFloatUnOp(&code, &stack, .ceil, true),
            .f32_floor => try flt.emitFloatUnOp(&code, &stack, .floor, true),
            .f32_trunc => try flt.emitFloatUnOp(&code, &stack, .trunc, true),
            .f32_nearest => try flt.emitFloatUnOp(&code, &stack, .nearest, true),
            .f32_sqrt => try flt.emitFloatUnOp(&code, &stack, .sqrt, true),
            .f32_add => try flt.emitFloatBinOp(&code, &stack, .add, true),
            .f32_sub => try flt.emitFloatBinOp(&code, &stack, .sub, true),
            .f32_mul => try flt.emitFloatBinOp(&code, &stack, .mul, true),
            .f32_div => try flt.emitFloatBinOp(&code, &stack, .div, true),
            .f32_min => try flt.emitFloatBinOp(&code, &stack, .min, true),
            .f32_max => try flt.emitFloatBinOp(&code, &stack, .max, true),
            .f32_copysign => try flt.emitFloatBinOp(&code, &stack, .copysign, true),

            .f64_abs => try flt.emitFloatUnOp(&code, &stack, .abs, false),
            .f64_neg => try flt.emitFloatUnOp(&code, &stack, .neg, false),
            .f64_ceil => try flt.emitFloatUnOp(&code, &stack, .ceil, false),
            .f64_floor => try flt.emitFloatUnOp(&code, &stack, .floor, false),
            .f64_trunc => try flt.emitFloatUnOp(&code, &stack, .trunc, false),
            .f64_nearest => try flt.emitFloatUnOp(&code, &stack, .nearest, false),
            .f64_sqrt => try flt.emitFloatUnOp(&code, &stack, .sqrt, false),
            .f64_add => try flt.emitFloatBinOp(&code, &stack, .add, false),
            .f64_sub => try flt.emitFloatBinOp(&code, &stack, .sub, false),
            .f64_mul => try flt.emitFloatBinOp(&code, &stack, .mul, false),
            .f64_div => try flt.emitFloatBinOp(&code, &stack, .div, false),
            .f64_min => try flt.emitFloatBinOp(&code, &stack, .min, false),
            .f64_max => try flt.emitFloatBinOp(&code, &stack, .max, false),
            .f64_copysign => try flt.emitFloatBinOp(&code, &stack, .copysign, false),

            // ── Conversions & Sign Extensions ───────────────────────────
            .i32_wrap_i64 => try ops.emitWrapI64(&code, &stack),
            .i32_trunc_f32_s => try flt.emitTruncFloatToInt(&code, &stack, true, true, true),
            .i32_trunc_f32_u => try flt.emitTruncFloatToInt(&code, &stack, true, false, true),
            .i32_trunc_f64_s => try flt.emitTruncFloatToInt(&code, &stack, true, true, false),
            .i32_trunc_f64_u => try flt.emitTruncFloatToInt(&code, &stack, true, false, false),
            .i64_extend_i32_s => try ops.emitExtendI32(&code, &stack, true),
            .i64_extend_i32_u => try ops.emitExtendI32(&code, &stack, false),
            .i64_trunc_f32_s => try flt.emitTruncFloatToInt(&code, &stack, false, true, true),
            .i64_trunc_f32_u => try flt.emitTruncFloatToInt(&code, &stack, false, false, true),
            .i64_trunc_f64_s => try flt.emitTruncFloatToInt(&code, &stack, false, true, false),
            .i64_trunc_f64_u => try flt.emitTruncFloatToInt(&code, &stack, false, false, false),

            .f32_convert_i32_s => try flt.emitConvertIntToFloat(&code, &stack, true, false, true),
            .f32_convert_i32_u => try flt.emitConvertIntToFloat(&code, &stack, true, false, false),
            .f32_convert_i64_s => try flt.emitConvertIntToFloat(&code, &stack, true, true, true),
            .f32_convert_i64_u => try flt.emitConvertIntToFloat(&code, &stack, true, true, false),
            .f32_demote_f64 => try flt.emitFloatWidthConv(&code, &stack, true),
            .f64_convert_i32_s => try flt.emitConvertIntToFloat(&code, &stack, false, false, true),
            .f64_convert_i32_u => try flt.emitConvertIntToFloat(&code, &stack, false, false, false),
            .f64_convert_i64_s => try flt.emitConvertIntToFloat(&code, &stack, false, true, true),
            .f64_convert_i64_u => try flt.emitConvertIntToFloat(&code, &stack, false, true, false),
            .f64_promote_f32 => try flt.emitFloatWidthConv(&code, &stack, false),

            .i32_reinterpret_f32 => try flt.emitReinterpret(&code, &stack, .f32, .i32),
            .i64_reinterpret_f64 => try flt.emitReinterpret(&code, &stack, .f64, .i64),
            .f32_reinterpret_i32 => try flt.emitReinterpret(&code, &stack, .i32, .f32),
            .f64_reinterpret_i64 => try flt.emitReinterpret(&code, &stack, .i64, .f64),

            .i32_extend8_s => try ops.emitSignExtendNarrow(&code, &stack, 8, false),
            .i32_extend16_s => try ops.emitSignExtendNarrow(&code, &stack, 16, false),
            .i64_extend8_s => try ops.emitSignExtendNarrow(&code, &stack, 8, true),
            .i64_extend16_s => try ops.emitSignExtendNarrow(&code, &stack, 16, true),
            .i64_extend32_s => try ops.emitSignExtendNarrow(&code, &stack, 32, true),

            // ── 0xFC Extended Misc Opcodes ──────────────────────────────
            .misc_prefix => {
                const sub: MiscOpcode = @fromBackingInt(try readU32(bytes, &ip));
                switch (sub) {
                    .i32_trunc_sat_f32_s => try flt.emitTruncSatFloatToInt(&code, &stack, true, true, true),
                    .i32_trunc_sat_f32_u => try flt.emitTruncSatFloatToInt(&code, &stack, true, false, true),
                    .i32_trunc_sat_f64_s => try flt.emitTruncSatFloatToInt(&code, &stack, true, true, false),
                    .i32_trunc_sat_f64_u => try flt.emitTruncSatFloatToInt(&code, &stack, true, false, false),
                    .i64_trunc_sat_f32_s => try flt.emitTruncSatFloatToInt(&code, &stack, false, true, true),
                    .i64_trunc_sat_f32_u => try flt.emitTruncSatFloatToInt(&code, &stack, false, false, true),
                    .i64_trunc_sat_f64_s => try flt.emitTruncSatFloatToInt(&code, &stack, false, true, false),
                    .i64_trunc_sat_f64_u => try flt.emitTruncSatFloatToInt(&code, &stack, false, false, false),
                    .memory_init => {
                        const seg_idx = try readU32(bytes, &ip);
                        if ((try readU32(bytes, &ip)) != 0) return error.BaselineUnsupported;
                        try ops.emitMemoryOrTableInit(&code, &stack, seg_idx, 0, stk.vmctx_memory_init_fn_field);
                    },
                    .data_drop => try ops.emitDropSeg(&code, &stack, try readU32(bytes, &ip), stk.vmctx_data_drop_fn_field),
                    .memory_copy => {
                        if ((try readU32(bytes, &ip)) != 0) return error.BaselineUnsupported;
                        if ((try readU32(bytes, &ip)) != 0) return error.BaselineUnsupported;
                        try ops.emitMemoryBulk3(&code, &stack, stk.vmctx_mem_copy_fn_field);
                    },
                    .memory_fill => {
                        if ((try readU32(bytes, &ip)) != 0) return error.BaselineUnsupported;
                        try ops.emitMemoryBulk3(&code, &stack, stk.vmctx_mem_fill_fn_field);
                    },
                    .table_init => {
                        const seg_idx = try readU32(bytes, &ip);
                        const table_idx = try readU32(bytes, &ip);
                        try ops.emitMemoryOrTableInit(&code, &stack, seg_idx, table_idx, stk.vmctx_table_init_fn_field);
                    },
                    .elem_drop => try ops.emitDropSeg(&code, &stack, try readU32(bytes, &ip), stk.vmctx_elem_drop_fn_field),
                    .table_grow => {
                        const tidx = try readU32(bytes, &ip);
                        try ops.emitTableGrow(&code, &stack, tidx, try tableElemKindByIdx(module, tidx));
                    },
                    .table_size => try ops.emitTableSize(&code, &stack, try readU32(bytes, &ip)),
                    else => return error.BaselineUnsupported,
                }
            },

            else => return error.BaselineUnsupported,
        }
    }

    // Strict post-loop closure verification: the outer function frame must
    // have closed at exact EOF with zero dangling control frames or br_table patches.
    if (!func_closed or ip != bytes.len or ctrl.items.len != 0 or
        table_patches.items.len != 0 or fused_cc != null)
    {
        return error.InvalidBytecode;
    }

    try osr_polls.emitOutOfLine(&code, local_idx);

    const final_frame_size = frame.frameSize(stack.max_depth);
    if (final_frame_size >= stk.max_baseline_frame_bytes) return error.BaselineUnsupported;
    code.patchI32(frame_patch_off, @intCast(final_frame_size));

    return .{
        .code = try code.bytes.toOwnedSlice(allocator),
        .call_patches = try call_patches.toOwnedSlice(allocator),
    };
}

fn emitBranchStub(
    code: *CodeBuffer,
    stack: *const ValueStack,
    target: *CtrlFrame,
    allocator: std.mem.Allocator,
) BaselineError!void {
    if (target.kind == .func) {
        try ops.emitReturnEpilogue(code, stack, target.results);
    } else if (target.kind == .loop) {
        try stack.copyTopToCanonicalSlots(code, target.params, target.base_height);
        const j = try code.jmpRel32();
        code.patchRel32(j, target.loop_start);
    } else {
        try stack.copyTopToCanonicalSlots(code, target.results, target.base_height);
        target.has_branch_to_end = true;
        try target.end_patches.append(allocator, try code.jmpRel32());
    }
}

fn patchTableEntries(
    code: *CodeBuffer,
    table_patches: *std.ArrayList(TablePatch),
    frame_idx: usize,
    end_off: usize,
) void {
    var i: usize = 0;
    while (i < table_patches.items.len) {
        const tp = table_patches.items[i];
        if (tp.target_frame_idx == frame_idx) {
            const rel: i32 = @intCast(@as(i64, @intCast(end_off)) - @as(i64, @intCast(tp.base_off)));
            code.patchI32(tp.entry_off, rel);
            _ = table_patches.swapRemove(i);
        } else {
            i += 1;
        }
    }
}

/// Whether `bytes` contains a `loop`. Code this cannot decode counts as having
/// one; compiling it fails later anyway.
fn hasLoop(bytes: []const u8) bool {
    if (std.mem.indexOfScalar(u8, bytes, @backingInt(Opcode.loop)) == null) return false;
    var ip: usize = 0;
    while (ip < bytes.len) {
        const op: Opcode = @fromBackingInt(bytes[ip]);
        ip += 1;
        switch (op) {
            .loop => return true,
            .block, .@"if" => _ = readS33(bytes, &ip) catch return true,
            .@"else", .end => {},
            else => skipDeadOpImmediates(op, bytes, &ip) catch return true,
        }
    }
    return false;
}

/// Advance `ip` past the immediates of any supported non-control opcode.
pub fn skipDeadOpImmediates(op: Opcode, bytes: []const u8, ip: *usize) BaselineError!void {
    switch (op) {
        .@"unreachable", .nop, .@"return", .drop, .select, .ref_is_null => {},
        .br, .br_if, .call, .call_ref, .local_get, .local_set, .local_tee, .global_get, .global_set, .table_get, .table_set, .ref_func, .memory_size, .memory_grow => {
            _ = try readU32(bytes, ip);
        },
        .call_indirect => {
            _ = try readU32(bytes, ip);
            _ = try readU32(bytes, ip);
        },
        .br_table => {
            const n = try readU32(bytes, ip);
            for (0..n) |_| _ = try readU32(bytes, ip);
            _ = try readU32(bytes, ip);
        },
        .select_t => {
            const n = try readU32(bytes, ip);
            if (ip.* + n > bytes.len) return error.InvalidBytecode;
            ip.* += n;
        },
        .ref_null => _ = try readS33(bytes, ip),
        .i32_const => _ = try readI32(bytes, ip),
        .i64_const => _ = try readI64(bytes, ip),
        .f32_const => {
            if (ip.* + 4 > bytes.len) return error.InvalidBytecode;
            ip.* += 4;
        },
        .f64_const => {
            if (ip.* + 8 > bytes.len) return error.InvalidBytecode;
            ip.* += 8;
        },
        .i32_load, .i64_load, .f32_load, .f64_load, .i32_load8_s, .i32_load8_u, .i32_load16_s, .i32_load16_u, .i64_load8_s, .i64_load8_u, .i64_load16_s, .i64_load16_u, .i64_load32_s, .i64_load32_u, .i32_store, .i64_store, .f32_store, .f64_store, .i32_store8, .i32_store16, .i64_store8, .i64_store16, .i64_store32 => _ = try readMemArg(bytes, ip),
        .misc_prefix => {
            const sub: MiscOpcode = @fromBackingInt(try readU32(bytes, ip));
            switch (sub) {
                .i32_trunc_sat_f32_s, .i32_trunc_sat_f32_u, .i32_trunc_sat_f64_s, .i32_trunc_sat_f64_u, .i64_trunc_sat_f32_s, .i64_trunc_sat_f32_u, .i64_trunc_sat_f64_s, .i64_trunc_sat_f64_u => {},
                .data_drop, .memory_fill, .elem_drop, .table_grow, .table_size => _ = try readU32(bytes, ip),
                .memory_init, .memory_copy, .table_init => {
                    _ = try readU32(bytes, ip);
                    _ = try readU32(bytes, ip);
                },
                else => return error.BaselineUnsupported,
            }
        },
        .i32_eqz, .i32_eq, .i32_ne, .i32_lt_s, .i32_lt_u, .i32_gt_s, .i32_gt_u, .i32_le_s, .i32_le_u, .i32_ge_s, .i32_ge_u, .i64_eqz, .i64_eq, .i64_ne, .i64_lt_s, .i64_lt_u, .i64_gt_s, .i64_gt_u, .i64_le_s, .i64_le_u, .i64_ge_s, .i64_ge_u, .f32_eq, .f32_ne, .f32_lt, .f32_gt, .f32_le, .f32_ge, .f64_eq, .f64_ne, .f64_lt, .f64_gt, .f64_le, .f64_ge, .i32_clz, .i32_ctz, .i32_popcnt, .i32_add, .i32_sub, .i32_mul, .i32_div_s, .i32_div_u, .i32_rem_s, .i32_rem_u, .i32_and, .i32_or, .i32_xor, .i32_shl, .i32_shr_s, .i32_shr_u, .i32_rotl, .i32_rotr, .i64_clz, .i64_ctz, .i64_popcnt, .i64_add, .i64_sub, .i64_mul, .i64_div_s, .i64_div_u, .i64_rem_s, .i64_rem_u, .i64_and, .i64_or, .i64_xor, .i64_shl, .i64_shr_s, .i64_shr_u, .i64_rotl, .i64_rotr, .f32_abs, .f32_neg, .f32_ceil, .f32_floor, .f32_trunc, .f32_nearest, .f32_sqrt, .f32_add, .f32_sub, .f32_mul, .f32_div, .f32_min, .f32_max, .f32_copysign, .f64_abs, .f64_neg, .f64_ceil, .f64_floor, .f64_trunc, .f64_nearest, .f64_sqrt, .f64_add, .f64_sub, .f64_mul, .f64_div, .f64_min, .f64_max, .f64_copysign, .i32_wrap_i64, .i32_trunc_f32_s, .i32_trunc_f32_u, .i32_trunc_f64_s, .i32_trunc_f64_u, .i64_extend_i32_s, .i64_extend_i32_u, .i64_trunc_f32_s, .i64_trunc_f32_u, .i64_trunc_f64_s, .i64_trunc_f64_u, .f32_convert_i32_s, .f32_convert_i32_u, .f32_convert_i64_s, .f32_convert_i64_u, .f32_demote_f64, .f64_convert_i32_s, .f64_convert_i32_u, .f64_convert_i64_s, .f64_convert_i64_u, .f64_promote_f32, .i32_reinterpret_f32, .i64_reinterpret_f64, .f32_reinterpret_i32, .f64_reinterpret_i64, .i32_extend8_s, .i32_extend16_s, .i64_extend8_s, .i64_extend16_s, .i64_extend32_s => {},
        else => return error.BaselineUnsupported,
    }
}
