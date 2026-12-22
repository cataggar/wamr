//! x86-64 on-stack replacement (OSR) glue for the baseline JIT: the loop-header
//! countdown, its out-of-line poll, and the thunk that moves a live baseline
//! activation into optimized code.
//!
//! State-transfer contract. At a loop header the baseline compiler has flushed
//! every deferred value, so the whole Wasm state of the activation lives in its
//! frame: local `i` at `FrameLayout.localOffset(i)` and operand-stack entry `k`
//! (including the loop's own parameters) at `FrameLayout.stackSlotOffset(k)`.
//! No value is cached in a register, `rbx` holds the `VmCtx`, `r14` the OSR
//! countdown, and `rsp` is 16-byte aligned. The poll returns either 0 (keep running baseline code) or
//! the address of a thunk emitted by `emitTransferThunk`, which is entered with
//! exactly that machine state.
//!
//! The thunk calls the OSR function with the ordinary Wasm calling convention,
//! passing all locals followed by all operand-stack entries, then unwinds the
//! baseline frame and returns to the baseline function's caller. The baseline
//! frame therefore outlives the optimized continuation: stack arguments and the
//! caller's hidden return pointer stay addressable, and nothing about the
//! transfer is shared between threads or recursive activations.

const std = @import("std");
const builtin = @import("builtin");
const emit = @import("x86_64_emit.zig");
const stk = @import("x86_64_stack.zig");
const ops = @import("x86_64_ops.zig");

const Reg = emit.Reg;
const CodeBuffer = emit.CodeBuffer;
const FrameLayout = stk.FrameLayout;
const ValKind = stk.ValKind;

const shadow_bytes: u32 = if (builtin.os.tag == .windows) 32 else 0;
const max_reg_args: usize = stk.param_regs.len - 1;

const countdown_reg = stk.osr_countdown_reg;
/// `osr.Activation` in the frame: the countdown, live only during a poll, and
/// the number of polls so far.
const countdown_slot = FrameLayout.osr_state_offset;

/// Start the activation's countdown. The 32-bit load zero-extends, so storing
/// the whole slot also clears the poll count.
pub fn emitCountdownInit(code: *CodeBuffer) !void {
    try code.movRegMem32(countdown_reg, .rbx, stk.vmctx_osr_countdown_field);
    try code.movMemReg64(.rbp, countdown_slot, countdown_reg);
}

/// Loop headers of one function that still need their out-of-line poll.
pub const LoopPolls = struct {
    sites: std.ArrayList(Site) = .empty,

    const Site = struct {
        jump_patch: usize,
        resume_offset: usize,
        /// Bytecode offset of the `loop` opcode; identifies the header.
        loop_offset: u32,
    };

    pub fn deinit(self: *LoopPolls, allocator: std.mem.Allocator) void {
        self.sites.deinit(allocator);
    }

    pub fn emitHeader(self: *LoopPolls, code: *CodeBuffer, loop_offset: u32) !void {
        try code.subRegImm32(countdown_reg, 1, false);
        const jump_patch = try code.jccRel32(.le);
        try self.sites.append(code.allocator, .{
            .jump_patch = jump_patch,
            .resume_offset = code.len(),
            .loop_offset = loop_offset,
        });
    }

    pub fn emitOutOfLine(self: *const LoopPolls, code: *CodeBuffer, local_idx: u32) !void {
        if (self.sites.items.len == 0) return;

        const poll = code.len();
        try code.movRegMem64(.rax, .rbx, stk.vmctx_osr_poll_fn_field);
        try code.testRegReg(.rax, .rax, true);
        const have_helper = try code.jccRel32(.ne);
        // Tiering is not attached: `rax == 0` already means "stay".
        try code.movRegImm32Zero(countdown_reg, std.math.maxInt(i32));
        try code.ret();
        code.patchRel32(have_helper, code.len());
        const adjust: i32 = @intCast(shadow_bytes + 8);
        try code.subRegImm32(.rsp, adjust, true);
        try code.movRegReg(stk.param_regs[0], .rbx);
        try code.movRegImm32Zero(stk.param_regs[2], local_idx);
        try code.leaRegMem(stk.param_regs[3], .rbp, countdown_slot);
        try code.callReg(.rax);
        try code.movRegMem32(countdown_reg, .rbp, countdown_slot);
        try code.addRegImm32(.rsp, adjust, true);
        try code.ret();

        for (self.sites.items) |site| {
            code.patchRel32(site.jump_patch, code.len());
            try code.movRegImm32Zero(stk.param_regs[1], site.loop_offset);
            const call = try code.callRel32();
            code.patchRel32(call, poll);
            try code.testRegReg(.rax, .rax, true);
            const stay = try code.jccRel32(.e);
            code.patchRel32(stay, site.resume_offset);
            try code.jmpReg(.rax);
        }
    }
};

/// Everything the thunk needs to know about the baseline frame at one header.
pub const FrameState = struct {
    frame: FrameLayout,
    locals: []const ValKind,
    stack: []const ValKind,

    fn kind(self: FrameState, arg: usize) ValKind {
        return if (arg < self.locals.len) self.locals[arg] else self.stack[arg - self.locals.len];
    }

    fn offset(self: FrameState, arg: usize) i32 {
        return if (arg < self.locals.len)
            self.frame.localOffset(@intCast(arg))
        else
            self.frame.stackSlotOffset(arg - self.locals.len);
    }
};

/// Load a slot with the width of its type so the callee sees canonical
/// (zero-extended) 32-bit arguments whatever the slot's upper half holds.
fn loadSlot(code: *CodeBuffer, state: FrameState, arg: usize, dst: Reg) !void {
    if (state.kind(arg).is64()) {
        try code.movRegMem64(dst, .rbp, state.offset(arg));
    } else {
        try code.movRegMem32(dst, .rbp, state.offset(arg));
    }
}

/// Bytes the thunk pushes for the OSR function's stack arguments.
pub fn outgoingBytes(state: FrameState) u32 {
    const args = state.locals.len + state.stack.len + @intFromBool(state.frame.has_hrp);
    return @intCast((shadow_bytes + (args -| max_reg_args) * 8 + 15) & ~@as(usize, 15));
}

/// Emit the entry thunk. Returns the patch offset of its `call rel32`, which
/// must be pointed at the OSR function.
pub fn emitTransferThunk(code: *CodeBuffer, state: FrameState) !usize {
    const arg_count = state.locals.len + state.stack.len;
    const reg_args = @min(arg_count, max_reg_args);
    const hrp_in_reg = state.frame.has_hrp and arg_count < max_reg_args;
    const hrp_on_stack = state.frame.has_hrp and !hrp_in_reg;

    const outgoing = outgoingBytes(state);
    if (outgoing > 0) try code.subRegImm32(.rsp, @intCast(outgoing), true);

    for (reg_args..arg_count) |arg| {
        try loadSlot(code, state, arg, .rax);
        try code.movMemReg64(.rsp, @intCast(shadow_bytes + (arg - reg_args) * 8), .rax);
    }
    if (hrp_on_stack) {
        try code.movRegMem64(.rax, .rbp, state.frame.hrpSaveOffset());
        try code.movMemReg64(.rsp, @intCast(shadow_bytes + (arg_count - reg_args) * 8), .rax);
    }
    for (0..reg_args) |arg| try loadSlot(code, state, arg, stk.param_regs[arg + 1]);
    if (hrp_in_reg) try code.movRegMem64(stk.param_regs[arg_count + 1], .rbp, state.frame.hrpSaveOffset());
    try code.movRegReg(stk.param_regs[0], .rbx);

    const body_patch = try code.callRel32();
    try ops.emitFrameTeardown(code);
    return body_patch;
}
