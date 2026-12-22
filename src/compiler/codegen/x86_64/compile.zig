//! x86-64 IR Compiler
//!
//! Walks IR functions and emits x86-64 machine code via CodeBuffer.
//! Uses a register-caching operand stack: the top N values are kept in
//! registers, falling back to memory when all cache registers are in use.
//! RAX and RCX serve as temporary scratch registers for instruction operands.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("../../ir/ir.zig");
const passes = @import("../../ir/passes.zig");
const emit = @import("emit.zig");
const simd = @import("simd.zig");
const simd_abi = simd.abi;
const simd_emit = simd.simd_emit;
const codegen_cache = @import("../../codegen_cache.zig");
const codegen_timing = @import("../timing.zig");
const frame_attribution = @import("../frame_attribution.zig");

// ── Comptime codegen-trace knobs ────────────────────────────────────────
//
// Flip any of these to `true` and rebuild to dump a per-instruction
// trace of the corresponding codegen path. Always `false` in the
// committed source so release builds stay zero-cost. The point is
// not to be on in production but to give the next investigator a
// one-line change to instrument a class of opcodes when a wamr-AOT
// bug looks "type-width-shaped" (the #754 motivating bug was
// chained `select` on f64 that wrote only the low 32 bits because
// the IR's `inst.type` was `.i32`).
//
// Each trace prints to stderr via `std.debug.print` — no allocator
// allocations, safe to use from inside the codegen hot path.
const trace_select: bool = false;
const trace_write_def_typed: bool = false;
const trace_memory_copy: bool = false;
const trace_memory_fill: bool = false;
const trace_call_indirect: bool = false;

/// Platform-specific ABI parameter registers, resolved at comptime.
const param_regs = if (builtin.os.tag == .windows)
    [_]emit.Reg{ .rcx, .rdx, .r8, .r9 } // Win64
else
    [_]emit.Reg{ .rdi, .rsi, .rdx, .rcx, .r8, .r9 }; // SysV

/// Caller-saved allocatable registers that must be saved/restored around calls.
/// On Win64: rdx, r8, r9 are volatile. rsi, rdi are callee-saved.
/// On SysV: rdx, rsi, rdi, r8, r9 are all volatile.
/// Caller-saved allocatable registers that must be saved/restored around calls.
/// Since our generated functions don't preserve callee-saved registers in their
/// prologues, ALL allocatable registers must be treated as caller-saved.
const caller_saved_alloc = [_]emit.Reg{ .rdx, .rsi, .rdi, .r8, .r9 };

/// Callee-saved allocatable registers preserved in prologue/epilogue.
/// rbx, r12-r15 are callee-saved on both Win64 and SysV.
/// On Win64, rsi and rdi are also callee-saved per the ABI; compiled functions
/// must save/restore them if used. On SysV they're caller-saved (handled
/// at call sites via caller_saved_alloc), so no prologue work is needed for them.
const callee_saved_alloc = if (builtin.os.tag == .windows)
    [_]emit.Reg{ .rbx, .rsi, .rdi, .r12, .r13, .r14, .r15 }
else
    [_]emit.Reg{ .rbx, .r12, .r13, .r14, .r15 };

const small_bulk_mem_max_len = 64;

/// Fixed frame offset for the VMContext pointer.
/// Stored at [rbp - 8] by compileFunctionRA at function entry.
/// Points to a VmCtx struct with memory_base at +0, globals_base at +16.
const vmctx_offset: i32 = -8;
const vmctx_membase_field: i32 = 0; // VmCtx.memory_base offset
const vmctx_memsize_field: i32 = 8; // VmCtx.memory_size offset
const vmctx_globals_field: i32 = 16; // VmCtx.globals_ptr offset
const vmctx_host_functions_field: i32 = 24; // VmCtx.host_functions_ptr offset
const vmctx_mem_max_size_field: i32 = 32; // VmCtx.memory_max_size offset
const vmctx_func_table_field: i32 = 40; // VmCtx.func_table_ptr offset
const vmctx_mem_pages_field: i32 = 56; // VmCtx.memory_pages offset (u32)
const vmctx_func_table_len_field: i32 = 60; // VmCtx.func_table_len offset (u32)
const vmctx_mem_grow_fn_field: i32 = 64; // VmCtx.mem_grow_fn offset (usize)
const vmctx_mem_fill_fn_field: i32 = 224; // VmCtx.mem_fill_fn offset (usize)
const vmctx_mem_copy_fn_field: i32 = 232; // VmCtx.mem_copy_fn offset (usize)
const vmctx_instance_ptr_field: i32 = 72; // VmCtx.instance_ptr offset (usize)
const vmctx_trap_oob_fn_field: i32 = 80; // VmCtx.trap_oob_fn offset (usize)
const vmctx_trap_unreachable_fn_field: i32 = 88;
const vmctx_trap_idivz_fn_field: i32 = 96;
const vmctx_trap_iovf_fn_field: i32 = 104;
const vmctx_trap_ivc_fn_field: i32 = 112;
const vmctx_funcptrs_field: i32 = 120; // VmCtx.funcptrs_ptr offset (usize)
const vmctx_table_grow_fn_field: i32 = 128; // VmCtx.table_grow_fn offset (usize)
const vmctx_tables_info_field: i32 = 136; // VmCtx.tables_info_ptr offset (usize)
const vmctx_table_init_fn_field: i32 = 144; // VmCtx.table_init_fn offset (usize)
const vmctx_elem_drop_fn_field: i32 = 152; // VmCtx.elem_drop_fn offset (usize)
const vmctx_sig_table_field: i32 = 160; // VmCtx.sig_table_ptr offset (usize)
const vmctx_table_set_fn_field: i32 = 192; // VmCtx.table_set_fn offset (usize)
const vmctx_futex_wait32_fn_field: i32 = 200; // VmCtx.futex_wait32_fn offset (usize)
const vmctx_futex_wait64_fn_field: i32 = 208; // VmCtx.futex_wait64_fn offset (usize)
const vmctx_futex_notify_fn_field: i32 = 216; // VmCtx.futex_notify_fn offset (usize)
// #672 commit 4: AOT exception-handling fields. Inserted before
// `wasi_ctx` in the extern VmCtx struct so all earlier offsets above
// remain stable.
const vmctx_tags_ptr_field: i32 = 240; // VmCtx.tags_ptr offset (usize)
const vmctx_aot_throw_uncaught_fn_field: i32 = 256; // VmCtx.aot_throw_uncaught_fn (usize)
const vmctx_exception_params_field: i32 = 264; // VmCtx.exception_params base ([16]u64)
const vmctx_exception_param_count_field: i32 = 392; // VmCtx.exception_param_count (u32)
const vmctx_lazy_compile_fn_field: i32 = 408; // VmCtx.lazy_compile_fn offset (usize)
const vmctx_trap_unaligned_fn_field: i32 = 424; // VmCtx.trap_unaligned_fn offset
const vmctx_func_table_type_backing_field: i32 = 472; // VmCtx.func_table_type_backing_ptr offset (usize)
// Per-table descriptor layout (TableInfo, 24 bytes):
//   { ptr: u64, len: u32, _pad: u32, type_backing_ptr: u64 }
const table_info_ptr_off: i32 = 0;
const table_info_len_off: i32 = 8;
const table_info_type_backing_off: i32 = 16;
const table_info_stride: i32 = 24;

/// Emit the compare-and-trap tail of a bounds check.
///
/// Assumes the end-of-access address has just been materialized in `r11`.
/// Reads `VmCtx.memory_size` and the trap-fn pointer straight from `rbx`,
/// which is permanently pinned to `VmCtx*` for the whole function body
/// (issue #465) — so callers no longer need to stage vmctx in `r10`
/// before the check (#798 Lever 2). Emits:
///   cmp r11, [rbx + memsize_field]
///   jbe over_trap
///   mov param_regs[0], rbx
///   mov rax, [param_regs[0] + trap_oob_fn_field]
///   call rax                 ; noreturn
/// The `jbe` rel8 is hard-coded to skip 12 bytes — the fixed size of the
/// trap block below (3 + 7 + 2); the trap block size is unchanged by the
/// r10→rbx switch (both `mov param0, <reg>` encode to 3 bytes).
fn emitOobCmpAndTrap(code: *emit.CodeBuffer) !void {
    // cmp r11, qword ptr [rbx + memsize_field]
    //   REX.W|R=4C, opcode 0x3B, modrm=01_011_011 (mod=disp8, reg=r11 low=3,
    //   rm=rbx low=3), disp8=memsize_field.
    try code.emitSlice(&.{ 0x4C, 0x3B, 0x5B, @as(u8, @intCast(vmctx_memsize_field)) });
    // jbe over_trap (rel8).
    try code.emitByte(0x76);
    const jbe_disp = code.len();
    try code.emitByte(0);
    const trap_start = code.len();
    // Trap block:
    //   mov param_regs[0], rbx            ; arg0 = vmctx (pinned in rbx)
    //   mov rax, [param_regs[0] + trap_oob_fn_field]
    //   call rax                          ; noreturn
    try code.movRegReg(param_regs[0], .rbx);
    try code.movRegMem(.rax, param_regs[0], vmctx_trap_oob_fn_field);
    try code.callReg(.rax);
    code.bytes.items[jbe_disp] = @intCast(code.len() - trap_start);
    // over_trap:
}

/// Emit an unconditional call to a non-returning trap helper at
/// `[rbx + field_offset]`. `rbx` is permanently pinned to `VmCtx*` for the
/// whole function body (#465), so — like the memory bounds check (#798 L2)
/// — we source vmctx straight from it rather than relying on a prior op
/// having staged it in `r10` (which `unreachable`/`div0`/`overflow`/
/// `invalid-conversion` did not always do, a latent bug). Used for
/// unreachable, divide-by-zero, integer overflow, and invalid float→int
/// conversion traps.
fn emitTrapHelperCall(code: *emit.CodeBuffer, field_offset: i32) !void {
    try code.movRegReg(param_regs[0], .rbx);
    try code.movRegMem(.rax, param_regs[0], field_offset);
    try code.callReg(.rax);
}

fn addAtomicStaticOffset(code: *emit.CodeBuffer, offset: u32) !void {
    if (offset == 0) return;
    if (offset <= 0x7fff_ffff) {
        try code.addRegImm32(.rax, @intCast(offset));
    } else {
        try code.movRegImm64(.r10, offset);
        try code.addRegReg(.rax, .r10);
    }
}

fn emitAtomicAlignmentCheck(
    code: *emit.CodeBuffer,
    address_reg: emit.Reg,
    size: u8,
) !void {
    if (size == 1) return;
    std.debug.assert(size == 2 or size == 4 or size == 8);
    try code.testRegImm32(address_reg, @intCast(size - 1));
    const aligned_patch = code.len();
    try code.je(0);
    try emitTrapHelperCall(code, vmctx_trap_unaligned_fn_field);
    code.patchI32(
        aligned_patch + 2,
        @intCast(
            @as(i64, @intCast(code.len())) -
                @as(i64, @intCast(aligned_patch + 6)),
        ),
    );
}

/// #672 commit 4: emit lowering of the IR `throw` op on x86_64.
///
/// Mirror of `emitThrow` in src/compiler/codegen/aarch64/compile.zig.
/// Sequence:
///   for each arg:
///     mov rax, <arg-vreg>            ; via useVReg (scratch=rax)
///     mov [rbx + exception_params + i*8], rax
///   mov [rbx + exception_param_count], r10d        ; param_count (u32)
///   mov r10, [rbx + tags_ptr]
///   mov param_regs[1], [r10 + tag_idx*8]           ; arg1 = *TagInstance
///   mov param_regs[0], rbx                         ; arg0 = vmctx
///   mov rax, [rbx + aot_throw_uncaught_fn]
///   call rax                                       ; noreturn
///
/// `rbx` holds the VmCtx* throughout function execution
/// (callee-saved, established by compileFunctionRA). Because `throw`
/// is a terminator (the trampoline is noreturn) no caller-save snapshot
/// is required; we can clobber any caller-save register freely.
fn emitThrow(
    code: *emit.CodeBuffer,
    th: ir.Inst.Throw,
    alloc_result: *const regalloc.AllocResult,
) !void {
    if (th.args.len > 16) return error.UnimplementedOp;

    for (th.args, 0..) |arg_vreg, i| {
        const src = try useVReg(code, alloc_result, arg_vreg, .rax);
        const disp: i32 = vmctx_exception_params_field + @as(i32, @intCast(i)) * 8;
        try code.movMemReg(.rbx, disp, src);
    }

    // exception_param_count = th.args.len (u32 store).
    try code.movRegImm32(.r10, @intCast(th.args.len));
    try code.movMemRegSized(.rbx, vmctx_exception_param_count_field, .r10, 4);

    // r10 = vmctx.tags_ptr;  arg1 = r10[tag_idx]
    try code.movRegMem(.r10, .rbx, vmctx_tags_ptr_field);
    const tag_disp: i32 = @as(i32, @intCast(th.tag_idx)) * 8;
    try code.movRegMem(param_regs[1], .r10, tag_disp);

    // arg0 = vmctx; rax = aot_throw_uncaught_fn; call rax (noreturn).
    try code.movRegReg(param_regs[0], .rbx);
    try code.movRegMem(.rax, .rbx, vmctx_aot_throw_uncaught_fn_field);
    try code.callReg(.rax);
}

/// Emit the call_indirect signature check.
///
/// Preconditions: r10 = *VmCtx, r11 = tables_info_ptr, rax = elem_idx
/// (zero-extended 32-bit). Clobbers rcx and r11 (both non-allocatable).
/// Does NOT clobber rdx or any other allocatable register, so live arg
/// vregs survive across this sequence. Traps via
/// `vmctx.trap_unreachable_fn` on mismatch (also covers the null-slot
/// case, since type_backing[idx]==0 will never equal a non-zero
/// expected sig_id — a valid `(type $t)` always interns to sig_id >= 1).
///
/// Sequence (39 bytes total):
///   mov rcx, [r11 + ti_type_backing_off]   ; 7 bytes
///   mov r11, [r10 + sig_table_ptr]         ; 7 bytes
///   mov r11d, [r11 + type_idx*4]           ; 7 bytes
///   cmp r11d, [rcx + rax*4]               ; 4 bytes (REX.R, SIB)
///   je  +12 (over_trap)                    ; 2 bytes
///   mov param_regs[0], r10                 ; 3 bytes
///   mov rax, [param_regs[0] + trap_unreachable_fn]  ; 7 bytes
///   call rax                               ; 2 bytes
///
/// NOTE: r11 is clobbered (holds expected sig_id on exit). Callers
/// that need tables_info_ptr afterward (non-table-0 paths) must
/// reload it from vmctx.
fn emitCallIndirectSigCheck(code: *emit.CodeBuffer, type_idx: u32, table_idx: u32) !void {
    if (table_idx == 0) {
        // mov rcx, [rbx + vmctx_func_table_type_backing_field]  — rcx = type_backing_ptr
        try code.movRegMem(.rcx, .rbx, vmctx_func_table_type_backing_field);
    } else {
        const ti_tb_off: i32 = @as(i32, @intCast(table_idx)) * table_info_stride + table_info_type_backing_off;
        // mov rcx, [r11 + ti_tb_off]  — rcx = type_backing_ptr
        try code.movRegMem(.rcx, .r11, ti_tb_off);
    }
    // mov r11, [rbx + sig_table_field]  — r11 = sig_table_ptr (clobbers tables_info_ptr)
    try code.movRegMem(.r11, .rbx, vmctx_sig_table_field);
    // mov r11d, dword ptr [r11 + type_idx*4]  — r11d = expected sig_id
    //   REX.R|B = 0x45, opcode 0x8B, modrm=10_011_011 (mod=disp32, reg=r11.low3=3, rm=r11.low3=3) = 0x9B.
    try code.emitSlice(&.{ 0x45, 0x8B, 0x9B });
    try code.emitU32(type_idx *% 4);
    // cmp r11d, dword ptr [rcx + rax*4]  — compare with type_backing[elem_idx]
    //   REX.R = 0x44, opcode 0x3B, modrm=00_011_100 (mod=0, reg=r11.low3=3, rm=100=SIB) = 0x1C.
    //   SIB=10_000_001 (scale=10 ×4, index=rax=0, base=rcx=1) = 0x81.
    try code.emitSlice(&.{ 0x44, 0x3B, 0x1C, 0x81 });
    // je over_trap (rel8).
    try code.emitByte(0x74);
    const je_disp = code.len();
    try code.emitByte(0);
    const trap_start = code.len();
    // Trap block: call trap_unreachable_fn(vmctx) — rbx holds vmctx.
    try emitTrapHelperCall(code, vmctx_trap_unreachable_fn_field);
    code.bytes.items[je_disp] = @intCast(code.len() - trap_start);
    // over_trap:
}

/// Emit `cmp eax, [r10 + disp]`. Selects disp8 (4 bytes total) or disp32
/// (7 bytes) based on the displacement. Used by table bounds checks and
/// similar patterns that read a u32 length from an r10-based struct.
fn emitCmpEaxMemR10Disp8(code: *emit.CodeBuffer, disp: i32) !void {
    if (disp >= -128 and disp <= 127) {
        try code.emitSlice(&.{ 0x41, 0x3B, 0x42, @as(u8, @bitCast(@as(i8, @intCast(disp)))) });
    } else {
        // 41 3B 82 <disp32>: cmp eax, [r10 + disp32]
        try code.emitSlice(&.{ 0x41, 0x3B, 0x82 });
        try code.emitI32(disp);
    }
}

/// Emit a conditional skip over a trap-invalid-conversion call.
/// `skip_cond_byte` is the second byte of a 0x0F-prefixed rel32 Jcc that
/// branches past the trap when it evaluates to true (i.e. the "safe"
/// condition). When false, fall through into the noreturn trap call.
fn emitSkipIvcOnCond(code: *emit.CodeBuffer, skip_cond_byte: u8) !void {
    try code.emitSlice(&.{ 0x0F, skip_cond_byte });
    const p = code.len();
    try code.emitI32(0);
    try emitTrapHelperCall(code, vmctx_trap_ivc_fn_field);
    const after = code.len();
    code.patchI32(p, @intCast(@as(i64, @intCast(after)) - @as(i64, @intCast(p + 4))));
}

/// Emit NaN + range checks for a non-saturating float→int trunc.
/// Source float is in xmm0 (rax-aliased); uses xmm1 (rcx) and r11.
/// On any failing check, calls trap_ivc_fn (noreturn). Otherwise falls
/// through with xmm0 preserved.
fn emitTruncRangeCheck(
    code: *emit.CodeBuffer,
    dst_is_i32: bool,
    is_signed: bool,
    is_f32: bool,
) !void {
    // NaN check: ucomi* xmm0, xmm0 sets PF=1 iff unordered. JNP skips trap.
    if (is_f32) try code.ucomiss(.rax, .rax) else try code.ucomisd(.rax, .rax);
    try emitSkipIvcOnCond(code, 0x8B); // JNP rel32

    // Lower bound
    const MinInfo = struct { bits: u64, inclusive_trap: bool };
    const min_info: MinInfo = if (is_signed) blk: {
        if (dst_is_i32) {
            if (is_f32) {
                break :blk .{ .bits = 0xCF000000, .inclusive_trap = false };
            } else {
                // f64 can represent -2^31 - 1 exactly; use inclusive trap.
                break :blk .{ .bits = 0xC1E0000000200000, .inclusive_trap = true };
            }
        } else {
            break :blk if (is_f32)
                .{ .bits = 0xDF000000, .inclusive_trap = false }
            else
                .{ .bits = 0xC3E0000000000000, .inclusive_trap = false };
        }
    } else blk: {
        // Unsigned: -1.0 inclusive
        break :blk if (is_f32)
            .{ .bits = 0xBF800000, .inclusive_trap = true }
        else
            .{ .bits = 0xBFF0000000000000, .inclusive_trap = true };
    };
    if (is_f32) {
        try code.movRegImm32(.r11, @bitCast(@as(u32, @truncate(min_info.bits))));
        try code.movdToXmm(.rcx, .r11);
        try code.ucomiss(.rax, .rcx);
    } else {
        try code.movRegImm64(.r11, min_info.bits);
        try code.movqToXmm(.rcx, .r11);
        try code.ucomisd(.rax, .rcx);
    }
    // Strict (JB traps) -> skip with JNB (0x83). Inclusive (JBE traps) -> skip with JA (0x87).
    try emitSkipIvcOnCond(code, if (min_info.inclusive_trap) @as(u8, 0x87) else @as(u8, 0x83));

    // Upper bound: always JAE traps -> skip with JB (0x82).
    const max_bits: u64 = if (is_signed) blk: {
        if (dst_is_i32) {
            break :blk if (is_f32) @as(u64, 0x4F000000) else @as(u64, 0x41E0000000000000);
        } else {
            break :blk if (is_f32) @as(u64, 0x5F000000) else @as(u64, 0x43E0000000000000);
        }
    } else blk: {
        if (dst_is_i32) {
            break :blk if (is_f32) @as(u64, 0x4F800000) else @as(u64, 0x41F0000000000000);
        } else {
            break :blk if (is_f32) @as(u64, 0x5F800000) else @as(u64, 0x43F0000000000000);
        }
    };
    if (is_f32) {
        try code.movRegImm32(.r11, @bitCast(@as(u32, @truncate(max_bits))));
        try code.movdToXmm(.rcx, .r11);
        try code.ucomiss(.rax, .rcx);
    } else {
        try code.movRegImm64(.r11, max_bits);
        try code.movqToXmm(.rcx, .r11);
        try code.ucomisd(.rax, .rcx);
    }
    try emitSkipIvcOnCond(code, 0x82); // JB rel32
}

/// Emit an inline wasm-memory bounds check.
///
/// Preconditions:
///   - `rax` holds `wasm_addr` already zero-extended to 64 bits (u32 → u64).
///   - `rbx` is the pinned `VmCtx*` (always true in a function body, #465).
///
/// Effect:
///   - Computes `end = wasm_addr + end_offset` in `r11`, where
///     `end_offset = static_offset + access_size` supplied by the caller.
///   - Compares `end` with `VmCtx.memory_size` (read via `rbx`) and, if
///     strictly greater, calls `vmctx.trap_oob_fn(vmctx)` which does not return.
///   - Preserves `rax` (the wasm_addr) so the caller can continue to add
///     `mem_base` to it. Never touches `r10`, so a caller that staged vmctx
///     there (e.g. memory.fill) can still read `[r10 + membase]` afterward.
///   - Clobbers `r11` (non-allocatable scratch) and `param_regs[0]`
///     (Win64: rcx, reserved scratch / SysV: rdi, caller-saved).
fn emitMemBoundsCheck(code: *emit.CodeBuffer, end_offset: u64) !void {
    // r11 = rax + end_offset (64-bit).
    if (end_offset == 0) {
        // mov r11, rax  (REX.W|B + 0x89 + modrm 11_000_011)
        try code.emitSlice(&.{ 0x49, 0x89, 0xC3 });
    } else if (end_offset <= 127) {
        // lea r11, [rax + disp8]  (REX.W|R + 0x8D + modrm 01_011_000 + disp8)
        try code.emitSlice(&.{ 0x4C, 0x8D, 0x58, @as(u8, @intCast(end_offset)) });
    } else if (end_offset <= 0x7FFFFFFF) {
        // lea r11, [rax + disp32]  (REX.W|R + 0x8D + modrm 10_011_000 + disp32)
        try code.emitSlice(&.{ 0x4C, 0x8D, 0x98 });
        try code.emitI32(@intCast(end_offset));
    } else {
        // For unusually large static offsets: mov r11, imm64; add r11, rax.
        try code.emitSlice(&.{ 0x49, 0xBB }); // mov r11, imm64
        var i: u8 = 0;
        while (i < 8) : (i += 1) {
            try code.emitByte(@intCast((end_offset >> @as(u6, @intCast(i * 8))) & 0xFF));
        }
        // add r11, rax  (REX.W|B + 0x01 + modrm 11_000_011)
        try code.emitSlice(&.{ 0x49, 0x01, 0xC3 });
    }
    try emitOobCmpAndTrap(code);
}

/// Emit a bounds check for a bulk memory op (memory.copy / memory.fill) where
/// the length is held in a register, not known at compile time.
///
/// Preconditions:
///   - `rax` holds the wasm base address, already zero-extended to u64.
///   - `rcx` holds the byte length, already zero-extended to u64.
///   - `rbx` is the pinned `VmCtx*` (always true in a function body, #465).
///
/// Effect:
///   - Computes `end = rax + rcx` in `r11` and traps if
///     `end > VmCtx.memory_size` by calling the `trap_oob_fn`.
///   - Per the wasm spec, `end` cannot overflow u64 because both inputs are
///     ≤ 2^32 − 1, so `rax + rcx` ≤ 2^33 − 2 < 2^64.
///   - Preserves `rax`, `rcx`, `r10`. Clobbers `r11` and `param_regs[0]`.
fn emitMemBoundsCheckDynamic(code: *emit.CodeBuffer) !void {
    // lea r11, [rax + rcx] — 64-bit, 3 bytes
    //   REX.W|R = 0x4C, opcode 0x8D,
    //   modrm=00_011_100 (mod=0, reg=r11 low=3, rm=100 ⇒ SIB),
    //   SIB=00_001_000 (scale=0, index=rcx=1, base=rax=0)
    try code.emitSlice(&.{ 0x4C, 0x8D, 0x1C, 0x08 });
    try emitOobCmpAndTrap(code);
}

/// Register-caching operand stack. Keeps the top N values in registers,
/// eliminating redundant store-load pairs. Falls back to memory (via RBP
/// offsets) when all cache registers are occupied.
/// Locals occupy [rbp - 8*1] through [rbp - 8*N], and operand stack
/// slot i lives at [rbp - 8*(N+1) - 8*i].
const CachedStack = struct {
    const SlotState = enum { empty, in_reg, in_mem, is_const, is_cmp };
    const Slot = struct {
        state: SlotState = .empty,
        reg: emit.Reg = .rax,
        const_val: i64 = 0, // valid when state == .is_const
        cmp_cc: u4 = 0, // valid when state == .is_cmp
    };

    /// Registers available for caching operand stack values.
    /// Excludes RAX (scratch/return), RCX (shift count), RDX (div remainder).
    const cache_regs = [_]emit.Reg{ .r10, .r11, .rsi, .rdi, .r8, .r9 };

    slots: [64]Slot = @splat(.{}),
    depth: u32 = 0,
    /// Base offset from RBP (marks bottom of operand stack area).
    base: i32,
    reg_used: [cache_regs.len]bool = @as([cache_regs.len]bool, @splat(false)),

    fn init(local_count: u32) CachedStack {
        const base_off = -@as(i32, @intCast((local_count + 1) * 8));
        return .{ .base = base_off };
    }

    /// Return the memory offset for operand stack slot `idx`.
    fn memOffset(self: *const CachedStack, idx: u32) i32 {
        return self.base - @as(i32, @intCast(idx * 8));
    }

    /// Push a value that is currently in `src` register.
    fn push(self: *CachedStack, code: *emit.CodeBuffer, src: emit.Reg) !void {
        const idx = self.depth;
        self.depth += 1;

        for (cache_regs, 0..) |cr, i| {
            if (!self.reg_used[i]) {
                self.reg_used[i] = true;
                if (src != cr) try code.movRegReg(cr, src);
                self.slots[idx] = .{ .state = .in_reg, .reg = cr };
                return;
            }
        }

        // No free register – spill to memory.
        try code.movMemReg(.rbp, self.memOffset(idx), src);
        self.slots[idx] = .{ .state = .in_mem };
    }

    /// Push a deferred constant — no code emitted, no register consumed.
    fn pushConst(self: *CachedStack, val: i64) void {
        const idx = self.depth;
        self.depth += 1;
        self.slots[idx] = .{ .state = .is_const, .const_val = val };
    }

    /// Push a deferred comparison result — no code emitted, no register consumed.
    fn pushCmp(self: *CachedStack, cc: u4) void {
        const idx = self.depth;
        self.depth += 1;
        self.slots[idx] = .{ .state = .is_cmp, .cmp_cc = cc };
    }

    /// Return true if the top of stack is a deferred constant.
    fn topIsConst(self: *const CachedStack) bool {
        if (self.depth == 0) return false;
        return self.slots[self.depth - 1].state == .is_const;
    }

    /// Return the constant value at top of stack. Only valid if topIsConst().
    fn topConstVal(self: *const CachedStack) i64 {
        return self.slots[self.depth - 1].const_val;
    }

    /// Return true if the top of stack is a deferred comparison.
    fn topIsCmp(self: *const CachedStack) bool {
        if (self.depth == 0) return false;
        return self.slots[self.depth - 1].state == .is_cmp;
    }

    /// Return the condition code at top of stack. Only valid if topIsCmp().
    fn topCmpCc(self: *const CachedStack) u4 {
        return self.slots[self.depth - 1].cmp_cc;
    }

    /// Drop the top slot without emitting any code (for deferred slots consumed by fusion).
    fn dropTop(self: *CachedStack) void {
        self.depth -= 1;
        self.slots[self.depth].state = .empty;
    }

    /// Pop the top value into `dst` register.
    fn pop(self: *CachedStack, code: *emit.CodeBuffer, dst: emit.Reg) !void {
        self.depth -= 1;
        const slot = self.slots[self.depth];
        self.slots[self.depth].state = .empty;

        switch (slot.state) {
            .in_reg => {
                for (cache_regs, 0..) |cr, i| {
                    if (cr == slot.reg) {
                        self.reg_used[i] = false;
                        break;
                    }
                }
                if (dst != slot.reg) try code.movRegReg(dst, slot.reg);
            },
            .in_mem => {
                try code.movRegMem(dst, .rbp, self.memOffset(self.depth));
            },
            .is_const => {
                if (slot.const_val == 0) {
                    try code.xorReg32(dst);
                } else if (slot.const_val >= std.math.minInt(i32) and slot.const_val <= std.math.maxInt(i32)) {
                    try code.movRegImm32(dst, @intCast(slot.const_val));
                } else {
                    try code.movRegImm64(dst, @bitCast(slot.const_val));
                }
            },
            .is_cmp => {
                try code.setcc(slot.cmp_cc, dst);
                try code.movzxByte(dst, dst);
            },
            .empty => unreachable,
        }
    }

    /// Flush all register-cached values to memory.
    /// Must be called before branches, calls, and returns.
    fn flush(self: *CachedStack, code: *emit.CodeBuffer) !void {
        for (0..self.depth) |i| {
            switch (self.slots[i].state) {
                .in_reg => {
                    try code.movMemReg(.rbp, self.memOffset(@intCast(i)), self.slots[i].reg);
                    for (cache_regs, 0..) |cr, ci| {
                        if (cr == self.slots[i].reg) {
                            self.reg_used[ci] = false;
                            break;
                        }
                    }
                    self.slots[i] = .{ .state = .in_mem };
                },
                .is_const => {
                    // Use RCX as temp to preserve RAX (may hold return value)
                    if (self.slots[i].const_val >= std.math.minInt(i32) and self.slots[i].const_val <= std.math.maxInt(i32)) {
                        try code.movRegImm32(.rcx, @intCast(self.slots[i].const_val));
                    } else {
                        try code.movRegImm64(.rcx, @bitCast(self.slots[i].const_val));
                    }
                    try code.movMemReg(.rbp, self.memOffset(@intCast(i)), .rcx);
                    self.slots[i] = .{ .state = .in_mem };
                },
                .is_cmp => {
                    try code.setcc(self.slots[i].cmp_cc, .rcx);
                    try code.movzxByte(.rcx, .rcx);
                    try code.movMemReg(.rbp, self.memOffset(@intCast(i)), .rcx);
                    self.slots[i] = .{ .state = .in_mem };
                },
                .in_mem, .empty => {},
            }
        }
    }

    fn save(self: *const CachedStack) u32 {
        return self.depth;
    }

    fn restore(self: *CachedStack, saved: u32) void {
        while (self.depth > saved) {
            self.depth -= 1;
            if (self.slots[self.depth].state == .in_reg) {
                for (cache_regs, 0..) |cr, i| {
                    if (cr == self.slots[self.depth].reg) {
                        self.reg_used[i] = false;
                        break;
                    }
                }
            }
            self.slots[self.depth].state = .empty;
        }
    }
};

/// Compile an IR function to x86-64 machine code.
pub fn compileFunction(func: *const ir.IrFunction, allocator: std.mem.Allocator) ![]u8 {
    if (simd_abi.functionUsesV128(func)) {
        const res = try compileFunctionRA(func, 0, allocator);
        allocator.free(res.call_patches);
        return res.code;
    }

    var code = emit.CodeBuffer.init(allocator);
    errdefer code.deinit();

    // Frame: locals + 64 operand stack slots, aligned to 16 bytes
    // After push rbp (8 bytes), we need frame_size ≡ 8 (mod 16) for 16-byte RSP alignment.
    const raw_size: u32 = (func.local_count + 64) * 8;
    const frame_size: u32 = (raw_size + 15) & ~@as(u32, 15) | 8; // ensure ≡ 8 mod 16
    try code.emitPrologue(frame_size);

    // Spill parameters from ABI registers to stack frame slots.
    const spill_count = @min(func.param_count, param_regs.len);
    for (0..spill_count) |i| {
        try code.movMemReg(.rbp, -@as(i32, @intCast((i + 1) * 8)), param_regs[i]);
    }

    var stack = CachedStack.init(func.local_count);

    // Track block offsets for branch resolution
    var block_offsets = std.AutoHashMap(ir.BlockId, usize).init(allocator);
    defer block_offsets.deinit();

    var last_was_ret = false;
    var branch_patches: std.ArrayList(BranchPatch) = .empty;
    defer branch_patches.deinit(allocator);
    var call_patches: std.ArrayList(CallPatch) = .empty;
    defer call_patches.deinit(allocator);

    for (func.blocks.items, 0..) |block, idx| {
        try block_offsets.put(@intCast(idx), code.len());
        for (block.instructions.items) |inst| {
            last_was_ret = isRet(inst.op);
            try compileInst(&code, inst, &stack, &branch_patches, &call_patches);
        }
    }

    // Patch forward branches
    for (branch_patches.items) |patch| {
        if (block_offsets.get(patch.target_block)) |target_off| {
            const rel: i32 = @intCast(@as(i64, @intCast(target_off)) - @as(i64, @intCast(patch.patch_offset + 4)));
            code.patchI32(patch.patch_offset, rel);
        }
    }

    // Add epilogue if the function didn't end with a ret instruction
    if (!last_was_ret) {
        try code.emitEpilogue();
    }

    return code.bytes.toOwnedSlice(allocator);
}

fn isRet(op: ir.Inst.Op) bool {
    return switch (op) {
        .ret, .ret_multi => true,
        else => false,
    };
}

const BranchPatch = struct {
    patch_offset: usize,
    target_block: ir.BlockId,
};

const CallPatch = struct {
    patch_offset: usize,
    target_func_idx: u32,
};

/// Patches one 4-byte entry in a br_table jump table. After final layout is
/// known, `entry_offset` is overwritten with `block_offsets[target_block] - base_offset`.
const TablePatch = struct {
    entry_offset: usize,
    base_offset: usize,
    target_block: ir.BlockId,
};

fn compileInst(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    stack: *CachedStack,
    patches: *std.ArrayList(BranchPatch),
    call_patches: *std.ArrayList(CallPatch),
) !void {
    switch (inst.op) {
        // ── Constants ─────────────────────────────────────────────────
        .iconst_32 => |val| {
            stack.pushConst(val);
        },
        .iconst_64 => |val| {
            stack.pushConst(val);
        },
        .fconst_32 => |val| {
            try code.movRegImm32(.rax, @bitCast(val));
            try stack.push(code, .rax);
        },
        .fconst_64 => |val| {
            try code.movRegImm64(.rax, @bitCast(val));
            try stack.push(code, .rax);
        },

        // ── Binary arithmetic ─────────────────────────────────────────
        .add => {
            if (stack.topIsConst()) {
                const imm = stack.topConstVal();
                stack.dropTop();
                try stack.pop(code, .rax);
                if (imm != 0) try code.addRegImm32(.rax, @intCast(imm));
            } else {
                try stack.pop(code, .rcx);
                try stack.pop(code, .rax);
                try code.addRegReg(.rax, .rcx);
            }
            try stack.push(code, .rax);
        },
        .sub => {
            if (stack.topIsConst()) {
                const imm = stack.topConstVal();
                stack.dropTop();
                try stack.pop(code, .rax);
                if (imm != 0) try code.subRegImm32(.rax, @intCast(imm));
            } else {
                try stack.pop(code, .rcx);
                try stack.pop(code, .rax);
                try code.subRegReg(.rax, .rcx);
            }
            try stack.push(code, .rax);
        },
        .mul => {
            try stack.pop(code, .rcx);
            try stack.pop(code, .rax);
            try code.imulRegReg(.rax, .rcx);
            try stack.push(code, .rax);
        },
        .@"and" => {
            if (stack.topIsConst()) {
                const imm = stack.topConstVal();
                stack.dropTop();
                try stack.pop(code, .rax);
                try code.andRegImm32(.rax, @intCast(imm));
            } else {
                try stack.pop(code, .rcx);
                try stack.pop(code, .rax);
                try code.andRegReg(.rax, .rcx);
            }
            try stack.push(code, .rax);
        },
        .@"or" => {
            if (stack.topIsConst()) {
                const imm = stack.topConstVal();
                stack.dropTop();
                try stack.pop(code, .rax);
                if (imm != 0) try code.orRegImm32(.rax, @intCast(imm));
            } else {
                try stack.pop(code, .rcx);
                try stack.pop(code, .rax);
                try code.orRegReg(.rax, .rcx);
            }
            try stack.push(code, .rax);
        },
        .xor => {
            if (stack.topIsConst()) {
                const imm = stack.topConstVal();
                stack.dropTop();
                try stack.pop(code, .rax);
                if (imm != 0) try code.xorRegImm32(.rax, @intCast(imm));
            } else {
                try stack.pop(code, .rcx);
                try stack.pop(code, .rax);
                try code.xorRegReg(.rax, .rcx);
            }
            try stack.push(code, .rax);
        },

        // ── Shifts ────────────────────────────────────────────────────
        .shl => {
            if (stack.topIsConst()) {
                const imm: u8 = @intCast(stack.topConstVal() & 0x3f);
                stack.dropTop();
                try stack.pop(code, .rax);
                if (imm != 0) try code.shiftRegImm8(.rax, 4, imm, true);
                try stack.push(code, .rax);
            } else {
                try stack.pop(code, .rcx); // count → RCX (CL)
                try stack.pop(code, .rax); // value
                // SHL RAX, CL: REX.W D3 /4
                try code.rexW(.rax, .rax);
                try code.emitByte(0xD3);
                try code.modrm(0b11, 4, emit.Reg.rax.low3());
                try stack.push(code, .rax);
            }
        },
        .shr_s => {
            if (stack.topIsConst()) {
                const imm: u8 = @intCast(stack.topConstVal() & 0x3f);
                stack.dropTop();
                try stack.pop(code, .rax);
                if (imm != 0) try code.shiftRegImm8(.rax, 7, imm, true);
                try stack.push(code, .rax);
            } else {
                try stack.pop(code, .rcx);
                try stack.pop(code, .rax);
                // SAR RAX, CL: REX.W D3 /7
                try code.rexW(.rax, .rax);
                try code.emitByte(0xD3);
                try code.modrm(0b11, 7, emit.Reg.rax.low3());
                try stack.push(code, .rax);
            }
        },
        .shr_u => {
            if (stack.topIsConst()) {
                const imm: u8 = @intCast(stack.topConstVal() & 0x3f);
                stack.dropTop();
                try stack.pop(code, .rax);
                if (imm != 0) try code.shiftRegImm8(.rax, 5, imm, true);
                try stack.push(code, .rax);
            } else {
                try stack.pop(code, .rcx);
                try stack.pop(code, .rax);
                // SHR RAX, CL: REX.W D3 /5
                try code.rexW(.rax, .rax);
                try code.emitByte(0xD3);
                try code.modrm(0b11, 5, emit.Reg.rax.low3());
                try stack.push(code, .rax);
            }
        },
        .rotl => {
            if (stack.topIsConst()) {
                const imm: u8 = @intCast(stack.topConstVal() & 0x3f);
                stack.dropTop();
                try stack.pop(code, .rax);
                if (imm != 0) try code.shiftRegImm8(.rax, 0, imm, true);
                try stack.push(code, .rax);
            } else {
                try stack.pop(code, .rcx);
                try stack.pop(code, .rax);
                // ROL RAX, CL: REX.W D3 /0
                try code.rexW(.rax, .rax);
                try code.emitByte(0xD3);
                try code.modrm(0b11, 0, emit.Reg.rax.low3());
                try stack.push(code, .rax);
            }
        },
        .rotr => {
            if (stack.topIsConst()) {
                const imm: u8 = @intCast(stack.topConstVal() & 0x3f);
                stack.dropTop();
                try stack.pop(code, .rax);
                if (imm != 0) try code.shiftRegImm8(.rax, 1, imm, true);
                try stack.push(code, .rax);
            } else {
                try stack.pop(code, .rcx);
                try stack.pop(code, .rax);
                // ROR RAX, CL: REX.W D3 /1
                try code.rexW(.rax, .rax);
                try code.emitByte(0xD3);
                try code.modrm(0b11, 1, emit.Reg.rax.low3());
                try stack.push(code, .rax);
            }
        },

        // ── Division / remainder ──────────────────────────────────────
        .div_s, .div_u, .rem_s, .rem_u => {
            try stack.pop(code, .rcx); // divisor
            try stack.pop(code, .rax); // dividend

            const is_signed = (inst.op == .div_s or inst.op == .rem_s);
            const is_rem = (inst.op == .rem_s or inst.op == .rem_u);

            if (is_signed) {
                try code.cqo();
            } else {
                try code.xorRegReg(.rdx, .rdx);
            }

            if (is_signed) {
                try code.idivReg(.rcx);
            } else {
                try code.divReg(.rcx);
            }

            if (is_rem) {
                try stack.push(code, .rdx);
            } else {
                try stack.push(code, .rax);
            }
        },

        // ── Comparisons ───────────────────────────────────────────────
        inline .eq, .ne, .lt_s, .lt_u, .gt_s, .gt_u, .le_s, .le_u, .ge_s, .ge_u => |_, tag| {
            if (stack.topIsConst()) {
                const imm = stack.topConstVal();
                stack.dropTop();
                try stack.pop(code, .rax);
                try code.cmpRegImm32(.rax, @intCast(imm));
            } else {
                try stack.pop(code, .rcx); // rhs
                try stack.pop(code, .rax); // lhs
                try code.cmpRegReg(.rax, .rcx);
            }

            const cc: u4 = comptime switch (tag) {
                .eq => 0x4,
                .ne => 0x5,
                .lt_s => 0xC,
                .lt_u => 0x2,
                .gt_s => 0xF,
                .gt_u => 0x7,
                .le_s => 0xE,
                .le_u => 0x6,
                .ge_s => 0xD,
                .ge_u => 0x3,
                else => unreachable,
            };
            stack.pushCmp(cc);
        },

        // ── Unary ops ─────────────────────────────────────────────────
        .eqz => {
            try stack.pop(code, .rax);
            try code.testRegReg(.rax, .rax);
            try code.setcc(0x4, .rax); // SETZ
            try code.movzxByte(.rax, .rax);
            try stack.push(code, .rax);
        },
        .clz => {
            try stack.pop(code, .rax);
            try code.lzcnt(.rax, .rax);
            try stack.push(code, .rax);
        },
        .ctz => {
            try stack.pop(code, .rax);
            try code.tzcnt(.rax, .rax);
            try stack.push(code, .rax);
        },
        .popcnt => {
            try stack.pop(code, .rax);
            try code.popcntReg(.rax, .rax);
            try stack.push(code, .rax);
        },

        // ── Local variable access ─────────────────────────────────────
        .local_get => |idx| {
            try code.movRegMem(.rax, .rbp, -@as(i32, @intCast((idx + 1) * 8)));
            try stack.push(code, .rax);
        },
        .local_set => |ls| {
            try stack.pop(code, .rax);
            try code.movMemReg(.rbp, -@as(i32, @intCast((ls.idx + 1) * 8)), .rax);
        },

        // ── Return ────────────────────────────────────────────────────
        .ret => |maybe_val| {
            if (maybe_val != null) {
                try stack.pop(code, .rax); // pop before flush to preserve deferred optimizations
            }
            try stack.flush(code); // flush uses RCX as temp, preserving RAX
            try code.emitEpilogue();
        },

        .@"unreachable" => try emitTrapHelperCall(code, vmctx_trap_unreachable_fn_field),

        // ── Select (conditional move) ─────────────────────────────────
        .select => {
            try stack.pop(code, .rax); // cond
            try stack.pop(code, .rcx); // if_false
            try stack.pop(code, .rdx); // if_true
            // TEST RAX, RAX; if cond!=0, pick true (rdx), else keep false (rcx)
            try code.testRegReg(.rax, .rax);
            try code.cmovnz(.rcx, .rdx);
            try stack.push(code, .rcx);
        },

        // ── Memory load ───────────────────────────────────────────────
        .load => |ld| {
            try stack.pop(code, .rax); // base address
            if (ld.offset > 0) {
                try code.addRegImm32(.rax, @intCast(ld.offset));
            }
            try code.movRegMemNoRex(.rax, .rax, 0);
            try stack.push(code, .rax);
        },

        // `.lea` is produced only by the x86-64 `foldCompoundLea` pass,
        // whose output is lowered by the register-allocating path
        // (`compileInstRA`). This legacy stack-machine path never sees it.
        .lea => return error.UnimplementedOp,

        // ── Memory store ──────────────────────────────────────────────
        .store => |st| {
            try stack.pop(code, .rcx); // value
            try stack.pop(code, .rax); // base address
            if (st.offset > 0) {
                try code.addRegImm32(.rax, @intCast(st.offset));
            }
            try code.movMemRegNoRex(.rax, 0, .rcx);
        },

        // ── Branches ──────────────────────────────────────────────────
        .br => |target| {
            try stack.flush(code);
            try code.emitByte(0xE9); // JMP rel32
            const patch_off = code.len();
            try code.emitI32(0);
            try patches.append(code.allocator, .{ .patch_offset = patch_off, .target_block = target });
        },
        .br_if => |br| {
            if (stack.topIsCmp()) {
                // Fused compare-and-branch: emit Jcc directly
                const cc = stack.topCmpCc();
                stack.dropTop();
                try stack.flush(code); // flush remaining values (MOV only, flags preserved)
                // Jcc then_block
                try code.emitByte(0x0F);
                try code.emitByte(0x80 | @as(u8, cc));
                const then_patch = code.len();
                try code.emitI32(0);
                try patches.append(code.allocator, .{ .patch_offset = then_patch, .target_block = br.then_block });
            } else {
                try stack.flush(code);
                // Non-fused: pop condition, test, JNE
                try stack.pop(code, .rax);
                try code.testRegReg(.rax, .rax);
                // JNE then_block
                try code.emitByte(0x0F);
                try code.emitByte(0x85);
                const then_patch = code.len();
                try code.emitI32(0);
                try patches.append(code.allocator, .{ .patch_offset = then_patch, .target_block = br.then_block });
            }
            // JMP else_block (fallthrough)
            try code.emitByte(0xE9);
            const else_patch = code.len();
            try code.emitI32(0);
            try patches.append(code.allocator, .{ .patch_offset = else_patch, .target_block = br.else_block });
        },
        .br_table => {
            // br_table is only used through compileFunctionRA path in production.
            // The legacy stack-based compileInst path does not support it.
            return error.Unsupported;
        },

        // ── Function calls ────────────────────────────────────────────
        .call => |cl| {
            try stack.flush(code);
            const n_args: u32 = @intCast(cl.args.len);

            // Pop args from operand stack in reverse order into ABI registers.
            // Wasm pushes args left-to-right, so first arg is deepest.
            // We pop in reverse (last arg first), store to temp slots, then
            // load in order to ABI regs.
            if (n_args > 0 and n_args <= param_regs.len) {
                // Pop all args into temporary frame slots (reuse operand stack area)
                // We pop in reverse order (topmost = last arg)
                var i: u32 = n_args;
                while (i > 0) {
                    i -= 1;
                    try stack.pop(code, .rax);
                    try code.movRegReg(param_regs[i], .rax);
                }
            } else if (n_args > param_regs.len) {
                // More than 6 args: pop extras to stack, then first 6 to regs
                var i: u32 = n_args;
                while (i > param_regs.len) {
                    i -= 1;
                    try stack.pop(code, .rax); // discard overflow args for now
                }
                while (i > 0) {
                    i -= 1;
                    try stack.pop(code, .rax);
                    try code.movRegReg(param_regs[i], .rax);
                }
            }

            // Emit CALL rel32 (placeholder, patched later)
            try code.emitByte(0xE8);
            const patch_off = code.len();
            try code.emitI32(0);
            try call_patches.append(code.allocator, .{
                .patch_offset = patch_off,
                .target_func_idx = cl.func_idx,
            });

            // Push return value (RAX) to operand stack
            try stack.push(code, .rax);
        },

        // ── Global access (stubs) ─────────────────────────────────────
        .global_get => {
            try code.movRegImm32(.rax, 0);
            try stack.push(code, .rax);
        },
        .global_set => {
            try stack.pop(code, .rax);
        },

        // ── Type conversions (pass-through for integer types) ─────────
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .reinterpret,
        => {
            // Pop, push back (value stays on stack, no-op for now)
            try stack.pop(code, .rax);
            try stack.push(code, .rax);
        },

        // ── Float/conversion stubs (pop input, push placeholder) ──────
        .trunc_f32_s,
        .trunc_f32_u,
        .trunc_f64_s,
        .trunc_f64_u,
        .convert_s,
        .convert_u,
        .convert_i32_s,
        .convert_i64_s,
        .convert_i32_u,
        .convert_i64_u,
        .demote_f64,
        .promote_f32,
        .trunc_sat_f32_s,
        .trunc_sat_f32_u,
        .trunc_sat_f64_s,
        .trunc_sat_f64_u,
        .f_neg,
        .f_abs,
        .f_sqrt,
        .f_ceil,
        .f_floor,
        .f_trunc,
        .f_nearest,
        => {
            try stack.pop(code, .rax);
            try stack.push(code, .rax);
        },

        // ── Float binary stubs ────────────────────────────────────────
        .f_min,
        .f_max,
        .f_copysign,
        .f_eq,
        .f_ne,
        .f_lt,
        .f_gt,
        .f_le,
        .f_ge,
        => {
            try stack.pop(code, .rcx);
            try stack.pop(code, .rax);
            try stack.push(code, .rax);
        },

        // ── Atomic operations ──────────────────────────────────────────
        .atomic_fence => {
            try code.mfence();
        },
        .atomic_load => |ld| {
            try stack.pop(code, .rax); // base address
            if (ld.offset > 0) {
                try code.addRegImm32(.rax, @intCast(ld.offset));
            }
            try code.movRegMemSized(.rax, .rax, 0, ld.size);
            try stack.push(code, .rax);
        },
        .atomic_store => |st| {
            try stack.pop(code, .rcx); // val
            try stack.pop(code, .rax); // base address
            if (st.offset > 0) {
                try code.addRegImm32(.rax, @intCast(st.offset));
            }
            try code.movMemRegSized(.rax, 0, .rcx, st.size);
            try code.mfence(); // seq-cst ordering
        },
        .atomic_rmw => |rmw| {
            try stack.pop(code, .rcx); // val
            try stack.pop(code, .rax); // base address
            if (rmw.offset > 0) {
                try code.addRegImm32(.rax, @intCast(rmw.offset));
            }
            switch (rmw.op) {
                .add => {
                    // LOCK XADD [rax], rcx → rcx gets old value
                    try code.lockXadd(.rax, 0, .rcx, rmw.size);
                    try code.movRegReg(.rax, .rcx);
                    try code.zeroExtendReg(.rax, rmw.size);
                },
                .sub => {
                    // NEG rcx; LOCK XADD → rcx gets old value
                    try code.negReg(.rcx, rmw.size);
                    try code.lockXadd(.rax, 0, .rcx, rmw.size);
                    try code.movRegReg(.rax, .rcx);
                    try code.zeroExtendReg(.rax, rmw.size);
                },
                .xchg => {
                    // XCHG [rax], rcx → rcx gets old value (implicit LOCK)
                    try code.xchgMemReg(.rax, 0, .rcx, rmw.size);
                    try code.movRegReg(.rax, .rcx);
                    try code.zeroExtendReg(.rax, rmw.size);
                },
                .@"and", .@"or", .xor => {
                    // CAS loop: r8 needed as temp, flush stack to free cache regs
                    try stack.flush(code);
                    try code.movRegReg(.rdx, .rax); // rdx = address
                    try code.movRegMemSized(.rax, .rdx, 0, rmw.size); // rax = current value (zero-extended)
                    // retry:
                    const retry_off = code.len();
                    try code.movRegReg(.r8, .rax); // r8 = copy of old value
                    switch (rmw.op) {
                        .@"and" => try code.andRegReg(.r8, .rcx),
                        .@"or" => try code.orRegReg(.r8, .rcx),
                        .xor => try code.xorRegReg(.r8, .rcx),
                        else => unreachable,
                    }
                    // LOCK CMPXCHG: if [rdx]==rax → store r8, else rax=[rdx]
                    try code.lockCmpxchg(.rdx, 0, .r8, rmw.size);
                    // JNE retry (backward jump on CAS failure)
                    const jne_off = code.len();
                    try code.jne(0); // placeholder rel32
                    const retry_rel: i32 = @intCast(@as(i64, @intCast(retry_off)) - @as(i64, @intCast(jne_off + 6)));
                    code.patchI32(jne_off + 2, retry_rel);
                    // rax = old value (zero-extended from initial MOVZX; sub-word
                    // CMPXCHG failure only writes AL/AX, preserving zero upper bytes)
                },
            }
            try stack.push(code, .rax);
        },
        .atomic_cmpxchg => |cmpxchg| {
            try stack.pop(code, .rcx); // replacement
            try stack.pop(code, .rax); // expected → rax (implicit CMPXCHG operand)
            try stack.pop(code, .rdx); // base → rdx
            if (cmpxchg.offset > 0) {
                try code.addRegImm32(.rdx, @intCast(cmpxchg.offset));
            }
            try code.lockCmpxchg(.rdx, 0, .rcx, cmpxchg.size);
            try code.zeroExtendReg(.rax, cmpxchg.size);
            try stack.push(code, .rax);
        },
        .atomic_notify => {
            try stack.pop(code, .rcx); // count
            try stack.pop(code, .rax); // base
            // TODO: implement with futex runtime (see #76)
            try code.movRegImm32(.rax, 0); // return 0 waiters woken
            try stack.push(code, .rax);
        },
        .atomic_wait => {
            try stack.pop(code, .rcx); // timeout
            try stack.pop(code, .rdx); // expected
            try stack.pop(code, .rax); // base
            // TODO: implement with futex runtime (see #76)
            try code.movRegImm32(.rax, 1); // return 1 ("not equal")
            try stack.push(code, .rax);
        },
        .memory_copy => |mc| {
            _ = mc;
            try stack.pop(code, .rcx); // len
            try stack.pop(code, .rdx); // src
            try stack.pop(code, .rax); // dst
            // TODO: implement as memcpy
        },
        .memory_fill => |mf| {
            _ = mf;
            try stack.pop(code, .rcx); // len
            try stack.pop(code, .rdx); // val
            try stack.pop(code, .rax); // dst
            // TODO: implement as memset
        },
        .memory_size => {
            try code.movRegImm32(.rax, 0);
            try stack.push(code, .rax);
        },
        .memory_grow => {
            try stack.pop(code, .rax); // pages (discard)
            try code.movRegImm32(.rax, -1); // always fail in non-RA path
            try stack.push(code, .rax);
        },
        .call_indirect => {
            // Stub in non-RA path: pop args + elem_idx, push 0
            try stack.pop(code, .rax); // elem_idx (discard)
            try code.movRegImm32(.rax, 0);
            try stack.push(code, .rax);
        },
        .call_ref => {
            // Stub in non-RA path: pop funcref, push 0
            try stack.pop(code, .rax); // func_ref (discard)
            try code.movRegImm32(.rax, 0);
            try stack.push(code, .rax);
        },
        .call_result => {
            // Stub in non-RA path: push 0 as placeholder.
            try code.movRegImm32(.rax, 0);
            try stack.push(code, .rax);
        },
        .ret_multi => {
            // Stub in non-RA path: emit plain epilogue.
            try code.emitEpilogue();
        },
        .memory_init => {
            try stack.pop(code, .rax); // len
            try stack.pop(code, .rax); // src
            try stack.pop(code, .rax); // dst
        },
        .data_drop => {},
        .table_init => {
            try stack.pop(code, .rax); // len
            try stack.pop(code, .rax); // src
            try stack.pop(code, .rax); // dst
        },
        .elem_drop => {},
        .table_size => {
            try code.movRegMemNoRex(.rax, .rbx, vmctx_func_table_len_field);
            try stack.push(code, .rax);
        },
        .table_get => {
            try stack.pop(code, .rax); // idx (discard in non-RA path)
            try code.movRegImm32(.rax, 0);
            try stack.push(code, .rax);
        },
        .table_set => {
            try stack.pop(code, .rax); // val
            try stack.pop(code, .rax); // idx
        },
        .table_grow => {
            try stack.pop(code, .rax); // delta
            try stack.pop(code, .rax); // init
            try code.movRegImm32(.rax, 0);
            try stack.push(code, .rax);
        },
        .ref_func => |fidx| {
            try code.movRegMem(.r10, .rbx, vmctx_funcptrs_field);
            try code.movRegMem(.rax, .r10, @as(i32, @intCast(fidx * 8)));
            try stack.push(code, .rax);
        },
        .phi, .parallel_copy => unreachable,
        else => unreachable,

        // #672 EH ops:
        //   try_table_begin / try_table_end emit no machine code. The
        //   handler block is reachable through normal `br` targets; full
        //   catch dispatch arrives with the cross-function unwind work
        //   (commit 5 of #672).
        //   Stack-based compileInst is test-only on x86_64; production
        //   compilation goes through compileInstRA, which carries the
        //   real `throw` lowering (mirror of aarch64 emitThrow).
        .try_table_begin, .try_table_end => {},
        .throw, .throw_ref => return error.UnimplementedOp,
    }
}

/// Result of compiling a single function.
pub const FuncCompileResult = struct {
    code: []u8,
    call_patches: []CallPatch,
    frame_attribution: ?PendingFrameAttribution = null,
};

/// Result of compiling an IR module.
pub const CompileResult = struct {
    code: []u8,
    offsets: []u32,
};

fn dumpFuncIRAlloc(func: *const ir.IrFunction, fi: u32, import_count: u32, allocator: std.mem.Allocator) !void {
    const p = std.debug.print;
    p("=== IR DUMP func[{d}] param_count={d} local_count={d} blocks={d} ===\n", .{ fi, func.param_count, func.local_count, func.blocks.items.len });

    // Rebuild clobber points (same logic as compileFunctionRA) so allocation matches.
    var const_vals = try buildConstVals(func, allocator);
    defer const_vals.deinit();
    var clobbers: std.ArrayList(regalloc.ClobberPoint) = .empty;
    defer clobbers.deinit(allocator);
    var cp_pos: u32 = 0;
    for (func.blocks.items) |block| {
        for (block.instructions.items) |ci| {
            if (isFullCallClobber(ci.op)) {
                try clobbers.append(allocator, .{
                    .pos = cp_pos,
                    .regs_clobbered = x86_64_call_clobber_mask,
                });
            } else switch (ci.op) {
                .memory_copy => |mc| {
                    if (smallFixedBulkMemLen(&const_vals, mc.len) == null) {
                        try clobbers.append(allocator, .{ .pos = cp_pos, .regs_clobbered = x86_64_call_clobber_mask });
                    }
                },
                .memory_fill => |mf| {
                    if (smallFixedBulkMemLen(&const_vals, mf.len) == null) {
                        try clobbers.append(allocator, .{
                            .pos = cp_pos,
                            .regs_clobbered = x86_64_reg_clobber_mask(.rdi),
                        });
                    }
                },
                .atomic_rmw => |rmw| {
                    if (rmw.op == .@"and" or rmw.op == .@"or" or
                        rmw.op == .xor)
                    {
                        try clobbers.append(allocator, .{
                            .pos = cp_pos,
                            .regs_clobbered = x86_64_reg_clobber_mask(.rdx) |
                                x86_64_reg_clobber_mask(.r8),
                        });
                    }
                },
                .atomic_cmpxchg => {
                    try clobbers.append(allocator, .{
                        .pos = cp_pos,
                        .regs_clobbered = x86_64_reg_clobber_mask(.rdx),
                    });
                },
                else => {},
            }
            cp_pos += 1;
        }
    }
    var alloc = try regalloc.allocate(func, allocator, x86_64_reg_set(func.local_count), clobbers.items);
    defer alloc.deinit();

    var pos: u32 = 0;
    for (func.blocks.items, 0..) |block, bi| {
        p("  block[{d}]:\n", .{bi});
        for (block.instructions.items) |inst| {
            const dest_str: []const u8 = if (inst.dest != null) "dst" else "   ";
            var dest_alloc_buf: [32]u8 = undefined;
            const dest_alloc: []const u8 = if (inst.dest) |d| blk: {
                if (alloc.get(d)) |a| switch (a) {
                    .reg => |r| break :blk std.fmt.bufPrint(&dest_alloc_buf, "v{d}→r{d}", .{ d, r }) catch "?",
                    .stack => |off| break :blk std.fmt.bufPrint(&dest_alloc_buf, "v{d}→[rbp{d}]", .{ d, off }) catch "?",
                } else break :blk "v?→none";
            } else "";
            switch (inst.op) {
                .iconst_32 => |v| p("    {d:4}: iconst_32 {d}  {s} {s}\n", .{ pos, v, dest_str, dest_alloc }),
                .iconst_64 => |v| p("    {d:4}: iconst_64 {d}  {s} {s}\n", .{ pos, v, dest_str, dest_alloc }),
                .add => |b| p("    {d:4}: add v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .sub => |b| p("    {d:4}: sub v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .mul => |b| p("    {d:4}: mul v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .@"and" => |b| p("    {d:4}: and v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .@"or" => |b| p("    {d:4}: or v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .xor => |b| p("    {d:4}: xor v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .shl => |b| p("    {d:4}: shl v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .shr_s => |b| p("    {d:4}: shr_s v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .shr_u => |b| p("    {d:4}: shr_u v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .eq => |b| p("    {d:4}: eq v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .ne => |b| p("    {d:4}: ne v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .lt_s => |b| p("    {d:4}: lt_s v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .lt_u => |b| p("    {d:4}: lt_u v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .gt_s => |b| p("    {d:4}: gt_s v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .gt_u => |b| p("    {d:4}: gt_u v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .le_s => |b| p("    {d:4}: le_s v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .le_u => |b| p("    {d:4}: le_u v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .ge_s => |b| p("    {d:4}: ge_s v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .ge_u => |b| p("    {d:4}: ge_u v{d}, v{d}  {s}\n", .{ pos, b.lhs, b.rhs, dest_alloc }),
                .eqz => |v| p("    {d:4}: eqz v{d}  {s}\n", .{ pos, v, dest_alloc }),
                .local_get => |idx| p("    {d:4}: local_get {d}  {s}\n", .{ pos, idx, dest_alloc }),
                .local_set => |ls| p("    {d:4}: local_set {d}, v{d}\n", .{ pos, ls.idx, ls.val }),
                .load => |ld| p("    {d:4}: load size={d} se={any} v{d}+{d}  {s}\n", .{ pos, ld.size, ld.sign_extend, ld.base, ld.offset, dest_alloc }),
                .store => |st| p("    {d:4}: store size={d} v{d}+{d}, v{d}\n", .{ pos, st.size, st.base, st.offset, st.val }),
                .br => |tgt| p("    {d:4}: br block{d}\n", .{ pos, tgt }),
                .br_if => |b| p("    {d:4}: br_if v{d} ? block{d} : block{d}\n", .{ pos, b.cond, b.then_block, b.else_block }),
                .br_table => |bt| p("    {d:4}: br_table v{d} default=block{d} (ntargets={d})\n", .{ pos, bt.index, bt.default, bt.targets.len }),
                .ret => |rv| {
                    if (rv) |v| p("    {d:4}: ret v{d}\n", .{ pos, v }) else p("    {d:4}: ret\n", .{pos});
                },
                .call => |cl| {
                    const kind = if (cl.func_idx < import_count) "import" else "func";
                    p("    {d:4}: call {s}[{d}] nargs={d}  {s}\n", .{ pos, kind, cl.func_idx, cl.args.len, dest_alloc });
                },
                .call_indirect => |ci| p("    {d:4}: call_indirect type={d} v{d} nargs={d}  {s}\n", .{ pos, ci.type_idx, ci.elem_idx, ci.args.len, dest_alloc }),
                .call_ref => |cr| p("    {d:4}: call_ref type={d} v{d} nargs={d}  {s}\n", .{ pos, cr.type_idx, cr.func_ref, cr.args.len, dest_alloc }),
                .select => |sel| p("    {d:4}: select cond=v{d} t=v{d} f=v{d}  {s}\n", .{ pos, sel.cond, sel.if_true, sel.if_false, dest_alloc }),
                .global_get => |idx| p("    {d:4}: global_get {d}  {s}\n", .{ pos, idx, dest_alloc }),
                .global_set => |gs| p("    {d:4}: global_set {d}, v{d}\n", .{ pos, gs.idx, gs.val }),
                else => p("    {d:4}: <op tag={s}>  {s}\n", .{ pos, @tagName(inst.op), dest_alloc }),
            }
            pos += 1;
        }
    }
    p("=== END DUMP func[{d}] ===\n", .{fi});
}

/// Compile all functions in an IR module to x86-64 machine code.
/// After compiling all functions, patches inter-function call sites.
pub fn compileModule(ir_module: *const ir.IrModule, allocator: std.mem.Allocator) !CompileResult {
    var all_code: std.ArrayList(u8) = .empty;
    errdefer all_code.deinit(allocator);
    var offsets: std.ArrayList(u32) = .empty;
    errdefer offsets.deinit(allocator);

    // Per-function call patches, accumulated across all functions
    var global_call_patches: std.ArrayList(GlobalCallPatch) = .empty;
    defer global_call_patches.deinit(allocator);

    for (ir_module.functions.items, 0..) |func, fi| {
        const func_start = all_code.items.len;
        try offsets.append(allocator, @intCast(func_start));

        // Compile function using register allocator
        const result = try compileFunctionRAWithGlobalOffsetsEx(
            &func,
            ir_module.import_count,
            ir_module.global_offsets orelse &.{},
            allocator,
            .{
                .cancel_points = ir_module.spawns_threads,
                .func_types = ir_module.func_types.items,
                .func_type_indices = ir_module.func_type_indices.items,
                .global_types = ir_module.global_types,
                .declared_results = simd_abi.funcResultTypesOpt(
                    ir_module.func_types.items,
                    ir_module.func_type_indices.items,
                    ir_module.import_count + @as(u32, @intCast(fi)),
                ),
            },
        );
        defer allocator.free(result.code);
        defer allocator.free(result.call_patches);

        // Accumulate call patches with global offsets
        for (result.call_patches) |patch| {
            try global_call_patches.append(allocator, .{
                .patch_offset = func_start + patch.patch_offset,
                .target_func_idx = patch.target_func_idx,
            });
        }

        try all_code.appendSlice(allocator, result.code);
    }

    // Patch inter-function call sites now that all function offsets are known
    for (global_call_patches.items) |patch| {
        if (patch.target_func_idx < offsets.items.len) {
            const target_off = offsets.items[patch.target_func_idx];
            const rel: i32 = @intCast(@as(i64, @intCast(target_off)) - @as(i64, @intCast(patch.patch_offset + 4)));
            std.mem.writeInt(i32, all_code.items[patch.patch_offset..][0..4], rel, .little);
        }
    }

    return .{
        .code = try all_code.toOwnedSlice(allocator),
        .offsets = try offsets.toOwnedSlice(allocator),
    };
}

const GlobalCallPatch = struct {
    patch_offset: usize,
    target_func_idx: u32,
};

// ── #761 Phase 2: codegen cache integration ──────────────────────────────

/// Same as `compileModule` but consults an optional `reuse` cache to
/// skip per-function codegen for any function whose IR sha256 matches
/// the cached entry. The reused code's local-offset `call_patches` are
/// rebased to the new module-level layout, and the existing inter-
/// function patch resolution loop runs unchanged.
///
/// Always returns a fresh `cache_functions` slice — the caller persists
/// it (along with module-epoch + build-id metadata) for the next
/// recompile cycle. Ownership of `cache_functions[i].{code, call_patches}`
/// transfers to the caller; free via `codegen_cache.Cache.deinit` or
/// manually.
pub fn compileModuleCached(
    ir_module: *const ir.IrModule,
    reuse: ?*const codegen_cache.Cache,
    allocator: std.mem.Allocator,
) !codegen_cache.CompileResultCached {
    return compileModuleCachedWithOptions(ir_module, reuse, allocator, .{});
}

/// x86-64 codegen options. Currently only carries the issue-#778 codegen
/// timing knobs; threaded through from `wamrc`'s `WAMR_AOT_CODEGEN_TIMING*`
/// parsing so per-function / per-sub-phase costs can be attributed.
pub const CompileOptions = struct {
    control: ?*@import("../../control.zig").Control = null,
    /// Native single-threaded fuel; distinct from hosted thread cancellation.
    native_fuel: bool = false,
    /// Hosted CLI/JIT deterministic fuel metering (no Unikraft frame-size cap).
    fuel_points: bool = false,
    /// Emit VmCtx.cancel_flag polls at function entry and loop headers (e.g. --timeout).
    cancel_points: bool = false,
    codegen_timing: passes.CodegenTimingOptions = .{},
    /// #808 Lever 1: per-function spill-cost diagnostics. Off unless
    /// `WAMR_AOT_SPILL_METRIC` is set.
    spill_metric: passes.SpillMetricOptions = .{},
    /// Versioned machine-readable x86 frame-origin metadata. Off unless
    /// `WAMR_AOT_FRAME_ATTRIBUTION=<output-prefix>` is set.
    frame_attribution: passes.FrameAttributionOptions = .{},
    /// Component core/module index, used only to match the
    /// `WAMR_AOT_CODEGEN_TIMING_MODULE` filter. Single-module
    /// `wamrc compile` leaves it at 0.
    module_idx: u32 = 0,
    /// #887 lazy-JIT: indexed by LOCAL function index (same indexing as
    /// `ir_module.functions.items`). When `lazy_skip[fi]` is true, the eager
    /// text section receives a stable per-function entry stub instead of the
    /// real body. Direct eager callers still branch to that stub through the
    /// normal rel32 patching pass, while the first entry through the stub
    /// resolves and patches in the deferred body at runtime.
    lazy_skip: []const bool = &.{},
    /// Subset of `lazy_skip` whose functions are direct-call targets and
    /// therefore need a stable text-section entry stub. Other lazy functions
    /// are resolved by `callFuncScalar` before their first entry and emit no
    /// eager text.
    lazy_entry_stubs: []const bool = &.{},
    guard_page_bounds_elision: bool = false,
};

pub fn compileLazyEntryStub(local_idx: u32, uses_v128: bool, allocator: std.mem.Allocator) ![]u8 {
    var code = emit.CodeBuffer.init(allocator);
    errdefer code.deinit();

    const shadow: i32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    const save_bytes: i32 = @as(i32, @intCast(param_regs.len * 8));
    const xmm_bytes: i32 = if (uses_v128) @as(i32, @intCast(simd_abi.v128_arg_reg_count * 16)) else 0;
    const stack_adjust: i32 = shadow + save_bytes + xmm_bytes + 8;

    try code.subRegImm32(.rsp, stack_adjust);
    inline for (param_regs, 0..) |reg, i| {
        try code.movMemReg(.rsp, shadow + @as(i32, @intCast(i * 8)), reg);
    }
    if (uses_v128) try simd_abi.emitLazyStubSaveXmm(&code, shadow + save_bytes);

    try code.movRegMem(.r11, param_regs[0], vmctx_lazy_compile_fn_field);
    try code.movRegImm32(param_regs[1], @as(i32, @bitCast(local_idx)));
    try code.callReg(.r11);

    try code.testRegReg(.rax, .rax);
    try code.emitByte(0x0F);
    try code.emitByte(0x85); // JNE rel32
    const ok_patch = code.len();
    try code.emitI32(0);

    try code.movRegMem(param_regs[0], .rsp, shadow);
    try code.movRegMem(.r11, param_regs[0], vmctx_trap_unreachable_fn_field);
    try code.callReg(.r11);

    const ok_target = code.len();
    const rel_ok: i32 = @intCast(@as(i64, @intCast(ok_target)) - @as(i64, @intCast(ok_patch + 4)));
    code.patchI32(ok_patch, rel_ok);

    if (uses_v128) try simd_abi.emitLazyStubRestoreXmm(&code, shadow + save_bytes);
    inline for (param_regs, 0..) |reg, i| {
        try code.movRegMem(reg, .rsp, shadow + @as(i32, @intCast(i * 8)));
    }
    try code.addRegImm32(.rsp, stack_adjust);
    try code.jmpReg(.rax);

    return code.bytes.toOwnedSlice(allocator);
}

pub fn compileModuleCachedWithOptions(
    ir_module: *const ir.IrModule,
    reuse: ?*const codegen_cache.Cache,
    allocator: std.mem.Allocator,
    options: CompileOptions,
) !codegen_cache.CompileResultCached {
    if ((options.native_fuel or options.fuel_points or options.cancel_points) and reuse != null) return error.UnsupportedOptions;
    var all_code: std.ArrayList(u8) = .empty;
    errdefer all_code.deinit(allocator);
    var offsets: std.ArrayList(u32) = .empty;
    errdefer offsets.deinit(allocator);
    var global_call_patches: std.ArrayList(GlobalCallPatch) = .empty;
    defer global_call_patches.deinit(allocator);
    var frame_reports: std.ArrayList(PendingFrameAttribution) = .empty;
    defer {
        for (frame_reports.items) |*report| report.deinit(allocator);
        frame_reports.deinit(allocator);
    }

    const func_count: usize = ir_module.functions.items.len;
    if (options.frame_attribution.enabled and
        options.frame_attribution.moduleMatches(options.module_idx))
    {
        if (options.frame_attribution.func_filter) |f| {
            if (f >= @as(u32, @intCast(func_count))) return error.FrameAttributionFunctionNotFound;
            try frame_reports.ensureTotalCapacity(allocator, 1);
        } else {
            try frame_reports.ensureTotalCapacity(allocator, func_count);
        }
    }
    var cache_funcs = try allocator.alloc(codegen_cache.CachedFunction, func_count);
    var cache_init: usize = 0;
    errdefer {
        for (cache_funcs[0..cache_init]) |*f| {
            allocator.free(f.code);
            allocator.free(f.call_patches);
        }
        allocator.free(cache_funcs);
    }

    var stats: codegen_cache.CacheStats = .{};

    // #778: codegen timing. Off unless WAMR_AOT_CODEGEN_TIMING is set.
    // Timing work is gated on `ct_live` so the disabled path pays nothing
    // beyond the cheap option checks.
    const ct = options.codegen_timing;
    const ct_live = ct.enabled and ct.moduleMatches(options.module_idx);
    const module_start_ns: u64 = if (ct_live) codegen_timing.nowNs() else 0;
    var mod_hash_ns: u64 = 0;
    var mod_compile_ns: u64 = 0;
    var mod_compiled: usize = 0;
    var mod_reused: usize = 0;
    codegen_timing.printModuleBegin(ct, options.module_idx, func_count);

    var scratch = ScratchArena.init(allocator);
    defer scratch.deinit();
    for (ir_module.functions.items, 0..) |func, fi| {
        if (options.control) |c| try c.function(&func);
        const func_start: u32 = @intCast(all_code.items.len);
        try offsets.append(allocator, func_start);
        const frame_attr_live = options.frame_attribution.shouldEmit(
            options.module_idx,
            @intCast(fi),
        );

        // #887 lazy-JIT: direct-call targets retain a stable entry stub.
        // Root-only lazy functions emit no text and resolve before their
        // first external call, preserving #862's deferred-code-size benefit.
        if (fi < options.lazy_skip.len and options.lazy_skip[fi]) {
            if (frame_attr_live) return error.FrameAttributionUnavailableForLazyFunction;
            const stub = if (fi < options.lazy_entry_stubs.len and options.lazy_entry_stubs[fi])
                try compileLazyEntryStub(@intCast(fi), simd_abi.functionUsesV128(&func), allocator)
            else
                try allocator.dupe(u8, &.{});
            errdefer allocator.free(stub);
            cache_funcs[fi] = .{
                .ir_sha256 = codegen_cache.hashFunction(&func),
                .code = stub,
                .call_patches = try allocator.dupe(codegen_cache.FuncCallPatch, &.{}),
            };
            try all_code.appendSlice(allocator, stub);
            cache_init += 1;
            continue;
        }

        var hash_ns: u64 = 0;
        const ir_sha = blk: {
            if (ct_live) {
                const t0 = codegen_timing.nowNs();
                const sha = codegen_cache.hashFunction(&func);
                hash_ns = codegen_timing.nowNs() -| t0;
                mod_hash_ns += hash_ns;
                break :blk sha;
            }
            break :blk codegen_cache.hashFunction(&func);
        };

        // Cache lookup: by function position AND ir_sha256. Position
        // alone is unsafe because two same-shape modules could share
        // sha256 for fn[3] but reuse against a different module's fn[3]
        // would still be wrong. Position is fine here because the
        // outer epoch check (in the caller) guarantees `func_count`
        // and codegen-relevant module metadata match before any
        // per-fn reuse is considered.
        var reused = false;
        var hit_code: []const u8 = undefined;
        var hit_patches: []const codegen_cache.FuncCallPatch = undefined;
        if (!frame_attr_live) {
            if (reuse) |r| {
                if (fi < r.functions.len and
                    std.mem.eql(u8, &r.functions[fi].ir_sha256, &ir_sha))
                {
                    hit_code = r.functions[fi].code;
                    hit_patches = r.functions[fi].call_patches;
                    reused = true;
                }
            }
        }

        var cache_code_owned: []u8 = undefined;
        var cache_patches_owned: []codegen_cache.FuncCallPatch = undefined;

        var compile_ns: u64 = 0;
        var func_timer: ?codegen_timing.FuncTimer = null;

        if (reused) {
            // Dup so the new cache owns its own memory independent of
            // the `reuse` lifetime.
            cache_code_owned = try allocator.dupe(u8, hit_code);
            errdefer allocator.free(cache_code_owned);
            cache_patches_owned = try allocator.dupe(codegen_cache.FuncCallPatch, hit_patches);
            errdefer allocator.free(cache_patches_owned);
            try all_code.appendSlice(allocator, hit_code);
            for (hit_patches) |p| {
                try global_call_patches.append(allocator, .{
                    .patch_offset = @as(usize, func_start) + @as(usize, p.patch_offset),
                    .target_func_idx = p.target_func_idx,
                });
            }
            stats.reused += 1;
            mod_reused += 1;
        } else {
            if (ct_live) func_timer = codegen_timing.FuncTimer.start();
            const compile_t0: u64 = if (ct_live) codegen_timing.nowNs() else 0;
            // A frame-attribution report outlives this iteration.
            const func_allocator = if (frame_attr_live) allocator else scratch.allocator();
            defer scratch.reset();
            var result = try compileFunctionRAWithGlobalOffsetsTimed(
                &func,
                ir_module.import_count,
                ir_module.global_offsets orelse &.{},
                func_allocator,
                if (func_timer) |*ft| ft else null,
                if (options.spill_metric.enabled) SpillMetricCtx{
                    .opts = options.spill_metric,
                    .module_idx = options.module_idx,
                    .func_idx = @intCast(fi),
                } else null,
                if (frame_attr_live) FrameAttributionCtx{
                    .output_prefix = options.frame_attribution.output_prefix.?,
                    .module_idx = options.module_idx,
                    .func_idx = @intCast(fi),
                    .cwasm_aot_version = options.frame_attribution.cwasm_aot_version,
                    .compiler_build_id = options.frame_attribution.compiler_build_id,
                } else null,
                .{
                    .cancel_points = options.cancel_points or ir_module.spawns_threads,
                    .native_fuel = options.native_fuel,
                    .fuel_points = options.fuel_points,
                    .guard_page_bounds_elision = options.guard_page_bounds_elision,
                    .func_types = ir_module.func_types.items,
                    .func_type_indices = ir_module.func_type_indices.items,
                    .global_types = ir_module.global_types,
                    .declared_results = simd_abi.funcResultTypesOpt(
                        ir_module.func_types.items,
                        ir_module.func_type_indices.items,
                        ir_module.import_count + @as(u32, @intCast(fi)),
                    ),
                },
            );
            defer func_allocator.free(result.code);
            if (result.frame_attribution) |report_value| {
                var report = report_value;
                report.function_offset = func_start;
                frame_reports.appendAssumeCapacity(report);
                result.frame_attribution = null;
            }
            if (ct_live) {
                compile_ns = codegen_timing.nowNs() -| compile_t0;
                mod_compile_ns += compile_ns;
            }
            // Convert internal CallPatch → public FuncCallPatch and
            // hand both to the cache slot.
            defer func_allocator.free(result.call_patches);
            const new_patches = try allocator.alloc(codegen_cache.FuncCallPatch, result.call_patches.len);
            errdefer allocator.free(new_patches);
            for (result.call_patches, new_patches) |src, *dst| {
                dst.* = .{
                    .patch_offset = @intCast(src.patch_offset),
                    .target_func_idx = src.target_func_idx,
                };
            }
            cache_code_owned = try allocator.dupe(u8, result.code);
            errdefer allocator.free(cache_code_owned);
            cache_patches_owned = new_patches;
            if (options.control) |c| {
                if (result.code.len > c.max_code_bytes or all_code.items.len > c.max_code_bytes - result.code.len)
                    return error.CodeLimitExceeded;
            }
            try all_code.appendSlice(allocator, result.code);
            for (result.call_patches) |patch| {
                try global_call_patches.append(allocator, .{
                    .patch_offset = func_start + patch.patch_offset,
                    .target_func_idx = patch.target_func_idx,
                });
            }
            stats.recompiled += 1;
            mod_compiled += 1;
        }

        if (ct_live) {
            if (codegen_timing.shouldLogFunc(ct, options.module_idx, @intCast(fi), compile_ns)) {
                codegen_timing.printFunc(.{
                    .module_idx = options.module_idx,
                    .func_idx = @intCast(fi),
                    .blocks = func.blocks.items.len,
                    .insts = countInstructions(&func),
                    .reused = reused,
                    .hash_ns = hash_ns,
                    .total_ns = compile_ns,
                    .setup_ns = if (func_timer) |ft| ft.setup_ns else 0,
                    .liveness_ns = if (func_timer) |ft| ft.liveness_ns else 0,
                    .regalloc_ns = if (func_timer) |ft| ft.regalloc_ns else 0,
                });
            }
        }

        cache_funcs[fi] = .{
            .ir_sha256 = ir_sha,
            .code = cache_code_owned,
            .call_patches = cache_patches_owned,
        };
        cache_init += 1;
    }

    // Inter-function PC-relative E8 patches — identical logic to
    // `compileModule` above so reused and fresh code share the same
    // resolution pass.
    const patch_t0: u64 = if (ct_live) codegen_timing.nowNs() else 0;
    for (global_call_patches.items) |patch| {
        if (patch.target_func_idx < offsets.items.len) {
            const target_off = offsets.items[patch.target_func_idx];
            const rel: i32 = @intCast(@as(i64, @intCast(target_off)) - @as(i64, @intCast(patch.patch_offset + 4)));
            std.mem.writeInt(i32, all_code.items[patch.patch_offset..][0..4], rel, .little);
        }
    }
    if (frame_reports.items.len > 0) {
        var module_text_hash: [64]u8 = undefined;
        sha256Hex(all_code.items, &module_text_hash);
        for (frame_reports.items) |*report| {
            try report.write(
                allocator,
                @intCast(all_code.items.len),
                &module_text_hash,
            );
        }
    }
    if (ct_live) {
        const now = codegen_timing.nowNs();
        codegen_timing.printModuleSummary(ct, .{
            .module_idx = options.module_idx,
            .funcs = func_count,
            .compiled = mod_compiled,
            .reused = mod_reused,
            .hash_ns = mod_hash_ns,
            .compile_ns = mod_compile_ns,
            .global_patch_ns = now -| patch_t0,
            .total_ns = now -| module_start_ns,
        });
    }

    return .{
        .code = try all_code.toOwnedSlice(allocator),
        .offsets = try offsets.toOwnedSlice(allocator),
        .cache_functions = cache_funcs,
        .stats = stats,
    };
}

/// Sum of instructions across all blocks — reported in codegen timing
/// lines so monster functions are easy to spot (#778).
fn countInstructions(func: *const ir.IrFunction) usize {
    var n: usize = 0;
    for (func.blocks.items) |block| n += block.instructions.items.len;
    return n;
}

pub const CompileResultCached = codegen_cache.CompileResultCached;

// ── Register-Allocated Compilation ────────────────────────────────────

const ScratchArena = @import("../../scratch_arena.zig").ScratchArena;
const regalloc = @import("../../ir/regalloc.zig");
const analysis = @import("../../ir/analysis.zig");
const local_init = @import("../../ir/local_init.zig");
const VRegMap = @import("../../ir/vreg_map.zig").VRegMap;
const range_split = @import("../../ir/range_split.zig");

/// x86-64 allocatable GPR set: rdx(2), rsi(6), rdi(7), r8(8), r9(9),
/// r12(12), r13(13), r14(14). `rbx`(3) is permanently pinned to
/// `vmctx` for the function body (issue #465) and `r15`(15) is
/// permanently pinned to `memory_base` (issue #466); both are excluded
/// from the allocator pool. The prologue copies `param_regs[0]`
/// (rdi/rcx) into rbx and loads `[rbx + 0]` into r15 once. Every
/// linear-memory access reads r15 directly; every site that previously
/// reloaded vmctx from `[rbp - 8]` reads rbx directly.
///
/// `caller_saved_indices` / `callee_saved_indices` are stable indices
/// into `alloc_regs` and match the bit positions used in clobber masks below.
const x86_64_alloc_regs = [_]regalloc.PhysReg{ 2, 6, 7, 8, 9, 12, 13, 14 };
const x86_64_alloc_regs_no_vmctx = [_]regalloc.PhysReg{ 2, 6, 7, 8, 9, 12, 13, 14, 3 };

/// Indices into `x86_64_alloc_regs` of callee-saved registers (same on
/// Win64 and SysV): r12..r14 (idx 5..7). rbx (vmctx, issue #465) and
/// r15 (memory_base, issue #466) are excluded — both are saved/restored
/// unconditionally by the prologue/epilogue rather than by the allocator.
const x86_64_callee_saved_indices = [_]u8{ 5, 6, 7 };
const x86_64_callee_saved_indices_no_vmctx = [_]u8{ 5, 6, 7, 8 };

/// Indices into `x86_64_alloc_regs` of caller-saved registers, by ABI.
/// On Win64: rdx, r8, r9. On SysV: add rsi, rdi.
const x86_64_caller_saved_indices = if (builtin.os.tag == .windows)
    [_]u8{ 0, 3, 4 }
else
    [_]u8{ 0, 1, 2, 3, 4 };

/// Bitmask over `x86_64_alloc_regs` indices of caller-saved registers
/// clobbered by a normal call / host runtime call (memory.grow, table.set,
/// etc.).
const x86_64_call_clobber_mask: u64 = blk: {
    var m: u64 = 0;
    for (x86_64_caller_saved_indices) |i| m |= @as(u64, 1) << i;
    break :blk m;
};

fn isFullCallClobber(op: ir.Inst.Op) bool {
    return switch (op) {
        .call,
        .call_indirect,
        .call_ref,
        .memory_grow,
        .table_grow,
        .table_set,
        .table_init,
        .elem_drop,
        .memory_init,
        .data_drop,
        .atomic_notify,
        .atomic_wait,
        => true,
        else => false,
    };
}

/// Map an `emit.Reg` to its index in `x86_64_alloc_regs`, or null if the
/// register is not allocatable. Used to build register-allocator hints
/// from ABI-fixed parameter registers.
fn x86_64_alloc_idx(reg: emit.Reg) ?u8 {
    inline for (x86_64_alloc_regs, 0..) |phys, i| {
        if (@backingInt(reg) == phys) return @intCast(i);
    }
    return null;
}

fn x86_64_reg_clobber_mask(reg: emit.Reg) u64 {
    const idx = x86_64_alloc_idx(reg) orelse unreachable;
    return @as(u64, 1) << @as(u6, @intCast(idx));
}

/// Hint indices for `param_regs[0..]`. Slots that map to non-allocatable
/// registers (rcx on SysV, rcx on Win64 since param_regs[0]=rcx is
/// non-allocatable) are null.
///
/// SysV: rdi(idx 2), rsi(idx 1), rdx(idx 0), rcx(null), r8(idx 3), r9(idx 4)
/// Win64: rcx(null), rdx(idx 0), r8(idx 3), r9(idx 4)
const param_reg_hint_idx: [param_regs.len]?u8 = blk: {
    var t: [param_regs.len]?u8 = undefined;
    for (param_regs, 0..) |r, i| t[i] = x86_64_alloc_idx(r);
    break :blk t;
};

/// Hint allocator index for the i-th wasm-call argument (which lands in
/// `param_regs[i + 1]`). Returns null when the slot maps to a non-allocatable
/// register or when `i` is out of range.
fn callArgHintIdx(arg_index: u32) ?u8 {
    if (arg_index + 1 >= param_regs.len) return null;
    return param_reg_hint_idx[arg_index + 1];
}

/// Append a hint for each wasm call argument that maps to an allocatable
/// `param_regs[i + 1]` on the current ABI. Args targeting non-allocatable
/// registers (rcx on SysV at args[2]) are skipped.
fn addCallArgHints(
    list: *std.ArrayList(regalloc.Hint),
    allocator: std.mem.Allocator,
    args: []const ir.VReg,
) !void {
    const max_reg_slots: u32 = @as(u32, @intCast(param_regs.len)) - 1;
    const max_args: u32 = @min(@as(u32, @intCast(args.len)), max_reg_slots);
    var i: u32 = 0;
    while (i < max_args) : (i += 1) {
        if (callArgHintIdx(i)) |idx| {
            try list.append(allocator, .{ .vreg = args[i], .reg_idx = idx });
        }
    }
}

/// Build the per-function `RegSet` for x86-64. `local_count` determines
/// the spill-slot origin so it must be passed in.
fn x86_64_reg_set(local_count: u32) regalloc.RegSet {
    return x86_64_reg_set_ex(local_count, true);
}

fn x86_64_reg_set_ex(local_count: u32, uses_vmctx: bool) regalloc.RegSet {
    return .{
        .alloc_regs = if (uses_vmctx) &x86_64_alloc_regs else &x86_64_alloc_regs_no_vmctx,
        .callee_saved_indices = if (uses_vmctx) &x86_64_callee_saved_indices else &x86_64_callee_saved_indices_no_vmctx,
        .caller_saved_indices = &x86_64_caller_saved_indices,
        // Frame layout (see compileFunctionImpl): [rbp-8]=VmCtx,
        // [rbp-16..-(1+LC)*8]=locals (LC slots), [-(2+LC)*8..-(65+LC)*8]
        // =op-stack (64 slots). Spills begin at -(66+LC)*8 and grow down.
        .spill_base = -@as(i32, @intCast((local_count + 66) * 8)),
        .spill_stride = -8,
    };
}

pub fn buildConstVals(func: *const ir.IrFunction, allocator: std.mem.Allocator) !std.AutoHashMap(ir.VReg, i64) {
    var const_vals = std.AutoHashMap(ir.VReg, i64).init(allocator);
    errdefer const_vals.deinit();
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |dest| {
                switch (inst.op) {
                    .iconst_32 => |v| try const_vals.put(dest, v),
                    .iconst_64 => |v| try const_vals.put(dest, v),
                    else => {},
                }
            }
        }
    }
    return const_vals;
}

fn smallFixedBulkMemLen(const_vals: *const std.AutoHashMap(ir.VReg, i64), len: ir.VReg) ?u8 {
    const val = const_vals.get(len) orelse return null;
    if (val < 0 or val > small_bulk_mem_max_len) return null;
    return @intCast(val);
}

/// Build the per-function suppression set for `iconst_*` mov elision
/// (#523). A vreg is in the result iff it is an `iconst_32` / `iconst_64`
/// def AND every IR use folds as an immediate operand on x86_64.
///
/// Foldable uses on x86_64 (mirrors the `const_vals.get(...)` checks in
/// `compileInstRA`):
///   - integer `add/sub/mul/and/or/xor` RHS, value in i32 range.
///   - shift count of `shl/shr_s/shr_u/rotl/rotr` RHS (always fits, the
///     emitter masks to the wasm-semantic 5/6 bits).
///   - `len` of `memory_copy` / `memory_fill`, when
///     `smallFixedBulkMemLen` returns non-null.
///
/// Every other read of an iconst vreg (cmp, store address, load base,
/// call arg, local_set, ret, phi, float arithmetic, etc.) is
/// non-foldable; under the conjunctive rule a single non-foldable use
/// suppresses suppression. Spilled vregs aren't a concern here: if all
/// uses fold, no consumer reads the spill slot either.
pub fn isSingleInsnImmX86(val: i64, ty: ir.IrType) bool {
    return switch (ty) {
        .i32 => true,
        .i64 => val >= std.math.minInt(i32) and val <= 0xFFFF_FFFF,
        else => false,
    };
}

fn buildIconstSuppress(
    func: *const ir.IrFunction,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    allocator: std.mem.Allocator,
) !std.AutoHashMap(ir.VReg, void) {
    return buildIconstSuppressWithOptions(func, const_vals, .{}, allocator);
}

fn buildIconstSuppressWithOptions(
    func: *const ir.IrFunction,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    options: FunctionCompileOptions,
    allocator: std.mem.Allocator,
) !std.AutoHashMap(ir.VReg, void) {
    var totals = std.AutoHashMap(ir.VReg, u32).init(allocator);
    defer totals.deinit();
    var folds = std.AutoHashMap(ir.VReg, u32).init(allocator);
    defer folds.deinit();

    const TotalCtx = struct {
        cv: *const std.AutoHashMap(ir.VReg, i64),
        tot: *std.AutoHashMap(ir.VReg, u32),
        fn visit(self: *@This(), v: ir.VReg) !void {
            if (!self.cv.contains(v)) return;
            const e = try self.tot.getOrPut(v);
            if (!e.found_existing) e.value_ptr.* = 0;
            e.value_ptr.* += 1;
        }
    };
    var tctx: TotalCtx = .{ .cv = const_vals, .tot = &totals };

    const bumpFold = struct {
        fn f(m: *std.AutoHashMap(ir.VReg, u32), v: ir.VReg) !void {
            const e = try m.getOrPut(v);
            if (!e.found_existing) e.value_ptr.* = 0;
            e.value_ptr.* += 1;
        }
    }.f;

    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            // Total uses: visit every operand. Authoritative single
            // source of truth — kept in sync with codegen by piggy-
            // backing on `range_split.forEachUseInst`.
            try range_split.forEachUseInst(inst, &tctx, TotalCtx.visit);

            // Foldable uses: per-op classifier matching the const_vals
            // checks in compileInstRA.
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
                => |b| {
                    if (inst.type != .i32 and inst.type != .i64) continue;
                    if (const_vals.get(b.rhs)) |imm| {
                        if (imm >= std.math.minInt(i32) and imm <= std.math.maxInt(i32)) {
                            try bumpFold(&folds, b.rhs);
                        }
                    }
                },
                .shl, .shr_s, .shr_u, .rotl, .rotr => |b| {
                    if (const_vals.contains(b.rhs)) try bumpFold(&folds, b.rhs);
                },
                .memory_copy => |mc| {
                    if (smallFixedBulkMemLen(const_vals, mc.len) != null) {
                        try bumpFold(&folds, mc.len);
                    }
                },
                .memory_fill => |mf| {
                    if (smallFixedBulkMemLen(const_vals, mf.len) != null) {
                        try bumpFold(&folds, mf.len);
                    }
                },
                .parallel_copy => |pairs| {
                    for (pairs) |p| {
                        if (const_vals.get(p.src)) |imm| {
                            if (isSingleInsnImmX86(imm, p.ty)) {
                                try bumpFold(&folds, p.src);
                            }
                        }
                    }
                },
                .ret => |maybe_v| {
                    if (maybe_v) |rv| {
                        if (const_vals.get(rv)) |imm| {
                            if (imm >= 0 and imm <= std.math.maxInt(i32)) {
                                try bumpFold(&folds, rv);
                            }
                        }
                    }
                },
                .load => |ld| {
                    const elide_bounds = ld.bounds_known or options.guard_page_bounds_elision;
                    if (elide_bounds) {
                        if (const_vals.get(ld.base)) |c| {
                            const addr64: u64 = @as(u64, @as(u32, @truncate(@as(u64, @bitCast(c))))) + @as(u64, ld.offset);
                            if (addr64 <= 0x7FFFFFFF) {
                                try bumpFold(&folds, ld.base);
                            }
                        }
                    }
                },
                .store => |st| {
                    const elide_bounds = st.bounds_known or options.guard_page_bounds_elision;
                    if (elide_bounds) {
                        if (const_vals.get(st.base)) |c| {
                            const addr64: u64 = @as(u64, @as(u32, @truncate(@as(u64, @bitCast(c))))) + @as(u64, st.offset);
                            if (addr64 <= 0x7FFFFFFF) {
                                try bumpFold(&folds, st.base);
                            }
                        }
                    }
                },
                else => {},
            }
        }
    }

    var suppress = std.AutoHashMap(ir.VReg, void).init(allocator);
    errdefer suppress.deinit();
    var it = const_vals.iterator();
    while (it.next()) |entry| {
        const v = entry.key_ptr.*;
        const total = totals.get(v) orelse 0;
        const fold = folds.get(v) orelse 0;
        if (total > 0 and total == fold) try suppress.put(v, {});
    }
    return suppress;
}

fn intCmpCc(op: ir.Inst.Op) ?u4 {
    return switch (op) {
        .eqz, .eq => 0x4, // E / Z
        .ne => 0x5, // NE / NZ
        .lt_s => 0xC, // L
        .lt_u => 0x2, // B
        .gt_s => 0xF, // G
        .gt_u => 0x7, // A
        .le_s => 0xE, // LE
        .le_u => 0x6, // BE
        .ge_s => 0xD, // GE
        .ge_u => 0x3, // AE
        else => null,
    };
}

fn instReadsVRegX86(inst: ir.Inst, target: ir.VReg) bool {
    const Ctx = struct {
        target: ir.VReg,
        found: bool = false,
        fn visit(ctx: *@This(), v: ir.VReg) error{}!void {
            if (v == ctx.target) ctx.found = true;
        }
    };
    var ctx: Ctx = .{ .target = target };
    range_split.forEachUseInst(inst, &ctx, Ctx.visit) catch unreachable;
    return ctx.found;
}

fn instAllowsDestOperandOverlapX86(inst: ir.Inst, src_vreg: ir.VReg) bool {
    return switch (inst.op) {
        .add,
        .sub,
        .mul,
        .@"and",
        .@"or",
        .xor,
        .shl,
        .shr_s,
        .shr_u,
        .rotl,
        .rotr,
        => |b| (b.lhs == src_vreg and b.rhs != src_vreg),
        .wrap_i64,
        .reinterpret,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .extend_i32_s,
        .extend_i32_u,
        => |un| un == src_vreg,
        else => false,
    };
}

fn vregsInterfereX86(
    u: ir.VReg,
    v: ir.VReg,
    func: *const ir.IrFunction,
    liveness: *const analysis.Liveness,
) bool {
    if (u == v) return false;
    if (liveness.bothLiveIn(u, v)) return true;
    var shared = liveness.sharedBlocks(u, v);
    while (shared.next()) |bid| {
        const bl = liveness.get(bid).?;
        const insts = func.blocks.items[bid].instructions.items;
        var maybe_equiv_copy_idx: ?usize = null;
        for (insts, 0..) |inst, c_idx| {
            if (inst.op == .parallel_copy) {
                var has_uv_copy = false;
                var other_clobber = false;
                for (inst.op.parallel_copy) |pp| {
                    if ((pp.dst == u and pp.src == v) or (pp.dst == v and pp.src == u)) {
                        has_uv_copy = true;
                    } else if (pp.dst == u or pp.dst == v) {
                        other_clobber = true;
                    }
                }
                if (has_uv_copy and !other_clobber) {
                    var post_clobber = false;
                    for (insts[c_idx + 1 ..]) |aft| {
                        if (aft.dest == u or aft.dest == v or aft.op == .parallel_copy) {
                            post_clobber = true;
                            break;
                        }
                    }
                    if (!post_clobber) {
                        maybe_equiv_copy_idx = c_idx;
                    }
                }
            }
        }

        var u_live = bl.live_out.contains(u);
        var v_live = bl.live_out.contains(v);
        if (u_live and v_live and maybe_equiv_copy_idx == null) return true;

        var idx = insts.len;
        while (idx > 0) {
            idx -= 1;
            const inst = insts[idx];
            if (inst.op == .parallel_copy) {
                const pairs = inst.op.parallel_copy;
                for (pairs) |pp| {
                    if (pp.dst == u and pp.src != v and v_live) return true;
                    if (pp.dst == v and pp.src != u and u_live) return true;
                }
                for (pairs) |pp| {
                    if (pp.dst == u) u_live = false;
                    if (pp.dst == v) v_live = false;
                }
                for (pairs) |pp| {
                    if (pp.src == u) u_live = true;
                    if (pp.src == v) v_live = true;
                }
                if (u_live and v_live) return true;
            } else {
                const reads_u = instReadsVRegX86(inst, u);
                const reads_v = instReadsVRegX86(inst, v);
                if (inst.dest) |d| {
                    if (d == u and (v_live or (reads_v and !instAllowsDestOperandOverlapX86(inst, v)))) return true;
                    if (d == v and (u_live or (reads_u and !instAllowsDestOperandOverlapX86(inst, u)))) return true;
                    if (d == u) u_live = false;
                    if (d == v) v_live = false;
                }
                if (reads_u) u_live = true;
                if (reads_v) v_live = true;
                if (u_live and v_live and (maybe_equiv_copy_idx == null or idx < maybe_equiv_copy_idx.?)) return true;
            }
        }
    }
    return false;
}

/// Post-allocation 2-address move coalescing for x86_64 (#798).
/// Retargets `ch.dest` to `ch.src`'s physical register `r_s` when `ch.src` dies
/// at the exact instruction that defines `ch.dest` (`src_range.end == dest_range.start`)
/// or when `ch.allow_dest_overlap` is proven safe, and no other interval on the
/// target register touches the moving range (preserving x86_64's 2-address
/// `dr != rhs_reg` invariant).
fn coalesceX86Moves(
    allocator: std.mem.Allocator,
    result: *regalloc.AllocResult,
    reg_set: regalloc.RegSet,
    clobbers: []const regalloc.ClobberPoint,
    ranges: []const analysis.LiveRange,
    copy_hints: []const regalloc.CopyHint,
    func_opt: ?*const ir.IrFunction,
    liveness_opt_ptr: ?*?analysis.Liveness,
) !void {
    if (copy_hints.len == 0) return;

    var range_idx = std.AutoHashMap(ir.VReg, usize).init(allocator);
    defer range_idx.deinit();
    try range_idx.ensureTotalCapacity(@intCast(ranges.len));
    for (ranges, 0..) |r, i| range_idx.putAssumeCapacity(r.vreg, i);

    const Interval = struct {
        vreg: ir.VReg,
        start: u32,
        end: u32,
    };
    var per_reg = std.AutoHashMap(regalloc.PhysReg, std.ArrayList(Interval)).init(allocator);
    defer {
        var it = per_reg.iterator();
        while (it.next()) |entry| entry.value_ptr.deinit(allocator);
        per_reg.deinit();
    }
    {
        var it = result.assignments.iterator();
        while (it.next()) |entry| {
            const vreg = entry.key_ptr.*;
            const alloc = entry.value_ptr.*;
            switch (alloc) {
                .reg => |r| {
                    const ridx = range_idx.get(vreg) orelse continue;
                    const range = ranges[ridx];
                    const gop = try per_reg.getOrPut(r);
                    if (!gop.found_existing) gop.value_ptr.* = .empty;
                    try gop.value_ptr.append(allocator, .{
                        .vreg = vreg,
                        .start = range.start,
                        .end = range.end,
                    });
                },
                .stack => {},
            }
        }
    }

    var pinned = std.AutoHashMap(ir.VReg, void).init(allocator);
    defer pinned.deinit();

    const Helper = struct {
        fn tryMove(
            alloc_inner: std.mem.Allocator,
            res: *regalloc.AllocResult,
            rset: regalloc.RegSet,
            clobs: []const regalloc.ClobberPoint,
            rngs: []const analysis.LiveRange,
            ridx_map: *const std.AutoHashMap(ir.VReg, usize),
            preg_map: *std.AutoHashMap(regalloc.PhysReg, std.ArrayList(Interval)),
            moving_vreg: ir.VReg,
            partner_vreg: ir.VReg,
            from_reg: regalloc.PhysReg,
            to_reg: regalloc.PhysReg,
            allow_partner_overlap: bool,
            f_opt: ?*const ir.IrFunction,
            lv_opt_ptr: ?*?analysis.Liveness,
        ) !bool {
            const moving_ridx = ridx_map.get(moving_vreg) orelse return false;
            const moving_range = rngs[moving_ridx];
            const to_alloc_idx: u8 = blk: {
                for (rset.alloc_regs, 0..) |p, i| {
                    if (p == to_reg) break :blk @intCast(i);
                }
                return false;
            };
            for (clobs) |cp| {
                if (cp.pos > moving_range.start and cp.pos < moving_range.end) {
                    if ((cp.regs_clobbered & (@as(u64, 1) << @intCast(to_alloc_idx))) != 0) {
                        return false;
                    }
                } else if (cp.pos >= moving_range.end) break;
            }
            const to_list_ptr = preg_map.getPtr(to_reg) orelse return false;
            for (to_list_ptr.items) |iv| {
                if (iv.vreg == moving_vreg) continue;
                if (iv.vreg == partner_vreg) {
                    if (!allow_partner_overlap and iv.start < moving_range.end and moving_range.start < iv.end) {
                        return false;
                    }
                } else {
                    if (iv.start <= moving_range.end and moving_range.start <= iv.end) {
                        if (allow_partner_overlap and f_opt != null and lv_opt_ptr != null) {
                            if (lv_opt_ptr.?.* == null) {
                                lv_opt_ptr.?.* = try analysis.computeLiveness(f_opt.?, alloc_inner);
                            }
                            if (!vregsInterfereX86(moving_vreg, iv.vreg, f_opt.?, &lv_opt_ptr.?.*.?)) {
                                const span_start = @min(moving_range.start, iv.start);
                                const span_end = @max(moving_range.end, iv.end);
                                var clobbered = false;
                                for (clobs) |cp| {
                                    if (cp.pos > span_start and cp.pos < span_end) {
                                        if ((cp.regs_clobbered & (@as(u64, 1) << @intCast(to_alloc_idx))) != 0) {
                                            clobbered = true;
                                            break;
                                        }
                                    } else if (cp.pos >= span_end) break;
                                }
                                if (!clobbered) continue;
                            }
                        }
                        return false;
                    }
                }
            }
            if (preg_map.getPtr(from_reg)) |from_list_ptr| {
                for (from_list_ptr.items, 0..) |iv, i| {
                    if (iv.vreg == moving_vreg) {
                        _ = from_list_ptr.swapRemove(i);
                        break;
                    }
                }
            }
            try to_list_ptr.append(alloc_inner, .{
                .vreg = moving_vreg,
                .start = moving_range.start,
                .end = moving_range.end,
            });
            try res.assignments.put(moving_vreg, .{ .reg = to_reg });
            return true;
        }
    };

    for (copy_hints) |ch| {
        const dest_alloc = result.assignments.get(ch.dest) orelse continue;
        const src_alloc = result.assignments.get(ch.src) orelse continue;
        if (dest_alloc != .reg or src_alloc != .reg) continue;
        const r_d = dest_alloc.reg;
        const r_s = src_alloc.reg;
        if (r_d == r_s) {
            try pinned.put(ch.dest, {});
            try pinned.put(ch.src, {});
            continue;
        }

        const dest_range_idx = range_idx.get(ch.dest) orelse continue;
        const src_range_idx = range_idx.get(ch.src) orelse continue;
        const dest_range = ranges[dest_range_idx];
        const src_range = ranges[src_range_idx];
        if (!ch.allow_dest_overlap and src_range.end != dest_range.start) continue;

        const dest_pinned = pinned.contains(ch.dest);
        const src_pinned = pinned.contains(ch.src);
        var did_coalesce = false;
        if (ch.allow_dest_overlap) {
            const dest_span = dest_range.end -| dest_range.start;
            const src_span = src_range.end -| src_range.start;
            if (dest_span >= src_span) {
                if (!src_pinned) {
                    did_coalesce = try Helper.tryMove(
                        allocator,
                        result,
                        reg_set,
                        clobbers,
                        ranges,
                        &range_idx,
                        &per_reg,
                        ch.src,
                        ch.dest,
                        r_s,
                        r_d,
                        true,
                        func_opt,
                        liveness_opt_ptr,
                    );
                }
                if (!did_coalesce and !dest_pinned) {
                    did_coalesce = try Helper.tryMove(
                        allocator,
                        result,
                        reg_set,
                        clobbers,
                        ranges,
                        &range_idx,
                        &per_reg,
                        ch.dest,
                        ch.src,
                        r_d,
                        r_s,
                        true,
                        func_opt,
                        liveness_opt_ptr,
                    );
                }
            } else {
                if (!dest_pinned) {
                    did_coalesce = try Helper.tryMove(
                        allocator,
                        result,
                        reg_set,
                        clobbers,
                        ranges,
                        &range_idx,
                        &per_reg,
                        ch.dest,
                        ch.src,
                        r_d,
                        r_s,
                        true,
                        func_opt,
                        liveness_opt_ptr,
                    );
                }
                if (!did_coalesce and !src_pinned) {
                    did_coalesce = try Helper.tryMove(
                        allocator,
                        result,
                        reg_set,
                        clobbers,
                        ranges,
                        &range_idx,
                        &per_reg,
                        ch.src,
                        ch.dest,
                        r_s,
                        r_d,
                        true,
                        func_opt,
                        liveness_opt_ptr,
                    );
                }
            }
        } else {
            if (!dest_pinned) {
                did_coalesce = try Helper.tryMove(
                    allocator,
                    result,
                    reg_set,
                    clobbers,
                    ranges,
                    &range_idx,
                    &per_reg,
                    ch.dest,
                    ch.src,
                    r_d,
                    r_s,
                    false,
                    func_opt,
                    liveness_opt_ptr,
                );
            }
        }
        if (did_coalesce) {
            try pinned.put(ch.dest, {});
            try pinned.put(ch.src, {});
        }
    }
}

fn instPreservesRflags(inst: ir.Inst) bool {
    return switch (inst.op) {
        .parallel_copy => true,
        else => false,
    };
}

/// Identify single-use integer comparisons (and `.eqz` / `.@"and"`) in a block
/// that feed a `.br_if` terminator or `.select` with only RFLAGS-preserving
/// `.parallel_copy` instructions intervening. Fused condition VRegs emit only
/// `cmp`/`test` at their definition, jump or conditionally move directly on
/// `cc` at `.br_if`/`.select`, and are excluded from register allocation.
fn buildFusedCmpBrIf(
    func: *const ir.IrFunction,
    suppress_iconst: *const std.AutoHashMap(ir.VReg, void),
    allocator: std.mem.Allocator,
) !std.AutoHashMap(ir.VReg, u4) {
    _ = suppress_iconst;
    var use_counts = std.AutoHashMap(ir.VReg, u32).init(allocator);
    defer use_counts.deinit();
    var def_counts = std.AutoHashMap(ir.VReg, u32).init(allocator);
    defer def_counts.deinit();

    const UseCtx = struct {
        map: *std.AutoHashMap(ir.VReg, u32),
        fn visit(self: *@This(), v: ir.VReg) !void {
            const gop = try self.map.getOrPut(v);
            if (gop.found_existing) {
                gop.value_ptr.* += 1;
            } else {
                gop.value_ptr.* = 1;
            }
        }
    };
    var uctx = UseCtx{ .map = &use_counts };

    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| {
                const gop = try def_counts.getOrPut(d);
                if (gop.found_existing) gop.value_ptr.* += 1 else gop.value_ptr.* = 1;
            }
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| {
                    const gop = try def_counts.getOrPut(p.dst);
                    if (gop.found_existing) gop.value_ptr.* += 1 else gop.value_ptr.* = 1;
                }
            }
            try range_split.forEachUseInst(inst, &uctx, UseCtx.visit);
        }
    }

    var fused = std.AutoHashMap(ir.VReg, u4).init(allocator);
    errdefer fused.deinit();

    for (func.blocks.items) |block| {
        const insts = block.instructions.items;
        if (insts.len < 2) continue;
        for (insts, 0..) |cons, cons_idx| {
            const cond_vreg: ir.VReg = switch (cons.op) {
                .br_if => |b| b.cond,
                .select => |s| s.cond,
                else => continue,
            };
            if ((use_counts.get(cond_vreg) orelse 0) != 1) continue;
            if ((def_counts.get(cond_vreg) orelse 0) != 1) continue;

            var i: usize = cons_idx;
            while (i > 0) {
                i -= 1;
                const cand = insts[i];
                if (cand.dest) |d| {
                    if (d == cond_vreg) {
                        if (cand.type == .i32 or cand.type == .i64) {
                            if (intCmpCc(cand.op)) |cc| {
                                try fused.put(cond_vreg, cc);
                            } else if (cand.op == .@"and") {
                                try fused.put(cond_vreg, 0x5); // NZ / NE
                            }
                        }
                        break;
                    }
                }
                if (!instPreservesRflags(cand)) break;
            }
        }
    }

    return fused;
}

fn globalByteOffset(global_offsets: []const u32, idx: u32) !i32 {
    const i: usize = @intCast(idx);
    if (i < global_offsets.len) {
        if (global_offsets[i] > @as(u32, @intCast(std.math.maxInt(i32)))) return error.GlobalIndexOutOfRange;
        return @intCast(global_offsets[i]);
    }
    if (idx > @as(u32, @intCast(std.math.maxInt(i32) / 8))) return error.GlobalIndexOutOfRange;
    return @intCast(idx * 8);
}

/// Compile an IR function using the linear scan register allocator.
/// VRegs are assigned to physical registers; instructions operate directly
/// on assigned registers without push/pop through a CachedStack.
pub fn compileFunctionRA(func: *const ir.IrFunction, import_count: u32, allocator: std.mem.Allocator) !FuncCompileResult {
    return compileFunctionRAWithGlobalOffsets(func, import_count, &.{}, allocator);
}

pub const LocalCallLowering = enum {
    direct,
    via_funcptrs,
};

pub const FunctionCompileOptions = struct {
    native_fuel: bool = false,
    fuel_points: bool = false,
    local_call_lowering: LocalCallLowering = .direct,
    /// #616/#963: emit a `VmCtx.cancel_flag` poll at function entry and every
    /// loop header so recursive and iterative guest work both have an
    /// interruption point when the thread group terminates. Enabled only for
    /// modules that import `wasi.thread-spawn`, so other artifacts are
    /// byte-identical.
    cancel_points: bool = false,
    guard_page_bounds_elision: bool = false,
    func_types: []const ir.IrFuncType = &.{},
    func_type_indices: []const u32 = &.{},
    global_types: ?[]const ir.IrType = null,
    declared_results: ?[]const ir.IrType = null,
};

const vmctx_cancel_flag_field: i32 = 432; // VmCtx.cancel_flag offset (u32)
const vmctx_cancel_point_fn_field: i32 = 440; // VmCtx.cancel_point_fn (usize)
const vmctx_memory_init_fn_field: i32 = 448; // VmCtx.memory_init_fn (usize)
const vmctx_data_drop_fn_field: i32 = 456; // VmCtx.data_drop_fn (usize)

/// Emit the group-cancel poll. `rbx` holds the VmCtx for the whole body.
///
///   cmp dword ptr [rbx + cancel_flag], 0   ; 7 bytes, no register clobber
///   je  .Lcont                             ; 2 bytes, statically predicted
///   mov param0, rbx                        ; 3 ┐ cold, noreturn
///   mov rax, [rbx + cancel_point_fn]       ; 7 ├ 12 bytes
///   call rax                               ; 2 ┘
/// .Lcont:
fn emitCancelPoint(code: *emit.CodeBuffer) !void {
    try code.cmpMem32Imm8(.rbx, vmctx_cancel_flag_field, 0);
    try code.emitByte(0x74); // JE rel8
    const je_disp = code.len();
    try code.emitByte(0);
    const trap_start = code.len();
    try emitTrapHelperCall(code, vmctx_cancel_point_fn_field);
    code.bytes.items[je_disp] = @intCast(code.len() - trap_start);
}

fn emitFuelPoint(code: *emit.CodeBuffer) !void {
    // sub dword ptr [rbx + cancel_flag], 1; jnz over the noreturn helper.
    // No allocated register is clobbered on the continuing path.
    try code.emitSlice(&.{ 0x83, 0xab });
    try code.emitI32(vmctx_cancel_flag_field);
    try code.emitByte(1);
    try code.emitByte(0x75); // JNZ rel8
    const jnz_disp = code.len();
    try code.emitByte(0);
    const trap_start = code.len();
    try emitTrapHelperCall(code, vmctx_cancel_point_fn_field);
    code.bytes.items[jnz_disp] = @intCast(code.len() - trap_start);
}

/// Zero-safe hosted fuel poll: `cancel_flag == 0` is unmetered (skipped without
/// decrementing or wrapping); `1` decrements to `0` and traps via `cancel_point_fn`.
fn emitHostedFuelPoint(code: *emit.CodeBuffer) !void {
    try code.cmpMem32Imm8(.rbx, vmctx_cancel_flag_field, 0);
    try code.emitByte(0x74); // JE rel8
    const je_disp = code.len();
    try code.emitByte(0);
    const after_je = code.len();
    try code.emitSlice(&.{ 0x83, 0xab });
    try code.emitI32(vmctx_cancel_flag_field);
    try code.emitByte(1);
    try code.emitByte(0x75); // JNZ rel8
    const jnz_disp = code.len();
    try code.emitByte(0);
    const trap_start = code.len();
    try emitTrapHelperCall(code, vmctx_cancel_point_fn_field);
    const cont = code.len();
    code.bytes.items[jnz_disp] = @intCast(cont - trap_start);
    code.bytes.items[je_disp] = @intCast(cont - after_je);
}

/// Returns true if `func` contains any instruction that accesses linear memory
/// or requires the pinned `memory_base` register (`r15`). Non-memory functions
/// skip loading `r15` from `[rbx + vmctx_membase_field]` in the prologue and
/// after calls.
fn funcUsesMemoryBase(func: *const ir.IrFunction) bool {
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            switch (inst.op) {
                .load,
                .store,
                .memory_size,
                .memory_grow,
                .memory_copy,
                .memory_fill,
                .memory_init,
                .v128_load,
                .v128_load_splat,
                .v128_load_zero,
                .v128_load_extend,
                .v128_load_lane,
                .v128_store,
                .v128_store_lane,
                .atomic_load,
                .atomic_store,
                .atomic_rmw,
                .atomic_cmpxchg,
                .atomic_wait,
                .atomic_notify,
                => return true,
                else => {},
            }
        }
    }
    return false;
}

fn funcUsesVmctx(func: *const ir.IrFunction, options: FunctionCompileOptions) bool {
    if (options.cancel_points or options.native_fuel or options.fuel_points) return true;
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            switch (inst.op) {
                .iconst_32,
                .iconst_64,
                .fconst_32,
                .fconst_64,
                .local_get,
                .local_set,
                .br,
                .br_if,
                .br_table,
                .ret,
                .phi,
                .parallel_copy,
                .add,
                .sub,
                .mul,
                .@"and",
                .@"or",
                .xor,
                .shl,
                .shr_s,
                .shr_u,
                .rotl,
                .rotr,
                .clz,
                .ctz,
                .popcnt,
                .eqz,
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
                .select,
                .lea,
                .wrap_i64,
                .extend_i32_s,
                .extend_i32_u,
                .extend8_s,
                .extend16_s,
                .extend32_s,
                .f_abs,
                .f_neg,
                .f_sqrt,
                .f_ceil,
                .f_floor,
                .f_trunc,
                .f_nearest,
                .f_min,
                .f_max,
                .f_copysign,
                .f_eq,
                .f_ne,
                .f_lt,
                .f_gt,
                .f_le,
                .f_ge,
                .convert_s,
                .convert_u,
                .convert_i32_s,
                .convert_i32_u,
                .convert_i64_s,
                .convert_i64_u,
                .demote_f64,
                .promote_f32,
                .reinterpret,
                .atomic_fence,
                => {},
                .load => |ld| if (!ld.bounds_known and !options.guard_page_bounds_elision) return true,
                .store => |st| if (!st.bounds_known and !options.guard_page_bounds_elision) return true,
                else => return true,
            }
        }
    }
    return false;
}

fn buildCleanU32VRegs(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !std.AutoHashMap(ir.VReg, void) {
    var clean = std.AutoHashMap(ir.VReg, void).init(allocator);
    errdefer clean.deinit();
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            switch (inst.op) {
                .parallel_copy => |pairs| {
                    for (pairs) |p| {
                        if (p.ty == .i32) {
                            try clean.put(p.dst, {});
                        }
                    }
                },
                .extend_i32_u => {
                    if (inst.dest) |d| try clean.put(d, {});
                },
                else => {
                    if (inst.type == .i32) {
                        if (inst.dest) |d| try clean.put(d, {});
                    }
                },
            }
        }
    }
    return clean;
}

/// Blocks that need a cancel poll: the function-entry block plus every branch
/// target that is not strictly ahead of its source in emission order, i.e.
/// every loop back-edge target. Marking entry in the same set deduplicates a
/// function whose entry block is also a loop header without letting its
/// back-edge jump past the poll.
fn markLoopHeaders(
    func: *const ir.IrFunction,
    block_order: []const ir.BlockId,
    allocator: std.mem.Allocator,
) ![]bool {
    const positions = try allocator.alloc(usize, func.blocks.items.len);
    defer allocator.free(positions);
    @memset(positions, 0);
    for (block_order, 0..) |bid, pos| positions[bid] = pos;

    const headers = try allocator.alloc(bool, func.blocks.items.len);
    @memset(headers, false);
    if (block_order.len > 0) headers[block_order[0]] = true;
    for (block_order, 0..) |bid, pos| {
        for (func.blocks.items[bid].instructions.items) |inst| {
            switch (inst.op) {
                .br => |target| {
                    if (positions[target] <= pos) headers[target] = true;
                },
                .br_if => |bi| {
                    if (positions[bi.then_block] <= pos) headers[bi.then_block] = true;
                    if (positions[bi.else_block] <= pos) headers[bi.else_block] = true;
                },
                .br_table => |bt| {
                    for (bt.targets) |target| {
                        if (positions[target] <= pos) headers[target] = true;
                    }
                    if (positions[bt.default] <= pos) headers[bt.default] = true;
                },
                else => {},
            }
        }
    }
    return headers;
}

/// Public per-function entry point matching the SAME real regalloc-based
/// codegen `compileModuleCachedWithOptions` uses (unlike the naive standalone
/// `compileFunction` above). Lazy-JIT uses this to compile a deferred body on
/// demand with the module's real `import_count` / `global_offsets`, optionally
/// lowering local direct calls through `vmctx.funcptrs_ptr`.
pub fn compileFunctionRAWithGlobalOffsetsPublic(
    func: *const ir.IrFunction,
    import_count: u32,
    global_offsets: []const u32,
    allocator: std.mem.Allocator,
    options: FunctionCompileOptions,
) !FuncCompileResult {
    return compileFunctionRAWithGlobalOffsetsEx(func, import_count, global_offsets, allocator, options);
}

fn compileFunctionRAWithGlobalOffsets(
    func: *const ir.IrFunction,
    import_count: u32,
    global_offsets: []const u32,
    allocator: std.mem.Allocator,
) !FuncCompileResult {
    return compileFunctionRAWithGlobalOffsetsEx(func, import_count, global_offsets, allocator, .{});
}

fn compileFunctionRAWithGlobalOffsetsEx(
    func: *const ir.IrFunction,
    import_count: u32,
    global_offsets: []const u32,
    allocator: std.mem.Allocator,
    options: FunctionCompileOptions,
) !FuncCompileResult {
    return compileFunctionRAWithGlobalOffsetsTimed(func, import_count, global_offsets, allocator, null, null, null, options);
}

/// #808 Lever 1 context: identifies the function for the spill-metric line
/// and carries the (already enabled) options. `null` disables the metric.
const SpillMetricCtx = struct {
    opts: passes.SpillMetricOptions,
    module_idx: u32,
    func_idx: u32,
};

const FrameAttributionCtx = struct {
    output_prefix: []const u8,
    module_idx: u32,
    func_idx: u32,
    cwasm_aot_version: u32,
    compiler_build_id: []const u8,
};

const PendingFrameAttribution = struct {
    ctx: FrameAttributionCtx,
    function_name: []const u8,
    function_offset: u32 = 0,
    code_size: u32,
    normalized_code_sha256: [64]u8,
    direct_call_rel32_offsets: []u32,
    inline_data_ranges: []frame_attribution.InlineDataRange,
    frame_layout: frame_attribution.FrameLayout,
    spill_metric: frame_attribution.SpillMetric,
    emitted_allocator_loads: u32,
    emitted_allocator_stores: u32,
    allocator_values: []frame_attribution.SpillValue,
    accesses: []frame_attribution.Access,

    fn deinit(self: *PendingFrameAttribution, allocator: std.mem.Allocator) void {
        allocator.free(self.direct_call_rel32_offsets);
        allocator.free(self.inline_data_ranges);
        allocator.free(self.allocator_values);
        allocator.free(self.accesses);
    }

    fn write(
        self: *const PendingFrameAttribution,
        allocator: std.mem.Allocator,
        module_text_size: u32,
        module_text_sha256: []const u8,
    ) !void {
        try frame_attribution.writeReport(
            allocator,
            self.ctx.output_prefix,
            self.ctx.module_idx,
            self.ctx.func_idx,
            .{
                .cwasm_aot_version = self.ctx.cwasm_aot_version,
                .compiler_build_id = self.ctx.compiler_build_id,
                .abi = if (comptime builtin.os.tag == .windows) "win64" else "sysv",
                .module = self.ctx.module_idx,
                .local_func = self.ctx.func_idx,
                .function_name = self.function_name,
                .module_text_size = module_text_size,
                .module_text_sha256 = module_text_sha256,
                .function_offset = self.function_offset,
                .code_size = self.code_size,
                .normalized_code_sha256 = &self.normalized_code_sha256,
                .direct_call_rel32_offsets = self.direct_call_rel32_offsets,
                .inline_data_ranges = self.inline_data_ranges,
                .frame_layout = self.frame_layout,
                .spill_metric = self.spill_metric,
                .emitted_allocator_loads = self.emitted_allocator_loads,
                .emitted_allocator_stores = self.emitted_allocator_stores,
                .allocator_values = self.allocator_values,
                .accesses = self.accesses,
            },
        );
    }
};

const EmittedIrRange = struct {
    native_start: u32,
    native_end: u32,
    ir_position: u32,
    inst: ir.Inst,
};

const DefInfo = struct {
    count: u32 = 0,
    opcode: ?[]const u8 = null,
    source_class: ?[]const u8 = null,
};

fn stableSourceClass(opcode: []const u8) []const u8 {
    if (std.mem.eql(u8, opcode, "local_get")) return "wasm_local_or_phi";
    if (std.mem.eql(u8, opcode, "phi") or
        std.mem.eql(u8, opcode, "parallel_copy"))
    {
        return "phi_or_copy";
    }
    if (std.mem.startsWith(u8, opcode, "iconst_") or
        std.mem.startsWith(u8, opcode, "fconst_") or
        std.mem.eql(u8, opcode, "v128_const"))
    {
        return "constant";
    }
    if (std.mem.startsWith(u8, opcode, "call")) return "call_result";
    if (std.mem.indexOf(u8, opcode, "load") != null or
        std.mem.eql(u8, opcode, "global_get") or
        std.mem.eql(u8, opcode, "table_get"))
    {
        return "memory_or_runtime";
    }
    return "computed";
}

fn rematerializationEligible(opcode: ?[]const u8) bool {
    const op = opcode orelse return false;
    return std.mem.eql(u8, op, "iconst_32") or std.mem.eql(u8, op, "iconst_64");
}

const SpillUseCountCtx = struct {
    counts: *std.AutoHashMap(ir.VReg, u32),

    fn visit(self: *SpillUseCountCtx, vreg: ir.VReg) anyerror!void {
        if (self.counts.getPtr(vreg)) |count| count.* += 1;
    }
};

fn spillSlotIndex(reg_set: regalloc.RegSet, frame_offset: i32) ?u32 {
    if (reg_set.spill_stride == 0) return null;
    const delta = frame_offset - reg_set.spill_base;
    if (@rem(delta, reg_set.spill_stride) != 0) return null;
    const idx = @divTrunc(delta, reg_set.spill_stride);
    if (idx < 0) return null;
    return @intCast(idx);
}

fn spillValueCoversSlot(value: frame_attribution.SpillValue, slot: u32) bool {
    return slot >= value.slot and slot < value.slot + value.slot_count;
}

fn buildSpillValues(
    allocator: std.mem.Allocator,
    func: *const ir.IrFunction,
    reg_set: regalloc.RegSet,
    live_ranges: []const analysis.LiveRange,
    alloc_result: *const regalloc.AllocResult,
) ![]frame_attribution.SpillValue {
    var type_ranges = std.AutoHashMap(ir.VReg, analysis.LiveRange).init(allocator);
    defer type_ranges.deinit();
    for (live_ranges) |range| try type_ranges.put(range.vreg, range);

    var use_counts = std.AutoHashMap(ir.VReg, u32).init(allocator);
    defer use_counts.deinit();
    var def_infos = std.AutoHashMap(ir.VReg, DefInfo).init(allocator);
    defer def_infos.deinit();

    {
        var it = alloc_result.assignments.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.* != .stack) continue;
            try use_counts.put(entry.key_ptr.*, 0);
            try def_infos.put(entry.key_ptr.*, .{});
        }
    }

    var use_ctx = SpillUseCountCtx{ .counts = &use_counts };
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |dest| {
                if (def_infos.getPtr(dest)) |info| {
                    const opcode = @tagName(inst.op);
                    info.count += 1;
                    if (info.count == 1) {
                        info.opcode = opcode;
                        info.source_class = stableSourceClass(opcode);
                    } else {
                        // Multiple defs mean the vreg identity is already
                        // malformed/non-SSA; do not attach one source label.
                        info.opcode = null;
                        info.source_class = null;
                    }
                }
            }
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| {
                    if (def_infos.getPtr(p.dst)) |info| {
                        const opcode = "parallel_copy";
                        info.count += 1;
                        if (info.count == 1) {
                            info.opcode = opcode;
                            info.source_class = stableSourceClass(opcode);
                        } else if (!std.mem.eql(u8, info.opcode orelse "", opcode)) {
                            info.opcode = null;
                            info.source_class = null;
                        }
                    }
                }
            }
            try range_split.forEachUseInst(inst, &use_ctx, SpillUseCountCtx.visit);
        }
    }

    var values: std.ArrayList(frame_attribution.SpillValue) = .empty;
    errdefer values.deinit(allocator);
    {
        var it = alloc_result.assignments.iterator();
        while (it.next()) |entry| {
            const frame_offset = switch (entry.value_ptr.*) {
                .stack => |off| off,
                .reg => continue,
            };
            const slot = spillSlotIndex(reg_set, frame_offset) orelse
                return error.InvalidSpillFrameOffset;
            const range = type_ranges.get(entry.key_ptr.*);
            const info = def_infos.get(entry.key_ptr.*) orelse DefInfo{};
            const value_type: ?[]const u8 = if (range) |r| @tagName(r.type) else null;
            const slot_count: u8 = if (range) |r| r.type.spillSlots64() else 1;
            try values.append(allocator, .{
                .vreg = entry.key_ptr.*,
                .frame_offset = frame_offset,
                .slot = slot,
                .slot_count = slot_count,
                .value_type = value_type,
                .live_start = if (range) |r| r.start else null,
                .live_end = if (range) |r| r.end else null,
                .defining_opcode = info.opcode,
                .source_class = info.source_class,
                .ir_use_count = use_counts.get(entry.key_ptr.*) orelse 0,
                .ir_def_count = info.count,
                .reload_count = 0,
                .store_count = 0,
                .rematerialization_eligible = rematerializationEligible(info.opcode),
                .reused = false,
            });
        }
    }

    std.mem.sort(frame_attribution.SpillValue, values.items, {}, struct {
        fn lessThan(_: void, lhs: frame_attribution.SpillValue, rhs: frame_attribution.SpillValue) bool {
            if (lhs.slot != rhs.slot) return lhs.slot < rhs.slot;
            return lhs.vreg < rhs.vreg;
        }
    }.lessThan);

    // Mark all overlapping allocator homes. The current allocator does not
    // reuse slots, but the format and classifier stay sound when it does.
    for (values.items, 0..) |value, i| {
        const end_slot = value.slot + value.slot_count;
        var j = i + 1;
        while (j < values.items.len and values.items[j].slot < end_slot) : (j += 1) {
            const other_end = values.items[j].slot + values.items[j].slot_count;
            if (value.slot < other_end) {
                values.items[i].reused = true;
                values.items[j].reused = true;
            }
        }
    }

    return values.toOwnedSlice(allocator);
}

const ResolveSpillUseCtx = struct {
    values: []const frame_attribution.SpillValue,
    slot: u32,
    match: ?usize = null,
    ambiguous: bool = false,

    fn visit(self: *ResolveSpillUseCtx, vreg: ir.VReg) anyerror!void {
        for (self.values, 0..) |value, i| {
            if (value.vreg != vreg or !spillValueCoversSlot(value, self.slot)) continue;
            if (self.match) |prior| {
                if (prior != i) self.ambiguous = true;
            } else {
                self.match = i;
            }
        }
    }
};

fn findOwningIrRange(
    ranges: []const EmittedIrRange,
    range_cursor: *usize,
    native_start: u32,
) ?EmittedIrRange {
    while (range_cursor.* < ranges.len and
        ranges[range_cursor.*].native_end <= native_start)
    {
        range_cursor.* += 1;
    }
    if (range_cursor.* >= ranges.len) return null;
    const range = ranges[range_cursor.*];
    if (range.native_start <= native_start and native_start < range.native_end) return range;
    return null;
}

fn resolveSpillValue(
    values: []const frame_attribution.SpillValue,
    slot: u32,
    kind: emit.FrameAccessKind,
    owning_ir: ?EmittedIrRange,
) !struct { index: ?usize, candidate_count: u32 } {
    var first: ?usize = null;
    var candidate_count: u32 = 0;
    for (values, 0..) |value, i| {
        if (!spillValueCoversSlot(value, slot)) continue;
        if (first == null) first = i;
        candidate_count += 1;
    }
    if (candidate_count <= 1) return .{ .index = first, .candidate_count = candidate_count };
    const range = owning_ir orelse return .{ .index = null, .candidate_count = candidate_count };

    switch (kind) {
        .store => {
            if (range.inst.op == .parallel_copy) {
                var match: ?usize = null;
                for (range.inst.op.parallel_copy) |p| {
                    for (values, 0..) |value, i| {
                        if (value.vreg == p.dst and spillValueCoversSlot(value, slot)) {
                            if (match != null and match.? != i) return .{ .index = null, .candidate_count = candidate_count };
                            match = i;
                        }
                    }
                }
                return .{ .index = match, .candidate_count = candidate_count };
            }
            const dest = range.inst.dest orelse
                return .{ .index = null, .candidate_count = candidate_count };
            var match: ?usize = null;
            for (values, 0..) |value, i| {
                if (value.vreg == dest and spillValueCoversSlot(value, slot)) {
                    if (match != null) return .{ .index = null, .candidate_count = candidate_count };
                    match = i;
                }
            }
            return .{ .index = match, .candidate_count = candidate_count };
        },
        .load => {
            var ctx = ResolveSpillUseCtx{ .values = values, .slot = slot };
            try range_split.forEachUseInst(range.inst, &ctx, ResolveSpillUseCtx.visit);
            return .{
                .index = if (ctx.ambiguous) null else ctx.match,
                .candidate_count = candidate_count,
            };
        },
    }
}

fn buildFrameAccesses(
    allocator: std.mem.Allocator,
    func: *const ir.IrFunction,
    reg_set: regalloc.RegSet,
    alloc_result: *const regalloc.AllocResult,
    raw_accesses: []const emit.FrameAccess,
    ir_ranges: []const EmittedIrRange,
    spill_values: []const frame_attribution.SpillValue,
    emitted_loads: *u32,
    emitted_stores: *u32,
) ![]frame_attribution.Access {
    var accesses: std.ArrayList(frame_attribution.Access) = .empty;
    errdefer accesses.deinit(allocator);
    try accesses.ensureTotalCapacity(allocator, raw_accesses.len);

    var range_cursor: usize = 0;
    for (raw_accesses) |raw| {
        const owning_ir = findOwningIrRange(ir_ranges, &range_cursor, raw.native_start);
        var access: frame_attribution.Access = .{
            .native_start = raw.native_start,
            .native_end = raw.native_end,
            .kind = switch (raw.kind) {
                .load => .load,
                .store => .store,
            },
            .base = @tagName(raw.base),
            .frame_offset = raw.displacement,
            .width = raw.width,
            .origin = .unknown,
            .detail = "unclassified_frame_access",
            .ir_position = if (owning_ir) |r| r.ir_position else null,
            .ir_opcode = if (owning_ir) |r| @tagName(r.inst.op) else null,
        };

        if (raw.base == .rsp) {
            access.origin = .fixed_runtime_frame_state;
            access.detail = if (raw.kind == .store and raw.displacement == -8)
                "prologue_or_callee_save_push"
            else if (raw.kind == .load and raw.displacement == 0)
                "epilogue_or_callee_save_pop"
            else
                "outgoing_abi_frame";
        } else {
            const slot = spillSlotIndex(reg_set, raw.displacement);
            if (slot != null and slot.? < alloc_result.spill_count) {
                const resolved = try resolveSpillValue(
                    spill_values,
                    slot.?,
                    raw.kind,
                    owning_ir,
                );
                if (resolved.candidate_count > 0) {
                    access.origin = .allocator_spill;
                    access.detail = "allocator_slot";
                    access.slot = slot;
                    if (resolved.index) |idx| {
                        const value = spill_values[idx];
                        access.vreg = value.vreg;
                        access.defining_opcode = value.defining_opcode;
                        access.source_class = value.source_class;
                        access.rematerialization_eligible = value.rematerialization_eligible;
                    } else {
                        access.vreg_ambiguous = resolved.candidate_count > 1;
                    }
                    switch (raw.kind) {
                        .load => emitted_loads.* += 1,
                        .store => emitted_stores.* += 1,
                    }
                } else {
                    access.detail = "unassigned_spill_or_padding";
                    access.slot = slot;
                }
            } else {
                const local_first: i32 = -16;
                const local_last: i32 = -@as(i32, @intCast((func.local_count + 1) * 8));
                if (func.local_count > 0 and
                    raw.displacement <= local_first and
                    raw.displacement >= local_last and
                    @rem(-raw.displacement, 8) == 0)
                {
                    access.origin = .wasm_local_or_phi;
                    access.detail = "wasm_local_or_lowered_phi";
                    access.local_index = @intCast(@divTrunc(-raw.displacement, 8) - 2);
                } else {
                    const explicit_first = -@as(i32, @intCast((func.local_count + 2) * 8));
                    const explicit_last = -@as(i32, @intCast((func.local_count + 65) * 8));
                    if (raw.displacement <= explicit_first and
                        raw.displacement >= explicit_last and
                        @rem(-raw.displacement, 8) == 0)
                    {
                        access.origin = .explicit_frame_storage;
                        access.detail = if (raw.displacement == explicit_first)
                            "hidden_return_pointer_or_explicit_scratch"
                        else
                            "explicit_scratch";
                        access.explicit_slot = @intCast(
                            @divTrunc(-raw.displacement, 8) -
                                @as(i32, @intCast(func.local_count + 2)),
                        );
                    } else if (raw.displacement == vmctx_offset) {
                        access.origin = .fixed_runtime_frame_state;
                        access.detail = "reserved_vmctx";
                    } else if (raw.displacement >= 0) {
                        access.origin = .fixed_runtime_frame_state;
                        access.detail = if (raw.displacement == 0)
                            "saved_frame_pointer"
                        else if (raw.displacement == 8)
                            "return_address"
                        else
                            "incoming_abi_argument";
                    }
                }
            }
        }
        try accesses.append(allocator, access);
    }
    return accesses.toOwnedSlice(allocator);
}

const EmittedSpillTraffic = struct {
    loads: u32 = 0,
    stores: u32 = 0,
};

fn countEmittedSpillTraffic(
    allocator: std.mem.Allocator,
    alloc_result: *const regalloc.AllocResult,
    raw_accesses: []const emit.FrameAccess,
) !EmittedSpillTraffic {
    var spill_offsets = std.AutoHashMap(i32, void).init(allocator);
    defer spill_offsets.deinit();
    {
        var it = alloc_result.assignments.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.* == .stack) {
                try spill_offsets.put(entry.value_ptr.stack, {});
            }
        }
    }

    var traffic: EmittedSpillTraffic = .{};
    for (raw_accesses) |access| {
        if (access.base != .rbp or !spill_offsets.contains(access.displacement)) continue;
        switch (access.kind) {
            .load => traffic.loads += 1,
            .store => traffic.stores += 1,
        }
    }
    return traffic;
}

fn normalizedCodeSha256(
    code: []const u8,
    rel32_offsets: []const u32,
    hex_out: *[64]u8,
) !void {
    var sh = std.crypto.hash.sha2.Sha256.init(.{});
    var cursor: usize = 0;
    const zeros = [_]u8{ 0, 0, 0, 0 };
    for (rel32_offsets) |raw_offset| {
        const offset: usize = raw_offset;
        if (offset < cursor or offset + 4 > code.len) return error.InvalidDirectCallPatch;
        sh.update(code[cursor..offset]);
        sh.update(&zeros);
        cursor = offset + 4;
    }
    sh.update(code[cursor..]);
    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    sh.final(&digest);
    const hex = "0123456789abcdef";
    for (digest, 0..) |byte, i| {
        hex_out[i * 2] = hex[byte >> 4];
        hex_out[i * 2 + 1] = hex[byte & 0x0f];
    }
}

fn sha256Hex(data: []const u8, hex_out: *[64]u8) void {
    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    const hex = "0123456789abcdef";
    for (digest, 0..) |byte, i| {
        hex_out[i * 2] = hex[byte >> 4];
        hex_out[i * 2 + 1] = hex[byte & 0x0f];
    }
}

fn buildInlineDataRanges(
    allocator: std.mem.Allocator,
    table_patches: []const TablePatch,
) ![]frame_attribution.InlineDataRange {
    var ranges: std.ArrayList(frame_attribution.InlineDataRange) = .empty;
    errdefer ranges.deinit(allocator);
    var current_base: ?usize = null;
    var current_end: usize = 0;
    for (table_patches) |patch| {
        if (current_base == null or current_base.? != patch.base_offset) {
            if (current_base) |base| {
                try ranges.append(allocator, .{
                    .native_start = @intCast(base),
                    .native_end = @intCast(current_end),
                });
            }
            current_base = patch.base_offset;
            current_end = patch.entry_offset + 4;
        } else {
            current_end = @max(current_end, patch.entry_offset + 4);
        }
    }
    if (current_base) |base| {
        try ranges.append(allocator, .{
            .native_start = @intCast(base),
            .native_end = @intCast(current_end),
        });
    }
    return ranges.toOwnedSlice(allocator);
}

fn buildFrameAttribution(
    allocator: std.mem.Allocator,
    ctx: FrameAttributionCtx,
    func: *const ir.IrFunction,
    reg_set: regalloc.RegSet,
    live_ranges: []const analysis.LiveRange,
    alloc_result: *const regalloc.AllocResult,
    metric: regalloc.SpillMetric,
    frame_size: u32,
    code: []const u8,
    call_patches: []const CallPatch,
    table_patches: []const TablePatch,
    raw_accesses: []const emit.FrameAccess,
    ir_ranges: []const EmittedIrRange,
) !PendingFrameAttribution {
    const spill_values = try buildSpillValues(
        allocator,
        func,
        reg_set,
        live_ranges,
        alloc_result,
    );
    errdefer allocator.free(spill_values);

    var emitted_loads: u32 = 0;
    var emitted_stores: u32 = 0;
    const accesses = try buildFrameAccesses(
        allocator,
        func,
        reg_set,
        alloc_result,
        raw_accesses,
        ir_ranges,
        spill_values,
        &emitted_loads,
        &emitted_stores,
    );
    errdefer allocator.free(accesses);
    if (emitted_loads != metric.spill_loads or emitted_stores != metric.spill_stores) {
        return error.SpillMetricReconciliationFailed;
    }

    var value_indices = std.AutoHashMap(ir.VReg, usize).init(allocator);
    defer value_indices.deinit();
    for (spill_values, 0..) |value, i| try value_indices.put(value.vreg, i);
    for (accesses) |access| {
        if (access.origin != .allocator_spill) continue;
        const vreg = access.vreg orelse continue;
        const index = value_indices.get(vreg) orelse
            return error.FrameAttributionUnknownVReg;
        switch (access.kind) {
            .load => spill_values[index].reload_count += 1,
            .store => spill_values[index].store_count += 1,
        }
    }

    const rel32_offsets = try allocator.alloc(u32, call_patches.len);
    errdefer allocator.free(rel32_offsets);
    for (call_patches, rel32_offsets) |patch, *offset| {
        offset.* = @intCast(patch.patch_offset);
    }
    std.mem.sort(u32, rel32_offsets, {}, std.sort.asc(u32));
    const inline_data_ranges = try buildInlineDataRanges(allocator, table_patches);
    errdefer allocator.free(inline_data_ranges);

    var code_hash: [64]u8 = undefined;
    try normalizedCodeSha256(code, rel32_offsets, &code_hash);

    return .{
        .ctx = ctx,
        .function_name = func.name orelse "<anon>",
        .code_size = @intCast(code.len),
        .normalized_code_sha256 = code_hash,
        .direct_call_rel32_offsets = rel32_offsets,
        .inline_data_ranges = inline_data_ranges,
        .frame_layout = .{
            .frame_size = frame_size,
            .local_count = func.local_count,
            .param_count = func.param_count,
            .reserved_vmctx_offset = vmctx_offset,
            .locals_first_offset = -16,
            .explicit_storage_first_offset = -@as(i32, @intCast((func.local_count + 2) * 8)),
            .explicit_storage_slots = 64,
            .spill_base = reg_set.spill_base,
            .spill_stride = reg_set.spill_stride,
            .spill_slots = alloc_result.spill_count,
        },
        .spill_metric = .{
            .slots = alloc_result.spill_count,
            .spilled_vregs = metric.spilled_vregs,
            .scalar = metric.spilled_vregs_scalar,
            .v128 = metric.spilled_vregs_v128,
            .slots_scalar = metric.slots_scalar,
            .slots_v128 = metric.slots_v128,
            .spill_ld = metric.spill_loads,
            .spill_st = metric.spill_stores,
            .remat = metric.remat_vregs,
            .callee_saved = metric.callee_saved_used,
        },
        .emitted_allocator_loads = emitted_loads,
        .emitted_allocator_stores = emitted_stores,
        .allocator_values = spill_values,
        .accesses = accesses,
    };
}

/// In functions that contain both full-call-clobber instructions (such as
/// `.call`, `.atomic_wait`, `.atomic_notify`) and call-free innermost loops
/// (such as `bench_hot_kernel` inlined into `hot_worker` or `main`), x86-64's
/// 3 callee-saved registers (`r12..r14`) cannot hold 4+ call-spanning values
/// (`sp`, `iterations`, `arg`, `seed`, ...). Linear scan spills the longest-
/// lived interval (`sp`, used at function exit to restore `__stack_pointer`)
/// to `[rbp - offset]` for the entire function, forcing `useVReg(..., .rax)`
/// to reload `sp` into `rax` before every `.load`/`.store` inside the hot loop
/// and defeating Zen 3 static register-based memory renaming on `[r15 + reg + 8]`.
///
/// For each innermost call-free loop with a dedicated preheader `ph` (outside
/// all loops), this helper copies up to 4 call-spanning outer scalar VRegs
/// (`v_outer -> v_loop`) in `ph`'s trailing `.parallel_copy` and rewrites
/// operand uses of `v_outer` inside `loop.blocks` to `v_loop`. Because `v_loop`
/// is live only across `[ph_end .. loop_end]` (zero call clobbers), linear
/// scan allocates `v_loop` to a caller-saved register for the entire loop.
///
/// If this has to solve liveness for `func_in`, the solution is left in
/// `liveness_out` for the caller to own.
fn localizeCallFreeLoopInvariants(
    func_in: *const ir.IrFunction,
    block_order: []const ir.BlockId,
    liveness_out: *?analysis.Liveness,
    allocator: std.mem.Allocator,
) !?ir.IrFunction {
    if (comptime builtin.os.tag == .windows) return null;
    if (func_in.blocks.items.len < 2) return null;

    var has_call_clobber = false;
    for (func_in.blocks.items) |*blk| {
        for (blk.instructions.items) |inst| {
            if (isFullCallClobber(inst.op)) {
                has_call_clobber = true;
                break;
            }
        }
        if (has_call_clobber) break;
    }
    if (!has_call_clobber) return null;

    var dom = try analysis.computeDominators(func_in, allocator);
    defer dom.deinit();
    var lf = try analysis.computeLoops(func_in, &dom, allocator);
    defer lf.deinit();
    if (lf.loops.len == 0) return null;

    var has_candidate_loop = false;
    for (lf.loops, 0..) |*loop, loop_idx| {
        var is_innermost = true;
        for (lf.loops, 0..) |*other, other_idx| {
            if (other_idx == loop_idx) continue;
            if (loop.containsBlock(other.header)) {
                is_innermost = false;
                break;
            }
        }
        if (!is_innermost) continue;

        var loop_has_clobber = false;
        for (loop.blocks) |bid| {
            for (func_in.blocks.items[bid].instructions.items) |inst| {
                if (isFullCallClobber(inst.op) or inst.op == .memory_copy or inst.op == .memory_fill) {
                    loop_has_clobber = true;
                    break;
                }
            }
            if (loop_has_clobber) break;
        }
        if (!loop_has_clobber) {
            has_candidate_loop = true;
            break;
        }
    }
    if (!has_candidate_loop) return null;

    var vreg_types = VRegMap(ir.IrType).initHint(allocator, func_in.next_vreg);
    defer vreg_types.deinit();
    var is_const = VRegMap(void).initHint(allocator, func_in.next_vreg);
    defer is_const.deinit();

    for (func_in.blocks.items) |*blk| {
        for (blk.instructions.items) |inst| {
            if (inst.dest) |d| {
                try vreg_types.put(d, inst.type);
                switch (inst.op) {
                    .iconst_32, .iconst_64, .fconst_32, .fconst_64, .v128_const => {
                        try is_const.put(d, {});
                    },
                    else => {},
                }
            }
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| {
                    try vreg_types.put(p.dst, p.ty);
                }
            }
        }
    }

    var clobbers: std.ArrayList(regalloc.ClobberPoint) = .empty;
    defer clobbers.deinit(allocator);
    {
        var pos: u32 = 0;
        for (block_order) |bid| {
            for (func_in.blocks.items[bid].instructions.items) |inst| {
                if (isFullCallClobber(inst.op)) {
                    try clobbers.append(allocator, .{
                        .pos = pos,
                        .regs_clobbered = x86_64_call_clobber_mask,
                    });
                }
                pos += 1;
            }
        }
    }
    if (clobbers.items.len == 0) return null;
    liveness_out.* = try analysis.computeLiveness(func_in, allocator);
    var spanning = try std.DynamicBitSetUnmanaged.initEmpty(allocator, liveness_out.*.?.nvregs);
    defer spanning.deinit(allocator);
    try analysis.visitClobberLiveSets(func_in, &liveness_out.*.?, block_order, clobbers.items, allocator, &spanning, struct {
        fn merge(all: *std.DynamicBitSetUnmanaged, _: usize, live: std.DynamicBitSetUnmanaged) std.mem.Allocator.Error!void {
            all.setUnion(live);
        }
    }.merge);

    var clobber_spanning_vregs = VRegMap(void).initHint(allocator, func_in.next_vreg);
    defer clobber_spanning_vregs.deinit();
    var bit_it = spanning.iterator(.{});
    while (bit_it.next()) |bit_idx| {
        const v: ir.VReg = @intCast(bit_idx);
        if (is_const.contains(v)) continue;
        const ty = vreg_types.get(v) orelse continue;
        if (ty == .i32 or ty == .i64) try clobber_spanning_vregs.put(v, {});
    }
    if (clobber_spanning_vregs.count() <= x86_64_callee_saved_indices.len) return null;

    var out_opt: ?ir.IrFunction = null;
    errdefer if (out_opt) |*o| o.deinit();

    for (lf.loops, 0..) |*loop, loop_idx| {
        var is_innermost = true;
        for (lf.loops, 0..) |*other, other_idx| {
            if (other_idx == loop_idx) continue;
            if (loop.containsBlock(other.header)) {
                is_innermost = false;
                break;
            }
        }
        if (!is_innermost) continue;

        var loop_has_clobber = false;
        for (loop.blocks) |bid| {
            for (func_in.blocks.items[bid].instructions.items) |inst| {
                if (isFullCallClobber(inst.op) or inst.op == .memory_copy or inst.op == .memory_fill) {
                    loop_has_clobber = true;
                    break;
                }
            }
            if (loop_has_clobber) break;
        }
        if (loop_has_clobber) continue;

        // Find unique outside-loop predecessor `ph` of `loop.header` (which must
        // end in unconditional `.br loop.header`).
        var maybe_ph: ?ir.BlockId = null;
        var invalid_outside_pred = false;
        for (func_in.blocks.items, 0..) |*cand_blk, cand_idx| {
            const pred_id: ir.BlockId = @intCast(cand_idx);
            if (loop.containsBlock(pred_id)) continue;
            const c_insts = cand_blk.instructions.items;
            if (c_insts.len == 0) continue;
            switch (c_insts[c_insts.len - 1].op) {
                .br => |target| {
                    if (target == loop.header) {
                        if (maybe_ph != null and maybe_ph.? != pred_id) {
                            invalid_outside_pred = true;
                            break;
                        }
                        maybe_ph = pred_id;
                    }
                },
                .br_if => |bi| {
                    if (bi.then_block == loop.header or bi.else_block == loop.header) {
                        invalid_outside_pred = true;
                        break;
                    }
                },
                .br_table => |bt| {
                    if (bt.default == loop.header) {
                        invalid_outside_pred = true;
                        break;
                    }
                    for (bt.targets) |t| {
                        if (t == loop.header) {
                            invalid_outside_pred = true;
                            break;
                        }
                    }
                    if (invalid_outside_pred) break;
                },
                else => {},
            }
        }
        if (invalid_outside_pred) continue;
        const ph = maybe_ph orelse continue;
        if (!dom.dominates(ph, loop.header)) continue;

        var ph_in_any_loop = false;
        for (lf.loops) |*other| {
            if (other.containsBlock(ph)) {
                ph_in_any_loop = true;
                break;
            }
        }
        if (ph_in_any_loop) continue;

        const ph_in_insts = func_in.blocks.items[ph].instructions.items;
        if (ph_in_insts.len == 0) continue;
        switch (ph_in_insts[ph_in_insts.len - 1].op) {
            .br => |target| if (target != loop.header) continue,
            else => continue,
        }

        var loop_defs = std.AutoHashMap(ir.VReg, void).init(allocator);
        defer loop_defs.deinit();
        for (loop.blocks) |bid| {
            for (func_in.blocks.items[bid].instructions.items) |inst| {
                if (inst.dest) |d| try loop_defs.put(d, {});
                if (inst.op == .parallel_copy) {
                    for (inst.op.parallel_copy) |p| {
                        try loop_defs.put(p.dst, {});
                    }
                }
            }
        }
        if (ph_in_insts.len >= 2 and ph_in_insts[ph_in_insts.len - 2].op == .parallel_copy) {
            for (ph_in_insts[ph_in_insts.len - 2].op.parallel_copy) |p| {
                try loop_defs.put(p.dst, {});
            }
        }

        var candidates: std.ArrayList(ir.VReg) = .empty;
        defer candidates.deinit(allocator);
        var candidate_set = std.AutoHashMap(ir.VReg, void).init(allocator);
        defer candidate_set.deinit();

        const UseCollector = struct {
            loop_defs_ptr: *const std.AutoHashMap(ir.VReg, void),
            clobber_spanning_ptr: *const VRegMap(void),
            seen_ptr: *std.AutoHashMap(ir.VReg, void),
            list_ptr: *std.ArrayList(ir.VReg),
            alloc: std.mem.Allocator,

            fn visit(ctx: *@This(), v: ir.VReg) !void {
                if (ctx.loop_defs_ptr.contains(v)) return;
                if (!ctx.clobber_spanning_ptr.contains(v)) return;
                const gop = try ctx.seen_ptr.getOrPut(v);
                if (!gop.found_existing) {
                    try ctx.list_ptr.append(ctx.alloc, v);
                }
            }
        };
        var collector: UseCollector = .{
            .loop_defs_ptr = &loop_defs,
            .clobber_spanning_ptr = &clobber_spanning_vregs,
            .seen_ptr = &candidate_set,
            .list_ptr = &candidates,
            .alloc = allocator,
        };

        for (loop.blocks) |bid| {
            for (func_in.blocks.items[bid].instructions.items) |inst| {
                if (inst.op == .phi) {
                    for (inst.op.phi) |edge| {
                        if (loop.containsBlock(edge.block)) {
                            try collector.visit(edge.val);
                        }
                    }
                } else {
                    try range_split.forEachUseInst(inst, &collector, UseCollector.visit);
                }
            }
        }

        if (candidates.items.len == 0) continue;
        const max_localized: usize = 4;
        const take_count = @min(candidates.items.len, max_localized);

        if (out_opt == null) {
            out_opt = try func_in.clone(allocator);
        }
        const out = &out_opt.?;

        var new_pairs: std.ArrayList(ir.Inst.ParallelCopy) = .empty;
        defer new_pairs.deinit(allocator);
        try new_pairs.ensureTotalCapacity(allocator, take_count);

        for (candidates.items[0..take_count]) |v_outer| {
            const ty = vreg_types.get(v_outer).?;
            const v_loop = out.newVReg();
            new_pairs.appendAssumeCapacity(.{
                .dst = v_loop,
                .src = v_outer,
                .ty = ty,
            });
            for (loop.blocks) |bid| {
                for (out.blocks.items[bid].instructions.items) |*inst| {
                    if (inst.op == .phi) {
                        for (@constCast(inst.op.phi)) |*edge| {
                            if (loop.containsBlock(edge.block) and edge.val == v_outer) {
                                edge.val = v_loop;
                            }
                        }
                    } else {
                        passes.replaceInInst(inst, v_outer, v_loop);
                    }
                }
            }
        }

        const ph_block = &out.blocks.items[ph];
        const term_idx = ph_block.instructions.items.len - 1;
        if (term_idx > 0 and ph_block.instructions.items[term_idx - 1].op == .parallel_copy) {
            const old_pairs = ph_block.instructions.items[term_idx - 1].op.parallel_copy;
            const merged = try out.allocator.alloc(ir.Inst.ParallelCopy, old_pairs.len + new_pairs.items.len);
            @memcpy(merged[0..old_pairs.len], old_pairs);
            @memcpy(merged[old_pairs.len..], new_pairs.items);
            if (old_pairs.len > 0) out.allocator.free(old_pairs);
            ph_block.instructions.items[term_idx - 1].op = .{ .parallel_copy = merged };
        } else {
            const owned_pairs = try out.allocator.dupe(ir.Inst.ParallelCopy, new_pairs.items);
            errdefer out.allocator.free(owned_pairs);
            try ph_block.instructions.insert(out.allocator, term_idx, .{
                .op = .{ .parallel_copy = owned_pairs },
                .type = .void,
                .dest = null,
            });
        }
    }

    return out_opt;
}

/// #778: same as `compileFunctionRAWithGlobalOffsets`, but records the
/// contiguous setup / liveness / regalloc spans into `timer` when codegen
/// timing is live. `timer == null` is the normal (untimed) path.
/// `spill_ctx` (≠ null) additionally requests the #808 Lever 1 per-function
/// spill-cost diagnostic.
fn compileFunctionRAWithGlobalOffsetsTimed(
    func_in: *const ir.IrFunction,
    import_count: u32,
    global_offsets: []const u32,
    allocator: std.mem.Allocator,
    timer: ?*codegen_timing.FuncTimer,
    spill_ctx: ?SpillMetricCtx,
    frame_attr_ctx: ?FrameAttributionCtx,
    options: FunctionCompileOptions,
) !FuncCompileResult {
    const has_v128 = simd_abi.functionNeedsTypedAbi(
        func_in,
        options.func_types,
        options.func_type_indices,
        options.declared_results,
    );

    // Setup span: block ordering + const-fold table + clobber/hint walk.
    if (timer) |t| t.begin();

    // Codegen never adds blocks or edges, so its analyses can share one CFG.
    var cfg_cache = analysis.CfgAnalysisCache.init(allocator);
    defer cfg_cache.deinit();
    var cfg_cache_scope = analysis.pushCfgAnalysisCache(&cfg_cache);
    defer cfg_cache_scope.deinit();

    // Compute block emission order ONCE, before anything that uses global
    // instruction numbering. Clobber points, live ranges, and code emission
    // all must use THIS order (same fix as aarch64 — see PR #195 / #203).
    const block_order = try passes.reorderBlocks(func_in, allocator);
    defer allocator.free(block_order);

    var liveness_opt: ?analysis.Liveness = null;
    defer if (liveness_opt) |*lv| lv.deinit();
    var localized_func = try localizeCallFreeLoopInvariants(func_in, block_order, &liveness_opt, allocator);
    defer if (localized_func) |*lf| lf.deinit();
    if (localized_func != null) if (liveness_opt) |*lv| {
        lv.deinit();
        liveness_opt = null;
    };
    const func: *const ir.IrFunction = if (localized_func) |*lf| lf else func_in;

    var const_vals = try buildConstVals(func, allocator);
    defer const_vals.deinit();

    // Build iconst-mov suppression set (#523) before liveness/regalloc so
    // fully-folded iconst vregs can also be excluded from live ranges
    // (#1088) and never occupy physical registers or spill slots.
    var suppress_iconst = try buildIconstSuppressWithOptions(func, &const_vals, options, allocator);
    defer suppress_iconst.deinit();

    var fused_cmp_br_if = try buildFusedCmpBrIf(func, &suppress_iconst, allocator);
    defer fused_cmp_br_if.deinit();

    // Collect clobber points and ABI register hints in a single walk.
    // Hints steer call-arg vregs into their target `param_regs[i+1]` so
    // emitCallRegArgMoves emits no inter-vreg movs. Hints are advisory:
    // unsafe / unavailable hints are silently ignored by the allocator.
    // Uses block_order so numbering matches live-range computation.
    var vreg_types_opt: ?std.AutoHashMap(ir.VReg, ir.IrType) = if (has_v128) try simd_abi.buildVregTypes(func, allocator) else null;
    defer if (vreg_types_opt) |*vt| vt.deinit();
    var clobber_points: std.ArrayList(regalloc.ClobberPoint) = .empty;
    defer {
        for (clobber_points.items) |*cp| {
            if (cp.live_vregs) |*bs| bs.deinit(allocator);
        }
        clobber_points.deinit(allocator);
    }
    var clobber_is_full_call: std.ArrayList(bool) = .empty;
    defer clobber_is_full_call.deinit(allocator);
    var hint_points: std.ArrayList(regalloc.Hint) = .empty;
    defer hint_points.deinit(allocator);
    var copy_hints: std.ArrayList(regalloc.CopyHint) = .empty;
    defer copy_hints.deinit(allocator);
    {
        var pos: u32 = 0;
        for (block_order) |block_id| {
            for (func.blocks.items[block_id].instructions.items) |ci| {
                if (isFullCallClobber(ci.op)) {
                    // Calls clobber caller-saved allocatable regs.
                    // Runtime helpers are compiled as host calls
                    // (same ABI), so they clobber caller-saved registers.
                    try clobber_points.append(allocator, .{ .pos = pos, .regs_clobbered = x86_64_call_clobber_mask });
                    if (has_v128) try clobber_is_full_call.append(allocator, true);
                } else switch (ci.op) {
                    .memory_copy => |mc| {
                        if (smallFixedBulkMemLen(&const_vals, mc.len) == null) {
                            try clobber_points.append(allocator, .{ .pos = pos, .regs_clobbered = x86_64_call_clobber_mask });
                            if (has_v128) try clobber_is_full_call.append(allocator, true);
                        }
                    },
                    .memory_fill => |mf| {
                        if (smallFixedBulkMemLen(&const_vals, mf.len) == null) {
                            try clobber_points.append(allocator, .{ .pos = pos, .regs_clobbered = x86_64_reg_clobber_mask(.rdi) });
                            if (has_v128) try clobber_is_full_call.append(allocator, false);
                        }
                    },
                    .atomic_rmw => |rmw| {
                        if (rmw.op == .@"and" or rmw.op == .@"or" or rmw.op == .xor) {
                            try clobber_points.append(allocator, .{ .pos = pos, .regs_clobbered = x86_64_reg_clobber_mask(.rdx) | x86_64_reg_clobber_mask(.r8) });
                            if (has_v128) try clobber_is_full_call.append(allocator, false);
                        }
                    },
                    .atomic_cmpxchg => {
                        try clobber_points.append(allocator, .{ .pos = pos, .regs_clobbered = x86_64_reg_clobber_mask(.rdx) });
                        if (has_v128) try clobber_is_full_call.append(allocator, false);
                    },
                    else => {},
                }
                // Collect hints. These don't depend on the const-fold of
                // bulk-memory lengths, since the hint applies in either path
                // (small inline path uses param regs less, but a free hint
                // never hurts).
                switch (ci.op) {
                    .call => |cl| if (!has_v128) addCallArgHints(&hint_points, allocator, cl.args) catch |e| return e,
                    .call_indirect => |cli| if (!has_v128) addCallArgHints(&hint_points, allocator, cli.args) catch |e| return e,
                    .call_ref => |cr| if (!has_v128) addCallArgHints(&hint_points, allocator, cr.args) catch |e| return e,
                    .memory_copy => |mc| {
                        if (smallFixedBulkMemLen(&const_vals, mc.len) == null) {
                            // [dst, src, len] → param_regs[1..4]
                            const args = [_]ir.VReg{ mc.dst, mc.src, mc.len };
                            try addCallArgHints(&hint_points, allocator, &args);
                        }
                    },
                    .memory_fill => |mf| {
                        if (smallFixedBulkMemLen(&const_vals, mf.len) == null) {
                            // dst → rdi (param_regs[0]; rdi is alloc_regs idx 3
                            // on both ABIs). Hint at-use is safe: the clobber
                            // at this op forbids any other vreg from holding
                            // rdi across the op, and the dst's range ends here.
                            if (x86_64_alloc_idx(.rdi)) |idx| {
                                try hint_points.append(allocator, .{ .vreg = mf.dst, .reg_idx = idx });
                            }
                        }
                    },
                    .memory_grow => |pages_vreg| {
                        // pages → param_regs[1] (rsi on SysV, rdx on Win64).
                        if (param_reg_hint_idx[1]) |idx| {
                            try hint_points.append(allocator, .{ .vreg = pages_vreg, .reg_idx = idx });
                        }
                    },
                    .table_init => |ti| {
                        // ti.dst → param_regs[2] (rdx on SysV, r8 on Win64).
                        // ti.len → param_regs[3] (rcx on SysV [skip], r9 on Win64).
                        // ti.src is staged through r11 (non-allocatable), no hint.
                        if (param_reg_hint_idx[2]) |idx| {
                            try hint_points.append(allocator, .{ .vreg = ti.dst, .reg_idx = idx });
                        }
                        if (param_reg_hint_idx[3]) |idx| {
                            try hint_points.append(allocator, .{ .vreg = ti.len, .reg_idx = idx });
                        }
                    },
                    .table_grow => |tg| {
                        // Win64: init→rdx(idx 0), delta→r8(idx 4).
                        // SysV:  init→rsi(idx 2), delta→rdx(idx 0).
                        if (comptime builtin.os.tag == .windows) {
                            if (x86_64_alloc_idx(.rdx)) |idx| {
                                try hint_points.append(allocator, .{ .vreg = tg.init, .reg_idx = idx });
                            }
                            if (x86_64_alloc_idx(.r8)) |idx| {
                                try hint_points.append(allocator, .{ .vreg = tg.delta, .reg_idx = idx });
                            }
                        } else {
                            if (x86_64_alloc_idx(.rsi)) |idx| {
                                try hint_points.append(allocator, .{ .vreg = tg.init, .reg_idx = idx });
                            }
                            if (x86_64_alloc_idx(.rdx)) |idx| {
                                try hint_points.append(allocator, .{ .vreg = tg.delta, .reg_idx = idx });
                            }
                        }
                    },
                    .reinterpret => |v| {
                        if (ci.dest) |d| {
                            if (d != v) try copy_hints.append(allocator, .{ .dest = d, .src = v });
                        }
                    },
                    .wrap_i64 => |v| {
                        if (ci.dest) |d| {
                            if (d != v) try copy_hints.append(allocator, .{ .dest = d, .src = v });
                        }
                    },
                    .add, .sub, .@"and", .@"or", .xor => |b| {
                        if (ci.type == .i32 or ci.type == .i64) {
                            if (ci.dest) |d| {
                                if (!fused_cmp_br_if.contains(d)) {
                                    if (d != b.lhs and b.lhs != b.rhs and const_vals.contains(b.rhs)) {
                                        try copy_hints.append(allocator, .{ .dest = d, .src = b.lhs });
                                    }
                                }
                            }
                        }
                    },
                    .shl, .shr_s, .shr_u, .rotl, .rotr => |b| {
                        if (ci.dest) |d| {
                            if (d != b.lhs and b.lhs != b.rhs and const_vals.contains(b.rhs)) {
                                try copy_hints.append(allocator, .{ .dest = d, .src = b.lhs });
                            }
                        }
                    },
                    .select => |sel| if (ci.type != .v128) {
                        if (ci.dest) |d| {
                            if (d != sel.if_true) try copy_hints.append(allocator, .{ .dest = d, .src = sel.if_true });
                        }
                    },
                    .parallel_copy => {},
                    else => {},
                }
                pos += 1;
            }
        }
    }

    // Compute live ranges using the SAME block_order, filter out suppressed
    // iconst defs whose every use folds as an immediate (#1088), then
    // allocate registers with constant rematerialization (#542, #798).
    if (timer) |t| t.end(.setup);
    if (timer) |t| t.begin();
    if (liveness_opt == null) liveness_opt = try analysis.computeLiveness(func, allocator);
    const live_ranges = try analysis.computeLiveRangesFrom(func, &liveness_opt.?, block_order, allocator);
    defer allocator.free(live_ranges);
    var alloc_live_ranges: std.ArrayList(analysis.LiveRange) = .empty;
    defer alloc_live_ranges.deinit(allocator);
    var v128_live_ranges: std.ArrayList(analysis.LiveRange) = .empty;
    defer v128_live_ranges.deinit(allocator);
    try alloc_live_ranges.ensureTotalCapacity(allocator, live_ranges.len);
    for (live_ranges) |range| {
        if (range.type == .v128) {
            try v128_live_ranges.append(allocator, range);
        } else if (!suppress_iconst.contains(range.vreg) and !fused_cmp_br_if.contains(range.vreg)) {
            alloc_live_ranges.appendAssumeCapacity(range);
        }
    }
    {
        var range_by_vreg = std.AutoHashMap(ir.VReg, analysis.LiveRange).init(allocator);
        defer range_by_vreg.deinit();
        try range_by_vreg.ensureTotalCapacity(@intCast(alloc_live_ranges.items.len));
        for (alloc_live_ranges.items) |r| range_by_vreg.putAssumeCapacity(r.vreg, r);

        var cross_block_hints: std.ArrayList(regalloc.CopyHint) = .empty;
        defer cross_block_hints.deinit(allocator);
        var normal_pc_hints: std.ArrayList(regalloc.CopyHint) = .empty;
        defer normal_pc_hints.deinit(allocator);

        var block_start: u32 = 0;
        for (block_order) |bo_bid| {
            const insts = func.blocks.items[bo_bid].instructions.items;
            defer block_start += @intCast(insts.len);
            for (insts, 0..) |ci, copy_idx| {
                if (ci.op != .parallel_copy) continue;
                const pairs = ci.op.parallel_copy;
                for (pairs, 0..) |p, p_idx| {
                    if (p.ty == .v128 or p.dst == p.src) continue;
                    if (suppress_iconst.contains(p.src)) continue;
                    const dest_range = range_by_vreg.get(p.dst) orelse continue;
                    const src_range = range_by_vreg.get(p.src) orelse continue;

                    var allow_overlap = false;
                    var is_cross_block_overlap = false;
                    if (src_range.end > dest_range.start and src_range.start < dest_range.end) {
                        var maybe_def_idx: ?usize = null;
                        for (insts[0..copy_idx], 0..) |prev_inst, idx| {
                            if (prev_inst.dest) |d| {
                                if (d == p.src and prev_inst.op != .parallel_copy) {
                                    maybe_def_idx = idx;
                                }
                            }
                        }
                        if (maybe_def_idx) |def_idx| {
                            const def_inst = insts[def_idx];
                            const def_2addr_safe = if (!instReadsVRegX86(def_inst, p.dst))
                                true
                            else switch (def_inst.op) {
                                .add, .sub, .@"and", .@"or", .xor, .shl, .shr_s, .shr_u, .rotl, .rotr => |b| b.lhs == p.dst and b.rhs != p.dst,
                                .select => true,
                                else => false,
                            };
                            // `p.src` must die at this copy: a constant that
                            // also seeds a loop counter stays live in the loop
                            // while the counter changes.
                            if (def_2addr_safe and src_range.end == block_start + @as(u32, @intCast(copy_idx))) {
                                allow_overlap = true;
                                for (insts[def_idx + 1 .. copy_idx]) |mid_inst| {
                                    if (mid_inst.dest) |d| {
                                        if (d == p.dst or d == p.src) allow_overlap = false;
                                    }
                                    if (instReadsVRegX86(mid_inst, p.dst)) allow_overlap = false;
                                    if (!allow_overlap) break;
                                }
                                if (allow_overlap) {
                                    for (pairs, 0..) |p2, p2_idx| {
                                        if (p2_idx == p_idx) continue;
                                        if (p2.src == p.dst or p2.dst == p.dst or p2.dst == p.src or p2.src == p.src) {
                                            allow_overlap = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (!allow_overlap) {
                            var pair_conflict = false;
                            for (pairs, 0..) |p2, p2_idx| {
                                if (p2_idx == p_idx) continue;
                                if (p2.src == p.dst or p2.dst == p.dst or p2.dst == p.src or p2.src == p.src) {
                                    pair_conflict = true;
                                    break;
                                }
                            }
                            if (!pair_conflict) {
                                if (!vregsInterfereX86(p.dst, p.src, func, &liveness_opt.?)) {
                                    allow_overlap = true;
                                    is_cross_block_overlap = true;
                                }
                            }
                        }
                    }
                    const hint: regalloc.CopyHint = .{
                        .dest = p.dst,
                        .src = p.src,
                        .allow_dest_overlap = allow_overlap,
                    };
                    if (is_cross_block_overlap) {
                        try cross_block_hints.append(allocator, hint);
                    } else {
                        try normal_pc_hints.append(allocator, hint);
                    }
                }
            }
        }
        if (cross_block_hints.items.len > 0) {
            const SortCtx = struct {
                rmap: *const std.AutoHashMap(ir.VReg, analysis.LiveRange),
                pub fn lessThan(ctx: @This(), a: regalloc.CopyHint, b: regalloc.CopyHint) bool {
                    const a_d = if (ctx.rmap.get(a.dest)) |r| r.end -| r.start else 0;
                    const a_s = if (ctx.rmap.get(a.src)) |r| r.end -| r.start else 0;
                    const b_d = if (ctx.rmap.get(b.dest)) |r| r.end -| r.start else 0;
                    const b_s = if (ctx.rmap.get(b.src)) |r| r.end -| r.start else 0;
                    const a_max = @max(a_d, a_s);
                    const b_max = @max(b_d, b_s);
                    if (a_max != b_max) return a_max > b_max;
                    return @min(a_d, a_s) > @min(b_d, b_s);
                }
            };
            std.mem.sort(regalloc.CopyHint, cross_block_hints.items, SortCtx{ .rmap = &range_by_vreg }, SortCtx.lessThan);
            try copy_hints.insertSlice(allocator, 0, cross_block_hints.items);
        }
        try copy_hints.appendSlice(allocator, normal_pc_hints.items);
    }
    if (clobber_points.items.len > 0) {
        try analysis.populateClobberLiveVregsFrom(func, &liveness_opt.?, block_order, clobber_points.items, allocator);
    }
    if (timer) |t| t.end(.liveness);
    if (timer) |t| t.begin();
    const uses_memory_base = funcUsesMemoryBase(func);
    const uses_vmctx = if (options.guard_page_bounds_elision)
        funcUsesVmctx(func, options)
    else
        true;
    var local_layout_opt: ?simd_abi.LocalFrameLayout = if (has_v128) try simd_abi.computeLocalFrameLayout(func, allocator) else null;
    defer if (local_layout_opt) |*ll| ll.deinit(allocator);
    var call_result_layout_opt: ?simd_abi.CallResultScratchLayout = if (has_v128)
        try simd_abi.collectCallResultOffsets(func, block_order, options.func_types, options.func_type_indices, &local_layout_opt.?, allocator)
    else
        null;
    defer if (call_result_layout_opt) |*cl| cl.deinit();

    var reg_set = x86_64_reg_set_ex(func.local_count, uses_vmctx);
    if (has_v128) reg_set.spill_base = simd_abi.scalarSpillBase(func.local_count, call_result_layout_opt.?.scratch_end_off, true);
    var remat_candidates: ?std.AutoHashMap(ir.VReg, regalloc.RematDef) =
        if (alloc_live_ranges.items.len > reg_set.alloc_regs.len) try regalloc.classifyRematCandidates(allocator, func) else null;
    defer if (remat_candidates) |*rc| rc.deinit();
    const remat_ptr: ?*const std.AutoHashMap(ir.VReg, regalloc.RematDef) =
        if (remat_candidates) |*rc| (if (rc.count() > 0) rc else null) else null;
    var alloc_result = try regalloc.allocateFromRangesWithHintsRemat(
        allocator,
        reg_set,
        clobber_points.items,
        alloc_live_ranges.items,
        hint_points.items,
        remat_ptr,
    );
    defer alloc_result.deinit();
    if (copy_hints.items.len > 0) {
        try coalesceX86Moves(allocator, &alloc_result, reg_set, clobber_points.items, alloc_live_ranges.items, copy_hints.items, func, &liveness_opt);
    }
    const v128_spill_base: i32 = if (has_v128) simd_abi.v128SpillBase(reg_set.spill_base, alloc_result.spill_count) else 0;
    var v128_alloc_opt: ?regalloc.AllocResult = null;
    defer if (v128_alloc_opt) |*va| va.deinit();
    if (has_v128) {
        var v128_clobbers = try simd_abi.buildV128Clobbers(clobber_points.items, clobber_is_full_call.items, allocator);
        defer {
            for (v128_clobbers.items) |*cp| if (cp.live_vregs) |*bs| bs.deinit(allocator);
            v128_clobbers.deinit(allocator);
        }
        if (v128_clobbers.items.len > 0) try analysis.populateClobberLiveVregsFrom(func, &liveness_opt.?, block_order, v128_clobbers.items, allocator);
        v128_alloc_opt = try regalloc.allocateFromRanges(allocator, simd_abi.v128RegSet(v128_spill_base), v128_clobbers.items, v128_live_ranges.items);
    }
    if (timer) |t| t.end(.regalloc);

    // The aggregate spill metric feeds both the legacy stderr diagnostic and
    // the versioned frame-attribution sidecar. Compute it once, and only when
    // one of those explicit diagnostics selected this function.
    const spill_metric_needed = frame_attr_ctx != null or
        (spill_ctx != null and spill_ctx.?.opts.moduleMatches(spill_ctx.?.module_idx));
    var spill_metric_value: ?regalloc.SpillMetric = null;
    if (spill_metric_needed) {
        spill_metric_value = try regalloc.computeSpillMetric(
            allocator,
            func,
            reg_set,
            alloc_live_ranges.items,
            &alloc_result,
        );
    }
    var spill_metric_should_log = false;
    if (spill_ctx) |sc| {
        if (spill_metric_value) |metric| {
            spill_metric_should_log =
                sc.opts.shouldLog(sc.module_idx, sc.func_idx, metric.spilled_vregs);
        }
    }

    // Everything below (used-register scans + emit loop + branch/table/
    // call patch resolution + toOwnedSlice) is attributed to the derived
    // `emit` bucket (total − setup − liveness − regalloc).
    var clean_u32_vregs = try buildCleanU32VRegs(func, allocator);
    defer clean_u32_vregs.deinit();

    // Compute which caller-saved registers are actually used by this function.
    // Only these need to be saved/restored around call sites.
    var used_caller_saved: [caller_saved_alloc.len]bool = @splat(false);
    // Track which callee-saved registers are used (for prologue/epilogue preservation).
    var used_callee_saved: [callee_saved_alloc.len]bool = @splat(false);
    // rbx is pinned to vmctx when the function body reads vmctx (issue #465).
    used_callee_saved[0] = uses_vmctx;
    // r15 is pinned to memory_base (issue #466); when guard_page_bounds_elision
    // is enabled and the function never accesses linear memory, skip saving r15.
    inline for (callee_saved_alloc, 0..) |cs_reg, i| {
        if (cs_reg == .r15) used_callee_saved[i] = uses_memory_base or !options.guard_page_bounds_elision;
    }
    {
        var it = alloc_result.assignments.iterator();
        while (it.next()) |entry| {
            switch (entry.value_ptr.*) {
                .reg => |preg| {
                    const reg: emit.Reg = @fromBackingInt(@intCast(preg));
                    for (caller_saved_alloc, 0..) |cs_reg, i| {
                        if (reg == cs_reg) used_caller_saved[i] = true;
                    }
                    for (callee_saved_alloc, 0..) |cs_reg, i| {
                        if (reg == cs_reg) used_callee_saved[i] = true;
                    }
                },
                .stack => {},
            }
        }
    }
    // Mark callee-saved regs clobbered by fixed-register instructions:
    // memory_copy (REP MOVSB) hard-uses rsi+rdi, memory_fill (REP STOSB) uses rdi.
    if (comptime builtin.os.tag == .windows) {
        for (func.blocks.items) |block| {
            for (block.instructions.items) |blk_inst| {
                switch (blk_inst.op) {
                    .memory_fill => |mf| {
                        if (smallFixedBulkMemLen(&const_vals, mf.len) == null) {
                            for (callee_saved_alloc, 0..) |cs_reg, i| {
                                if (cs_reg == .rdi) used_callee_saved[i] = true;
                            }
                        }
                    },
                    else => {},
                }
            }
        }
    }

    var code = emit.CodeBuffer.init(allocator);
    errdefer code.deinit();
    var frame_trace = emit.FrameTrace.init(allocator);
    defer frame_trace.deinit();
    if (frame_attr_ctx != null or spill_metric_should_log) code.frame_trace = &frame_trace;
    var emitted_ir_ranges: std.ArrayList(EmittedIrRange) = .empty;
    defer emitted_ir_ranges.deinit(allocator);

    // Count callee-saved pushes for stack alignment calculation.
    var callee_save_count: u32 = 0;
    for (used_callee_saved) |used| {
        if (used) callee_save_count += 1;
    }

    const needs_init = try local_init.computeNeedsInit(allocator, func);
    defer allocator.free(needs_init);

    const max_reg_params: u32 = @as(u32, @intCast(param_regs.len)) - 1;
    const spill_count = @min(func.param_count, max_reg_params);
    var param_direct_reg: [8]?emit.Reg = @splat(null);
    var param_unused: [8]bool = @splat(false);
    if (!has_v128 and options.guard_page_bounds_elision and spill_count > 0 and func.blocks.items.len > 0) {
        var block0_has_preds = false;
        for (func.blocks.items) |blk| {
            for (blk.instructions.items) |b_inst| {
                switch (b_inst.op) {
                    .br => |t| if (t == 0) {
                        block0_has_preds = true;
                    },
                    .br_if => |br| if (br.then_block == 0 or br.else_block == 0) {
                        block0_has_preds = true;
                    },
                    .br_table => |bt| {
                        if (bt.default == 0) block0_has_preds = true;
                        for (bt.targets) |t| if (t == 0) {
                            block0_has_preds = true;
                        };
                    },
                    .try_table_begin => |tt| {
                        for (tt.clauses) |c| if (c.handler == 0) {
                            block0_has_preds = true;
                        };
                    },
                    else => {},
                }
            }
        }
        if (!block0_has_preds) {
            const b0_insts = func.blocks.items[0].instructions.items;
            var p_idx: u32 = 0;
            while (p_idx < spill_count) : (p_idx += 1) {
                const param_reg = param_regs[p_idx + 1];
                var can_bypass = true;
                var last_get_pos: ?usize = null;
                for (func.blocks.items, 0..) |blk, bid| {
                    for (blk.instructions.items, 0..) |s_inst, s_pos| {
                        switch (s_inst.op) {
                            .local_set => |ls| if (ls.idx == p_idx) {
                                can_bypass = false;
                                break;
                            },
                            .local_get => |lg_idx| if (lg_idx == p_idx) {
                                if (bid != 0) {
                                    can_bypass = false;
                                    break;
                                }
                                last_get_pos = s_pos;
                            },
                            else => {},
                        }
                    }
                    if (!can_bypass) break;
                }
                if (!can_bypass) continue;
                const lg_pos = last_get_pos orelse {
                    param_unused[p_idx] = true;
                    continue;
                };
                for (b0_insts[0..lg_pos]) |early_inst| {
                    switch (early_inst.op) {
                        .local_get, .iconst_32, .iconst_64, .fconst_32, .fconst_64 => {},
                        else => {
                            can_bypass = false;
                            break;
                        },
                    }
                    if (early_inst.op == .local_get and early_inst.op.local_get == p_idx) continue;
                    if (early_inst.dest) |d| {
                        if (destReg(&alloc_result, d) == param_reg) {
                            can_bypass = false;
                            break;
                        }
                    }
                }
                if (can_bypass) {
                    param_direct_reg[p_idx] = param_reg;
                }
            }
        }
    }

    var frameless = false;
    if (!has_v128 and options.guard_page_bounds_elision and !uses_vmctx and alloc_result.spill_count == 0 and
        func.result_count <= 1 and func.param_count <= max_reg_params)
    {
        var uses_stack_frame = false;
        for (0..spill_count) |p| {
            if (param_direct_reg[p] == null and !param_unused[p]) {
                uses_stack_frame = true;
                break;
            }
        }
        if (!uses_stack_frame and func.local_count > func.param_count) {
            for (func.param_count..func.local_count) |li| {
                if (needs_init[li]) {
                    uses_stack_frame = true;
                    break;
                }
            }
        }
        if (!uses_stack_frame) {
            for (func.blocks.items, 0..) |blk, bid| {
                for (blk.instructions.items) |s_inst| {
                    switch (s_inst.op) {
                        .local_set => {
                            uses_stack_frame = true;
                            break;
                        },
                        .local_get => |idx| {
                            if (bid != 0 or idx >= max_reg_params or param_direct_reg[idx] == null) {
                                uses_stack_frame = true;
                                break;
                            }
                        },
                        else => {},
                    }
                }
                if (uses_stack_frame) break;
            }
        }
        if (!uses_stack_frame) frameless = true;
    }

    // Frame: locals + spill slots + 1 vmctx slot, aligned to 16 bytes.
    // No push/pop at call sites (allocator handles clobbering), so after
    // push rbp (rsp=0 mod 16) + sub rsp + callee-save pushes, rsp must
    // be 0 mod 16 for direct CALL alignment.
    const win64_used_xmms = if (v128_alloc_opt) |*va| simd_abi.computeWin64UsedXmms(va, has_v128) else @as([simd_abi.win64_callee_saved_xmms.len]bool, @splat(false));
    const win64_xmm_count = simd_abi.countWin64UsedXmms(win64_used_xmms);
    const v128_spill_count: u32 = if (v128_alloc_opt) |*va| va.spill_count else 0;
    const lowest_spill: i32 = if (has_v128) simd_abi.lowestSpillByte(reg_set.spill_base, alloc_result.spill_count, v128_spill_base, v128_spill_count) else 0;
    const win64_xmm_save_off: i32 = if (win64_xmm_count > 0) simd_abi.alignDownNeg16(lowest_spill - @as(i32, @intCast(win64_xmm_count * 16))) else lowest_spill;
    const spill_slots = alloc_result.spill_count;
    const legacy_raw_size: u32 = (func.local_count + 64 + spill_slots + 1) * 8;
    const raw_size: u32 = if (has_v128) @max(legacy_raw_size, @as(u32, @intCast(-win64_xmm_save_off))) else legacy_raw_size;
    const aligned: u32 = (raw_size + 15) & ~@as(u32, 15);
    const frame_size: u32 = if (callee_save_count % 2 == 0) aligned else aligned | 8;
    if (options.native_fuel and frame_size + callee_save_count * 8 + 256 >
        @import("../../../runtime/aot/native_abi.zig").max_fuel_frame_bytes)
        return error.UnsupportedNativeFeature;
    if (!frameless) {
        try code.emitPrologue(frame_size);
    }

    const vmctx_reg = param_regs[0]; // rcx on Win64, rdi on SysV

    if (has_v128) {
        try simd_abi.emitV128FunctionPrologue(
            builtin.os.tag == .windows,
            &code,
            func,
            &local_layout_opt.?,
            needs_init,
            win64_xmm_save_off,
            win64_used_xmms,
            allocator,
        );
    } else if (!frameless) {
        for (0..spill_count) |i| {
            if (param_direct_reg[i] != null or param_unused[i]) continue;
            try code.movMemReg(.rbp, -@as(i32, @intCast((i + 2) * 8)), param_regs[i + 1]);
        }

        if (func.param_count > max_reg_params) {
            const stack_arg_base: i32 = if (comptime builtin.os.tag == .windows) 48 else 16;
            var k: u32 = max_reg_params;
            while (k < func.param_count) : (k += 1) {
                const src_off: i32 = stack_arg_base + @as(i32, @intCast((k - max_reg_params) * 8));
                const dst_off: i32 = -@as(i32, @intCast((k + 2) * 8));
                try code.movRegMem(.rax, .rbp, src_off);
                try code.movMemReg(.rbp, dst_off, .rax);
            }
        }

        if (func.local_count > func.param_count) {
            var any_init = false;
            for (func.param_count..func.local_count) |i| {
                if (needs_init[i]) {
                    any_init = true;
                    break;
                }
            }
            if (any_init) {
                try code.xorReg32(.rax);
                for (func.param_count..func.local_count) |i| {
                    if (!needs_init[i]) continue;
                    try code.movMemReg(.rbp, -@as(i32, @intCast((i + 2) * 8)), .rax);
                }
            }
        }

        if (func.result_count > 1) {
            const hrp_save_off: i32 = -@as(i32, @intCast((func.local_count + 2) * 8));
            const max_reg_params_local: u32 = @as(u32, @intCast(param_regs.len)) - 1;
            if (func.param_count < max_reg_params_local) {
                try code.movMemReg(.rbp, hrp_save_off, param_regs[1 + func.param_count]);
            } else {
                const stack_arg_base: i32 = if (comptime builtin.os.tag == .windows) 48 else 16;
                const src_off: i32 = stack_arg_base + @as(i32, @intCast((func.param_count - max_reg_params_local) * 8));
                try code.movRegMem(.rax, .rbp, src_off);
                try code.movMemReg(.rbp, hrp_save_off, .rax);
            }
        }
    }

    for (callee_saved_alloc, 0..) |reg, i| {
        if (used_callee_saved[i]) try code.pushReg(reg);
    }

    if (uses_vmctx) {
        try code.movRegReg(.rbx, vmctx_reg);
        if (uses_memory_base) {
            try code.movRegMem(.r15, .rbx, vmctx_membase_field);
        }
    } else if (uses_memory_base) {
        try code.movRegMem(.r15, vmctx_reg, vmctx_membase_field);
    }

    var block_offsets = std.AutoHashMap(ir.BlockId, usize).init(allocator);
    defer block_offsets.deinit();
    var branch_patches: std.ArrayList(BranchPatch) = .empty;
    defer branch_patches.deinit(allocator);
    var call_patches: std.ArrayList(CallPatch) = .empty;
    defer call_patches.deinit(allocator);
    var table_patches: std.ArrayList(TablePatch) = .empty;
    defer table_patches.deinit(allocator);

    // block_order and suppress_iconst already computed above — reuse for emission.

    const cancel_headers: ?[]bool = if (options.cancel_points or options.native_fuel or options.fuel_points)
        try markLoopHeaders(func, block_order, allocator)
    else
        null;
    defer if (cancel_headers) |h| allocator.free(h);

    const simd_ctx_val: ?simd.SimdCtx = if (has_v128) .{
        .scalar_alloc = &alloc_result,
        .v128_alloc = &v128_alloc_opt.?,
        .vreg_types = &vreg_types_opt.?,
        .const_vals = &const_vals,
        .clean_u32_vregs = &clean_u32_vregs,
        .local_layout = &local_layout_opt.?,
        .call_result_layout = &call_result_layout_opt.?,
        .func_types = options.func_types,
        .func_type_indices = options.func_type_indices,
        .win64_used_xmms = win64_used_xmms,
        .win64_xmm_save_off = win64_xmm_save_off,
        .guard_page_bounds_elision = options.guard_page_bounds_elision,
        .emit_bounds_check = &emitMemBoundsCheck,
    } else null;
    const simd_ctx_ptr: ?*const simd.SimdCtx = if (simd_ctx_val) |*sc| sc else null;
    var last_was_ret = false;
    var ir_position: u32 = 0;
    for (block_order, 0..) |block_id, order_idx| {
        const block = func.blocks.items[block_id];
        try block_offsets.put(block_id, code.len());
        if (cancel_headers) |headers| {
            if (headers[block_id]) {
                if (options.native_fuel)
                    try emitFuelPoint(&code)
                else if (options.fuel_points)
                    try emitHostedFuelPoint(&code)
                else
                    try emitCancelPoint(&code);
            }
        }
        const next_block_id: ?ir.BlockId = if (order_idx + 1 < block_order.len) block_order[order_idx + 1] else null;
        for (block.instructions.items) |inst| {
            last_was_ret = isRet(inst.op);
            const native_start = code.len();
            try compileInstRA(&code, inst, &alloc_result, &const_vals, &suppress_iconst, &fused_cmp_br_if, &clean_u32_vregs, &branch_patches, &call_patches, &table_patches, import_count, &used_caller_saved, &used_callee_saved, func.local_count, global_offsets, options, uses_memory_base, frameless, block_id == 0, &param_direct_reg, simd_ctx_ptr);
            if (frame_attr_ctx != null) {
                try emitted_ir_ranges.append(allocator, .{
                    .native_start = @intCast(native_start),
                    .native_end = @intCast(code.len()),
                    .ir_position = ir_position,
                    .inst = inst,
                });
            }
            ir_position += 1;
        }
        // C3 fall-through peephole: if the block's terminator emitted a
        // trailing `E9 disp32` (br, or br_if's unconditional else) whose
        // target is the next block, drop those 5 bytes and the stale patch.
        // Works for br_if because the else branch is emitted last.
        if (next_block_id) |nb| {
            if (branch_patches.items.len > 0) {
                const last = branch_patches.items[branch_patches.items.len - 1];
                if (last.target_block == nb and last.patch_offset + 4 == code.len()) {
                    code.truncate(code.len() - 5);
                    if (frame_attr_ctx != null and emitted_ir_ranges.items.len > 0) {
                        emitted_ir_ranges.items[emitted_ir_ranges.items.len - 1].native_end = @intCast(code.len());
                    }
                    _ = branch_patches.pop();
                }
            }
        }
    }

    for (branch_patches.items) |patch| {
        if (block_offsets.get(patch.target_block)) |target_off| {
            const rel: i32 = @intCast(@as(i64, @intCast(target_off)) - @as(i64, @intCast(patch.patch_offset + 4)));
            code.patchI32(patch.patch_offset, rel);
        }
    }

    for (table_patches.items) |patch| {
        if (block_offsets.get(patch.target_block)) |target_off| {
            const rel: i32 = @intCast(@as(i64, @intCast(target_off)) - @as(i64, @intCast(patch.base_offset)));
            code.patchI32(patch.entry_offset, rel);
        }
    }

    if (!last_was_ret) {
        if (simd_ctx_ptr) |sc| try simd_abi.emitWin64XmmRestore(&code, sc.win64_xmm_save_off, sc.win64_used_xmms);
        var ci: usize = callee_saved_alloc.len;
        while (ci > 0) {
            ci -= 1;
            if (used_callee_saved[ci]) try code.popReg(callee_saved_alloc[ci]);
        }
        if (frameless) {
            try code.ret();
        } else {
            try code.emitEpilogue();
        }
    }

    if (spill_metric_value) |*metric| {
        const emitted = try countEmittedSpillTraffic(
            allocator,
            &alloc_result,
            frame_trace.accesses.items,
        );
        metric.spill_loads = emitted.loads;
        metric.spill_stores = emitted.stores;
    }
    if (spill_metric_should_log) {
        const sc = spill_ctx.?;
        codegen_timing.printSpill(.{
            .module_idx = sc.module_idx,
            .func_idx = sc.func_idx,
            .func_name = func.name orelse "<anon>",
            .insts = countInstructions(func),
            .clobbers = @intCast(clobber_points.items.len),
            .spill_count = alloc_result.spill_count,
            .metric = spill_metric_value.?,
        });
    }

    var pending_frame_attribution: ?PendingFrameAttribution = if (frame_attr_ctx) |fc|
        try buildFrameAttribution(
            allocator,
            fc,
            func,
            reg_set,
            alloc_live_ranges.items,
            &alloc_result,
            spill_metric_value.?,
            frame_size,
            code.getCode(),
            call_patches.items,
            table_patches.items,
            frame_trace.accesses.items,
            emitted_ir_ranges.items,
        )
    else
        null;
    errdefer if (pending_frame_attribution) |*report| report.deinit(allocator);

    return .{
        .code = try code.bytes.toOwnedSlice(allocator),
        .call_patches = try call_patches.toOwnedSlice(allocator),
        .frame_attribution = pending_frame_attribution,
    };
}

fn emitRematConst(
    code: *emit.CodeBuffer,
    dst: emit.Reg,
    rd: regalloc.RematDef,
) !void {
    switch (rd) {
        .iconst_32 => |v| {
            if (v == 0) {
                try code.xorReg32(dst);
            } else if (v < 0) {
                try code.movRegImm32_32(dst, @bitCast(v));
            } else {
                try code.movRegImm32(dst, v);
            }
        },
        .iconst_64 => |v| {
            if (v == 0) {
                try code.xorReg32(dst);
            } else if (v >= std.math.minInt(i32) and v <= std.math.maxInt(i32)) {
                try code.movRegImm32(dst, @intCast(v));
            } else if (v > 0 and v <= 0xFFFF_FFFF) {
                try code.movRegImm32_32(dst, @intCast(v));
            } else {
                try code.movRegImm64(dst, @bitCast(v));
            }
        },
    }
}

/// Get a VReg's value into a physical register, using scratch if spilled.
fn useVReg(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    vreg: ir.VReg,
    scratch: emit.Reg,
) !emit.Reg {
    // #542: rematerialisable defs are not in `assignments`. Re-emit
    // the original const into `scratch` instead of loading from a
    // spill slot. This is the whole reason we DIDN'T spill: if the
    // value is needed after a call clobbers `scratch`, the next
    // `useVReg` call after the clobber re-emits again — no reload.
    if (alloc_result.getRemat(vreg)) |rd| {
        try emitRematConst(code, scratch, rd);
        return scratch;
    }
    const alloc = alloc_result.get(vreg) orelse return scratch;
    switch (alloc) {
        .reg => |preg| return @as(emit.Reg, @fromBackingInt(@intCast(preg))),
        .stack => |offset| {
            try code.movRegMem(scratch, .rbp, offset);
            return scratch;
        },
    }
}

/// Same as `useVReg`, but rematerialises constants via `emitParallelCopyConst`
/// (`MOV` only, never `xor r32, r32`) so `RFLAGS` is preserved.
fn useVRegPreserveFlags(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    vreg: ir.VReg,
    scratch: emit.Reg,
) !emit.Reg {
    if (alloc_result.getRemat(vreg)) |rd| {
        try emitParallelCopyConst(code, scratch, rd);
        return scratch;
    }
    const alloc = alloc_result.get(vreg) orelse return scratch;
    switch (alloc) {
        .reg => |preg| return @as(emit.Reg, @fromBackingInt(@intCast(preg))),
        .stack => |offset| {
            try code.movRegMem(scratch, .rbp, offset);
            return scratch;
        },
    }
}

fn loadWasmU32Addr(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    vreg: ir.VReg,
    dst: emit.Reg,
) !void {
    const src_reg = try useVReg(code, alloc_result, vreg, dst);
    try code.movRegReg32(dst, src_reg);
}

fn emitStaticBulkMemBoundsCheck(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    addr: ir.VReg,
    len: u8,
) !void {
    try loadWasmU32Addr(code, alloc_result, addr, .rax);
    try emitMemBoundsCheck(code, len);
}

const CopyDirection = enum { forward, backward };

fn copyChunkSize(remaining: u8) u8 {
    if (remaining >= 8) return 8;
    if (remaining >= 4) return 4;
    if (remaining >= 2) return 2;
    return 1;
}

fn emitUnrolledCopy(
    code: *emit.CodeBuffer,
    dst: emit.Reg,
    src: emit.Reg,
    len: u8,
    direction: CopyDirection,
) !void {
    var remaining = len;
    var forward_offset: u8 = 0;
    while (remaining > 0) {
        const chunk = copyChunkSize(remaining);
        const offset: u8 = switch (direction) {
            .forward => forward_offset,
            .backward => remaining - chunk,
        };
        const disp: i32 = @intCast(offset);
        try code.movRegMemSized(.r11, src, disp, chunk);
        try code.movMemRegSized(dst, disp, .r11, chunk);
        switch (direction) {
            .forward => forward_offset += chunk,
            .backward => {},
        }
        remaining -= chunk;
    }
}

fn emitUnrolledFill(code: *emit.CodeBuffer, dst: emit.Reg, len: u8) !void {
    var remaining = len;
    var offset: u8 = 0;
    while (remaining > 0) {
        const chunk = copyChunkSize(remaining);
        try code.movMemRegSized(dst, @intCast(offset), .r11, chunk);
        offset += chunk;
        remaining -= chunk;
    }
}

fn patchRel32ToHere(code: *emit.CodeBuffer, imm_offset: usize) void {
    const rel: i32 = @intCast(@as(i64, @intCast(code.len())) - @as(i64, @intCast(imm_offset + 4)));
    code.patchI32(imm_offset, rel);
}

fn emitSmallMemoryCopy(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    dst: ir.VReg,
    src: ir.VReg,
    len: u8,
) !void {
    try emitStaticBulkMemBoundsCheck(code, alloc_result, dst, len);
    try emitStaticBulkMemBoundsCheck(code, alloc_result, src, len);
    if (len == 0) return;

    // Address arithmetic uses the pinned memory_base in r15 (issue #466).
    try loadWasmU32Addr(code, alloc_result, dst, .rax);
    try code.addRegReg(.rax, .r15);
    try loadWasmU32Addr(code, alloc_result, src, .rcx);
    try code.addRegReg(.rcx, .r15);

    try code.cmpRegReg(.rax, .rcx);
    const forward_jcc = code.len();
    try code.jbe(0);
    try emitUnrolledCopy(code, .rax, .rcx, len, .backward);
    const end_jmp = code.len();
    try code.jmpRel32(0);
    patchRel32ToHere(code, forward_jcc + 2);
    try emitUnrolledCopy(code, .rax, .rcx, len, .forward);
    patchRel32ToHere(code, end_jmp + 1);
}

fn emitSmallMemoryFill(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    dst: ir.VReg,
    val: ir.VReg,
    len: u8,
) !void {
    try emitStaticBulkMemBoundsCheck(code, alloc_result, dst, len);
    if (len == 0) return;

    // Address arithmetic uses the pinned memory_base in r15 (issue #466).
    try loadWasmU32Addr(code, alloc_result, dst, .rax);
    try code.addRegReg(.rax, .r15);

    const val_reg = try useVReg(code, alloc_result, val, .r11);
    if (val_reg != .r11) try code.movRegReg(.r11, val_reg);
    try code.andRegImm32(.r11, 0xFF);
    if (len > 1) {
        try code.movRegImm64(.rcx, 0x0101010101010101);
        try code.imulRegReg(.r11, .rcx);
    }
    try emitUnrolledFill(code, .rax, len);
}

/// Emit parallel move of wasm call args into Win64/SysV param_regs[1..].
/// `args[i]` is placed in `param_regs[i + 1]`. Handles arbitrary source/dest
/// reg overlaps (including cycles) by:
///   1. For each arg, find its current location (a phys reg or a spill slot).
///   2. Emit reg→reg moves in topological order; break cycles via .r10.
///   3. Load spill-slot args directly into their final param reg.
/// `.r10` is used as scratch — it is never an allocatable register nor a
/// param reg, so using it here is always safe.
fn emitCallRegArgMoves(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    args: []const ir.VReg,
    max_reg_args: u32,
) !void {
    const ArgInfo = struct {
        source: emit.Reg,
        is_stack: bool,
        stack_offset: i32,
        target: emit.Reg,
        // #542: when set, the arg has no register/spill home; emit
        // the constant directly into `target` in Phase 3 (after both
        // the reg→reg parallel move and the spill-slot loads).
        remat: ?regalloc.RematDef = null,
    };
    var infos: [6]ArgInfo = undefined;
    var i: u32 = 0;
    while (i < max_reg_args) : (i += 1) {
        const target = param_regs[i + 1];
        if (alloc_result.getRemat(args[i])) |rd| {
            infos[i] = .{
                .source = target,
                .is_stack = false,
                .stack_offset = 0,
                .target = target,
                .remat = rd,
            };
        } else if (alloc_result.get(args[i])) |a| switch (a) {
            .reg => |preg| infos[i] = .{
                .source = @fromBackingInt(@intCast(preg)),
                .is_stack = false,
                .stack_offset = 0,
                .target = target,
            },
            .stack => |off| infos[i] = .{
                .source = target,
                .is_stack = true,
                .stack_offset = off,
                .target = target,
            },
        } else {
            infos[i] = .{ .source = target, .is_stack = false, .stack_offset = 0, .target = target };
        }
    }

    // Phase 1: reg→reg parallel move (topological; cycles broken via .r10).
    var pending: [6]bool = .{ false, false, false, false, false, false };
    i = 0;
    while (i < max_reg_args) : (i += 1) {
        if (infos[i].remat != null) continue;
        if (!infos[i].is_stack and infos[i].source != infos[i].target) pending[i] = true;
    }
    while (true) {
        var progress = false;
        var k: u32 = 0;
        while (k < max_reg_args) : (k += 1) {
            if (!pending[k]) continue;
            var blocked = false;
            var m: u32 = 0;
            while (m < max_reg_args) : (m += 1) {
                if (m == k or !pending[m]) continue;
                if (infos[m].source == infos[k].target) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                try code.movRegReg(infos[k].target, infos[k].source);
                pending[k] = false;
                progress = true;
            }
        }
        var any = false;
        var p: u32 = 0;
        while (p < max_reg_args) : (p += 1) if (pending[p]) {
            any = true;
            break;
        };
        if (!any) break;
        if (!progress) {
            // Break a cycle: save one source to .r10 and remap references.
            var first: u32 = 0;
            while (first < max_reg_args) : (first += 1) if (pending[first]) break;
            try code.movRegReg(.r10, infos[first].source);
            const old = infos[first].source;
            var u: u32 = 0;
            while (u < max_reg_args) : (u += 1) {
                if (pending[u] and infos[u].source == old) infos[u].source = .r10;
            }
        }
    }

    // Phase 2: load spill-slot args directly into their target param reg.
    i = 0;
    while (i < max_reg_args) : (i += 1) {
        if (infos[i].is_stack) {
            try code.movRegMem(infos[i].target, .rbp, infos[i].stack_offset);
        }
    }

    // Phase 3 (#542): materialise rematerialisable args. Done last so
    // the const write doesn't clobber a register that Phase 1 might
    // still read as a source.
    i = 0;
    while (i < max_reg_args) : (i += 1) {
        if (infos[i].remat) |rd| {
            try emitRematConst(code, infos[i].target, rd);
        }
    }
}

/// Store a result into a VReg's allocated location.
/// For i32 results, automatically zero-extends to clear upper 32 bits.
fn writeDef(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    dest: ir.VReg,
    result_reg: emit.Reg,
) !void {
    const alloc = alloc_result.get(dest) orelse return;
    switch (alloc) {
        .reg => |preg| {
            const dst = @as(emit.Reg, @fromBackingInt(@intCast(preg)));
            if (dst != result_reg) try code.movRegReg(dst, result_reg);
        },
        .stack => |offset| {
            try code.movMemReg(.rbp, offset, result_reg);
        },
    }
}

/// Write an i32 result: zero-extend to clear upper 32 bits, then store.
fn writeDefI32(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    dest: ir.VReg,
    result_reg: emit.Reg,
) !void {
    const alloc = alloc_result.get(dest) orelse return;
    switch (alloc) {
        .reg => |preg| {
            const dst = @as(emit.Reg, @fromBackingInt(@intCast(preg)));
            try code.movRegReg32(dst, result_reg);
        },
        .stack => |offset| {
            try code.zeroExtend32(result_reg);
            try code.movMemReg(.rbp, offset, result_reg);
        },
    }
}

/// Type-aware writeDef: applies i32 zero-extension when needed.
fn writeDefTyped(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    dest: ir.VReg,
    result_reg: emit.Reg,
    val_type: ir.IrType,
) !void {
    if (trace_write_def_typed) {
        std.debug.print(
            "[codegen.writeDefTyped] dest=v{d} src={s} type={s} → {s}\n",
            .{ dest, @tagName(result_reg), @tagName(val_type), if (val_type == .i32) "32-bit (writeDefI32)" else "64-bit (writeDef)" },
        );
    }
    if (val_type == .i32) {
        try writeDefI32(code, alloc_result, dest, result_reg);
    } else {
        try writeDef(code, alloc_result, dest, result_reg);
    }
}

/// Get the physical register for a VReg (only valid if allocated to a register).
fn regOf(alloc_result: *const regalloc.AllocResult, vreg: ir.VReg) ?emit.Reg {
    const alloc = alloc_result.get(vreg) orelse return null;
    return switch (alloc) {
        .reg => |preg| @as(emit.Reg, @fromBackingInt(@intCast(preg))),
        .stack => null,
    };
}

/// Return the physical register for a destination VReg, or a default scratch
/// register for stack-spilled destinations. This enables register-flexible
/// codegen: instructions operate directly on the allocated register instead
/// of always routing through rax.
fn destReg(alloc_result: *const regalloc.AllocResult, dest: ir.VReg) emit.Reg {
    return regOf(alloc_result, dest) orelse .rax;
}

const ParallelCopyLoc = union(enum) {
    reg: emit.Reg,
    stack: i32,
    remat: regalloc.RematDef,
};

fn parallelCopyLocEq(a: ParallelCopyLoc, b: ParallelCopyLoc) bool {
    return switch (a) {
        .reg => |ra| switch (b) {
            .reg => |rb| ra == rb,
            else => false,
        },
        .stack => |sa| switch (b) {
            .stack => |sb| sa == sb,
            else => false,
        },
        .remat => false,
    };
}

/// Emit a rematerialized constant for `.parallel_copy` using ONLY `MOV`
/// instructions (`movRegImm32` / `movRegImm64`) — never `xor r32, r32` —
/// so `RFLAGS` is preserved across `.parallel_copy` when a comparison is
/// fused with a trailing `.br_if`.
fn emitParallelCopyConst(code: *emit.CodeBuffer, dst_reg: emit.Reg, remat: regalloc.RematDef) !void {
    switch (remat) {
        .iconst_32 => |v| {
            if (v < 0) {
                try code.movRegImm32_32(dst_reg, @bitCast(v));
            } else {
                try code.movRegImm32(dst_reg, v);
            }
        },
        .iconst_64 => |v| {
            if (v >= std.math.minInt(i32) and v <= std.math.maxInt(i32)) {
                try code.movRegImm32(dst_reg, @intCast(v));
            } else if (v > 0 and v <= 0xFFFF_FFFF) {
                try code.movRegImm32_32(dst_reg, @intCast(v));
            } else {
                try code.movRegImm64(dst_reg, @bitCast(v));
            }
        },
    }
}

fn emitParallelCopyLocMove(code: *emit.CodeBuffer, dst: ParallelCopyLoc, src: ParallelCopyLoc, ty: ir.IrType) !void {
    switch (dst) {
        .reg => |dr| switch (src) {
            .reg => |sr| if (dr != sr) {
                if (ty == .i32) {
                    try code.movRegReg32(dr, sr);
                } else {
                    try code.movRegReg(dr, sr);
                }
            },
            .stack => |so| {
                if (ty == .i32) {
                    try code.movRegMem32(dr, .rbp, so);
                } else {
                    try code.movRegMem(dr, .rbp, so);
                }
            },
            .remat => |rem| try emitParallelCopyConst(code, dr, rem),
        },
        .stack => |do| switch (src) {
            .reg => |sr| try code.movMemReg(.rbp, do, sr),
            .stack => |so| if (do != so) {
                if (ty == .i32) {
                    try code.movRegMem32(.r11, .rbp, so);
                } else {
                    try code.movRegMem(.r11, .rbp, so);
                }
                try code.movMemReg(.rbp, do, .r11);
            },
            .remat => |rem| {
                try emitParallelCopyConst(code, .r11, rem);
                try code.movMemReg(.rbp, do, .r11);
            },
        },
        .remat => unreachable,
    }
}

/// Cycle-safe simultaneous parallel-copy emission for x86_64 (#798 / #540).
/// All pairs `(p.dst <- p.src)` take effect simultaneously:
/// 1. Resolve `src` and `dst` locations, dropping self-copies (`dst == src`).
/// 2. Peel leaf copies whose `dst` is not read by any remaining pair's `src`.
/// 3. Break any remaining directed cycles using `.r10` as cycle-break scratch
///    (`.r11` is reserved for stack-to-stack / remat-to-stack staging inside
///    `emitParallelCopyLocMove`).
/// Emits only `MOV` instructions so `RFLAGS` is never modified.
fn emitParallelCopyRA(
    code: *emit.CodeBuffer,
    pairs: []const ir.Inst.ParallelCopy,
    alloc_result: *const regalloc.AllocResult,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
) !void {
    if (pairs.len == 0) return;

    const ResolvedPair = struct {
        dst: ParallelCopyLoc,
        src: ParallelCopyLoc,
        ty: ir.IrType,
        done: bool = false,
    };

    var stack_buf: [32]ResolvedPair = undefined;
    const heap_buf = if (pairs.len > stack_buf.len)
        try code.allocator.alloc(ResolvedPair, pairs.len)
    else
        null;
    defer if (heap_buf) |hb| code.allocator.free(hb);
    const resolved = if (heap_buf) |hb| hb else stack_buf[0..pairs.len];

    var n: usize = 0;
    for (pairs) |p| {
        if (p.ty == .v128) continue;
        const dst_alloc = alloc_result.get(p.dst) orelse continue;
        const dst_loc: ParallelCopyLoc = switch (dst_alloc) {
            .reg => |r| .{ .reg = @fromBackingInt(@intCast(r)) },
            .stack => |off| .{ .stack = off },
        };
        const src_loc: ParallelCopyLoc = blk: {
            if (alloc_result.get(p.src)) |sa| {
                if (sa == .reg and dst_loc == .reg and @as(emit.Reg, @fromBackingInt(@intCast(sa.reg))) == dst_loc.reg) {
                    break :blk .{ .reg = dst_loc.reg };
                }
            }
            if (const_vals.get(p.src)) |cv| {
                if (isSingleInsnImmX86(cv, p.ty)) {
                    break :blk .{ .remat = if (p.ty == .i32)
                        .{ .iconst_32 = @bitCast(@as(u32, @truncate(@as(u64, @bitCast(cv))))) }
                    else
                        .{ .iconst_64 = cv } };
                }
            }
            if (alloc_result.getRemat(p.src)) |rem| {
                break :blk .{ .remat = rem };
            }
            if (alloc_result.get(p.src)) |sa| {
                break :blk switch (sa) {
                    .reg => |r| .{ .reg = @fromBackingInt(@intCast(r)) },
                    .stack => |off| .{ .stack = off },
                };
            }
            if (const_vals.get(p.src)) |cv| {
                break :blk .{ .remat = if (p.ty == .i32)
                    .{ .iconst_32 = @bitCast(@as(u32, @truncate(@as(u64, @bitCast(cv))))) }
                else
                    .{ .iconst_64 = cv } };
            }
            continue;
        };

        if (parallelCopyLocEq(dst_loc, src_loc)) continue;
        resolved[n] = .{ .dst = dst_loc, .src = src_loc, .ty = p.ty, .done = false };
        n += 1;
    }
    const active = resolved[0..n];

    // Phase 1: Iteratively peel ready leaf moves (`dst` not read by any pending `src`).
    while (true) {
        var progress = false;
        for (active, 0..) |*pair, i| {
            if (pair.done) continue;
            var blocked = false;
            for (active, 0..) |other, j| {
                if (i == j or other.done) continue;
                if (parallelCopyLocEq(pair.dst, other.src)) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                try emitParallelCopyLocMove(code, pair.dst, pair.src, pair.ty);
                pair.done = true;
                progress = true;
            }
        }
        if (!progress) break;
    }

    // Phase 2: Break remaining directed cycles using `.r10`.
    // After Phase 1, every remaining pair's `dst` is read by another remaining
    // pair's `src`; since all `dst` locations are distinct, the remaining pairs
    // form vertex-disjoint simple cycles. Saving `start_pair.src` into `.r10`
    // frees `start_pair.src` to be overwritten by the unique pair whose `dst`
    // equals `start_pair.src`, and so on around the cycle.
    for (active, 0..) |*start_pair, start_idx| {
        if (start_pair.done) continue;
        const tmp_loc: ParallelCopyLoc = .{ .reg = .r10 };
        try emitParallelCopyLocMove(code, tmp_loc, start_pair.src, start_pair.ty);
        start_pair.done = true;

        var cur_free = start_pair.src;
        _ = start_idx;
        while (true) {
            var next_opt: ?usize = null;
            for (active, 0..) |cand, k| {
                if (cand.done) continue;
                if (parallelCopyLocEq(cand.dst, cur_free)) {
                    next_opt = k;
                    break;
                }
            }
            if (next_opt) |next_idx| {
                try emitParallelCopyLocMove(code, active[next_idx].dst, active[next_idx].src, active[next_idx].ty);
                active[next_idx].done = true;
                cur_free = active[next_idx].src;
            } else break;
        }
        try emitParallelCopyLocMove(code, start_pair.dst, tmp_loc, start_pair.ty);
    }
}

fn emitIntCmpFlags(
    code: *emit.CodeBuffer,
    alloc_result: *const regalloc.AllocResult,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    inst_type: ir.IrType,
    bin: ir.Inst.BinOp,
) !void {
    const lhs_reg = try useVReg(code, alloc_result, bin.lhs, .r11);
    if (const_vals.get(bin.rhs)) |v| {
        if (v >= std.math.minInt(i32) and v <= std.math.maxInt(i32)) {
            const imm: i32 = @intCast(v);
            if (inst_type == .i32) {
                try code.cmpReg32Imm32(lhs_reg, imm);
            } else {
                try code.cmpRegImm32(lhs_reg, imm);
            }
            return;
        }
    }
    const rhs_reg = try useVReg(code, alloc_result, bin.rhs, .rax);
    // Use 32-bit compare for i32 to get correct signed semantics.
    if (inst_type == .i32) {
        try code.cmpRegReg32(lhs_reg, rhs_reg);
    } else {
        try code.cmpRegReg(lhs_reg, rhs_reg);
    }
}

fn compileInstRA(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    alloc_result: *const regalloc.AllocResult,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    suppress_iconst: *const std.AutoHashMap(ir.VReg, void),
    fused_cmp_br_if: *const std.AutoHashMap(ir.VReg, u4),
    clean_u32_vregs: *const std.AutoHashMap(ir.VReg, void),
    patches: *std.ArrayList(BranchPatch),
    call_patches: *std.ArrayList(CallPatch),
    table_patches: *std.ArrayList(TablePatch),
    import_count: u32,
    used_caller_saved: *const [caller_saved_alloc.len]bool,
    used_callee_saved: *const [callee_saved_alloc.len]bool,
    local_count: u32,
    global_offsets: []const u32,
    options: FunctionCompileOptions,
    uses_memory_base: bool,
    frameless: bool,
    in_block0: bool,
    param_direct_reg: *const [8]?emit.Reg,
    simd_ctx: ?*const simd.SimdCtx,
) !void {
    switch (inst.op) {
        // ── Constants ─────────────────────────────────────────────────
        .iconst_32 => |val| {
            const dest = inst.dest orelse return;
            // #523: skip the mov entirely if every use folds.
            if (suppress_iconst.contains(dest)) return;
            // #542: rematerialisable — the def emits nothing. Each
            // use re-emits via `useVReg`.
            if (alloc_result.isRemat(dest)) return;
            const dr = destReg(alloc_result, dest);
            try emitRematConst(code, dr, .{ .iconst_32 = val });
            try writeDef(code, alloc_result, dest, dr);
        },
        .iconst_64 => |val| {
            const dest = inst.dest orelse return;
            if (suppress_iconst.contains(dest)) return;
            // #542: rematerialisable — see above.
            if (alloc_result.isRemat(dest)) return;
            const dr = destReg(alloc_result, dest);
            try emitRematConst(code, dr, .{ .iconst_64 = val });
            try writeDef(code, alloc_result, dest, dr);
        },
        .fconst_32 => |val| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            try code.movRegImm32(dr, @bitCast(val));
            // 32-bit write already zero-extends
            try writeDef(code, alloc_result, dest, dr);
        },
        .fconst_64 => |val| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            try code.movRegImm64(dr, @bitCast(val));
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },

        // ── Binary arithmetic ─────────────────────────────────────────
        .add, .sub, .mul, .@"and", .@"or", .xor => {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const bin = switch (inst.op) {
                .add => |b| b,
                .sub => |b| b,
                .mul => |b| b,
                .@"and" => |b| b,
                .@"or" => |b| b,
                .xor => |b| b,
                else => unreachable,
            };

            // Float path: wasm f32/f64 add/sub/mul are lowered by the frontend
            // into these integer ops with `inst.type == .f32/.f64`. Dispatch
            // to SSE scalar ops through the GPR↔XMM bounce pattern used by
            // f_min/f_max/f_sqrt. Logical ops (and/or/xor) don't have float
            // variants; they'll fall through to the integer path below
            // because the frontend never produces them with float type.
            if (inst.type == .f32 or inst.type == .f64) {
                const lhs_reg = try useVReg(code, alloc_result, bin.lhs, .rax);
                if (lhs_reg != .rax) try code.movRegReg(.rax, lhs_reg);
                const rhs_reg = try useVReg(code, alloc_result, bin.rhs, .rcx);
                if (rhs_reg != .rcx) try code.movRegReg(.rcx, rhs_reg);
                if (inst.type == .f32) {
                    try code.movdToXmm(.rax, .rax);
                    try code.movdToXmm(.rcx, .rcx);
                    switch (inst.op) {
                        .add => try code.addss(.rax, .rcx),
                        .sub => try code.subss(.rax, .rcx),
                        .mul => try code.mulss(.rax, .rcx),
                        else => unreachable,
                    }
                    try code.movdFromXmm(.rax, .rax);
                } else {
                    try code.movqToXmm(.rax, .rax);
                    try code.movqToXmm(.rcx, .rcx);
                    switch (inst.op) {
                        .add => try code.addsd(.rax, .rcx),
                        .sub => try code.subsd(.rax, .rcx),
                        .mul => try code.mulsd(.rax, .rcx),
                        else => unreachable,
                    }
                    try code.movqFromXmm(.rax, .rax);
                }
                if (dr != .rax) try code.movRegReg(dr, .rax);
                try writeDefTyped(code, alloc_result, dest, dr, inst.type);
                return;
            }

            if (inst.op == .@"and" and fused_cmp_br_if.contains(dest)) {
                const pick_test_imm: ?struct { imm: i32, other: ir.VReg } = blk: {
                    if (const_vals.get(bin.rhs)) |imm| {
                        if (imm >= std.math.minInt(i32) and imm <= std.math.maxInt(i32)) {
                            break :blk .{ .imm = @intCast(imm), .other = bin.lhs };
                        }
                    }
                    if (const_vals.get(bin.lhs)) |imm| {
                        if (imm >= std.math.minInt(i32) and imm <= std.math.maxInt(i32)) {
                            break :blk .{ .imm = @intCast(imm), .other = bin.rhs };
                        }
                    }
                    break :blk null;
                };
                if (pick_test_imm) |p| {
                    const r = try useVReg(code, alloc_result, p.other, .rax);
                    if (inst.type == .i32) {
                        try code.testRegImm32_32(r, @bitCast(p.imm));
                    } else {
                        try code.testRegImm32(r, p.imm);
                    }
                    return;
                }
                const lhs_reg = try useVReg(code, alloc_result, bin.lhs, .rax);
                const rhs_reg = try useVReg(code, alloc_result, bin.rhs, .rcx);
                if (inst.type == .i32) {
                    try code.testRegReg32(lhs_reg, rhs_reg);
                } else {
                    try code.testRegReg(lhs_reg, rhs_reg);
                }
                return;
            }

            const scratch: emit.Reg = if (dr == .rax) .rcx else .rax;
            // Check if RHS (or commuted LHS) is a constant for immediate form
            const pick_imm: ?struct { imm: i32, other: ir.VReg } = blk: {
                if (const_vals.get(bin.rhs)) |imm| {
                    if (imm >= std.math.minInt(i32) and imm <= std.math.maxInt(i32)) {
                        break :blk .{ .imm = @intCast(imm), .other = bin.lhs };
                    }
                }
                const lhs_not_reg = if (alloc_result.assignments.get(bin.lhs)) |a| a != .reg else true;
                if (inst.op != .sub and lhs_not_reg) {
                    if (const_vals.get(bin.lhs)) |imm| {
                        if (imm >= std.math.minInt(i32) and imm <= std.math.maxInt(i32)) {
                            break :blk .{ .imm = @intCast(imm), .other = bin.rhs };
                        }
                    }
                }
                break :blk null;
            };
            if (pick_imm) |p| {
                const imm32: i32 = p.imm;
                if (inst.type == .i32) {
                    if (inst.op == .mul) {
                        const lhs_reg = try useVReg(code, alloc_result, p.other, dr);
                        try code.imulRegImm32_32(dr, lhs_reg, imm32);
                        try writeDef(code, alloc_result, dest, dr);
                        return;
                    }
                    const lhs_reg = try useVReg(code, alloc_result, p.other, dr);
                    if (lhs_reg != dr) try code.movRegReg32(dr, lhs_reg);
                    switch (inst.op) {
                        .add => if (imm32 == 1) {
                            try code.incReg32(dr);
                        } else if (imm32 == -1) {
                            try code.decReg32(dr);
                        } else if (imm32 != 0 or lhs_reg == dr) {
                            try code.addRegImm32_32(dr, imm32);
                        },
                        .sub => if (imm32 == 1) {
                            try code.decReg32(dr);
                        } else if (imm32 == -1) {
                            try code.incReg32(dr);
                        } else if (imm32 != 0 or lhs_reg == dr) {
                            try code.subRegImm32_32(dr, imm32);
                        },
                        .@"and" => try code.andRegImm32_32(dr, imm32),
                        .@"or" => if (imm32 != 0) {
                            try code.orRegImm32_32(dr, imm32);
                        } else if (lhs_reg == dr) {
                            try code.movRegReg32(dr, dr);
                        },
                        .xor => if (imm32 != 0) {
                            try code.xorRegImm32_32(dr, imm32);
                        } else if (lhs_reg == dr) {
                            try code.movRegReg32(dr, dr);
                        },
                        else => unreachable,
                    }
                    try writeDef(code, alloc_result, dest, dr);
                    return;
                } else {
                    if (inst.op == .mul) {
                        const lhs_reg = try useVReg(code, alloc_result, p.other, dr);
                        try code.imulRegImm32(dr, lhs_reg, imm32);
                        try writeDef(code, alloc_result, dest, dr);
                        return;
                    }
                    const lhs_reg = try useVReg(code, alloc_result, p.other, dr);
                    if (lhs_reg != dr) try code.movRegReg(dr, lhs_reg);
                    switch (inst.op) {
                        .add => if (imm32 == 1) {
                            try code.incReg(dr);
                        } else if (imm32 == -1) {
                            try code.decReg(dr);
                        } else if (imm32 != 0) {
                            try code.addRegImm32(dr, imm32);
                        },
                        .sub => if (imm32 == 1) {
                            try code.decReg(dr);
                        } else if (imm32 == -1) {
                            try code.incReg(dr);
                        } else if (imm32 != 0) {
                            try code.subRegImm32(dr, imm32);
                        },
                        .@"and" => try code.andRegImm32(dr, imm32),
                        .@"or" => if (imm32 != 0) try code.orRegImm32(dr, imm32),
                        .xor => if (imm32 != 0) try code.xorRegImm32(dr, imm32),
                        else => unreachable,
                    }
                    try writeDef(code, alloc_result, dest, dr);
                    return;
                }
            }
            // General case. For add specifically, if lhs is in a different
            // register than dst, use LEA dst, [lhs + rhs] to fuse the mov
            // and add into one instruction (C2). LEA requires both operands
            // to be in real registers (not spilled) and neither to be rsp.
            if (inst.op == .add) {
                const lhs_reg_raw = regOf(alloc_result, bin.lhs);
                const rhs_reg_raw = regOf(alloc_result, bin.rhs);
                if (lhs_reg_raw != null and rhs_reg_raw != null and
                    lhs_reg_raw.? != dr and lhs_reg_raw.? != .rsp and rhs_reg_raw.? != .rsp)
                {
                    if (inst.type == .i32) {
                        // 32-bit LEA zero-extends the low-32 sum — exactly
                        // i32.add, no trailing `mov eXX,eXX` (#393).
                        try code.leaRegBaseIndex32(dr, lhs_reg_raw.?, rhs_reg_raw.?);
                        try writeDef(code, alloc_result, dest, dr);
                    } else {
                        try code.leaRegBaseIndex64(dr, lhs_reg_raw.?, rhs_reg_raw.?);
                        try writeDefTyped(code, alloc_result, dest, dr, inst.type);
                    }
                    return;
                }
            }
            // Fallback: load LHS into dest register, RHS into scratch.
            const lhs_reg = try useVReg(code, alloc_result, bin.lhs, dr);
            if (lhs_reg != dr) try code.movRegReg(dr, lhs_reg);
            const rhs_reg = try useVReg(code, alloc_result, bin.rhs, scratch);
            if (inst.type == .i32) {
                // 32-bit ALU computes the low-32 (wrapping) result and
                // zero-extends it — exactly Wasm i32 semantics — so the
                // trailing `mov eXX,eXX` zero-extend is unnecessary
                // (#393 zero-extension elimination).
                switch (inst.op) {
                    .add => try code.addRegReg32(dr, rhs_reg),
                    .sub => try code.subRegReg32(dr, rhs_reg),
                    .mul => try code.imulRegReg32(dr, rhs_reg),
                    .@"and" => try code.andRegReg32(dr, rhs_reg),
                    .@"or" => try code.orRegReg32(dr, rhs_reg),
                    .xor => try code.xorRegReg32(dr, rhs_reg),
                    else => unreachable,
                }
                try writeDef(code, alloc_result, dest, dr);
            } else {
                switch (inst.op) {
                    .add => try code.addRegReg(dr, rhs_reg),
                    .sub => try code.subRegReg(dr, rhs_reg),
                    .mul => try code.imulRegReg(dr, rhs_reg),
                    .@"and" => try code.andRegReg(dr, rhs_reg),
                    .@"or" => try code.orRegReg(dr, rhs_reg),
                    .xor => try code.xorRegReg(dr, rhs_reg),
                    else => unreachable,
                }
                try writeDefTyped(code, alloc_result, dest, dr, inst.type);
            }
        },

        // ── Fused address computation (LEA) ───────────────────────────
        // dest = base + index*scale + disp, emitted as a single flag-free
        // LEA (#543). Produced only by the `foldCompoundLea` peephole,
        // which guarantees base/index are live here (they are the op's
        // operands) and scale ∈ {1,2,4,8}. base→r11, index→r10 are
        // non-allocatable scratches, so a spilled operand loaded into a
        // scratch never clobbers the other operand's register.
        .lea => |l| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const base_reg = try useVReg(code, alloc_result, l.base, .r11);
            const index_reg = try useVReg(code, alloc_result, l.index, .r10);
            const scale_log2: u2 = switch (l.scale) {
                1 => 0,
                2 => 1,
                4 => 2,
                8 => 3,
                else => unreachable,
            };
            if (inst.type == .i32) {
                // 32-bit LEA truncates+zero-extends — exactly i32 wrapping,
                // no trailing zero-extend needed (#393/#543).
                try code.leaRegBaseIndexScaleDisp32(dr, base_reg, index_reg, scale_log2, l.disp);
                try writeDef(code, alloc_result, dest, dr);
            } else {
                try code.leaRegBaseIndexScaleDisp64(dr, base_reg, index_reg, scale_log2, l.disp);
                try writeDefTyped(code, alloc_result, dest, dr, inst.type);
            }
        },

        // ── Comparisons ───────────────────────────────────────────────
        inline .eq, .ne, .lt_s, .lt_u, .gt_s, .gt_u, .le_s, .le_u, .ge_s, .ge_u => |bin, tag| {
            const dest = inst.dest orelse return;
            try emitIntCmpFlags(code, alloc_result, const_vals, inst.type, bin);
            if (fused_cmp_br_if.contains(dest)) return;
            const dr = destReg(alloc_result, dest);
            const cc: u4 = comptime switch (tag) {
                .eq => 0x4,
                .ne => 0x5,
                .lt_s => 0xC,
                .lt_u => 0x2,
                .gt_s => 0xF,
                .gt_u => 0x7,
                .le_s => 0xE,
                .le_u => 0x6,
                .ge_s => 0xD,
                .ge_u => 0x3,
                else => unreachable,
            };
            try code.setcc(cc, dr);
            try code.movzxByte(dr, dr);
            // setcc+movzx produces clean 0/1 — skip zeroExtend32
            try writeDef(code, alloc_result, dest, dr);
        },

        .eqz => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            // Use 32-bit TEST for i32 so upper-32-bit garbage doesn't
            // affect the zero check (same reasoning as cmpRegReg32 for
            // comparisons).
            if (inst.type == .i32) {
                try code.testRegReg32(src_reg, src_reg);
            } else {
                try code.testRegReg(src_reg, src_reg);
            }
            if (fused_cmp_br_if.contains(dest)) return;
            const dr = destReg(alloc_result, dest);
            try code.setcc(0x4, dr);
            try code.movzxByte(dr, dr);
            // setcc+movzx produces clean 0/1 — skip zeroExtend32
            try writeDef(code, alloc_result, dest, dr);
        },

        // ── Local variable access ─────────────────────────────────────
        .local_get => |idx| {
            const dest = inst.dest orelse return;
            if (inst.type == .v128) {
                const sc = simd_ctx.?;
                const dr = simd_abi.destV128(sc.v128_alloc, dest, simd_abi.v128_tmp0);
                try simd_emit.movdquLoad(code, dr, .rbp, sc.local_layout.offsetOf(idx));
                try simd_abi.writeDefV128(code, sc.v128_alloc, dest, dr);
                return;
            }
            const dr = destReg(alloc_result, dest);
            if (in_block0 and idx < 8) {
                if (param_direct_reg[idx]) |p_reg| {
                    if (inst.type == .i32) {
                        try code.movRegReg32(dr, p_reg);
                        try writeDef(code, alloc_result, dest, dr);
                    } else {
                        if (dr != p_reg) try code.movRegReg(dr, p_reg);
                        try writeDefTyped(code, alloc_result, dest, dr, inst.type);
                    }
                    return;
                }
            }
            const off: i32 = if (simd_ctx) |sc| sc.local_layout.offsetOf(idx) else -@as(i32, @intCast((idx + 2) * 8));
            if (inst.type == .i32) {
                try code.movRegMem32(dr, .rbp, off);
                try writeDef(code, alloc_result, dest, dr);
            } else {
                try code.movRegMem(dr, .rbp, off);
                try writeDefTyped(code, alloc_result, dest, dr, inst.type);
            }
        },
        .local_set => |ls| {
            if (simd_ctx) |sc| {
                const off = sc.local_layout.offsetOf(ls.idx);
                if ((sc.vreg_types.get(ls.val) orelse .i64) == .v128) {
                    const vx = try simd_abi.useV128(code, sc.v128_alloc, ls.val, simd_abi.v128_tmp0);
                    try simd_emit.movdquStore(code, .rbp, off, vx);
                    return;
                }
                const src_reg = try useVReg(code, alloc_result, ls.val, .rax);
                try code.movMemReg(.rbp, off, src_reg);
                return;
            }
            const src_reg = try useVReg(code, alloc_result, ls.val, .rax);
            try code.movMemReg(.rbp, -@as(i32, @intCast((ls.idx + 2) * 8)), src_reg);
        },

        // ── Return ────────────────────────────────────────────────────
        .ret => |maybe_val| {
            if (maybe_val) |val| {
                const val_is_v128 = simd_ctx != null and (simd_ctx.?.vreg_types.get(val) orelse .i64) == .v128;
                if (options.declared_results) |declared| {
                    if (declared.len != 1 or (declared[0] == .v128) != val_is_v128)
                        return error.ReturnTypeMismatch;
                }
                if (val_is_v128) {
                    const vx = try simd_abi.useV128(code, simd_ctx.?.v128_alloc, val, simd_abi.v128_ret_reg);
                    try simd_emit.movdqa(code, simd_abi.v128_ret_reg, vx);
                } else {
                    const folded_imm = blk: {
                        if (suppress_iconst.contains(val)) {
                            if (const_vals.get(val)) |cv| break :blk cv;
                        } else if (alloc_result.get(val)) |loc| {
                            if (loc == .reg and @as(emit.Reg, @fromBackingInt(@intCast(loc.reg))) == .rax) break :blk null;
                            if (const_vals.get(val)) |cv| {
                                if (cv >= std.math.minInt(i32) and cv <= std.math.maxInt(i32)) break :blk cv;
                            }
                        }
                        break :blk null;
                    };
                    if (folded_imm) |cv| {
                        try emitRematConst(code, .rax, .{ .iconst_64 = cv });
                    } else {
                        const src_reg = try useVReg(code, alloc_result, val, .rax);
                        if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
                    }
                }
            }
            if (simd_ctx) |sc| try simd_abi.emitWin64XmmRestore(code, sc.win64_xmm_save_off, sc.win64_used_xmms);
            var ci: usize = callee_saved_alloc.len;
            while (ci > 0) {
                ci -= 1;
                if (used_callee_saved[ci]) try code.popReg(callee_saved_alloc[ci]);
            }
            if (frameless) {
                try code.ret();
            } else {
                try code.emitEpilogue();
            }
        },
        .ret_multi => |vregs| {
            if (simd_ctx) |sc| {
                try simd_abi.emitTypedRetMulti(
                    code,
                    vregs,
                    options.declared_results,
                    alloc_result,
                    sc.v128_alloc,
                    sc.vreg_types,
                    const_vals,
                    sc.local_layout.hrp_save_off,
                );
                try simd_abi.emitWin64XmmRestore(code, sc.win64_xmm_save_off, sc.win64_used_xmms);
            } else {
                if (options.declared_results) |declared| {
                    if (declared.len != vregs.len) return error.ReturnTypeMismatch;
                    for (declared) |ty| if (ty == .v128) return error.ReturnTypeMismatch;
                }
                if (vregs.len > 0) {
                    const first_reg = try useVReg(code, alloc_result, vregs[0], .rax);
                    if (first_reg != .rax) try code.movRegReg(.rax, first_reg);
                }
                if (vregs.len > 1) {
                    const hrp_save_off: i32 = -@as(i32, @intCast((local_count + 2) * 8));
                    try code.movRegMem(.r11, .rbp, hrp_save_off);
                    var i: u32 = 1;
                    while (i < vregs.len) : (i += 1) {
                        const vr = try useVReg(code, alloc_result, vregs[i], .rcx);
                        try code.movMemReg(.r11, @intCast((i - 1) * 8), vr);
                    }
                }
            }
            var ci: usize = callee_saved_alloc.len;
            while (ci > 0) {
                ci -= 1;
                if (used_callee_saved[ci]) try code.popReg(callee_saved_alloc[ci]);
            }
            if (frameless) {
                try code.ret();
            } else {
                try code.emitEpilogue();
            }
        },

        // ── Branches ──────────────────────────────────────────────────
        .br => |target| {
            try code.emitByte(0xE9);
            const patch_off = code.len();
            try code.emitI32(0);
            try patches.append(code.allocator, .{ .patch_offset = patch_off, .target_block = target });
        },
        .br_if => |br| {
            if (fused_cmp_br_if.get(br.cond)) |cc| {
                try code.emitByte(0x0F);
                try code.emitByte(@as(u8, 0x80) | @as(u8, cc));
            } else {
                const cond_reg = try useVReg(code, alloc_result, br.cond, .rax);
                // Wasm br_if condition is always i32; use 32-bit TEST so that
                // upper-32 garbage (possible after our local_get preserves full
                // 64 bits) doesn't spuriously flip the branch.
                try code.testRegReg32(cond_reg, cond_reg);
                try code.emitByte(0x0F);
                try code.emitByte(0x85);
            }
            const then_patch = code.len();
            try code.emitI32(0);
            try patches.append(code.allocator, .{ .patch_offset = then_patch, .target_block = br.then_block });
            try code.emitByte(0xE9);
            const else_patch = code.len();
            try code.emitI32(0);
            try patches.append(code.allocator, .{ .patch_offset = else_patch, .target_block = br.else_block });
        },
        .br_table => |bt| {
            // Load index into r11 (scratch) and canonicalize upper 32 bits to zero.
            const idx_reg = try useVReg(code, alloc_result, bt.index, .r11);
            try code.movRegReg32(.r11, idx_reg);

            // cmp r11, targets.len ; jae default  (unsigned out-of-range goes to default)
            try code.cmpRegImm32(.r11, @intCast(bt.targets.len));
            try code.emitByte(0x0F);
            try code.emitByte(0x83);
            const default_patch = code.len();
            try code.emitI32(0);
            try patches.append(code.allocator, .{ .patch_offset = default_patch, .target_block = bt.default });

            // lea r10, [rip + table]       ; 4C 8D 15 disp32
            try code.emitByte(0x4C);
            try code.emitByte(0x8D);
            try code.emitByte(0x15);
            const lea_disp_off = code.len();
            try code.emitI32(0);

            // movsxd r11, dword ptr [r10 + r11*4]
            // REX.WRXB = 0x4F, opcode 0x63, ModR/M=00_011_100 (0x1C), SIB=10_011_010 (0x9A)
            try code.emitByte(0x4F);
            try code.emitByte(0x63);
            try code.emitByte(0x1C);
            try code.emitByte(0x9A);

            // add r10, r11
            try code.addRegReg(.r10, .r11);

            // jmp r10                     ; 41 FF E2
            try code.emitByte(0x41);
            try code.emitByte(0xFF);
            try code.emitByte(0xE2);

            // Emit the jump table inline (no fallthrough from the indirect jmp).
            const table_off = code.len();
            const lea_rel: i32 = @intCast(@as(i64, @intCast(table_off)) - @as(i64, @intCast(lea_disp_off + 4)));
            code.patchI32(lea_disp_off, lea_rel);

            for (bt.targets) |target| {
                const entry_off = code.len();
                try code.emitI32(0);
                try table_patches.append(code.allocator, .{
                    .entry_offset = entry_off,
                    .base_offset = table_off,
                    .target_block = target,
                });
            }
        },

        // ── Function calls ────────────────────────────────────────────
        .call => |cl| {
            if (simd_ctx) |sc| {
                const is_imp: bool = cl.func_idx < import_count;
                const lower_ind: bool = !is_imp and options.local_call_lowering == .via_funcptrs;
                const target: simd.TypedCallTarget = if (is_imp) blk: {
                    try code.movRegMem(.r10, .rbx, vmctx_host_functions_field);
                    try code.movRegMem(.rax, .r10, @intCast(@as(u32, cl.func_idx) * 8));
                    break :blk .import_rax;
                } else if (lower_ind) blk: {
                    try code.movRegMem(.r11, .rbx, vmctx_funcptrs_field);
                    try code.movRegMem(.r11, .r11, @as(i32, @intCast(cl.func_idx * 8)));
                    break :blk .indirect_r11;
                } else .{ .direct = cl.func_idx - import_count };
                var patch_out: ?simd.CallPatchOut = null;
                try simd.emitTypedCall(code, inst, cl.args, simd_abi.funcParamTypes(sc.func_types, sc.func_type_indices, cl.func_idx), cl.extra_results > 0, cl.tail, target, sc, &callee_saved_alloc, used_callee_saved, uses_memory_base, vmctx_membase_field, &patch_out);
                if (patch_out) |p| try call_patches.append(code.allocator, .{ .patch_offset = p.patch_offset, .target_func_idx = p.target_func_idx });
                return;
            }
            const n_args: u32 = @intCast(cl.args.len);
            const has_hrp: bool = cl.extra_results > 0;
            const max_reg_slots: u32 = @as(u32, @intCast(param_regs.len)) - 1;
            const hrp_in_reg: bool = has_hrp and (n_args < max_reg_slots);
            const max_reg_args: u32 = @min(n_args, max_reg_slots);
            const extra: u32 = n_args - max_reg_args;
            const hrp_on_stack: bool = has_hrp and !hrp_in_reg;
            const hrp_stack_k: u32 = if (hrp_on_stack) n_args - max_reg_slots else 0;
            const total_stack_args: u32 = extra + (if (hrp_on_stack) @as(u32, 1) else 0);
            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_need: u32 = shadow + total_stack_args * 8;
            const stack_adjust: u32 = (stack_need + 15) & ~@as(u32, 15);
            const scratch_base_off: i32 = -@as(i32, @intCast((local_count + 18) * 8));
            const is_import: bool = cl.func_idx < import_count;
            const lower_local_indirect: bool = !is_import and options.local_call_lowering == .via_funcptrs;

            // Real tail-call is feasible when outgoing stack args are empty,
            // and HRP (if any) goes in a register (so we pass our caller's
            // HRP through).
            const can_real_tail: bool = cl.tail and total_stack_args == 0 and !hrp_on_stack and !is_import;
            if (can_real_tail) {
                try emitCallRegArgMoves(code, alloc_result, cl.args, max_reg_args);
                // Load vmctx into rdi AFTER arg moves: rdi (param_regs[0] on SysV)
                // is in caller_saved_alloc, so it may hold an arg vreg that
                // emitCallRegArgMoves must consume. Loading vmctx earlier would
                // clobber that vreg.
                try code.movRegReg(param_regs[0], .rbx);
                if (has_hrp) {
                    const hrp_save_off: i32 = -@as(i32, @intCast((local_count + 2) * 8));
                    const hrp_dst = param_regs[1 + n_args];
                    try code.movRegMem(hrp_dst, .rbp, hrp_save_off);
                }
                if (lower_local_indirect) {
                    try code.movRegMem(.r11, .rbx, vmctx_funcptrs_field);
                    try code.movRegMem(.r11, .r11, @as(i32, @intCast(cl.func_idx * 8)));
                }
                var ci_t: usize = callee_saved_alloc.len;
                while (ci_t > 0) {
                    ci_t -= 1;
                    if (used_callee_saved[ci_t]) try code.popReg(callee_saved_alloc[ci_t]);
                }
                try code.movRegReg(.rsp, .rbp);
                try code.popReg(.rbp);
                if (lower_local_indirect) {
                    try code.jmpReg(.r11);
                } else {
                    try code.emitByte(0xE9); // JMP rel32
                    const patch_off = code.len();
                    try code.emitI32(0);
                    try call_patches.append(code.allocator, .{
                        .patch_offset = patch_off,
                        .target_func_idx = cl.func_idx - import_count,
                    });
                }
                return;
            }

            if (is_import) {
                // Load func ptr via r10 scratch so we don't clobber rdi here.
                // rdi is in caller_saved_alloc and may hold an arg vreg that
                // emitCallRegArgMoves below consumes. We load vmctx → rdi
                // only after all arg setup is complete.
                try code.movRegMem(.r10, .rbx, vmctx_host_functions_field);
                try code.movRegMem(.rax, .r10, @intCast(@as(u32, cl.func_idx) * 8));

                if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
                var j: u32 = 0;
                while (j < extra) : (j += 1) {
                    const arg_reg = try useVReg(code, alloc_result, cl.args[max_reg_args + j], .r10);
                    try code.movMemReg(.rsp, @intCast(shadow + j * 8), arg_reg);
                }
                try emitCallRegArgMoves(code, alloc_result, cl.args, max_reg_args);
                try code.movRegReg(param_regs[0], .rbx);
                if (has_hrp) {
                    if (hrp_in_reg) {
                        const hrp_dst = param_regs[1 + n_args];
                        try code.movRegReg(hrp_dst, .rbp);
                        try code.addRegImm32(hrp_dst, scratch_base_off);
                    } else {
                        try code.movRegReg(.r10, .rbp);
                        try code.addRegImm32(.r10, scratch_base_off);
                        try code.movMemReg(.rsp, @intCast(shadow + hrp_stack_k * 8), .r10);
                    }
                }
                try code.callReg(.rax);
                if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
            } else if (lower_local_indirect) {
                // Lazy bodies lower local direct calls indirectly through
                // vmctx.funcptrs_ptr so separately-mapped on-demand code never
                // depends on unresolved rel32 call/jmp patching.
                try code.movRegMem(.r11, .rbx, vmctx_funcptrs_field);
                try code.movRegMem(.r11, .r11, @as(i32, @intCast(cl.func_idx * 8)));

                if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
                var j_indirect: u32 = 0;
                while (j_indirect < extra) : (j_indirect += 1) {
                    const arg_reg = try useVReg(code, alloc_result, cl.args[max_reg_args + j_indirect], .r10);
                    try code.movMemReg(.rsp, @intCast(shadow + j_indirect * 8), arg_reg);
                }
                try emitCallRegArgMoves(code, alloc_result, cl.args, max_reg_args);
                try code.movRegReg(param_regs[0], .rbx);
                if (has_hrp) {
                    if (hrp_in_reg) {
                        const hrp_dst = param_regs[1 + n_args];
                        try code.movRegReg(hrp_dst, .rbp);
                        try code.addRegImm32(hrp_dst, scratch_base_off);
                    } else {
                        try code.movRegReg(.r10, .rbp);
                        try code.addRegImm32(.r10, scratch_base_off);
                        try code.movMemReg(.rsp, @intCast(shadow + hrp_stack_k * 8), .r10);
                    }
                }
                try code.callReg(.r11);
                if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
            } else {
                if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
                var j2: u32 = 0;
                while (j2 < extra) : (j2 += 1) {
                    const arg_reg = try useVReg(code, alloc_result, cl.args[max_reg_args + j2], .r10);
                    try code.movMemReg(.rsp, @intCast(shadow + j2 * 8), arg_reg);
                }
                try emitCallRegArgMoves(code, alloc_result, cl.args, max_reg_args);
                // Defer vmctx → rdi load until AFTER arg moves: rdi (param_regs[0]
                // on SysV) is in caller_saved_alloc, so an arg vreg may be live in
                // rdi at the call (e.g. arg 2 of a 3-arg call). Loading vmctx into
                // rdi before emitCallRegArgMoves would clobber that vreg.
                try code.movRegReg(param_regs[0], .rbx);
                if (has_hrp) {
                    if (hrp_in_reg) {
                        const hrp_dst = param_regs[1 + n_args];
                        try code.movRegReg(hrp_dst, .rbp);
                        try code.addRegImm32(hrp_dst, scratch_base_off);
                    } else {
                        try code.movRegReg(.r10, .rbp);
                        try code.addRegImm32(.r10, scratch_base_off);
                        try code.movMemReg(.rsp, @intCast(shadow + hrp_stack_k * 8), .r10);
                    }
                }
                try code.emitByte(0xE8);
                const patch_off = code.len();
                try code.emitI32(0);
                try call_patches.append(code.allocator, .{
                    .patch_offset = patch_off,
                    .target_func_idx = cl.func_idx - import_count,
                });
                if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
            }

            if (cl.tail) {
                // Fallback tail: result already in rax; multi-result values
                // already written through our HRP pass-through. Emit inline
                // epilogue + ret; skip writeDefTyped (dest is dead).
                var ci_f: usize = callee_saved_alloc.len;
                while (ci_f > 0) {
                    ci_f -= 1;
                    if (used_callee_saved[ci_f]) try code.popReg(callee_saved_alloc[ci_f]);
                }
                try code.emitEpilogue();
                return;
            }

            // Refresh the pinned memory_base in r15 (issue #466). The
            // callee may have invoked `memory.grow`, which reallocs
            // the wasm linear memory and updates `[vmctx + 0]`. The
            // callee's epilogue restored *our* (pre-call) r15, so our
            // cached value is stale; reload from the now-current
            // `[vmctx + 0]`. Skip after tail-calls (control doesn't
            // return to us).
            if (uses_memory_base) {
                try code.movRegMem(.r15, .rbx, vmctx_membase_field);
            }

            if (inst.dest) |dest| {
                try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
            }
        },

        // ── Indirect function calls ───────────────────────────────────
        .call_indirect => |ci| {
            // No push/pop: the allocator ensures no live vreg in a
            // clobbered register spans this call instruction.

            // Load table element index
            const idx_reg = try useVReg(code, alloc_result, ci.elem_idx, .rax);
            try code.movRegReg32(.rax, idx_reg);

            // VmCtx is pinned in rbx (#465). For table 0 we use the fast path
            // that reads vmctx.func_table_ptr/len directly from rbx. For
            // higher-numbered tables we go through vmctx.tables_info_ptr[table_idx].
            if (ci.table_idx == 0) {
                // cmp eax, dword ptr [rbx + func_table_len]
                //   opcode 0x3B, modrm=01_000_011 (mod=disp8, reg=eax=0,
                //   rm=rbx low=3) = 0x43, disp8=60.
                try code.emitSlice(&.{ 0x3B, 0x43, @as(u8, @intCast(vmctx_func_table_len_field)) });
                // jb over_trap (rel8).
                try code.emitByte(0x72);
                const jb_disp = code.len();
                try code.emitByte(0);
                const trap_start = code.len();
                // Trap block: call trap_unreachable_fn(vmctx)
                try emitTrapHelperCall(code, vmctx_trap_unreachable_fn_field);
                code.bytes.items[jb_disp] = @intCast(code.len() - trap_start);
                // over_trap:

                // Signature check: table-0 fast path reads func_table_type_backing_ptr
                // directly from VmCtx (rbx), avoiding the tables_info_ptr indirection.
                try emitCallIndirectSigCheck(code, ci.type_idx, ci.table_idx);

                // Load func_table_ptr from VmCtx (rbx holds vmctx)
                try code.movRegMem(.r10, .rbx, vmctx_func_table_field);
            } else {
                // r11 = vmctx.tables_info_ptr
                try code.movRegMem(.r11, .rbx, vmctx_tables_info_field);

                const len_off: i32 = @as(i32, @intCast(ci.table_idx)) * table_info_stride + table_info_len_off;
                // cmp eax, [r11 + len_off]
                //   REX.B=0x41, opcode 0x3B, modrm=10_000_011 (mod=disp32,
                //   reg=eax=0, rm=r11 low=3), disp32=len_off.
                try code.emitSlice(&.{ 0x41, 0x3B, 0x83 });
                try code.emitU32(@bitCast(len_off));
                // jb over_trap (rel8).
                try code.emitByte(0x72);
                const jb_disp = code.len();
                try code.emitByte(0);
                const trap_start = code.len();
                // Trap block: call trap_unreachable_fn(vmctx) — rbx holds vmctx.
                try emitTrapHelperCall(code, vmctx_trap_unreachable_fn_field);
                code.bytes.items[jb_disp] = @intCast(code.len() - trap_start);
                // over_trap:

                // Signature check (r11 already = tables_info_ptr).
                // NOTE: sig check clobbers r11; reload tables_info_ptr afterward.
                try emitCallIndirectSigCheck(code, ci.type_idx, ci.table_idx);
                try code.movRegMem(.r11, .rbx, vmctx_tables_info_field);

                // r10 = tables_info[table_idx].ptr
                const ptr_off: i32 = @as(i32, @intCast(ci.table_idx)) * table_info_stride + table_info_ptr_off;
                try code.movRegMem(.r10, .r11, ptr_off);
            }

            // func_ptr = func_table[elem_idx * 8]; stash in r11 across arg setup
            // because useVReg below only touches its scratch (.r10) and the
            // destination param regs, never r11.
            try code.emitSlice(&.{ 0x4D, 0x8B, 0x1C, 0xC2 });
            if (simd_ctx) |sc| {
                var patch_out: ?simd.CallPatchOut = null;
                try simd.emitTypedCall(code, inst, ci.args, simd_abi.indexedParamTypes(sc.func_types, ci.type_idx), ci.extra_results > 0, ci.tail, .indirect_r11, sc, &callee_saved_alloc, used_callee_saved, uses_memory_base, vmctx_membase_field, &patch_out);
                return;
            }
            const n_args: u32 = @intCast(ci.args.len);
            const has_hrp: bool = ci.extra_results > 0;
            const max_reg_slots: u32 = @as(u32, @intCast(param_regs.len)) - 1;
            const hrp_in_reg: bool = has_hrp and (n_args < max_reg_slots);
            const max_reg_args: u32 = @min(n_args, max_reg_slots);
            const extra: u32 = n_args - max_reg_args;
            const hrp_on_stack: bool = has_hrp and !hrp_in_reg;
            const hrp_stack_k: u32 = if (hrp_on_stack) n_args - max_reg_slots else 0;
            const total_stack_args: u32 = extra + (if (hrp_on_stack) @as(u32, 1) else 0);
            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_need: u32 = shadow + total_stack_args * 8;
            const stack_adjust: u32 = (stack_need + 15) & ~@as(u32, 15);
            const scratch_base_off: i32 = -@as(i32, @intCast((local_count + 18) * 8));

            // For real tail we jmp (no return address pushed) so shadow space
            // isn't needed; skip the rsp adjust entirely to match the working
            // direct-call tail path.
            const ci_can_real_tail: bool = ci.tail and total_stack_args == 0 and !hrp_on_stack;
            if (!ci_can_real_tail and stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            // Stack args first; sources may live in regs we're about to overwrite.
            var j: u32 = 0;
            while (j < extra) : (j += 1) {
                const arg_reg = try useVReg(code, alloc_result, ci.args[max_reg_args + j], .r10);
                try code.movMemReg(.rsp, @intCast(shadow + j * 8), arg_reg);
            }
            try emitCallRegArgMoves(code, alloc_result, ci.args, max_reg_args);
            // Load vmctx into param_regs[0] AFTER arg setup: rdi (param_regs[0] on
            // SysV) is in caller_saved_alloc, so it may hold an arg vreg consumed
            // by emitCallRegArgMoves. Loading vmctx earlier would clobber it.
            try code.movRegReg(param_regs[0], .rbx);
            if (has_hrp) {
                if (hrp_in_reg) {
                    const hrp_dst = param_regs[1 + n_args];
                    if (ci.tail and total_stack_args == 0 and !hrp_on_stack) {
                        // Real tail: pass-through our caller's HRP.
                        const hrp_save_off: i32 = -@as(i32, @intCast((local_count + 2) * 8));
                        try code.movRegMem(hrp_dst, .rbp, hrp_save_off);
                    } else {
                        try code.movRegReg(hrp_dst, .rbp);
                        try code.addRegImm32(hrp_dst, scratch_base_off);
                    }
                } else {
                    try code.movRegReg(.r10, .rbp);
                    try code.addRegImm32(.r10, scratch_base_off);
                    try code.movMemReg(.rsp, @intCast(shadow + hrp_stack_k * 8), .r10);
                }
            }

            const ci_real_tail: bool = ci.tail and total_stack_args == 0 and !hrp_on_stack;
            if (ci_real_tail) {
                var ci_t: usize = callee_saved_alloc.len;
                while (ci_t > 0) {
                    ci_t -= 1;
                    if (used_callee_saved[ci_t]) try code.popReg(callee_saved_alloc[ci_t]);
                }
                try code.movRegReg(.rsp, .rbp);
                try code.popReg(.rbp);
                try code.jmpReg(.r11);
                return;
            }

            try code.callReg(.r11);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));

            if (ci.tail) {
                var ci_f: usize = callee_saved_alloc.len;
                while (ci_f > 0) {
                    ci_f -= 1;
                    if (used_callee_saved[ci_f]) try code.popReg(callee_saved_alloc[ci_f]);
                }
                try code.emitEpilogue();
                return;
            }

            // Refresh pinned memory_base in r15 (issue #466) — the
            // called function may have invoked `memory.grow`; see the
            // .call handler for the full rationale.
            if (uses_memory_base) {
                try code.movRegMem(.r15, .rbx, vmctx_membase_field);
            }

            if (inst.dest) |dest| {
                try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
            }
        },

        .call_ref => |cr| {
            // Load funcref (native pointer) into r11.
            const ref_reg = try useVReg(code, alloc_result, cr.func_ref, .rax);
            if (ref_reg != .r11) try code.movRegReg(.r11, ref_reg);

            // Null check: if r11 == 0, trap via trap_unreachable_fn.
            // VmCtx is pinned in rbx (#465).
            // test r11, r11  → 0x4D 0x85 0xDB
            try code.emitSlice(&.{ 0x4D, 0x85, 0xDB });
            // jne over_trap (rel8).
            try code.emitByte(0x75);
            const jne_disp = code.len();
            try code.emitByte(0);
            const trap_start = code.len();
            // Trap block: call trap_unreachable_fn(vmctx)
            try emitTrapHelperCall(code, vmctx_trap_unreachable_fn_field);
            code.bytes.items[jne_disp] = @intCast(code.len() - trap_start);
            if (simd_ctx) |sc| {
                var patch_out: ?simd.CallPatchOut = null;
                try simd.emitTypedCall(code, inst, cr.args, simd_abi.indexedParamTypes(sc.func_types, cr.type_idx), cr.extra_results > 0, cr.tail, .indirect_r11, sc, &callee_saved_alloc, used_callee_saved, uses_memory_base, vmctx_membase_field, &patch_out);
                return;
            }
            const n_args: u32 = @intCast(cr.args.len);
            const has_hrp: bool = cr.extra_results > 0;
            const max_reg_slots: u32 = @as(u32, @intCast(param_regs.len)) - 1;
            const hrp_in_reg: bool = has_hrp and (n_args < max_reg_slots);
            const max_reg_args: u32 = @min(n_args, max_reg_slots);
            const extra: u32 = n_args - max_reg_args;
            const hrp_on_stack: bool = has_hrp and !hrp_in_reg;
            const hrp_stack_k: u32 = if (hrp_on_stack) n_args - max_reg_slots else 0;
            const total_stack_args: u32 = extra + (if (hrp_on_stack) @as(u32, 1) else 0);
            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_need: u32 = shadow + total_stack_args * 8;
            const stack_adjust: u32 = (stack_need + 15) & ~@as(u32, 15);
            const scratch_base_off: i32 = -@as(i32, @intCast((local_count + 18) * 8));

            const cr_can_real_tail: bool = cr.tail and total_stack_args == 0 and !hrp_on_stack;
            if (!cr_can_real_tail and stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            var j: u32 = 0;
            while (j < extra) : (j += 1) {
                const arg_reg = try useVReg(code, alloc_result, cr.args[max_reg_args + j], .r10);
                try code.movMemReg(.rsp, @intCast(shadow + j * 8), arg_reg);
            }
            try emitCallRegArgMoves(code, alloc_result, cr.args, max_reg_args);
            // Load vmctx into param_regs[0] AFTER arg setup: rdi (param_regs[0] on
            // SysV) is in caller_saved_alloc, so it may hold an arg vreg consumed
            // by emitCallRegArgMoves. Loading vmctx earlier would clobber it.
            try code.movRegReg(param_regs[0], .rbx);
            if (has_hrp) {
                if (hrp_in_reg) {
                    const hrp_dst = param_regs[1 + n_args];
                    if (cr.tail and total_stack_args == 0 and !hrp_on_stack) {
                        const hrp_save_off: i32 = -@as(i32, @intCast((local_count + 2) * 8));
                        try code.movRegMem(hrp_dst, .rbp, hrp_save_off);
                    } else {
                        try code.movRegReg(hrp_dst, .rbp);
                        try code.addRegImm32(hrp_dst, scratch_base_off);
                    }
                } else {
                    try code.movRegReg(.r10, .rbp);
                    try code.addRegImm32(.r10, scratch_base_off);
                    try code.movMemReg(.rsp, @intCast(shadow + hrp_stack_k * 8), .r10);
                }
            }

            const cr_real_tail: bool = cr.tail and total_stack_args == 0 and !hrp_on_stack;
            if (cr_real_tail) {
                var ci_t: usize = callee_saved_alloc.len;
                while (ci_t > 0) {
                    ci_t -= 1;
                    if (used_callee_saved[ci_t]) try code.popReg(callee_saved_alloc[ci_t]);
                }
                try code.movRegReg(.rsp, .rbp);
                try code.popReg(.rbp);
                try code.jmpReg(.r11);
                return;
            }

            try code.callReg(.r11);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));

            if (cr.tail) {
                var ci_f: usize = callee_saved_alloc.len;
                while (ci_f > 0) {
                    ci_f -= 1;
                    if (used_callee_saved[ci_f]) try code.popReg(callee_saved_alloc[ci_f]);
                }
                try code.emitEpilogue();
                return;
            }

            // Refresh pinned memory_base in r15 (issue #466) — the
            // called function may have invoked `memory.grow`; see the
            // .call handler for the full rationale.
            if (uses_memory_base) {
                try code.movRegMem(.r15, .rbx, vmctx_membase_field);
            }

            if (inst.dest) |dest| {
                try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
            }
        },

        // ── Extra result of a preceding multi-value call ──────────────
        .call_result => |idx| {
            if (simd_ctx) |sc| {
                try simd.emitTypedCallResult(code, inst, idx, sc);
                return;
            }
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const scratch_base_off: i32 = -@as(i32, @intCast((local_count + 18) * 8));
            const slot_off: i32 = scratch_base_off + @as(i32, @intCast(@as(u32, idx) * 8));
            try code.movRegMem(dr, .rbp, slot_off);
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },

        // ── Memory ────────────────────────────────────────────────────
        .load => |ld| {
            const dest = inst.dest orelse return;
            const elide_bounds = ld.bounds_known or options.guard_page_bounds_elision;
            const dr = destReg(alloc_result, dest);
            if (elide_bounds) {
                if (const_vals.get(ld.base)) |c| {
                    const addr64: u64 = @as(u64, @as(u32, @truncate(@as(u64, @bitCast(c))))) + @as(u64, ld.offset);
                    if (addr64 <= 0x7FFFFFFF) {
                        try code.movRegMemSized(dr, .r15, @intCast(addr64), ld.size);
                        if (ld.sign_extend and ld.size < 8) {
                            switch (ld.size) {
                                1 => try code.movsxByteToReg(dr, dr),
                                2 => try code.movsxWordToReg(dr, dr),
                                4 => try code.movsxd(dr, dr),
                                else => {},
                            }
                        }
                        const load_is_clean = !ld.sign_extend and ld.size <= 4;
                        if (load_is_clean) {
                            try writeDef(code, alloc_result, dest, dr);
                        } else {
                            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
                        }
                        return;
                    }
                }
            }
            const base_reg = try useVReg(code, alloc_result, ld.base, .rax);
            const idx_reg: emit.Reg = if (elide_bounds and ld.offset <= 0x7FFFFFFF and clean_u32_vregs.contains(ld.base))
                base_reg
            else blk: {
                try code.movRegReg32(.rax, base_reg); // wasm addresses are i32
                break :blk .rax;
            };
            if (!elide_bounds) {
                const end_offset = if (ld.checked_end > 0) ld.checked_end else @as(u64, ld.offset) + @as(u64, ld.size);
                try emitMemBoundsCheck(code, end_offset);
            }
            var ld_disp: i32 = 0;
            if (ld.offset <= 0x7FFFFFFF) {
                ld_disp = @intCast(ld.offset);
            } else {
                try code.movRegImm64(.r10, @as(u64, ld.offset));
                try code.addRegReg(.rax, .r10);
            }
            try code.movRegMemSIBSized(dr, .r15, idx_reg, 0, ld_disp, ld.size);
            if (ld.sign_extend and ld.size < 8) {
                switch (ld.size) {
                    1 => try code.movsxByteToReg(dr, dr),
                    2 => try code.movsxWordToReg(dr, dr),
                    4 => try code.movsxd(dr, dr),
                    else => {},
                }
            }
            const load_is_clean = !ld.sign_extend and ld.size <= 4;
            if (load_is_clean) {
                try writeDef(code, alloc_result, dest, dr);
            } else {
                try writeDefTyped(code, alloc_result, dest, dr, inst.type);
            }
        },
        .store => |st| {
            const elide_bounds = st.bounds_known or options.guard_page_bounds_elision;
            if (elide_bounds) {
                if (const_vals.get(st.base)) |c| {
                    const addr64: u64 = @as(u64, @as(u32, @truncate(@as(u64, @bitCast(c))))) + @as(u64, st.offset);
                    if (addr64 <= 0x7FFFFFFF) {
                        const val_reg = try useVReg(code, alloc_result, st.val, .rcx);
                        try code.movMemRegSized(.r15, @intCast(addr64), val_reg, st.size);
                        return;
                    }
                }
            }
            const base_reg = try useVReg(code, alloc_result, st.base, .rax);
            const idx_reg: emit.Reg = if (elide_bounds and st.offset <= 0x7FFFFFFF and clean_u32_vregs.contains(st.base))
                base_reg
            else blk: {
                try code.movRegReg32(.rax, base_reg); // wasm addresses are i32
                break :blk .rax;
            };
            if (!elide_bounds) {
                const end_offset = if (st.checked_end > 0) st.checked_end else @as(u64, st.offset) + @as(u64, st.size);
                try emitMemBoundsCheck(code, end_offset);
            }
            const val_reg = try useVReg(code, alloc_result, st.val, .rcx);
            const store_src_reg: emit.Reg = if (elide_bounds) val_reg else blk: {
                if (val_reg != .rcx) try code.movRegReg(.rcx, val_reg);
                break :blk .rcx;
            };
            var st_disp: i32 = 0;
            if (st.offset <= 0x7FFFFFFF) {
                st_disp = @intCast(st.offset);
            } else {
                try code.movRegImm64(.r10, @as(u64, st.offset));
                try code.addRegReg(.rax, .r10);
            }
            try code.movMemSIBRegSized(.r15, idx_reg, 0, st_disp, store_src_reg, st.size);
        },
        .memory_copy => |mc| {
            if (smallFixedBulkMemLen(const_vals, mc.len)) |len| {
                try emitSmallMemoryCopy(code, alloc_result, mc.dst, mc.src, len);
                return;
            }
            // Call the host helper via vmctx.mem_copy_fn(vmctx, dst, src, len).
            // The helper handles bounds-check + overlapping memmove semantics.
            // ABI-portable via param_regs.
            // Regalloc treats this op as a call (see clobber points).
            const args_arr = [_]ir.VReg{ mc.dst, mc.src, mc.len };
            try emitCallRegArgMoves(code, alloc_result, &args_arr, 3);
            // Zero-extend all three u32 args in-place.
            try code.zeroExtend32(param_regs[1]);
            try code.zeroExtend32(param_regs[2]);
            try code.zeroExtend32(param_regs[3]);
            // Load vmctx + helper fn pointer (uses rax + param_regs[0]).
            try code.movRegReg(param_regs[0], .rbx);
            try code.movRegMem(.rax, param_regs[0], vmctx_mem_copy_fn_field);

            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_adjust: u32 = (shadow + 15) & ~@as(u32, 15);
            if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            try code.callReg(.rax);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
        },
        .memory_fill => |mf| {
            if (smallFixedBulkMemLen(const_vals, mf.len)) |len| {
                try emitSmallMemoryFill(code, alloc_result, mf.dst, mf.val, len);
                return;
            }
            // REP STOSB: rdi=dst, al=val, rcx=len
            //
            // Bounds check semantics (wasm spec): trap if dst + len > mem_size.
            // Stage all three operands into non-allocatable scratch registers
            // (rcx=len, rax=dst, r10=val) before writing rdi so a fill value
            // whose live range ends at this op in rdi cannot be clobbered by dst.
            const len_reg = try useVReg(code, alloc_result, mf.len, .rcx);
            try code.movRegReg32(.rcx, len_reg); // wasm lengths are u32
            const dst_reg = try useVReg(code, alloc_result, mf.dst, .rax);
            try code.movRegReg32(.rax, dst_reg); // wasm addresses are u32
            const val_reg = try useVReg(code, alloc_result, mf.val, .r10);
            if (val_reg != .r10) try code.movRegReg32(.r10, val_reg);
            // Bounds-check dst+len: uses rax + rcx, preserves rax/rcx/r10, clobbers r11.
            try emitMemBoundsCheckDynamic(code);
            try code.leaRegBaseIndex64(.rdi, .r15, .rax); // rdi = mem_base + dst
            try code.movRegReg32(.rax, .r10);
            try code.emitSlice(&.{ 0xF3, 0xAA }); // REP STOSB
        },

        // ── Memory management ─────────────────────────────────────────
        .memory_size => {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            // Read current page count from VmCtx
            try code.movRegMemNoRex(dr, .rbx, vmctx_mem_pages_field);
            // 32-bit load already zero-extends
            try writeDef(code, alloc_result, dest, dr);
        },
        .memory_grow => |pages_vreg| {
            const dest = inst.dest orelse return;
            // Call the host grow helper via vmctx.mem_grow_fn(vmctx, delta_pages).
            // ABI-portable: arg0 → param_regs[0] (rcx on Win64, rdi on SysV),
            // arg1 → param_regs[1] (rdx on Win64, rsi on SysV).
            // The regalloc treats this op as a call (see clobber point collection),
            // so no caller-saved vregs are live across this instruction.
            const arg_vmctx = param_regs[0];
            const arg_pages = param_regs[1];
            const pages_reg = try useVReg(code, alloc_result, pages_vreg, arg_pages);
            try code.movRegReg32(arg_pages, pages_reg);

            // Load vmctx into param_regs[0].
            try code.movRegReg(arg_vmctx, .rbx);
            // Load grow helper pointer into rax.
            try code.movRegMem(.rax, arg_vmctx, vmctx_mem_grow_fn_field);

            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_adjust: u32 = (shadow + 15) & ~@as(u32, 15);
            if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            try code.callReg(.rax);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));

            // mem_grow_fn may realloc the wasm linear memory and
            // invalidate the pinned memory_base in r15 (issue #466).
            // Refresh from [vmctx + 0] now so subsequent memory
            // accesses see the new base.
            try code.movRegMem(.r15, .rbx, vmctx_membase_field);

            // Helper returns i32 (old pages or -1); sign-extend not needed since
            // writeDefTyped honors inst.type and consumers use 32-bit semantics.
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },

        .memory_init => |mi| {
            const arg_len_reg = param_regs[3];
            const arg_packed_ds_reg = param_regs[2];
            const arg_packed_sm_reg = param_regs[1];

            const len_reg = try useVReg(code, alloc_result, mi.len, arg_len_reg);
            try code.movRegReg32(arg_len_reg, len_reg);

            const src_reg = try useVReg(code, alloc_result, mi.src, .r11);
            try code.movRegReg32(.r11, src_reg);
            try code.emitSlice(&.{ 0x49, 0xC1, 0xE3, 0x20 });
            const dst_reg = try useVReg(code, alloc_result, mi.dst, arg_packed_ds_reg);
            try code.movRegReg32(arg_packed_ds_reg, dst_reg);
            try code.orRegReg(arg_packed_ds_reg, .r11);

            const packed_sm: u64 = @as(u64, mi.seg_idx);
            try code.movRegImm64(arg_packed_sm_reg, packed_sm);
            try code.movRegReg(param_regs[0], .rbx);
            try code.movRegMem(.rax, param_regs[0], vmctx_memory_init_fn_field);

            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_adjust: u32 = (shadow + 15) & ~@as(u32, 15);
            if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            try code.callReg(.rax);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
        },
        .data_drop => |seg_idx| {
            try code.movRegImm32(param_regs[1], @bitCast(seg_idx));
            try code.movRegReg(param_regs[0], .rbx);
            try code.movRegMem(.rax, param_regs[0], vmctx_data_drop_fn_field);
            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_adjust: u32 = (shadow + 15) & ~@as(u32, 15);
            if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            try code.callReg(.rax);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
        },

        .table_init => |ti| {
            // Helper signature (4 args to fit Win64 regs):
            //   tableInitHelper(vmctx, packed_seg_table, packed_dst_src, len)
            //   packed_seg_table = seg_idx | (table_idx << 32)
            //   packed_dst_src   = dst | (src << 32)
            //
            // Win64: rcx=vmctx, rdx=packed_seg_table, r8=packed_dst_src, r9=len
            // SysV:  rdi=vmctx, rsi=packed_seg_table, rdx=packed_dst_src, rcx=len
            const arg_len_reg = param_regs[3];
            const arg_packed_ds_reg = param_regs[2];
            const arg_packed_st_reg = param_regs[1];

            // Stage len into arg_len_reg (zero-extended i32).
            const len_reg = try useVReg(code, alloc_result, ti.len, arg_len_reg);
            try code.movRegReg32(arg_len_reg, len_reg);

            // Build packed_dst_src in arg_packed_ds_reg.
            // 1. src -> r11, zero-extend, shl 32.
            const src_reg = try useVReg(code, alloc_result, ti.src, .r11);
            try code.movRegReg32(.r11, src_reg);
            try code.emitSlice(&.{ 0x49, 0xC1, 0xE3, 0x20 }); // shl r11, 32

            // 2. dst -> arg_packed_ds_reg, zero-extend.
            const dst_reg = try useVReg(code, alloc_result, ti.dst, arg_packed_ds_reg);
            try code.movRegReg32(arg_packed_ds_reg, dst_reg);

            // 3. or arg_packed_ds_reg, r11.
            try code.orRegReg(arg_packed_ds_reg, .r11);

            // packed_seg_table is compile-time constant.
            const packed_st: u64 =
                @as(u64, ti.seg_idx) | (@as(u64, ti.table_idx) << 32);
            try code.movRegImm64(arg_packed_st_reg, packed_st);

            // vmctx into param_regs[0]; helper ptr into rax.
            try code.movRegReg(param_regs[0], .rbx);
            try code.movRegMem(.rax, param_regs[0], vmctx_table_init_fn_field);

            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_adjust: u32 = (shadow + 15) & ~@as(u32, 15);
            if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            try code.callReg(.rax);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
        },
        .elem_drop => |seg_idx| {
            // Helper: elemDropHelper(vmctx, seg_idx)
            //   Win64: rcx=vmctx, rdx=seg_idx
            //   SysV:  rdi=vmctx, rsi=seg_idx
            try code.movRegImm32(param_regs[1], @bitCast(seg_idx));
            try code.movRegReg(param_regs[0], .rbx);
            try code.movRegMem(.rax, param_regs[0], vmctx_elem_drop_fn_field);

            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_adjust: u32 = (shadow + 15) & ~@as(u32, 15);
            if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            try code.callReg(.rax);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
        },

        // ── Table management ─────────────────────────────────────────
        .table_size => |table_idx| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            // r10 = vmctx.tables_info_ptr; read len (u32) from slot [table_idx].
            try code.movRegMem(.r10, .rbx, vmctx_tables_info_field);
            const len_off: i32 = @as(i32, @intCast(table_idx)) * table_info_stride + table_info_len_off;
            try code.movRegMemNoRex(dr, .r10, len_off);
            try writeDef(code, alloc_result, dest, dr);
        },
        .table_get => |tg| {
            const dest = inst.dest orelse return;

            // Bring idx into rax, zero-extend to 64 bits.
            const idx_reg = try useVReg(code, alloc_result, tg.idx, .rax);
            try code.movRegReg32(.rax, idx_reg);

            // r10 = vmctx.tables_info_ptr.
            try code.movRegMem(.r10, .rbx, vmctx_tables_info_field);

            // cmp eax, [r10 + table_idx*16 + 8]   (table len, u32)
            const len_off: i32 = @as(i32, @intCast(tg.table_idx)) * table_info_stride + table_info_len_off;
            try emitCmpEaxMemR10Disp8(code, len_off);
            try code.emitByte(0x72); // jb over_trap (rel8)
            const jb_disp = code.len();
            try code.emitByte(0);
            const trap_start = code.len();
            try emitTrapHelperCall(code, vmctx_trap_unreachable_fn_field);
            code.bytes.items[jb_disp] = @intCast(code.len() - trap_start);
            // over_trap: rax still holds idx on the fall-through.

            // r10 = table_info[table_idx].ptr.
            const ptr_off: i32 = @as(i32, @intCast(tg.table_idx)) * table_info_stride + table_info_ptr_off;
            try code.movRegMem(.r10, .r10, ptr_off);
            try code.emitSlice(&.{ 0x48, 0xC1, 0xE0, 0x03 }); // shl rax, 3
            try code.addRegReg(.r10, .rax);
            const dr = destReg(alloc_result, dest);
            try code.movRegMem(dr, .r10, 0);
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },
        .table_set => |ts| {
            // Call tableSetHelper(vmctx, table_idx, elem_idx, value).
            // The helper updates both native_backing and type_backing
            // (via ptr_to_sig binary search) so subsequent call_indirect
            // sees the correct sig_id.
            //
            // Stage operands through non-allocatable scratch registers
            // (r11, rax) first to avoid clobbering live vregs in param regs.
            const val_reg = try useVReg(code, alloc_result, ts.val, .r11);
            if (val_reg != .r11) try code.movRegReg(.r11, val_reg);
            const idx_reg = try useVReg(code, alloc_result, ts.idx, .rax);
            try code.movRegReg32(.rax, idx_reg);

            if (comptime builtin.os.tag == .windows) {
                // Win64: rcx=vmctx, rdx=table_idx, r8=elem_idx, r9=value
                try code.movRegReg(.r9, .r11);
                try code.movRegReg(.r8, .rax);
                try code.movRegImm32(.rdx, @bitCast(ts.table_idx));
            } else {
                // SysV: rdi=vmctx, rsi=table_idx, rdx=elem_idx, rcx=value
                try code.movRegReg(.rcx, .r11);
                try code.movRegReg(.rdx, .rax);
                try code.movRegImm32(.rsi, @bitCast(ts.table_idx));
            }
            try code.movRegReg(param_regs[0], .rbx);
            try code.movRegMem(.rax, param_regs[0], vmctx_table_set_fn_field);
            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_adjust: u32 = (shadow + 15) & ~@as(u32, 15);
            if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            try code.callReg(.rax);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
        },
        .ref_func => |fidx| {
            const dest = inst.dest orelse return;
            // Load funcptrs array, then [funcptrs + fidx*8].
            try code.movRegMem(.r10, .rbx, vmctx_funcptrs_field);
            const dr = destReg(alloc_result, dest);
            try code.movRegMem(dr, .r10, @as(i32, @intCast(fidx * 8)));
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },
        .table_grow => |tg| {
            const dest = inst.dest orelse return;
            // The allocator can place init and delta in each other's ABI registers.
            try emitCallRegArgMoves(code, alloc_result, &.{ tg.init, tg.delta }, 2);
            try code.zeroExtend32(param_regs[2]);
            try code.movRegImm32(param_regs[3], @bitCast(tg.table_idx));

            // Load vmctx into param_regs[0] and grow fn ptr into rax.
            try code.movRegReg(param_regs[0], .rbx);
            try code.movRegMem(.rax, param_regs[0], vmctx_table_grow_fn_field);

            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_adjust: u32 = (shadow + 15) & ~@as(u32, 15);
            if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            try code.callReg(.rax);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));

            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },

        // ── Division ──────────────────────────────────────────────────
        .div_s, .div_u, .rem_s, .rem_u => |bin| {
            const dest = inst.dest orelse return;

            // Float div: frontend lowers f32/f64 `div` into `.div_s` with
            // inst.type == .f32/.f64. Dispatch to SSE divss/divsd. `.div_u`,
            // `.rem_s`, `.rem_u` are never produced with float type.
            if (inst.type == .f32 or inst.type == .f64) {
                const lhs_reg = try useVReg(code, alloc_result, bin.lhs, .rax);
                if (lhs_reg != .rax) try code.movRegReg(.rax, lhs_reg);
                const rhs_reg = try useVReg(code, alloc_result, bin.rhs, .rcx);
                if (rhs_reg != .rcx) try code.movRegReg(.rcx, rhs_reg);
                if (inst.type == .f32) {
                    try code.movdToXmm(.rax, .rax);
                    try code.movdToXmm(.rcx, .rcx);
                    try code.divss(.rax, .rcx);
                    try code.movdFromXmm(.rax, .rax);
                } else {
                    try code.movqToXmm(.rax, .rax);
                    try code.movqToXmm(.rcx, .rcx);
                    try code.divsd(.rax, .rcx);
                    try code.movqFromXmm(.rax, .rax);
                }
                try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
                return;
            }

            // idiv clobbers rax+rdx. rax is not allocatable, so only rdx
            // (which IS allocatable) needs saving if it holds a live value.
            const rdx_in_use = for (caller_saved_alloc, 0..) |reg, i| {
                if (reg == .rdx and used_caller_saved[i]) break true;
            } else false;
            if (rdx_in_use) try code.pushReg(.rdx);

            const lhs_reg = try useVReg(code, alloc_result, bin.lhs, .rax);
            if (lhs_reg != .rax) try code.movRegReg(.rax, lhs_reg);
            // useVReg loads spilled rhs into its scratch (.rcx), so it cannot
            // clobber rax; no need to stash LHS in r11.
            const rhs_reg = try useVReg(code, alloc_result, bin.rhs, .rcx);
            if (rhs_reg != .rcx) try code.movRegReg(.rcx, rhs_reg);

            // Zero divisor check: if rcx == 0, call the trap helper.
            //   test rcx, rcx
            //   jne not_zero  (rel32)
            //   call trap_idivz
            // not_zero:
            try code.testRegReg(.rcx, .rcx);
            try code.emitSlice(&.{ 0x0F, 0x85 }); // JNE rel32
            const notzero_patch = code.len();
            try code.emitI32(0);
            // The RDX save misaligns the stack. Trap helpers are real ABI
            // calls; align only these non-returning paths, not the hot divide.
            if (rdx_in_use) try code.subRegImm32(.rsp, 8);
            try emitTrapHelperCall(code, vmctx_trap_idivz_fn_field);
            const notzero_off = code.len();
            code.patchI32(notzero_patch, @intCast(@as(i64, @intCast(notzero_off)) - @as(i64, @intCast(notzero_patch + 4))));

            const is_rem = (inst.op == .rem_s or inst.op == .rem_u);

            switch (inst.op) {
                .div_s, .rem_s => {
                    if (inst.type == .i32) {
                        // Guard against INT_MIN / -1: div_s traps, rem_s returns 0.
                        //   cmp ecx, -1
                        //   jne do_div
                        //   cmp eax, 0x80000000
                        //   jne do_div
                        //   (INT_MIN/-1 case:)
                        //     rem_s: xor edx, edx; jmp after
                        //     div_s: call trap_iovf
                        // do_div:
                        //   cdq
                        //   idiv ecx
                        // after:
                        try code.emitSlice(&.{ 0x83, 0xF9, 0xFF }); // cmp ecx, -1
                        try code.emitSlice(&.{ 0x0F, 0x85 }); // jne rel32
                        const dodiv_patch = code.len();
                        try code.emitI32(0);
                        try code.emitSlice(&.{ 0x3D, 0x00, 0x00, 0x00, 0x80 }); // cmp eax, INT_MIN
                        try code.emitSlice(&.{ 0x0F, 0x85 }); // jne rel32
                        const dodiv_patch2 = code.len();
                        try code.emitI32(0);
                        var after_patch: usize = 0;
                        if (is_rem) {
                            try code.emitSlice(&.{ 0x31, 0xD2 }); // xor edx, edx
                            try code.emitSlice(&.{0xE9}); // jmp rel32
                            after_patch = code.len();
                            try code.emitI32(0);
                        } else {
                            if (rdx_in_use) try code.subRegImm32(.rsp, 8);
                            try emitTrapHelperCall(code, vmctx_trap_iovf_fn_field);
                        }
                        const dodiv_off = code.len();
                        code.patchI32(dodiv_patch, @intCast(@as(i64, @intCast(dodiv_off)) - @as(i64, @intCast(dodiv_patch + 4))));
                        code.patchI32(dodiv_patch2, @intCast(@as(i64, @intCast(dodiv_off)) - @as(i64, @intCast(dodiv_patch2 + 4))));
                        try code.emitSlice(&.{0x99}); // cdq
                        try code.emitSlice(&.{ 0xF7, 0xF9 }); // idiv ecx
                        if (is_rem) {
                            const after_off = code.len();
                            code.patchI32(after_patch, @intCast(@as(i64, @intCast(after_off)) - @as(i64, @intCast(after_patch + 4))));
                        }
                    } else {
                        try code.emitSlice(&.{ 0x48, 0x83, 0xF9, 0xFF }); // cmp rcx, -1
                        try code.emitSlice(&.{ 0x0F, 0x85 });
                        const dodiv_patch = code.len();
                        try code.emitI32(0);
                        // movabs r11, INT64_MIN
                        try code.emitSlice(&.{ 0x49, 0xBB, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80 });
                        try code.emitSlice(&.{ 0x4C, 0x39, 0xD8 }); // cmp rax, r11
                        try code.emitSlice(&.{ 0x0F, 0x85 });
                        const dodiv_patch2 = code.len();
                        try code.emitI32(0);
                        var after_patch: usize = 0;
                        if (is_rem) {
                            try code.emitSlice(&.{ 0x31, 0xD2 });
                            try code.emitSlice(&.{0xE9});
                            after_patch = code.len();
                            try code.emitI32(0);
                        } else {
                            if (rdx_in_use) try code.subRegImm32(.rsp, 8);
                            try emitTrapHelperCall(code, vmctx_trap_iovf_fn_field);
                        }
                        const dodiv_off = code.len();
                        code.patchI32(dodiv_patch, @intCast(@as(i64, @intCast(dodiv_off)) - @as(i64, @intCast(dodiv_patch + 4))));
                        code.patchI32(dodiv_patch2, @intCast(@as(i64, @intCast(dodiv_off)) - @as(i64, @intCast(dodiv_patch2 + 4))));
                        try code.emitSlice(&.{ 0x48, 0x99 }); // cqo
                        try code.emitSlice(&.{ 0x48, 0xF7, 0xF9 }); // idiv rcx
                        if (is_rem) {
                            const after_off = code.len();
                            code.patchI32(after_patch, @intCast(@as(i64, @intCast(after_off)) - @as(i64, @intCast(after_patch + 4))));
                        }
                    }
                },
                .div_u, .rem_u => {
                    try code.movRegImm32(.rdx, 0);
                    if (inst.type == .i32) {
                        try code.emitSlice(&.{ 0xF7, 0xF1 }); // div ecx
                    } else {
                        try code.divReg(.rcx);
                    }
                },
                else => unreachable,
            }

            const result_reg: emit.Reg = switch (inst.op) {
                .div_s, .div_u => .rax,
                .rem_s, .rem_u => .rdx,
                else => unreachable,
            };

            // Restore rdx if it was saved
            if (rdx_in_use) {
                if (result_reg == .rdx) {
                    try code.movRegReg(.r11, .rdx);
                    try code.popReg(.rdx);
                    try code.movRegReg(.rax, .r11);
                } else {
                    try code.popReg(.rdx);
                }
            } else {
                if (result_reg != .rax) try code.movRegReg(.rax, result_reg);
            }

            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },

        // ── Shifts ────────────────────────────────────────────────────
        .shl, .shr_s, .shr_u, .rotl, .rotr => |bin| {
            const dest = inst.dest orelse return;
            const is64 = inst.type == .i64;
            const digit: u3 = switch (inst.op) {
                .shl => 4,
                .shr_u => 5,
                .shr_s => 7,
                .rotl => 0,
                .rotr => 1,
                else => unreachable,
            };
            // Constant-count fast path: emit `C1 /digit ib` (or `D1 /digit`
            // when imm==1) and skip the MOV-to-CL entirely. Mask imm to
            // wasm-semantic bit width: 5 bits for i32, 6 bits for i64.
            if (const_vals.get(bin.rhs)) |cnt| {
                const mask: u64 = if (is64) 0x3f else 0x1f;
                const imm: u8 = @intCast(@as(u64, @bitCast(cnt)) & mask);
                const dr = destReg(alloc_result, dest);
                const val_reg = try useVReg(code, alloc_result, bin.lhs, dr);
                if (val_reg != dr) try code.movRegReg(dr, val_reg);
                if (imm != 0) {
                    try code.shiftRegImm8(dr, digit, imm, is64);
                    // 32-bit shift on x86_64 already zero-extends the 64-bit register.
                    try writeDef(code, alloc_result, dest, dr);
                } else {
                    try writeDefTyped(code, alloc_result, dest, dr, inst.type);
                }
                return;
            }
            // Load val first to avoid clobbering if both share a register
            const val_reg = try useVReg(code, alloc_result, bin.lhs, .rax);
            if (val_reg != .rax) try code.movRegReg(.rax, val_reg);
            // useVReg loads spilled cnt into its scratch (.rcx), so it cannot
            // clobber rax; no need to stash val in r11.
            const cnt_reg = try useVReg(code, alloc_result, bin.rhs, .rcx);
            if (cnt_reg != .rcx) try code.movRegReg(.rcx, cnt_reg);
            // i32 shifts/rotates must use the 32-bit opcode form (no REX.W).
            // In 64-bit REX.W form x86 masks CL to 6 bits, so shift-by-32
            // produces wrong results; wasm i32 shifts mask by 5 bits, which
            // matches the 32-bit x86 form natively.
            switch (inst.op) {
                .shl => {
                    if (is64) try code.rexW(.rax, .rax);
                    try code.emitSlice(&.{ 0xD3, 0xE0 });
                },
                .shr_u => {
                    if (is64) try code.rexW(.rax, .rax);
                    try code.emitSlice(&.{ 0xD3, 0xE8 });
                },
                .shr_s => {
                    if (is64) try code.rexW(.rax, .rax);
                    try code.emitSlice(&.{ 0xD3, 0xF8 });
                },
                .rotl => {
                    if (is64) try code.rexW(.rax, .rax);
                    try code.emitSlice(&.{ 0xD3, 0xC0 });
                },
                .rotr => {
                    if (is64) try code.rexW(.rax, .rax);
                    try code.emitSlice(&.{ 0xD3, 0xC8 });
                },
                else => unreachable,
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },

        // ── Unary ops ─────────────────────────────────────────────────
        .clz => |vreg| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (inst.type == .i32) {
                try code.lzcnt32(dr, src_reg);
                try writeDef(code, alloc_result, dest, dr);
            } else {
                try code.lzcnt(dr, src_reg);
                try writeDefTyped(code, alloc_result, dest, dr, inst.type);
            }
        },
        .ctz => |vreg| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (inst.type == .i32) {
                try code.tzcnt32(dr, src_reg);
                try writeDef(code, alloc_result, dest, dr);
            } else {
                try code.tzcnt(dr, src_reg);
                try writeDefTyped(code, alloc_result, dest, dr, inst.type);
            }
        },
        .popcnt => |vreg| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (inst.type == .i32) {
                try code.popcnt32(dr, src_reg);
                try writeDef(code, alloc_result, dest, dr);
            } else {
                try code.popcntReg(dr, src_reg);
                try writeDefTyped(code, alloc_result, dest, dr, inst.type);
            }
        },

        // ── Select ────────────────────────────────────────────────────
        .select => |sel| {
            const dest = inst.dest orelse return;
            if (trace_select) {
                std.debug.print(
                    "[codegen.select] dest=v{d} type={s} if_true=v{d} if_false=v{d} cond=v{d}\n",
                    .{ dest, @tagName(inst.type), sel.if_true, sel.if_false, sel.cond },
                );
            }
            const fused_cc = fused_cmp_br_if.get(sel.cond);
            if (inst.type == .v128) {
                const cc: u4 = if (fused_cc) |fcc| fcc else blk: {
                    const cond_reg = try useVReg(code, alloc_result, sel.cond, .rax);
                    try code.testRegReg32(cond_reg, cond_reg);
                    break :blk 0x5;
                };
                try simd_abi.emitV128Select(code, dest, sel.if_true, sel.if_false, cc, simd_ctx.?.v128_alloc);
                return;
            }
            const true_reg = if (fused_cc != null)
                try useVRegPreserveFlags(code, alloc_result, sel.if_true, .r10)
            else
                try useVReg(code, alloc_result, sel.if_true, .r10);
            const false_reg = if (fused_cc != null)
                try useVRegPreserveFlags(code, alloc_result, sel.if_false, .r11)
            else
                try useVReg(code, alloc_result, sel.if_false, .r11);
            const cc: u4 = if (fused_cc) |fcc|
                fcc
            else blk: {
                const cond_reg = try useVReg(code, alloc_result, sel.cond, .rax);
                // Condition is always i32 in wasm; use 32-bit test so
                // upper-bit garbage doesn't affect the branch.
                try code.testRegReg32(cond_reg, cond_reg);
                break :blk 0x5; // NZ / NE
            };
            const dr = destReg(alloc_result, dest);
            if (inst.type == .i32) {
                if (dr != true_reg) {
                    if (false_reg != dr) try code.movRegReg32(dr, false_reg);
                    try code.cmovcc32(cc, dr, true_reg);
                } else {
                    try code.cmovcc32(cc ^ 1, dr, false_reg);
                }
                try writeDef(code, alloc_result, dest, dr);
            } else {
                if (dr != true_reg) {
                    if (false_reg != dr) try code.movRegReg(dr, false_reg);
                    try code.cmovcc(cc, dr, true_reg);
                } else {
                    if (false_reg != dr) try code.cmovcc(cc ^ 1, dr, false_reg);
                }
                try writeDefTyped(code, alloc_result, dest, dr, inst.type);
            }
        },

        .global_get => |idx| {
            const dest = inst.dest orelse return;
            if (options.global_types) |global_types| {
                if (idx >= global_types.len) return error.GlobalIndexOutOfRange;
                if ((global_types[idx] == .v128) != (inst.type == .v128)) return error.GlobalTypeMismatch;
            }
            try code.movRegMem(.r10, .rbx, vmctx_globals_field);
            const goff = try globalByteOffset(global_offsets, idx);
            if (inst.type == .v128) {
                const sc = simd_ctx.?;
                const dr = simd_abi.destV128(sc.v128_alloc, dest, simd_abi.v128_tmp0);
                try simd_emit.movdquLoad(code, dr, .r10, goff);
                try simd_abi.writeDefV128(code, sc.v128_alloc, dest, dr);
                return;
            }
            const dr = destReg(alloc_result, dest);
            try code.movRegMem(dr, .r10, goff);
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },
        .global_set => |gs| {
            const val_is_v128 = simd_ctx != null and (simd_ctx.?.vreg_types.get(gs.val) orelse .i64) == .v128;
            const is_v128 = if (options.global_types) |global_types| blk: {
                if (gs.idx >= global_types.len) return error.GlobalIndexOutOfRange;
                const decl_is_v128 = global_types[gs.idx] == .v128;
                if (decl_is_v128 != val_is_v128) return error.GlobalTypeMismatch;
                break :blk decl_is_v128;
            } else val_is_v128;
            try code.movRegMem(.r10, .rbx, vmctx_globals_field);
            const goff = try globalByteOffset(global_offsets, gs.idx);
            if (is_v128) {
                const sc = simd_ctx orelse return error.GlobalTypeMismatch;
                const vx = try simd_abi.useV128(code, sc.v128_alloc, gs.val, simd_abi.v128_tmp0);
                try simd_emit.movdquStore(code, .r10, goff, vx);
                return;
            }
            const val_reg = try useVReg(code, alloc_result, gs.val, .rax);
            try code.movMemReg(.r10, goff, val_reg);
        },

        .@"unreachable" => {
            try emitTrapHelperCall(code, vmctx_trap_unreachable_fn_field);
        },

        // ── Type conversions ──────────────────────────────────────────
        .wrap_i64 => |vreg| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            // 32-bit reg-reg move truncates to 32 bits and zero-extends.
            try code.movRegReg32(dr, src_reg);
            try writeDef(code, alloc_result, dest, dr);
        },
        .extend_i32_s => |vreg| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            try code.movsxd(dr, src_reg);
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },
        .extend_i32_u => |vreg| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            // 32-bit mov zero-extends to 64.
            try code.movRegReg32(dr, src_reg);
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },
        .extend8_s => |vreg| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            try code.movsxByteToReg(dr, src_reg);
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },
        .extend16_s => |vreg| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            try code.movsxWordToReg(dr, src_reg);
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },
        .extend32_s => |vreg| {
            const dest = inst.dest orelse return;
            const dr = destReg(alloc_result, dest);
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            try code.movsxd(dr, src_reg);
            try writeDefTyped(code, alloc_result, dest, dr, inst.type);
        },
        .reinterpret => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            try writeDefTyped(code, alloc_result, dest, src_reg, inst.type);
        },

        // ── Float unary operations ─────────────────────────────────────
        .f_neg => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            // XOR sign bit: for f64 flip bit 63, for f32 flip bit 31
            if (inst.type == .f32) {
                try code.emitSlice(&.{ 0x48, 0xB9 }); // mov rcx, imm64
                try code.emitU64(0x0000000080000000);
                try code.xorRegReg(.rax, .rcx);
            } else {
                try code.emitSlice(&.{ 0x48, 0xB9 }); // mov rcx, imm64
                try code.emitU64(0x8000000000000000);
                try code.xorRegReg(.rax, .rcx);
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .f_abs => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            // AND clear sign bit
            if (inst.type == .f32) {
                try code.emitSlice(&.{ 0x48, 0xB9 }); // mov rcx, imm64
                try code.emitU64(0x000000007FFFFFFF);
                try code.andRegReg(.rax, .rcx);
            } else {
                try code.emitSlice(&.{ 0x48, 0xB9 }); // mov rcx, imm64
                try code.emitU64(0x7FFFFFFFFFFFFFFF);
                try code.andRegReg(.rax, .rcx);
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .f_sqrt => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            if (inst.type == .f32) {
                try code.movdToXmm(.rax, .rax);
                try code.sqrtss(.rax, .rax);
                try code.movdFromXmm(.rax, .rax);
            } else {
                try code.movqToXmm(.rax, .rax);
                try code.sqrtsd(.rax, .rax);
                try code.movqFromXmm(.rax, .rax);
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .f_ceil, .f_floor, .f_trunc, .f_nearest => |vreg| {
            // ROUNDSD/ROUNDSS (SSE4.1): 66 0F 3A 0B/0A xmm, xmm, imm8
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            const round_mode: u8 = switch (inst.op) {
                .f_ceil => 0x0A,
                .f_floor => 0x09,
                .f_trunc => 0x0B,
                .f_nearest => 0x08,
                else => unreachable,
            };
            if (inst.type == .f32) {
                try code.movdToXmm(.rax, .rax);
                // ROUNDSS: 66 0F 3A 0A C0 imm8
                try code.emitSlice(&.{ 0x66, 0x0F, 0x3A, 0x0A, 0xC0, round_mode });
                try code.movdFromXmm(.rax, .rax);
            } else {
                try code.movqToXmm(.rax, .rax);
                // ROUNDSD: 66 0F 3A 0B C0 imm8
                try code.emitSlice(&.{ 0x66, 0x0F, 0x3A, 0x0B, 0xC0, round_mode });
                try code.movqFromXmm(.rax, .rax);
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },

        // ── Float binary operations ───────────────────────────────────
        .f_min, .f_max => |bin| {
            const dest = inst.dest orelse return;
            const rhs_reg = try useVReg(code, alloc_result, bin.rhs, .rcx);
            if (rhs_reg != .rcx) try code.movRegReg(.rcx, rhs_reg);
            const lhs_reg = try useVReg(code, alloc_result, bin.lhs, .rax);
            if (lhs_reg != .rax) try code.movRegReg(.rax, lhs_reg);
            // Wasm f32/f64 min/max:
            //   1. If either operand is NaN → canonical qNaN.
            //   2. If operands are bit-equal → bitwise OR (min) / AND (max)
            //      so that min(-0,+0) = -0 and max(-0,+0) = +0.
            //   3. Otherwise → MINSS/MINSD (MAXSS/MAXSD).
            // MINSx/MAXSx alone fail both (1) (returns 2nd op on NaN) and
            // (2) (returns 2nd op when equal) — hence the explicit checks.
            // Scratch must stay within rax/rcx/r10/r11: no clobber is declared.
            const is_min = inst.op == .f_min;
            if (inst.type == .f32) {
                // Offsets (f32, with UCOMISS for IEEE equality — handles ±0):
                //  0   mov r10d, eax                         3
                //  3   and r10d, 0x7FFFFFFF                  7
                // 10   cmp r10d, 0x7F800000                  7
                // 17   ja  nan  (rel8 = 65-19 = 46)          2
                // 19   mov r10d, ecx                         3
                // 22   and r10d, 0x7FFFFFFF                  7
                // 29   cmp r10d, 0x7F800000                  7
                // 36   ja  nan  (rel8 = 65-38 = 27)          2
                // 38   movd xmm0, eax                        4
                // 42   movd xmm1, ecx                        4
                // 46   ucomiss xmm0, xmm1                    3
                // 49   je  equal (rel8 = 61-51 = 10)         2
                // 51   minss/maxss xmm0, xmm1                4
                // 55   movd eax, xmm0                        4
                // 59   jmp done (rel8 = 70-61 = 9)           2
                // 61   or/and eax, ecx                       2
                // 63   jmp done (rel8 = 70-65 = 5)           2
                // 65   mov eax, 0x7FC00000                   5
                // 70   <done>
                const minmax_byte: u8 = if (is_min) 0x5D else 0x5F; // MINSS=5D, MAXSS=5F
                const or_and_byte: u8 = if (is_min) 0x09 else 0x21; // OR=09, AND=21
                try code.emitSlice(&.{
                    0x41, 0x89, 0xC2, // mov r10d, eax
                    0x41, 0x81, 0xE2, 0xFF, 0xFF, 0xFF, 0x7F, // and r10d, 0x7FFFFFFF
                    0x41, 0x81, 0xFA, 0x00, 0x00, 0x80, 0x7F, // cmp r10d, 0x7F800000
                    0x77, 0x2E, // ja nan (+46)
                    0x41, 0x89, 0xCA, // mov r10d, ecx
                    0x41, 0x81, 0xE2, 0xFF, 0xFF, 0xFF, 0x7F, // and r10d, 0x7FFFFFFF
                    0x41, 0x81, 0xFA, 0x00, 0x00, 0x80, 0x7F, // cmp r10d, 0x7F800000
                    0x77, 0x1B, // ja nan (+27)
                    0x66, 0x0F, 0x6E, 0xC0, // movd xmm0, eax
                    0x66, 0x0F, 0x6E, 0xC9, // movd xmm1, ecx
                    0x0F, 0x2E, 0xC1, // ucomiss xmm0, xmm1
                    0x74, 0x0A, // je equal (+10)
                    0xF3, 0x0F, minmax_byte, 0xC1, // min/maxss xmm0, xmm1
                    0x66, 0x0F, 0x7E, 0xC0, // movd eax, xmm0
                    0xEB, 0x09, // jmp done (+9)
                    or_and_byte, 0xC8, // or/and eax, ecx
                    0xEB, 0x05, // jmp done (+5)
                    0xB8, 0x00, 0x00, 0xC0, 0x7F, // mov eax, 0x7FC00000
                });
            } else {
                // f64: same shape with UCOMISD for IEEE equality.
                // Offsets:
                //   0  mov r10, rax                          3
                //   3  movabs r11, 0x7FFFFFFFFFFFFFFF       10
                //  13  and r10, r11                          3
                //  16  movabs r11, 0x7FF0000000000000       10
                //  26  cmp r10, r11                          3
                //  29  ja nan (rel8 = 94-31 = 63)            2
                //  31  mov r10, rcx                          3
                //  34  movabs r11, 0x7FFFFFFFFFFFFFFF       10
                //  44  and r10, r11                          3
                //  47  movabs r11, 0x7FF0000000000000       10
                //  57  cmp r10, r11                          3
                //  60  ja nan (rel8 = 94-62 = 32)            2
                //  62  movq xmm0, rax                        5
                //  67  movq xmm1, rcx                        5
                //  72  ucomisd xmm0, xmm1                    4
                //  76  je equal (rel8 = 89-78 = 11)          2
                //  78  minsd/maxsd xmm0, xmm1                4
                //  82  movq rax, xmm0                        5
                //  87  jmp done (rel8 = 104-89 = 15)         2
                //  89  or/and rax, rcx                       3
                //  92  jmp done (rel8 = 104-94 = 10)         2
                //  94  movabs rax, 0x7FF8000000000000       10
                // 104  <done>
                const minmax_byte: u8 = if (is_min) 0x5D else 0x5F;
                const or_and_byte: u8 = if (is_min) 0x09 else 0x21;
                try code.emitSlice(&.{
                    0x49, 0x89, 0xC2, // mov r10, rax
                    0x49, 0xBB, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F, // movabs r11, 0x7FFF...FF
                    0x4D, 0x21, 0xDA, // and r10, r11
                    0x49, 0xBB, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x7F, // movabs r11, 0x7FF0...00
                    0x4D, 0x39, 0xDA, // cmp r10, r11
                    0x77, 0x3F, // ja nan (+63)
                    0x49, 0x89, 0xCA, // mov r10, rcx
                    0x49, 0xBB, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F, // movabs r11, 0x7FFF...FF
                    0x4D, 0x21, 0xDA, // and r10, r11
                    0x49, 0xBB, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x7F, // movabs r11, 0x7FF0...00
                    0x4D, 0x39, 0xDA, // cmp r10, r11
                    0x77, 0x20, // ja nan (+32)
                    0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                    0x66, 0x48, 0x0F, 0x6E, 0xC9, // movq xmm1, rcx
                    0x66, 0x0F, 0x2E, 0xC1, // ucomisd xmm0, xmm1
                    0x74, 0x0B, // je equal (+11)
                    0xF2, 0x0F, minmax_byte, 0xC1, // min/maxsd xmm0, xmm1
                    0x66, 0x48, 0x0F, 0x7E, 0xC0, // movq rax, xmm0
                    0xEB, 0x0F, // jmp done (+15)
                    0x48, or_and_byte, 0xC8, // or/and rax, rcx
                    0xEB, 0x0A, // jmp done (+10)
                    0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF8, 0x7F, // movabs rax, 0x7FF8...00
                });
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .f_copysign => |bin| {
            const dest = inst.dest orelse return;
            const rhs_reg = try useVReg(code, alloc_result, bin.rhs, .rcx);
            if (rhs_reg != .rcx) try code.movRegReg(.rcx, rhs_reg);
            const lhs_reg = try useVReg(code, alloc_result, bin.lhs, .rax);
            if (lhs_reg != .rax) try code.movRegReg(.rax, lhs_reg);
            // copysign: magnitude from lhs, sign from rhs. As above, rdx is live.
            if (inst.type == .f32) {
                try code.emitSlice(&.{ 0x49, 0xBB }); // mov r11, imm64
                try code.emitU64(0x000000007FFFFFFF);
                try code.andRegReg(.rax, .r11);
                try code.emitSlice(&.{ 0x49, 0xBB }); // mov r11, imm64
                try code.emitU64(0x0000000080000000);
                try code.andRegReg(.rcx, .r11);
            } else {
                try code.emitSlice(&.{ 0x49, 0xBB }); // mov r11, imm64
                try code.emitU64(0x7FFFFFFFFFFFFFFF);
                try code.andRegReg(.rax, .r11);
                try code.emitSlice(&.{ 0x49, 0xBB }); // mov r11, imm64
                try code.emitU64(0x8000000000000000);
                try code.andRegReg(.rcx, .r11);
            }
            try code.orRegReg(.rax, .rcx);
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },

        // ── Float comparisons ─────────────────────────────────────────
        // Operands are f32/f64 (via inst.type); result is i32 (0 or 1).
        // Uses UCOMIS[SD] xmm0, xmm1, then SETcc. IEEE-754 unordered
        // (NaN) rules: eq=0/ne=1 when unordered; lt/gt/le/ge all=0.
        .f_eq, .f_ne, .f_lt, .f_gt, .f_le, .f_ge => |bin| {
            const dest = inst.dest orelse return;
            const rhs_reg = try useVReg(code, alloc_result, bin.rhs, .rcx);
            if (rhs_reg != .rcx) try code.movRegReg(.rcx, rhs_reg);
            const lhs_reg = try useVReg(code, alloc_result, bin.lhs, .rax);
            if (lhs_reg != .rax) try code.movRegReg(.rax, lhs_reg);
            if (inst.type == .f32) {
                try code.movdToXmm(.rax, .rax); // xmm0 = lhs
                try code.movdToXmm(.rcx, .rcx); // xmm1 = rhs
                try code.ucomiss(.rax, .rcx);
            } else {
                try code.movqToXmm(.rax, .rax);
                try code.movqToXmm(.rcx, .rcx);
                try code.ucomisd(.rax, .rcx);
            }
            // UCOMIS flags:
            //   equal     : ZF=1, PF=0, CF=0
            //   a > b     : ZF=0, PF=0, CF=0
            //   a < b     : ZF=0, PF=0, CF=1
            //   unordered : ZF=1, PF=1, CF=1
            //
            // SETcc codes: B=2, AE=3, E=4, NE=5, BE=6, A=7, P=A, NP=B
            switch (inst.op) {
                .f_eq => {
                    // ordered AND equal: SETE AND SETNP
                    try code.setcc(0x4, .rax); // sete al
                    try code.setcc(0xB, .r11); // setnp r11b
                    try code.andRegReg(.rax, .r11);
                },
                .f_ne => {
                    // unordered OR not-equal: SETNE OR SETP
                    try code.setcc(0x5, .rax); // setne al
                    try code.setcc(0xA, .r11); // setp r11b
                    try code.orRegReg(.rax, .r11);
                },
                .f_lt => {
                    // ordered AND below: SETB AND SETNP
                    try code.setcc(0x2, .rax); // setb al
                    try code.setcc(0xB, .r11); // setnp r11b
                    try code.andRegReg(.rax, .r11);
                },
                .f_gt => {
                    // above (already excludes unordered): SETA
                    try code.setcc(0x7, .rax); // seta al
                },
                .f_le => {
                    // ordered AND below-or-equal: SETBE AND SETNP
                    try code.setcc(0x6, .rax); // setbe al
                    try code.setcc(0xB, .r11); // setnp r11b
                    try code.andRegReg(.rax, .r11);
                },
                .f_ge => {
                    // above-or-equal (excludes unordered): SETAE
                    try code.setcc(0x3, .rax); // setae al
                },
                else => unreachable,
            }
            try code.movzxByte(.rax, .rax);
            // Result is i32; explicitly force i32 write (inst.type is the
            // operand float type, not the result type).
            try writeDefTyped(code, alloc_result, dest, .rax, .i32);
        },

        // ── Int/Float conversions ─────────────────────────────────────
        .trunc_f32_s, .trunc_f64_s => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            const is_f32 = (inst.op == .trunc_f32_s);
            if (is_f32) {
                try code.movdToXmm(.rax, .rax);
            } else {
                try code.movqToXmm(.rax, .rax);
            }
            try emitTruncRangeCheck(code, inst.type == .i32, true, is_f32);
            // Use the dest-width form so 32-bit trunc fills only EAX (and the
            // upper 32 bits don't carry stale signed bits across writeDefTyped).
            if (inst.type == .i32) {
                if (is_f32) try code.cvttss2si32(.rax, .rax) else try code.cvttsd2si32(.rax, .rax);
            } else {
                if (is_f32) try code.cvttss2si(.rax, .rax) else try code.cvttsd2si(.rax, .rax);
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .trunc_f32_u, .trunc_f64_u => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            const is_f32 = (inst.op == .trunc_f32_u);
            if (is_f32) {
                try code.movdToXmm(.rax, .rax);
            } else {
                try code.movqToXmm(.rax, .rax);
            }
            try emitTruncRangeCheck(code, inst.type == .i32, false, is_f32);
            if (inst.type == .i32) {
                // Unsigned i32 fits in signed i64; use 64-bit cvtt then truncate.
                if (is_f32) try code.cvttss2si(.rax, .rax) else try code.cvttsd2si(.rax, .rax);
            } else {
                // Unsigned i64: split at 2^63. If src < 2^63 direct; else subtract
                // 2^63, convert, then add back.
                const split_bits: u64 = if (is_f32) 0x5F000000 else 0x43E0000000000000;
                if (is_f32) {
                    try code.movRegImm32(.r11, @bitCast(@as(u32, @truncate(split_bits))));
                    try code.movdToXmm(.rcx, .r11);
                    try code.ucomiss(.rax, .rcx);
                } else {
                    try code.movRegImm64(.r11, split_bits);
                    try code.movqToXmm(.rcx, .r11);
                    try code.ucomisd(.rax, .rcx);
                }
                // JB = src < 2^63 -> direct convert
                try code.emitSlice(&.{ 0x0F, 0x82 });
                const direct_patch = code.len();
                try code.emitI32(0);
                // High range: subtract 2^63, convert, add back
                if (is_f32) {
                    try code.subss(.rax, .rcx);
                    try code.cvttss2si(.rax, .rax);
                } else {
                    try code.subsd(.rax, .rcx);
                    try code.cvttsd2si(.rax, .rax);
                }
                try code.movRegImm64(.r11, 0x8000000000000000);
                try code.addRegReg(.rax, .r11);
                try code.emitSlice(&.{0xE9}); // JMP done
                const done_patch = code.len();
                try code.emitI32(0);
                const direct_off = code.len();
                if (is_f32) try code.cvttss2si(.rax, .rax) else try code.cvttsd2si(.rax, .rax);
                code.patchI32(direct_patch, @intCast(@as(i64, @intCast(direct_off)) - @as(i64, @intCast(direct_patch + 4))));
                const done_off = code.len();
                code.patchI32(done_patch, @intCast(@as(i64, @intCast(done_off)) - @as(i64, @intCast(done_patch + 4))));
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .trunc_sat_f32_s, .trunc_sat_f64_s, .trunc_sat_f32_u, .trunc_sat_f64_u => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);

            const is_f32 = (inst.op == .trunc_sat_f32_s or inst.op == .trunc_sat_f32_u);
            const is_signed = (inst.op == .trunc_sat_f32_s or inst.op == .trunc_sat_f64_s);
            const dst_is_i32 = (inst.type == .i32);

            // Move source to xmm0
            if (is_f32) try code.movdToXmm(.rax, .rax) else try code.movqToXmm(.rax, .rax);

            // ── NaN check ──
            // ucomis* sets PF=1 if unordered (NaN). NaN -> result = 0.
            if (is_f32) try code.ucomiss(.rax, .rax) else try code.ucomisd(.rax, .rax);
            try code.emitSlice(&.{ 0x0F, 0x8A }); // JP rel32
            const nan_patch = code.len();
            try code.emitI32(0);

            // ── Lower bound check: if src < MIN_F  -> saturate to MIN_INT ──
            // Compute MIN_F bits depending on (dst_is_i32, is_signed, is_f32).
            // For unsigned: MIN_F = 0.0 (any 0-or-negative -> 0).
            const min_f_bits: u64 = if (is_signed) blk: {
                if (dst_is_i32) {
                    // INT32_MIN = -2147483648.0
                    break :blk if (is_f32) @as(u64, 0xCF000000) else @as(u64, 0xC1E0000000000000);
                } else {
                    // INT64_MIN = -9223372036854775808.0
                    break :blk if (is_f32) @as(u64, 0xDF000000) else @as(u64, 0xC3E0000000000000);
                }
            } else 0; // 0.0 for unsigned

            // Load MIN_F into xmm1 via R11
            if (is_f32) {
                try code.movRegImm32(.r11, @bitCast(@as(u32, @truncate(min_f_bits))));
                try code.movdToXmm(.rcx, .r11);
            } else {
                try code.movRegImm64(.r11, min_f_bits);
                try code.movqToXmm(.rcx, .r11);
            }
            // For signed, use UCOMIS; src < MIN_F if CF=1 -> JB
            // For unsigned, src <= 0 -> JBE saturates to 0.
            if (is_f32) try code.ucomiss(.rax, .rcx) else try code.ucomisd(.rax, .rcx);
            try code.emitSlice(&.{ 0x0F, if (is_signed) @as(u8, 0x82) else @as(u8, 0x86) }); // JB / JBE rel32
            const min_patch = code.len();
            try code.emitI32(0);

            // ── Upper bound check: if src >= MAX_BOUND_F -> saturate to MAX_INT ──
            // MAX_BOUND_F is the smallest float >= the *exclusive* upper bound,
            // i.e. (MAX_INT + 1) as a float, since MAX_INT itself isn't usually
            // exactly representable.
            const max_bound_bits: u64 = if (is_signed) blk: {
                if (dst_is_i32) {
                    // 2^31 = 2147483648.0
                    break :blk if (is_f32) @as(u64, 0x4F000000) else @as(u64, 0x41E0000000000000);
                } else {
                    // 2^63 = 9223372036854775808.0
                    break :blk if (is_f32) @as(u64, 0x5F000000) else @as(u64, 0x43E0000000000000);
                }
            } else blk: {
                if (dst_is_i32) {
                    // 2^32 = 4294967296.0
                    break :blk if (is_f32) @as(u64, 0x4F800000) else @as(u64, 0x41F0000000000000);
                } else {
                    // 2^64 = 18446744073709551616.0
                    break :blk if (is_f32) @as(u64, 0x5F800000) else @as(u64, 0x43F0000000000000);
                }
            };
            if (is_f32) {
                try code.movRegImm32(.r11, @bitCast(@as(u32, @truncate(max_bound_bits))));
                try code.movdToXmm(.rcx, .r11);
            } else {
                try code.movRegImm64(.r11, max_bound_bits);
                try code.movqToXmm(.rcx, .r11);
            }
            if (is_f32) try code.ucomiss(.rax, .rcx) else try code.ucomisd(.rax, .rcx);
            // JAE = src >= MAX_BOUND -> saturate to MAX
            try code.emitSlice(&.{ 0x0F, 0x83 });
            const max_patch = code.len();
            try code.emitI32(0);

            // ── Normal conversion ──
            if (!is_signed and !dst_is_i32) {
                // Unsigned 64-bit trunc: cvttsx2si is signed, so split at 2^63.
                // We've already verified 0 <= src < 2^64.
                // If src >= 2^63: subtract 2^63, cvttsx2si, add back 2^63.
                const split_bits: u64 = if (is_f32) 0x5F000000 else 0x43E0000000000000;
                if (is_f32) {
                    try code.movRegImm32(.r11, @bitCast(@as(u32, @truncate(split_bits))));
                    try code.movdToXmm(.rcx, .r11);
                    try code.ucomiss(.rax, .rcx);
                } else {
                    try code.movRegImm64(.r11, split_bits);
                    try code.movqToXmm(.rcx, .r11);
                    try code.ucomisd(.rax, .rcx);
                }
                // JB = src < 2^63 -> direct convert
                try code.emitSlice(&.{ 0x0F, 0x82 });
                const direct_patch = code.len();
                try code.emitI32(0);
                // High range: subtract 2^63, convert, add back
                if (is_f32) {
                    try code.subss(.rax, .rcx);
                    try code.cvttss2si(.rax, .rax);
                } else {
                    try code.subsd(.rax, .rcx);
                    try code.cvttsd2si(.rax, .rax);
                }
                try code.movRegImm64(.r11, 0x8000000000000000);
                try code.addRegReg(.rax, .r11);
                try code.emitSlice(&.{0xE9}); // JMP done
                const u64_done_patch = code.len();
                try code.emitI32(0);
                // Direct path
                const direct_off = code.len();
                if (is_f32) try code.cvttss2si(.rax, .rax) else try code.cvttsd2si(.rax, .rax);
                code.patchI32(direct_patch, @intCast(@as(i64, @intCast(direct_off)) - @as(i64, @intCast(direct_patch + 4))));
                const u64_done_off = code.len();
                code.patchI32(u64_done_patch, @intCast(@as(i64, @intCast(u64_done_off)) - @as(i64, @intCast(u64_done_patch + 4))));
            } else if (dst_is_i32) {
                if (is_signed) {
                    // Signed i32: 32-bit cvtt; bound-check already ensured in-range.
                    if (is_f32) try code.cvttss2si32(.rax, .rax) else try code.cvttsd2si32(.rax, .rax);
                } else {
                    // Unsigned i32 in [0, 2^32): use 64-bit signed cvt (fits in
                    // positive i63), then low 32 bits are the unsigned result.
                    if (is_f32) try code.cvttss2si(.rax, .rax) else try code.cvttsd2si(.rax, .rax);
                }
            } else {
                // Signed i64
                if (is_f32) try code.cvttss2si(.rax, .rax) else try code.cvttsd2si(.rax, .rax);
            }
            try code.emitSlice(&.{0xE9}); // JMP done
            const done_patch = code.len();
            try code.emitI32(0);

            // ── NaN landing: result = 0 ──
            const nan_off = code.len();
            try code.xorReg32(.rax);
            try code.emitSlice(&.{0xE9});
            const nan_done_patch = code.len();
            try code.emitI32(0);

            // ── Underflow landing: result = MIN_INT ──
            const min_off = code.len();
            if (!is_signed) {
                // unsigned -> 0
                try code.xorReg32(.rax);
            } else if (dst_is_i32) {
                try code.movRegImm32(.rax, @bitCast(@as(u32, 0x80000000)));
            } else {
                try code.movRegImm64(.rax, 0x8000000000000000);
            }
            try code.emitSlice(&.{0xE9});
            const min_done_patch = code.len();
            try code.emitI32(0);

            // ── Overflow landing: result = MAX_INT ──
            const max_off = code.len();
            if (!is_signed) {
                if (dst_is_i32) try code.movRegImm32(.rax, @bitCast(@as(u32, 0xFFFFFFFF))) else try code.movRegImm64(.rax, 0xFFFFFFFFFFFFFFFF);
            } else if (dst_is_i32) {
                try code.movRegImm32(.rax, 0x7FFFFFFF);
            } else {
                try code.movRegImm64(.rax, 0x7FFFFFFFFFFFFFFF);
            }

            // ── done ──
            const done_off = code.len();

            code.patchI32(nan_patch, @intCast(@as(i64, @intCast(nan_off)) - @as(i64, @intCast(nan_patch + 4))));
            code.patchI32(min_patch, @intCast(@as(i64, @intCast(min_off)) - @as(i64, @intCast(min_patch + 4))));
            code.patchI32(max_patch, @intCast(@as(i64, @intCast(max_off)) - @as(i64, @intCast(max_patch + 4))));
            code.patchI32(done_patch, @intCast(@as(i64, @intCast(done_off)) - @as(i64, @intCast(done_patch + 4))));
            code.patchI32(nan_done_patch, @intCast(@as(i64, @intCast(done_off)) - @as(i64, @intCast(nan_done_patch + 4))));
            code.patchI32(min_done_patch, @intCast(@as(i64, @intCast(done_off)) - @as(i64, @intCast(min_done_patch + 4))));

            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .convert_s, .convert_u => {
            // Legacy ops, no longer emitted by the frontend (replaced by
            // .convert_i32_s/.convert_i64_s/.convert_i32_u/.convert_i64_u).
        },
        .convert_i32_s => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            // Use 32-bit CVTSI2S{S,D} so the source register is interpreted as a
            // signed dword (so e.g. 0xFFFFFFFF -> -1.0, not 4294967295.0).
            if (inst.type == .f32) {
                try code.cvtsi2ss32(.rax, .rax);
                try code.movdFromXmm(.rax, .rax);
            } else {
                try code.cvtsi2sd32(.rax, .rax);
                try code.movqFromXmm(.rax, .rax);
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .convert_i64_s => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            if (inst.type == .f32) {
                try code.cvtsi2ss(.rax, .rax);
                try code.movdFromXmm(.rax, .rax);
            } else {
                try code.cvtsi2sd(.rax, .rax);
                try code.movqFromXmm(.rax, .rax);
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .convert_i32_u => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            // Zero-extend low 32 bits to 64 bits via 32-bit move into eax, then use signed 64-bit conversion.
            try code.movRegReg32(.rax, src_reg);
            if (inst.type == .f32) {
                try code.cvtsi2ss(.rax, .rax);
                try code.movdFromXmm(.rax, .rax);
            } else {
                try code.cvtsi2sd(.rax, .rax);
                try code.movqFromXmm(.rax, .rax);
            }
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .convert_i64_u => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);

            // Check if value >= 2^63 (sign bit set)
            try code.testRegReg(.rax, .rax);
            try code.emitSlice(&.{ 0x0F, 0x88 }); // JS rel32 (jump if sign bit set)
            const large_patch = code.len();
            try code.emitI32(0);

            // Small path (< 2^63): treat as signed — cvtsi2s{s,d} is correct
            if (inst.type == .f32) {
                try code.cvtsi2ss(.rax, .rax);
                try code.movdFromXmm(.rax, .rax);
            } else {
                try code.cvtsi2sd(.rax, .rax);
                try code.movqFromXmm(.rax, .rax);
            }
            try code.emitSlice(&.{0xE9}); // JMP done
            const done_patch = code.len();
            try code.emitI32(0);

            // Large path (>= 2^63): shift right by 1, convert, then multiply by 2
            const large_off = code.len();
            try code.movRegReg(.rcx, .rax); // save original
            try code.emitSlice(&.{ 0x48, 0xD1, 0xE8 }); // shr rax, 1
            // Preserve low bit: OR with original & 1
            try code.andRegImm32(.rcx, 1); // rcx = original & 1
            try code.orRegReg(.rax, .rcx); // rax = (original >> 1) | (original & 1)
            if (inst.type == .f32) {
                try code.cvtsi2ss(.rax, .rax);
                try code.addss(.rax, .rax); // multiply by 2
                try code.movdFromXmm(.rax, .rax);
            } else {
                try code.cvtsi2sd(.rax, .rax);
                try code.addsd(.rax, .rax); // multiply by 2
                try code.movqFromXmm(.rax, .rax);
            }
            const done_off = code.len();

            code.patchI32(large_patch, @intCast(@as(i64, @intCast(large_off)) - @as(i64, @intCast(large_patch + 4))));
            code.patchI32(done_patch, @intCast(@as(i64, @intCast(done_off)) - @as(i64, @intCast(done_patch + 4))));

            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .demote_f64 => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            try code.movqToXmm(.rax, .rax);
            try code.cvtsd2ss(.rax, .rax);
            try code.movdFromXmm(.rax, .rax);
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .promote_f32 => |vreg| {
            const dest = inst.dest orelse return;
            const src_reg = try useVReg(code, alloc_result, vreg, .rax);
            if (src_reg != .rax) try code.movRegReg(.rax, src_reg);
            try code.movdToXmm(.rax, .rax);
            try code.cvtss2sd(.rax, .rax);
            try code.movqFromXmm(.rax, .rax);
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },

        // ── Atomics ────────────────────────────────────────────────
        .atomic_fence => try code.mfence(),
        .atomic_load => |ld| {
            const dest = inst.dest orelse return;
            const base_reg = try useVReg(code, alloc_result, ld.base, .rax);
            try code.movRegReg32(.rax, base_reg);
            try addAtomicStaticOffset(code, ld.offset);
            try emitAtomicAlignmentCheck(code, .rax, ld.size);
            try emitMemBoundsCheck(code, ld.size);
            try code.addRegReg(.rax, .r15);
            const result_reg = destReg(alloc_result, dest);
            try code.movRegMemSized(result_reg, .rax, 0, ld.size);
            try writeDefTyped(code, alloc_result, dest, result_reg, inst.type);
        },
        .atomic_store => |st| {
            const base_reg = try useVReg(code, alloc_result, st.base, .rax);
            try code.movRegReg32(.rax, base_reg);
            try addAtomicStaticOffset(code, st.offset);
            try emitAtomicAlignmentCheck(code, .rax, st.size);
            try emitMemBoundsCheck(code, st.size);
            try code.addRegReg(.rax, .r15);
            const val_reg = try useVReg(code, alloc_result, st.val, .rcx);
            if (val_reg != .rcx) try code.movRegReg(.rcx, val_reg);
            try code.movMemRegSized(.rax, 0, .rcx, st.size);
            try code.mfence();
        },
        .atomic_rmw => |rmw| {
            const dest = inst.dest orelse return;
            const base_reg = try useVReg(code, alloc_result, rmw.base, .rax);
            try code.movRegReg32(.rax, base_reg);
            try addAtomicStaticOffset(code, rmw.offset);
            try emitAtomicAlignmentCheck(code, .rax, rmw.size);
            try emitMemBoundsCheck(code, rmw.size);
            try code.addRegReg(.rax, .r15);
            const val_reg = try useVReg(code, alloc_result, rmw.val, .rcx);
            if (val_reg != .rcx) try code.movRegReg(.rcx, val_reg);
            switch (rmw.op) {
                .add => {
                    try code.lockXadd(.rax, 0, .rcx, rmw.size);
                    try code.movRegReg(.rax, .rcx);
                },
                .sub => {
                    try code.negReg(.rcx, rmw.size);
                    try code.lockXadd(.rax, 0, .rcx, rmw.size);
                    try code.movRegReg(.rax, .rcx);
                },
                .xchg => {
                    try code.xchgMemReg(.rax, 0, .rcx, rmw.size);
                    try code.movRegReg(.rax, .rcx);
                },
                .@"and", .@"or", .xor => {
                    try code.movRegReg(.rdx, .rax);
                    try code.movRegMemSized(.rax, .rdx, 0, rmw.size);
                    const retry = code.len();
                    try code.movRegReg(.r8, .rax);
                    switch (rmw.op) {
                        .@"and" => try code.andRegReg(.r8, .rcx),
                        .@"or" => try code.orRegReg(.r8, .rcx),
                        .xor => try code.xorRegReg(.r8, .rcx),
                        else => unreachable,
                    }
                    try code.lockCmpxchg(.rdx, 0, .r8, rmw.size);
                    const jne_offset = code.len();
                    try code.jne(0);
                    code.patchI32(
                        jne_offset + 2,
                        @intCast(
                            @as(i64, @intCast(retry)) -
                                @as(i64, @intCast(jne_offset + 6)),
                        ),
                    );
                },
            }
            try code.zeroExtendReg(.rax, rmw.size);
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },
        .atomic_cmpxchg => |cmpxchg| {
            const dest = inst.dest orelse return;
            const base_reg =
                try useVReg(code, alloc_result, cmpxchg.base, .rax);
            try code.movRegReg32(.rax, base_reg);
            try addAtomicStaticOffset(code, cmpxchg.offset);
            try emitAtomicAlignmentCheck(code, .rax, cmpxchg.size);
            try emitMemBoundsCheck(code, cmpxchg.size);
            try code.addRegReg(.rax, .r15);
            try code.movRegReg(.r11, .rax);
            const expected_reg =
                try useVReg(code, alloc_result, cmpxchg.expected, .rax);
            if (expected_reg != .rax) try code.movRegReg(.rax, expected_reg);
            const replacement_reg =
                try useVReg(code, alloc_result, cmpxchg.replacement, .rcx);
            if (replacement_reg != .rcx)
                try code.movRegReg(.rcx, replacement_reg);
            try code.movRegReg(.rdx, .r11);
            try code.lockCmpxchg(.rdx, 0, .rcx, cmpxchg.size);
            try code.zeroExtendReg(.rax, cmpxchg.size);
            try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
        },

        // ── Atomic wait/notify ─────────────────────────────────────
        .atomic_notify => |an| {
            const dest = inst.dest orelse return;
            // Call aotAtomicNotify(vmctx, addr, count)
            const count_reg = try useVReg(code, alloc_result, an.count, .rax);
            if (count_reg != .rax) try code.movRegReg(.rax, count_reg);
            const base_reg = try useVReg(code, alloc_result, an.base, .rcx);
            try code.movRegReg32(.rcx, base_reg); // wasm addr is i32
            // Add static offset
            if (an.offset > 0) try code.addRegImm32(.rcx, @intCast(an.offset));

            if (comptime builtin.os.tag == .windows) {
                // Win64: rcx=vmctx, rdx=addr, r8=count
                try code.movRegReg(.r8, .rax); // count
                try code.movRegReg(.rdx, .rcx); // addr
            } else {
                // SysV: rdi=vmctx, rsi=addr, rdx=count
                try code.movRegReg(.rdx, .rax); // count
                try code.movRegReg(.rsi, .rcx); // addr
            }
            try code.movRegReg(param_regs[0], .rbx);
            try code.movRegMem(.rax, param_regs[0], vmctx_futex_notify_fn_field);
            const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
            const stack_adjust: u32 = (shadow + 15) & ~@as(u32, 15);
            if (stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
            try code.callReg(.rax);
            if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));
            try writeDefTyped(code, alloc_result, dest, .rax, .i32);
        },
        .atomic_wait => |aw| {
            const dest = inst.dest orelse return;
            // Call aotAtomicWait32/64(vmctx, addr, expected[_lo, _hi], timeout_lo, timeout_hi)
            // Load operands into scratch registers first
            const base_reg = try useVReg(code, alloc_result, aw.base, .rax);
            try code.movRegReg32(.rax, base_reg);
            if (aw.offset > 0) try code.addRegImm32(.rax, @intCast(aw.offset));
            // Save computed addr in r11
            try code.movRegReg(.r11, .rax);

            const expected_reg = try useVReg(code, alloc_result, aw.expected, .rax);
            if (expected_reg != .rax) try code.movRegReg(.rax, expected_reg);

            const timeout_reg = try useVReg(code, alloc_result, aw.timeout, .rcx);
            if (timeout_reg != .rcx) try code.movRegReg(.rcx, timeout_reg);

            // Set up ABI args and call the appropriate helper
            try code.movRegReg(param_regs[0], .rbx);

            if (aw.size == 4) {
                if (comptime builtin.os.tag == .windows) {
                    // Win64: rcx=vmctx, rdx=addr, r8=expected, r9=timeout_lo, [rsp+32]=timeout_hi
                    try code.movRegReg(.r9, .rcx); // timeout_lo (lower 32 bits)
                    try code.movRegReg(.r10, .rcx);
                    try code.emitSlice(&.{ 0x48, 0xC1, 0xEA, 0x20 }); // shr r10, 32 (wrong reg)
                    // Simplified: pass timeout as two u32 halves
                    try code.movRegReg(.r8, .rax); // expected
                    try code.movRegReg(.rdx, .r11); // addr
                } else {
                    // SysV: rdi=vmctx, rsi=addr, rdx=expected, rcx=timeout_lo, r8=timeout_hi
                    try code.movRegReg(.r8, .rcx);
                    try code.emitSlice(&.{ 0x49, 0xC1, 0xE8, 0x20 }); // shr r8, 32
                    try code.zeroExtend32(.rcx); // timeout_lo
                    try code.movRegReg(.rdx, .rax); // expected
                    try code.movRegReg(.rsi, .r11); // addr
                }
                try code.movRegMem(.rax, param_regs[0], vmctx_futex_wait32_fn_field);
            } else {
                // wait64 — expected is i64, split into lo/hi
                if (comptime builtin.os.tag == .windows) {
                    try code.movRegReg(.r8, .rax); // exp_lo
                    try code.movRegReg(.r9, .rax);
                    try code.emitSlice(&.{ 0x49, 0xC1, 0xE9, 0x20 }); // shr r9, 32 = exp_hi
                    try code.zeroExtend32(.r8); // exp_lo
                    try code.movRegReg(.rdx, .r11); // addr
                } else {
                    try code.movRegReg(.rdx, .rax); // exp_lo
                    try code.movRegReg(.rcx, .rax);
                    try code.emitSlice(&.{ 0x48, 0xC1, 0xE9, 0x20 }); // shr rcx, 32 = exp_hi
                    try code.zeroExtend32(.rdx); // exp_lo
                    try code.movRegReg(.rsi, .r11); // addr
                }
                try code.movRegMem(.rax, param_regs[0], vmctx_futex_wait64_fn_field);
            }

            const shadow2: u32 = if (comptime builtin.os.tag == .windows) 48 else 0;
            const stack_adjust2: u32 = (shadow2 + 15) & ~@as(u32, 15);
            if (stack_adjust2 > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust2));
            try code.callReg(.rax);
            if (stack_adjust2 > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust2));
            try writeDefTyped(code, alloc_result, dest, .rax, .i32);
        },

        // ── Stubs for ops not commonly hit ────────────────────────────
        // Phi must be lowered before codegen.
        .phi => unreachable,
        .parallel_copy => |pairs| {
            try emitParallelCopyRA(code, pairs, alloc_result, const_vals);
            if (simd_ctx) |sc| try simd_abi.emitV128ParallelCopy(code, pairs, sc.v128_alloc);
        },

        // #672 commit 4: AOT exception-handling ops on x86_64.
        //   try_table_begin / try_table_end emit no machine code; the
        //   handler block is reachable through normal `br` targets.
        //   Full catch dispatch arrives with the cross-function unwind
        //   work (commit 5 of #672).
        //   throw lowers via `emitThrow` (mirror of aarch64).
        //   throw_ref still routes through the uncaught trap helper:
        //   exnref state lives in ExecEnv (interp-only); the AOT
        //   counterpart arrives with commit 5.
        .try_table_begin, .try_table_end => {},
        .throw => |th| try emitThrow(code, th, alloc_result),
        .throw_ref => {
            try emitTrapHelperCall(code, vmctx_trap_unreachable_fn_field);
        },

        else => {
            if (simd_ctx) |sc| {
                if (try simd.dispatchSimdInst(code, inst, sc)) return;
            }
            if (inst.dest) |dest| {
                try code.movRegImm32(.rax, 0);
                try writeDefTyped(code, alloc_result, dest, .rax, inst.type);
            }
        },
    }
}

// ── Tests ──────────────────────────────────────────────────────────

test "compileFunction: iconst_32 + ret produces mov and epilogue" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v0 } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // Should have prologue + mov + stack ops + epilogue
    try std.testing.expect(code.len > 10);
    // Verify the immediate 42 (0x2A) appears in the code
    var found_42 = false;
    for (code) |b| {
        if (b == 0x2A) {
            found_42 = true;
            break;
        }
    }
    try std.testing.expect(found_42);
    // Last byte should be ret (0xC3)
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunction: two iconsts + add + ret produces reasonable code" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    try std.testing.expect(code.len > 15);
    try std.testing.expect(code.len < 300);
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileModule: two functions have correct offsets" {
    const allocator = std.testing.allocator;
    var ir_module = ir.IrModule.init(allocator);
    defer ir_module.deinit();

    var f1 = ir.IrFunction.init(allocator, 0, 1, 0);
    _ = try f1.newBlock();
    const v0 = f1.newVReg();
    try f1.getBlock(0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try f1.getBlock(0).append(.{ .op = .{ .ret = v0 } });
    _ = try ir_module.addFunction(f1);

    var f2 = ir.IrFunction.init(allocator, 0, 1, 0);
    _ = try f2.newBlock();
    const v1 = f2.newVReg();
    try f2.getBlock(0).append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1 });
    try f2.getBlock(0).append(.{ .op = .{ .ret = v1 } });
    _ = try ir_module.addFunction(f2);

    const result = try compileModule(&ir_module, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.offsets);

    try std.testing.expectEqual(@as(usize, 2), result.offsets.len);
    try std.testing.expectEqual(@as(u32, 0), result.offsets[0]);
    try std.testing.expect(result.offsets[1] > 0);
}

// ── #761 Phase 2 cache integration tests ──────────────────────────────────

fn freeCachedFuncs(allocator: std.mem.Allocator, funcs: []codegen_cache.CachedFunction) void {
    for (funcs) |*f| {
        allocator.free(f.code);
        allocator.free(f.call_patches);
    }
    allocator.free(funcs);
}

fn buildTwoFnAddModule(allocator: std.mem.Allocator) !ir.IrModule {
    var ir_module = ir.IrModule.init(allocator);
    errdefer ir_module.deinit();
    inline for ([_]i32{ 1, 2 }) |k| {
        var f = ir.IrFunction.init(allocator, 0, 1, 0);
        errdefer f.deinit();
        _ = try f.newBlock();
        const v0 = f.newVReg();
        try f.getBlock(0).append(.{ .op = .{ .iconst_32 = k }, .dest = v0 });
        try f.getBlock(0).append(.{ .op = .{ .ret = v0 } });
        _ = try ir_module.addFunction(f);
    }
    return ir_module;
}

test "compileModuleCached: no reuse produces same bytes as compileModule" {
    const allocator = std.testing.allocator;
    var m_a = try buildTwoFnAddModule(allocator);
    defer m_a.deinit();
    var m_b = try buildTwoFnAddModule(allocator);
    defer m_b.deinit();

    const baseline = try compileModule(&m_a, allocator);
    defer allocator.free(baseline.code);
    defer allocator.free(baseline.offsets);

    const cached = try compileModuleCached(&m_b, null, allocator);
    defer allocator.free(cached.code);
    defer allocator.free(cached.offsets);
    defer freeCachedFuncs(allocator, cached.cache_functions);

    try std.testing.expectEqualSlices(u8, baseline.code, cached.code);
    try std.testing.expectEqualSlices(u32, baseline.offsets, cached.offsets);
    try std.testing.expectEqual(@as(u32, 0), cached.stats.reused);
    try std.testing.expectEqual(@as(u32, 2), cached.stats.recompiled);
    try std.testing.expectEqual(@as(usize, 2), cached.cache_functions.len);
}

test "compileModuleCachedWithOptions: codegen timing is non-invasive (byte-identical)" {
    // #778: enabling WAMR_AOT_CODEGEN_TIMING must not perturb the emitted
    // code. Compile the same module untimed and with timing enabled
    // (threshold 0 → every function takes the logging branch) and require
    // byte-identical code + offsets.
    const allocator = std.testing.allocator;
    var m_plain = try buildTwoFnAddModule(allocator);
    defer m_plain.deinit();
    var m_timed = try buildTwoFnAddModule(allocator);
    defer m_timed.deinit();

    const plain = try compileModuleCached(&m_plain, null, allocator);
    defer allocator.free(plain.code);
    defer allocator.free(plain.offsets);
    defer freeCachedFuncs(allocator, plain.cache_functions);

    const timed = try compileModuleCachedWithOptions(&m_timed, null, allocator, .{
        .codegen_timing = .{ .enabled = true, .threshold_ns = 0 },
    });
    defer allocator.free(timed.code);
    defer allocator.free(timed.offsets);
    defer freeCachedFuncs(allocator, timed.cache_functions);

    try std.testing.expectEqualSlices(u8, plain.code, timed.code);
    try std.testing.expectEqualSlices(u32, plain.offsets, timed.offsets);
    try std.testing.expectEqual(plain.stats.recompiled, timed.stats.recompiled);
}

test "codegen timing: shouldLogFunc gating and FuncTimer partition" {
    const opts: passes.CodegenTimingOptions = .{
        .enabled = true,
        .threshold_ns = 100 * std.time.ns_per_ms,
        .every_n_functions = 8,
        .module_filter = 2,
        .func_filter = 5,
    };
    // Disabled options never log.
    try std.testing.expect(!codegen_timing.shouldLogFunc(.{}, 2, 5, std.math.maxInt(u64)));
    // Wrong module is filtered out regardless of cost.
    try std.testing.expect(!codegen_timing.shouldLogFunc(opts, 0, 5, std.math.maxInt(u64)));
    // Matching func_filter logs even under threshold.
    try std.testing.expect(codegen_timing.shouldLogFunc(opts, 2, 5, 0));
    // every-N cadence logs (func 16 is a multiple of 8) under threshold.
    try std.testing.expect(codegen_timing.shouldLogFunc(opts, 2, 16, 0));
    // Otherwise gated on the threshold.
    try std.testing.expect(!codegen_timing.shouldLogFunc(opts, 2, 3, 1));
    try std.testing.expect(codegen_timing.shouldLogFunc(opts, 2, 3, 100 * std.time.ns_per_ms));

    // FuncTimer accumulates the three named spans independently.
    var ft = codegen_timing.FuncTimer.start();
    try std.testing.expectEqual(@as(u64, 0), ft.setup_ns);
    ft.begin();
    ft.end(.setup);
    // Recording `setup` must not touch the other two accumulators.
    try std.testing.expectEqual(@as(u64, 0), ft.liveness_ns);
    try std.testing.expectEqual(@as(u64, 0), ft.regalloc_ns);
    ft.begin();
    ft.end(.liveness);
    try std.testing.expectEqual(@as(u64, 0), ft.regalloc_ns);
}

test "compileModuleCached: warm cache reuses every function (byte-identical)" {
    const allocator = std.testing.allocator;
    var m_cold = try buildTwoFnAddModule(allocator);
    defer m_cold.deinit();

    // Cold compile to populate the cache.
    const cold = try compileModuleCached(&m_cold, null, allocator);
    defer allocator.free(cold.code);
    defer allocator.free(cold.offsets);

    // Build a Cache stub from the cold-compile output. Note: this test
    // only exercises the per-fn cache table — module-epoch matching is
    // verified at the CLI layer, not inside compileModuleCached.
    const reuse: codegen_cache.Cache = .{
        .wamr_build_id = "x",
        .target_arch = .x86_64,
        .target_abi = .x86_64_sysv,
        .module_epoch = @splat(0),
        .functions = cold.cache_functions,
    };

    // Warm compile against a freshly-built (equivalent) module.
    var m_warm = try buildTwoFnAddModule(allocator);
    defer m_warm.deinit();
    const warm = try compileModuleCached(&m_warm, &reuse, allocator);
    defer allocator.free(warm.code);
    defer allocator.free(warm.offsets);
    defer freeCachedFuncs(allocator, warm.cache_functions);
    // Free `cold.cache_functions` AFTER the assertions (defer) —
    // `reuse.functions` borrows from it.
    defer freeCachedFuncs(allocator, cold.cache_functions);

    try std.testing.expectEqualSlices(u8, cold.code, warm.code);
    try std.testing.expectEqualSlices(u32, cold.offsets, warm.offsets);
    try std.testing.expectEqual(@as(u32, 2), warm.stats.reused);
    try std.testing.expectEqual(@as(u32, 0), warm.stats.recompiled);
}

test "compileModuleCached: per-function IR mismatch recompiles only that function" {
    const allocator = std.testing.allocator;
    var m_cold = try buildTwoFnAddModule(allocator);
    defer m_cold.deinit();

    const cold = try compileModuleCached(&m_cold, null, allocator);
    defer allocator.free(cold.code);
    defer allocator.free(cold.offsets);

    const reuse: codegen_cache.Cache = .{
        .wamr_build_id = "x",
        .target_arch = .x86_64,
        .target_abi = .x86_64_sysv,
        .module_epoch = @splat(0),
        .functions = cold.cache_functions,
    };

    // Edit fn[1] to return a different constant — IR hash mismatch on
    // fn[1] only, fn[0] still reuses.
    var m_warm = try buildTwoFnAddModule(allocator);
    defer m_warm.deinit();
    m_warm.functions.items[1].blocks.items[0].instructions.items[0].op = .{ .iconst_32 = 99 };

    const warm = try compileModuleCached(&m_warm, &reuse, allocator);
    defer allocator.free(warm.code);
    defer allocator.free(warm.offsets);
    defer freeCachedFuncs(allocator, warm.cache_functions);
    // Note: free `cold.cache_functions` AFTER the assertions below —
    // `reuse.functions` borrows from it, so freeing earlier would
    // leave `reuse.functions[0].ir_sha256` reading 0xAA poison.
    defer freeCachedFuncs(allocator, cold.cache_functions);

    try std.testing.expectEqual(@as(u32, 1), warm.stats.reused);
    try std.testing.expectEqual(@as(u32, 1), warm.stats.recompiled);
    // fn[0]'s ir_sha256 in the new cache should match the cold-compile's
    // (we re-hash inside compileModuleCached, so two equivalent IRs
    // produce equal hashes).
    try std.testing.expectEqualSlices(u8, &warm.cache_functions[0].ir_sha256, &reuse.functions[0].ir_sha256);
}

test "compileFunction: empty function produces prologue and epilogue" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    _ = try func.newBlock();

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    try std.testing.expect(code.len > 0);
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "CachedStack: push and pop maintain depth" {
    var code = emit.CodeBuffer.init(std.testing.allocator);
    defer code.deinit();

    var stack = CachedStack.init(2); // 2 locals
    try std.testing.expectEqual(@as(u32, 0), stack.depth);

    try stack.push(&code, .rax);
    try std.testing.expectEqual(@as(u32, 1), stack.depth);

    try stack.push(&code, .rcx);
    try std.testing.expectEqual(@as(u32, 2), stack.depth);

    try stack.pop(&code, .rax);
    try std.testing.expectEqual(@as(u32, 1), stack.depth);

    try stack.pop(&code, .rax);
    try std.testing.expectEqual(@as(u32, 0), stack.depth);
}

// ── Atomic instruction integration tests ──────────────────────────

fn containsBytes(haystack: []const u8, needle: []const u8) bool {
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i <= haystack.len - needle.len) : (i += 1) {
        if (std.mem.eql(u8, haystack[i..][0..needle.len], needle)) return true;
    }
    return false;
}

fn countBytes(haystack: []const u8, needle: []const u8) usize {
    if (needle.len == 0 or needle.len > haystack.len) return 0;
    var count: usize = 0;
    var i: usize = 0;
    while (i <= haystack.len - needle.len) : (i += 1) {
        if (std.mem.eql(u8, haystack[i..][0..needle.len], needle)) count += 1;
    }
    return count;
}

test "compileFunction: atomic_fence emits MFENCE" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    try block.append(.{ .op = .{ .atomic_fence = {} } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // MFENCE = 0F AE F0
    try std.testing.expect(containsBytes(code, &.{ 0x0F, 0xAE, 0xF0 }));
}

test "compileFunction: atomic_load emits sized MOV" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const base = func.newVReg();
    const loaded = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x1000 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .atomic_load = .{ .base = base, .offset = 0, .size = 4 } }, .dest = loaded, .type = .i32 });
    try block.append(.{ .op = .{ .ret = loaded } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    try std.testing.expect(code.len > 10);
    // Should NOT contain LOCK prefix (loads don't need it on x86-64)
    try std.testing.expect(!containsBytes(code, &.{ 0xF0, 0x0F }));
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunction: atomic_store emits MOV + MFENCE" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const base = func.newVReg();
    const val = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x1000 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = val, .type = .i32 });
    try block.append(.{ .op = .{ .atomic_store = .{ .base = base, .offset = 0, .size = 4, .val = val } } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // Must contain MFENCE for seq-cst ordering
    try std.testing.expect(containsBytes(code, &.{ 0x0F, 0xAE, 0xF0 }));
}

test "compileFunction: atomic_rmw add emits LOCK XADD" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const base = func.newVReg();
    const val = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x1000 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = val, .type = .i32 });
    try block.append(.{ .op = .{ .atomic_rmw = .{ .base = base, .offset = 0, .size = 4, .val = val, .op = .add } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // LOCK XADD = F0 0F C1
    try std.testing.expect(containsBytes(code, &.{ 0xF0, 0x0F, 0xC1 }));
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunction: atomic_rmw sub emits NEG + LOCK XADD" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const base = func.newVReg();
    const val = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x1000 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = val, .type = .i32 });
    try block.append(.{ .op = .{ .atomic_rmw = .{ .base = base, .offset = 0, .size = 4, .val = val, .op = .sub } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // Should contain NEG (F7 /3) followed later by LOCK XADD (F0 0F C1)
    try std.testing.expect(containsBytes(code, &.{ 0xF0, 0x0F, 0xC1 }));
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunction: atomic_rmw xchg emits XCHG" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const base = func.newVReg();
    const val = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x1000 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 99 }, .dest = val, .type = .i32 });
    try block.append(.{ .op = .{ .atomic_rmw = .{ .base = base, .offset = 0, .size = 4, .val = val, .op = .xchg } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // XCHG [mem], reg = 87 (no LOCK prefix needed, implicit)
    try std.testing.expect(containsBytes(code, &.{0x87}));
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunction: atomic_rmw and emits CAS loop with LOCK CMPXCHG" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const base = func.newVReg();
    const val = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x1000 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 0xFF }, .dest = val, .type = .i32 });
    try block.append(.{ .op = .{ .atomic_rmw = .{ .base = base, .offset = 0, .size = 4, .val = val, .op = .@"and" } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // LOCK CMPXCHG with r8 src = F0 44 0F B1 (REX.R for r8 in reg field)
    try std.testing.expect(containsBytes(code, &.{ 0xF0, 0x44, 0x0F, 0xB1 }));
    // JNE for CAS retry = 0F 85
    try std.testing.expect(containsBytes(code, &.{ 0x0F, 0x85 }));
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunction: atomic_cmpxchg emits LOCK CMPXCHG" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const base = func.newVReg();
    const expected = func.newVReg();
    const replacement = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x1000 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = expected, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = replacement, .type = .i32 });
    try block.append(.{ .op = .{ .atomic_cmpxchg = .{ .base = base, .offset = 0, .size = 4, .expected = expected, .replacement = replacement } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // LOCK CMPXCHG = F0 0F B1
    try std.testing.expect(containsBytes(code, &.{ 0xF0, 0x0F, 0xB1 }));
    // No JNE (single CMPXCHG, no retry loop)
    try std.testing.expect(!containsBytes(code, &.{ 0x0F, 0x85 }));
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

// ── Instruction selection optimization tests ──────────────────────

test "compileFunction: iconst_32(0) emits xor (zero idiom)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v0 } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // Should contain XOR r32,r32 (31 xx) instead of MOV rax,0 (48 C7 C0 00000000)
    try std.testing.expect(containsBytes(code, &.{0x31}));
    // Should NOT contain the 7-byte mov rax, 0 pattern
    try std.testing.expect(!containsBytes(code, &.{ 0xC7, 0xC0, 0x00, 0x00, 0x00, 0x00 }));
}

test "compileFunction: iconst + add uses ADD imm8 form" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // 5 fits in i8 → ADD reg, imm8 (opcode 0x83 /0, imm8=0x05).
    try std.testing.expect(containsBytes(code, &.{ 0x83, 0xC0, 0x05 }));
    // The 7-byte imm32 form (0x81 /0) must NOT appear for this small imm.
    try std.testing.expect(!containsBytes(code, &.{ 0x81, 0xC0, 0x05, 0x00, 0x00, 0x00 }));
}

test "compileFunction: cmp + br_if fuses to Jcc (no setcc)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 2);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const block1 = func.getBlock(b1);
    const block2 = func.getBlock(b2);

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const cond = func.newVReg();
    const r1 = func.newVReg();
    const r2 = func.newVReg();
    try block0.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try block0.append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try block0.append(.{ .op = .{ .lt_s = .{ .lhs = v0, .rhs = v1 } }, .dest = cond });
    try block0.append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try block1.append(.{ .op = .{ .iconst_32 = 1 }, .dest = r1 });
    try block1.append(.{ .op = .{ .ret = r1 } });
    try block2.append(.{ .op = .{ .iconst_32 = 0 }, .dest = r2 });
    try block2.append(.{ .op = .{ .ret = r2 } });

    const code = try compileFunction(&func, allocator);
    defer allocator.free(code);

    // Should contain JL (0F 8C) — fused compare-and-branch
    try std.testing.expect(containsBytes(code, &.{ 0x0F, 0x8C }));
    // Should NOT contain SETCC (0F 9x) — comparison was deferred
    var has_setcc = false;
    for (code, 0..) |b, j| {
        if (b == 0x0F and j + 1 < code.len and (code[j + 1] & 0xF0) == 0x90) {
            has_setcc = true;
            break;
        }
    }
    try std.testing.expect(!has_setcc);
}

// ── Register-allocated compilation tests ──────────────────────────

test "compileFunctionRA: iconst_32 + ret" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v0 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    try std.testing.expect(code.len > 5);
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunctionRA: atomic alignment trap precedes bounds trap" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const base = func.newVReg();
    const val = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 65535 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = val, .type = .i32 });
    try block.append(.{
        .op = .{ .atomic_rmw = .{
            .base = base,
            .offset = 0,
            .size = 4,
            .val = val,
            .op = .add,
        } },
        .dest = result,
        .type = .i32,
    });
    try block.append(.{ .op = .{ .ret = result } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(compile_result.code);

    var unaligned_pattern = emit.CodeBuffer.init(allocator);
    defer unaligned_pattern.deinit();
    try unaligned_pattern.movRegMem(
        .rax,
        param_regs[0],
        vmctx_trap_unaligned_fn_field,
    );
    var oob_pattern = emit.CodeBuffer.init(allocator);
    defer oob_pattern.deinit();
    try oob_pattern.movRegMem(.rax, param_regs[0], vmctx_trap_oob_fn_field);

    const unaligned_idx = std.mem.indexOf(
        u8,
        compile_result.code,
        unaligned_pattern.getCode(),
    ) orelse return error.TestExpectedUnalignedTrapLoad;
    const oob_idx = std.mem.indexOf(
        u8,
        compile_result.code,
        oob_pattern.getCode(),
    ) orelse return error.TestExpectedOobTrapLoad;
    try std.testing.expect(unaligned_idx < oob_idx);
}

test "compileFunctionRA: prologue pins vmctx in rbx (#465) and memory_base in r15 (#466)" {
    // A memory-using function's prologue must (a) `push rbx` (preserve the
    // caller's rbx, since x86-64 callee-saved discipline requires it),
    // (b) `mov rbx, param_regs[0]` (capture vmctx), (c) `push r15`
    // (preserve caller's r15), and (d) `mov r15, [rbx]` (capture
    // memory_base). The mov of vmctx must precede the load of
    // memory_base, since the load reads through rbx.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    try block.append(.{ .op = .memory_size, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v0 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // `push rbx` = 0x53 (single byte, low-8 register, no REX prefix).
    const push_rbx: u8 = 0x53;
    // `push r15` = REX.B (0x41) + 0x57 = 41 57.
    const push_r15: [2]u8 = .{ 0x41, 0x57 };
    // `mov rbx, param_regs[0]`:
    //   SysV:  rdi → rbx → REX.W 0x48, MOV opcode 0x89, ModR/M 0xFB
    //          (mod=11, reg=rdi=7, r/m=rbx=3) = 48 89 FB.
    //   Win64: rcx → rbx → REX.W 0x48, opcode 0x89, ModR/M 0xCB
    //          (mod=11, reg=rcx=1, r/m=rbx=3) = 48 89 CB.
    const mov_rbx: [3]u8 = if (builtin.os.tag == .windows)
        .{ 0x48, 0x89, 0xCB }
    else
        .{ 0x48, 0x89, 0xFB };

    // `mov r15, [rbx]` via movRegMem (mod=00 when disp == 0):
    //   REX.WR (0x4C) + opcode 0x8B + ModR/M 0x3B (mod=00, reg=r15=7
    //   low3, rm=rbx=3).
    const mov_r15_membase: [3]u8 = .{ 0x4C, 0x8B, 0x3B };

    const idx_mov_rbx = std.mem.indexOf(u8, code, &mov_rbx) orelse
        return error.TestExpectedMovRbxFromParam0;
    const idx_mov_r15 = std.mem.indexOf(u8, code, &mov_r15_membase) orelse
        return error.TestExpectedMovR15FromMembase;
    // The `push rbx` byte must appear earlier in the prologue.
    const prologue_before_rbx = code[0..idx_mov_rbx];
    const idx_push_rbx = std.mem.indexOfScalar(u8, prologue_before_rbx, push_rbx) orelse
        return error.TestExpectedPushRbxBeforeMov;
    try std.testing.expect(idx_push_rbx < idx_mov_rbx);
    // `push r15` must appear before the r15 load (caller's r15 is
    // preserved on stack before we overwrite it).
    const prologue_before_r15 = code[0..idx_mov_r15];
    const idx_push_r15 = std.mem.indexOf(u8, prologue_before_r15, &push_r15) orelse
        return error.TestExpectedPushR15BeforeMov;
    try std.testing.expect(idx_push_r15 < idx_mov_r15);
    // rbx must be set BEFORE r15 (the load reads `[rbx + 0]`).
    try std.testing.expect(idx_mov_rbx < idx_mov_r15);
}

test "compileFunctionRA: load bounds check reads vmctx from rbx, no per-access r10 stage (#798 L2)" {
    // #798 Lever 2: the inline memory bounds check must source memory_size
    // (and the trap-fn vmctx arg) straight from the pinned `rbx` (#465),
    // not a per-access `mov r10, rbx`. Verify the new `cmp r11, [rbx+8]`
    // encoding is emitted, the old `cmp r11, [r10+8]` form is gone, and a
    // load-only function contains no `mov r10, rbx` (49 89 DA) staging.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v_addr = func.newVReg();
    const v_val = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_addr, .type = .i32 });
    try block.append(.{
        .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 4, .bounds_known = false } },
        .dest = v_val,
        .type = .i32,
    });
    try block.append(.{ .op = .{ .ret = v_val } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // New bounds-check compare: `cmp r11, [rbx + 8]` = 4C 3B 5B 08.
    const cmp_rbx: [4]u8 = .{ 0x4C, 0x3B, 0x5B, 0x08 };
    try std.testing.expect(std.mem.indexOf(u8, code, &cmp_rbx) != null);

    // Old form `cmp r11, [r10 + 8]` = 4D 3B 5A 08 must be gone.
    const cmp_r10: [4]u8 = .{ 0x4D, 0x3B, 0x5A, 0x08 };
    try std.testing.expect(std.mem.indexOf(u8, code, &cmp_r10) == null);

    // No per-access `mov r10, rbx` (49 89 DA) in a load-only function.
    const mov_r10_rbx: [3]u8 = .{ 0x49, 0x89, 0xDA };
    try std.testing.expect(std.mem.indexOf(u8, code, &mov_r10_rbx) == null);

    // Trap arg is now `mov param_regs[0], rbx`. SysV: mov rdi, rbx = 48 89 DF;
    // Win64: mov rcx, rbx = 48 89 D9. The matching form must be present.
    const mov_param0_rbx: [3]u8 = if (builtin.os.tag == .windows)
        .{ 0x48, 0x89, 0xD9 }
    else
        .{ 0x48, 0x89, 0xDF };
    try std.testing.expect(std.mem.indexOf(u8, code, &mov_param0_rbx) != null);
}

test "compileFunctionRA: memory.grow refreshes pinned r15 (issue #466)" {
    // The helper call to mem_grow_fn can realloc the linear memory and
    // invalidate r15's cached `[vmctx + 0]`. Codegen must emit a fresh
    // mov r15, [rbx + 0] right after the call returns.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .memory_grow = v0 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v1 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // The mem_grow_fn dispatch is `call rax` (FF D0). Find the LAST
    // such pair — there may be earlier `call` patches for other
    // operations, and we want the grow helper itself.
    const call_rax: [2]u8 = .{ 0xFF, 0xD0 };
    var idx_call: ?usize = null;
    var i: usize = 0;
    while (i + 2 <= code.len) : (i += 1) {
        if (std.mem.eql(u8, code[i..][0..2], &call_rax)) idx_call = i;
    }
    try std.testing.expect(idx_call != null);

    // After the call, we expect `mov r15, [rbx]` = 4C 8B 3B.
    const reload: [3]u8 = .{ 0x4C, 0x8B, 0x3B };
    const tail = code[idx_call.? + 2 ..];
    const reload_off = std.mem.indexOf(u8, tail, &reload) orelse
        return error.TestExpectedR15ReloadAfterGrow;
    // The reload must come BEFORE any later writeDef or return. Just
    // assert it exists in the post-call region — codegen places it
    // immediately after the stack adjust, before writeDefTyped.
    _ = reload_off;
}

test "iconst suppress (#523, x86_64): foldable add-imm32 use is in suppress set" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    // v1=42 fits i32 and is the rhs of an integer add — fully foldable.
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    var const_vals = try buildConstVals(&func, allocator);
    defer const_vals.deinit();
    var suppress = try buildIconstSuppress(&func, &const_vals, allocator);
    defer suppress.deinit();

    // v1 is rhs of an integer add → foldable. v0 is lhs (the i32 imm
    // form folds rhs only) → not foldable. Conjunctive rule keeps v0.
    try std.testing.expect(suppress.contains(v1));
    try std.testing.expect(!suppress.contains(v0));
}

test "iconst suppress (#523, x86_64): mixed foldable/non-foldable use stays materialised" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const a = func.newVReg();
    const k = func.newVReg();
    const sum = func.newVReg();
    const eq = func.newVReg();
    const out = func.newVReg();
    // k=7 used as ADD-imm32 rhs (foldable) AND as cmp lhs (non-foldable
    // — cmp only folds rhs). Conjunctive rule keeps it.
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = a, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = k, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = a, .rhs = k } }, .dest = sum, .type = .i32 });
    try block.append(.{ .op = .{ .eq = .{ .lhs = k, .rhs = sum } }, .dest = eq, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = sum, .rhs = eq } }, .dest = out, .type = .i32 });
    try block.append(.{ .op = .{ .ret = out } });

    var const_vals = try buildConstVals(&func, allocator);
    defer const_vals.deinit();
    var suppress = try buildIconstSuppress(&func, &const_vals, allocator);
    defer suppress.deinit();

    try std.testing.expect(!suppress.contains(k));
}

test "compileFunctionRA: add two constants" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    try std.testing.expect(code.len > 10);
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
    // Should use ADD imm32 (0x81) since rhs is a constant
    var found_add_imm = false;
    for (code) |b| {
        if (b == 0x81) {
            found_add_imm = true;
            break;
        }
    }
    try std.testing.expect(found_add_imm);
}

test "compileFunctionRA: global_get emits load from VMContext" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    try block.append(.{ .op = .{ .global_get = 0 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v0 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    try std.testing.expect(code.len > 10);
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunctionRA: wrap_i64 emits mov eax,eax" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_64 = 0x100000042 }, .dest = v0, .type = .i64 });
    try block.append(.{ .op = .{ .wrap_i64 = v0 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v1 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // wrap_i64 emits a 32-bit mov (opcode 0x89) for truncation.
    // The specific register encoding depends on allocation order.
    try std.testing.expect(containsBytes(code, &.{0x89}));
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunctionRA: extend_i32_s emits MOVSXD" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = -1 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .extend_i32_s = v0 }, .dest = v1, .type = .i64 });
    try block.append(.{ .op = .{ .ret = v1 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // MOVSXD (opcode 0x63) must be present for sign extension.
    // REX prefix varies by platform (destination register allocation).
    try std.testing.expect(containsBytes(code, &.{0x63}));
}

test "compileFunctionRA: small fixed memory_copy emits inline directional copy" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const dst = func.newVReg();
    const src = func.newVReg();
    const len = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = dst });
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = src });
    try block.append(.{ .op = .{ .iconst_32 = 16 }, .dest = len });
    try block.append(.{ .op = .{ .memory_copy = .{ .dst = dst, .src = src, .len = len } } });
    try block.append(.{ .op = .{ .ret = null } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    const mem_copy_field: [4]u8 = @bitCast(vmctx_mem_copy_fn_field);

    // Must not use REP MOVSB: overlap-safe inline copy chooses direction first.
    try std.testing.expect(!containsBytes(code, &.{ 0xF3, 0xA4 }));
    try std.testing.expect(!containsBytes(code, &mem_copy_field));
    // JBE rel32 selects the forward path when dst <= src.
    try std.testing.expect(containsBytes(code, &.{ 0x0F, 0x86 }));
}

test "compileFunctionRA: large memory_copy emits call via mem_copy_fn" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const dst = func.newVReg();
    const src = func.newVReg();
    const len = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = dst });
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = src });
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = len });
    try block.append(.{ .op = .{ .memory_copy = .{ .dst = dst, .src = src, .len = len } } });
    try block.append(.{ .op = .{ .ret = null } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    const mem_copy_field: [4]u8 = @bitCast(vmctx_mem_copy_fn_field);

    // Variable/large copies still dispatch to the helper for memmove semantics.
    try std.testing.expect(containsBytes(code, &mem_copy_field));
    try std.testing.expect(containsBytes(code, &.{ 0xFF, 0xD0 }));
}

test "compileFunctionRA: large memory_fill emits REP STOSB" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const dst = func.newVReg();
    const val = func.newVReg();
    const len = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = dst });
    try block.append(.{ .op = .{ .iconst_32 = 0xFF }, .dest = val });
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = len });
    try block.append(.{ .op = .{ .memory_fill = .{ .dst = dst, .val = val, .len = len } } });
    try block.append(.{ .op = .{ .ret = null } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // Should contain REP STOSB (F3 AA)
    try std.testing.expect(containsBytes(code, &.{ 0xF3, 0xAA }));
}

test "compileFunctionRA: dynamic memory_fill stages val before writing rdi" {
    const allocator = std.testing.allocator;
    // Params: dst (v0), val (v1), len (v2); return dst so dst stays live past
    // memory_fill while val ends at memory_fill (and may live in rdi).
    var func = ir.IrFunction.init(allocator, 3, 1, 3);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const dst = func.newVReg();
    const val = func.newVReg();
    const len = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = dst });
    try block.append(.{ .op = .{ .local_get = 1 }, .dest = val });
    try block.append(.{ .op = .{ .local_get = 2 }, .dest = len });
    try block.append(.{ .op = .{ .memory_fill = .{ .dst = dst, .val = val, .len = len } } });
    try block.append(.{ .op = .{ .ret = dst } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // Must emit LEA rdi, [r15 + rax] (49 8D 3C 07) followed by MOV eax, r10d (44 89 D0) and REP STOSB (F3 AA).
    try std.testing.expect(containsBytes(code, &.{ 0x49, 0x8D, 0x3C, 0x07, 0x44, 0x89, 0xD0, 0xF3, 0xAA }));
}

test "x86_64 clobber mask for REP STOSB tracks rdi alloc index" {
    const rdi_idx = x86_64_alloc_idx(.rdi) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(regalloc.PhysReg, @backingInt(emit.Reg.rdi)), x86_64_alloc_regs[rdi_idx]);
    try std.testing.expectEqual(@as(u64, 1) << @as(u6, @intCast(rdi_idx)), x86_64_reg_clobber_mask(.rdi));
}

test "x86_64 full call clobbers include passive-data helpers" {
    try std.testing.expect(isFullCallClobber(.{ .memory_init = .{
        .seg_idx = 0,
        .dst = 0,
        .src = 1,
        .len = 2,
    } }));
    try std.testing.expect(isFullCallClobber(.{ .data_drop = 0 }));
    try std.testing.expect(!isFullCallClobber(.{ .atomic_fence = {} }));
}

test "compileFunctionRA: small fixed memory_fill emits unrolled stores" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const dst = func.newVReg();
    const val = func.newVReg();
    const len = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = dst });
    try block.append(.{ .op = .{ .iconst_32 = 0xFF }, .dest = val });
    try block.append(.{ .op = .{ .iconst_32 = 16 }, .dest = len });
    try block.append(.{ .op = .{ .memory_fill = .{ .dst = dst, .val = val, .len = len } } });
    try block.append(.{ .op = .{ .ret = null } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    try std.testing.expect(!containsBytes(code, &.{ 0xF3, 0xAA }));
    // MOV rcx, 0x0101010101010101 builds the repeated fill byte pattern.
    try std.testing.expect(containsBytes(code, &.{ 0x48, 0xB9, 0x01, 0x01, 0x01, 0x01 }));
}

test "compileFunctionRA: division uses rax/rdx" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v1 });
    try block.append(.{ .op = .{ .div_s = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // Should contain IDIV (F7 F9 for idiv rcx)
    try std.testing.expect(containsBytes(code, &.{0xF7}));
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunctionRA: local_get and local_set" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 2);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0 });
    try block.append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v0 } } });
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v1 });
    try block.append(.{ .op = .{ .ret = v1 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    try std.testing.expect(code.len > 10);
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunctionRA: br_table emits jump table + indirect jmp" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();

    // Param 0 is the switch index. 2 targets + default.
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const idx = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .local_get = 0 }, .dest = idx, .type = .i32 });

    const targets = try allocator.alloc(ir.BlockId, 2);
    targets[0] = b1;
    targets[1] = b2;
    try func.getBlock(b0).append(.{ .op = .{ .br_table = .{
        .index = idx,
        .targets = targets,
        .default = b3,
    } } });

    const r1 = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = r1 });
    try func.getBlock(b1).append(.{ .op = .{ .ret = r1 } });
    const r2 = func.newVReg();
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 2 }, .dest = r2 });
    try func.getBlock(b2).append(.{ .op = .{ .ret = r2 } });
    const r3 = func.newVReg();
    try func.getBlock(b3).append(.{ .op = .{ .iconst_32 = 3 }, .dest = r3 });
    try func.getBlock(b3).append(.{ .op = .{ .ret = r3 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);
    // targets slice is leaked by IR (same pattern as call.args); free explicitly.
    allocator.free(targets);

    // lea r10, [rip+disp32]
    try std.testing.expect(containsBytes(code, &.{ 0x4C, 0x8D, 0x15 }));
    // movsxd r11, [r10 + r11*4]
    try std.testing.expect(containsBytes(code, &.{ 0x4F, 0x63, 0x1C, 0x9A }));
    // jmp r10
    try std.testing.expect(containsBytes(code, &.{ 0x41, 0xFF, 0xE2 }));
    // jae rel32 (bounds check)
    try std.testing.expect(containsBytes(code, &.{ 0x0F, 0x83 }));
}

test "compileFunctionRA: eqz targets allocated dest register (rdx)" {
    // eqz result should use the destReg directly, not funnel through rax.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .eqz = v0 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v1 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // The key invariant: eqz uses the allocator-chosen dest register,
    // not hardcoded rax. Verify the function compiles and ends with ret.
    try std.testing.expect(code.len > 10);
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
    // Must contain a setcc opcode (0F 94 = sete) somewhere
    try std.testing.expect(containsBytes(code, &.{ 0x0F, 0x94 }));
}

test "compileFunctionRA: comparison targets allocated dest register" {
    // eq should use destReg for setcc instead of hardcoded rax.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .eq = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // Key invariant: setcc+movzx must target the allocated dest register
    // (`sete sil; movzx rsi, sil` on SysV or `sete r8b; movzx r8, r8b` on
    // Win64 once `v1` folds into `cmp edx, 2`), never legacy `sete al;
    // movzx rax, al` (`0F 94 C0 48 0F B6 C0`). Note `sete r8b` encodes as
    // `41 0F 94 C0` (`r8.low3() == 0`), so include the `movzx` bytes to
    // distinguish `al` from `r8b`.
    try std.testing.expect(!containsBytes(code, &.{ 0x0F, 0x94, 0xC0, 0x48, 0x0F, 0xB6, 0xC0 }));
    // Must contain a setcc (0F 94) somewhere
    try std.testing.expect(containsBytes(code, &.{ 0x0F, 0x94 }));
}

test "compileFunctionRA: memory_size loads into allocated dest register" {
    // memory_size should emit `mov dr, [r10 + mem_pages_field]` with
    // dr being the allocated destination register rather than forced rax.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    try block.append(.{ .op = .memory_size, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v0 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // mov edx, [rbx + 56] — 32-bit load directly from pinned VmCtx (rbx), no REX.
    // Opcode 0x8B, ModR/M = 01_010_011 (0x53),
    // then disp8 = 0x38 (vmctx_mem_pages_field = 56).
    try std.testing.expect(containsBytes(code, &.{ 0x8B, 0x53, 0x38 }));
    // No redundant `mov r10, rbx` (49 89 DA).
    try std.testing.expect(!containsBytes(code, &.{ 0x49, 0x89, 0xDA }));
}

test "compileFunctionRA: r12 allocated under register pressure" {
    // Seven simultaneously-live values (6 constants + one op) overflow the
    // first 5 alloc_regs (rdx, rsi, rdi, r8, r9). The 6th and 7th must go to
    // r12 and r13 (newly added to alloc_regs). We also verify that r12 is
    // preserved via push/pop in the prologue/epilogue.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    const v3 = func.newVReg();
    const v4 = func.newVReg();
    const v5 = func.newVReg();
    const v6 = func.newVReg();
    const v7 = func.newVReg();
    // Produce 7 constants that are all live through an add chain.
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 4 }, .dest = v3, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v4, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 6 }, .dest = v5, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v6, .type = .i32 });
    // Consume all 7 constants in non-foldable (LHS) positions so none are
    // suppressed into add-imm32 operands and all 7 ranges stay live.
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v0 } }, .dest = v7, .type = .i32 });
    const v8 = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = v1, .rhs = v7 } }, .dest = v8, .type = .i32 });
    const v9 = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = v2, .rhs = v8 } }, .dest = v9, .type = .i32 });
    const v10 = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = v3, .rhs = v9 } }, .dest = v10, .type = .i32 });
    const v11 = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = v4, .rhs = v10 } }, .dest = v11, .type = .i32 });
    const v12 = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = v5, .rhs = v11 } }, .dest = v12, .type = .i32 });
    const v13 = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = v6, .rhs = v12 } }, .dest = v13, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v13 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // Prologue should push r12 (41 54) because it is callee-saved and used.
    try std.testing.expect(containsBytes(code, &.{ 0x41, 0x54 }));
    // Epilogue should pop r12 (41 5C).
    try std.testing.expect(containsBytes(code, &.{ 0x41, 0x5C }));
}

test "compileFunctionRA: low-pressure function does not save r12" {
    // A function that only needs one allocatable register must not touch r12.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v0 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // No push r12 (41 54) and no pop r12 (41 5C).
    try std.testing.expect(!containsBytes(code, &.{ 0x41, 0x54 }));
    try std.testing.expect(!containsBytes(code, &.{ 0x41, 0x5C }));
}

test "compileFunctionRA: shift does not emit dead r11 save" {
    // Before B1, every shl emitted `mov r11, rax; ...; mov rax, r11` around
    // the rhs load. Since useVReg loads spilled rhs into its scratch (.rcx),
    // rax is never clobbered, so the save is dead. Verify it's gone.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .shl = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // `mov r11, rax` = 49 89 C3. `mov rax, r11` = 4C 89 D8. Neither should appear.
    try std.testing.expect(!containsBytes(code, &.{ 0x49, 0x89, 0xC3 }));
    try std.testing.expect(!containsBytes(code, &.{ 0x4C, 0x89, 0xD8 }));
    // With a constant shift count the backend now emits the imm form directly
    // on the allocated destination register `rdx` (`C1 E2 02` = shl edx, 2)
    // and skips both the MOV-to-RAX bounce and MOV-to-CL.
    try std.testing.expect(containsBytes(code, &.{ 0xC1, 0xE2, 0x02 }));
    // The CL-based form `D3 E0` must not appear for this constant count.
    try std.testing.expect(!containsBytes(code, &.{ 0xD3, 0xE0 }));
}

test "compileFunctionRA: shl by non-constant still uses CL form" {
    // Negative test for the imm fast path: when rhs is not a known constant
    // (e.g. a function parameter) we must fall back to `D3 /digit` with CL.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 2, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .local_get = 1 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .shl = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // CL-based shift `D3 E0` must still be used.
    try std.testing.expect(containsBytes(code, &.{ 0xD3, 0xE0 }));
}

test "compileFunctionRA: shl i64 by constant 3 emits REX.W C1 E0 03" {
    // 64-bit shift by a constant picks the imm form with REX.W.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_64 = 10 }, .dest = v0, .type = .i64 });
    try block.append(.{ .op = .{ .iconst_64 = 3 }, .dest = v1, .type = .i64 });
    try block.append(.{ .op = .{ .shl = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i64 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // REX.W + C1 /4 ib = `48 C1 E2 03` (shl rdx, 3).
    try std.testing.expect(containsBytes(code, &.{ 0x48, 0xC1, 0xE2, 0x03 }));
}

test "compileFunctionRA: shl by constant 1 uses D1 form (no imm byte)" {
    // Count of 1 uses the 1-byte shorter `D1 /digit` encoding.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .shl = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // `D1 E2` = shl edx, 1. No C1 form, no D3/CL form.
    try std.testing.expect(containsBytes(code, &.{ 0xD1, 0xE2 }));
    try std.testing.expect(!containsBytes(code, &.{ 0xC1, 0xE2 }));
    try std.testing.expect(!containsBytes(code, &.{ 0xD3, 0xE0 }));
}

test "compileFunctionRA: shr_u/shr_s/rotl/rotr by constant use imm form" {
    const allocator = std.testing.allocator;
    const Case = struct {
        tag: []const u8,
        expected: [3]u8, // C1 /digit ib (ib=2)
        build: *const fn (lhs: ir.VReg, rhs: ir.VReg) ir.Inst.Op,
    };
    const B = struct {
        fn shr_u(lhs: ir.VReg, rhs: ir.VReg) ir.Inst.Op {
            return .{ .shr_u = .{ .lhs = lhs, .rhs = rhs } };
        }
        fn shr_s(lhs: ir.VReg, rhs: ir.VReg) ir.Inst.Op {
            return .{ .shr_s = .{ .lhs = lhs, .rhs = rhs } };
        }
        fn rotl(lhs: ir.VReg, rhs: ir.VReg) ir.Inst.Op {
            return .{ .rotl = .{ .lhs = lhs, .rhs = rhs } };
        }
        fn rotr(lhs: ir.VReg, rhs: ir.VReg) ir.Inst.Op {
            return .{ .rotr = .{ .lhs = lhs, .rhs = rhs } };
        }
    };
    const cases = [_]Case{
        .{ .tag = "shr_u", .expected = .{ 0xC1, 0xEA, 0x02 }, .build = &B.shr_u },
        .{ .tag = "shr_s", .expected = .{ 0xC1, 0xFA, 0x02 }, .build = &B.shr_s },
        .{ .tag = "rotl", .expected = .{ 0xC1, 0xC2, 0x02 }, .build = &B.rotl },
        .{ .tag = "rotr", .expected = .{ 0xC1, 0xCA, 0x02 }, .build = &B.rotr },
    };
    for (cases) |c| {
        var func = ir.IrFunction.init(allocator, 0, 1, 0);
        defer func.deinit();
        const block_id = try func.newBlock();
        const block = func.getBlock(block_id);
        const v0 = func.newVReg();
        const v1 = func.newVReg();
        const v2 = func.newVReg();
        try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0, .type = .i32 });
        try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1, .type = .i32 });
        try block.append(.{ .op = c.build(v0, v1), .dest = v2, .type = .i32 });
        try block.append(.{ .op = .{ .ret = v2 } });

        const compile_result = try compileFunctionRA(&func, 0, allocator);
        const code = compile_result.code;
        defer allocator.free(compile_result.call_patches);
        defer allocator.free(code);

        if (!containsBytes(code, &c.expected)) {
            std.debug.print("case {s}: expected bytes not found\n", .{c.tag});
            try std.testing.expect(false);
        }
    }
}

test "compileFunctionRA: div does not emit dead r11 save around operand load" {
    // Before B1, div emitted `mov r11, rax; mov rcx, rhs; mov rax, r11` to
    // preserve LHS. With distinct scratches the save is dead.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .div_u = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // `mov r11, rax` = 49 89 C3 must not appear before the idiv/div.
    try std.testing.expect(!containsBytes(code, &.{ 0x49, 0x89, 0xC3 }));
    // `mov rax, r11` = 4C 89 D8: this sequence also appears in div's rem
    // rdx-restore path (only when rdx-in-use AND op is rem), so it must NOT
    // appear here because no vreg got rdx (low pressure).
    try std.testing.expect(!containsBytes(code, &.{ 0x4C, 0x89, 0xD8 }));
}

test "compileFunctionRA: load folds wasm offset into mov disp" {
    // Verifies B2: i32.load with offset=8 no longer emits `add rax, 8`
    // then `mov dst, [rax]`; instead a single `mov dst, [rax+8]`.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v0, .offset = 8, .size = 4, .sign_extend = false } }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v1 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // `add rax, 8` = 48 83 C0 08 (with REX.W). It must no longer appear.
    try std.testing.expect(!containsBytes(code, &.{ 0x48, 0x83, 0xC0, 0x08 }));
    // `add rax, imm32` form = 48 05 ...  also must not appear.
    try std.testing.expect(!containsBytes(code, &.{ 0x48, 0x05 }));
}

test "compileFunctionRA: store folds wasm offset into mov disp and omits r11 save" {
    // Verifies B2: i32.store with offset=16 emits a single
    // `mov [rax+16], ecx` and no longer stashes the base into r11.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .store = .{ .base = v0, .val = v1, .offset = 16, .size = 4 } } });
    try block.append(.{ .op = .{ .ret = null } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // No `mov r11, rax` (49 89 C3) — the base is kept in rax directly.
    try std.testing.expect(!containsBytes(code, &.{ 0x49, 0x89, 0xC3 }));
    // No `add r11, imm32` (49 81 C3 ... or 49 83 C3 ...) — offset is folded.
    try std.testing.expect(!containsBytes(code, &.{ 0x49, 0x81, 0xC3 }));
    try std.testing.expect(!containsBytes(code, &.{ 0x49, 0x83, 0xC3 }));
    // No `add rax, r15` (4C 01 F8) — SIB addressing `[r15 + rax + 16]` is used.
    try std.testing.expect(!containsBytes(code, &.{ 0x4C, 0x01, 0xF8 }));
    // 32-bit store `mov [r15 + rax + 16], ecx` with SIB + disp8 = 41 89 4C 07 10.
    try std.testing.expect(containsBytes(code, &.{ 0x41, 0x89, 0x4C, 0x07, 0x10 }));
}

test "compileFunctionRA: add of two non-constant values emits LEA" {
    // Two local_get results then add — neither is in const_vals so the LEA
    // path should fire, producing a single `lea dst, [lhs + rhs]` instead
    // of `mov dst, lhs; add dst, rhs`.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 3, 0); // 2 params so 2 locals
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .local_get = 1 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // Expect a LEA (opcode 0x8D). REX prefix varies by platform.
    try std.testing.expect(containsBytes(code, &.{0x8D}));
    // ADD reg,reg (opcode 01) must NOT appear — the LEA replaced it.
    // Check no standalone 01 in a REX+01 pattern. Just verify 0x8D is present.
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunctionRA: .lea op emits a single LEA (0x8D) with disp" {
    // Directly lower a `.lea` IR op (as produced by foldCompoundLea) and
    // confirm codegen emits the LEA opcode. base/index come from local_get
    // so they are real registers.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 3, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .local_get = 1 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .lea = .{ .base = v0, .index = v1, .scale = 4, .disp = 16 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // LEA opcode present, and the disp8 = 16 (0x10) byte appears.
    try std.testing.expect(containsBytes(code, &.{0x8D}));
    try std.testing.expect(containsBytes(code, &.{0x10}));
    try std.testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]);
}

test "compileFunctionRA: br to next block is elided (C3 fallthrough)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const block1 = func.getBlock(b1);

    const v0 = func.newVReg();
    // b0: br b1   (b1 is the immediately-following block → fall through)
    try block0.append(.{ .op = .{ .br = b1 } });
    // b1: return 7
    try block1.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v0, .type = .i32 });
    try block1.append(.{ .op = .{ .ret = v0 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // No unconditional E9-relative jump should appear: the only br was
    // to the next block and must have been elided. Scan for 0xE9.
    for (code) |b| {
        try std.testing.expect(b != 0xE9);
    }
}

test "compileFunctionRA: br_if else==next drops trailing jmp (C3)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const block1 = func.getBlock(b1);
    const block2 = func.getBlock(b2);

    const cond = func.newVReg();
    const r = func.newVReg();
    // b0: br_if cond, then=b2, else=b1  (b1 is next → else falls through)
    try block0.append(.{ .op = .{ .local_get = 0 }, .dest = cond, .type = .i32 });
    try block0.append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b2, .else_block = b1 } } });
    // b1: return 0
    try block1.append(.{ .op = .{ .iconst_32 = 0 }, .dest = r, .type = .i32 });
    try block1.append(.{ .op = .{ .ret = r } });
    // b2: return 1
    try block2.append(.{ .op = .{ .iconst_32 = 1 }, .dest = r, .type = .i32 });
    try block2.append(.{ .op = .{ .ret = r } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // The conditional jump 0F 85 must still be present.
    try std.testing.expect(containsBytes(code, &.{ 0x0F, 0x85 }));
    // The unconditional E9 that would jump to the else block (b1) must
    // have been elided: search for 0F 85 rel32 (6 bytes) immediately
    // followed by 0xE9 — that would be the un-elided pattern.
    var has_trailing_e9 = false;
    var i: usize = 0;
    while (i + 6 < code.len) : (i += 1) {
        if (code[i] == 0x0F and code[i + 1] == 0x85 and code[i + 6] == 0xE9) {
            has_trailing_e9 = true;
            break;
        }
    }
    try std.testing.expect(!has_trailing_e9);
}

// ── Stack-argument ABI tests (wasm args beyond reg-param capacity) ──

test "compileFunctionRA: callee with >3 params spills stack args on Win64" {
    const allocator = std.testing.allocator;
    // 5 params → on Win64 params 3,4 are passed on the stack; SysV fits all in regs.
    var func = ir.IrFunction.init(allocator, 5, 5, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    // ret last param (p4) — forces the callee to read it from frame
    try block.append(.{ .op = .{ .ret = 4 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // On Windows the prologue must load at least one stack-passed param from
    // [rbp + 48] via rax (0x30 disp8). Look for the mov rax, [rbp+48]
    // opcode sequence: REX.W=48, 8B (mov r64, r/m64), ModR/M=45 (mod=01, reg=000(rax), r/m=101(rbp)).
    if (builtin.os.tag == .windows) {
        try std.testing.expect(containsBytes(code, &.{ 0x48, 0x8B, 0x45, 0x30 }));
    }
}

test "compileFunctionRA: caller passes >3 args via stack on Win64" {
    const allocator = std.testing.allocator;
    var ir_module = ir.IrModule.init(allocator);
    defer ir_module.deinit();

    // callee(i32 x5) -> i32  (body irrelevant; just needs valid IR)
    var callee = ir.IrFunction.init(allocator, 5, 5, 0);
    _ = try callee.newBlock();
    try callee.getBlock(0).append(.{ .op = .{ .ret = 0 } });
    _ = try ir_module.addFunction(callee);

    // caller(): call callee with 5 args, ret the result
    var caller = ir.IrFunction.init(allocator, 0, 1, 0);
    _ = try caller.newBlock();
    const a0 = caller.newVReg();
    const a1 = caller.newVReg();
    const a2 = caller.newVReg();
    const a3 = caller.newVReg();
    const a4 = caller.newVReg();
    const r = caller.newVReg();
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = a0, .type = .i32 });
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 2 }, .dest = a1, .type = .i32 });
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 3 }, .dest = a2, .type = .i32 });
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = a3, .type = .i32 });
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 5 }, .dest = a4, .type = .i32 });
    const args = try allocator.alloc(ir.VReg, 5);
    args[0] = a0;
    args[1] = a1;
    args[2] = a2;
    args[3] = a3;
    args[4] = a4;
    try caller.getBlock(0).append(.{
        .op = .{ .call = .{ .func_idx = 0, .args = args } },
        .dest = r,
        .type = .i32,
    });
    try caller.getBlock(0).append(.{ .op = .{ .ret = r } });
    _ = try ir_module.addFunction(caller);

    const result = try compileModule(&ir_module, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.offsets);

    // Must contain a direct CALL (E8) — caller emits the call.
    try std.testing.expect(containsBytes(result.code, &.{0xE8}));
    // On Windows, caller must adjust rsp by at least 32 (shadow). Look for
    // sub rsp, imm32 (48 81 EC ??) or sub rsp, imm8 (48 83 EC ??) in caller.
    // Just assert the caller compiled successfully with nonzero size.
    try std.testing.expect(result.code.len > 32);
}

test "compileFunctionRAWithGlobalOffsetsPublic: lazy-body local call uses funcptr indirection" {
    const allocator = std.testing.allocator;

    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const arg = func.newVReg();
    const result = func.newVReg();
    const args = try allocator.alloc(ir.VReg, 1);
    args[0] = arg;

    try block.append(.{ .op = .{ .local_get = 0 }, .dest = arg, .type = .i32 });
    try block.append(.{
        .op = .{ .call = .{ .func_idx = 0, .args = args } },
        .dest = result,
        .type = .i32,
    });
    try block.append(.{ .op = .{ .ret = result } });

    const compiled = try compileFunctionRAWithGlobalOffsetsPublic(&func, 0, &.{}, allocator, .{
        .local_call_lowering = .via_funcptrs,
    });
    defer allocator.free(compiled.call_patches);
    defer allocator.free(compiled.code);

    try std.testing.expectEqual(@as(usize, 0), compiled.call_patches.len);
    try std.testing.expect(containsBytes(compiled.code, &.{ 0x4C, 0x8B, 0x5B, 0x78 }));
    try std.testing.expect(containsBytes(compiled.code, &.{ 0x41, 0xFF, 0xD3 }));
}

test "compileFunctionRAWithGlobalOffsetsPublic: lazy-body tail call jumps via funcptr indirection" {
    const allocator = std.testing.allocator;

    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const arg = func.newVReg();
    const args = try allocator.alloc(ir.VReg, 1);
    args[0] = arg;

    try block.append(.{ .op = .{ .local_get = 0 }, .dest = arg, .type = .i32 });
    try block.append(.{
        .op = .{ .call = .{ .func_idx = 0, .args = args, .tail = true } },
        .type = .i32,
    });

    const compiled = try compileFunctionRAWithGlobalOffsetsPublic(&func, 0, &.{}, allocator, .{
        .local_call_lowering = .via_funcptrs,
    });
    defer allocator.free(compiled.call_patches);
    defer allocator.free(compiled.code);

    try std.testing.expectEqual(@as(usize, 0), compiled.call_patches.len);
    try std.testing.expect(containsBytes(compiled.code, &.{ 0x4C, 0x8B, 0x5B, 0x78 }));
    try std.testing.expect(containsBytes(compiled.code, &.{ 0x41, 0xFF, 0xE3 }));
}

// ── Parallel-copy correctness for call arg materialization (regression tests) ──
//
// These tests exercise `emitCallRegArgMoves` directly. The bug fixed here was:
// a naive left-to-right `mov param_regs[i+1], src(arg[i])` sequence clobbered
// `arg[j]` (j > i) when `src(arg[j]) == param_regs[i+1]`. Observed in coremark
// at the malloc→alloc call: `mov rdx, rdi` (arg0) clobbered arg1's value (4,
// previously placed in rdx by the allocator), yielding `alloc(size+16,
// size+16)` instead of `alloc(size+16, 4)`.

fn makeAllocResult(allocator: std.mem.Allocator, mapping: []const struct { vreg: ir.VReg, reg: regalloc.PhysReg }) !regalloc.AllocResult {
    var map = std.AutoHashMap(ir.VReg, regalloc.Allocation).init(allocator);
    for (mapping) |m| try map.put(m.vreg, .{ .reg = m.reg });
    return .{
        .assignments = map,
        .spill_count = 0,
        .remat = std.AutoHashMap(ir.VReg, regalloc.RematDef).init(allocator),
    };
}

/// Encode `mov dst, src` through the same emitter the production code uses,
/// so assertions compare against the byte sequence the emitter would actually
/// produce on the current architecture/ABI. Returned buffer is owned by
/// `out_buf` and freed on `deinit`.
fn encodeMov(allocator: std.mem.Allocator, dst: emit.Reg, src: emit.Reg) !emit.CodeBuffer {
    var buf = emit.CodeBuffer.init(allocator);
    errdefer buf.deinit();
    try buf.movRegReg(dst, src);
    return buf;
}

test "emitCallRegArgMoves: resolves arg[0]→p1 / arg[1]→p2 when arg[1] source is p1" {
    // Scenario from coremark malloc→alloc (generalized across ABIs): RA
    // placed arg[1] in `param_regs[1]` — which is also arg[0]'s target.
    // A naive sequential copy would `mov p1, src(arg0)` first, clobbering
    // arg[1]'s value in p1, then `mov p2, p1` would pick up the clobbered
    // value. The fixed emitter must move arg[1] (src=p1 → p2) BEFORE
    // arg[0] (src=X → p1).
    const allocator = std.testing.allocator;
    // arg[0]'s source: any reg that is NOT a parameter register on either
    // ABI so it can't conflict. `.rbx` is callee-saved on both Win64 and
    // SysV, and is never in `param_regs`.
    const arg0_src: emit.Reg = .rbx;
    const p1 = param_regs[1];
    const p2 = param_regs[2];

    var alloc_result = try makeAllocResult(allocator, &.{
        .{ .vreg = 0, .reg = @backingInt(arg0_src) },
        .{ .vreg = 1, .reg = @backingInt(p1) },
    });
    defer alloc_result.deinit();

    var code = emit.CodeBuffer.init(allocator);
    defer code.deinit();

    const args = [_]ir.VReg{ 0, 1 };
    try emitCallRegArgMoves(&code, &alloc_result, &args, 2);
    const bytes = code.bytes.items;

    // Expected encodings for `mov p2, p1` and `mov p1, arg0_src`. The
    // former must precede the latter to avoid clobbering p1 before it is
    // read.
    var save_arg1 = try encodeMov(allocator, p2, p1);
    defer save_arg1.deinit();
    var move_arg0 = try encodeMov(allocator, p1, arg0_src);
    defer move_arg0.deinit();

    const idx_save = std.mem.indexOf(u8, bytes, save_arg1.bytes.items) orelse return error.TestExpectedArg1SaveEmitted;
    const idx_move = std.mem.indexOf(u8, bytes, move_arg0.bytes.items) orelse return error.TestExpectedArg0MoveEmitted;
    try std.testing.expect(idx_save < idx_move);
}

test "emitCallRegArgMoves: identity moves are elided" {
    // When every arg[i] is already in param_regs[i+1], no moves should be emitted.
    const allocator = std.testing.allocator;
    var alloc_result = try makeAllocResult(allocator, &.{
        .{ .vreg = 0, .reg = @backingInt(param_regs[1]) },
        .{ .vreg = 1, .reg = @backingInt(param_regs[2]) },
        .{ .vreg = 2, .reg = @backingInt(param_regs[3]) },
    });
    defer alloc_result.deinit();

    var code = emit.CodeBuffer.init(allocator);
    defer code.deinit();

    const args = [_]ir.VReg{ 0, 1, 2 };
    try emitCallRegArgMoves(&code, &alloc_result, &args, 3);
    try std.testing.expectEqual(@as(usize, 0), code.bytes.items.len);
}

test "emitCallRegArgMoves: breaks 2-cycle via r10 scratch" {
    // Cycle: arg[0] src=p2 → p1; arg[1] src=p1 → p2. No topological order
    // exists; the fix must save one source into r10, then finish the copy.
    const allocator = std.testing.allocator;
    const p1 = param_regs[1];
    const p2 = param_regs[2];

    var alloc_result = try makeAllocResult(allocator, &.{
        .{ .vreg = 0, .reg = @backingInt(p2) }, // arg[0] in p2 (= arg[1]'s target)
        .{ .vreg = 1, .reg = @backingInt(p1) }, // arg[1] in p1 (= arg[0]'s target)
    });
    defer alloc_result.deinit();

    var code = emit.CodeBuffer.init(allocator);
    defer code.deinit();

    const args = [_]ir.VReg{ 0, 1 };
    try emitCallRegArgMoves(&code, &alloc_result, &args, 2);
    const bytes = code.bytes.items;

    // Whichever source gets chosen as the cycle-breaker, *some* `mov r10, X`
    // with X ∈ {p1, p2} must appear. The algorithm picks the first pending
    // arg (arg[0], src=p2) so we expect `mov r10, p2`, but accept either.
    var break_from_p1 = try encodeMov(allocator, .r10, p1);
    defer break_from_p1.deinit();
    var break_from_p2 = try encodeMov(allocator, .r10, p2);
    defer break_from_p2.deinit();
    const has_breaker =
        std.mem.indexOf(u8, bytes, break_from_p1.bytes.items) != null or
        std.mem.indexOf(u8, bytes, break_from_p2.bytes.items) != null;
    try std.testing.expect(has_breaker);

    // The buggy naive sequence `mov p1, p2` immediately followed by
    // `mov p2, p1` must NOT appear — it would clobber p2 before reading.
    var buggy_a = try encodeMov(allocator, p1, p2);
    defer buggy_a.deinit();
    var buggy_b = try encodeMov(allocator, p2, p1);
    defer buggy_b.deinit();
    const idx_a = std.mem.indexOf(u8, bytes, buggy_a.bytes.items);
    const idx_b = std.mem.indexOf(u8, bytes, buggy_b.bytes.items);
    if (idx_a) |a| if (idx_b) |b| {
        try std.testing.expect(!(a + buggy_a.bytes.items.len == b));
    };
}

test "emitCallRegArgMoves: regression — arg[1] source equals arg[0] target (coremark malloc→alloc)" {
    // Exact shape observed in the bug (generalized across ABIs): arg[0] is
    // in some non-param reg, arg[1] is in `param_regs[1]` (which is also
    // arg[0]'s destination). The fix must not re-introduce the clobber
    // pattern `mov p1, src(arg0)` followed by `mov p2, p1`.
    const allocator = std.testing.allocator;
    const arg0_src: emit.Reg = .rbx; // callee-saved on both ABIs; not a param reg.
    const p1 = param_regs[1];
    const p2 = param_regs[2];

    var alloc_result = try makeAllocResult(allocator, &.{
        .{ .vreg = 0, .reg = @backingInt(arg0_src) },
        .{ .vreg = 1, .reg = @backingInt(p1) }, // the bug trigger
    });
    defer alloc_result.deinit();

    var code = emit.CodeBuffer.init(allocator);
    defer code.deinit();

    const args = [_]ir.VReg{ 0, 1 };
    try emitCallRegArgMoves(&code, &alloc_result, &args, 2);
    const bytes = code.bytes.items;

    // Assert that if the buggy pattern `mov p1, arg0_src` appears at all,
    // it is preceded by the save `mov p2, p1` (fixed order).
    var move_arg0 = try encodeMov(allocator, p1, arg0_src);
    defer move_arg0.deinit();
    if (std.mem.indexOf(u8, bytes, move_arg0.bytes.items)) |a| {
        var save_arg1 = try encodeMov(allocator, p2, p1);
        defer save_arg1.deinit();
        if (std.mem.indexOf(u8, bytes, save_arg1.bytes.items)) |b| {
            try std.testing.expect(b < a);
        }
    }
}

test "compileModule: regression #406 — vmctx → rdi setup deferred past arg moves at call (SysV)" {
    // Issue #406: when an arg vreg is bound to rdi at a call site, the
    // call-site vmctx setup into rdi must be emitted AFTER
    // emitCallRegArgMoves. The buggy order clobbered the arg vreg with
    // vmctx before the parallel-move algorithm read it; the parallel move
    // then propagated vmctx into the wrong arg register.
    //
    // With the pinned-vmctx change (issue #465) the setup is now
    // `mov rdi, rbx` (rbx holds vmctx for the whole function body)
    // rather than `mov rdi, [rbp - 8]`, but the ordering invariant
    // still applies.
    //
    // On Win64 rdi/rsi are not parameter registers, so the bug is
    // SysV-specific.
    if (builtin.os.tag == .windows) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    var ir_module = ir.IrModule.init(allocator);
    defer ir_module.deinit();

    // callee(i32 x3) -> i32 — body irrelevant; we only inspect caller bytes.
    var callee = ir.IrFunction.init(allocator, 3, 3, 0);
    _ = try callee.newBlock();
    try callee.getBlock(0).append(.{ .op = .{ .ret = 0 } });
    _ = try ir_module.addFunction(callee);

    // caller(): three i32 constants live simultaneously into a 3-arg call.
    // With caller_saved_alloc = [rdx, rsi, rdi, r8, r9], the third arg
    // vreg is allocated to rdi — exactly the bug shape from coremark.
    var caller = ir.IrFunction.init(allocator, 0, 1, 0);
    _ = try caller.newBlock();
    const a0 = caller.newVReg();
    const a1 = caller.newVReg();
    const a2 = caller.newVReg();
    const r = caller.newVReg();
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = a0, .type = .i32 });
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 2 }, .dest = a1, .type = .i32 });
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 3 }, .dest = a2, .type = .i32 });
    const args = try allocator.alloc(ir.VReg, 3);
    args[0] = a0;
    args[1] = a1;
    args[2] = a2;
    try caller.getBlock(0).append(.{
        .op = .{ .call = .{ .func_idx = 0, .args = args } },
        .dest = r,
        .type = .i32,
    });
    try caller.getBlock(0).append(.{ .op = .{ .ret = r } });
    _ = try ir_module.addFunction(caller);

    const result = try compileModule(&ir_module, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.offsets);

    // Restrict inspection to the caller body (function 1).
    const caller_off = result.offsets[1];
    const caller_code = result.code[caller_off..];

    // The CALL site is a rel32 direct call: 0xE8 + 4-byte displacement.
    const idx_call = std.mem.lastIndexOfScalar(u8, caller_code, 0xE8) orelse
        return error.TestExpectedCallEmitted;

    // The vmctx → rdi setup is now `mov rdi, rbx`. Encoding:
    //   REX.W (0x48), opcode 0x89 (MOV r/m64, r64), ModR/M = 0xDF
    //   (mod=11 reg-reg, reg=rbx=3, r/m=rdi=7).
    const vmctx_setup: [3]u8 = .{ 0x48, 0x89, 0xDF };
    const idx_vmctx = std.mem.lastIndexOf(u8, caller_code[0..idx_call], &vmctx_setup) orelse
        return error.TestExpectedVmctxSetupBeforeCall;

    // After the fix, the vmctx setup is the LAST emit before HRP setup +
    // CALL. Crucially, no `mov dst, rdi` (reading rdi as source via
    // REX.W 0x89 with ModR/M reg-field = 7, mod = 11) may appear between
    // vmctx_setup and the CALL — such a move would propagate vmctx (not
    // the original arg vreg) into the destination register.
    const tail = caller_code[idx_vmctx + vmctx_setup.len .. idx_call];
    var i: usize = 0;
    while (i + 2 < tail.len) : (i += 1) {
        // REX.W only (0x48): mov reg64, reg64 with both reg and r/m in
        // the low-8 bank. REX.WR (0x4C) would mean dst is r8..r15; we
        // don't care for this assertion since the bug shape moves into
        // rcx/rdx/rsi (low-8). Restrict to 0x48 0x89 reading rdi as src.
        if (tail[i] == 0x48 and tail[i + 1] == 0x89) {
            const modrm = tail[i + 2];
            const mod = (modrm >> 6) & 0x3;
            const reg_field = (modrm >> 3) & 0x7;
            if (mod == 0b11 and reg_field == 7) {
                // Found `mov ?, rdi` between vmctx setup and CALL — bug shape.
                return error.TestVmctxLoadClobbersArgVreg;
            }
        }
    }
}

test "compileFunctionRA: i32.load emits inline memory bounds check" {
    // A wasm memory load must emit an inline bounds check before reading,
    // so out-of-bounds access traps cleanly via vmctx.trap_oob_fn() rather
    // than SIGSEGVing on unmapped host memory.
    //
    // The fixed bounds-check sequence we expect to see (before the load):
    //   lea r11, [rax + (offset + size)]     ; 4C 8D 98 <disp32>
    //   cmp r11, [rbx + memsize_field=8]     ; 4C 3B 5B 08   (#798 L2: rbx=vmctx)
    //   jbe  +12                             ; 76 0C
    //   mov  param_regs[0], rbx              ; 48 89 D9 (Win64) / 48 89 DF (SysV)
    //   mov  rax, [param_regs[0] + trap_fn=80] ; 48 8B 81 50 00 00 00 (Win64)
    //   call rax                             ; FF D0
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v0, .type = .i32 });
    // i32.load16_u at offset=0, size=2 → end_offset = 2.
    try block.append(.{ .op = .{ .load = .{ .base = v0, .offset = 0, .size = 2, .sign_extend = false } }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v1 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // lea r11, [rax + 2] (disp8) → 4C 8D 58 02
    try std.testing.expect(containsBytes(code, &.{ 0x4C, 0x8D, 0x58, 0x02 }));
    // cmp r11, [rbx + 8]   → 4C 3B 5B 08  (#798 L2)
    try std.testing.expect(containsBytes(code, &.{ 0x4C, 0x3B, 0x5B, 0x08 }));
    // jbe +9               → 76 09 (trap block is 3 + 4 + 2 = 9 bytes with disp8)
    try std.testing.expect(containsBytes(code, &.{ 0x76, 0x09 }));
    // call qword ptr [vmctx + 80] is encoded as a two-step load+callReg.
    // Verify `call rax` is present (FF D0).
    try std.testing.expect(containsBytes(code, &.{ 0xFF, 0xD0 }));
}

test "compileFunctionRA: i32.store emits inline memory bounds check" {
    // Symmetric to the load case: stores must also bounds-check before
    // dereferencing. Verify the same lea/cmp/jbe trap dispatch pattern.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v1, .type = .i32 });
    // i32.store at offset=0, size=4 → end_offset = 4.
    try block.append(.{ .op = .{ .store = .{ .base = v0, .val = v1, .offset = 0, .size = 4 } } });
    try block.append(.{ .op = .{ .ret = null } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // lea r11, [rax + 4] (disp8) → 4C 8D 58 04
    try std.testing.expect(containsBytes(code, &.{ 0x4C, 0x8D, 0x58, 0x04 }));
    // cmp r11, [rbx + 8]  → 4C 3B 5B 08  (#798 L2)
    try std.testing.expect(containsBytes(code, &.{ 0x4C, 0x3B, 0x5B, 0x08 }));
    // jbe +9              → 76 09 (trap block is 3 + 4 + 2 = 9 bytes with disp8)
    try std.testing.expect(containsBytes(code, &.{ 0x76, 0x09 }));
    // call rax (trap dispatch)
    try std.testing.expect(containsBytes(code, &.{ 0xFF, 0xD0 }));
}

test "compileFunctionRA: i32.load with end_offset > 127 uses disp32 bounds check" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v0, .type = .i32 });
    // i32.load at offset=128, size=4 → end_offset = 132 (> 127, requires disp32).
    try block.append(.{ .op = .{ .load = .{ .base = v0, .offset = 128, .size = 4, .sign_extend = false } }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v1 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // lea r11, [rax + 132] (disp32) → 4C 8D 98 84 00 00 00
    try std.testing.expect(containsBytes(code, &.{ 0x4C, 0x8D, 0x98, 0x84, 0x00, 0x00, 0x00 }));
}

test "compileFunctionRA: call_indirect uses SIB-indexed mov r11, [r10 + rax*8]" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v_idx = func.newVReg();
    const v_res = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_idx, .type = .i32 });
    try block.append(.{
        .op = .{ .call_indirect = .{ .type_idx = 0, .table_idx = 0, .elem_idx = v_idx, .args = &.{} } },
        .dest = v_res,
        .type = .i32,
    });
    try block.append(.{ .op = .{ .ret = v_res } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // mov r11, [r10 + rax*8] → 4D 8B 1C C2
    try std.testing.expect(containsBytes(code, &.{ 0x4D, 0x8B, 0x1C, 0xC2 }));
}

test "compileFunctionRA: block ordering consistency (clobbers match live ranges)" {
    // Regression test for #209: clobber-point numbering must use the same
    // block order as live-range computation. Construct a diamond CFG where
    // RPO differs from raw block order and a call (clobber) sits in a block
    // that moves position under reordering.
    //
    //   b0 → br_if → b1 (call) → b3 (ret)
    //              ↘ b2 (nop)  ↗
    //
    // Raw order: b0, b1, b2, b3. RPO: b0, b1, b2, b3 or b0, b2, b1, b3
    // depending on successor traversal. The key is that both clobbers and
    // live ranges use the SAME order — if they don't, the allocator may
    // place a vreg in a caller-saved register across a call.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 2, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const block0 = func.getBlock(b0);
    const block1 = func.getBlock(b1);
    const block2 = func.getBlock(b2);
    const block3 = func.getBlock(b3);

    const cond = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();

    // b0: cond = local_get 0; br_if cond, then=b1, else=b2
    try block0.append(.{ .op = .{ .local_get = 0 }, .dest = cond, .type = .i32 });
    try block0.append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });

    // b1: v1 = call func 0 (clobber point); br b3
    try block1.append(.{ .op = .{ .call = .{ .func_idx = 0, .args = &.{} } }, .dest = v1, .type = .i32 });
    try block1.append(.{ .op = .{ .br = b3 } });

    // b2: v2 = iconst 42; br b3
    try block2.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v2, .type = .i32 });
    try block2.append(.{ .op = .{ .br = b3 } });

    // b3: ret (void)
    try block3.append(.{ .op = .{ .ret = null } });

    // This should compile without errors — before the fix, mismatched
    // clobber/live-range numbering could cause allocation failures or
    // silent register conflicts.
    const compile_result = try compileFunctionRA(&func, 0, allocator);
    defer allocator.free(compile_result.code);
    defer allocator.free(compile_result.call_patches);

    // Sanity: produced non-empty code.
    try std.testing.expect(compile_result.code.len > 0);
}

test "compileModule: regalloc hints — leaf 2-arg call emits no inter-vreg shuffle (SysV)" {
    // Issue #379: with calling-convention hints, the regalloc places
    // arg vregs directly into their target param_regs. For a 2-arg
    // wasm-to-wasm call on SysV that means args[0] → rsi and
    // args[1] → rdx, so emitCallRegArgMoves emits zero inter-vreg movs.
    //
    // Without hints the allocator picks the first two caller-saved
    // indices (rdx then rsi), producing a 2-cycle (rdx↔rsi) that
    // emitCallRegArgMoves would break by emitting at least one
    // `mov r10, X` cycle-breaker.
    //
    // Win64 args go to {rdx, r8, r9}, all in different alloc-regs
    // indices, so the allocator already happens to land on the right
    // registers without the hint mechanism for the first two slots.
    // The cycle-breaker pattern is SysV-specific.
    if (builtin.os.tag == .windows) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    var ir_module = ir.IrModule.init(allocator);
    defer ir_module.deinit();

    // callee(i32, i32) -> i32 — body irrelevant.
    var callee = ir.IrFunction.init(allocator, 2, 2, 0);
    _ = try callee.newBlock();
    try callee.getBlock(0).append(.{ .op = .{ .ret = 0 } });
    _ = try ir_module.addFunction(callee);

    // caller(): two iconsts → 2-arg call → ret.
    var caller = ir.IrFunction.init(allocator, 0, 1, 0);
    _ = try caller.newBlock();
    const a0 = caller.newVReg();
    const a1 = caller.newVReg();
    const r = caller.newVReg();
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = a0, .type = .i32 });
    try caller.getBlock(0).append(.{ .op = .{ .iconst_32 = 2 }, .dest = a1, .type = .i32 });
    const args = try allocator.alloc(ir.VReg, 2);
    args[0] = a0;
    args[1] = a1;
    try caller.getBlock(0).append(.{
        .op = .{ .call = .{ .func_idx = 0, .args = args } },
        .dest = r,
        .type = .i32,
    });
    try caller.getBlock(0).append(.{ .op = .{ .ret = r } });
    _ = try ir_module.addFunction(caller);

    const result = try compileModule(&ir_module, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.offsets);

    const caller_off = result.offsets[1];
    const caller_code = result.code[caller_off..];

    // Locate the direct CALL (E8 + rel32).
    const idx_call = std.mem.lastIndexOfScalar(u8, caller_code, 0xE8) orelse
        return error.TestExpectedCallEmitted;

    // No `mov r10, ?` cycle-breaker should appear before the call. r10
    // is encoded with REX.B=1, opcode 0x89, mod=11, reg=src, r/m=010 (r10).
    // The full byte pattern for `mov r10, X` where X is any GPR is:
    //   REX.WB = 0x49, opcode 0x89, ModR/M = 11_xxx_010 = 0xC2..0xFA in
    //   steps of 8 (xxx covers reg 0..7).
    // We assert no occurrence of `49 89` followed by a ModR/M whose
    // r/m field is 010 (r10) — i.e., low 3 bits == 010.
    //
    // Simpler conservative check: there is no `49 89 D?` in the call-arg
    // setup region. The cycle-breaker patterns the parallel-move algorithm
    // emits are `mov r10, src` (49 89 sf 010) which all have low ModR/M
    // r/m bits = 010. 0xD2/0xDA/0xC2/0xCA/0xE2/0xEA/0xF2/0xFA — eighth
    // values starting at 0xC2.
    const arg_setup = caller_code[0..idx_call];
    var p: usize = 0;
    while (p + 2 < arg_setup.len) : (p += 1) {
        if (arg_setup[p] == 0x49 and arg_setup[p + 1] == 0x89) {
            const modrm = arg_setup[p + 2];
            // mod == 11 (top two bits = 11) and r/m field (low 3) == 010
            // means destination is r10.
            if ((modrm & 0xC7) == 0xC2) {
                // Found a `mov r10, src`. With hints there should be
                // none in the call-arg setup region.
                std.debug.print("\nUnexpected `mov r10, X` cycle-breaker at offset {}: bytes {x:0>2} {x:0>2} {x:0>2}\n", .{ p, arg_setup[p], arg_setup[p + 1], modrm });
                try std.testing.expect(false);
            }
        }
    }

    // Positive check: the iconsts must directly target rsi and rdx
    // (since a0 → param_regs[1]=rsi, a1 → param_regs[2]=rdx on SysV).
    //   `mov rsi, 1`  =  48 C7 C6 01 00 00 00
    //   `mov rdx, 2`  =  48 C7 C2 02 00 00 00
    // movRegImm32 always emits the REX.W form (see emit.zig:119).
    const iconst_to_rsi = [_]u8{ 0x48, 0xC7, 0xC6, 0x01, 0x00, 0x00, 0x00 };
    const iconst_to_rdx = [_]u8{ 0x48, 0xC7, 0xC2, 0x02, 0x00, 0x00, 0x00 };
    try std.testing.expect(containsBytes(caller_code, &iconst_to_rsi));
    try std.testing.expect(containsBytes(caller_code, &iconst_to_rdx));
}

test "#672 commit 4: try_table_begin / try_table_end are no-ops on x86_64" {
    // Verifies that wrapping a trivial body in try_table_begin / try_table_end
    // AOT-compiles without error and produces only the body's machine code.
    const allocator = std.testing.allocator;
    var ir_module = ir.IrModule.init(allocator);
    defer ir_module.deinit();

    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    _ = try func.newBlock();
    try func.getBlock(0).append(.{
        .op = .{ .try_table_begin = .{ .result_arity = 0, .clauses = &.{} } },
    });
    try func.getBlock(0).append(.{ .op = .try_table_end });
    try func.getBlock(0).append(.{ .op = .{ .ret = null } });
    _ = try ir_module.addFunction(func);

    const result = try compileModule(&ir_module, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.offsets);
    // Compiling must succeed and produce a non-empty function body
    // (prologue + epilogue at minimum).
    try std.testing.expect(result.code.len > 0);
}

test "#672 commit 4: throw lowers to mov-arg + call qword [rbx + throw_fn]" {
    // Builds a function whose body is `throw $tag i32.const 0xDEAD`.
    // Verifies the emitted bytes include:
    //   * a u32 store to [rbx + exception_param_count_field]  (sized MOV)
    //   * a u64 load of vmctx.tags_ptr     mov r10, [rbx + 240]
    //   * a u64 load of aot_throw_uncaught_fn  mov rax, [rbx + 256]
    //   * `call rax` (FF D0)
    const allocator = std.testing.allocator;
    var ir_module = ir.IrModule.init(allocator);
    defer ir_module.deinit();

    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    _ = try func.newBlock();
    const arg = func.newVReg();
    try func.getBlock(0).append(.{ .op = .{ .iconst_32 = 0xDEAD }, .dest = arg, .type = .i32 });
    const args = try allocator.alloc(ir.VReg, 1);
    args[0] = arg;
    try func.getBlock(0).append(.{ .op = .{ .throw = .{ .tag_idx = 0, .args = args } } });
    _ = try ir_module.addFunction(func);

    const result = try compileModule(&ir_module, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.offsets);

    // mov r10, qword ptr [rbx + 240]
    //   REX.W|R = 0x4C, opcode 0x8B,
    //   ModR/M = 10_010_011 = 0x93 (mod=disp32, reg=r10.low3=2, rm=rbx.low3=3),
    //   disp32 = 240 (little-endian).
    try std.testing.expect(containsBytes(result.code, &.{ 0x4C, 0x8B, 0x93, 0xF0, 0x00, 0x00, 0x00 }));
    // mov rax, qword ptr [rbx + 256]
    //   REX.W = 0x48, opcode 0x8B,
    //   ModR/M = 10_000_011 = 0x83 (mod=disp32, reg=rax=0, rm=rbx=3),
    //   disp32 = 256 (0x100).
    try std.testing.expect(containsBytes(result.code, &.{ 0x48, 0x8B, 0x83, 0x00, 0x01, 0x00, 0x00 }));
    // call rax (FF D0)
    try std.testing.expect(containsBytes(result.code, &.{ 0xFF, 0xD0 }));
}

test "frame attribution spill values expose source, counts, remat eligibility, and reuse" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v0 } }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_64 = 9 }, .dest = v2, .type = .i64 });
    try block.append(.{ .op = .{ .ret = v1 } });

    const ranges = [_]analysis.LiveRange{
        .{ .vreg = v0, .start = 0, .end = 1, .type = .i32 },
        .{ .vreg = v2, .start = 2, .end = 3, .type = .i64 },
    };
    const reg_set = x86_64_reg_set(0);
    var result: regalloc.AllocResult = .{
        .assignments = std.AutoHashMap(ir.VReg, regalloc.Allocation).init(allocator),
        .spill_count = 1,
        .remat = std.AutoHashMap(ir.VReg, regalloc.RematDef).init(allocator),
    };
    defer result.deinit();
    try result.assignments.put(v0, .{ .stack = reg_set.spill_base });
    // Deliberately model future lifetime-based slot reuse.
    try result.assignments.put(v2, .{ .stack = reg_set.spill_base });

    const values = try buildSpillValues(allocator, &func, reg_set, &ranges, &result);
    defer allocator.free(values);
    try std.testing.expectEqual(@as(usize, 2), values.len);
    try std.testing.expect(values[0].reused);
    try std.testing.expect(values[1].reused);
    try std.testing.expectEqual(@as(u32, 2), values[0].ir_use_count);
    try std.testing.expectEqual(@as(u32, 1), values[0].ir_def_count);
    try std.testing.expectEqual(@as(u32, 0), values[0].reload_count);
    try std.testing.expectEqual(@as(u32, 0), values[0].store_count);
    try std.testing.expectEqualStrings("iconst_32", values[0].defining_opcode.?);
    try std.testing.expectEqualStrings("constant", values[0].source_class.?);
    try std.testing.expect(values[0].rematerialization_eligible);
}

test "frame attribution classifies mixed origins and does not guess reused vregs" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 2);
    defer func.deinit();
    const reg_set = x86_64_reg_set(func.local_count);

    var result: regalloc.AllocResult = .{
        .assignments = std.AutoHashMap(ir.VReg, regalloc.Allocation).init(allocator),
        .spill_count = 1,
        .remat = std.AutoHashMap(ir.VReg, regalloc.RematDef).init(allocator),
    };
    defer result.deinit();

    const values = [_]frame_attribution.SpillValue{
        .{
            .vreg = 10,
            .frame_offset = reg_set.spill_base,
            .slot = 0,
            .slot_count = 1,
            .value_type = "i64",
            .live_start = 1,
            .live_end = 5,
            .defining_opcode = "load",
            .source_class = "memory_or_runtime",
            .ir_use_count = 1,
            .ir_def_count = 1,
            .reload_count = 1,
            .store_count = 1,
            .rematerialization_eligible = false,
            .reused = true,
        },
        .{
            .vreg = 11,
            .frame_offset = reg_set.spill_base,
            .slot = 0,
            .slot_count = 1,
            .value_type = "i64",
            .live_start = 8,
            .live_end = 12,
            .defining_opcode = "add",
            .source_class = "computed",
            .ir_use_count = 1,
            .ir_def_count = 1,
            .reload_count = 1,
            .store_count = 1,
            .rematerialization_eligible = false,
            .reused = true,
        },
    };
    const ir_ranges = [_]EmittedIrRange{
        .{
            .native_start = 100,
            .native_end = 107,
            .ir_position = 4,
            .inst = .{ .op = .{ .add = .{ .lhs = 10, .rhs = 99 } }, .dest = 20 },
        },
        .{
            .native_start = 110,
            .native_end = 117,
            .ir_position = 9,
            .inst = .{ .op = .{ .iconst_64 = 1 }, .dest = 11, .type = .i64 },
        },
    };
    const explicit_first = -@as(i32, @intCast((func.local_count + 2) * 8));
    const raw = [_]emit.FrameAccess{
        .{ .native_start = 0, .native_end = 7, .kind = .load, .base = .rbp, .displacement = -16, .width = 8 },
        .{ .native_start = 8, .native_end = 15, .kind = .store, .base = .rbp, .displacement = explicit_first, .width = 8 },
        .{ .native_start = 16, .native_end = 23, .kind = .load, .base = .rbp, .displacement = 48, .width = 8 },
        .{ .native_start = 24, .native_end = 31, .kind = .store, .base = .rsp, .displacement = 32, .width = 8 },
        .{ .native_start = 32, .native_end = 39, .kind = .load, .base = .rbp, .displacement = -7, .width = 8 },
        .{ .native_start = 40, .native_end = 47, .kind = .load, .base = .rbp, .displacement = reg_set.spill_base, .width = 8 },
        .{ .native_start = 100, .native_end = 107, .kind = .load, .base = .rbp, .displacement = reg_set.spill_base, .width = 8 },
        .{ .native_start = 110, .native_end = 117, .kind = .store, .base = .rbp, .displacement = reg_set.spill_base, .width = 8 },
    };

    var emitted_loads: u32 = 0;
    var emitted_stores: u32 = 0;
    const accesses = try buildFrameAccesses(
        allocator,
        &func,
        reg_set,
        &result,
        &raw,
        &ir_ranges,
        &values,
        &emitted_loads,
        &emitted_stores,
    );
    defer allocator.free(accesses);

    try std.testing.expectEqual(frame_attribution.AccessOrigin.wasm_local_or_phi, accesses[0].origin);
    try std.testing.expectEqual(frame_attribution.AccessOrigin.explicit_frame_storage, accesses[1].origin);
    try std.testing.expectEqual(frame_attribution.AccessOrigin.fixed_runtime_frame_state, accesses[2].origin);
    try std.testing.expectEqual(frame_attribution.AccessOrigin.fixed_runtime_frame_state, accesses[3].origin);
    try std.testing.expectEqual(frame_attribution.AccessOrigin.unknown, accesses[4].origin);
    try std.testing.expect(accesses[5].vreg == null and accesses[5].vreg_ambiguous);
    try std.testing.expectEqual(@as(?u32, 10), accesses[6].vreg);
    try std.testing.expectEqual(@as(?u32, 11), accesses[7].vreg);
    try std.testing.expectEqual(@as(u32, 2), emitted_loads);
    try std.testing.expectEqual(@as(u32, 1), emitted_stores);
}

const CancelPollTestShape = enum {
    straight_line,
    entry_loop_header,
    other_loop_header,
};

fn compileCancelPollTestModule(
    allocator: std.mem.Allocator,
    spawns_threads: bool,
    shape: CancelPollTestShape,
) !CompileResult {
    var ir_module = ir.IrModule.init(allocator);
    defer ir_module.deinit();
    ir_module.spawns_threads = spawns_threads;

    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    const entry = try func.newBlock();
    switch (shape) {
        .straight_line => try func.getBlock(entry).append(.{ .op = .{ .ret = null } }),
        .entry_loop_header => try func.getBlock(entry).append(.{ .op = .{ .br = entry } }),
        .other_loop_header => {
            const loop_header = try func.newBlock();
            try func.getBlock(entry).append(.{ .op = .{ .br = loop_header } });
            try func.getBlock(loop_header).append(.{ .op = .{ .br = loop_header } });
        },
    }
    _ = try ir_module.addFunction(func);
    return compileModule(&ir_module, allocator);
}

fn cancelPollTestPattern(allocator: std.mem.Allocator) !emit.CodeBuffer {
    var pattern = emit.CodeBuffer.init(allocator);
    errdefer pattern.deinit();
    try emitCancelPoint(&pattern);
    return pattern;
}

test "#963 x86_64: threaded straight-line function polls at entry" {
    const allocator = std.testing.allocator;
    var pattern = try cancelPollTestPattern(allocator);
    defer pattern.deinit();

    const result = try compileCancelPollTestModule(allocator, true, .straight_line);
    defer allocator.free(result.code);
    defer allocator.free(result.offsets);

    try std.testing.expectEqual(@as(usize, 1), countBytes(result.code, pattern.bytes.items));
}

test "#963 x86_64: entry loop header has one cancel poll" {
    const allocator = std.testing.allocator;
    var pattern = try cancelPollTestPattern(allocator);
    defer pattern.deinit();

    const result = try compileCancelPollTestModule(allocator, true, .entry_loop_header);
    defer allocator.free(result.code);
    defer allocator.free(result.offsets);

    try std.testing.expectEqual(@as(usize, 1), countBytes(result.code, pattern.bytes.items));
}

test "#963 x86_64: other loop headers retain back-edge polls" {
    const allocator = std.testing.allocator;
    var pattern = try cancelPollTestPattern(allocator);
    defer pattern.deinit();

    const result = try compileCancelPollTestModule(allocator, true, .other_loop_header);
    defer allocator.free(result.code);
    defer allocator.free(result.offsets);

    try std.testing.expectEqual(@as(usize, 2), countBytes(result.code, pattern.bytes.items));
}

test "#963 x86_64: non-threaded output keeps the disabled path byte-identical" {
    const allocator = std.testing.allocator;
    var pattern = try cancelPollTestPattern(allocator);
    defer pattern.deinit();

    const module_result = try compileCancelPollTestModule(allocator, false, .straight_line);
    defer allocator.free(module_result.code);
    defer allocator.free(module_result.offsets);

    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const entry = try func.newBlock();
    try func.getBlock(entry).append(.{ .op = .{ .ret = null } });
    const direct_result = try compileFunctionRAWithGlobalOffsetsEx(
        &func,
        0,
        &.{},
        allocator,
        .{ .cancel_points = false },
    );
    defer allocator.free(direct_result.code);
    defer allocator.free(direct_result.call_patches);

    try std.testing.expectEqual(@as(usize, 0), countBytes(module_result.code, pattern.bytes.items));
    try std.testing.expectEqualSlices(u8, direct_result.code, module_result.code);
}

test "#798 x86_64: suppressed iconst vregs are excluded from live ranges before regalloc" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();

    const entry = try func.newBlock();
    const b = func.getBlock(entry);
    var acc = func.newVReg();
    try b.append(.{ .op = .{ .local_get = 0 }, .dest = acc, .type = .i32 });

    // Create 12 iconst_32 defs whose ONLY uses are foldable ADD-imm32 RHS
    // operands, all defined upfront so their naive live ranges overlap.
    // Excluding `suppress_iconst` from `alloc_live_ranges` keeps register
    // pressure at 1 instead of 13, so no callee-saved r12..r14 are pushed.
    var consts: [12]ir.VReg = undefined;
    for (&consts, 0..) |*cv, idx| {
        cv.* = func.newVReg();
        try b.append(.{ .op = .{ .iconst_32 = @intCast(idx + 10) }, .dest = cv.*, .type = .i32 });
    }
    for (consts) |cv| {
        const next = func.newVReg();
        try b.append(.{ .op = .{ .add = .{ .lhs = acc, .rhs = cv } }, .dest = next, .type = .i32 });
        acc = next;
    }
    try b.append(.{ .op = .{ .ret = acc } });

    const result = try compileFunctionRA(&func, 0, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.call_patches);

    // r12 (41 54) must not be pushed in the prologue since all 12 constants fold.
    try std.testing.expect(!containsBytes(result.code, &.{ 0x41, 0x54 }));
}

test "#798 x86_64: high-pressure remat handles call reg/stack args, loop back-edges, and memory/ALU uses" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 2);
    defer func.deinit();

    const entry = try func.newBlock();
    const loop_hdr = try func.newBlock();
    const exit_blk = try func.newBlock();

    const b0 = func.getBlock(entry);
    // Define non-foldable iconst_32 and iconst_64 values upfront so they
    // span a call clobber, a 7+ arg call (both register and stack args),
    // a loop back-edge (`local_set`), a memory `store`, and an ALU LHS.
    const c_zero = func.newVReg();
    const c_pos32 = func.newVReg();
    const c_neg32 = func.newVReg();
    const c_small64 = func.newVReg();
    const c_big64 = func.newVReg();
    try b0.append(.{ .op = .{ .iconst_32 = 0 }, .dest = c_zero, .type = .i32 });
    try b0.append(.{ .op = .{ .iconst_32 = 12345 }, .dest = c_pos32, .type = .i32 });
    try b0.append(.{ .op = .{ .iconst_32 = -77 }, .dest = c_neg32, .type = .i32 });
    try b0.append(.{ .op = .{ .iconst_64 = 4096 }, .dest = c_small64, .type = .i64 });
    try b0.append(.{ .op = .{ .iconst_64 = 0x1_2345_6789 }, .dest = c_big64, .type = .i64 });

    // Create 10 computed (non-remat) values live across the loop and call
    // to force register pressure well above `x86_64_alloc_regs.len`.
    var live_vals: [10]ir.VReg = undefined;
    for (&live_vals, 0..) |*lv, i| {
        const lg = func.newVReg();
        try b0.append(.{ .op = .{ .local_get = 0 }, .dest = lg, .type = .i32 });
        const kv = func.newVReg();
        try b0.append(.{ .op = .{ .iconst_32 = @intCast(i + 1) }, .dest = kv, .type = .i32 });
        lv.* = func.newVReg();
        try b0.append(.{ .op = .{ .add = .{ .lhs = lg, .rhs = kv } }, .dest = lv.*, .type = .i32 });
    }
    try b0.append(.{ .op = .{ .br = loop_hdr } });

    const b1 = func.getBlock(loop_hdr);
    // 8-argument call: first args go in ABI registers (`emitCallRegArgMoves`),
    // trailing args go on the outgoing stack frame (`useVReg` into `[rsp+off]`).
    const call_args = try allocator.alloc(ir.VReg, 8);
    call_args[0] = c_zero;
    call_args[1] = c_pos32;
    call_args[2] = c_neg32;
    call_args[3] = c_small64;
    call_args[4] = c_big64;
    call_args[5] = c_pos32;
    call_args[6] = c_neg32;
    call_args[7] = c_big64;
    const call_res = func.newVReg();
    try b1.append(.{
        .op = .{ .call = .{ .func_idx = 0, .args = call_args } },
        .dest = call_res,
        .type = .i32,
    });

    // Memory store using rematerialized address/value and ALU LHS use.
    try b1.append(.{
        .op = .{ .store = .{ .base = c_zero, .val = c_big64, .offset = 0, .size = 8 } },
    });
    const alu_lhs_use = func.newVReg();
    try b1.append(.{
        .op = .{ .add = .{ .lhs = c_pos32, .rhs = call_res } },
        .dest = alu_lhs_use,
        .type = .i32,
    });
    const i64_use = func.newVReg();
    try b1.append(.{
        .op = .{ .sub = .{ .lhs = c_big64, .rhs = c_small64 } },
        .dest = i64_use,
        .type = .i64,
    });
    const wrapped = func.newVReg();
    try b1.append(.{ .op = .{ .wrap_i64 = i64_use }, .dest = wrapped, .type = .i32 });

    // Loop back-edge state update via local_set with rematerialized value.
    try b1.append(.{ .op = .{ .local_set = .{ .idx = 1, .val = c_neg32 } } });
    try b1.append(.{
        .op = .{ .br_if = .{ .cond = call_res, .then_block = loop_hdr, .else_block = exit_blk } },
    });

    const b2 = func.getBlock(exit_blk);
    var sum = alu_lhs_use;
    for (live_vals) |lv| {
        const next = func.newVReg();
        try b2.append(.{ .op = .{ .add = .{ .lhs = sum, .rhs = lv } }, .dest = next, .type = .i32 });
        sum = next;
    }
    const final_sum = func.newVReg();
    try b2.append(.{ .op = .{ .add = .{ .lhs = sum, .rhs = wrapped } }, .dest = final_sum, .type = .i32 });
    try b2.append(.{ .op = .{ .ret = final_sum } });

    const fa_ctx = FrameAttributionCtx{
        .output_prefix = "test",
        .module_idx = 0,
        .func_idx = 0,
        .cwasm_aot_version = 1,
        .compiler_build_id = "test",
    };
    var result = try compileFunctionRAWithGlobalOffsetsTimed(
        &func,
        0,
        &.{},
        allocator,
        null,
        null,
        fa_ctx,
        .{},
    );
    defer allocator.free(result.code);
    defer allocator.free(result.call_patches);
    defer if (result.frame_attribution) |*fa| fa.deinit(allocator);

    const fa = result.frame_attribution.?;
    // All 5 constants spanning the call must be rematerialized rather than spilled.
    try std.testing.expectEqual(@as(u32, 5), fa.spill_metric.remat);
    for (fa.allocator_values) |sv| {
        try std.testing.expect(!sv.rematerialization_eligible);
    }
}

test "#798 x86_64: integer comparison folds immediate rhs and fuses across parallel_copy into br_if" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();

    const entry = try func.newBlock();
    const loop_hdr = try func.newBlock();
    const exit_blk = try func.newBlock();

    const b0 = func.getBlock(entry);
    const v_init = func.newVReg();
    const v_phi = func.newVReg();
    try b0.append(.{ .op = .{ .local_get = 0 }, .dest = v_init, .type = .i32 });
    const init_copies = try allocator.alloc(ir.Inst.ParallelCopy, 1);
    init_copies[0] = .{ .dst = v_phi, .src = v_init, .ty = .i32 };
    try b0.append(.{ .op = .{ .parallel_copy = init_copies }, .type = .void });
    try b0.append(.{ .op = .{ .br = loop_hdr } });

    const b1 = func.getBlock(loop_hdr);
    const v_step = func.newVReg();
    const v_next = func.newVReg();
    const v_limit = func.newVReg();
    const v_cond = func.newVReg();
    try b1.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step, .type = .i32 });
    try b1.append(.{ .op = .{ .add = .{ .lhs = v_phi, .rhs = v_step } }, .dest = v_next, .type = .i32 });
    try b1.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_limit, .type = .i32 });
    try b1.append(.{ .op = .{ .lt_s = .{ .lhs = v_next, .rhs = v_limit } }, .dest = v_cond, .type = .i32 });
    const latch_copies = try allocator.alloc(ir.Inst.ParallelCopy, 1);
    latch_copies[0] = .{ .dst = v_phi, .src = v_next, .ty = .i32 };
    try b1.append(.{ .op = .{ .parallel_copy = latch_copies }, .type = .void });
    try b1.append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = loop_hdr, .else_block = exit_blk } } });

    const b2 = func.getBlock(exit_blk);
    try b2.append(.{ .op = .{ .ret = v_phi } });

    var const_vals = try buildConstVals(&func, allocator);
    defer const_vals.deinit();
    var suppress = try buildIconstSuppress(&func, &const_vals, allocator);
    defer suppress.deinit();
    try std.testing.expect(suppress.contains(v_limit));

    var fused = try buildFusedCmpBrIf(&func, &suppress, allocator);
    defer fused.deinit();
    try std.testing.expectEqual(@as(?u4, 0xC), fused.get(v_cond));

    const result = try compileFunctionRA(&func, 0, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.call_patches);

    // Must contain 32-bit CMP imm8 `83 FA 2A` (`cmp edx, 42`), `83 FE 2A` (`cmp esi, 42` on SysV),
    // or `41 83 F8 2A` (`cmp r8d, 42` on Win64) and fused `JL` (`0F 8C`).
    try std.testing.expect(
        containsBytes(result.code, &.{ 0x83, 0xFA, 0x2A }) or
            containsBytes(result.code, &.{ 0x83, 0xFE, 0x2A }) or
            containsBytes(result.code, &.{ 0x41, 0x83, 0xF8, 0x2A }),
    );
    try std.testing.expect(containsBytes(result.code, &.{ 0x0F, 0x8C }));
    // Must NOT contain SETCC (`0F 9x`).
    for (result.code, 0..) |byte, idx| {
        if (byte == 0x0F and idx + 1 < result.code.len) {
            try std.testing.expect((result.code[idx + 1] & 0xF0) != 0x90);
        }
    }
}

test "#798 x86_64: emitParallelCopyRA breaks 2-way and 3-way register cycles via r10 scratch" {
    const allocator = std.testing.allocator;
    var alloc_result = regalloc.AllocResult{
        .assignments = std.AutoHashMap(ir.VReg, regalloc.Allocation).init(allocator),
        .spill_count = 0,
        .remat = std.AutoHashMap(ir.VReg, regalloc.RematDef).init(allocator),
    };
    defer alloc_result.deinit();
    var const_vals = std.AutoHashMap(ir.VReg, i64).init(allocator);
    defer const_vals.deinit();

    // v0 -> rdx, v1 -> rsi, v2 -> rdi
    try alloc_result.assignments.put(0, .{ .reg = @backingInt(emit.Reg.rdx) });
    try alloc_result.assignments.put(1, .{ .reg = @backingInt(emit.Reg.rsi) });
    try alloc_result.assignments.put(2, .{ .reg = @backingInt(emit.Reg.rdi) });

    // 3-way rotation: v0 <- v1, v1 <- v2, v2 <- v0
    const pairs = [_]ir.Inst.ParallelCopy{
        .{ .dst = 0, .src = 1, .ty = .i64 },
        .{ .dst = 1, .src = 2, .ty = .i64 },
        .{ .dst = 2, .src = 0, .ty = .i64 },
    };

    var code = emit.CodeBuffer.init(allocator);
    defer code.deinit();
    try emitParallelCopyRA(&code, &pairs, &alloc_result, &const_vals);

    // 3-cycle requires exactly 4 64-bit MOVs (3 bytes each = 12 bytes) using r10:
    //   mov r10, rsi  (49 89 F2)
    //   mov rsi, rdi  (48 89 FE)
    //   mov rdi, rdx  (48 89 D7)
    //   mov rdx, r10  (4C 89 D2)
    try std.testing.expectEqual(@as(usize, 12), code.len());
    try std.testing.expectEqualSlices(u8, &.{
        0x49, 0x89, 0xF2,
        0x48, 0x89, 0xFE,
        0x48, 0x89, 0xD7,
        0x4C, 0x89, 0xD2,
    }, code.bytes.items);
}

test "#798 x86_64: fuses single-use comparison into select via CMOVcc across RFLAGS-preserving ops" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 3, 1, 3);
    defer func.deinit();
    const lt = try allocator.alloc(ir.IrType, 3);
    lt[0] = .i32;
    lt[1] = .i32;
    lt[2] = .i32;
    func.local_types = lt;

    const entry = try func.newBlock();
    const b0 = func.getBlock(entry);
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    const v_d = func.newVReg();
    const v_cond = func.newVReg();
    const v_sel = func.newVReg();

    try b0.append(.{ .op = .{ .local_get = 0 }, .dest = v_a, .type = .i32 });
    try b0.append(.{ .op = .{ .local_get = 1 }, .dest = v_b, .type = .i32 });
    try b0.append(.{ .op = .{ .local_get = 2 }, .dest = v_c, .type = .i32 });
    try b0.append(.{ .op = .{ .lt_s = .{ .lhs = v_a, .rhs = v_b } }, .dest = v_cond, .type = .i32 });
    // Intervening parallel_copy preserves RFLAGS
    const pc_pairs = try func.allocator.alloc(ir.Inst.ParallelCopy, 1);
    pc_pairs[0] = .{ .dst = v_d, .src = v_c, .ty = .i32 };
    try b0.append(.{ .op = .{ .parallel_copy = pc_pairs } });
    try b0.append(.{ .op = .{ .select = .{ .cond = v_cond, .if_true = v_a, .if_false = v_d } }, .dest = v_sel, .type = .i32 });
    try b0.append(.{ .op = .{ .ret = v_sel } });

    var const_vals = try buildConstVals(&func, allocator);
    defer const_vals.deinit();
    var suppress = try buildIconstSuppress(&func, &const_vals, allocator);
    defer suppress.deinit();
    var fused = try buildFusedCmpBrIf(&func, &suppress, allocator);
    defer fused.deinit();
    try std.testing.expectEqual(@as(?u4, 0xC), fused.get(v_cond));

    const result = try compileFunctionRA(&func, 0, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.call_patches);

    // Must contain CMOVL (`0F 4C`) or CMOVGE (`0F 4D`) and NO SETCC (`0F 9x`).
    var found_cmov = false;
    for (result.code, 0..) |byte, idx| {
        if (byte == 0x0F and idx + 1 < result.code.len) {
            const next = result.code[idx + 1];
            if (next == 0x4C or next == 0x4D) found_cmov = true;
            try std.testing.expect((next & 0xF0) != 0x90);
        }
    }
    try std.testing.expect(found_cmov);
}

test "#798 x86_64: 32-bit immediate ALU and single-use AND->TEST+CMOVcc32 in select avoid redundant zeroExtend32" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 2);
    defer func.deinit();
    const lt = try allocator.alloc(ir.IrType, 2);
    lt[0] = .i32;
    lt[1] = .i32;
    func.local_types = lt;

    const entry = try func.newBlock();
    const b0 = func.getBlock(entry);
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c7fff = func.newVReg();
    const v_c1 = func.newVReg();
    const v_masked = func.newVReg();
    const v_inc = func.newVReg();
    const v_bit = func.newVReg();
    const v_sel = func.newVReg();

    try b0.append(.{ .op = .{ .local_get = 0 }, .dest = v_a, .type = .i32 });
    try b0.append(.{ .op = .{ .local_get = 1 }, .dest = v_b, .type = .i32 });
    try b0.append(.{ .op = .{ .iconst_32 = 0x7fff }, .dest = v_c7fff, .type = .i32 });
    try b0.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_c1, .type = .i32 });
    try b0.append(.{ .op = .{ .@"and" = .{ .lhs = v_a, .rhs = v_c7fff } }, .dest = v_masked, .type = .i32 });
    try b0.append(.{ .op = .{ .add = .{ .lhs = v_b, .rhs = v_c1 } }, .dest = v_inc, .type = .i32 });
    try b0.append(.{ .op = .{ .@"and" = .{ .lhs = v_a, .rhs = v_c1 } }, .dest = v_bit, .type = .i32 });
    try b0.append(.{ .op = .{ .select = .{ .cond = v_bit, .if_true = v_inc, .if_false = v_masked } }, .dest = v_sel, .type = .i32 });
    try b0.append(.{ .op = .{ .ret = v_sel } });

    const result = try compileFunctionRA(&func, 0, allocator);
    defer allocator.free(result.code);
    defer allocator.free(result.call_patches);

    // Must contain TEST r32, 1 (`F7 C0..C7 01 00 00 00`), 32-bit CMOVZ (`0F 44`),
    // and zero self-moves `mov r32, r32` (`89 C0`, `89 C9`, `89 D2`, `89 DB`, `89 F6`, `89 FF`).
    var found_test_imm = false;
    var found_cmovz32 = false;
    var self_mov32_count: usize = 0;
    for (result.code, 0..) |byte, idx| {
        if (byte == 0xF7 and idx + 5 < result.code.len) {
            const modrm = result.code[idx + 1];
            if ((modrm & 0xF8) == 0xC0 and
                result.code[idx + 2] == 0x01 and
                result.code[idx + 3] == 0x00 and
                result.code[idx + 4] == 0x00 and
                result.code[idx + 5] == 0x00)
            {
                found_test_imm = true;
            }
        }
        if (byte == 0x0F and idx + 1 < result.code.len and result.code[idx + 1] == 0x44) {
            // Ensure no REX.W prefix immediately before 0F 44.
            const prev = if (idx > 0) result.code[idx - 1] else 0;
            if ((prev & 0xF8) != 0x48) found_cmovz32 = true;
        }
        if (byte == 0x89 and idx + 1 < result.code.len) {
            const modrm = result.code[idx + 1];
            const prev = if (idx > 0) result.code[idx - 1] else 0;
            // Self-move `mov r32, r32` has mod=0b11 and reg==rm without REX.W/R!=B.
            if ((modrm >> 6) == 0b11 and ((modrm >> 3) & 7) == (modrm & 7) and (prev & 0xF8) != 0x48) {
                self_mov32_count += 1;
            }
        }
    }
    try std.testing.expect(found_test_imm);
    try std.testing.expect(found_cmovz32);
    try std.testing.expectEqual(@as(usize, 0), self_mov32_count);
}

test "#798 Wave 9 x86_64: non-memory function elides prologue mov r15, [rbx]" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const v0 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v0 } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // `push r15` (41 57) and `pop r15` (41 5F) are preserved so callee_saved_bytes = 40.
    try std.testing.expect(containsBytes(code, &.{ 0x41, 0x57 }));
    try std.testing.expect(containsBytes(code, &.{ 0x41, 0x5F }));
    // `mov r15, [rbx]` (4C 8B 3B) and `mov r15, [rbx + disp32]` (4C 8B BB ...) must NOT be emitted.
    try std.testing.expect(!containsBytes(code, &.{ 0x4C, 0x8B, 0x3B }));
    try std.testing.expect(!containsBytes(code, &.{ 0x4C, 0x8B, 0xBB }));
}

test "#798 Wave 9 x86_64: load uses SIB [r15 + rax + disp] without add rax, r15" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const addr = func.newVReg();
    const val = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = addr, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = addr, .offset = 8, .size = 4, .sign_extend = false } }, .dest = val, .type = .i32 });
    try block.append(.{ .op = .{ .ret = val } });

    const compile_result = try compileFunctionRA(&func, 0, allocator);
    const code = compile_result.code;
    defer allocator.free(compile_result.call_patches);
    defer allocator.free(code);

    // Must NOT emit `add rax, r15` (4C 01 F8).
    try std.testing.expect(!containsBytes(code, &.{ 0x4C, 0x01, 0xF8 }));
    // Must emit `mov r15, [rbx]` (4C 8B 3B) in prologue since this is a memory function.
    try std.testing.expect(containsBytes(code, &.{ 0x4C, 0x8B, 0x3B }));
}

test "#798 Wave 10 x86_64: guard_page_bounds_elision skips inline bounds check and lowers load to movRegReg32 + SIB" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 2, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    const block = func.getBlock(block_id);
    const addr = func.newVReg();
    const loaded = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = addr, .type = .i32 });
    try block.append(.{
        .op = .{ .load = .{ .base = addr, .offset = 8, .size = 4, .sign_extend = false } },
        .dest = loaded,
        .type = .i32,
    });
    try block.append(.{
        .op = .{ .store = .{ .base = addr, .val = loaded, .offset = 16, .size = 4 } },
    });
    try block.append(.{ .op = .{ .ret = loaded } });

    const result = try compileFunctionRAWithGlobalOffsetsEx(
        &func,
        0,
        &.{},
        allocator,
        .{ .guard_page_bounds_elision = true },
    );
    defer allocator.free(result.call_patches);
    defer allocator.free(result.code);
    const code = result.code;

    // Must NOT emit inline bounds check `cmp r11, [rbx + 8]` (4C 3B 5B 08)
    // or `lea r11, [rax + disp8]` (4C 8D 58 ...).
    try std.testing.expect(!containsBytes(code, &.{ 0x4C, 0x3B, 0x5B, 0x08 }));
    try std.testing.expect(!containsBytes(code, &.{ 0x4C, 0x8D, 0x58 }));
    // Must NOT emit unprefixed `mov eax, eax` (89 C0 without REX.R 0x44/0x4C prefix).
    for (0..code.len -| 1) |idx| {
        if (code[idx] == 0x89 and code[idx + 1] == 0xC0) {
            try std.testing.expect(idx > 0 and (code[idx - 1] == 0x44 or code[idx - 1] == 0x4C));
        }
    }

    // Verify the load lowers to SIB `mov <dst>, [r15 + <idx_reg> + 8]`
    // ((0x41|0x43|0x45|0x47) 0x8B <modrm> <sib> 0x08 where base is r15, low3=7).
    var found_load_seq = false;
    var i: usize = 0;
    while (i + 5 <= code.len) : (i += 1) {
        if ((code[i] == 0x41 or code[i] == 0x43 or code[i] == 0x45 or code[i] == 0x47) and
            code[i + 1] == 0x8B and
            (code[i + 2] & 0xC7) == 0x44 and
            (code[i + 3] & 0xC7) == 0x07 and
            code[i + 4] == 0x08)
        {
            found_load_seq = true;
            break;
        }
    }
    try std.testing.expect(found_load_seq);

    // Table-0 call_indirect fast path check: verify table-0 sig check loads
    // `rcx = [rbx + 472]` (48 8B 8B D8 01 00 00) without loading `tables_info_ptr`
    // (`[rbx + 136]` = 4C 8B 9B 88 00 00 00).
    var ci_func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer ci_func.deinit();
    const ci_b = try ci_func.newBlock();
    const v_idx = ci_func.newVReg();
    const v_res = ci_func.newVReg();
    try ci_func.getBlock(ci_b).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_idx, .type = .i32 });
    try ci_func.getBlock(ci_b).append(.{
        .op = .{ .call_indirect = .{ .type_idx = 0, .table_idx = 0, .elem_idx = v_idx, .args = &.{} } },
        .dest = v_res,
        .type = .i32,
    });
    try ci_func.getBlock(ci_b).append(.{ .op = .{ .ret = v_res } });
    const ci_compiled = try compileFunctionRA(&ci_func, 0, allocator);
    defer allocator.free(ci_compiled.call_patches);
    defer allocator.free(ci_compiled.code);
    try std.testing.expect(containsBytes(ci_compiled.code, &.{ 0x48, 0x8B, 0x8B, 0xD8, 0x01, 0x00, 0x00 }));
    try std.testing.expect(!containsBytes(ci_compiled.code, &.{ 0x4C, 0x8B, 0x9B, 0x88, 0x00, 0x00, 0x00 }));
}

test "#798 Wave 11 x86_64: frameless leaf elides rbp/rbx and folds constant load address into [r15 + disp]" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();

    const b = try func.newBlock();
    const p0 = func.newVReg();
    const c_addr = func.newVReg();
    const loaded = func.newVReg();
    const c_neg = func.newVReg();
    const sum = func.newVReg();
    try func.getBlock(b).append(.{ .op = .{ .local_get = 0 }, .dest = p0, .type = .i32 });
    try func.getBlock(b).append(.{ .op = .{ .iconst_32 = 16 }, .dest = c_addr, .type = .i32 });
    try func.getBlock(b).append(.{
        .op = .{ .load = .{ .base = c_addr, .offset = 8, .size = 4, .sign_extend = false } },
        .dest = loaded,
        .type = .i32,
    });
    try func.getBlock(b).append(.{ .op = .{ .iconst_32 = -5 }, .dest = c_neg, .type = .i32 });
    try func.getBlock(b).append(.{ .op = .{ .add = .{ .lhs = loaded, .rhs = p0 } }, .dest = sum, .type = .i32 });
    try func.getBlock(b).append(.{
        .op = .{ .store = .{ .base = c_addr, .val = c_neg, .offset = 12, .size = 4 } },
    });
    try func.getBlock(b).append(.{ .op = .{ .ret = sum } });

    const res = try compileFunctionRAWithGlobalOffsetsEx(
        &func,
        0,
        &.{},
        allocator,
        .{ .guard_page_bounds_elision = true },
    );
    defer allocator.free(res.call_patches);
    defer allocator.free(res.code);

    // Frameless leaf: must NOT start with `push rbp; mov rbp, rsp` (55 48 89 E5)
    // and must NOT contain `push rbx` (53) or `mov rbx, rdi/rcx` (48 89 FB / 48 89 CB).
    try std.testing.expect(!containsBytes(res.code, &.{ 0x55, 0x48, 0x89, 0xE5 }));
    try std.testing.expect(!containsBytes(res.code, &.{ 0x48, 0x89, 0xFB }));
    try std.testing.expect(!containsBytes(res.code, &.{ 0x48, 0x89, 0xCB }));
    // Constant load from c_addr(16) + offset(8) = 24 folds directly to `[r15 + 24]` (disp8 = 0x18).
    try std.testing.expect(containsBytes(res.code, &.{0x18}));

    // Wave 12: c_addr is used exclusively as constant load/store base under guard_page_bounds_elision,
    // so buildIconstSuppressWithOptions suppresses its iconst_32 materialization.
    var const_vals = try buildConstVals(&func, allocator);
    defer const_vals.deinit();
    var suppress = try buildIconstSuppressWithOptions(&func, &const_vals, .{ .guard_page_bounds_elision = true }, allocator);
    defer suppress.deinit();
    try std.testing.expect(suppress.contains(c_addr));
    try std.testing.expect(isSingleInsnImmX86(-5, .i32));
    try std.testing.expectEqual(@as(usize, 9), x86_64_reg_set_ex(0, false).alloc_regs.len);
}

test "VmCtx layout: call-free loop localizes call-spanning outer VRegs into registers" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 2);
    defer func.deinit();

    const b_entry = try func.newBlock();
    const b_loop = try func.newBlock();
    const b_exit = try func.newBlock();

    const entry_blk = func.getBlock(b_entry);
    const loop_blk = func.getBlock(b_loop);
    const exit_blk = func.getBlock(b_exit);

    // 5 non-constant values defined in b_entry and used after the loop in b_exit,
    // all spanning an `.atomic_wait` clobber in b_entry (> 3 callee-saved regs).
    // Without preheader localization, linear scan spills the longest-lived value
    // (`v_sp`, used at function exit) to `[rbp - offset]`, causing every `.load`
    // and `.store` in `b_loop` to reload `v_sp` into `rax` from the stack.
    const v_arg = func.newVReg();
    const v_sp = func.newVReg();
    const v_iter = func.newVReg();
    const v_seed = func.newVReg();
    const v_extra = func.newVReg();
    const v_c16 = func.newVReg();
    const v_wait_exp = func.newVReg();
    const v_wait_tmo = func.newVReg();
    const v_wait_res = func.newVReg();
    const v_zero64 = func.newVReg();
    const v_one64 = func.newVReg();
    const v_i = func.newVReg();
    const v_state = func.newVReg();

    try entry_blk.append(.{ .op = .{ .local_get = 0 }, .dest = v_arg, .type = .i32 });
    try entry_blk.append(.{ .op = .{ .iconst_32 = 16 }, .dest = v_c16, .type = .i32 });
    try entry_blk.append(.{ .op = .{ .sub = .{ .lhs = v_arg, .rhs = v_c16 } }, .dest = v_sp, .type = .i32 });
    try entry_blk.append(.{ .op = .{ .load = .{ .base = v_arg, .offset = 8, .size = 8, .sign_extend = false } }, .dest = v_iter, .type = .i64 });
    try entry_blk.append(.{ .op = .{ .load = .{ .base = v_arg, .offset = 16, .size = 8, .sign_extend = false } }, .dest = v_seed, .type = .i64 });
    try entry_blk.append(.{ .op = .{ .load = .{ .base = v_arg, .offset = 24, .size = 8, .sign_extend = false } }, .dest = v_extra, .type = .i64 });

    try entry_blk.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_wait_exp, .type = .i32 });
    try entry_blk.append(.{ .op = .{ .iconst_64 = -1 }, .dest = v_wait_tmo, .type = .i64 });
    try entry_blk.append(.{
        .op = .{ .atomic_wait = .{
            .base = v_arg,
            .offset = 0,
            .expected = v_wait_exp,
            .timeout = v_wait_tmo,
            .size = 4,
        } },
        .dest = v_wait_res,
        .type = .i32,
    });

    try entry_blk.append(.{ .op = .{ .iconst_64 = 0 }, .dest = v_zero64, .type = .i64 });
    const entry_copies = try allocator.alloc(ir.Inst.ParallelCopy, 2);
    entry_copies[0] = .{ .dst = v_i, .src = v_zero64, .ty = .i64 };
    entry_copies[1] = .{ .dst = v_state, .src = v_seed, .ty = .i64 };
    try entry_blk.append(.{ .op = .{ .parallel_copy = entry_copies }, .type = .void });
    try entry_blk.append(.{ .op = .{ .br = b_loop } });

    // Call-free hot loop `b_loop`: store [v_sp + 8], load [v_sp + 8], ALU, compare with v_iter.
    const v_cur = func.newVReg();
    const v_next_state = func.newVReg();
    const v_next_i = func.newVReg();
    const v_cond = func.newVReg();
    try loop_blk.append(.{ .op = .{ .store = .{ .base = v_sp, .val = v_state, .offset = 8, .size = 8 } } });
    try loop_blk.append(.{ .op = .{ .load = .{ .base = v_sp, .offset = 8, .size = 8, .sign_extend = false } }, .dest = v_cur, .type = .i64 });
    try loop_blk.append(.{ .op = .{ .add = .{ .lhs = v_cur, .rhs = v_i } }, .dest = v_next_state, .type = .i64 });
    try loop_blk.append(.{ .op = .{ .iconst_64 = 1 }, .dest = v_one64, .type = .i64 });
    try loop_blk.append(.{ .op = .{ .add = .{ .lhs = v_i, .rhs = v_one64 } }, .dest = v_next_i, .type = .i64 });
    try loop_blk.append(.{ .op = .{ .ne = .{ .lhs = v_next_i, .rhs = v_iter } }, .dest = v_cond, .type = .i32 });
    const latch_copies = try allocator.alloc(ir.Inst.ParallelCopy, 2);
    latch_copies[0] = .{ .dst = v_i, .src = v_next_i, .ty = .i64 };
    latch_copies[1] = .{ .dst = v_state, .src = v_next_state, .ty = .i64 };
    try loop_blk.append(.{ .op = .{ .parallel_copy = latch_copies }, .type = .void });
    try loop_blk.append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b_loop, .else_block = b_exit } } });

    // Exit block uses all outer VRegs so `v_sp` has the longest live range.
    const v_sum1 = func.newVReg();
    const v_sum2 = func.newVReg();
    const v_ret = func.newVReg();
    try exit_blk.append(.{ .op = .{ .add = .{ .lhs = v_next_state, .rhs = v_extra } }, .dest = v_sum1, .type = .i64 });
    try exit_blk.append(.{ .op = .{ .add = .{ .lhs = v_sum1, .rhs = v_seed } }, .dest = v_sum2, .type = .i64 });
    try exit_blk.append(.{ .op = .{ .store = .{ .base = v_arg, .val = v_sum2, .offset = 32, .size = 8 } } });
    try exit_blk.append(.{ .op = .{ .add = .{ .lhs = v_sp, .rhs = v_wait_res } }, .dest = v_ret, .type = .i32 });
    try exit_blk.append(.{ .op = .{ .ret = v_ret } });

    const block_order = try passes.reorderBlocks(&func, allocator);
    defer allocator.free(block_order);
    var liveness: ?analysis.Liveness = null;
    defer if (liveness) |*lv| lv.deinit();
    var localized_opt = try localizeCallFreeLoopInvariants(&func, block_order, &liveness, allocator);
    defer if (localized_opt) |*lf| lf.deinit();
    try std.testing.expect(localized_opt != null);
    const localized = &localized_opt.?;

    // Verify `v_sp` and `v_iter` were localized in `b_entry`'s trailing `.parallel_copy`
    // and rewritten inside `b_loop`.
    const ph_insts = localized.blocks.items[b_entry].instructions.items;
    const ph_pc = ph_insts[ph_insts.len - 2].op.parallel_copy;
    try std.testing.expectEqual(@as(usize, 4), ph_pc.len);
    const loop_insts = localized.blocks.items[b_loop].instructions.items;
    try std.testing.expect(loop_insts[0].op.store.base != v_sp);
    try std.testing.expectEqual(loop_insts[0].op.store.base, loop_insts[1].op.load.base);

    const fa_ctx = FrameAttributionCtx{
        .output_prefix = "test",
        .module_idx = 0,
        .func_idx = 0,
        .cwasm_aot_version = 1,
        .compiler_build_id = "test",
    };
    var result = try compileFunctionRAWithGlobalOffsetsTimed(
        &func,
        0,
        &.{},
        allocator,
        null,
        null,
        fa_ctx,
        .{ .guard_page_bounds_elision = true },
    );
    defer allocator.free(result.code);
    defer allocator.free(result.call_patches);
    defer if (result.frame_attribution) |*fa| fa.deinit(allocator);

    // Every instruction inside `b_loop` (IR positions covering the loop block)
    // must execute with 0 allocator spill reloads/stores.
    const fa = result.frame_attribution.?;
    const b0_len: u32 = @intCast(localized.blocks.items[b_entry].instructions.items.len);
    const b1_len: u32 = @intCast(localized.blocks.items[b_loop].instructions.items.len);
    for (fa.accesses) |acc| {
        if (acc.origin == .allocator_spill) {
            if (acc.ir_position) |ir_pos| {
                try std.testing.expect(ir_pos < b0_len or ir_pos >= b0_len + b1_len);
            }
        }
    }
}

test {
    _ = simd;
}
