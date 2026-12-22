//! Typed AOT invocation bridge supporting arbitrary mixes of scalar and `v128`
//! parameters, stack arguments, and single/multi-value returns (#1143).

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../common/types.zig");
const runtime = @import("runtime.zig");

pub const MaxTypedArgs: usize = 64;
pub const MaxTypedResults: usize = 64;

pub const CallFrame = extern struct {
    xmms: [8]u128 align(16) = @splat(0), // offset 0
    out_xmm0: u128 align(16) = 0, // offset 128
    addr: usize = 0, // offset 144
    vmctx: usize = 0, // offset 152
    gprs: [7]u64 = @splat(0), // offset 160
    stack_ptr: usize = 0, // offset 216
    stack_bytes: usize = 0, // offset 224
    out_rax: u64 = 0, // offset 232

    comptime {
        std.debug.assert(@offsetOf(CallFrame, "xmms") == 0);
        std.debug.assert(@offsetOf(CallFrame, "out_xmm0") == 128);
        std.debug.assert(@offsetOf(CallFrame, "addr") == 144);
        std.debug.assert(@offsetOf(CallFrame, "vmctx") == 152);
        std.debug.assert(@offsetOf(CallFrame, "gprs") == 160);
        std.debug.assert(@offsetOf(CallFrame, "stack_ptr") == 216);
        std.debug.assert(@offsetOf(CallFrame, "stack_bytes") == 224);
        std.debug.assert(@offsetOf(CallFrame, "out_rax") == 232);
    }
};

fn invokeAotX86_64SysV() callconv(.naked) void {
    asm volatile (
        \\ pushq %%rbp
        \\ movq %%rsp, %%rbp
        \\ pushq %%rbx
        \\ subq $8, %%rsp
        \\ movq %%rdi, %%rbx
        \\ movq 224(%%rbx), %%rcx
        \\ testq %%rcx, %%rcx
        \\ jz 1f
        \\ subq %%rcx, %%rsp
        \\ movq 216(%%rbx), %%rsi
        \\ movq %%rsp, %%rdi
        \\ cld
        \\ rep movsb
        \\1:
        \\ movq 144(%%rbx), %%r11
        \\ movq 152(%%rbx), %%rdi
        \\ movq 160(%%rbx), %%rsi
        \\ movq 168(%%rbx), %%rdx
        \\ movq 176(%%rbx), %%rcx
        \\ movq 184(%%rbx), %%r8
        \\ movq 192(%%rbx), %%r9
        \\ movdqu 0(%%rbx), %%xmm0
        \\ movdqu 16(%%rbx), %%xmm1
        \\ movdqu 32(%%rbx), %%xmm2
        \\ movdqu 48(%%rbx), %%xmm3
        \\ movdqu 64(%%rbx), %%xmm4
        \\ movdqu 80(%%rbx), %%xmm5
        \\ movdqu 96(%%rbx), %%xmm6
        \\ movdqu 112(%%rbx), %%xmm7
        \\ call *%%r11
        \\ movq %%rax, 232(%%rbx)
        \\ movdqu %%xmm0, 128(%%rbx)
        \\ leaq -8(%%rbp), %%rsp
        \\ popq %%rbx
        \\ popq %%rbp
        \\ retq
    );
}

fn invokeAotX86_64Win64() callconv(.naked) void {
    asm volatile (
        \\ pushq %%rbp
        \\ movq %%rsp, %%rbp
        \\ pushq %%rbx
        \\ pushq %%rsi
        \\ pushq %%rdi
        \\ subq $8, %%rsp
        \\ movq %%rcx, %%rbx
        \\ movq 224(%%rbx), %%rcx
        \\ testq %%rcx, %%rcx
        \\ jz 1f
        \\ subq %%rcx, %%rsp
        \\ movq 216(%%rbx), %%rsi
        \\ movq %%rsp, %%rdi
        \\ cld
        \\ rep movsb
        \\1:
        \\ movq 144(%%rbx), %%r11
        \\ movq 152(%%rbx), %%rcx
        \\ movq 160(%%rbx), %%rdx
        \\ movq 168(%%rbx), %%r8
        \\ movq 176(%%rbx), %%r9
        \\ movdqu 0(%%rbx), %%xmm0
        \\ movdqu 16(%%rbx), %%xmm1
        \\ movdqu 32(%%rbx), %%xmm2
        \\ movdqu 48(%%rbx), %%xmm3
        \\ movdqu 64(%%rbx), %%xmm4
        \\ movdqu 80(%%rbx), %%xmm5
        \\ call *%%r11
        \\ movq %%rax, 232(%%rbx)
        \\ movdqu %%xmm0, 128(%%rbx)
        \\ leaq -24(%%rbp), %%rsp
        \\ popq %%rdi
        \\ popq %%rsi
        \\ popq %%rbx
        \\ popq %%rbp
        \\ retq
    );
}

fn invokeAotAarch64() callconv(.naked) void {
    asm volatile (
        \\ stp x29, x30, [sp, #-32]!
        \\ mov x29, sp
        \\ str x19, [sp, #16]
        \\ mov x19, x0
        \\ ldr x9, [x19, #224]
        \\ cbz x9, 1f
        \\ sub sp, sp, x9
        \\ ldr x10, [x19, #216]
        \\ mov x11, sp
        \\2:
        \\ ldp x12, x13, [x10], #16
        \\ stp x12, x13, [x11], #16
        \\ subs x9, x9, #16
        \\ b.ne 2b
        \\1:
        \\ ldr x9, [x19, #144]
        \\ ldr x0, [x19, #152]
        \\ ldr x1, [x19, #160]
        \\ ldr x2, [x19, #168]
        \\ ldr x3, [x19, #176]
        \\ ldr x4, [x19, #184]
        \\ ldr x5, [x19, #192]
        \\ ldr x6, [x19, #200]
        \\ ldr x7, [x19, #208]
        \\ ldp q0, q1, [x19, #0]
        \\ ldp q2, q3, [x19, #32]
        \\ ldp q4, q5, [x19, #64]
        \\ ldp q6, q7, [x19, #96]
        \\ blr x9
        \\ str x0, [x19, #232]
        \\ str q0, [x19, #128]
        \\ mov sp, x29
        \\ ldr x19, [sp, #16]
        \\ ldp x29, x30, [sp], #32
        \\ ret
    );
}

fn invokeRawFrame(addr: [*]const u8, vmctx: *runtime.VmCtx, ctx: *anyopaque) callconv(.c) void {
    const frame: *CallFrame = @ptrCast(@alignCast(ctx));
    frame.addr = @intFromPtr(addr);
    frame.vmctx = @intFromPtr(vmctx);
    const f: *const fn (*CallFrame) callconv(.c) void = @ptrCast(
        if (comptime builtin.cpu.arch == .aarch64)
            &invokeAotAarch64
        else if (comptime builtin.os.tag == .windows)
            &invokeAotX86_64Win64
        else
            &invokeAotX86_64SysV,
    );
    f(frame);
}

fn isSupportedValType(vt: types.ValType) bool {
    return switch (vt) {
        .i32, .i64, .f32, .f64, .v128, .funcref, .externref => true,
        else => false,
    };
}

inline fn alignForward(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn decodeScalarToValue(inst: *const runtime.AotInstance, rt: types.ValType, raw: u64) types.Value {
    return switch (rt) {
        .i32 => .{ .i32 = @bitCast(@as(u32, @truncate(raw))) },
        .i64 => .{ .i64 = @bitCast(raw) },
        .f32 => .{ .f32 = @bitCast(@as(u32, @truncate(raw))) },
        .f64 => .{ .f64 = @bitCast(raw) },
        .funcref => .{ .funcref = if (runtime.funcPtrToIndex(inst, raw)) |idx| @as(u32, @truncate(idx)) else null },
        .externref => .{ .externref = if (raw == 0) null else @as(u32, @truncate(raw - 1)) },
        else => unreachable,
    };
}

/// Invoke an AOT-compiled function by index with full scalar + `v128` ABI support.
pub fn callFuncValues(
    inst: *runtime.AotInstance,
    func_idx: u32,
    param_types: []const types.ValType,
    result_types: []const types.ValType,
    args: []const types.Value,
    results_out: []types.Value,
) runtime.ScalarCallError![]const types.Value {
    if (comptime builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64) {
        return error.UnsupportedArchitecture;
    }
    if (param_types.len != args.len) return error.ArgCountMismatch;
    if (param_types.len > MaxTypedArgs) return error.UnsupportedSignature;
    if (result_types.len > MaxTypedResults) return error.UnsupportedSignature;
    if (results_out.len < result_types.len) return error.UnsupportedSignature;
    for (param_types) |pt| if (!isSupportedValType(pt)) return error.UnsupportedSignature;
    for (result_types) |rt| if (!isSupportedValType(rt)) return error.UnsupportedSignature;

    const scalar_reg_cap: usize = if (comptime builtin.cpu.arch == .aarch64)
        7
    else if (comptime builtin.os.tag == .windows)
        3
    else
        5;
    const v128_reg_cap: usize = if (comptime builtin.cpu.arch == .x86_64 and builtin.os.tag == .windows) 6 else 8;
    const shadow: usize = if (comptime builtin.cpu.arch == .x86_64 and builtin.os.tag == .windows) 32 else 0;

    var frame: CallFrame = .{};
    var stack_buf: [MaxTypedArgs * 16 + 64]u8 align(16) = @splat(0);
    var hrp_buf: [MaxTypedResults * 16]u8 align(16) = @splat(0);

    var scalar_idx: usize = 0;
    var v128_idx: usize = 0;
    var stack_next: usize = 0;

    for (args, param_types) |arg, pt| {
        if (pt == .v128) {
            if (arg != .v128) return error.InvalidArgType;
            if (v128_idx < v128_reg_cap) {
                frame.xmms[v128_idx] = arg.v128;
                v128_idx += 1;
            } else {
                stack_next = alignForward(stack_next, 16);
                if (shadow + stack_next + 16 > stack_buf.len) return error.UnsupportedSignature;
                std.mem.writeInt(u128, stack_buf[shadow + stack_next ..][0..16], arg.v128, .little);
                stack_next += 16;
            }
        } else {
            const raw = try runtime.valueToRawBits(inst, pt, arg);
            if (scalar_idx < scalar_reg_cap) {
                frame.gprs[scalar_idx] = raw;
                scalar_idx += 1;
            } else {
                stack_next = alignForward(stack_next, 8);
                if (shadow + stack_next + 8 > stack_buf.len) return error.UnsupportedSignature;
                std.mem.writeInt(u64, stack_buf[shadow + stack_next ..][0..8], raw, .little);
                stack_next += 8;
            }
        }
    }

    if (result_types.len > 1) {
        const hrp_addr: u64 = @intFromPtr(&hrp_buf);
        if (scalar_idx < scalar_reg_cap) {
            frame.gprs[scalar_idx] = hrp_addr;
            scalar_idx += 1;
        } else {
            stack_next = alignForward(stack_next, 8);
            if (shadow + stack_next + 8 > stack_buf.len) return error.UnsupportedSignature;
            std.mem.writeInt(u64, stack_buf[shadow + stack_next ..][0..8], hrp_addr, .little);
            stack_next += 8;
        }
    }

    if (stack_next > 0 or shadow > 0) {
        frame.stack_bytes = alignForward(shadow + stack_next, 16);
        frame.stack_ptr = @intFromPtr(&stack_buf);
    }

    const inst_after = try runtime.runGuardedAotCall(inst, func_idx, @ptrCast(&frame), &invokeRawFrame);
    if (result_types.len == 0) return results_out[0..0];

    results_out[0] = if (result_types[0] == .v128)
        .{ .v128 = frame.out_xmm0 }
    else
        decodeScalarToValue(inst_after, result_types[0], frame.out_rax);

    var off: usize = 0;
    for (result_types[1..], 1..) |rt, i| {
        if (rt == .v128) {
            off = alignForward(off, 16);
            results_out[i] = .{ .v128 = std.mem.readInt(u128, hrp_buf[off..][0..16], .little) };
            off += 16;
        } else {
            off = alignForward(off, 8);
            const raw = std.mem.readInt(u64, hrp_buf[off..][0..8], .little);
            results_out[i] = decodeScalarToValue(inst_after, rt, raw);
            off += 8;
        }
    }
    return results_out[0..result_types.len];
}
