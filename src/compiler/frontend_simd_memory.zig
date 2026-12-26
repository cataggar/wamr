const std = @import("std");
const ir = @import("ir/ir.zig");
const types = @import("../runtime/common/types.zig");
const SimdOpcode = @import("../runtime/interpreter/opcode.zig").SimdOpcode;
const validation = @import("frontend_simd_validation.zig");

pub fn lower(
    simd_op: SimdOpcode,
    sub: u32,
    ir_func: *ir.IrFunction,
    current_block: ir.BlockId,
    vreg_stack: *std.ArrayList(ir.VReg),
    wasm_module: *const types.WasmModule,
    code: []const u8,
    ip: *usize,
    allocator: std.mem.Allocator,
) validation.LowerError!bool {
    switch (simd_op) {
        .v128_load => {
            const memarg = try validation.readMemArg(code, ip, sub);
            const addr = try validation.popAddress(ir_func, current_block, vreg_stack, wasm_module, memarg);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_load = .{
                    .base = addr.base,
                    .offset = addr.offset,
                    .alignment = memarg.alignment,
                    .memory_idx = memarg.memory_idx,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_load8x8_s,
        .v128_load8x8_u,
        .v128_load16x4_s,
        .v128_load16x4_u,
        .v128_load32x2_s,
        .v128_load32x2_u,
        => {
            const memarg = try validation.readMemArg(code, ip, sub);
            const addr = try validation.popAddress(ir_func, current_block, vreg_stack, wasm_module, memarg);
            const dest = ir_func.newVReg();
            const src_width: ir.Inst.V128LoadExtendWidth = switch (simd_op) {
                .v128_load8x8_s, .v128_load8x8_u => .i8x8,
                .v128_load16x4_s, .v128_load16x4_u => .i16x4,
                .v128_load32x2_s, .v128_load32x2_u => .i32x2,
                else => unreachable,
            };
            const sign: ir.Inst.SimdExtendSign = switch (simd_op) {
                .v128_load8x8_s, .v128_load16x4_s, .v128_load32x2_s => .signed,
                .v128_load8x8_u, .v128_load16x4_u, .v128_load32x2_u => .unsigned,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_load_extend = .{
                    .src_width = src_width,
                    .sign = sign,
                    .base = addr.base,
                    .offset = addr.offset,
                    .alignment = memarg.alignment,
                    .memory_idx = memarg.memory_idx,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_load8_splat,
        .v128_load16_splat,
        .v128_load32_splat,
        .v128_load64_splat,
        => {
            const memarg = try validation.readMemArg(code, ip, sub);
            const addr = try validation.popAddress(ir_func, current_block, vreg_stack, wasm_module, memarg);
            const dest = ir_func.newVReg();
            const width: ir.Inst.V128LoadSplatWidth = switch (simd_op) {
                .v128_load8_splat => .i8x16,
                .v128_load16_splat => .i16x8,
                .v128_load32_splat => .i32x4,
                .v128_load64_splat => .i64x2,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_load_splat = .{
                    .width = width,
                    .base = addr.base,
                    .offset = addr.offset,
                    .alignment = memarg.alignment,
                    .memory_idx = memarg.memory_idx,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_load32_zero,
        .v128_load64_zero,
        => {
            const memarg = try validation.readMemArg(code, ip, sub);
            const addr = try validation.popAddress(ir_func, current_block, vreg_stack, wasm_module, memarg);
            const dest = ir_func.newVReg();
            const width: ir.Inst.V128LoadZeroWidth = switch (simd_op) {
                .v128_load32_zero => .i32,
                .v128_load64_zero => .i64,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_load_zero = .{
                    .width = width,
                    .base = addr.base,
                    .offset = addr.offset,
                    .alignment = memarg.alignment,
                    .memory_idx = memarg.memory_idx,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_load8_lane,
        .v128_load16_lane,
        .v128_load32_lane,
        .v128_load64_lane,
        => {
            const memarg = try validation.readMemArg(code, ip, sub);
            const lane = try validation.readByte(code, ip);
            const width: ir.Inst.V128LaneWidth = switch (simd_op) {
                .v128_load8_lane => .i8,
                .v128_load16_lane => .i16,
                .v128_load32_lane => .i32,
                .v128_load64_lane => .i64,
                else => unreachable,
            };
            if (lane >= width.laneCount()) return error.InvalidBytecode;
            const vector = try validation.popExpect(ir_func, current_block, vreg_stack, .v128);
            const addr = try validation.popAddress(ir_func, current_block, vreg_stack, wasm_module, memarg);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_load_lane = .{
                    .width = width,
                    .base = addr.base,
                    .offset = addr.offset,
                    .alignment = memarg.alignment,
                    .vector = vector,
                    .lane = lane,
                    .memory_idx = memarg.memory_idx,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_store => {
            const memarg = try validation.readMemArg(code, ip, sub);
            const value = try validation.popExpect(ir_func, current_block, vreg_stack, .v128);
            const addr = try validation.popAddress(ir_func, current_block, vreg_stack, wasm_module, memarg);
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_store = .{
                    .base = addr.base,
                    .offset = addr.offset,
                    .alignment = memarg.alignment,
                    .val = value,
                    .memory_idx = memarg.memory_idx,
                } },
            });
        },
        .v128_store8_lane,
        .v128_store16_lane,
        .v128_store32_lane,
        .v128_store64_lane,
        => {
            const memarg = try validation.readMemArg(code, ip, sub);
            const lane = try validation.readByte(code, ip);
            const width: ir.Inst.V128LaneWidth = switch (simd_op) {
                .v128_store8_lane => .i8,
                .v128_store16_lane => .i16,
                .v128_store32_lane => .i32,
                .v128_store64_lane => .i64,
                else => unreachable,
            };
            if (lane >= width.laneCount()) return error.InvalidBytecode;
            const vector = try validation.popExpect(ir_func, current_block, vreg_stack, .v128);
            const addr = try validation.popAddress(ir_func, current_block, vreg_stack, wasm_module, memarg);
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_store_lane = .{
                    .width = width,
                    .base = addr.base,
                    .offset = addr.offset,
                    .alignment = memarg.alignment,
                    .vector = vector,
                    .lane = lane,
                    .memory_idx = memarg.memory_idx,
                } },
                .type = .void,
            });
        },
        else => return false,
    }
    return true;
}
