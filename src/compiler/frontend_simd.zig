//! WebAssembly SIMD-128 and Relaxed-SIMD bytecode-to-IR lowering.
//! Split from frontend.zig to keep module sizes within the file-size ratchet.

const std = @import("std");
const ir = @import("ir/ir.zig");
const types = @import("../runtime/common/types.zig");
const SimdOpcode = @import("../runtime/interpreter/opcode.zig").SimdOpcode;
const isValidSimdSubopcode = @import("../runtime/interpreter/opcode.zig").isValidSimdSubopcode;
const simdLaneCount = @import("../runtime/interpreter/opcode.zig").simdLaneCount;
const simdMemoryNaturalAlignment = @import("../runtime/interpreter/opcode.zig").simdMemoryNaturalAlignment;
const leb128 = @import("../shared/utils/leb128.zig");
const control = @import("control.zig");

pub const LowerError = control.Error || error{
    OutOfMemory,
    InvalidBytecode,
    UnsupportedOpcode,
};

const MemArg = struct {
    alignment: u32,
    offset: u32,
    memory_idx: u32,
};

fn readU32(code: []const u8, ip_ptr: *usize) LowerError!u32 {
    if (ip_ptr.* > code.len) return error.InvalidBytecode;
    const result = leb128.readUnsigned(u32, code[ip_ptr.*..]) catch return error.InvalidBytecode;
    ip_ptr.* += result.bytes_read;
    return result.value;
}

fn readMemArg(code: []const u8, ip_ptr: *usize, sub: u32) LowerError!MemArg {
    const raw_align = try readU32(code, ip_ptr);
    if (raw_align & ~@as(u32, 0x7F) != 0) return error.InvalidBytecode;
    const alignment = raw_align & 0x3F;
    if (alignment > (simdMemoryNaturalAlignment(sub) orelse return error.InvalidBytecode))
        return error.InvalidBytecode;
    var mem_idx: u32 = 0;
    if ((raw_align & 0x40) != 0) {
        mem_idx = try readU32(code, ip_ptr);
        if (mem_idx != 0) return error.UnsupportedOpcode;
    }
    const offset = try readU32(code, ip_ptr);
    return .{ .alignment = alignment, .offset = offset, .memory_idx = mem_idx };
}

fn skipMemArg(code: []const u8, ip_ptr: *usize, sub: u32) LowerError!void {
    const raw_align = try readU32(code, ip_ptr);
    if (raw_align & ~@as(u32, 0x7F) != 0) return error.InvalidBytecode;
    const alignment = raw_align & 0x3F;
    if (alignment > (simdMemoryNaturalAlignment(sub) orelse return error.InvalidBytecode))
        return error.InvalidBytecode;
    if ((raw_align & 0x40) != 0) _ = try readU32(code, ip_ptr);
    _ = try readU32(code, ip_ptr);
}

fn readByte(code: []const u8, ip_ptr: *usize) LowerError!u8 {
    if (ip_ptr.* >= code.len) return error.InvalidBytecode;
    const b = code[ip_ptr.*];
    ip_ptr.* += 1;
    return b;
}

fn readV128(code: []const u8, ip_ptr: *usize) LowerError!u128 {
    if (code.len -| ip_ptr.* < 16) return error.InvalidBytecode;
    const val = std.mem.readInt(u128, code[ip_ptr.*..][0..16], .little);
    ip_ptr.* += 16;
    return val;
}

fn popValidated(stack: *std.ArrayList(ir.VReg)) ir.VReg {
    return stack.pop() orelse unreachable;
}

fn lookupVRegType(ir_func: *const ir.IrFunction, hint_block: ir.BlockId, vreg: ir.VReg) ?ir.IrType {
    if (hint_block < ir_func.blocks.items.len) {
        const insts = ir_func.blocks.items[hint_block].instructions.items;
        var i = insts.len;
        while (i > 0) {
            i -= 1;
            if (insts[i].dest == vreg) return insts[i].type;
        }
    }
    var bi = ir_func.blocks.items.len;
    while (bi > 0) {
        bi -= 1;
        if (bi == hint_block) continue;
        const insts = ir_func.blocks.items[bi].instructions.items;
        var i = insts.len;
        while (i > 0) {
            i -= 1;
            if (insts[i].dest == vreg) return insts[i].type;
        }
    }
    return null;
}

fn popExpect(
    ir_func: *const ir.IrFunction,
    current_block: ir.BlockId,
    stack: *std.ArrayList(ir.VReg),
    expected: ir.IrType,
) LowerError!ir.VReg {
    const vreg = stack.pop() orelse return error.InvalidBytecode;
    if (lookupVRegType(ir_func, current_block, vreg) != expected) return error.InvalidBytecode;
    return vreg;
}

fn expectOperands(
    ir_func: *const ir.IrFunction,
    current_block: ir.BlockId,
    stack: *const std.ArrayList(ir.VReg),
    sub: u32,
) LowerError!void {
    const v1 = &[_]ir.IrType{.v128};
    const v2 = &[_]ir.IrType{ .v128, .v128 };
    const v3 = &[_]ir.IrType{ .v128, .v128, .v128 };
    const i32_v = &[_]ir.IrType{ .i32, .v128 };
    const expected: []const ir.IrType = switch (sub) {
        // Memory operands are checked after decoding the selected memory index.
        0x00...0x0C, 0x54...0x5D => return,
        0x0D, 0x0E => v2,
        0x0F...0x11 => &.{.i32},
        0x12 => &.{.i64},
        0x13 => &.{.f32},
        0x14 => &.{.f64},
        0x15, 0x16, 0x18, 0x19, 0x1B, 0x1D, 0x1F, 0x21 => v1,
        0x17, 0x1A, 0x1C => &.{ .i32, .v128 },
        0x1E => &.{ .i64, .v128 },
        0x20 => &.{ .f32, .v128 },
        0x22 => &.{ .f64, .v128 },
        0x23...0x4C, 0x4E...0x51 => v2,
        0x4D, 0x53 => v1,
        0x52 => v3,
        0x6B...0x6D, 0x8B...0x8D, 0xAB...0xAD, 0xCB...0xCD => i32_v,
        0x63, 0x64, 0x83, 0x84, 0xA3, 0xA4, 0xC3, 0xC4 => v1,
        0x5E...0x62,
        0x67...0x6A,
        0x74,
        0x75,
        0x7A,
        0x7C...0x81,
        0x87...0x8A,
        0x94,
        0xA0,
        0xA1,
        0xA7...0xAA,
        0xC0,
        0xC1,
        0xC7...0xCA,
        0xE0,
        0xE1,
        0xE3,
        0xEC,
        0xED,
        0xEF,
        0xF8...0xFF,
        0x101...0x104,
        => v1,
        0x105...0x10C, 0x113 => v3,
        else => v2,
    };
    if (stack.items.len < expected.len) return error.InvalidBytecode;
    for (expected, 0..) |ty, idx| {
        const vreg = stack.items[stack.items.len - 1 - idx];
        if (lookupVRegType(ir_func, current_block, vreg) != ty) return error.InvalidBytecode;
    }
}

fn memoryAddressType(wasm_module: *const types.WasmModule, idx: u32) ir.IrType {
    if (idx < wasm_module.import_memory_count) {
        var memory_idx: u32 = 0;
        for (wasm_module.imports) |imp| {
            if (imp.kind != .memory) continue;
            if (memory_idx == idx) return if (imp.memory_type) |mt| (if (mt.is_memory64) .i64 else .i32) else .i32;
            memory_idx += 1;
        }
        return .i32;
    }
    const local_idx = idx - wasm_module.import_memory_count;
    if (local_idx < wasm_module.memories.len and wasm_module.memories[local_idx].is_memory64) return .i64;
    return .i32;
}

pub fn lowerSimd(
    ir_func: *ir.IrFunction,
    current_block: ir.BlockId,
    vreg_stack: *std.ArrayList(ir.VReg),
    wasm_module: *const types.WasmModule,
    code: []const u8,
    ip: *usize,
    allocator: std.mem.Allocator,
) LowerError!void {
    const sub = try readU32(code, ip);
    if (!isValidSimdSubopcode(sub)) return error.InvalidBytecode;
    try expectOperands(ir_func, current_block, vreg_stack, sub);
    const simd_op: SimdOpcode = @fromBackingInt(@intCast(sub));
    switch (simd_op) {
        .v128_bitselect => {
            const mask = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const b = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const a = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_bitselect = .{ .a = a, .b = b, .mask = mask } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_any_true => {
            const vector = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_any_true = vector },
                .dest = dest,
                .type = .i32,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_all_true,
        .i16x8_all_true,
        .i32x4_all_true,
        .i64x2_all_true,
        => {
            const vector = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const dest = ir_func.newVReg();
            const width: ir.Inst.SimdAllTrueWidth = switch (simd_op) {
                .i8x16_all_true => .i8x16,
                .i16x8_all_true => .i16x8,
                .i32x4_all_true => .i32x4,
                .i64x2_all_true => .i64x2,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .simd_all_true = .{ .width = width, .vector = vector } },
                .dest = dest,
                .type = .i32,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_bitmask,
        .i16x8_bitmask,
        .i32x4_bitmask,
        .i64x2_bitmask,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const width: ir.Inst.SimdBitmaskWidth = switch (simd_op) {
                .i8x16_bitmask => .i8x16,
                .i16x8_bitmask => .i16x8,
                .i32x4_bitmask => .i32x4,
                .i64x2_bitmask => .i64x2,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .simd_bitmask = .{ .width = width, .vector = vector } },
                .dest = dest,
                .type = .i32,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_const => {
            const val = try readV128(code, ip);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_const = val },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_load => {
            const memarg = try readMemArg(code, ip, sub);
            const alignment = memarg.alignment;
            const offset = memarg.offset;
            const base = try popExpect(ir_func, current_block, vreg_stack, memoryAddressType(wasm_module, memarg.memory_idx));
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_load = .{
                    .base = base,
                    .offset = offset,
                    .alignment = alignment,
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
            const memarg = try readMemArg(code, ip, sub);
            const alignment = memarg.alignment;
            const offset = memarg.offset;
            const base = try popExpect(ir_func, current_block, vreg_stack, memoryAddressType(wasm_module, memarg.memory_idx));
            const dest = ir_func.newVReg();
            const src_width: ir.Inst.V128LoadExtendWidth = switch (simd_op) {
                .v128_load8x8_s, .v128_load8x8_u => .i8x8,
                .v128_load16x4_s, .v128_load16x4_u => .i16x4,
                .v128_load32x2_s, .v128_load32x2_u => .i32x2,
                else => unreachable,
            };
            const sign: ir.Inst.SimdExtendSign = switch (simd_op) {
                .v128_load8x8_s,
                .v128_load16x4_s,
                .v128_load32x2_s,
                => .signed,
                .v128_load8x8_u,
                .v128_load16x4_u,
                .v128_load32x2_u,
                => .unsigned,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_load_extend = .{
                    .src_width = src_width,
                    .sign = sign,
                    .base = base,
                    .offset = offset,
                    .alignment = alignment,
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
            const memarg = try readMemArg(code, ip, sub);
            const alignment = memarg.alignment;
            const offset = memarg.offset;
            const base = try popExpect(ir_func, current_block, vreg_stack, memoryAddressType(wasm_module, memarg.memory_idx));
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
                    .base = base,
                    .offset = offset,
                    .alignment = alignment,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_load32_zero,
        .v128_load64_zero,
        => {
            const memarg = try readMemArg(code, ip, sub);
            const alignment = memarg.alignment;
            const offset = memarg.offset;
            const base = try popExpect(ir_func, current_block, vreg_stack, memoryAddressType(wasm_module, memarg.memory_idx));
            const dest = ir_func.newVReg();
            const width: ir.Inst.V128LoadZeroWidth = switch (simd_op) {
                .v128_load32_zero => .i32,
                .v128_load64_zero => .i64,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_load_zero = .{
                    .width = width,
                    .base = base,
                    .offset = offset,
                    .alignment = alignment,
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
            const memarg = try readMemArg(code, ip, sub);
            const alignment = memarg.alignment;
            const offset = memarg.offset;
            const lane = try readByte(code, ip);
            const width: ir.Inst.V128LaneWidth = switch (simd_op) {
                .v128_load8_lane => .i8,
                .v128_load16_lane => .i16,
                .v128_load32_lane => .i32,
                .v128_load64_lane => .i64,
                else => unreachable,
            };
            if (lane >= width.laneCount()) return error.InvalidBytecode;
            const vector = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const base = try popExpect(ir_func, current_block, vreg_stack, memoryAddressType(wasm_module, memarg.memory_idx));
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_load_lane = .{
                    .width = width,
                    .base = base,
                    .offset = offset,
                    .alignment = alignment,
                    .vector = vector,
                    .lane = lane,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_store => {
            const memarg = try readMemArg(code, ip, sub);
            const alignment = memarg.alignment;
            const offset = memarg.offset;
            const val = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const base = try popExpect(ir_func, current_block, vreg_stack, memoryAddressType(wasm_module, memarg.memory_idx));
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_store = .{
                    .base = base,
                    .offset = offset,
                    .alignment = alignment,
                    .val = val,
                } },
            });
        },
        .v128_store8_lane,
        .v128_store16_lane,
        .v128_store32_lane,
        .v128_store64_lane,
        => {
            const memarg = try readMemArg(code, ip, sub);
            const alignment = memarg.alignment;
            const offset = memarg.offset;
            const lane = try readByte(code, ip);
            const width: ir.Inst.V128LaneWidth = switch (simd_op) {
                .v128_store8_lane => .i8,
                .v128_store16_lane => .i16,
                .v128_store32_lane => .i32,
                .v128_store64_lane => .i64,
                else => unreachable,
            };
            if (lane >= width.laneCount()) return error.InvalidBytecode;
            const vector = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const base = try popExpect(ir_func, current_block, vreg_stack, memoryAddressType(wasm_module, memarg.memory_idx));
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_store_lane = .{
                    .width = width,
                    .base = base,
                    .offset = offset,
                    .alignment = alignment,
                    .vector = vector,
                    .lane = lane,
                } },
                .type = .void,
            });
        },
        .v128_not => {
            const src = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_not = src },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .v128_and,
        .v128_andnot,
        .v128_or,
        .v128_xor,
        => {
            const rhs = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const lhs = try popExpect(ir_func, current_block, vreg_stack, .v128);
            const dest = ir_func.newVReg();
            const bit_op: ir.Inst.V128BitwiseOp = switch (simd_op) {
                .v128_and => .@"and",
                .v128_andnot => .andnot,
                .v128_or => .@"or",
                .v128_xor => .xor,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .v128_bitwise = .{
                    .op = bit_op,
                    .lhs = lhs,
                    .rhs = rhs,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_shuffle => {
            if (code.len -| ip.* < 16) return error.InvalidBytecode;
            var lanes: [16]u8 = undefined;
            @memcpy(&lanes, code[ip.*..][0..16]);
            for (lanes) |lane| if (lane >= 32) return error.InvalidBytecode;
            ip.* += 16;
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i8x16_shuffle = .{
                    .lhs = lhs,
                    .rhs = rhs,
                    .lanes = lanes,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_swizzle => {
            const indices = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i8x16_swizzle = .{
                    .vector = vector,
                    .indices = indices,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_abs,
        .i8x16_neg,
        .i8x16_popcnt,
        .i16x8_abs,
        .i16x8_neg,
        .i32x4_abs,
        .i32x4_neg,
        .i64x2_abs,
        .i64x2_neg,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const unary = ir.Inst.SimdUnary{
                .op = switch (simd_op) {
                    .i8x16_abs,
                    .i16x8_abs,
                    .i32x4_abs,
                    .i64x2_abs,
                    => .abs,
                    .i8x16_neg,
                    .i16x8_neg,
                    .i32x4_neg,
                    .i64x2_neg,
                    => .neg,
                    .i8x16_popcnt => .popcnt,
                    else => unreachable,
                },
                .vector = vector,
            };
            const inst_op: ir.Inst.Op = switch (simd_op) {
                .i8x16_abs, .i8x16_neg, .i8x16_popcnt => .{ .i8x16_unop = unary },
                .i16x8_abs, .i16x8_neg => .{ .i16x8_unop = unary },
                .i32x4_abs, .i32x4_neg => .{ .i32x4_unop = unary },
                .i64x2_abs, .i64x2_neg => .{ .i64x2_unop = unary },
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = inst_op,
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f32x4_abs,
        .f32x4_neg,
        .f32x4_sqrt,
        .f32x4_ceil,
        .f32x4_floor,
        .f32x4_trunc,
        .f32x4_nearest,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const unary = ir.Inst.F32x4UnOp{
                .op = switch (simd_op) {
                    .f32x4_abs => .abs,
                    .f32x4_neg => .neg,
                    .f32x4_sqrt => .sqrt,
                    .f32x4_ceil => .ceil,
                    .f32x4_floor => .floor,
                    .f32x4_trunc => .trunc,
                    .f32x4_nearest => .nearest,
                    else => unreachable,
                },
                .vector = vector,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f32x4_unop = unary },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f64x2_abs,
        .f64x2_neg,
        .f64x2_sqrt,
        .f64x2_ceil,
        .f64x2_floor,
        .f64x2_trunc,
        .f64x2_nearest,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const unary = ir.Inst.F64x2UnOp{
                .op = switch (simd_op) {
                    .f64x2_abs => .abs,
                    .f64x2_neg => .neg,
                    .f64x2_sqrt => .sqrt,
                    .f64x2_ceil => .ceil,
                    .f64x2_floor => .floor,
                    .f64x2_trunc => .trunc,
                    .f64x2_nearest => .nearest,
                    else => unreachable,
                },
                .vector = vector,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f64x2_unop = unary },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i16x8_extadd_pairwise_i8x16_s,
        .i16x8_extadd_pairwise_i8x16_u,
        .i32x4_extadd_pairwise_i16x8_s,
        .i32x4_extadd_pairwise_i16x8_u,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const extadd = ir.Inst.SimdExtAddPairwise{
                .sign = switch (simd_op) {
                    .i16x8_extadd_pairwise_i8x16_s,
                    .i32x4_extadd_pairwise_i16x8_s,
                    => .signed,
                    .i16x8_extadd_pairwise_i8x16_u,
                    .i32x4_extadd_pairwise_i16x8_u,
                    => .unsigned,
                    else => unreachable,
                },
                .vector = vector,
            };
            const inst_op: ir.Inst.Op = switch (simd_op) {
                .i16x8_extadd_pairwise_i8x16_s,
                .i16x8_extadd_pairwise_i8x16_u,
                => .{ .i16x8_extadd_pairwise_i8x16 = extadd },
                .i32x4_extadd_pairwise_i16x8_s,
                .i32x4_extadd_pairwise_i16x8_u,
                => .{ .i32x4_extadd_pairwise_i16x8 = extadd },
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = inst_op,
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i16x8_extend_low_i8x16_s,
        .i16x8_extend_high_i8x16_s,
        .i16x8_extend_low_i8x16_u,
        .i16x8_extend_high_i8x16_u,
        .i32x4_extend_low_i16x8_s,
        .i32x4_extend_high_i16x8_s,
        .i32x4_extend_low_i16x8_u,
        .i32x4_extend_high_i16x8_u,
        .i64x2_extend_low_i32x4_s,
        .i64x2_extend_high_i32x4_s,
        .i64x2_extend_low_i32x4_u,
        .i64x2_extend_high_i32x4_u,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const sign: ir.Inst.SimdExtendSign = switch (simd_op) {
                .i16x8_extend_low_i8x16_s,
                .i16x8_extend_high_i8x16_s,
                .i32x4_extend_low_i16x8_s,
                .i32x4_extend_high_i16x8_s,
                .i64x2_extend_low_i32x4_s,
                .i64x2_extend_high_i32x4_s,
                => .signed,
                .i16x8_extend_low_i8x16_u,
                .i16x8_extend_high_i8x16_u,
                .i32x4_extend_low_i16x8_u,
                .i32x4_extend_high_i16x8_u,
                .i64x2_extend_low_i32x4_u,
                .i64x2_extend_high_i32x4_u,
                => .unsigned,
                else => unreachable,
            };
            const half: ir.Inst.SimdExtendHalfSelect = switch (simd_op) {
                .i16x8_extend_low_i8x16_s,
                .i16x8_extend_low_i8x16_u,
                .i32x4_extend_low_i16x8_s,
                .i32x4_extend_low_i16x8_u,
                .i64x2_extend_low_i32x4_s,
                .i64x2_extend_low_i32x4_u,
                => .low,
                .i16x8_extend_high_i8x16_s,
                .i16x8_extend_high_i8x16_u,
                .i32x4_extend_high_i16x8_s,
                .i32x4_extend_high_i16x8_u,
                .i64x2_extend_high_i32x4_s,
                .i64x2_extend_high_i32x4_u,
                => .high,
                else => unreachable,
            };
            const extend = ir.Inst.SimdExtendHalf{
                .sign = sign,
                .half = half,
                .vector = vector,
            };
            const inst_op: ir.Inst.Op = switch (simd_op) {
                .i16x8_extend_low_i8x16_s,
                .i16x8_extend_high_i8x16_s,
                .i16x8_extend_low_i8x16_u,
                .i16x8_extend_high_i8x16_u,
                => .{ .i16x8_extend_i8x16 = extend },
                .i32x4_extend_low_i16x8_s,
                .i32x4_extend_high_i16x8_s,
                .i32x4_extend_low_i16x8_u,
                .i32x4_extend_high_i16x8_u,
                => .{ .i32x4_extend_i16x8 = extend },
                .i64x2_extend_low_i32x4_s,
                .i64x2_extend_high_i32x4_s,
                .i64x2_extend_low_i32x4_u,
                .i64x2_extend_high_i32x4_u,
                => .{ .i64x2_extend_i32x4 = extend },
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = inst_op,
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i32x4_trunc_sat_f32x4_s,
        .i32x4_trunc_sat_f32x4_u,
        .i32x4_trunc_sat_f64x2_s_zero,
        .i32x4_trunc_sat_f64x2_u_zero,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const trunc = ir.Inst.SimdFloatToIntTruncSat{
                .src_width = switch (simd_op) {
                    .i32x4_trunc_sat_f32x4_s,
                    .i32x4_trunc_sat_f32x4_u,
                    => .f32x4,
                    .i32x4_trunc_sat_f64x2_s_zero,
                    .i32x4_trunc_sat_f64x2_u_zero,
                    => .f64x2,
                    else => unreachable,
                },
                .sign = switch (simd_op) {
                    .i32x4_trunc_sat_f32x4_s,
                    .i32x4_trunc_sat_f64x2_s_zero,
                    => .signed,
                    .i32x4_trunc_sat_f32x4_u,
                    .i32x4_trunc_sat_f64x2_u_zero,
                    => .unsigned,
                    else => unreachable,
                },
                .vector = vector,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i32x4_trunc_sat = trunc },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f32x4_demote_f64x2_zero,
        .f64x2_promote_low_f32x4_zero,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const convert = ir.Inst.SimdFloatPrecisionConvert{ .vector = vector };
            const inst_op: ir.Inst.Op = switch (simd_op) {
                .f32x4_demote_f64x2_zero => .{ .f32x4_demote_f64x2_zero = convert },
                .f64x2_promote_low_f32x4_zero => .{ .f64x2_promote_low_f32x4 = convert },
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = inst_op,
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f32x4_convert_i32x4_s,
        .f32x4_convert_i32x4_u,
        .f64x2_convert_low_i32x4_s,
        .f64x2_convert_low_i32x4_u,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const convert = ir.Inst.SimdIntToFloatConvert{
                .sign = switch (simd_op) {
                    .f32x4_convert_i32x4_s,
                    .f64x2_convert_low_i32x4_s,
                    => .signed,
                    .f32x4_convert_i32x4_u,
                    .f64x2_convert_low_i32x4_u,
                    => .unsigned,
                    else => unreachable,
                },
                .vector = vector,
            };
            const inst_op: ir.Inst.Op = switch (simd_op) {
                .f32x4_convert_i32x4_s,
                .f32x4_convert_i32x4_u,
                => .{ .f32x4_convert_i32x4 = convert },
                .f64x2_convert_low_i32x4_s,
                .f64x2_convert_low_i32x4_u,
                => .{ .f64x2_convert_low_i32x4 = convert },
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = inst_op,
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i16x8_extmul_low_i8x16_s,
        .i16x8_extmul_high_i8x16_s,
        .i16x8_extmul_low_i8x16_u,
        .i16x8_extmul_high_i8x16_u,
        .i32x4_extmul_low_i16x8_s,
        .i32x4_extmul_high_i16x8_s,
        .i32x4_extmul_low_i16x8_u,
        .i32x4_extmul_high_i16x8_u,
        .i64x2_extmul_low_i32x4_s,
        .i64x2_extmul_high_i32x4_s,
        .i64x2_extmul_low_i32x4_u,
        .i64x2_extmul_high_i32x4_u,
        => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const sign: ir.Inst.SimdExtendSign = switch (simd_op) {
                .i16x8_extmul_low_i8x16_s,
                .i16x8_extmul_high_i8x16_s,
                .i32x4_extmul_low_i16x8_s,
                .i32x4_extmul_high_i16x8_s,
                .i64x2_extmul_low_i32x4_s,
                .i64x2_extmul_high_i32x4_s,
                => .signed,
                .i16x8_extmul_low_i8x16_u,
                .i16x8_extmul_high_i8x16_u,
                .i32x4_extmul_low_i16x8_u,
                .i32x4_extmul_high_i16x8_u,
                .i64x2_extmul_low_i32x4_u,
                .i64x2_extmul_high_i32x4_u,
                => .unsigned,
                else => unreachable,
            };
            const half: ir.Inst.SimdExtendHalfSelect = switch (simd_op) {
                .i16x8_extmul_low_i8x16_s,
                .i16x8_extmul_low_i8x16_u,
                .i32x4_extmul_low_i16x8_s,
                .i32x4_extmul_low_i16x8_u,
                .i64x2_extmul_low_i32x4_s,
                .i64x2_extmul_low_i32x4_u,
                => .low,
                .i16x8_extmul_high_i8x16_s,
                .i16x8_extmul_high_i8x16_u,
                .i32x4_extmul_high_i16x8_s,
                .i32x4_extmul_high_i16x8_u,
                .i64x2_extmul_high_i32x4_s,
                .i64x2_extmul_high_i32x4_u,
                => .high,
                else => unreachable,
            };
            const extmul = ir.Inst.SimdExtMul{
                .sign = sign,
                .half = half,
                .lhs = lhs,
                .rhs = rhs,
            };
            const inst_op: ir.Inst.Op = switch (simd_op) {
                .i16x8_extmul_low_i8x16_s,
                .i16x8_extmul_high_i8x16_s,
                .i16x8_extmul_low_i8x16_u,
                .i16x8_extmul_high_i8x16_u,
                => .{ .i16x8_extmul_i8x16 = extmul },
                .i32x4_extmul_low_i16x8_s,
                .i32x4_extmul_high_i16x8_s,
                .i32x4_extmul_low_i16x8_u,
                .i32x4_extmul_high_i16x8_u,
                => .{ .i32x4_extmul_i16x8 = extmul },
                .i64x2_extmul_low_i32x4_s,
                .i64x2_extmul_high_i32x4_s,
                .i64x2_extmul_low_i32x4_u,
                .i64x2_extmul_high_i32x4_u,
                => .{ .i64x2_extmul_i32x4 = extmul },
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = inst_op,
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_narrow_i16x8_s,
        .i8x16_narrow_i16x8_u,
        .i16x8_narrow_i32x4_s,
        .i16x8_narrow_i32x4_u,
        => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const sign: ir.Inst.SimdNarrowSign = switch (simd_op) {
                .i8x16_narrow_i16x8_s, .i16x8_narrow_i32x4_s => .signed,
                .i8x16_narrow_i16x8_u, .i16x8_narrow_i32x4_u => .unsigned,
                else => unreachable,
            };
            const narrow = ir.Inst.SimdNarrow{
                .sign = sign,
                .lhs = lhs,
                .rhs = rhs,
            };
            const inst_op: ir.Inst.Op = switch (simd_op) {
                .i8x16_narrow_i16x8_s,
                .i8x16_narrow_i16x8_u,
                => .{ .i8x16_narrow_i16x8 = narrow },
                .i16x8_narrow_i32x4_s,
                .i16x8_narrow_i32x4_u,
                => .{ .i16x8_narrow_i32x4 = narrow },
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = inst_op,
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i32x4_dot_i16x8_s => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i32x4_dot_i16x8_s = .{
                    .lhs = lhs,
                    .rhs = rhs,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i32x4_add,
        .i32x4_sub,
        .i32x4_eq,
        .i32x4_ne,
        .i32x4_lt_s,
        .i32x4_lt_u,
        .i32x4_gt_s,
        .i32x4_gt_u,
        .i32x4_le_s,
        .i32x4_le_u,
        .i32x4_ge_s,
        .i32x4_ge_u,
        .i32x4_mul,
        .i32x4_min_s,
        .i32x4_min_u,
        .i32x4_max_s,
        .i32x4_max_u,
        => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const lane_op: ir.Inst.I32x4Op = switch (simd_op) {
                .i32x4_add => .add,
                .i32x4_sub => .sub,
                .i32x4_eq => .eq,
                .i32x4_ne => .ne,
                .i32x4_lt_s => .lt_s,
                .i32x4_lt_u => .lt_u,
                .i32x4_gt_s => .gt_s,
                .i32x4_gt_u => .gt_u,
                .i32x4_le_s => .le_s,
                .i32x4_le_u => .le_u,
                .i32x4_ge_s => .ge_s,
                .i32x4_ge_u => .ge_u,
                .i32x4_mul => .mul,
                .i32x4_min_s => .min_s,
                .i32x4_min_u => .min_u,
                .i32x4_max_s => .max_s,
                .i32x4_max_u => .max_u,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i32x4_binop = .{
                    .op = lane_op,
                    .lhs = lhs,
                    .rhs = rhs,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_add,
        .i8x16_sub,
        .i8x16_add_sat_s,
        .i8x16_add_sat_u,
        .i8x16_sub_sat_s,
        .i8x16_sub_sat_u,
        .i8x16_eq,
        .i8x16_ne,
        .i8x16_lt_s,
        .i8x16_lt_u,
        .i8x16_gt_s,
        .i8x16_gt_u,
        .i8x16_le_s,
        .i8x16_le_u,
        .i8x16_ge_s,
        .i8x16_ge_u,
        .i8x16_min_s,
        .i8x16_min_u,
        .i8x16_max_s,
        .i8x16_max_u,
        .i8x16_avgr_u,
        => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const lane_op: ir.Inst.I8x16Op = switch (simd_op) {
                .i8x16_add => .add,
                .i8x16_sub => .sub,
                .i8x16_add_sat_s => .add_sat_s,
                .i8x16_add_sat_u => .add_sat_u,
                .i8x16_sub_sat_s => .sub_sat_s,
                .i8x16_sub_sat_u => .sub_sat_u,
                .i8x16_eq => .eq,
                .i8x16_ne => .ne,
                .i8x16_lt_s => .lt_s,
                .i8x16_lt_u => .lt_u,
                .i8x16_gt_s => .gt_s,
                .i8x16_gt_u => .gt_u,
                .i8x16_le_s => .le_s,
                .i8x16_le_u => .le_u,
                .i8x16_ge_s => .ge_s,
                .i8x16_ge_u => .ge_u,
                .i8x16_min_s => .min_s,
                .i8x16_min_u => .min_u,
                .i8x16_max_s => .max_s,
                .i8x16_max_u => .max_u,
                .i8x16_avgr_u => .avgr_u,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i8x16_binop = .{
                    .op = lane_op,
                    .lhs = lhs,
                    .rhs = rhs,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i16x8_add,
        .i16x8_sub,
        .i16x8_add_sat_s,
        .i16x8_add_sat_u,
        .i16x8_sub_sat_s,
        .i16x8_sub_sat_u,
        .i16x8_eq,
        .i16x8_ne,
        .i16x8_lt_s,
        .i16x8_lt_u,
        .i16x8_gt_s,
        .i16x8_gt_u,
        .i16x8_le_s,
        .i16x8_le_u,
        .i16x8_ge_s,
        .i16x8_ge_u,
        .i16x8_mul,
        .i16x8_q15mulr_sat_s,
        .i16x8_min_s,
        .i16x8_min_u,
        .i16x8_max_s,
        .i16x8_max_u,
        .i16x8_avgr_u,
        => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const lane_op: ir.Inst.I16x8Op = switch (simd_op) {
                .i16x8_add => .add,
                .i16x8_sub => .sub,
                .i16x8_add_sat_s => .add_sat_s,
                .i16x8_add_sat_u => .add_sat_u,
                .i16x8_sub_sat_s => .sub_sat_s,
                .i16x8_sub_sat_u => .sub_sat_u,
                .i16x8_eq => .eq,
                .i16x8_ne => .ne,
                .i16x8_lt_s => .lt_s,
                .i16x8_lt_u => .lt_u,
                .i16x8_gt_s => .gt_s,
                .i16x8_gt_u => .gt_u,
                .i16x8_le_s => .le_s,
                .i16x8_le_u => .le_u,
                .i16x8_ge_s => .ge_s,
                .i16x8_ge_u => .ge_u,
                .i16x8_mul => .mul,
                .i16x8_q15mulr_sat_s => .q15mulr_sat_s,
                .i16x8_min_s => .min_s,
                .i16x8_min_u => .min_u,
                .i16x8_max_s => .max_s,
                .i16x8_max_u => .max_u,
                .i16x8_avgr_u => .avgr_u,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i16x8_binop = .{
                    .op = lane_op,
                    .lhs = lhs,
                    .rhs = rhs,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i64x2_add,
        .i64x2_sub,
        .i64x2_mul,
        .i64x2_eq,
        .i64x2_ne,
        .i64x2_lt_s,
        .i64x2_gt_s,
        .i64x2_le_s,
        .i64x2_ge_s,
        => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const lane_op: ir.Inst.I64x2Op = switch (simd_op) {
                .i64x2_add => .add,
                .i64x2_sub => .sub,
                .i64x2_mul => .mul,
                .i64x2_eq => .eq,
                .i64x2_ne => .ne,
                .i64x2_lt_s => .lt_s,
                .i64x2_gt_s => .gt_s,
                .i64x2_le_s => .le_s,
                .i64x2_ge_s => .ge_s,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i64x2_binop = .{
                    .op = lane_op,
                    .lhs = lhs,
                    .rhs = rhs,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f32x4_add,
        .f32x4_sub,
        .f32x4_mul,
        .f32x4_div,
        .f32x4_min,
        .f32x4_max,
        .f32x4_pmin,
        .f32x4_pmax,
        .f32x4_eq,
        .f32x4_ne,
        .f32x4_lt,
        .f32x4_gt,
        .f32x4_le,
        .f32x4_ge,
        => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const lane_op: ir.Inst.F32x4Op = switch (simd_op) {
                .f32x4_add => .add,
                .f32x4_sub => .sub,
                .f32x4_mul => .mul,
                .f32x4_div => .div,
                .f32x4_min => .min,
                .f32x4_max => .max,
                .f32x4_pmin => .pmin,
                .f32x4_pmax => .pmax,
                .f32x4_eq => .eq,
                .f32x4_ne => .ne,
                .f32x4_lt => .lt,
                .f32x4_gt => .gt,
                .f32x4_le => .le,
                .f32x4_ge => .ge,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f32x4_binop = .{
                    .op = lane_op,
                    .lhs = lhs,
                    .rhs = rhs,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f64x2_add,
        .f64x2_sub,
        .f64x2_mul,
        .f64x2_div,
        .f64x2_min,
        .f64x2_max,
        .f64x2_pmin,
        .f64x2_pmax,
        .f64x2_eq,
        .f64x2_ne,
        .f64x2_lt,
        .f64x2_gt,
        .f64x2_le,
        .f64x2_ge,
        => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const lane_op: ir.Inst.F64x2Op = switch (simd_op) {
                .f64x2_add => .add,
                .f64x2_sub => .sub,
                .f64x2_mul => .mul,
                .f64x2_div => .div,
                .f64x2_min => .min,
                .f64x2_max => .max,
                .f64x2_pmin => .pmin,
                .f64x2_pmax => .pmax,
                .f64x2_eq => .eq,
                .f64x2_ne => .ne,
                .f64x2_lt => .lt,
                .f64x2_gt => .gt,
                .f64x2_le => .le,
                .f64x2_ge => .ge,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f64x2_binop = .{
                    .op = lane_op,
                    .lhs = lhs,
                    .rhs = rhs,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i32x4_shl,
        .i32x4_shr_s,
        .i32x4_shr_u,
        => {
            const count = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const shift_op: ir.Inst.I32x4ShiftOp = switch (simd_op) {
                .i32x4_shl => .shl,
                .i32x4_shr_s => .shr_s,
                .i32x4_shr_u => .shr_u,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i32x4_shift = .{
                    .op = shift_op,
                    .vector = vector,
                    .count = count,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i16x8_shl,
        .i16x8_shr_s,
        .i16x8_shr_u,
        => {
            const count = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const shift_op: ir.Inst.I16x8ShiftOp = switch (simd_op) {
                .i16x8_shl => .shl,
                .i16x8_shr_s => .shr_s,
                .i16x8_shr_u => .shr_u,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i16x8_shift = .{
                    .op = shift_op,
                    .vector = vector,
                    .count = count,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_shl,
        .i8x16_shr_s,
        .i8x16_shr_u,
        => {
            const count = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const shift_op: ir.Inst.I8x16ShiftOp = switch (simd_op) {
                .i8x16_shl => .shl,
                .i8x16_shr_s => .shr_s,
                .i8x16_shr_u => .shr_u,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i8x16_shift = .{
                    .op = shift_op,
                    .vector = vector,
                    .count = count,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i64x2_shl,
        .i64x2_shr_s,
        .i64x2_shr_u,
        => {
            const count = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const shift_op: ir.Inst.I64x2ShiftOp = switch (simd_op) {
                .i64x2_shl => .shl,
                .i64x2_shr_s => .shr_s,
                .i64x2_shr_u => .shr_u,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i64x2_shift = .{
                    .op = shift_op,
                    .vector = vector,
                    .count = count,
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i32x4_splat => {
            const val = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i32x4_splat = val },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i32x4_extract_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 4) return error.InvalidBytecode;
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i32x4_extract_lane = .{
                    .vector = vector,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .i32,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i32x4_replace_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 4) return error.InvalidBytecode;
            const val = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i32x4_replace_lane = .{
                    .vector = vector,
                    .val = val,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f32x4_splat => {
            const val = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f32x4_splat = val },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f32x4_extract_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 4) return error.InvalidBytecode;
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f32x4_extract_lane = .{
                    .vector = vector,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .f32,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f32x4_replace_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 4) return error.InvalidBytecode;
            const val = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f32x4_replace_lane = .{
                    .vector = vector,
                    .val = val,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f64x2_splat => {
            const val = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f64x2_splat = val },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f64x2_extract_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 2) return error.InvalidBytecode;
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f64x2_extract_lane = .{
                    .vector = vector,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .f64,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f64x2_replace_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 2) return error.InvalidBytecode;
            const val = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .f64x2_replace_lane = .{
                    .vector = vector,
                    .val = val,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_splat => {
            const val = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i8x16_splat = val },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_extract_lane_s,
        .i8x16_extract_lane_u,
        => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 16) return error.InvalidBytecode;
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const sign: ir.Inst.I8x16LaneSign = switch (simd_op) {
                .i8x16_extract_lane_s => .signed,
                .i8x16_extract_lane_u => .unsigned,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i8x16_extract_lane = .{
                    .vector = vector,
                    .lane = @intCast(lane_raw),
                    .sign = sign,
                } },
                .dest = dest,
                .type = .i32,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_replace_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 16) return error.InvalidBytecode;
            const val = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i8x16_replace_lane = .{
                    .vector = vector,
                    .val = val,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i16x8_splat => {
            const val = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i16x8_splat = val },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i16x8_extract_lane_s,
        .i16x8_extract_lane_u,
        => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 8) return error.InvalidBytecode;
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const sign: ir.Inst.I16x8LaneSign = switch (simd_op) {
                .i16x8_extract_lane_s => .signed,
                .i16x8_extract_lane_u => .unsigned,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i16x8_extract_lane = .{
                    .vector = vector,
                    .lane = @intCast(lane_raw),
                    .sign = sign,
                } },
                .dest = dest,
                .type = .i32,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i16x8_replace_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 8) return error.InvalidBytecode;
            const val = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i16x8_replace_lane = .{
                    .vector = vector,
                    .val = val,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i64x2_splat => {
            const val = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i64x2_splat = val },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i64x2_extract_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 2) return error.InvalidBytecode;
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i64x2_extract_lane = .{
                    .vector = vector,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .i64,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i64x2_replace_lane => {
            const lane_raw = try readByte(code, ip);
            if (lane_raw >= 2) return error.InvalidBytecode;
            const val = popValidated(vreg_stack);
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .i64x2_replace_lane = .{
                    .vector = vector,
                    .val = val,
                    .lane = @intCast(lane_raw),
                } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i32x4_relaxed_trunc_f32x4_s,
        .i32x4_relaxed_trunc_f32x4_u,
        .i32x4_relaxed_trunc_f64x2_s_zero,
        .i32x4_relaxed_trunc_f64x2_u_zero,
        => {
            const vector = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const r_op: ir.Inst.SimdRelaxedUnaryOp = switch (simd_op) {
                .i32x4_relaxed_trunc_f32x4_s => .i32x4_trunc_f32x4_s,
                .i32x4_relaxed_trunc_f32x4_u => .i32x4_trunc_f32x4_u,
                .i32x4_relaxed_trunc_f64x2_s_zero => .i32x4_trunc_f64x2_s_zero,
                .i32x4_relaxed_trunc_f64x2_u_zero => .i32x4_trunc_f64x2_u_zero,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .simd_relaxed_unary = .{ .op = r_op, .vector = vector } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .i8x16_relaxed_swizzle,
        .f32x4_relaxed_min,
        .f32x4_relaxed_max,
        .f64x2_relaxed_min,
        .f64x2_relaxed_max,
        .i16x8_relaxed_q15mulr_s,
        .i16x8_relaxed_dot_i8x16_i7x16_s,
        => {
            const rhs = popValidated(vreg_stack);
            const lhs = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const r_op: ir.Inst.SimdRelaxedBinaryOp = switch (simd_op) {
                .i8x16_relaxed_swizzle => .i8x16_swizzle,
                .f32x4_relaxed_min => .f32x4_min,
                .f32x4_relaxed_max => .f32x4_max,
                .f64x2_relaxed_min => .f64x2_min,
                .f64x2_relaxed_max => .f64x2_max,
                .i16x8_relaxed_q15mulr_s => .i16x8_q15mulr_s,
                .i16x8_relaxed_dot_i8x16_i7x16_s => .i16x8_dot_i8x16_i7x16_s,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .simd_relaxed_binary = .{ .op = r_op, .lhs = lhs, .rhs = rhs } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        .f32x4_relaxed_madd,
        .f32x4_relaxed_nmadd,
        .f64x2_relaxed_madd,
        .f64x2_relaxed_nmadd,
        .i8x16_relaxed_laneselect,
        .i16x8_relaxed_laneselect,
        .i32x4_relaxed_laneselect,
        .i64x2_relaxed_laneselect,
        .i32x4_relaxed_dot_i8x16_i7x16_add_s,
        => {
            const c = popValidated(vreg_stack);
            const b = popValidated(vreg_stack);
            const a = popValidated(vreg_stack);
            const dest = ir_func.newVReg();
            const r_op: ir.Inst.SimdRelaxedTernaryOp = switch (simd_op) {
                .f32x4_relaxed_madd => .f32x4_madd,
                .f32x4_relaxed_nmadd => .f32x4_nmadd,
                .f64x2_relaxed_madd => .f64x2_madd,
                .f64x2_relaxed_nmadd => .f64x2_nmadd,
                .i8x16_relaxed_laneselect => .i8x16_laneselect,
                .i16x8_relaxed_laneselect => .i16x8_laneselect,
                .i32x4_relaxed_laneselect => .i32x4_laneselect,
                .i64x2_relaxed_laneselect => .i64x2_laneselect,
                .i32x4_relaxed_dot_i8x16_i7x16_add_s => .i32x4_dot_i8x16_i7x16_add_s,
                else => unreachable,
            };
            try ir_func.getBlock(current_block).append(.{
                .op = .{ .simd_relaxed_ternary = .{ .op = r_op, .a = a, .b = b, .c = c } },
                .dest = dest,
                .type = .v128,
            });
            try vreg_stack.append(allocator, dest);
        },
        else => {
            if (!@import("../config.zig").unikraft_jit) std.debug.print("wamrc: unsupported SIMD opcode 0x{X}\n", .{@backingInt(simd_op)});
            return error.UnsupportedOpcode;
        },
    }
}

pub fn skipSimdOperands(code: []const u8, ip: *usize) LowerError!void {
    const sub = try readU32(code, ip);
    if (!isValidSimdSubopcode(sub)) return error.InvalidBytecode;
    const simd_op: SimdOpcode = @fromBackingInt(@intCast(sub));
    switch (simd_op) {
        .v128_load,
        .v128_load8x8_s,
        .v128_load8x8_u,
        .v128_load16x4_s,
        .v128_load16x4_u,
        .v128_load32x2_s,
        .v128_load32x2_u,
        .v128_load8_splat,
        .v128_load16_splat,
        .v128_load32_splat,
        .v128_load64_splat,
        .v128_store,
        .v128_load32_zero,
        .v128_load64_zero,
        => {
            try skipMemArg(code, ip, sub);
        },
        .v128_const => _ = try readV128(code, ip),
        .i8x16_shuffle => {
            if (code.len -| ip.* < 16) return error.InvalidBytecode;
            for (code[ip.*..][0..16]) |lane| if (lane >= 32) return error.InvalidBytecode;
            ip.* += 16;
        },
        .i8x16_extract_lane_s,
        .i8x16_extract_lane_u,
        .i8x16_replace_lane,
        .i16x8_extract_lane_s,
        .i16x8_extract_lane_u,
        .i16x8_replace_lane,
        .i32x4_extract_lane,
        .i32x4_replace_lane,
        .i64x2_extract_lane,
        .i64x2_replace_lane,
        .f32x4_extract_lane,
        .f32x4_replace_lane,
        .f64x2_extract_lane,
        .f64x2_replace_lane,
        => {
            const lane = try readByte(code, ip);
            if (lane >= (simdLaneCount(sub) orelse return error.InvalidBytecode))
                return error.InvalidBytecode;
        },
        .v128_load8_lane,
        .v128_load16_lane,
        .v128_load32_lane,
        .v128_load64_lane,
        .v128_store8_lane,
        .v128_store16_lane,
        .v128_store32_lane,
        .v128_store64_lane,
        => {
            try skipMemArg(code, ip, sub);
            const lane = try readByte(code, ip);
            if (lane >= (simdLaneCount(sub) orelse return error.InvalidBytecode))
                return error.InvalidBytecode;
        },
        else => {},
    }
}
