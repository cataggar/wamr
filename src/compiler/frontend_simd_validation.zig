const std = @import("std");
const ir = @import("ir/ir.zig");
const types = @import("../runtime/common/types.zig");
const opcode = @import("../runtime/interpreter/opcode.zig");
const leb128 = @import("../shared/utils/leb128.zig");
const control = @import("control.zig");

const SimdOpcode = opcode.SimdOpcode;

pub const LowerError = control.Error || error{
    OutOfMemory,
    InvalidBytecode,
    UnsupportedOpcode,
};

pub const MemArg = struct {
    alignment: u32,
    offset: u32,
    memory_idx: u32,
};

pub fn readU32(code: []const u8, ip: *usize) LowerError!u32 {
    if (ip.* > code.len) return error.InvalidBytecode;
    const result = leb128.readUnsigned(u32, code[ip.*..]) catch return error.InvalidBytecode;
    ip.* += result.bytes_read;
    return result.value;
}

pub fn readMemArg(code: []const u8, ip: *usize, sub: u32) LowerError!MemArg {
    const raw_align = try readU32(code, ip);
    if (raw_align & ~@as(u32, 0x7F) != 0) return error.InvalidBytecode;
    const alignment = raw_align & 0x3F;
    if (alignment > (opcode.simdMemoryNaturalAlignment(sub) orelse return error.InvalidBytecode))
        return error.InvalidBytecode;
    var memory_idx: u32 = 0;
    if ((raw_align & 0x40) != 0) {
        memory_idx = try readU32(code, ip);
        if (memory_idx != 0) return error.UnsupportedOpcode;
    }
    const offset = try readU32(code, ip);
    return .{ .alignment = alignment, .offset = offset, .memory_idx = memory_idx };
}

fn skipMemArg(code: []const u8, ip: *usize, sub: u32) LowerError!void {
    const raw_align = try readU32(code, ip);
    if (raw_align & ~@as(u32, 0x7F) != 0) return error.InvalidBytecode;
    const alignment = raw_align & 0x3F;
    if (alignment > (opcode.simdMemoryNaturalAlignment(sub) orelse return error.InvalidBytecode))
        return error.InvalidBytecode;
    if ((raw_align & 0x40) != 0) _ = try readU32(code, ip);
    _ = try readU32(code, ip);
}

pub fn readByte(code: []const u8, ip: *usize) LowerError!u8 {
    if (ip.* >= code.len) return error.InvalidBytecode;
    const byte = code[ip.*];
    ip.* += 1;
    return byte;
}

pub fn readV128(code: []const u8, ip: *usize) LowerError!u128 {
    if (code.len -| ip.* < 16) return error.InvalidBytecode;
    const value = std.mem.readInt(u128, code[ip.*..][0..16], .little);
    ip.* += 16;
    return value;
}

pub fn popValidated(stack: *std.ArrayList(ir.VReg)) ir.VReg {
    return stack.pop() orelse unreachable;
}

pub fn lookupVRegType(ir_func: *const ir.IrFunction, hint_block: ir.BlockId, vreg: ir.VReg) ?ir.IrType {
    const def = findDef(ir_func, hint_block, vreg) orelse return null;
    return def.resultType();
}

fn findDef(ir_func: *const ir.IrFunction, hint_block: ir.BlockId, vreg: ir.VReg) ?ir.Inst {
    if (hint_block < ir_func.blocks.items.len) {
        const insts = ir_func.blocks.items[hint_block].instructions.items;
        var index = insts.len;
        while (index > 0) {
            index -= 1;
            if (insts[index].dest == vreg) return insts[index];
        }
    }
    var block_index = ir_func.blocks.items.len;
    while (block_index > 0) {
        block_index -= 1;
        if (block_index == hint_block) continue;
        const insts = ir_func.blocks.items[block_index].instructions.items;
        var index = insts.len;
        while (index > 0) {
            index -= 1;
            if (insts[index].dest == vreg) return insts[index];
        }
    }
    return null;
}

pub fn popExpect(
    ir_func: *const ir.IrFunction,
    current_block: ir.BlockId,
    stack: *std.ArrayList(ir.VReg),
    expected: ir.IrType,
) LowerError!ir.VReg {
    const vreg = stack.pop() orelse return error.InvalidBytecode;
    if (lookupVRegType(ir_func, current_block, vreg) != expected) return error.InvalidBytecode;
    return vreg;
}

pub fn expectOperands(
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

pub fn memoryAddressType(wasm_module: *const types.WasmModule, idx: u32) ir.IrType {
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

pub fn skipSimdOperands(code: []const u8, ip: *usize) LowerError!void {
    const sub = try readU32(code, ip);
    if (!opcode.isValidSimdSubopcode(sub)) return error.InvalidBytecode;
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
        => try skipMemArg(code, ip, sub),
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
            if (lane >= (opcode.simdLaneCount(sub) orelse return error.InvalidBytecode))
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
            if (lane >= (opcode.simdLaneCount(sub) orelse return error.InvalidBytecode))
                return error.InvalidBytecode;
        },
        else => {},
    }
}
