//! Memory operands and 64-bit indices.
//!
//! Past the frontend an index into a memory or table is 32 bits wide: passes,
//! code generators and runtime helpers look at its low half only. The indices
//! of a memory64 or table64 are narrowed here. That loses nothing, because
//! neither reaches far enough for the indices that stand for everything out of
//! reach (see `memory_limits.zig`).

const std = @import("std");
const frontend = @import("frontend.zig");
const ir = @import("ir/ir.zig");
const types = @import("../runtime/common/types.zig");
const leb128 = @import("../shared/utils/leb128.zig");

const beyond_end: i32 = -1;

/// Read a memory index. Code generation knows only the first memory.
pub fn readMemoryIndex(code: []const u8, ip: *usize) error{UnsupportedOpcode}!u32 {
    const idx = leb128.readUnsignedLossy(u32, code, ip);
    if (idx == 0) return 0;
    frontend.report("wamrc: unsupported access to memory {d}\n", .{idx});
    return error.UnsupportedOpcode;
}

pub const MemArg = struct {
    memory_idx: u32,
    offset: u64,
};

/// Read the immediates of a memory access.
pub fn readMemArg(code: []const u8, ip: *usize) error{UnsupportedOpcode}!MemArg {
    const flags = leb128.readUnsignedLossy(u32, code, ip);
    const memory_idx = if (flags & 0x40 != 0) try readMemoryIndex(code, ip) else 0;
    return .{ .memory_idx = memory_idx, .offset = leb128.readUnsignedLossy(u64, code, ip) };
}

pub const Address = struct { base: ir.VReg, offset: u32 };

pub const Lowering = struct {
    func: *ir.IrFunction,
    block: *const ir.BlockId,
    module: *const types.WasmModule,

    pub fn init(func: *ir.IrFunction, block: *const ir.BlockId, module: *const types.WasmModule) Lowering {
        return .{ .func = func, .block = block, .module = module };
    }

    /// The address `base + offset` in a selected memory.
    pub fn address(self: Lowering, memory_idx: u32, base: ir.VReg, offset: u64) !Address {
        if (std.math.cast(u32, offset)) |small|
            return .{ .base = try self.memoryIndex(memory_idx, base), .offset = small };
        return .{ .base = try self.emit(.{ .iconst_32 = beyond_end }, .i32), .offset = 0 };
    }

    /// Like `address`, but one out of reach stays as aligned as it was:
    /// atomics check that first.
    pub fn atomicAddress(self: Lowering, memory_idx: u32, base: ir.VReg, offset: u64) !Address {
        if (!self.isMemory64(memory_idx)) return self.address(memory_idx, base, offset);
        const upper_bits = try self.emit(.{ .iconst_64 = -8 }, .i64);
        if (std.math.cast(u32, offset)) |small| {
            const beyond = try self.emit(.{ .@"and" = .{ .lhs = try self.isBeyond(base), .rhs = upper_bits } }, .i64);
            return .{ .base = try self.wrappedOr(base, beyond), .offset = small };
        }
        return .{ .base = try self.wrappedOr(base, upper_bits), .offset = @intCast(offset % 8) };
    }

    /// An address, length or page count for a selected memory.
    pub fn memoryIndex(self: Lowering, memory_idx: u32, index: ir.VReg) !ir.VReg {
        return if (self.isMemory64(memory_idx)) self.narrow(index) else index;
    }

    pub fn tableIndex(self: Lowering, table: u32, index: ir.VReg) !ir.VReg {
        return if (self.isTable64(table)) self.narrow(index) else index;
    }

    /// What `memory.size` returns, from the 32 bits that code generation and the runtime use.
    pub fn memorySize(self: Lowering, memory_idx: u32, size: ir.VReg) !ir.VReg {
        return if (self.isMemory64(memory_idx)) self.emit(.{ .extend_i32_u = size }, .i64) else size;
    }

    /// What `memory.grow` returns: the size before, or -1.
    pub fn memorySizeBefore(self: Lowering, memory_idx: u32, size: ir.VReg) !ir.VReg {
        return if (self.isMemory64(memory_idx)) self.widenSizeBefore(size) else size;
    }

    /// `memory.copy` takes the smaller of the source and destination index types.
    pub fn memoryCopyLength(self: Lowering, dst_memory_idx: u32, src_memory_idx: u32, size: ir.VReg) !ir.VReg {
        const memory_idx = if (self.isMemory64(src_memory_idx)) dst_memory_idx else src_memory_idx;
        return self.memoryIndex(memory_idx, size);
    }

    pub fn tableSize(self: Lowering, table: u32, size: ir.VReg) !ir.VReg {
        return if (self.isTable64(table)) self.emit(.{ .extend_i32_u = size }, .i64) else size;
    }

    pub fn tableSizeBefore(self: Lowering, table: u32, size: ir.VReg) !ir.VReg {
        return if (self.isTable64(table)) self.widenSizeBefore(size) else size;
    }

    pub fn isMemory64(self: Lowering, idx: u32) bool {
        return memoryIs64(self.module, idx);
    }

    fn isTable64(self: Lowering, idx: u32) bool {
        const imported = self.module.import_table_count;
        if (idx < imported) {
            const imp = importOf(self.module, .table, idx) orelse return false;
            return if (imp.table_type) |table| table.is_table64 else false;
        }
        const local = idx - imported;
        return local < self.module.tables.len and self.module.tables[local].is_table64;
    }

    fn narrow(self: Lowering, index: ir.VReg) !ir.VReg {
        return self.wrappedOr(index, try self.isBeyond(index));
    }

    /// All ones if `index` has more than 32 bits, else 0. Without a `select`, which the passes do
    /// not share between accesses to the same address.
    fn isBeyond(self: Lowering, index: ir.VReg) !ir.VReg {
        const high = try self.emit(.{ .shr_u = .{ .lhs = index, .rhs = try self.emit(.{ .iconst_64 = 32 }, .i64) } }, .i64);
        const negated = try self.emit(.{ .sub = .{ .lhs = try self.emit(.{ .iconst_64 = 0 }, .i64), .rhs = high } }, .i64);
        return self.emit(.{ .shr_s = .{ .lhs = negated, .rhs = try self.emit(.{ .iconst_64 = 63 }, .i64) } }, .i64);
    }

    fn wrappedOr(self: Lowering, index: ir.VReg, bits: ir.VReg) !ir.VReg {
        return self.emit(.{ .wrap_i64 = try self.emit(.{ .@"or" = .{ .lhs = index, .rhs = bits } }, .i64) }, .i32);
    }

    fn widenSizeBefore(self: Lowering, size: ir.VReg) !ir.VReg {
        const failed = try self.emit(.{ .iconst_32 = -1 }, .i32);
        return self.emit(.{ .select = .{
            .cond = try self.emit(.{ .eq = .{ .lhs = size, .rhs = failed } }, .i32),
            .if_true = try self.emit(.{ .iconst_64 = -1 }, .i64),
            .if_false = try self.emit(.{ .extend_i32_u = size }, .i64),
        } }, .i64);
    }

    fn emit(self: Lowering, op: ir.Inst.Op, ty: ir.IrType) !ir.VReg {
        const dest = self.func.newVReg();
        try self.func.getBlock(self.block.*).append(.{ .op = op, .dest = dest, .type = ty });
        return dest;
    }
};

fn memoryIs64(module: *const types.WasmModule, idx: u32) bool {
    const imported = module.import_memory_count;
    if (idx < imported) {
        const imp = importOf(module, .memory, idx) orelse return false;
        return if (imp.memory_type) |memory| memory.is_memory64 else false;
    }
    const local = idx - imported;
    return local < module.memories.len and module.memories[local].is_memory64;
}

/// The import that defines memory or table `idx`.
fn importOf(module: *const types.WasmModule, kind: types.ExternalKind, idx: u32) ?*const types.ImportDesc {
    var seen: u32 = 0;
    for (module.imports) |*imp| {
        if (imp.kind != kind) continue;
        if (seen == idx) return imp;
        seen += 1;
    }
    return null;
}
