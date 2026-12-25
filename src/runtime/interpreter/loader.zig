//! WebAssembly binary format loader.
//!
//! Parses a .wasm binary into a WasmModule structure according to the
//! WebAssembly specification §5.5 (Binary Format).

const std = @import("std");
const types = @import("../common/types.zig");
const leb128_mod = @import("../../shared/utils/leb128.zig");
const immediates = @import("immediates.zig");
const type_digest = @import("../common/type_digest.zig");
const relations = @import("type_relations.zig");
const validator = @import("validator.zig");

pub const LoadError = error{
    InvalidMagic,
    InvalidVersion,
    IsComponent,
    InvalidSectionOrder,
    InvalidSectionSize,
    UnexpectedEnd,
    InvalidTypeIndex,
    InvalidFuncType,
    InvalidValType,
    InvalidImportKind,
    InvalidExportKind,
    InvalidLimits,
    InvalidInitExpr,
    InvalidDataSegment,
    InvalidElemSegment,
    MalformedMutability,
    TooManyLocals,
    TooManyOperands,
    TooManyTypes,
    Overflow,
    OutOfMemory,
    InvalidUtf8,
    DuplicateExportName,
    UnknownFunction,
    UnknownTable,
    UnknownMemory,
    UnknownGlobal,
    UnknownLocal,
    UnknownTag,
    UnknownDataSegment,
    UnknownElemSegment,
    TooManyMemories,
    TooManyTables,
    InvalidStartFunction,
    InvalidAlignment,
    DataCountMismatch,
    TypeMismatch,
    MalformedSectionId,
    DataCountRequired,
    IllegalOpcode,
    UndeclaredFuncRef,
    ImmutableArray,
    InvalidArrayElemType,
};

/// A streaming reader over the Wasm binary.
const BinaryReader = struct {
    data: []const u8,
    pos: usize = 0,

    fn remaining(self: *const BinaryReader) usize {
        return self.data.len - self.pos;
    }

    fn readByte(self: *BinaryReader) LoadError!u8 {
        if (self.pos >= self.data.len) return error.UnexpectedEnd;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    fn readBytes(self: *BinaryReader, n: usize) LoadError![]const u8 {
        if (n > self.remaining()) return error.UnexpectedEnd;
        const slice = self.data[self.pos..][0..n];
        self.pos += n;
        return slice;
    }

    /// A reader for the next `n` bytes, which this one steps over.
    fn readPart(self: *BinaryReader, n: usize) LoadError!BinaryReader {
        const start = self.pos;
        _ = try self.readBytes(n);
        return .{ .data = self.data[0..self.pos], .pos = start };
    }

    /// The number of entries that follow. Each takes at least a byte, so what is
    /// allocated for them stays in proportion to the size of the file.
    fn readCount(self: *BinaryReader) LoadError!u32 {
        const count = try self.readU32();
        if (count > self.remaining()) return error.UnexpectedEnd;
        return count;
    }

    fn readU32(self: *BinaryReader) LoadError!u32 {
        const slice = self.data[self.pos..];
        const result = leb128_mod.readUnsigned(u32, slice) catch |err| switch (err) {
            error.Overflow => return error.Overflow,
            error.UnexpectedEnd => return error.UnexpectedEnd,
        };
        self.pos += result.bytes_read;
        return result.value;
    }

    fn readI32(self: *BinaryReader) LoadError!i32 {
        const slice = self.data[self.pos..];
        const result = leb128_mod.readSigned(i32, slice) catch |err| switch (err) {
            error.Overflow => return error.Overflow,
            error.UnexpectedEnd => return error.UnexpectedEnd,
        };
        self.pos += result.bytes_read;
        return result.value;
    }

    fn readI64(self: *BinaryReader) LoadError!i64 {
        const slice = self.data[self.pos..];
        const result = leb128_mod.readSigned(i64, slice) catch |err| switch (err) {
            error.Overflow => return error.Overflow,
            error.UnexpectedEnd => return error.UnexpectedEnd,
        };
        self.pos += result.bytes_read;
        return result.value;
    }

    fn readU64(self: *BinaryReader) LoadError!u64 {
        const slice = self.data[self.pos..];
        const result = leb128_mod.readUnsigned(u64, slice) catch |err| switch (err) {
            error.Overflow => return error.Overflow,
            error.UnexpectedEnd => return error.UnexpectedEnd,
        };
        self.pos += result.bytes_read;
        return result.value;
    }

    fn readF32(self: *BinaryReader) LoadError!f32 {
        const bytes = try self.readBytes(4);
        return @bitCast(std.mem.readInt(u32, bytes[0..4], .little));
    }

    fn readF64(self: *BinaryReader) LoadError!f64 {
        const bytes = try self.readBytes(8);
        return @bitCast(std.mem.readInt(u64, bytes[0..8], .little));
    }

    fn readFixedU32(self: *BinaryReader) LoadError!u32 {
        const bytes = try self.readBytes(4);
        return std.mem.readInt(u32, bytes[0..4], .little);
    }

    fn readName(self: *BinaryReader) LoadError![]const u8 {
        const len = try self.readU32();
        const bytes = try self.readBytes(len);
        if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidUtf8;
        return bytes;
    }
};

// ─── Helpers ────────────────────────────────────────────────────────────────

const Type = immediates.Type;

/// What can only be checked when all sections are known.
const Pending = struct {
    constants: std.ArrayList(Constant) = .empty,
    /// The type of the elements of each segment.
    elements: std.ArrayList(Type) = .empty,

    const Constant = struct {
        /// The instructions without `end`.
        code: []const u8,
        expected: union(enum) {
            value: Type,
            /// An address in the memory or table with this index.
            memory: u32,
            table: u32,
        },
        /// How many globals are declared before it.
        visible_globals: u32,
    };

    fn deinit(self: *Pending, allocator: std.mem.Allocator) void {
        self.constants.deinit(allocator);
        self.elements.deinit(allocator);
    }
};

/// Read the type of a value, a field or a reference; an index of a type has to
/// be less than `max_types`.
fn readType(
    comptime decode: fn ([]const u8, *usize) immediates.Error!Type,
    reader: *BinaryReader,
    max_types: u32,
) LoadError!Type {
    const result = try decode(reader.data, &reader.pos);
    if (result.isIndexed() and result.tidx >= max_types) return error.InvalidValType;
    return result;
}

/// Read a value type together with its concrete type index.
fn readValTypeWithTidx(reader: *BinaryReader, max_types: u32) LoadError!Type {
    return readType(immediates.valueType, reader, max_types);
}

/// Read the type of the elements of a table or an element segment.
fn readRefType(reader: *BinaryReader, max_types: u32) LoadError!Type {
    const result = try readValTypeWithTidx(reader, max_types);
    if (!result.vt.isRef()) return error.InvalidValType;
    return result;
}

const LimitsResult = struct {
    limits: types.Limits,
    is_64: bool,
    is_shared: bool = false,
};

fn readLimitsEx(reader: *BinaryReader) LoadError!LimitsResult {
    const flags = try reader.readByte();
    if (flags & ~@as(u8, 0x07) != 0) return error.InvalidLimits;
    const is_64 = flags & 0x04 != 0;
    // The numbers have 64 bits for every address type.
    const min = try reader.readU64();
    const max = if (flags & 0x01 != 0) try reader.readU64() else null;
    if (min > max orelse min) return error.InvalidLimits;
    if (!is_64 and (max orelse min) > std.math.maxInt(u32)) return error.InvalidLimits;
    return .{ .limits = .{ .min = min, .max = max }, .is_64 = is_64, .is_shared = flags & 0x02 != 0 };
}

fn readTableType(reader: *BinaryReader, module: *const types.WasmModule) LoadError!types.TableType {
    const element = try readRefType(reader, @intCast(module.types.len));
    const limits = try readLimitsEx(reader);
    if (limits.is_shared) return error.InvalidLimits;
    return .{ .elem_type = element.vt, .limits = limits.limits, .elem_tidx = element.tidx, .is_table64 = limits.is_64 };
}

fn readMemoryType(reader: *BinaryReader) LoadError!types.MemoryType {
    const result = try readLimitsEx(reader);
    if (result.is_64) {
        const max_pages: u64 = 1 << 48;
        if (result.limits.min > max_pages) return error.InvalidLimits;
        if (result.limits.max) |max| {
            if (max > max_pages) return error.InvalidLimits;
        }
    }
    return .{ .limits = result.limits, .is_shared = result.is_shared, .is_memory64 = result.is_64 };
}

fn readGlobalType(reader: *BinaryReader, type_count: u32) LoadError!types.GlobalType {
    const info = try readValTypeWithTidx(reader, type_count);
    const mut_byte = try reader.readByte();
    const mutability: types.GlobalType.Mutability = switch (mut_byte) {
        0 => .immutable,
        1 => .mutable,
        else => {
            if (!@import("../../config.zig").unikraft_jit) std.debug.print("InvalidValType(readGlobalType): byte=0x{x:0>2}\n", .{mut_byte});
            return error.InvalidValType;
        },
    };
    return .{ .val_type = info.vt, .mutability = mutability, .type_idx = info.tidx };
}

/// Reads a constant expression.
fn parseInitExpr(
    reader: *BinaryReader,
    allocator: std.mem.Allocator,
    pending: *Pending,
    expected: @FieldType(Pending.Constant, "expected"),
    visible_globals: u32,
) LoadError!types.InitExpr {
    const start = reader.pos;
    var count: usize = 0;
    var end = start;
    var first: immediates.Instruction = undefined;
    while (true) : (count += 1) {
        end = reader.pos;
        const ins = try immediates.next(reader.data, &reader.pos);
        if (ins.op == 0x0B) break;
        if (count == 0) first = ins;
    }
    const code = reader.data[start..end];
    try pending.constants.append(allocator, .{ .code = code, .expected = expected, .visible_globals = visible_globals });
    if (count == 1) {
        var operand: BinaryReader = .{ .data = code, .pos = 1 };
        switch (first.op) {
            0x41 => return .{ .i32_const = try operand.readI32() },
            0x42 => return .{ .i64_const = try operand.readI64() },
            0x43 => return .{ .f32_const = try operand.readF32() },
            0x44 => return .{ .f64_const = try operand.readF64() },
            0x23 => return .{ .global_get = first.index },
            0xD0 => return .{ .ref_null = if (first.type.isIndexed()) .nonfuncref else first.type.vt },
            0xD2 => return .{ .ref_func = first.index },
            else => {},
        }
    }
    return .{ .bytecode = code };
}

// ─── Section parsers ────────────────────────────────────────────────────────

const TypeSectionResult = struct {
    types: []types.FuncType,
    rec_groups: []const types.RecGroupInfo,
};

fn parseTypeSection(reader: *BinaryReader, allocator: std.mem.Allocator) LoadError!TypeSectionResult {
    const count = try reader.readCount();
    if (count == 0) return .{ .types = &.{}, .rec_groups = &.{} };
    if (count > max_module_types) return error.TooManyTypes;

    // Recursion groups (0x4E) are flattened into one list of types.
    var func_types_list: std.ArrayList(types.FuncType) = .empty;
    var rec_groups_list: std.ArrayList(types.RecGroupInfo) = .empty;
    // The number of supertypes above each type.
    var depths: std.ArrayList(u8) = .empty;
    defer depths.deinit(allocator);
    // Growing by one type at a time would leave each smaller copy in the arena of the module.
    inline for (.{ &func_types_list, &rec_groups_list, &depths }) |list| try list.ensureTotalCapacityPrecise(allocator, count);
    var entries_parsed: u32 = 0;
    while (entries_parsed < count) : (entries_parsed += 1) {
        const tag = try reader.readByte();
        if (tag == 0x4E) {
            // rec group: count of sub-entries, then sub-entries
            const rec_count = try reader.readCount();
            const group_start: u32 = @intCast(func_types_list.items.len);
            if (rec_count > max_module_types - group_start) return error.TooManyTypes;
            inline for (.{ &func_types_list, &rec_groups_list, &depths }) |list| try list.ensureUnusedCapacity(allocator, rec_count);
            var ri: u32 = 0;
            while (ri < rec_count) : (ri += 1) {
                const ft = try parseOneType(reader, allocator, group_start + rec_count);
                try depths.append(allocator, try supertypeDepth(ft.supertype_idx, depths.items));
                func_types_list.append(allocator, ft) catch return error.OutOfMemory;
                rec_groups_list.append(allocator, .{ .group_start = group_start, .group_size = rec_count }) catch return error.OutOfMemory;
            }
        } else {
            // Single type entry (0x60 func, 0x50 sub, 0x4F sub final)
            reader.pos -= 1; // unread the tag
            if (func_types_list.items.len == max_module_types) return error.TooManyTypes;
            const ft = try parseOneType(reader, allocator, @intCast(func_types_list.items.len + 1));
            try depths.append(allocator, try supertypeDepth(ft.supertype_idx, depths.items));
            func_types_list.append(allocator, ft) catch return error.OutOfMemory;
            rec_groups_list.append(allocator, .{ .group_start = @intCast(func_types_list.items.len - 1), .group_size = 1 }) catch return error.OutOfMemory;
        }
    }
    return .{
        .types = func_types_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
        .rec_groups = rec_groups_list.toOwnedSlice(allocator) catch return error.OutOfMemory,
    };
}

/// What other engines allow, too.
const max_module_types = 1_000_000;
/// What other engines allow, too. Looking for a common supertype takes this many steps.
const max_supertype_depth = 63;

/// The depth of the type that follows those with `depths`.
fn supertypeDepth(supertype: u32, depths: []const u8) LoadError!u8 {
    if (supertype == immediates.no_index) return 0;
    if (supertype >= depths.len) return error.InvalidTypeIndex;
    if (depths[supertype] == max_supertype_depth) return error.InvalidFuncType;
    return depths[supertype] + 1;
}

/// Reads a type that may refer to the first `max_types` types.
fn parseOneType(reader: *BinaryReader, allocator: std.mem.Allocator, max_types: u32) LoadError!types.FuncType {
    var tag = try reader.readByte();
    // Without 0x50 (sub) a type is final and has no supertype.
    var is_final = true;
    var supertype: u32 = immediates.no_index;
    if (tag == 0x50 or tag == 0x4F) {
        is_final = tag == 0x4F;
        switch (try reader.readU32()) {
            0 => {},
            1 => supertype = @min(try reader.readU32(), immediates.no_index - 1),
            else => return error.InvalidFuncType,
        }
        tag = try reader.readByte();
    }
    var result = try switch (tag) {
        0x5E => parseArrayType(reader, allocator, max_types),
        0x5F => parseStructType(reader, allocator, max_types),
        0x60 => parseFuncType(reader, allocator, max_types),
        else => error.InvalidFuncType,
    };
    result.is_final = is_final;
    result.supertype_idx = supertype;
    return result;
}

fn parseStructType(reader: *BinaryReader, allocator: std.mem.Allocator, max_types: u32) LoadError!types.FuncType {
    const field_count = try reader.readCount();
    var ftidxs = if (field_count > 0) try allocator.alloc(u32, field_count) else @as([]u32, &.{});
    var ftypes = if (field_count > 0) try allocator.alloc(types.ValType, field_count) else @as([]types.ValType, &.{});
    var fmuts = if (field_count > 0) try allocator.alloc(u8, field_count) else @as([]u8, &.{});
    var has_defaults = true;
    var fi: u32 = 0;
    while (fi < field_count) : (fi += 1) {
        const info = try readType(immediates.storageType, reader, max_types);
        ftidxs[fi] = info.tidx;
        ftypes[fi] = info.vt;
        const mut_byte = try reader.readByte(); // mutability (bit 0)
        if (mut_byte & 0x01 != mut_byte) return error.MalformedMutability;
        // Encode packed type in high bits: bit 4 = i8, bit 5 = i16
        fmuts[fi] = mut_byte | (info.pack << 4);
        has_defaults = has_defaults and relations.hasDefault(info);
    }
    return .{ .params = &.{}, .results = &.{}, .kind = .struct_, .field_tidxs = ftidxs, .field_types = ftypes, .field_muts = fmuts, .has_defaults = has_defaults };
}

fn parseArrayType(reader: *BinaryReader, allocator: std.mem.Allocator, max_types: u32) LoadError!types.FuncType {
    const info = try readType(immediates.storageType, reader, max_types);
    const mut_byte = try reader.readByte(); // mutability
    if (mut_byte & 0x01 != mut_byte) return error.MalformedMutability; // must be 0 or 1
    var ftidxs = try allocator.alloc(u32, 1);
    ftidxs[0] = info.tidx;
    var ftypes = try allocator.alloc(types.ValType, 1);
    ftypes[0] = info.vt;
    var fmuts = try allocator.alloc(u8, 1);
    fmuts[0] = mut_byte | (info.pack << 4);
    return .{ .params = &.{}, .results = &.{}, .kind = .array, .field_tidxs = ftidxs, .field_types = ftypes, .field_muts = fmuts };
}

fn parseFuncType(reader: *BinaryReader, allocator: std.mem.Allocator, max_types: u32) LoadError!types.FuncType {
    const param_count = try reader.readCount();
    if (param_count > max_params) return error.InvalidFuncType;
    var params: []types.ValType = &.{};
    var param_tidxs: []u32 = &.{};
    if (param_count > 0) {
        params = try allocator.alloc(types.ValType, param_count);
        param_tidxs = try allocator.alloc(u32, param_count);
        for (params, param_tidxs) |*v, *t| {
            const info = try readValTypeWithTidx(reader, max_types);
            v.* = info.vt;
            t.* = info.tidx;
        }
    }

    const result_count = try reader.readCount();
    if (result_count > max_results) return error.InvalidFuncType;
    var results: []types.ValType = &.{};
    var result_tidxs: []u32 = &.{};
    if (result_count > 0) {
        results = try allocator.alloc(types.ValType, result_count);
        result_tidxs = try allocator.alloc(u32, result_count);
        for (results, result_tidxs) |*v, *t| {
            const info = try readValTypeWithTidx(reader, max_types);
            v.* = info.vt;
            t.* = info.tidx;
        }
    }

    return .{ .params = params, .results = results, .param_tidxs = param_tidxs, .result_tidxs = result_tidxs };
}

/// Other engines have the same limits.
const max_locals = 50_000;
const max_params = 1000;
const max_results = 1000;

/// Reads the type index of a tag. The type is that of a function without results.
fn readTagType(reader: *BinaryReader, module_types: []const types.FuncType) LoadError!u32 {
    if (try reader.readByte() != 0) return error.UnknownTag; // attribute
    const index = try reader.readU32();
    if (index >= module_types.len or module_types[index].kind != .func) return error.InvalidTypeIndex;
    if (module_types[index].results.len != 0) return error.TypeMismatch;
    return index;
}

fn parseImportSection(reader: *BinaryReader, allocator: std.mem.Allocator, module: *const types.WasmModule) LoadError![]const types.ImportDesc {
    const count = try reader.readCount();
    if (count == 0) return &.{};
    var imports_list: std.ArrayList(types.ImportDesc) = .empty;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const module_name = try reader.readName();
        const field_name = try reader.readName();
        const kind_byte = try reader.readByte();

        const kind: types.ExternalKind = switch (kind_byte) {
            0x00 => .function,
            0x01 => .table,
            0x02 => .memory,
            0x03 => .global,
            0x04 => .tag,
            else => return error.InvalidImportKind,
        };

        var imp = types.ImportDesc{
            .module_name = module_name,
            .field_name = field_name,
            .kind = kind,
        };

        switch (kind) {
            .function => imp.func_type_idx = try reader.readU32(),
            .table => imp.table_type = try readTableType(reader, module),
            .memory => imp.memory_type = try readMemoryType(reader),
            .global => imp.global_type = try readGlobalType(reader, @intCast(module.types.len)),
            .tag => imp.tag_type_idx = try readTagType(reader, module.types),
        }
        try imports_list.append(allocator, imp);
    }
    return imports_list.toOwnedSlice(allocator);
}

fn parseFunctionSection(reader: *BinaryReader, allocator: std.mem.Allocator) LoadError![]u32 {
    const count = try reader.readCount();
    if (count == 0) return &[_]u32{};
    const indices = try allocator.alloc(u32, count);
    for (indices) |*idx| {
        idx.* = try reader.readU32();
    }
    return indices;
}

fn parseTableSection(reader: *BinaryReader, allocator: std.mem.Allocator, module: *const types.WasmModule, pending: *Pending) LoadError![]const types.TableType {
    const count = try reader.readCount();
    if (count == 0) return &.{};
    const tables = try allocator.alloc(types.TableType, count);
    for (tables) |*t| {
        // A table with an initializer begins with 0x40 0x00.
        const has_initializer = reader.remaining() > 0 and reader.data[reader.pos] == 0x40;
        if (has_initializer and !std.mem.eql(u8, try reader.readBytes(2), &.{ 0x40, 0x00 })) return error.InvalidValType;
        t.* = try readTableType(reader, module);
        const element: Type = .{ .vt = t.elem_type, .tidx = t.elem_tidx };
        if (has_initializer) t.init_expr = try parseInitExpr(reader, allocator, pending, .{ .value = element }, module.import_global_count);
    }
    return tables;
}

fn parseMemorySection(reader: *BinaryReader, allocator: std.mem.Allocator) LoadError![]const types.MemoryType {
    const count = try reader.readCount();
    if (count == 0) return &.{};
    const memories = try allocator.alloc(types.MemoryType, count);
    for (memories) |*m| {
        m.* = try readMemoryType(reader);
    }
    return memories;
}

fn parseGlobalSection(reader: *BinaryReader, allocator: std.mem.Allocator, module: *const types.WasmModule, pending: *Pending) LoadError![]const types.WasmGlobal {
    const count = try reader.readCount();
    if (count == 0) return &.{};
    const globals = try allocator.alloc(types.WasmGlobal, count);
    for (globals, module.import_global_count..) |*g, visible_globals| {
        const global_type = try readGlobalType(reader, @intCast(module.types.len));
        const value: Type = .{ .vt = global_type.val_type, .tidx = global_type.type_idx };
        const init_expr = try parseInitExpr(reader, allocator, pending, .{ .value = value }, @intCast(visible_globals));
        g.* = .{ .global_type = global_type, .init_expr = init_expr };
    }
    return globals;
}

fn parseExportSection(reader: *BinaryReader, allocator: std.mem.Allocator) LoadError![]const types.ExportDesc {
    const count = try reader.readCount();
    if (count == 0) return &.{};
    var exports_list: std.ArrayList(types.ExportDesc) = .empty;
    var names: std.StringHashMapUnmanaged(void) = .empty;
    defer names.deinit(allocator);
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const name = try reader.readName();
        const kind_byte = try reader.readByte();
        const index = try reader.readU32();
        if ((try names.getOrPut(allocator, name)).found_existing) return error.DuplicateExportName;
        const kind: types.ExternalKind = switch (kind_byte) {
            0x00 => .function,
            0x01 => .table,
            0x02 => .memory,
            0x03 => .global,
            0x04 => .tag,
            else => return error.InvalidExportKind,
        };
        try exports_list.append(allocator, .{ .name = name, .kind = kind, .index = index });
    }
    return exports_list.toOwnedSlice(allocator);
}

fn parseElementSection(reader: *BinaryReader, allocator: std.mem.Allocator, module: *const types.WasmModule, pending: *Pending) LoadError![]const types.ElemSegment {
    const visible_globals: u32 = module.import_global_count + @as(u32, @intCast(module.globals.len));
    const elements = try allocator.alloc(types.ElemSegment, try reader.readCount());
    for (elements) |*segment| {
        // Bit 0: passive or declarative. Bit 1: declarative, or with the index of a
        // table. Bit 2: expressions instead of function indices.
        const flags = try reader.readU32();
        if (flags > 7) return error.InvalidElemSegment;
        const is_active = flags & 1 == 0;
        const has_expressions = flags & 4 != 0;
        const table_idx = if (flags & 3 == 2) try reader.readU32() else 0;
        const offset = if (is_active) try parseInitExpr(reader, allocator, pending, .{ .table = table_idx }, visible_globals) else null;
        // The other flags are followed by the type of the elements.
        const element: Type = if (has_expressions)
            (if (flags & 3 == 0) relations.funcref else try readRefType(reader, @intCast(module.types.len)))
        else blk: {
            if (flags & 3 != 0 and try reader.readByte() != 0) return error.InvalidElemSegment;
            break :blk relations.funcref.nonNull();
        };
        try pending.elements.append(allocator, element);

        // A function index for each element, null for the null reference. What has to
        // be evaluated is in `expressions`.
        const indices = try allocator.alloc(?u32, try reader.readCount());
        var expressions: []?types.InitExpr = &.{};
        for (indices, 0..) |*index, i| {
            if (!has_expressions) {
                index.* = try reader.readU32();
                continue;
            }
            const expr = try parseInitExpr(reader, allocator, pending, .{ .value = element }, visible_globals);
            index.* = if (expr == .ref_func) expr.ref_func else null;
            if (expr != .ref_func and expr != .ref_null and expressions.len == 0) {
                expressions = try allocator.alloc(?types.InitExpr, indices.len);
                for (expressions[0..i], indices[0..i]) |*before, function| {
                    before.* = if (function) |value| .{ .ref_func = value } else null;
                }
            }
            if (expressions.len > 0) expressions[i] = if (expr == .ref_null) null else expr;
        }
        segment.* = .{
            .table_idx = table_idx,
            .offset = offset,
            .kind = switch (relations.topType(module.types, element).vt) {
                .funcref => .func_ref,
                .externref => .extern_ref,
                else => .gc_ref,
            },
            .func_indices = indices,
            .elem_exprs = expressions,
            .is_passive = flags & 3 == 1,
            .is_declarative = flags & 3 == 3,
            .type_idx = if (element.isIndexed()) element.tidx else immediates.no_index,
            .nullable_elements = relations.isNullable(element),
        };
    }
    return elements;
}

fn parseCodeSection(
    reader: *BinaryReader,
    func_type_indices: []const u32,
    module_types: []const types.FuncType,
    allocator: std.mem.Allocator,
) LoadError![]const types.WasmFunction {
    const count = try reader.readCount();
    if (count == 0) return &.{};
    if (count != func_type_indices.len) return error.InvalidSectionSize;

    const functions = try allocator.alloc(types.WasmFunction, count);
    for (functions, 0..) |*func, i| {
        var body = try reader.readPart(try reader.readU32());

        const local_decl_count = try body.readCount();
        var total_locals: u64 = 0;
        const locals: []const types.LocalDecl = if (local_decl_count > 0) blk: {
            const l = try allocator.alloc(types.LocalDecl, local_decl_count);
            for (l) |*ld| {
                const lcount = try body.readU32();
                const info = try readValTypeWithTidx(&body, @intCast(module_types.len));
                ld.* = .{ .count = lcount, .val_type = info.vt, .type_idx = info.tidx };
                total_locals += lcount;
                if (total_locals > max_locals) return error.TooManyLocals;
            }
            break :blk l;
        } else &[_]types.LocalDecl{};

        const code = body.data[body.pos..];

        // Function body must end with END (0x0B) opcode
        if (code.len == 0 or code[code.len - 1] != 0x0B) return error.InvalidSectionSize;

        const type_idx = func_type_indices[i];
        if (type_idx >= module_types.len) return error.InvalidTypeIndex;
        const func_type = module_types[type_idx];

        func.* = .{
            .type_idx = type_idx,
            .func_type = func_type,
            .local_count = @intCast(total_locals),
            .locals = locals,
            .code = code,
        };
    }
    return functions;
}

fn parseDataSection(reader: *BinaryReader, allocator: std.mem.Allocator, module: *const types.WasmModule, pending: *Pending) LoadError![]const types.DataSegment {
    const visible_globals: u32 = module.import_global_count + @as(u32, @intCast(module.globals.len));
    const count = try reader.readCount();
    if (count == 0) return &.{};
    const segments = try allocator.alloc(types.DataSegment, count);
    for (segments) |*seg| {
        const flags = try reader.readU32();
        switch (flags) {
            0 => {
                // Active, memory 0, offset expr, data bytes
                const offset = try parseInitExpr(reader, allocator, pending, .{ .memory = 0 }, visible_globals);
                const data_len = try reader.readU32();
                const data = try reader.readBytes(data_len);
                seg.* = .{
                    .memory_idx = 0,
                    .offset = offset,
                    .data = data,
                };
            },
            1 => {
                // Passive segment
                const data_len = try reader.readU32();
                const data = try reader.readBytes(data_len);
                seg.* = .{
                    .memory_idx = 0,
                    .offset = .{ .i32_const = 0 },
                    .data = data,
                    .is_passive = true,
                };
            },
            2 => {
                // Active, explicit memory index
                const memory_idx = try reader.readU32();
                const offset = try parseInitExpr(reader, allocator, pending, .{ .memory = memory_idx }, visible_globals);
                const data_len = try reader.readU32();
                const data = try reader.readBytes(data_len);
                seg.* = .{
                    .memory_idx = memory_idx,
                    .offset = offset,
                    .data = data,
                };
            },
            else => return error.InvalidDataSegment,
        }
    }
    return segments;
}

// ─── Public API ─────────────────────────────────────────────────────────────

/// Load a Wasm module from binary data.
pub fn load(data: []const u8, allocator: std.mem.Allocator) LoadError!types.WasmModule {
    var reader = BinaryReader{ .data = data };

    const magic = try reader.readFixedU32();
    if (magic != types.wasm_magic) return error.InvalidMagic;
    const version = try reader.readFixedU32();
    if (version == types.component_version) return error.IsComponent;
    if (version != types.wasm_version) return error.InvalidVersion;

    var module = types.WasmModule{};
    var pending: Pending = .{};
    defer pending.deinit(allocator);
    var last_place: u8 = 0;
    var func_type_indices: []const u32 = &[_]u32{};

    while (reader.remaining() > 0) {
        const section_id = try reader.readByte();
        const section_size = try reader.readU32();

        // Custom sections can appear anywhere, each other section once and in its place.
        const place = switch (std.enums.fromInt(types.SectionId, section_id) orelse return error.MalformedSectionId) {
            .custom => last_place,
            .type, .import, .function, .table, .memory => |id| 2 * @backingInt(id),
            .tag => 2 * @backingInt(types.SectionId.memory) + 1,
            .global, .@"export", .start, .element => |id| 2 * @backingInt(id),
            .data_count => 2 * @backingInt(types.SectionId.element) + 1,
            .code, .data => |id| 2 * @backingInt(id),
        };
        if (section_id != 0 and place <= last_place) return error.InvalidSectionOrder;
        last_place = place;

        var section = reader.readPart(section_size) catch return error.InvalidSectionSize;

        switch (@as(types.SectionId, @fromBackingInt(@intCast(section_id)))) {
            .custom => {
                // Parse the custom section name to validate UTF-8
                _ = try section.readName();
                continue;
            },
            .type => {
                const type_result = try parseTypeSection(&section, allocator);
                module.types = type_result.types;
                module.rec_groups = type_result.rec_groups;
                module.canonical_type_map = try relations.canonicalize(allocator, module.types, module.rec_groups);
                for (module.types) |*sub| {
                    if (sub.supertype_idx == immediates.no_index) continue;
                    const super = &type_result.types[sub.supertype_idx];
                    if (!relations.fitsSupertype(module.types, sub, super)) return error.InvalidFuncType;
                    super.has_subtypes = true;
                }
            },
            .import => {
                module.imports = try parseImportSection(&section, allocator, &module);
                for (module.imports) |imp| {
                    switch (imp.kind) {
                        .function => module.import_function_count += 1,
                        .table => module.import_table_count += 1,
                        .memory => module.import_memory_count += 1,
                        .global => module.import_global_count += 1,
                        .tag => module.import_tag_count += 1,
                    }
                }
            },
            .function => func_type_indices = try parseFunctionSection(&section, allocator),
            .table => module.tables = try parseTableSection(&section, allocator, &module, &pending),
            .memory => module.memories = try parseMemorySection(&section, allocator),
            .global => module.globals = try parseGlobalSection(&section, allocator, &module, &pending),
            .@"export" => module.exports = try parseExportSection(&section, allocator),
            .start => module.start_function = try section.readU32(),
            .element => module.elements = try parseElementSection(&section, allocator, &module, &pending),
            .code => module.functions = try parseCodeSection(&section, func_type_indices, module.types, allocator),
            .data => module.data_segments = try parseDataSection(&section, allocator, &module, &pending),
            .data_count => module.data_count = try section.readU32(),
            .tag => {
                const tag_types = try allocator.alloc(u32, try section.readCount());
                for (tag_types) |*tag_type| tag_type.* = try readTagType(&section, module.types);
                module.tag_types = tag_types;
            },
        }

        if (section.remaining() != 0) return error.InvalidSectionSize;
    }

    // Function section count must match code section count
    if (func_type_indices.len != module.functions.len) return error.InvalidSectionSize;

    // Validate function type indices from function section
    for (func_type_indices) |type_idx| {
        if (type_idx >= module.types.len or module.types[type_idx].kind != .func) return error.InvalidTypeIndex;
    }

    try validateModule(&module, &pending, allocator);
    if (type_digest.isNeeded(&module)) module.type_digests = try type_digest.ofTypes(allocator, &module);

    return module;
}

/// Checks what depends on more than one section.
fn validateModule(module: *const types.WasmModule, pending: *const Pending, allocator: std.mem.Allocator) LoadError!void {
    const total_funcs: u32 = module.import_function_count + @as(u32, @intCast(module.functions.len));
    const total_tables: u32 = module.import_table_count + @as(u32, @intCast(module.tables.len));
    const total_memories: u32 = module.import_memory_count + @as(u32, @intCast(module.memories.len));
    const total_globals: u32 = module.import_global_count + @as(u32, @intCast(module.globals.len));
    const total_tags: u32 = module.import_tag_count + @as(u32, @intCast(module.tag_types.len));

    // Validate memory limits
    for (module.memories) |mem| {
        try validateMemoryLimits(mem);
    }

    // Validate table limits
    for (module.tables) |table| {
        if (table.limits.max) |max| {
            if (table.limits.min > max) return error.InvalidLimits;
        }
        // Non-nullable element types require a table initializer
        if (!relations.hasDefault(.{ .vt = table.elem_type, .tidx = table.elem_tidx }) and table.init_expr == null) {
            return error.TypeMismatch;
        }
    }

    // Validate import types and limits
    for (module.imports) |imp| {
        switch (imp.kind) {
            .function => {
                const index = imp.func_type_idx.?;
                if (index >= module.types.len or module.types[index].kind != .func) return error.InvalidTypeIndex;
            },
            .memory => {
                if (imp.memory_type) |mem| {
                    try validateMemoryLimits(mem);
                }
            },
            .table => {
                if (imp.table_type) |table| {
                    if (table.limits.max) |max| {
                        if (table.limits.min > max) return error.InvalidLimits;
                    }
                }
            },
            .global => {},
            .tag => {},
        }
    }

    const spaces = try indexSpaces(module, pending, allocator);
    defer freeIndexSpaces(spaces, allocator);

    // Validate export index bounds
    for (module.exports) |exp| {
        switch (exp.kind) {
            .function => {
                if (exp.index >= total_funcs) return error.UnknownFunction;
            },
            .table => {
                if (exp.index >= total_tables) return error.UnknownTable;
            },
            .memory => {
                if (exp.index >= total_memories) return error.UnknownMemory;
            },
            .global => {
                if (exp.index >= total_globals) return error.UnknownGlobal;
            },
            .tag => {
                if (exp.index >= total_tags) return error.UnknownTag;
            },
        }
    }

    // Start function validation
    if (module.start_function) |start_idx| {
        if (start_idx >= total_funcs) return error.InvalidStartFunction;
        const func_type = module.types[spaces.functions[start_idx]];
        if (func_type.params.len != 0 or func_type.results.len != 0) return error.InvalidStartFunction;
    }

    // Data count section must match data segment count
    if (module.data_count) |dc| {
        if (dc != @as(u32, @intCast(module.data_segments.len))) return error.DataCountMismatch;
    }

    var declared: std.DynamicBitSetUnmanaged = try .initEmpty(allocator, total_funcs);
    defer declared.deinit(allocator);
    for (module.exports) |exp| {
        if (exp.kind == .function) declared.set(exp.index);
    }
    for (module.elements) |segment| {
        for (segment.func_indices) |function| {
            const index = function orelse continue;
            if (index >= total_funcs) return error.UnknownFunction;
            declared.set(index);
        }
    }

    var checker: validator.Checker = .{ .spaces = &spaces, .declared = &declared, .allocator = allocator };
    defer checker.deinit();
    for (pending.constants.items) |constant| {
        const expected: Type = switch (constant.expected) {
            .value => |value| value,
            .memory => |index| if (index < total_memories) spaces.memoryAddress(index) else return error.UnknownMemory,
            .table => |index| if (index < total_tables) spaces.tableAddress(index) else return error.UnknownTable,
        };
        try checker.checkConstant(constant.code, expected, constant.visible_globals);
    }
    for (module.elements, pending.elements.items) |segment, element| {
        if (segment.is_passive or segment.is_declarative) continue;
        if (!relations.matches(module.types, spaces.canonical(element), spaces.tableElement(segment.table_idx))) return error.TypeMismatch;
    }
    for (module.functions) |*func| try checker.checkFunction(func);
}

fn indexSpaces(module: *const types.WasmModule, pending: *const Pending, allocator: std.mem.Allocator) LoadError!validator.Spaces {
    const functions = try allocator.alloc(u32, module.import_function_count + module.functions.len);
    const tables = try allocator.alloc(types.TableType, module.import_table_count + module.tables.len);
    const memories = try allocator.alloc(types.MemoryType, module.import_memory_count + module.memories.len);
    const globals = try allocator.alloc(types.GlobalType, module.import_global_count + module.globals.len);
    const tags = try allocator.alloc(u32, module.import_tag_count + module.tag_types.len);
    var next: std.EnumArray(types.ExternalKind, usize) = .initFill(0);
    for (module.imports) |imp| {
        const i = next.get(imp.kind);
        next.set(imp.kind, i + 1);
        switch (imp.kind) {
            .function => functions[i] = imp.func_type_idx.?,
            .table => tables[i] = imp.table_type.?,
            .memory => memories[i] = imp.memory_type.?,
            .global => globals[i] = imp.global_type.?,
            .tag => tags[i] = imp.tag_type_idx.?,
        }
    }
    for (functions[module.import_function_count..], module.functions) |*index, func| index.* = func.type_idx;
    @memcpy(tables[module.import_table_count..], module.tables);
    @memcpy(memories[module.import_memory_count..], module.memories);
    for (globals[module.import_global_count..], module.globals) |*global_type, global| global_type.* = global.global_type;
    @memcpy(tags[module.import_tag_count..], module.tag_types);
    return .{
        .types = module.types,
        .canonical_types = module.canonical_type_map,
        .functions = functions,
        .tables = tables,
        .memories = memories,
        .globals = globals,
        .tags = tags,
        .elements = pending.elements.items,
        .data_segments = module.data_count,
    };
}

fn freeIndexSpaces(spaces: validator.Spaces, allocator: std.mem.Allocator) void {
    allocator.free(spaces.tags);
    allocator.free(spaces.globals);
    allocator.free(spaces.memories);
    allocator.free(spaces.tables);
    allocator.free(spaces.functions);
}

fn validateMemoryLimits(mem: types.MemoryType) LoadError!void {
    const max_pages: u64 = if (mem.is_memory64) (1 << 48) else 65536;
    if (mem.is_shared and mem.limits.max == null) return error.InvalidLimits;
    if (mem.limits.min > max_pages) return error.InvalidLimits;
    if (mem.limits.max) |max| {
        if (max > max_pages) return error.InvalidLimits;
        if (mem.limits.min > max) return error.InvalidLimits;
    }
}

const testing = std.testing;

/// Wasm header: \0asm followed by version 1.
const wasm_header = [_]u8{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 };

test "load: minimal valid module" {
    const module = try load(&wasm_header, testing.allocator);
    try testing.expectEqual(@as(?u32, null), module.start_function);
    try testing.expectEqual(@as(usize, 0), module.types.len);
    try testing.expectEqual(@as(usize, 0), module.imports.len);
    try testing.expectEqual(@as(usize, 0), module.functions.len);
    try testing.expectEqual(@as(usize, 0), module.memories.len);
    try testing.expectEqual(@as(usize, 0), module.exports.len);
}

test "load: module with one type (func() -> ())" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    // type section: id=1, size=4, count=1, 0x60, params=0, results=0
    const data = wasm_header ++ [_]u8{ 0x01, 0x04, 0x01, 0x60, 0x00, 0x00 };
    const module = try load(&data, allocator);
    try testing.expectEqual(@as(usize, 1), module.types.len);
    try testing.expectEqual(@as(usize, 0), module.types[0].params.len);
    try testing.expectEqual(@as(usize, 0), module.types[0].results.len);
}

test "load: type with params and results" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    // func(i32, i32) -> i32
    const data = wasm_header ++ [_]u8{
        0x01, 0x07, // type section, size=7
        0x01, // count=1
        0x60, // func tag
        0x02, 0x7F, 0x7F, // 2 params: i32, i32
        0x01, 0x7F, // 1 result: i32
    };
    const module = try load(&data, allocator);
    try testing.expectEqual(@as(usize, 1), module.types.len);
    try testing.expectEqual(@as(usize, 2), module.types[0].params.len);
    try testing.expectEqual(types.ValType.i32, module.types[0].params[0]);
    try testing.expectEqual(types.ValType.i32, module.types[0].params[1]);
    try testing.expectEqual(@as(usize, 1), module.types[0].results.len);
    try testing.expectEqual(types.ValType.i32, module.types[0].results[0]);
}

test "load: module with one function" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const data = wasm_header ++ [_]u8{
        // type section: 1 type, func() -> ()
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        // function section: 1 func, type idx 0
        0x03, 0x02, 0x01, 0x00,
        // code section: 1 body, body_size=2, 0 locals, end
        0x0A, 0x04,
        0x01, 0x02, 0x00, 0x0B,
    };
    const module = try load(&data, allocator);
    try testing.expectEqual(@as(usize, 1), module.functions.len);
    try testing.expectEqual(@as(u32, 0), module.functions[0].type_idx);
    try testing.expectEqual(@as(u32, 0), module.functions[0].local_count);
    try testing.expectEqual(@as(usize, 0), module.functions[0].locals.len);
    // Code should be just the end opcode
    try testing.expectEqual(@as(usize, 1), module.functions[0].code.len);
    try testing.expectEqual(@as(u8, 0x0B), module.functions[0].code[0]);
}

test "load: module with memory" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        // memory section: 1 memory, limits flag=0 (no max), min=1
        0x05, 0x03, 0x01, 0x00, 0x01,
    };
    const module = try load(&data, arena.allocator());
    try testing.expectEqual(@as(usize, 1), module.memories.len);
    try testing.expectEqual(@as(u64, 1), module.memories[0].limits.min);
    try testing.expectEqual(@as(?u64, null), module.memories[0].limits.max);
}

test "load: memory with max" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        // memory section: 1 memory, limits flag=1 (has max), min=1, max=4
        0x05, 0x04, 0x01, 0x01, 0x01, 0x04,
    };
    const module = try load(&data, arena.allocator());
    try testing.expectEqual(@as(usize, 1), module.memories.len);
    try testing.expectEqual(@as(u64, 1), module.memories[0].limits.min);
    try testing.expectEqual(@as(?u64, 4), module.memories[0].limits.max);
}

test "load: module with export" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const data = wasm_header ++ [_]u8{
        // type section
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        // function section
        0x03, 0x02, 0x01, 0x00,
        // export section: 1 export, name="main", kind=function, idx=0
        0x07, 0x08,
        0x01, 0x04, 'm',  'a',  'i',  'n',
        0x00, 0x00,
        // code section
        0x0A, 0x04, 0x01, 0x02,
        0x00, 0x0B,
    };
    const module = try load(&data, allocator);
    try testing.expectEqual(@as(usize, 1), module.exports.len);
    try testing.expect(std.mem.eql(u8, "main", module.exports[0].name));
    try testing.expectEqual(types.ExternalKind.function, module.exports[0].kind);
    try testing.expectEqual(@as(u32, 0), module.exports[0].index);
}

test "load: module with import" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const data = wasm_header ++ [_]u8{
        // type section: func() -> ()
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        // import section: 1 import, module="env", field="f", kind=function, type=0
        0x02, 0x09, 0x01, 0x03, 'e',  'n',
        'v',  0x01, 'f',  0x00, 0x00,
    };
    const module = try load(&data, allocator);
    try testing.expectEqual(@as(usize, 1), module.imports.len);
    try testing.expect(std.mem.eql(u8, "env", module.imports[0].module_name));
    try testing.expect(std.mem.eql(u8, "f", module.imports[0].field_name));
    try testing.expectEqual(types.ExternalKind.function, module.imports[0].kind);
    try testing.expectEqual(@as(?u32, 0), module.imports[0].func_type_idx);
    try testing.expectEqual(@as(u32, 1), module.import_function_count);
}

test "load: module with data segment" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const data = wasm_header ++ [_]u8{
        // memory section: 1 memory, min=1
        0x05, 0x03, 0x01, 0x00, 0x01,
        // data section: 1 segment, flags=0, i32.const(0), end, 2 bytes "hi"
        0x0B, 0x08, 0x01, 0x00, 0x41,
        0x00, 0x0B, 0x02, 'h',  'i',
    };
    const module = try load(&data, allocator);
    try testing.expectEqual(@as(usize, 1), module.data_segments.len);
    try testing.expectEqual(@as(u32, 0), module.data_segments[0].memory_idx);
    try testing.expect(std.mem.eql(u8, "hi", module.data_segments[0].data));
    try testing.expectEqual(@as(i32, 0), module.data_segments[0].offset.i32_const);
}

test "load: module with global" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const data = wasm_header ++ [_]u8{
        // global section: 1 global, i32 mutable, init=i32.const(42), end
        0x06, 0x06, 0x01, 0x7F, 0x01, 0x41, 0x2A, 0x0B,
    };
    const module = try load(&data, allocator);
    try testing.expectEqual(@as(usize, 1), module.globals.len);
    try testing.expectEqual(types.ValType.i32, module.globals[0].global_type.val_type);
    try testing.expectEqual(types.GlobalType.Mutability.mutable, module.globals[0].global_type.mutability);
    try testing.expectEqual(@as(i32, 42), module.globals[0].init_expr.i32_const);
}

test "load: module with start function" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const data = wasm_header ++ [_]u8{
        // type section
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        // function section
        0x03, 0x02, 0x01, 0x00,
        // start section: function index 0
        0x08, 0x01,
        0x00,
        // code section
        0x0A, 0x04, 0x01, 0x02, 0x00,
        0x0B,
    };
    const module = try load(&data, allocator);
    try testing.expectEqual(@as(?u32, 0), module.start_function);
}

test "load: module with table" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        // table section: 1 table, funcref (0x70), limits: no max, min=1
        0x04, 0x04, 0x01, 0x70, 0x00, 0x01,
    };
    const module = try load(&data, arena.allocator());
    try testing.expectEqual(@as(usize, 1), module.tables.len);
    try testing.expectEqual(types.ValType.funcref, module.tables[0].elem_type);
    try testing.expectEqual(@as(u32, 1), module.tables[0].limits.min);
}

test "load: function with locals" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const data = wasm_header ++ [_]u8{
        // type section: func() -> ()
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        // function section: 1 func, type idx 0
        0x03, 0x02, 0x01, 0x00,
        // code section: 1 body, body_size=4, 1 local decl (2 x i32), end
        0x0A, 0x06,
        0x01, 0x04, 0x01, 0x02, 0x7F, 0x0B,
    };
    const module = try load(&data, allocator);
    try testing.expectEqual(@as(usize, 1), module.functions.len);
    try testing.expectEqual(@as(u32, 2), module.functions[0].local_count);
    try testing.expectEqual(@as(usize, 1), module.functions[0].locals.len);
    try testing.expectEqual(@as(u32, 2), module.functions[0].locals[0].count);
    try testing.expectEqual(types.ValType.i32, module.functions[0].locals[0].val_type);
}

test "load: invalid magic" {
    const data = [_]u8{ 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00 };
    try testing.expectError(error.InvalidMagic, load(&data, testing.allocator));
}

test "load: invalid version" {
    const data = [_]u8{ 0x00, 0x61, 0x73, 0x6D, 0x02, 0x00, 0x00, 0x00 };
    try testing.expectError(error.InvalidVersion, load(&data, testing.allocator));
}

test "load: truncated input (only magic)" {
    const data = [_]u8{ 0x00, 0x61, 0x73, 0x6D };
    try testing.expectError(error.UnexpectedEnd, load(&data, testing.allocator));
}

test "load: truncated input (empty)" {
    const data = [_]u8{};
    try testing.expectError(error.UnexpectedEnd, load(&data, testing.allocator));
}

test "load: duplicate section is rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        // memory section (id=5)
        0x05, 0x03, 0x01, 0x00, 0x01,
        // duplicate memory section (id=5)
        0x05, 0x03, 0x01, 0x00, 0x02,
    };
    try testing.expectError(error.InvalidSectionOrder, load(&data, arena.allocator()));
}

test "load: out-of-order sections rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        // function section (id=3) before type section (id=1) is out of order
        0x03, 0x02, 0x01, 0x00,
        0x01, 0x04, 0x01, 0x60,
        0x00, 0x00,
    };
    try testing.expectError(error.InvalidSectionOrder, load(&data, arena.allocator()));
}

test "load: custom section can appear anywhere" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        // custom section (id=0): size=5, name="test" (4 bytes)
        0x00, 0x05, 0x04, 't',  'e',  's',  't',
        // memory section
        0x05, 0x03, 0x01, 0x00, 0x01,
        // another custom section
        0x00, 0x05,
        0x04, 't',  'e',  's',  't',
    };
    const module = try load(&data, arena.allocator());
    try testing.expectEqual(@as(usize, 1), module.memories.len);
}

test "load: data_count section" {
    const data = wasm_header ++ [_]u8{
        // data count section (id=12): size=1, count=0
        0x0C, 0x01, 0x00,
    };
    const module = try load(&data, testing.allocator);
    try testing.expectEqual(@as(?u32, 0), module.data_count);
}

test "load: section size mismatch rejected" {
    const data = wasm_header ++ [_]u8{
        // type section claims size=5 but only has 4 bytes of content
        0x01, 0x05, 0x01, 0x60, 0x00, 0x00,
    };
    try testing.expectError(error.InvalidSectionSize, load(&data, testing.allocator));
}

test "load: data segment with no memory rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    // data.45.wasm: data section with active segment for memory 0, but no memory
    const data = wasm_header ++ [_]u8{ 0x0B, 0x06, 0x01, 0x00, 0x41, 0x00, 0x0B, 0x00 };
    try testing.expectError(error.UnknownMemory, load(&data, arena.allocator()));
}

test "load: global.set on immutable global rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    // global.1.wasm: immutable f32 global with a function that does global.set
    const data = wasm_header ++ [_]u8{
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type: func()->()
        0x03, 0x02, 0x01, 0x00, // func section: 1 func, type 0
        0x06, 0x09, 0x01, 0x7D, 0x00, 0x43, 0x00, 0x00, 0x00, 0x00, 0x0B, // global: f32, immut, f32.const(0)
        0x0A, 0x0B, 0x01, 0x09, 0x00, 0x43, 0x00, 0x00, 0x80, 0x3F, 0x24, 0x00, 0x0B, // code: f32.const(1.0), global.set(0), end
    };
    try testing.expectError(error.TypeMismatch, load(&data, arena.allocator()));
}

test "load: illegal init expr in global rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    // global.5.wasm: init expr with f32.const followed by f32.neg (not valid constant expr)
    const data = wasm_header ++ [_]u8{ 0x06, 0x0A, 0x01, 0x7D, 0x00, 0x43, 0x00, 0x00, 0x00, 0x00, 0x8C, 0x0B };
    try testing.expectError(error.InvalidInitExpr, load(&data, arena.allocator()));
}

test "load: array.new_fixed without its elements in global rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{ 0x01, 0x04, 0x01, 0x5E, 0x7F, 0x00 } ++ [_]u8{ 0x06, 0x0D, 0x01, 0x6A, 0x00, 0xFB, 0x08, 0x00, 0x80, 0x80, 0x80, 0x80, 0x08, 0x01, 0x0B };
    try testing.expectError(error.TypeMismatch, load(&data, arena.allocator()));
}

test "load: illegal opcode 0xFF rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    // binary.126.wasm: function body with 0xFF opcode
    const data = wasm_header ++ [_]u8{
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type section
        0x03, 0x02, 0x01, 0x00, // func section
        0x0A, 0x08, 0x01, 0x06, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x0B, // code with 0xFF
    };
    try testing.expectError(error.IllegalOpcode, load(&data, arena.allocator()));
}

test "load: overflowing SIMD subopcode LEB rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        0x03, 0x02, 0x01, 0x00, 0x0A, 0x0A,
        0x01, 0x08, 0x00, 0xFD, 0x80, 0x80,
        0x80, 0x80, 0x10, 0x0B,
    };
    try testing.expectError(error.Overflow, load(&data, arena.allocator()));
}

test "load: SIMD vector operand type mismatch rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        0x03, 0x02, 0x01, 0x00, 0x0A, 0x09,
        0x01, 0x07, 0x00, 0x41, 0x00, 0xFD,
        0x4D, 0x1A, 0x0B,
    };
    try testing.expectError(error.TypeMismatch, load(&data, arena.allocator()));
}

test "load: reserved SIMD subopcode rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        0x03, 0x02, 0x01, 0x00, 0x0A, 0x07,
        0x01, 0x05, 0x00, 0xFD, 0x9A, 0x01,
        0x0B,
    };
    try testing.expectError(error.IllegalOpcode, load(&data, arena.allocator()));
}

test "load: out-of-range SIMD subopcode rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
        0x03, 0x02, 0x01, 0x00, 0x0A, 0x07,
        0x01, 0x05, 0x00, 0xFD, 0x94, 0x02,
        0x0B,
    };
    try testing.expectError(error.IllegalOpcode, load(&data, arena.allocator()));
}

test "unknown SIMD subopcodes rejected" {
    const cases = [_][]const u8{
        &.{ 0xFD, 0x9A, 0x01, 0x0B },
        &.{ 0xFD, 0x94, 0x02, 0x0B },
    };
    for (cases) |code| try testing.expectError(error.IllegalOpcode, loadBody(code));
}

test "SIMD immediates reject invalid lanes and excessive alignment" {
    const cases = [_][]const u8{
        // Shuffle lane must select one of the 32 input lanes.
        &.{
            0xFD, 0x0D, 0x20, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x0B,
        },
        // i8x16 lane indexes are limited to 0..15.
        &.{ 0xFD, 0x15, 0x10, 0x0B },
        // v128.load/store cannot exceed their natural alignment of 2^4.
        &.{ 0xFD, 0x00, 0x05, 0x00, 0x0B },
        &.{ 0xFD, 0x0B, 0x05, 0x00, 0x0B },
        // Unknown memarg flag bits are invalid.
        &.{ 0xFD, 0x00, 0x80, 0x01, 0x00, 0x0B },
        // v128.load8_lane cannot exceed its natural alignment of 2^0.
        &.{ 0xFD, 0x54, 0x01, 0x00, 0x00, 0x0B },
    };
    for (cases) |code| try testing.expectError(error.IllegalOpcode, loadBody(code));
}

const wasm_types = [_]u8{ 0x01, 0x04, 0x01, 0x60, 0x00, 0x00 }; // func
const wasm_types_with_array = [_]u8{ 0x01, 0x07, 0x02, 0x60, 0x00, 0x00, 0x5E, 0x7F, 0x01 }; // func, (array (mut i32))

fn loadBody(body: []const u8) LoadError!void {
    return loadBodyIn(&wasm_types, body);
}

/// Loads a module that has one of everything a body can refer to, a second
/// memory with i64 addresses, and three functions `[] -> []`. Function 0 has
/// `body`; only function 1 is declared.
fn loadBodyIn(type_section: []const u8, body: []const u8) LoadError!void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var data: std.ArrayList(u8) = .empty;
    try data.appendSlice(arena.allocator(), &wasm_header);
    try data.appendSlice(arena.allocator(), type_section);
    try data.appendSlice(arena.allocator(), &.{
        0x03, 0x04, 0x03, 0x00, 0x00, 0x00, // functions
        0x04, 0x04, 0x01, 0x70, 0x00, 0x01, // table
        0x05, 0x05, 0x02, 0x00, 0x01, 0x04, 0x01, // memories
        0x0D, 0x03, 0x01, 0x00, 0x00, // tag
        0x06, 0x06, 0x01, 0x7F, 0x01, 0x41, 0x00, 0x0B, // global
        0x09, 0x05, 0x01, 0x03, 0x00, 0x01, 0x01, // element segment
        0x0C, 0x01, 0x01, // data count
        0x0A, // code
    });
    const size = body.len + 1;
    try data.appendSlice(arena.allocator(), &(twoByteLeb(size + 9) ++ .{0x03} ++ twoByteLeb(size) ++ .{0x00}));
    try data.appendSlice(arena.allocator(), body);
    try data.appendSlice(arena.allocator(), &.{ 0x02, 0x00, 0x0B, 0x02, 0x00, 0x0B });
    try data.appendSlice(arena.allocator(), &.{ 0x0B, 0x04, 0x01, 0x01, 0x01, 0x61 }); // data segment
    _ = try load(data.items, arena.allocator());
}

fn twoByteLeb(value: usize) [2]u8 {
    return .{ @intCast(value & 0x7F | 0x80), @intCast(value >> 7) };
}

const funcref_like = [_]u8{ 0xD2, 0x00 }; // ref.func 0 if read as an instruction

test "immediates are not read as references to functions" {
    const cases = [_][]const u8{
        // v128.const
        &([_]u8{ 0xFD, 0x0C } ++ @as([14]u8, @splat(1)) ++ funcref_like ++ .{ 0x1A, 0x0B }),
        // v128.load align=1 offset=82
        &([_]u8{ 0x41, 0x00, 0xFD, 0x00, 0x00 } ++ funcref_like ++ .{ 0x1A, 0x0B }),
        // i8x16.extract_lane_u 13, i32.const 82
        &([_]u8{ 0xFD, 0x0C } ++ @as([16]u8, @splat(1)) ++ .{ 0xFD, 0x16, 0x0D, 0x41 } ++ funcref_like ++ .{ 0x1A, 0x1A, 0x0B }),
        // i32.load in the second memory, at an offset beyond 32 bits
        &([_]u8{ 0x42, 0x00, 0x28, 0x42, 0x01, 0xD2, 0x80, 0x80, 0x80, 0x10, 0x1A, 0x0B }),
        // select (result (ref null 0))
        &.{ 0xD0, 0x00, 0xD0, 0x00, 0x41, 0x00, 0x1C, 0x01, 0x63, 0x00, 0x1A, 0x0B },
        // ref.func 1 is declared
        &.{ 0xD2, 0x01, 0x1A, 0x0B },
    };
    for (cases) |body| try loadBody(body);
    // array.len of an array.new_default, i32.const 82
    try loadBodyIn(&wasm_types_with_array, &([_]u8{ 0x41, 0x00, 0xFB, 0x07, 0x01, 0xFB, 0x0F, 0x41 } ++ funcref_like ++ .{ 0x1A, 0x1A, 0x0B }));
}

test "an undeclared function is found behind any immediate" {
    const tail = funcref_like ++ .{ 0x1A, 0x1A, 0x0B };
    const cases = [_][]const u8{
        &([_]u8{0x01} ++ funcref_like ++ .{ 0x1A, 0x0B }),
        // The last byte of the constant, or the lane, has the value of `br`.
        &([_]u8{ 0xFD, 0x0C } ++ @as([16]u8, @splat(0x0C)) ++ tail),
        &([_]u8{ 0xFD, 0x0C } ++ @as([16]u8, @splat(1)) ++ .{ 0xFD, 0x16, 0x0C } ++ tail),
        // ref.i31 has the sub-opcode 0x1C, which is `select t*`.
        &([_]u8{ 0x41, 0x00, 0xFB, 0x1C } ++ tail),
    };
    for (cases) |body| try testing.expectError(error.UndeclaredFuncRef, loadBody(body));
}

test "a body ends with the end of the function" {
    const cases = [_][]const u8{
        &.{ 0x41, 0x0B }, // i32.const 11
        &.{ 0x0B, 0x01, 0x0B },
    };
    for (cases) |body| try testing.expectError(error.UnexpectedEnd, loadBody(body));
}

test "indices out of range rejected" {
    const cases = [_]struct { LoadError, []const u8 }{
        .{ error.UnknownMemory, &.{ 0x41, 0x00, 0x28, 0x42, 0x02, 0x00, 0x1A, 0x0B } },
        .{ error.UnknownMemory, &.{ 0x42, 0x00, 0xFD, 0x00, 0x40, 0x02, 0x00, 0x1A, 0x0B } },
        .{ error.UnknownMemory, &.{ 0x00, 0xFC, 0x08, 0x00, 0x02, 0x0B } }, // memory.init
        .{ error.UnknownMemory, &.{ 0x00, 0xFC, 0x0A, 0x02, 0x00, 0x0B } }, // memory.copy
        .{ error.UnknownMemory, &.{ 0x00, 0xFC, 0x0B, 0x02, 0x0B } }, // memory.fill
        .{ error.UnknownDataSegment, &.{ 0x00, 0xFC, 0x08, 0x01, 0x00, 0x0B } }, // memory.init
        .{ error.UnknownDataSegment, &.{ 0xFC, 0x09, 0x01, 0x0B } }, // data.drop
        .{ error.UnknownElemSegment, &.{ 0x00, 0xFC, 0x0C, 0x01, 0x00, 0x0B } }, // table.init
        .{ error.UnknownElemSegment, &.{ 0xFC, 0x0D, 0x01, 0x0B } }, // elem.drop
        .{ error.UnknownTag, &.{ 0x08, 0x01, 0x0B } }, // throw
        .{ error.InvalidTypeIndex, &.{ 0x00, 0x14, 0x03, 0x0B } }, // call_ref
        .{ error.InvalidTypeIndex, &.{ 0xD0, 0x03, 0x1A, 0x0B } }, // ref.null
        .{ error.InvalidTypeIndex, &.{ 0xFB, 0x01, 0x03, 0x1A, 0x0B } }, // struct.new_default
        .{ error.Overflow, &.{ 0x41, 0x00, 0x28, 0x02, 0x80, 0x80, 0x80, 0x80, 0x10, 0x1A, 0x0B } }, // offset of a 32-bit memory
    };
    for (cases) |case| try testing.expectError(case[0], loadBody(case[1]));
}

test "values that unreachable code leaves are the last of a block's results" {
    const block_type = [_]u8{ 0x01, 0x06, 0x01, 0x60, 0x00, 0x02, 0x7F, 0x7C }; // [] -> [i32 f64]
    const drop_both = [_]u8{ 0x1A, 0x1A };
    const f64_const = [_]u8{0x44} ++ @as([8]u8, @splat(0));
    // The functions have the type of the block, so they end in `unreachable`.
    try loadBlocks(&block_type, &([_]u8{ 0x02, 0x00, 0x00 } ++ f64_const ++ .{0x0B} ++ drop_both ++ .{ 0x00, 0x0B }));
    try testing.expectError(error.TypeMismatch, loadBlocks(&block_type, &([_]u8{ 0x02, 0x00, 0x00, 0x41, 0x00, 0x0B } ++ drop_both ++ .{ 0x00, 0x0B })));
}

test "a select without operands leaves one value of any type" {
    try loadBody(&.{ 0x00, 0x1B, 0x9A, 0x1A, 0x0B }); // f64.neg, drop
    try loadBody(&.{ 0x00, 0x1B, 0x1B, 0x45, 0x1A, 0x0B }); // select, i32.eqz, drop
    const cases = [_][]const u8{
        &.{ 0x00, 0x1B, 0x0B },
        &.{ 0x00, 0x1B, 0x41, 0x01, 0x0B }, // i32.const 1
        &.{ 0x00, 0x41, 0x00, 0x41, 0x00, 0x1B, 0x0B },
    };
    for (cases) |body| try testing.expectError(error.TypeMismatch, loadBody(body));
}

fn loadBlocks(type_section: []const u8, body: []const u8) LoadError!void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const size: u8 = @intCast(body.len + 1);
    const data = try std.mem.concat(arena.allocator(), u8, &.{
        &wasm_header, type_section, &.{ 0x03, 0x02, 0x01, 0x00, 0x0A, size + 2, 0x01, size, 0x00 }, body,
    });
    _ = try load(data, arena.allocator());
}

test "the labels of a large br_table" {
    const zeros: [300]u8 = @splat(0);
    const head = [_]u8{ 0x41, 0x00, 0x0E } ++ twoByteLeb(zeros.len);
    try loadBody(&(head ++ zeros ++ .{ 0x00, 0x0B }));
    try testing.expectError(error.TypeMismatch, loadBody(&(head ++ zeros ++ .{ 0x01, 0x0B })));
    // The default branch leaves a block with a result.
    try testing.expectError(error.TypeMismatch, loadBody(&([_]u8{ 0x02, 0x7F } ++ head ++ @as([300]u8, @splat(1)) ++ .{ 0x00, 0x0B, 0x1A, 0x0B })));
}

test "undeclared functions are found in a large module" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const count = 8200;
    var data: std.ArrayList(u8) = .empty;
    try data.appendSlice(arena.allocator(), &(wasm_header ++ [_]u8{ 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03 }));
    try data.appendSlice(arena.allocator(), &(twoByteLeb(count + 2) ++ twoByteLeb(count)));
    try data.appendNTimes(arena.allocator(), 0x00, count);
    const last = [_]u8{ 0x06, 0x00, 0xD2 } ++ twoByteLeb(count - 2) ++ [_]u8{ 0x1A, 0x0B }; // ref.func, drop
    const size = 2 + 3 * (count - 1) + last.len;
    try data.appendSlice(arena.allocator(), &.{ 0x0A, @intCast(size & 0x7F | 0x80), @intCast(size >> 7 & 0x7F | 0x80), size >> 14 });
    try data.appendSlice(arena.allocator(), &twoByteLeb(count));
    for (1..count) |_| try data.appendSlice(arena.allocator(), &.{ 0x02, 0x00, 0x0B });
    try data.appendSlice(arena.allocator(), &last);
    try testing.expectError(error.UndeclaredFuncRef, load(data.items, arena.allocator()));
}

test "locals are declared inside of their function" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const head = wasm_header ++ [_]u8{ 0x01, 0x04, 0x01, 0x60, 0x00, 0x00 };
    const one_function = head ++ [_]u8{ 0x03, 0x02, 0x01, 0x00, 0x0A, 0x06, 0x01, 0x01, 0x01, 0x00, 0x7F, 0x0B };
    try testing.expectError(error.UnexpectedEnd, load(&one_function, arena.allocator()));
    const two_functions = head ++ [_]u8{
        0x03, 0x03, 0x02, 0x00, 0x00, // functions
        0x0A, 0x09, 0x02, 0x03, 0x01, 0x01, 0x0B, 0x03, 0x01, 0x7F, 0x0B, // code
    };
    try testing.expectError(error.InvalidValType, load(&two_functions, arena.allocator()));
}

test "a section ends where its size says" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const data = wasm_header ++ [_]u8{ 0x01, 0x02, 0x01, 0x60, 0x00, 0x00 };
    try testing.expectError(error.UnexpectedEnd, load(&data, arena.allocator()));
    const custom = wasm_header ++ [_]u8{ 0x00, 0x02, 0x04, 'a', 0x00, 0x02, 0x01, 'b' };
    try testing.expectError(error.UnexpectedEnd, load(&custom, arena.allocator()));
}

test "the number of entries fits the size of the file" {
    var buffer: [4096]u8 = undefined;
    const many = [_]u8{ 0xFF, 0xFF, 0xFF, 0xFF, 0x0F };
    inline for (.{ 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 13 }) |section| {
        var fixed: std.heap.FixedBufferAllocator = .init(&buffer);
        const data = wasm_header ++ [_]u8{ section, many.len } ++ many;
        try testing.expectError(error.UnexpectedEnd, load(&data, fixed.allocator()));
    }
    const types_with_counts = [_][]const u8{
        &([_]u8{ 0x01, 0x07, 0x01, 0x4E } ++ many), // rec
        &([_]u8{ 0x01, 0x07, 0x01, 0x5F } ++ many), // fields
        &([_]u8{ 0x01, 0x07, 0x01, 0x60 } ++ many), // parameters
        &([_]u8{ 0x01, 0x08, 0x01, 0x60, 0x00 } ++ many), // results
        &([_]u8{ 0x09, 0x08, 0x01, 0x01, 0x00 } ++ many), // functions of an element segment
        &([_]u8{ 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03, 0x02, 0x01, 0x00, 0x0A, 0x07, 0x01, 0x05 } ++ many), // locals
    };
    for (types_with_counts) |sections| {
        var fixed: std.heap.FixedBufferAllocator = .init(&buffer);
        const data = try std.mem.concat(fixed.allocator(), u8, &.{ &wasm_header, sections });
        try testing.expectError(error.UnexpectedEnd, load(data, fixed.allocator()));
    }
}

test "a supertype comes before its subtypes" {
    const cases = [_]struct { LoadError, []const u8 }{
        .{ error.InvalidTypeIndex, &.{ 0x02, 0x50, 0x01, 0x00, 0x60, 0x00, 0x00, 0x60, 0x00, 0x00 } },
        .{ error.InvalidTypeIndex, &.{ 0x01, 0x4E, 0x02, 0x50, 0x01, 0x01, 0x60, 0x00, 0x00, 0x50, 0x01, 0x00, 0x60, 0x00, 0x00 } },
        .{ error.InvalidTypeIndex, &.{ 0x01, 0x50, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x60, 0x00, 0x00 } },
        .{ error.InvalidFuncType, &.{ 0x03, 0x60, 0x00, 0x00, 0x60, 0x00, 0x00, 0x50, 0x02, 0x00, 0x01, 0x60, 0x00, 0x00 } }, // two of them
        .{ error.InvalidFuncType, &.{ 0x01, 0x50, 0x00, 0x7F } },
        .{ error.InvalidValType, &.{ 0x02, 0x60, 0x01, 0x63, 0x01, 0x00, 0x60, 0x00, 0x00 } }, // parameter of a later type
    };
    for (cases) |case| try testing.expectError(case[0], loadTypes(case[1]));
    try loadTypes(&.{ 0x01, 0x4E, 0x02, 0x50, 0x00, 0x60, 0x01, 0x63, 0x01, 0x00, 0x50, 0x01, 0x00, 0x60, 0x01, 0x63, 0x01, 0x00 });

    // Types 1 to 64, each a subtype of the one before: the last chain is too long.
    var chain: std.ArrayList(u8) = .empty;
    defer chain.deinit(testing.allocator);
    try chain.appendSlice(testing.allocator, &.{ 64, 0x50, 0x00, 0x60, 0x00, 0x00 });
    for (0..63) |i| try chain.appendSlice(testing.allocator, &.{ 0x50, 0x01, @intCast(i), 0x60, 0x00, 0x00 });
    try loadTypes(chain.items);
    chain.items[0] = 65;
    try chain.appendSlice(testing.allocator, &.{ 0x50, 0x01, 63, 0x60, 0x00, 0x00 });
    try testing.expectError(error.InvalidFuncType, loadTypes(chain.items));
}

fn loadTypes(section: []const u8) LoadError!void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const data = try std.mem.concat(arena.allocator(), u8, &.{ &wasm_header, &.{0x01}, &twoByteLeb(section.len), section });
    _ = try load(data, arena.allocator());
}

test "types that do not exist are refused" {
    for ([_]u8{ 0x40, 0x62, 0x66, 0x67, 0x75, 0x76, 0x77, 0x78 }) |byte| {
        try testing.expectError(error.InvalidValType, loadTypes(&.{ 0x01, 0x60, 0x01, byte, 0x00 }));
        if (byte != 0x77 and byte != 0x78) try testing.expectError(error.InvalidValType, loadTypes(&.{ 0x01, 0x5E, byte, 0x00 }));
        try testing.expectError(error.InvalidValType, loadBody(&.{ 0xD0, byte, 0x1A, 0x0B })); // ref.null
        try testing.expectError(error.InvalidValType, loadBody(&.{ 0x00, 0x02, 0x63, byte, 0x00, 0x0B, 0x0B })); // block (result (ref null ..))
    }
    const cases = [_]struct { LoadError, []const u8 }{
        .{ error.InvalidValType, &.{ 0xD0, 0xF0, 0x7F, 0x1A, 0x0B } }, // -16 in two bytes
        .{ error.InvalidValType, &.{ 0xD0, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x1A, 0x0B } },
        .{ error.InvalidTypeIndex, &.{ 0x00, 0xFB, 0x14, 0x07, 0x1A, 0x0B } }, // ref.test (ref 7)
        .{ error.InvalidTypeIndex, &.{ 0x00, 0xFB, 0x17, 0x07, 0x1A, 0x0B } }, // ref.cast (ref null 7)
        .{ error.InvalidValType, &.{ 0x00, 0xFB, 0x16, 0x40, 0x1A, 0x0B } },
        .{ error.IllegalOpcode, &.{ 0x00, 0xFB, 0x18, 0x04, 0x00, 0x6E, 0x6E, 0x1A, 0x0B } }, // br_on_cast with an unknown flag
    };
    for (cases) |case| try testing.expectError(case[0], loadBody(case[1]));
    try loadBody(&.{ 0x00, 0xFB, 0x14, 0x6B, 0x1A, 0x0B }); // ref.test (ref struct)
}

test "tables and element segments of every reference type" {
    for (0x69..0x75) |byte| {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        const data = wasm_header ++ [_]u8{
            0x04, 0x04, 0x01, @intCast(byte), 0x00, 0x01, // table
            0x09, 0x04, 0x01, 0x05, @intCast(byte), 0x00, // passive element segment
        };
        _ = try load(&data, arena.allocator());
        try testing.expectError(error.InvalidValType, load(&(wasm_header ++ [_]u8{ 0x04, 0x04, 0x01, 0x7F, 0x00, 0x01 }), arena.allocator()));
    }
}

test "tags are declared with a type and in range" {
    const type_section = [_]u8{ 0x01, 0x09, 0x02, 0x60, 0x01, 0x7F, 0x00, 0x60, 0x00, 0x01, 0x7F }; // [i32] -> [], [] -> [i32]
    const cases = [_]struct { ?LoadError, []const u8 }{
        .{ null, &.{ 0x0D, 0x03, 0x01, 0x00, 0x00, 0x07, 0x05, 0x01, 0x01, 't', 0x04, 0x00 } },
        .{ error.InvalidTypeIndex, &.{ 0x0D, 0x03, 0x01, 0x00, 0x02 } },
        .{ error.TypeMismatch, &.{ 0x0D, 0x03, 0x01, 0x00, 0x01 } },
        .{ error.UnknownTag, &.{ 0x0D, 0x03, 0x01, 0x01, 0x00 } }, // attribute
        .{ error.InvalidTypeIndex, &.{ 0x02, 0x08, 0x01, 0x01, 'm', 0x01, 't', 0x04, 0x00, 0x02 } }, // import
        .{ error.UnknownTag, &.{ 0x0D, 0x03, 0x01, 0x00, 0x00, 0x07, 0x05, 0x01, 0x01, 't', 0x04, 0x01 } }, // export
        .{ error.UnknownTag, &.{ 0x07, 0x09, 0x01, 0x01, 't', 0x04, 0xFF, 0xFF, 0xFF, 0xFF, 0x07 } }, // export
        .{ error.InvalidSectionOrder, &.{ 0x0D, 0x01, 0x00, 0x0D, 0x01, 0x00 } }, // twice
        .{ error.InvalidSectionOrder, &.{ 0x07, 0x01, 0x00, 0x0D, 0x01, 0x00 } }, // behind the exports
        .{ error.InvalidSectionOrder, &.{ 0x0C, 0x01, 0x00, 0x0C, 0x01, 0x00 } }, // data count
        .{ error.InvalidSectionOrder, &.{ 0x0B, 0x01, 0x00, 0x0C, 0x01, 0x00 } },
    };
    var buffer: [8192]u8 = undefined;
    for (cases) |case| {
        var fixed: std.heap.FixedBufferAllocator = .init(&buffer);
        const data = try std.mem.concat(fixed.allocator(), u8, &.{ &wasm_header, &type_section, case[1] });
        if (case[0]) |expected| {
            try testing.expectError(expected, load(data, fixed.allocator()));
        } else _ = try load(data, fixed.allocator());
    }
}

/// Loads a module with one function of type 0. `body` begins with its locals.
fn loadFunction(type_section: []const u8, body: []const u8) LoadError!void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const size = [_]u8{ @intCast(body.len & 0x7F | 0x80), @intCast(body.len >> 7 & 0x7F | 0x80), @intCast(body.len >> 14) };
    const section_size = [_]u8{ @intCast((body.len + 4) & 0x7F | 0x80), @intCast((body.len + 4) >> 7 & 0x7F | 0x80), @intCast((body.len + 4) >> 14) };
    const data = try std.mem.concat(arena.allocator(), u8, &.{
        &wasm_header, type_section, &.{ 0x03, 0x02, 0x01, 0x00, 0x0A }, &section_size, &.{0x01}, &size, body,
    });
    _ = try load(data, arena.allocator());
}

test "instructions need their operands" {
    try testing.expectError(error.TypeMismatch, loadBody(&.{ 0x1A, 0x0B })); // drop
    try testing.expectError(error.TypeMismatch, loadBody(&.{ 0x41, 0x00, 0x02, 0x40, 0x1A, 0x0B, 0x1A, 0x0B }));
    try testing.expectError(error.TypeMismatch, loadBody(&.{ 0xD1, 0x1A, 0x0B })); // ref.is_null
    try loadBody(&.{ 0x00, 0x1A, 0x0B });
    try testing.expectError(error.TypeMismatch, loadBody(&.{ 0x0A, 0x0B })); // throw_ref
    try testing.expectError(error.TypeMismatch, loadBody(&.{ 0xD0, 0x70, 0x0A, 0x0B })); // throw_ref of a function
    try loadBody(&.{ 0xD0, 0x69, 0x0A, 0x0B });
}

test "an exception needs the values of its tag" {
    const type_and_tag = [_]u8{ 0x01, 0x08, 0x02, 0x60, 0x00, 0x00, 0x60, 0x01, 0x7F, 0x00 };
    const tag_section = [_]u8{ 0x03, 0x02, 0x01, 0x00, 0x0D, 0x03, 0x01, 0x00, 0x01 };
    const cases = [_]struct { ?LoadError, []const u8 }{
        .{ null, &.{ 0x41, 0x00, 0x08, 0x00, 0x0B } },
        .{ error.TypeMismatch, &.{ 0x08, 0x00, 0x0B } },
        .{ error.TypeMismatch, &.{ 0x42, 0x00, 0x08, 0x00, 0x0B } },
        .{ null, &.{ 0x02, 0x7F, 0x1F, 0x40, 0x01, 0x00, 0x00, 0x00, 0x0B, 0x41, 0x00, 0x0B, 0x1A, 0x0B } }, // try_table (catch 0 0)
        .{ error.UnknownTag, &.{ 0x1F, 0x40, 0x01, 0x00, 0x01, 0x00, 0x0B, 0x0B } },
        .{ error.TypeMismatch, &.{ 0x1F, 0x40, 0x01, 0x02, 0x01, 0x0B, 0x0B } }, // catch_all, label out of range
    };
    for (cases) |case| {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        const size: u8 = @intCast(case[1].len + 1);
        const data = try std.mem.concat(arena.allocator(), u8, &.{ &wasm_header, &type_and_tag, &tag_section, &.{ 0x0A, size + 2, 0x01, size, 0x00 }, case[1] });
        if (case[0]) |expected| {
            try testing.expectError(expected, load(data, arena.allocator()));
        } else _ = try load(data, arena.allocator());
    }
}

test "functions with many locals, blocks and operands" {
    const allocator = testing.allocator;
    const Case = struct { before: []const u8, repeated: []const u8, count: usize, after: []const u8 };
    const cases = [_]Case{
        // 2,000 locals of two types; the last one is an i64
        .{ .before = &.{ 0x02, 0xCF, 0x0F, 0x7F, 0x01, 0x7E }, .repeated = &.{0x01}, .count = 1, .after = &.{ 0x20, 0xCF, 0x0F } },
        .{ .before = &.{0x00}, .repeated = &.{ 0x02, 0x40 }, .count = 1000, .after = &.{ 0x42, 0x00 } },
        .{ .before = &.{0x00}, .repeated = &.{ 0x42, 0x00 }, .count = 10_000, .after = &.{} },
    };
    for (cases) |case| {
        for ([_]u8{ 0x50, 0x45 }) |op| { // i64.eqz, i32.eqz
            var body: std.ArrayList(u8) = .empty;
            defer body.deinit(allocator);
            try body.appendSlice(allocator, case.before);
            for (0..case.count) |_| try body.appendSlice(allocator, case.repeated);
            try body.appendSlice(allocator, case.after);
            try body.appendSlice(allocator, &.{ op, 0x1A, 0x00 });
            if (case.repeated[0] == 0x02) try body.appendNTimes(allocator, 0x0B, case.count);
            try body.append(allocator, 0x0B);
            const result = loadFunction(&wasm_types, body.items);
            if (op == 0x50) try result else try testing.expectError(error.TypeMismatch, result);
        }
    }
}

test "functions with about 1,024 operands" {
    for (1020..1028) |count| {
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(testing.allocator);
        try body.append(testing.allocator, 0x00);
        for (0..count) |_| try body.appendSlice(testing.allocator, &.{ 0x41, 0x00 });
        // block, unreachable, ref.as_non_null, drop, end
        try body.appendSlice(testing.allocator, &.{ 0x02, 0x40, 0x00, 0xD4, 0x1A, 0x0B });
        // block (result funcref), unreachable, br_on_non_null 0, unreachable, end, drop
        try body.appendSlice(testing.allocator, &.{ 0x02, 0x70, 0x00, 0xD6, 0x00, 0x00, 0x0B, 0x1A });
        try body.appendNTimes(testing.allocator, 0x1A, count);
        try body.append(testing.allocator, 0x0B);
        try loadFunction(&wasm_types, body.items);
    }
}

test "limits of functions and types" {
    try loadFunction(&wasm_types_with_array, &.{ 0x00, 0x00, 0xFB, 0x08, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x1A, 0x0B });
    try loadFunction(&wasm_types, &.{ 0x01, 0xD0, 0x86, 0x03, 0x7F, 0x0B }); // 50,000 locals
    try testing.expectError(error.TooManyLocals, loadFunction(&wasm_types, &.{ 0x01, 0xD1, 0x86, 0x03, 0x7F, 0x0B }));
    const many: [1001]u8 = @splat(0x7F);
    try testing.expectError(error.InvalidFuncType, loadTypes(&([_]u8{ 0x01, 0x60, 0xE9, 0x07 } ++ many ++ .{0x00})));
    try testing.expectError(error.InvalidFuncType, loadTypes(&([_]u8{ 0x01, 0x60, 0x00, 0xE9, 0x07 } ++ many)));
    try loadTypes(&([_]u8{ 0x01, 0x60, 0xE8, 0x07 } ++ many[0..1000].* ++ .{ 0xE8, 0x07 } ++ many[0..1000].*));
}

test "an if has one else" {
    try testing.expectError(error.TypeMismatch, loadBody(&.{ 0x41, 0x00, 0x04, 0x40, 0x05, 0x05, 0x0B, 0x0B }));
}

test "a local without a default has no value outside of the block that sets it" {
    // One local of type (ref 0); ref.func is not declared, so the value comes from ref.as_non_null.
    const local = [_]u8{ 0x01, 0x01, 0x64, 0x00 };
    const set = [_]u8{ 0xD0, 0x00, 0xD4, 0x21, 0x00 };
    const use = [_]u8{ 0x20, 0x00, 0x1A };
    try loadFunction(&wasm_types, &(local ++ set ++ use ++ .{0x0B}));
    const cases = [_][]const u8{
        &(local ++ use ++ .{0x0B}),
        &(local ++ [_]u8{ 0x02, 0x40 } ++ set ++ .{0x0B} ++ use ++ .{0x0B}),
        &(local ++ [_]u8{ 0x41, 0x00, 0x04, 0x40 } ++ set ++ .{0x05} ++ use ++ .{ 0x0B, 0x0B }),
    };
    for (cases) |body| try testing.expectError(error.TypeMismatch, loadFunction(&wasm_types, body));
}

test "GC instructions name a type of the right kind" {
    const cases = [_]struct { LoadError, []const u8 }{
        .{ error.InvalidTypeIndex, &.{ 0xFB, 0x01, 0x00 } }, // struct.new_default of a function type
        .{ error.InvalidTypeIndex, &.{ 0xFB, 0x01, 0x01 } }, // of an array type
        .{ error.InvalidTypeIndex, &.{ 0xFB, 0x02, 0x02, 0x01 } }, // struct.get of field 1 of 1
        .{ error.TypeMismatch, &.{ 0xFB, 0x05, 0x02, 0x00 } }, // struct.set of an immutable field
        .{ error.InvalidTypeIndex, &.{ 0xFB, 0x06, 0x02 } }, // array.new of a struct type
        .{ error.DataCountRequired, &.{ 0xFB, 0x09, 0x01, 0x00 } }, // array.new_data
        .{ error.ImmutableArray, &.{ 0xFB, 0x10, 0x01 } }, // array.fill
        .{ error.ImmutableArray, &.{ 0xFB, 0x11, 0x01, 0x01 } }, // array.copy
    };
    // func, (array i32), (struct (field i32))
    const type_section = [_]u8{ 0x01, 0x0B, 0x03, 0x60, 0x00, 0x00, 0x5E, 0x7F, 0x00, 0x5F, 0x01, 0x7F, 0x00 };
    for (cases) |case| {
        const body = try std.mem.concat(testing.allocator, u8, &.{ &.{ 0x00, 0x00 }, case[1], &.{ 0x00, 0x0B } });
        defer testing.allocator.free(body);
        try testing.expectError(case[0], loadFunction(&type_section, body));
    }
    try testing.expectError(error.InvalidTypeIndex, loadFunction(&type_section, &.{ 0x00, 0x02, 0x01, 0x0B, 0x0B })); // block (type 1)
}

test "constant expressions have the type that is needed" {
    // func, (struct (field i32) (field (ref null func))), (array i64); one global of type i32 is imported
    const head = [_]u8{ 0x01, 0x0D, 0x03, 0x60, 0x00, 0x00, 0x5F, 0x02, 0x7F, 0x00, 0x70, 0x00, 0x5E, 0x7E, 0x00 } ++
        [_]u8{ 0x02, 0x08, 0x01, 0x01, 'm', 0x01, 'g', 0x03, 0x7F, 0x00 };
    const Case = struct { ?LoadError, u8, []const u8 };
    const cases = [_]Case{
        .{ null, 0x7F, &.{ 0x23, 0x00, 0x41, 0x02, 0x6C } }, // global.get 0, i32.const 2, i32.mul
        .{ error.TypeMismatch, 0x7E, &.{ 0x23, 0x00, 0x41, 0x02, 0x6C } },
        .{ error.TypeMismatch, 0x7F, &.{ 0x42, 0x01, 0x42, 0x02, 0x6A } }, // i32.add of two i64
        .{ error.TypeMismatch, 0x7F, &.{ 0x41, 0x01, 0x6A } },
        .{ error.TypeMismatch, 0x7F, &.{ 0x41, 0x01, 0x41, 0x01 } },
        .{ error.UnknownGlobal, 0x7F, &.{ 0x23, 0x01, 0x41, 0x02, 0x6C } },
        .{ null, 0x6B, &.{ 0x41, 0x01, 0xD0, 0x70, 0xFB, 0x00, 0x01 } }, // struct.new 1
        .{ error.TypeMismatch, 0x6B, &.{ 0xD0, 0x70, 0x41, 0x01, 0xFB, 0x00, 0x01 } },
        .{ error.TypeMismatch, 0x6B, &.{ 0xD0, 0x70, 0xFB, 0x00, 0x01 } },
        .{ null, 0x6A, &.{ 0x42, 0x01, 0x42, 0x01, 0xFB, 0x08, 0x02, 0x02 } }, // array.new_fixed 2 2
        .{ error.TypeMismatch, 0x6A, &.{ 0x42, 0x01, 0xFB, 0x08, 0x02, 0x02 } },
        .{ error.TypeMismatch, 0x6A, &.{ 0x41, 0x01, 0xFB, 0x08, 0x02, 0x01 } },
        .{ error.TypeMismatch, 0x7F, &.{ 0x42, 0x01, 0xFB, 0x08, 0x02, 0x01 } },
        .{ error.InvalidInitExpr, 0x6A, &.{ 0x41, 0x00, 0x41, 0x00, 0xFB, 0x09, 0x02, 0x00 } }, // array.new_data
        .{ null, 0x6B, &.{ 0xFB, 0x01, 0x01 } }, // struct.new_default 1
        .{ error.InvalidTypeIndex, 0x6B, &.{ 0xFB, 0x01, 0x0B } }, // struct.new_default 11, which is the value of `end`
        .{ error.InvalidTypeIndex, 0x6B, &.{ 0xFB, 0x01, 0x02 } },
        .{ error.TypeMismatch, 0x7F, &.{ 0xFB, 0x01, 0x01 } },
        .{ error.TypeMismatch, 0x7B, &.{ 0x41, 0x01 } },
        .{ error.TypeMismatch, 0x6F, &.{ 0xD0, 0x70 } },
    };
    for (cases) |case| {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        const len: u8 = @intCast(case[2].len);
        const global = try std.mem.concat(arena.allocator(), u8, &.{
            &wasm_header, &head, &.{ 0x06, len + 4, 0x01, case[1], 0x00 }, case[2], &.{0x0B},
        });
        const table = try std.mem.concat(arena.allocator(), u8, &.{
            &wasm_header, &head, &.{ 0x04, len + 7, 0x01, 0x40, 0x00, case[1], 0x00, 0x01 }, case[2], &.{0x0B},
        });
        const element = try std.mem.concat(arena.allocator(), u8, &.{
            &wasm_header, &head, &.{ 0x09, len + 5, 0x01, 0x05, case[1], 0x01 }, case[2], &.{0x0B},
        });
        for ([_][]const u8{ global, table, element }, 0..) |data, i| {
            const is_ref = case[1] < 0x71;
            if (i > 0 and !is_ref) continue;
            if (i == 2 and case[2][0] == 0xD0 and case[2].len == 2) continue;
            if (case[0]) |expected| {
                try testing.expectError(expected, load(data, arena.allocator()));
            } else _ = try load(data, arena.allocator());
        }
    }
}

test "offsets of segments have the type of an address" {
    const head = [_]u8{ 0x04, 0x04, 0x01, 0x70, 0x04, 0x01, 0x05, 0x03, 0x01, 0x04, 0x01 }; // table and memory with 64-bit addresses
    const add64 = [_]u8{ 0x42, 0x00, 0x42, 0x00, 0x7C, 0x0B };
    const add32 = [_]u8{ 0x41, 0x00, 0x41, 0x00, 0x6A, 0x0B };
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    _ = try load(&(wasm_header ++ head ++ [_]u8{ 0x0B, 0x09, 0x01, 0x00 } ++ add64 ++ .{0x00}), arena.allocator());
    _ = try load(&(wasm_header ++ head ++ [_]u8{ 0x09, 0x09, 0x01, 0x00 } ++ add64 ++ .{0x00}), arena.allocator());
    try testing.expectError(error.TypeMismatch, load(&(wasm_header ++ head ++ [_]u8{ 0x0B, 0x09, 0x01, 0x00 } ++ add32 ++ .{0x00}), arena.allocator()));
    try testing.expectError(error.TypeMismatch, load(&(wasm_header ++ head ++ [_]u8{ 0x09, 0x09, 0x01, 0x00 } ++ add32 ++ .{0x00}), arena.allocator()));
}

test "two exports of one name" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const head = wasm_header ++ [_]u8{ 0x05, 0x03, 0x01, 0x00, 0x01, 0x07, 0x0A, 0x02, 0x01, 'm', 0x02, 0x00 };
    _ = try load(&(head ++ [_]u8{ 0x02, 'm', 'm', 0x02, 0x00 }), arena.allocator());
    const same = wasm_header ++ [_]u8{ 0x05, 0x03, 0x01, 0x00, 0x01, 0x07, 0x09, 0x02, 0x01, 'm', 0x02, 0x00, 0x01, 'm', 0x02, 0x00 };
    try testing.expectError(error.DuplicateExportName, load(&same, arena.allocator()));
}

test "numbers are checked in modules with struct types" {
    // func, (struct (field i32) (field funcref)), (array (mut i64)), [] -> [i32]
    const type_section = [_]u8{ 0x01, 0x11, 0x04, 0x60, 0x00, 0x00, 0x5F, 0x02, 0x7F, 0x00, 0x70, 0x00, 0x5E, 0x7E, 0x01, 0x60, 0x00, 0x01, 0x7F };
    const accepted = [_][]const u8{
        // struct.new 1, ref.cast (ref 1), struct.get 1 0, drop
        &.{ 0x00, 0x41, 0x00, 0xD0, 0x70, 0xFB, 0x00, 0x01, 0xFB, 0x16, 0x01, 0xFB, 0x02, 0x01, 0x00, 0x45, 0x1A, 0x0B },
        // array.new 2, i32.const 0, i64.const 0, array.set 2
        &.{ 0x00, 0x42, 0x00, 0x41, 0x01, 0xFB, 0x06, 0x02, 0x41, 0x00, 0x42, 0x00, 0xFB, 0x0E, 0x02, 0x0B },
    };
    for (accepted) |body| try loadFunction(&type_section, body);
    const refused = [_][]const u8{
        &.{ 0x00, 0x42, 0x00, 0x45, 0x1A, 0x0B }, // i32.eqz of an i64
        &.{ 0x00, 0x1A, 0x0B }, // drop of nothing
        &.{ 0x00, 0x41, 0x00, 0x0B }, // a value too much
        &.{ 0x00, 0x0C, 0x05, 0x0B }, // br 5
        &.{ 0x00, 0xD0, 0x70, 0xD5, 0x05, 0x1A, 0x0B }, // br_on_null 5
        &.{ 0x00, 0x02, 0x03, 0x42, 0x00, 0x0B, 0x1A, 0x0B }, // an i64 for a block of type 3
        &.{ 0x00, 0x41, 0x00, 0xD1, 0x1A, 0x0B }, // ref.is_null of an i32
        &.{ 0x00, 0x41, 0x00, 0xD0, 0x70, 0xFB, 0x02, 0x01, 0x00, 0x1A, 0x0B }, // struct.get, a value stays below
        &.{ 0x00, 0xD0, 0x70, 0x41, 0x00, 0xFB, 0x00, 0x01, 0x1A, 0x0B }, // struct.new with its fields exchanged
        &.{ 0x00, 0x41, 0x00, 0xFB, 0x02, 0x01, 0x00, 0x1A, 0x0B }, // struct.get of an i32
        &.{ 0x00, 0x41, 0x00, 0x41, 0x01, 0xFB, 0x06, 0x02, 0x1A, 0x0B }, // array.new of an i32
        &.{ 0x00, 0xD0, 0x02, 0x42, 0x00, 0xFB, 0x0B, 0x02, 0x1A, 0x0B }, // array.get with an i64 as index
    };
    for (refused) |body| try testing.expectError(error.TypeMismatch, loadFunction(&type_section, body));
}

test "a function has at most 2^20 operands at one time" {
    // type 0 has no results, type 1 has 1,000
    const type_section = [_]u8{ 0x01, 0xF0, 0x07, 0x02, 0x60, 0x00, 0x00, 0x60, 0x00, 0xE8, 0x07 } ++ @as([1000]u8, @splat(0x7F));
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(testing.allocator);
    try body.append(testing.allocator, 0x00);
    for (0..1048) |_| try body.appendSlice(testing.allocator, &.{ 0x02, 0x01, 0x00, 0x0B }); // a block of type 1
    for (0..576) |_| try body.appendSlice(testing.allocator, &.{ 0x41, 0x00 });
    const end = [_]u8{ 0x00, 0x0B };
    try body.appendSlice(testing.allocator, &end);
    try loadFunction(&type_section, body.items);
    // One more, on the side where the list has grown by whole blocks.
    try body.insertSlice(testing.allocator, 1, &.{ 0x41, 0x00 });
    try testing.expectError(error.TooManyOperands, loadFunction(&type_section, body.items));
}

test "only a table of the module itself has an initializer" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const table = [_]u8{ 0x40, 0x00, 0x70, 0x00, 0x00, 0xD0, 0x70, 0x0B };
    _ = try load(&(wasm_header ++ [_]u8{ 0x04, 0x09, 0x01 } ++ table), arena.allocator());
    const imported = wasm_header ++ [_]u8{ 0x02, 0x0C, 0x01, 0x00, 0x00, 0x01 } ++ table;
    try testing.expectError(error.InvalidValType, load(&imported, arena.allocator()));
}

test "the numbers of limits have up to 64 bits" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    // The minimum 0 in six bytes, then 2^32.
    _ = try load(&(wasm_header ++ [_]u8{ 0x05, 0x08, 0x01, 0x00, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00 }), arena.allocator());
    for ([_][]const u8{ &.{ 0x05, 0x07, 0x01 }, &.{ 0x04, 0x08, 0x01, 0x70 } }) |section| {
        const data = try std.mem.concat(arena.allocator(), u8, &.{ &wasm_header, section, &.{ 0x00, 0x80, 0x80, 0x80, 0x80, 0x10 } });
        try testing.expectError(error.InvalidLimits, load(data, arena.allocator()));
    }
}
