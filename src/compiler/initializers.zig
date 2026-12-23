//! What a compiled module says about the initial values of globals, memories and tables.

const std = @import("std");
const types = @import("../runtime/common/types.zig");
const leb128 = @import("../shared/utils/leb128.zig");
pub const SegmentOffset = @import("../runtime/common/link_values.zig").SegmentOffset;
const emit_aot = @import("emit_aot.zig");

/// Stands for a null reference in `ElemEntry.func_indices`.
pub const null_function = std.math.maxInt(u32);

/// `factor * global + addend`, or `addend` alone. All arithmetic is modulo 2^64; that is right for
/// 32-bit expressions too, because their result is cut off at the end.
const Term = struct {
    val_type: types.ValType,
    global: ?u32 = null,
    factor: u64 = 0,
    addend: u64 = 0,

    fn combine(op: u8, a: Term, b: Term) ?Term {
        const val_type: types.ValType = if (op < 0x7C) .i32 else .i64;
        if (a.val_type != val_type or b.val_type != val_type) return null;
        if (a.global != null and b.global != null) {
            if (op == 0x6C or op == 0x7E or a.global.? != b.global.?) return null;
        }
        var term: Term = .{ .val_type = val_type, .global = a.global orelse b.global };
        switch (op) {
            0x6A, 0x7C => {
                term.factor = a.factor +% b.factor;
                term.addend = a.addend +% b.addend;
            },
            0x6B, 0x7D => {
                term.factor = a.factor -% b.factor;
                term.addend = a.addend -% b.addend;
            },
            else => {
                const constant = if (a.global == null) a else b;
                const other = if (a.global == null) b else a;
                term.factor = other.factor *% constant.addend;
                term.addend = other.addend *% constant.addend;
            },
        }
        return term;
    }

    /// The value of a term without a global.
    fn constantBits(self: Term) u64 {
        return if (self.val_type == .i32) @as(u32, @truncate(self.addend)) else self.addend;
    }
};

/// A type of references like the loader gives it: types with an index look like functions there,
/// even if they are structures or arrays.
const RefType = struct {
    val_type: types.ValType,
    /// Past the end of the types of the module if there is none.
    index: u32 = no_index,

    const no_index = std.math.maxInt(u32);
    /// The loader has numbers like this for the types below all others, such as `nofunc`.
    const lowest = no_index - 1;

    fn isSubtypeOf(self: RefType, super: RefType, module: *const types.WasmModule) bool {
        const count = module.types.len;
        if (self.val_type == .funcref and super.val_type == .nonfuncref) return false;
        if (self.index < count and super.index < count) {
            var index = self.index;
            return for (0..count) |_| {
                if (index >= count) break false;
                if (canonicalIndex(module, index) == canonicalIndex(module, super.index)) break true;
                index = module.types[index].supertype_idx;
            } else false;
        }
        const sub = self.withoutIndex(module);
        const other = super.withoutIndex(module);
        if (self.index < count or self.index == no_index) {
            // Only the lowest types are below a type with an index or another lowest one.
            if (super.index != no_index) return false;
        } else {
            // The loader does not tell `none` from `nofunc` and `noexn` from `noextern`.
            if (sub.isFuncRef()) return !other.isExternRef() and other != .exnref;
            if (sub.isExternRef()) return other.isExternRef() or other == .exnref;
        }
        // `ValType` puts `none` below functions, because of the types with an index.
        return if (sub == .nullref and other.isFuncRef()) false else sub.isSubtypeOf(other);
    }

    /// Equal types have the same one.
    fn canonicalIndex(module: *const types.WasmModule, index: u32) u32 {
        return if (index < module.canonical_type_map.len) module.canonical_type_map[index] else index;
    }

    fn withoutIndex(self: RefType, module: *const types.WasmModule) types.ValType {
        if (self.index >= module.types.len) return self.val_type;
        return switch (module.types[self.index].kind) {
            .func => self.val_type,
            .struct_ => .structref,
            .array => .arrayref,
        };
    }
};

/// A function of the module or null.
const Reference = struct {
    ref_type: RefType,
    function: ?u32 = null,

    fn hasType(self: Reference, expected: RefType, module: *const types.WasmModule) bool {
        const is_nullable = expected.val_type != .nonfuncref and expected.val_type != .nonexternref;
        return (is_nullable or self.function != null) and self.ref_type.isSubtypeOf(expected, module);
    }
};

/// An initial value, as far as it is known at compile time.
const Value = union(enum) {
    /// An integer, or a copy of an imported global of any type.
    term: Term,
    float: struct { val_type: types.ValType, bits: u64 },
    vector: u128,
    reference: Reference,
    unknown,
};

/// The initial values of the globals of a module. What has the wrong type or cannot be computed
/// exactly is an error.
pub const Values = struct {
    allocator: std.mem.Allocator,
    module: *const types.WasmModule,
    /// Imported globals come first. An initializer only refers to earlier globals.
    globals: []const Value,

    pub fn init(allocator: std.mem.Allocator, module: *const types.WasmModule) error{OutOfMemory}!Values {
        const globals = try allocator.alloc(Value, module.import_global_count + module.globals.len);
        errdefer allocator.free(globals);
        var count: u32 = 0;
        for (module.imports) |imp| {
            if (imp.kind != .global) continue;
            globals[count] = if (imp.global_type.?.mutability == .mutable)
                .unknown
            else
                .{ .term = .{ .val_type = imp.global_type.?.val_type, .global = count, .factor = 1 } };
            count += 1;
        }
        for (globals[count..], module.globals, count..) |*value, global, i| {
            const earlier: Values = .{ .allocator = allocator, .module = module, .globals = globals[0..i] };
            value.* = try earlier.evaluate(global.init_expr);
        }
        return .{ .allocator = allocator, .module = module, .globals = globals };
    }

    pub fn deinit(self: Values) void {
        self.allocator.free(self.globals);
    }

    fn evaluate(self: Values, expr: types.InitExpr) error{OutOfMemory}!Value {
        return switch (expr) {
            .i32_const => |value| .{ .term = .{ .val_type = .i32, .addend = @as(u32, @bitCast(value)) } },
            .i64_const => |value| .{ .term = .{ .val_type = .i64, .addend = @bitCast(value) } },
            .f32_const => |value| .{ .float = .{ .val_type = .f32, .bits = @as(u32, @bitCast(value)) } },
            .f64_const => |value| .{ .float = .{ .val_type = .f64, .bits = @bitCast(value) } },
            .ref_func => |index| .{ .reference = .{
                .ref_type = .{ .val_type = .nonfuncref, .index = self.module.getFuncTypeIdx(index) orelse return .unknown },
                .function = index,
            } },
            .ref_null => |val_type| .{
                .reference = .{
                    .ref_type = .{
                        .val_type = val_type,
                        .index = switch (val_type) {
                            .anyref, .eqref, .i31ref, .structref, .arrayref => RefType.no_index,
                            // These stand for the lowest types too.
                            else => RefType.lowest,
                        },
                    },
                },
            },
            .global_get => |index| self.globalValue(index),
            .bytecode => |code| if (vectorConstant(code)) |value|
                .{ .vector = value }
            else if (try self.evaluateArithmetic(code)) |term|
                .{ .term = term }
            else
                .unknown,
        };
    }

    /// An initializer can only refer to immutable globals.
    fn globalValue(self: Values, index: u32) Value {
        if (index >= self.globals.len) return .unknown;
        const imported = self.module.import_global_count;
        if (index < imported) return self.globals[index];
        const global_type = self.module.globals[index - imported].global_type;
        if (global_type.mutability == .mutable) return .unknown;
        return switch (self.globals[index]) {
            .reference => |reference| .{ .reference = .{
                .ref_type = .{ .val_type = global_type.val_type, .index = global_type.type_idx },
                .function = reference.function,
            } },
            else => |value| value,
        };
    }

    fn evaluateArithmetic(self: Values, code: []const u8) error{OutOfMemory}!?Term {
        var stack: std.ArrayList(Term) = .empty;
        defer stack.deinit(self.allocator);
        var ip: usize = 0;
        while (ip < code.len) {
            const op = code[ip];
            ip += 1;
            switch (op) {
                0x41, 0x42, 0x23 => {
                    const value = try self.evaluate(switch (op) {
                        0x41 => .{ .i32_const = readImmediate(i32, code, &ip) orelse return null },
                        0x42 => .{ .i64_const = readImmediate(i64, code, &ip) orelse return null },
                        else => .{ .global_get = readImmediate(u32, code, &ip) orelse return null },
                    });
                    if (value != .term) return null;
                    try stack.append(self.allocator, value.term);
                },
                0x6A...0x6C, 0x7C...0x7E => {
                    const b = stack.pop() orelse return null;
                    const a = stack.pop() orelse return null;
                    try stack.append(self.allocator, Term.combine(op, a, b) orelse return null);
                },
                else => return null,
            }
        }
        return if (stack.items.len == 1) stack.items[0] else null;
    }

    /// The offset of an active segment, or null if it depends on more than one imported global or
    /// does not have the type of the indices of its memory or table.
    pub fn offsetEntry(self: Values, expr: types.InitExpr, is_64: bool) error{OutOfMemory}!?SegmentOffset {
        const value = try self.evaluate(expr);
        if (value != .term) return null;
        const term = value.term;
        if (term.val_type != @as(types.ValType, if (is_64) .i64 else .i32)) return null;
        if (term.global) |global|
            return .{ .global = .{ .global = global, .factor = term.factor, .addend = term.addend } };
        return .{ .constant = term.constantBits() };
    }

    pub fn dataEntry(self: Values, segment: types.DataSegment) error{ OutOfMemory, UnsupportedDataSegmentOffset }!emit_aot.DataSegmentEntry {
        if (segment.is_passive) return .{ .memory_idx = segment.memory_idx, .offset = .passive, .data = segment.data };
        const memory = definition(self.module, .memory, segment.memory_idx) orelse return error.UnsupportedDataSegmentOffset;
        // Compiled code does not look at the upper half of an address yet.
        if (memory.is_memory64) return error.UnsupportedDataSegmentOffset;
        const offset = try self.offsetEntry(segment.offset, memory.is_memory64) orelse return error.UnsupportedDataSegmentOffset;
        return .{ .memory_idx = segment.memory_idx, .offset = offset, .data = segment.data };
    }

    /// The caller owns `func_indices`. Declarative segments are kept, empty and passive like a dropped
    /// segment, because instructions refer to segments by number.
    pub fn elemEntry(self: Values, segment: types.ElemSegment) error{ OutOfMemory, UnsupportedElementSegment }!emit_aot.ElemEntry {
        if (segment.is_declarative) return .{ .table_idx = 0, .offset = .passive, .func_indices = &.{} };
        var offset: SegmentOffset = .passive;
        var expected: RefType = .{ .val_type = switch (segment.kind) {
            .func_ref => if (segment.nullable_elements) .funcref else .nonfuncref,
            .extern_ref => .externref,
            .gc_ref => .anyref,
        }, .index = segment.type_idx };
        if (!segment.is_passive) {
            const table = definition(self.module, .table, segment.table_idx) orelse return error.UnsupportedElementSegment;
            const expr = segment.offset orelse return error.UnsupportedElementSegment;
            offset = try self.offsetEntry(expr, table.is_table64) orelse return error.UnsupportedElementSegment;
            // The loader does not know the type of every segment, but compares those it knows.
            expected = .{ .val_type = table.elem_type, .index = table.elem_tidx };
        }
        const indices = try self.allocator.alloc(u32, segment.func_indices.len);
        errdefer self.allocator.free(indices);
        for (indices, segment.func_indices, 0..) |*index, func_index, i| {
            const expr = if (i < segment.elem_exprs.len) segment.elem_exprs[i] else null;
            index.* = null_function;
            const value = if (func_index) |function|
                try self.evaluate(.{ .ref_func = function })
            else
                // The loader has compared the type of a null.
                try self.evaluate(expr orelse continue);
            if (value != .reference) return error.UnsupportedElementSegment;
            // `gc_ref` stands for exceptions too.
            const is_exception = value.reference.ref_type.val_type == .exnref and segment.is_passive and segment.kind == .gc_ref;
            if (!is_exception and !value.reference.hasType(expected, self.module)) return error.UnsupportedElementSegment;
            if (value.reference.function) |function| index.* = function;
        }
        return .{ .table_idx = segment.table_idx, .offset = offset, .func_indices = indices };
    }

    /// The globals of the module itself; imported ones get their values when it is linked.
    /// The caller owns the result.
    pub fn globalEntries(self: Values) error{ OutOfMemory, UnsupportedGlobalInitializer }![]emit_aot.GlobalEntry {
        const entries = try self.allocator.alloc(emit_aot.GlobalEntry, self.module.globals.len);
        errdefer self.allocator.free(entries);
        for (entries, self.module.globals, self.globals[self.module.import_global_count..]) |*entry, global, initial| {
            const vt = global.global_type.val_type;
            entry.* = .{ .val_type = @backingInt(vt), .mutability = @intFromBool(global.global_type.mutability == .mutable) };
            const has_type = switch (initial) {
                .float => |float| float.val_type == vt,
                .vector => vt == .v128,
                .reference => |reference| reference.hasType(.{ .val_type = vt, .index = global.global_type.type_idx }, self.module),
                // An imported function reference has a meaning only in the module it comes from.
                .term => |term| term.val_type.isSubtypeOf(vt) and (!vt.isRef() or vt.isExternRef()),
                .unknown => false,
            };
            if (!has_type) return error.UnsupportedGlobalInitializer;
            switch (initial) {
                .float => |float| entry.init_i64 = @bitCast(float.bits),
                .vector => |bits| entry.init_v128 = bits,
                .reference => |reference| if (reference.function) |index| {
                    entry.init_i64 = @as(i64, index) + 1;
                },
                .term => |term| if (term.global) |index| {
                    entry.source = .{ .global = index, .factor = term.factor, .addend = term.addend };
                } else {
                    entry.init_i64 = @bitCast(term.constantBits());
                },
                .unknown => unreachable,
            }
        }
        return entries;
    }

    /// The function that every element of a table refers to at first, or null if they are null.
    pub fn tableFunction(self: Values, table: types.TableType) error{ OutOfMemory, UnsupportedTableInitializer }!?u32 {
        const value = try self.evaluate(table.init_expr orelse return null);
        const expected: RefType = .{ .val_type = table.elem_type, .index = table.elem_tidx };
        if (value != .reference or !value.reference.hasType(expected, self.module)) return error.UnsupportedTableInitializer;
        return value.reference.function;
    }
};

/// The type of a memory or table, wherever it is defined.
fn definition(module: *const types.WasmModule, comptime kind: enum { memory, table }, index: u32) ?(if (kind == .memory) types.MemoryType else types.TableType) {
    var remaining = index;
    for (module.imports) |imp| {
        if (imp.kind != @field(types.ExternalKind, @tagName(kind))) continue;
        if (remaining == 0) return if (kind == .memory) imp.memory_type else imp.table_type;
        remaining -= 1;
    }
    const local = if (kind == .memory) module.memories else module.tables;
    return if (remaining < local.len) local[remaining] else null;
}

fn readImmediate(comptime T: type, code: []const u8, ip: *usize) ?T {
    const result = (if (@typeInfo(T).int.signedness == .signed)
        leb128.readSigned(T, code[ip.*..])
    else
        leb128.readUnsigned(T, code[ip.*..])) catch return null;
    ip.* += result.bytes_read;
    return result.value;
}

fn vectorConstant(code: []const u8) ?u128 {
    if (code.len == 0 or code[0] != 0xFD) return null;
    var ip: usize = 1;
    if (readImmediate(u32, code, &ip) != 0x0C or code.len - ip != 16) return null;
    return std.mem.readInt(u128, code[ip..][0..16], .little);
}

test "offsets reduce to one global, a factor and a constant" {
    const i32_global: types.GlobalType = .{ .val_type = .i32, .mutability = .immutable };
    const imported: types.ImportDesc = .{ .module_name = "", .field_name = "", .kind = .global, .global_type = i32_global };
    var mutable = imported;
    mutable.global_type.?.mutability = .mutable;
    // Four imported globals of which number 1 is mutable, one that is 9, a copy of it, and their sum
    // with imported global 3.
    const module: types.WasmModule = .{ .import_global_count = 4, .imports = &.{ imported, mutable, imported, imported }, .globals = &.{
        .{ .global_type = i32_global, .init_expr = .{ .i32_const = 9 } },
        .{ .global_type = i32_global, .init_expr = .{ .global_get = 4 } },
        .{ .global_type = i32_global, .init_expr = .{ .bytecode = &.{ 0x23, 0x04, 0x23, 0x05, 0x6A, 0x23, 0x03, 0x6A } } },
    } };
    const values: Values = try .init(std.testing.allocator, &module);
    defer values.deinit();
    // 1 + (1 + (1 + ...))
    const ones: [40][2]u8 = @splat(.{ 0x41, 0x01 });
    const nested = std.mem.toBytes(ones) ++ @as([39]u8, @splat(0x6A));
    const Case = struct { []const u8, ?SegmentOffset };
    for ([_]Case{
        .{ &.{ 0x42, 0x7F }, .{ .constant = std.math.maxInt(u64) } }, // -1
        .{ &.{ 0x42, 0x7F, 0x42, 0x02, 0x7C }, .{ .constant = 1 } },
        .{ &.{ 0x42, 0x01, 0x41, 0x01, 0x7C }, null }, // i64 + i32
        .{ &.{ 0x41, 0x01 }, null },
        .{ &.{ 0x23, 0x00 }, null },
    }) |case| {
        try std.testing.expectEqual(case[1], try values.offsetEntry(.{ .bytecode = case[0] }, true));
    }
    for ([_]Case{
        .{ &.{ 0x41, 0x7F, 0x41, 0x02, 0x6A }, .{ .constant = 1 } }, // -1 + 2
        .{ &.{ 0x42, 0x01 }, null },
        .{ &.{ 0x42, 0x01, 0x42, 0x02, 0x7C }, null },
        .{ &.{ 0x41, 0x01, 0x41, 0x02, 0x7C }, null }, // i64.add of i32
        .{ &.{ 0x23, 0x03 }, .{ .global = .{ .global = 3 } } },
        // 5 - 2 * g
        .{ &.{ 0x41, 0x05, 0x23, 0x03, 0x41, 0x02, 0x6C, 0x6B }, .{ .global = .{ .global = 3, .factor = 0 -% @as(u64, 2), .addend = 5 } } },
        // g + g
        .{ &.{ 0x23, 0x03, 0x23, 0x03, 0x6A }, .{ .global = .{ .global = 3, .factor = 2 } } },
        .{ &.{ 0x23, 0x03, 0x23, 0x03, 0x6C }, null }, // g * g
        .{ &.{ 0x23, 0x03, 0x23, 0x02, 0x6A }, null },
        .{ &.{ 0x23, 0x03, 0x23, 0x05, 0x6A }, .{ .global = .{ .global = 3, .addend = 9 } } },
        .{ &.{ 0x23, 0x04 }, .{ .constant = 9 } },
        .{ &.{ 0x23, 0x04, 0x23, 0x05, 0x6C }, .{ .constant = 81 } },
        .{ &.{ 0x23, 0x06, 0x41, 0x02, 0x6C }, .{ .global = .{ .global = 3, .factor = 2, .addend = 36 } } },
        .{ &.{ 0x23, 0x07 }, null }, // there is no such global
        .{ &.{ 0x23, 0x01, 0x41, 0x01, 0x6A }, null }, // mutable
        .{ &nested, .{ .constant = 40 } },
        .{ &.{0x6A}, null },
        .{ &.{ 0x41, 0x80 }, null },
    }) |case| {
        try std.testing.expectEqual(case[1], try values.offsetEntry(.{ .bytecode = case[0] }, false));
    }
}

test "references have the type that a global, table or segment expects" {
    const functions = [_]types.WasmFunction{.{ .type_idx = 0, .func_type = .{ .params = &.{}, .results = &.{} }, .local_count = 0, .locals = &.{}, .code = &.{} }};
    // The first type is below the fourth one, which is equal to the last one.
    var module: types.WasmModule = .{ .functions = &functions, .canonical_type_map = &.{ 0, 1, 2, 3, 3 }, .types = &.{
        .{ .params = &.{}, .results = &.{}, .supertype_idx = 3 },
        .{ .params = &.{.i32}, .results = &.{} },
        .{ .params = &.{}, .results = &.{}, .kind = .struct_ },
        .{ .params = &.{}, .results = &.{} },
        .{ .params = &.{}, .results = &.{} },
    } };
    const function: RefType = .{ .val_type = .funcref, .index = 0 };
    const other_function: RefType = .{ .val_type = .funcref, .index = 1 };
    const structure: RefType = .{ .val_type = .funcref, .index = 2 };
    const Case = struct { types.InitExpr, RefType, bool };
    for ([_]Case{
        .{ .{ .ref_null = .funcref }, .{ .val_type = .funcref }, true },
        .{ .{ .ref_null = .funcref }, function, true },
        .{ .{ .ref_null = .funcref }, .{ .val_type = .nonfuncref }, false },
        .{ .{ .ref_null = .funcref }, .{ .val_type = .externref }, false },
        .{ .{ .ref_null = .funcref }, .{ .val_type = .exnref }, false },
        .{ .{ .ref_null = .externref }, .{ .val_type = .externref }, true },
        .{ .{ .ref_null = .externref }, .{ .val_type = .nonexternref }, false },
        .{ .{ .ref_null = .externref }, .{ .val_type = .funcref }, false },
        .{ .{ .ref_null = .externref }, function, false },
        .{ .{ .ref_null = .exnref }, .{ .val_type = .exnref }, true },
        .{ .{ .ref_null = .exnref }, .{ .val_type = .externref }, false },
        .{ .{ .ref_null = .i31ref }, .{ .val_type = .eqref }, true },
        .{ .{ .ref_null = .i31ref }, .{ .val_type = .structref }, false },
        .{ .{ .ref_null = .anyref }, structure, false },
        .{ .{ .ref_null = .structref }, structure, false },
        .{ .{ .ref_null = .nullref }, .{ .val_type = .arrayref }, true },
        .{ .{ .ref_null = .nullref }, structure, true },
        .{ .{ .ref_null = .nullref }, .{ .val_type = .funcref }, false },
        .{ .{ .ref_null = .nullref }, function, false },
        // The loader reads these as `ref.null none`, `ref.null noexn` and `ref.null` with an index too.
        .{ .{ .ref_null = .funcref }, .{ .val_type = .anyref }, true },
        .{ .{ .ref_null = .externref }, .{ .val_type = .exnref }, true },
        .{ .{ .ref_null = .nonfuncref }, function, true },
        .{ .{ .ref_null = .nonfuncref }, structure, true },
        .{ .{ .ref_null = .nonfuncref }, .{ .val_type = .anyref }, true },
        .{ .{ .ref_null = .nonfuncref }, .{ .val_type = .externref }, false },
        .{ .{ .ref_func = 0 }, .{ .val_type = .funcref }, true },
        .{ .{ .ref_func = 0 }, .{ .val_type = .nonfuncref }, true },
        .{ .{ .ref_func = 0 }, .{ .val_type = .nonfuncref, .index = 0 }, true },
        .{ .{ .ref_func = 0 }, .{ .val_type = .nonfuncref, .index = 4 }, true },
        .{ .{ .ref_func = 0 }, other_function, false },
        .{ .{ .ref_func = 0 }, structure, false },
        .{ .{ .ref_func = 0 }, .{ .val_type = .funcref, .index = RefType.lowest }, false },
        .{ .{ .ref_func = 0 }, .{ .val_type = .externref }, false },
        .{ .{ .i32_const = 0 }, .{ .val_type = .funcref }, false },
    }) |case| try expectReference(&module, &.{}, case[0], case[1], case[2]);

    const Copy = struct { types.InitExpr, RefType, RefType, bool };
    for ([_]Copy{
        .{ .{ .ref_null = .funcref }, .{ .val_type = .funcref }, .{ .val_type = .funcref }, true },
        .{ .{ .ref_null = .funcref }, .{ .val_type = .funcref }, .{ .val_type = .externref }, false },
        .{ .{ .ref_null = .externref }, .{ .val_type = .externref }, .{ .val_type = .externref }, true },
        .{ .{ .ref_null = .externref }, .{ .val_type = .externref }, .{ .val_type = .funcref }, false },
        // The type of the global counts, not the one of the value in it.
        .{ .{ .ref_null = .structref }, .{ .val_type = .anyref }, .{ .val_type = .structref }, false },
        .{ .{ .ref_null = .nullref }, .{ .val_type = .structref }, .{ .val_type = .eqref }, true },
        .{ .{ .ref_null = .funcref }, .{ .val_type = .funcref }, .{ .val_type = .anyref }, false },
        .{ .{ .ref_null = .funcref }, .{ .val_type = .funcref, .index = RefType.lowest }, .{ .val_type = .anyref }, true },
        .{ .{ .ref_null = .nonfuncref }, structure, .{ .val_type = .structref }, true },
        .{ .{ .ref_null = .nonfuncref }, structure, .{ .val_type = .funcref }, false },
        .{ .{ .ref_null = .nonfuncref }, structure, function, false },
        .{ .{ .ref_func = 0 }, function, .{ .val_type = .funcref }, true },
        .{ .{ .ref_func = 0 }, function, other_function, false },
        .{ .{ .ref_func = 0 }, .{ .val_type = .funcref }, function, false },
        .{ .{ .ref_func = 0 }, .{ .val_type = .funcref }, .{ .val_type = .nonfuncref }, false },
        .{ .{ .ref_func = 0 }, .{ .val_type = .nonfuncref, .index = 0 }, function, true },
        .{ .{ .ref_func = 0 }, .{ .val_type = .nonfuncref, .index = 3 }, function, false },
    }) |case| {
        const source: types.WasmGlobal = .{
            .global_type = .{ .val_type = case[1].val_type, .type_idx = case[1].index, .mutability = .immutable },
            .init_expr = case[0],
        };
        try expectReference(&module, &.{source}, .{ .global_get = 0 }, case[2], case[3]);
    }
}

/// `expr` is the value of a global behind `earlier`, of a table and of an element.
fn expectReference(module: *types.WasmModule, earlier: []const types.WasmGlobal, expr: types.InitExpr, expected: RefType, is_valid: bool) !void {
    const allocator = std.testing.allocator;
    errdefer std.debug.print("{any} for {any}\n", .{ expr, expected });
    const global: types.WasmGlobal = .{
        .global_type = .{ .val_type = expected.val_type, .type_idx = expected.index, .mutability = .immutable },
        .init_expr = expr,
    };
    const table: types.TableType = .{ .elem_type = expected.val_type, .elem_tidx = expected.index, .limits = .{ .min = 1 }, .init_expr = expr };
    const tables = [_]types.TableType{table};
    module.tables = &tables;
    defer module.tables = &.{};
    const globals = try std.mem.concat(allocator, types.WasmGlobal, &.{ earlier, &.{global} });
    defer allocator.free(globals);
    module.globals = globals;
    defer module.globals = &.{};
    const values: Values = try .init(allocator, module);
    defer values.deinit();
    if (values.globalEntries()) |entries| {
        allocator.free(entries);
        try std.testing.expect(is_valid);
    } else |err| {
        try std.testing.expectEqual(error.UnsupportedGlobalInitializer, err);
        try std.testing.expect(!is_valid);
    }
    if (values.tableFunction(table)) |_| try std.testing.expect(is_valid) else |err| {
        try std.testing.expectEqual(error.UnsupportedTableInitializer, err);
        try std.testing.expect(!is_valid);
    }
    const segment: types.ElemSegment = .{
        .table_idx = 0,
        .offset = .{ .i32_const = 0 },
        .kind = .gc_ref,
        .func_indices = &.{null},
        .elem_exprs = &.{expr},
    };
    if (values.elemEntry(segment)) |entry| {
        allocator.free(entry.func_indices);
        try std.testing.expect(is_valid);
    } else |err| {
        try std.testing.expectEqual(error.UnsupportedElementSegment, err);
        try std.testing.expect(!is_valid);
    }
}
