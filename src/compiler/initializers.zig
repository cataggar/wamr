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
    global: ?u32 = null,
    factor: u64 = 0,
    addend: u64 = 0,
    is_64: bool = false,

    fn combine(op: u8, a: Term, b: Term) ?Term {
        if (a.global != null and b.global != null) {
            if (op == 0x6C or op == 0x7E or a.global.? != b.global.?) return null;
        }
        var term: Term = .{ .global = a.global orelse b.global, .is_64 = op >= 0x7C };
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
};

/// An initial value, as far as it is known at compile time.
const Value = union(enum) {
    /// An integer, or a copy of an imported global of any type.
    term: Term,
    /// The bits of a float.
    float: u64,
    vector: u128,
    /// Null is the null reference.
    function: ?u32,
    unknown,
};

/// The initial values of the globals of a module.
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
            globals[count] = if (imp.global_type.?.mutability == .mutable) .unknown else .{ .term = .{ .global = count, .factor = 1 } };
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
            .i32_const => |value| .{ .term = .{ .addend = @as(u32, @bitCast(value)) } },
            .i64_const => |value| .{ .term = .{ .addend = @bitCast(value), .is_64 = true } },
            .f32_const => |value| .{ .float = @as(u32, @bitCast(value)) },
            .f64_const => |value| .{ .float = @bitCast(value) },
            .ref_func => |index| .{ .function = index },
            .ref_null => .{ .function = null },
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
        if (index >= imported and self.module.globals[index - imported].global_type.mutability == .mutable) return .unknown;
        return self.globals[index];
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

    /// The offset of an active segment, or null if it depends on more than one imported global.
    pub fn offsetEntry(self: Values, expr: types.InitExpr) error{OutOfMemory}!?SegmentOffset {
        const value = try self.evaluate(expr);
        if (value != .term) return null;
        const term = value.term;
        if (term.global) |global|
            return .{ .global = .{ .global = global, .factor = term.factor, .addend = term.addend } };
        // Memories and tables are smaller than 2^32, so the largest value stands for all beyond.
        return .{ .constant = if (term.is_64) std.math.lossyCast(u32, term.addend) else @truncate(term.addend) };
    }

    pub fn dataEntry(self: Values, segment: types.DataSegment) error{ OutOfMemory, UnsupportedDataSegmentOffset }!emit_aot.DataSegmentEntry {
        // Compiled code does not look at the upper half of an address yet.
        if (!segment.is_passive and segment.offset != .global_get) {
            const value = try self.evaluate(segment.offset);
            if (value != .term or value.term.is_64) return error.UnsupportedDataSegmentOffset;
        }
        return .{
            .memory_idx = segment.memory_idx,
            .offset = if (segment.is_passive) .passive else try self.offsetEntry(segment.offset) orelse return error.UnsupportedDataSegmentOffset,
            .data = segment.data,
        };
    }

    /// The caller owns `func_indices`. Declarative segments are kept, empty and passive like a dropped
    /// segment, because instructions refer to segments by number.
    pub fn elemEntry(self: Values, segment: types.ElemSegment) error{ OutOfMemory, UnsupportedElementSegment }!emit_aot.ElemEntry {
        if (segment.is_declarative) return .{ .table_idx = 0, .offset = .passive, .func_indices = &.{} };
        const offset: SegmentOffset = if (segment.is_passive)
            .passive
        else
            try self.offsetEntry(segment.offset orelse return error.UnsupportedElementSegment) orelse return error.UnsupportedElementSegment;
        const indices = try self.allocator.alloc(u32, segment.func_indices.len);
        errdefer self.allocator.free(indices);
        for (indices, segment.func_indices, 0..) |*index, func_index, i| {
            const expr = if (i < segment.elem_exprs.len) segment.elem_exprs[i] else null;
            index.* = func_index orelse if (expr) |e| switch (try self.evaluate(e)) {
                .function => |function| function orelse null_function,
                else => return error.UnsupportedElementSegment,
            } else null_function;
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
            switch (initial) {
                .float => |bits| entry.init_i64 = @bitCast(bits),
                .vector => |bits| entry.init_v128 = bits,
                .function => |function| if (function) |index| {
                    entry.init_i64 = @as(i64, index) + 1;
                },
                .term => |term| if (term.global) |index| {
                    // An imported function reference has a meaning only in the module it comes from.
                    if (vt.isRef() and !vt.isExternRef()) return error.UnsupportedGlobalInitializer;
                    entry.source = .{ .global = index, .factor = term.factor, .addend = term.addend };
                } else {
                    entry.init_i64 = if (term.is_64) @bitCast(term.addend) else @as(u32, @truncate(term.addend));
                },
                .unknown => return error.UnsupportedGlobalInitializer,
            }
        }
        return entries;
    }

    /// The function that every element of a table refers to at first, or null if they are null.
    pub fn tableFunction(self: Values, table: types.TableType) error{ OutOfMemory, UnsupportedTableInitializer }!?u32 {
        return switch (try self.evaluate(table.init_expr orelse return null)) {
            .function => |function| function,
            else => error.UnsupportedTableInitializer,
        };
    }
};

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
        .{ &.{ 0x41, 0x7F, 0x41, 0x02, 0x6A }, .{ .constant = 1 } }, // -1 + 2
        .{ &.{ 0x42, 0x7F }, .{ .constant = std.math.maxInt(u32) } }, // i64 -1
        .{ &.{ 0x42, 0x7F, 0x42, 0x02, 0x7C }, .{ .constant = 1 } },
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
        try std.testing.expectEqual(case[1], try values.offsetEntry(.{ .bytecode = case[0] }));
    }
}
