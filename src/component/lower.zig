//! Canonical ABI lowering of interface values to core values, the counterpart of `lift.zig`.

const std = @import("std");
const abi = @import("canonical_abi.zig");
const core_types = @import("../runtime/common/types.zig");
const ctypes = @import("types.zig");

const CoreType = core_types.ValType;
const InterfaceValue = abi.InterfaceValue;
const TypeRegistry = abi.TypeRegistry;
const ValType = ctypes.ValType;

pub const Error = error{
    InvalidTypeIndex,
    /// The value has another form than its type.
    InvalidValue,
};

/// Lower `value` to the bits of its `flattenCount` core values. The bits above a value
/// that is narrower than its lane are zero, and so are lanes that the case of a variant
/// does not use.
pub fn flat(registry: TypeRegistry, t: ValType, value: InterfaceValue, lanes: []u64) Error!void {
    try check(registry, t, value);
    write(registry, t, value, lanes);
}

/// Whether `value` has the form of `t`. Hosts build values by hand, and lowering reads
/// the fields that `t` names. Some other forms are allowed on purpose: a `char` or a
/// handle can be a `u32`, a map a list, a case without payload an `enum_val` or a
/// `variant_val`, and the payload of a case without type an empty tuple.
pub fn check(registry: TypeRegistry, t: ValType, value: InterfaceValue) Error!void {
    const valid = switch (t) {
        inline .bool, .s8, .u8, .s16, .u16, .s32, .u32, .s64, .u64, .f32, .f64, .string, .list => |_, tag| value == @field(std.meta.Tag(InterfaceValue), @tagName(tag)),
        .char => value == .char or value == .u32,
        .own, .borrow => value == .handle or value == .u32,
        .future, .stream, .error_context => value == .handle,
        .map => value == .map or value == .list,
        .record, .variant, .tuple, .flags, .enum_, .option, .result, .type_idx => |index| {
            const def = registry.get(index) orelse return error.InvalidTypeIndex;
            return checkDef(registry, def, value);
        },
    };
    if (!valid) return error.InvalidValue;
}

fn checkDef(registry: TypeRegistry, def: ctypes.TypeDef, value: InterfaceValue) Error!void {
    const valid = switch (def) {
        .val => |inner| return check(registry, inner, value),
        .resource => value == .handle or value == .u32,
        .list => value == .list,
        .map => value == .map or value == .list,
        .record => |record| value == .record_val and try checkFields(registry, record.fields, value.record_val),
        .tuple => |tuple| value == .tuple_val and try checkFields(registry, tuple.fields, value.tuple_val),
        .flags => |flags| value == .flags_val and validFlags(value.flags_val, flags.names.len),
        .enum_ => |enumeration| {
            _ = try case(value, enumeration.names.len);
            return checkPayload(registry, null, payloadOf(value));
        },
        .variant => |variant| {
            const number = try case(value, variant.cases.len);
            return checkPayload(registry, variant.cases[number].type, payloadOf(value));
        },
        .option => |option| {
            if (value != .option_val) return error.InvalidValue;
            const some = value.option_val.is_some;
            return checkPayload(registry, if (some) option.inner else null, value.option_val.payload);
        },
        .result => |result| {
            if (value != .result_val) return error.InvalidValue;
            const ok = value.result_val.is_ok;
            return checkPayload(registry, if (ok) result.ok else result.err, value.result_val.payload);
        },
        .func, .component, .instance => return error.InvalidTypeIndex,
    };
    if (!valid) return error.InvalidValue;
}

fn checkFields(registry: TypeRegistry, types: anytype, values: []const InterfaceValue) Error!bool {
    if (values.len != types.len) return false;
    for (types, values) |t, value| try check(registry, typeOf(t), value);
    return true;
}

fn checkPayload(registry: TypeRegistry, t: ?ValType, value: ?*const InterfaceValue) Error!void {
    if (t) |known| return check(registry, known, (value orelse return error.InvalidValue).*);
    const unit = value orelse return;
    if (unit.* != .tuple_val or unit.tuple_val.len != 0) return error.InvalidValue;
}

/// One word for every 32 flags, at least one, and no flag that the type does not have.
fn validFlags(words: []const u32, count: usize) bool {
    if (words.len != @max(1, (count + 31) / 32)) return false;
    const used = count - 32 * (words.len - 1);
    return used >= 32 or words[words.len - 1] >> @intCast(used) == 0;
}

/// A host can give a case without payload in two forms.
fn case(value: InterfaceValue, count: usize) error{InvalidValue}!u32 {
    if (value != .enum_val and value != .variant_val) return error.InvalidValue;
    const number = discriminant(value);
    return if (number < count) number else error.InvalidValue;
}

fn discriminant(value: InterfaceValue) u32 {
    return if (value == .enum_val) value.enum_val else value.variant_val.discriminant;
}

fn payloadOf(value: InterfaceValue) ?*const InterfaceValue {
    return if (value == .variant_val) value.variant_val.payload else null;
}

/// Lower a value that passed `check`.
fn write(registry: TypeRegistry, t: ValType, value: InterfaceValue, lanes: []u64) void {
    @memset(lanes, 0);
    switch (t) {
        .bool => lanes[0] = @intFromBool(value.bool),
        .s8 => lanes[0] = signed(value.s8),
        .u8 => lanes[0] = value.u8,
        .s16 => lanes[0] = signed(value.s16),
        .u16 => lanes[0] = value.u16,
        .s32 => lanes[0] = signed(value.s32),
        .u32 => lanes[0] = value.u32,
        .char => lanes[0] = abi.charOf(value),
        .s64 => lanes[0] = @bitCast(value.s64),
        .u64 => lanes[0] = value.u64,
        .f32 => lanes[0] = value.f32,
        .f64 => lanes[0] = value.f64,
        .own, .borrow => lanes[0] = abi.handleWire(value),
        .future, .stream, .error_context => lanes[0] = value.handle,
        .string => pointer(lanes, value.string),
        .list => pointer(lanes, value.list),
        .map => pointer(lanes, if (value == .map) value.map else value.list),
        .record, .variant, .tuple, .flags, .enum_, .option, .result, .type_idx => |index| switch (registry.get(index).?) {
            .val => |inner| write(registry, inner, value, lanes),
            .resource => lanes[0] = abi.handleWire(value),
            .list => pointer(lanes, value.list),
            .map => pointer(lanes, if (value == .map) value.map else value.list),
            .record => |record| fields(registry, record.fields, value.record_val, lanes),
            .tuple => |tuple| fields(registry, tuple.fields, value.tuple_val, lanes),
            .flags => for (value.flags_val, lanes[0..value.flags_val.len]) |word, *lane| {
                lane.* = word;
            },
            .enum_ => lanes[0] = discriminant(value),
            .variant => |variant| {
                lanes[0] = discriminant(value);
                payload(registry, variant.cases[lanes[0]].type, payloadOf(value), lanes);
            },
            .option => |option| {
                lanes[0] = @intFromBool(value.option_val.is_some);
                if (value.option_val.is_some) payload(registry, option.inner, value.option_val.payload, lanes);
            },
            .result => |result| {
                const ok = value.result_val.is_ok;
                lanes[0] = @intFromBool(!ok);
                payload(registry, if (ok) result.ok else result.err, value.result_val.payload, lanes);
            },
            .func, .component, .instance => unreachable,
        },
    }
}

fn signed(value: i32) u64 {
    return @as(u32, @bitCast(value));
}

fn pointer(lanes: []u64, list: InterfaceValue.PtrLen) void {
    lanes[0] = list.ptr;
    lanes[1] = list.len;
}

fn fields(registry: TypeRegistry, types: anytype, values: []const InterfaceValue, lanes: []u64) void {
    var used: usize = 0;
    for (types, values) |t, value| {
        const count = abi.flattenCount(registry, typeOf(t));
        write(registry, typeOf(t), value, lanes[used..][0..count]);
        used += count;
    }
}

fn payload(registry: TypeRegistry, t: ?ValType, value: ?*const InterfaceValue, lanes: []u64) void {
    const known = t orelse return;
    write(registry, known, value.?.*, lanes[1..][0..abi.flattenCount(registry, known)]);
}

fn typeOf(field: anytype) ValType {
    return if (@TypeOf(field) == ValType) field else field.type;
}

/// The types of the lanes. A lane that several cases of a variant use has a type that
/// holds the bits of each.
pub fn coreTypes(registry: TypeRegistry, t: ValType, result: []CoreType) void {
    @memset(result, .i32);
    switch (t) {
        .s64, .u64 => result[0] = .i64,
        .f32 => result[0] = .f32,
        .f64 => result[0] = .f64,
        .record, .variant, .tuple, .option, .result, .type_idx => |index| {
            switch (registry.get(index) orelse return) {
                .val => |inner| coreTypes(registry, inner, result),
                .record => |record| fieldTypes(registry, record.fields, result),
                .tuple => |tuple| fieldTypes(registry, tuple.fields, result),
                .variant => |variant| {
                    var used: usize = 0;
                    for (variant.cases) |c| if (c.type) |inner| joinTypes(registry, inner, result[1..], &used);
                },
                .option => |option| coreTypes(registry, option.inner, result[1..]),
                .result => |r| {
                    var used: usize = 0;
                    for ([_]?ValType{ r.ok, r.err }) |arm| if (arm) |inner| joinTypes(registry, inner, result[1..], &used);
                },
                else => {},
            }
        },
        else => {},
    }
}

fn fieldTypes(registry: TypeRegistry, types: anytype, result: []CoreType) void {
    var used: usize = 0;
    for (types) |t| {
        const count = abi.flattenCount(registry, typeOf(t));
        coreTypes(registry, typeOf(t), result[used..][0..count]);
        used += count;
    }
}

/// `used` is the number of lanes that the cases before this one use.
fn joinTypes(registry: TypeRegistry, t: ValType, result: []CoreType, used: *usize) void {
    var buffer: [abi.MAX_FLAT_PARAMS]CoreType = undefined;
    const own = buffer[0..abi.flattenCount(registry, t)];
    coreTypes(registry, t, own);
    for (own, result[0..own.len], 0..) |new, *lane, i| {
        if (i >= used.* or lane.* == new) {
            lane.* = new;
        } else {
            const narrow = (lane.* == .i32 or lane.* == .f32) and (new == .i32 or new == .f32);
            lane.* = if (narrow) .i32 else .i64;
        }
    }
    used.* = @max(used.*, own.len);
}

test "every lane holds the bits of its value and has a type for all cases" {
    const t = std.testing;
    const small: f32 = -1.5;
    const large: f64 = 2.5;
    const small_bits: u32 = @bitCast(small);
    const large_bits: u64 = @bitCast(large);
    const defs = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &.{
            .{ .name = "a", .type = .u64 },
            .{ .name = "b", .type = .s8 },
            .{ .name = "c", .type = .f32 },
            .{ .name = "d", .type = .{ .type_idx = 1 } },
        } } },
        .{ .option = .{ .inner = .f64 } },
        .{ .variant = .{ .cases = &.{
            .{ .name = "none", .type = null },
            .{ .name = "word", .type = .u32 },
            .{ .name = "float", .type = .f32 },
            .{ .name = "pair", .type = .{ .tuple = 3 } },
        } } },
        .{ .tuple = .{ .fields = &.{ .f32, .s64 } } },
        .{ .result = .{ .ok = .s16, .err = .f64 } },
        .{ .result = .{ .ok = .f64, .err = .{ .tuple = 3 } } },
        .{ .val = .s64 },
    };
    const registry = TypeRegistry.fromTypes(&defs);
    const double: InterfaceValue = .{ .f64 = large_bits };
    const word: InterfaceValue = .{ .u32 = 7 };
    const single: InterfaceValue = .{ .f32 = small_bits };
    const pair: InterfaceValue = .{ .tuple_val = &.{ single, .{ .s64 = -2 } } };
    const short: InterfaceValue = .{ .s16 = -3 };
    const minus_two: u64 = @bitCast(@as(i64, -2));

    const Case = struct { ValType, []const CoreType, InterfaceValue, []const u64 };
    for ([_]Case{
        .{ .s8, &.{.i32}, .{ .s8 = -1 }, &.{0xffff_ffff} },
        .{ .{ .type_idx = 6 }, &.{.i64}, .{ .s64 = -2 }, &.{minus_two} },
        .{
            .{ .record = 0 },
            &.{ .i64, .i32, .f32, .i32, .f64 },
            .{ .record_val = &.{ .{ .u64 = 1 << 40 }, .{ .s8 = -4 }, single, .{ .option_val = .{ .is_some = true, .payload = &double } } } },
            &.{ 1 << 40, 0xffff_fffc, small_bits, 1, large_bits },
        },
        .{ .{ .variant = 2 }, &.{ .i32, .i32, .i64 }, .{ .variant_val = .{ .discriminant = 0, .payload = null } }, &.{ 0, 0, 0 } },
        .{ .{ .variant = 2 }, &.{ .i32, .i32, .i64 }, .{ .variant_val = .{ .discriminant = 1, .payload = &word } }, &.{ 1, 7, 0 } },
        .{ .{ .variant = 2 }, &.{ .i32, .i32, .i64 }, .{ .variant_val = .{ .discriminant = 2, .payload = &single } }, &.{ 2, small_bits, 0 } },
        .{ .{ .variant = 2 }, &.{ .i32, .i32, .i64 }, .{ .variant_val = .{ .discriminant = 3, .payload = &pair } }, &.{ 3, small_bits, minus_two } },
        .{ .{ .result = 4 }, &.{ .i32, .i64 }, .{ .result_val = .{ .is_ok = true, .payload = &short } }, &.{ 0, 0xffff_fffd } },
        .{ .{ .result = 4 }, &.{ .i32, .i64 }, .{ .result_val = .{ .is_ok = false, .payload = &double } }, &.{ 1, large_bits } },
        .{ .{ .result = 5 }, &.{ .i32, .i64, .i64 }, .{ .result_val = .{ .is_ok = true, .payload = &double } }, &.{ 0, large_bits, 0 } },
    }) |case_| {
        var types: [5]CoreType = undefined;
        var lanes: [5]u64 = undefined;
        const count = abi.flattenCount(registry, case_[0]);
        coreTypes(registry, case_[0], types[0..count]);
        try t.expectEqualSlices(CoreType, case_[1], types[0..count]);
        try flat(registry, case_[0], case_[2], lanes[0..count]);
        try t.expectEqualSlices(u64, case_[3], lanes[0..count]);
    }
    var lanes: [3]u64 = undefined;
    try t.expectError(error.InvalidValue, flat(registry, .{ .variant = 2 }, .{ .variant_val = .{ .discriminant = 4, .payload = null } }, &lanes));
    try t.expectError(error.InvalidValue, flat(registry, .{ .variant = 2 }, .{ .enum_val = 1 }, &lanes));
    try t.expectError(error.InvalidValue, flat(registry, .{ .variant = 2 }, .{ .variant_val = .{ .discriminant = 0, .payload = &word } }, &lanes));
    try t.expectError(error.InvalidValue, flat(registry, .{ .option = 1 }, .{ .option_val = .{ .is_some = true, .payload = null } }, &lanes));
    try t.expectError(error.InvalidValue, flat(registry, .{ .option = 1 }, .{ .option_val = .{ .is_some = false, .payload = &double } }, &lanes));
    try t.expectError(error.InvalidValue, flat(registry, .{ .result = 4 }, .{ .result_val = .{ .is_ok = true, .payload = null } }, &lanes));
}

test "a value of another form than its type is refused" {
    const t = std.testing;
    const forty: [40][]const u8 = @splat("f");
    const defs = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &.{ .{ .name = "a", .type = .u64 }, .{ .name = "b", .type = .s8 } } } },
        .{ .tuple = .{ .fields = &.{ .u64, .s8 } } },
        .{ .flags = .{ .names = &.{ "a", "b", "c" } } },
        .{ .flags = .{ .names = &forty } },
        .{ .enum_ = .{ .names = &.{ "a", "b" } } },
        .{ .variant = .{ .cases = &.{ .{ .name = "none", .type = null }, .{ .name = "word", .type = .u32 } } } },
        .{ .option = .{ .inner = .s16 } },
        .{ .result = .{ .ok = null, .err = .s16 } },
        .{ .map = .{ .key = .string, .value = .u32 } },
        .{ .list = .{ .element = .u8 } },
        .{ .resource = .{} },
    };
    const registry = TypeRegistry.fromTypes(&defs);
    const word: InterfaceValue = .{ .u32 = 7 };
    const short: InterfaceValue = .{ .s16 = -3 };
    const unit: InterfaceValue = .{ .tuple_val = &.{} };
    const bytes: InterfaceValue.PtrLen = .{ .ptr = 8, .len = 2 };
    const Case = struct { ValType, InterfaceValue };
    for ([_]Case{
        .{ .u64, .{ .u32 = 1 } },
        .{ .s8, .{ .u8 = 1 } },
        .{ .bool, .{ .u32 = 1 } },
        .{ .f32, .{ .f64 = 1 } },
        .{ .f64, .{ .u64 = 1 } },
        .{ .char, .{ .s32 = 65 } },
        .{ .string, .{ .list = bytes } },
        .{ .{ .list = 9 }, .{ .string = bytes } },
        .{ .{ .map = 8 }, .{ .string = bytes } },
        .{ .{ .own = 10 }, .{ .s32 = 1 } },
        .{ .{ .type_idx = 10 }, .{ .s32 = 1 } },
        .{ .{ .future = ctypes.STREAM_FUTURE_EMPTY }, .{ .u64 = 1 } },
        .{ .error_context, .{ .s32 = 1 } },
        .{ .{ .record = 0 }, .{ .tuple_val = &.{ .{ .u64 = 1 }, .{ .s8 = 1 } } } },
        .{ .{ .record = 0 }, .{ .record_val = &.{.{ .u64 = 1 }} } },
        .{ .{ .record = 0 }, .{ .record_val = &.{ .{ .u64 = 1 }, .{ .u8 = 1 } } } },
        .{ .{ .tuple = 1 }, .{ .record_val = &.{ .{ .u64 = 1 }, .{ .s8 = 1 } } } },
        .{ .{ .flags = 2 }, .{ .flags_val = &.{ 1, 0 } } },
        .{ .{ .flags = 2 }, .{ .flags_val = &.{0b1000} } },
        .{ .{ .flags = 3 }, .{ .flags_val = &.{1} } },
        .{ .{ .flags = 3 }, .{ .flags_val = &.{ 1, 0x100 } } },
        .{ .{ .enum_ = 4 }, .{ .enum_val = 2 } },
        .{ .{ .enum_ = 4 }, .{ .variant_val = .{ .discriminant = 1, .payload = &word } } },
        .{ .{ .enum_ = 4 }, .{ .u32 = 1 } },
        .{ .{ .variant = 5 }, .{ .variant_val = .{ .discriminant = 1, .payload = &short } } },
        .{ .{ .variant = 5 }, .{ .option_val = .{ .is_some = false, .payload = null } } },
        .{ .{ .option = 6 }, .{ .option_val = .{ .is_some = true, .payload = &word } } },
        .{ .{ .option = 6 }, .{ .result_val = .{ .is_ok = false, .payload = &short } } },
        .{ .{ .result = 7 }, .{ .result_val = .{ .is_ok = false, .payload = &word } } },
        .{ .{ .result = 7 }, .{ .result_val = .{ .is_ok = true, .payload = &word } } },
        .{ .{ .result = 7 }, .{ .result_val = .{ .is_ok = false, .payload = null } } },
    }) |wrong| {
        errdefer std.debug.print("{any} accepted as {any}\n", .{ wrong[1], wrong[0] });
        try t.expectError(error.InvalidValue, check(registry, wrong[0], wrong[1]));
    }
    // The forms that hosts use on purpose.
    for ([_]Case{
        .{ .char, .{ .u32 = 65 } },
        .{ .{ .own = 10 }, .{ .u32 = 1 } },
        .{ .{ .borrow = 10 }, .{ .handle = 1 } },
        .{ .{ .type_idx = 10 }, .{ .handle = 1 } },
        .{ .{ .map = 8 }, .{ .list = bytes } },
        .{ .{ .flags = 3 }, .{ .flags_val = &.{ 0xffff_ffff, 0xff } } },
        .{ .{ .enum_ = 4 }, .{ .variant_val = .{ .discriminant = 1, .payload = null } } },
        .{ .{ .variant = 5 }, .{ .enum_val = 0 } },
        .{ .{ .variant = 5 }, .{ .variant_val = .{ .discriminant = 0, .payload = &unit } } },
        .{ .{ .result = 7 }, .{ .result_val = .{ .is_ok = true, .payload = &unit } } },
        .{ .{ .result = 7 }, .{ .result_val = .{ .is_ok = true, .payload = null } } },
    }) |allowed| {
        errdefer std.debug.print("{any} refused as {any}\n", .{ allowed[1], allowed[0] });
        try check(registry, allowed[0], allowed[1]);
    }
}
