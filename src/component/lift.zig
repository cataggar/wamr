//! Lifts values out of a component, from the core values of a call or from linear
//! memory. Everything the canonical ABI lets trap is an error here: a `char` that is
//! no Unicode scalar value, a string that its encoding does not allow, an unknown
//! case, a pointer that is misaligned or leaves the memory, and a handle that the
//! component does not have.
//!
//! An `InterfaceValue` only points to strings and lists. Their contents are checked
//! here too, because later readers take them as they are.

const std = @import("std");
const abi = @import("canonical_abi.zig");
const ctypes = @import("types.zig");
const handles = @import("handles.zig");

const Allocator = std.mem.Allocator;
const InterfaceValue = abi.InterfaceValue;
const ValType = ctypes.ValType;
const PtrLen = InterfaceValue.PtrLen;

pub const Error = error{
    InvalidChar,
    InvalidUtf8,
    InvalidUtf16,
    InvalidDiscriminant,
    UnalignedPointer,
    PointerOutOfBounds,
    MemoryNotAvailable,
    InvalidTypeIndex,
    /// The core values are not those of the types.
    UnsupportedSignature,
    /// See `Lift.limit`.
    TooMuchData,
    /// A list lends resources that the component itself defines.
    UnsupportedHandle,
} || handles.Error;

const Shape = union(enum) { scalar: ValType, compound: ctypes.TypeDef };

pub const Lift = struct {
    registry: abi.TypeRegistry,
    /// Null if the call has no memory. Only values without pointers can be lifted then.
    memory: ?[]u8,
    encoding: ctypes.StringEncoding = .utf8,
    allocator: Allocator,
    /// How many bytes to check, if the memory is not larger. A guest can refer to the
    /// same data any number of times, and no timeout stops the host. wasmtime 51 has the
    /// same default for all data of a call.
    limit: u64 = 128 << 20,
    checked: u64 = 0,
    /// The component that passes the values on, with the handles that it lends. The caller
    /// gives them back. If null, handles are not checked.
    lent: ?*handles.Lent = null,
    /// The lanes to lift, if their receiver reads them instead of the values. The handles
    /// in them get the numbers that the receiver has.
    renumber: ?[]u64 = null,

    /// Lift parameters from their core values.
    pub fn flatList(self: *Lift, types: []const ValType, lanes: []const u64, values: []InterfaceValue) Error!void {
        var done: usize = 0;
        errdefer for (values[0..done]) |value| value.deinit(self.allocator);
        var used: usize = 0;
        for (types, values[0..types.len]) |t, *value| {
            const count = abi.flattenCount(self.registry, t);
            if (used + count > lanes.len) return error.UnsupportedSignature;
            value.* = try self.flat(t, lanes[used..][0..count]);
            used += count;
            done += 1;
        }
        if (used != lanes.len) return error.UnsupportedSignature;
    }

    /// Lift a value from `lanes`, the bits of its `flattenCount` core values. A lane
    /// that the cases of a variant share is as wide as the widest of them.
    pub fn flat(self: *Lift, t: ValType, lanes: []const u64) Error!InterfaceValue {
        if (lanes.len < @max(1, abi.flattenCount(self.registry, t))) return error.UnsupportedSignature;
        const low: u32 = @truncate(lanes[0]);
        switch (try self.shape(t)) {
            .scalar => |scalar| return switch (scalar) {
                .bool => .{ .bool = low != 0 },
                .s8 => .{ .s8 = @bitCast(@as(u8, @truncate(low))) },
                .u8 => .{ .u8 = @truncate(low) },
                .s16 => .{ .s16 = @bitCast(@as(u16, @truncate(low))) },
                .u16 => .{ .u16 = @truncate(low) },
                .s32 => .{ .s32 = @bitCast(low) },
                .u32 => .{ .u32 = low },
                .char => .{ .u32 = try checkedChar(low) },
                .s64 => .{ .s64 = @bitCast(lanes[0]) },
                .u64 => .{ .u64 = lanes[0] },
                .f32 => .{ .f32 = low },
                .f64 => .{ .f64 = lanes[0] },
                .own, .borrow => .{ .handle = try self.flatHandle(scalar, lanes) },
                .future, .stream, .error_context => .{ .handle = low },
                .string => .{ .string = try self.checkedString(pointer(lanes)) },
                .list => .{ .list = try self.checkedList(pointer(lanes), null) },
                .map => .{ .map = try self.checkedList(pointer(lanes), null) },
                else => error.InvalidTypeIndex,
            },
            .compound => |def| switch (def) {
                .list => |list| return .{ .list = try self.checkedList(pointer(lanes), list.element) },
                .map => |map| return .{ .map = try self.checkedMap(pointer(lanes), map) },
                .record => |record| return .{ .record_val = try self.flatFields(record.fields, lanes) },
                .tuple => |tuple| return .{ .tuple_val = try self.flatFields(tuple.fields, lanes) },
                .flags => |flags| {
                    const words = try self.allocator.alloc(u32, @max(1, (flags.names.len + 31) / 32));
                    for (words, lanes[0..words.len]) |*bits, lane| bits.* = @truncate(lane);
                    abi.clearUnknownFlags(words, flags.names.len);
                    return .{ .flags_val = words };
                },
                .enum_ => |enumeration| return .{ .enum_val = try checkedCase(low, enumeration.names.len) },
                .variant => |variant| {
                    const case = try checkedCase(low, variant.cases.len);
                    return .{ .variant_val = .{
                        .discriminant = case,
                        .payload = try self.flatPayload(variant.cases[case].type, lanes[1..]),
                    } };
                },
                .option => |option| {
                    const some = try checkedCase(low, 2) == 1;
                    return .{ .option_val = .{
                        .is_some = some,
                        .payload = try self.flatPayloadIfKnown(if (some) option.inner else null, lanes[1..]),
                    } };
                },
                .result => |result| {
                    const ok = try checkedCase(low, 2) == 0;
                    return .{ .result_val = .{
                        .is_ok = ok,
                        .payload = try self.flatPayloadIfKnown(if (ok) result.ok else result.err, lanes[1..]),
                    } };
                },
                else => return error.InvalidTypeIndex,
            },
        }
    }

    fn flatFields(self: *Lift, fields: anytype, lanes: []const u64) Error![]const InterfaceValue {
        const values = try self.allocator.alloc(InterfaceValue, fields.len);
        var done: usize = 0;
        errdefer {
            for (values[0..done]) |value| value.deinit(self.allocator);
            self.allocator.free(values);
        }
        var used: usize = 0;
        for (fields) |field| {
            values[done] = try self.flat(typeOf(field), lanes[used..]);
            used += abi.flattenCount(self.registry, typeOf(field));
            done += 1;
        }
        return values;
    }

    fn flatPayload(self: *Lift, t: ?ValType, lanes: []const u64) Error!?*const InterfaceValue {
        const value = try self.flat(t orelse return null, lanes);
        errdefer value.deinit(self.allocator);
        const payload = try self.allocator.create(InterfaceValue);
        payload.* = value;
        return payload;
    }

    /// The loader does not know every type that an imported instance refers to. Hosts
    /// take such a payload as missing.
    fn flatPayloadIfKnown(self: *Lift, t: ?ValType, lanes: []const u64) Error!?*const InterfaceValue {
        return self.flatPayload(t, lanes) catch |err| if (err == error.InvalidTypeIndex) null else err;
    }

    /// Lift parameters or results that the guest stored as a tuple at `ptr`.
    pub fn stored(self: *Lift, types: []const ValType, ptr: u32, values: []InterfaceValue) Error!void {
        var size: u32 = 0;
        var alignment: u32 = 1;
        for (types) |t| {
            const field_alignment = abi.alignOfType(self.registry, t);
            size = abi.alignUp(size, field_alignment) + abi.sizeOfType(self.registry, t);
            alignment = @max(alignment, field_alignment);
        }
        try self.checkRange(ptr, size, alignment);

        var done: usize = 0;
        errdefer for (values[0..done]) |value| value.deinit(self.allocator);
        var at = ptr;
        for (types, values[0..types.len]) |t, *value| {
            at = abi.alignUp(at, abi.alignOfType(self.registry, t));
            value.* = try self.load(t, at);
            at += abi.sizeOfType(self.registry, t);
            done += 1;
        }
    }

    fn load(self: *Lift, t: ValType, at: u32) Error!InterfaceValue {
        if (self.lent != null and handles.hasDefinedHandles(self.registry, t)) switch (try self.shape(t)) {
            // `loadValReg` does not know the numbers of these handles.
            .scalar => |scalar| return .{ .handle = try self.takeHandle(scalar, self.word(at)) },
            .compound => |def| switch (def) {
                .record => |record| return .{ .record_val = try self.loadFields(record.fields, at) },
                .tuple => |tuple| return .{ .tuple_val = try self.loadFields(tuple.fields, at) },
                .variant, .option, .result => {
                    const arm = try self.storedArm(def, at);
                    const payload: ?*InterfaceValue = if (arm.type != null) try self.allocator.create(InterfaceValue) else null;
                    errdefer if (payload) |p| self.allocator.destroy(p);
                    if (payload) |p| p.* = try self.load(arm.type.?, arm.at);
                    return switch (def) {
                        .variant => .{ .variant_val = .{ .discriminant = arm.case, .payload = payload } },
                        .option => .{ .option_val = .{ .is_some = arm.case == 1, .payload = payload } },
                        else => .{ .result_val = .{ .is_ok = arm.case == 0, .payload = payload } },
                    };
                },
                else => {},
            },
        };
        try self.checkStored(t, at);
        return abi.loadValReg(self.memory.?, at, t, self.registry, self.allocator) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.InvalidDiscriminant => error.InvalidDiscriminant,
            else => error.InvalidTypeIndex,
        };
    }

    fn loadFields(self: *Lift, fields: anytype, start: u32) Error![]const InterfaceValue {
        const values = try self.allocator.alloc(InterfaceValue, fields.len);
        var done: usize = 0;
        errdefer {
            for (values[0..done]) |value| value.deinit(self.allocator);
            self.allocator.free(values);
        }
        var at = start;
        for (fields, values) |field, *value| {
            at = abi.alignUp(at, abi.alignOfType(self.registry, typeOf(field)));
            value.* = try self.load(typeOf(field), at);
            at += abi.sizeOfType(self.registry, typeOf(field));
            done += 1;
        }
        return values;
    }

    fn flatHandle(self: *Lift, t: ValType, lanes: []const u64) Error!u32 {
        const number = try self.takeHandle(t, @truncate(lanes[0]));
        if (self.renumber) |all| {
            if (number == std.math.maxInt(u32)) return error.UnsupportedHandle;
            const lane = (@intFromPtr(lanes.ptr) - @intFromPtr(all.ptr)) / @sizeOf(u64);
            all[lane] = abi.encodeResourceWireAbi(number);
        }
        return number;
    }

    /// The number that the host has for a handle.
    fn takeHandle(self: *Lift, t: ValType, wire: u32) Error!u32 {
        const lent = self.lent orelse return abi.decodeResourceWireAbi(wire);
        return switch (t) {
            .own => |index| handles.take(lent.instance, .own, self.registry.resourceId(index), wire, lent),
            .borrow => |index| handles.take(lent.instance, .borrow, self.registry.resourceId(index), wire, lent),
            else => unreachable,
        };
    }

    /// Check the value that the guest stored at `at`. Its receiver reads the memory.
    pub fn check(self: *Lift, t: ValType, at: u32) Error!void {
        try self.checkRange(at, abi.sizeOfType(self.registry, t), abi.alignOfType(self.registry, t));
        try self.checkStored(t, at);
    }

    /// Check the value at `at`, whose bytes the caller found to be in memory.
    fn checkStored(self: *Lift, t: ValType, at: u32) Error!void {
        switch (self.shape(t) catch return) {
            .scalar => |scalar| switch (scalar) {
                .char => _ = try checkedChar(self.word(at)),
                .string => _ = try self.checkedString(self.storedPointer(at)),
                .list, .map => _ = try self.checkedList(self.storedPointer(at), null),
                .own, .borrow => |index| if (self.lent != null) {
                    const number = try self.takeHandle(scalar, self.word(at));
                    if (!handles.isDefined(self.registry, index)) return;
                    // The receiver reads the list, and has another number for the resource.
                    // The component cannot use its own one again if it gives it away.
                    if (scalar == .borrow or number == std.math.maxInt(u32)) return error.UnsupportedHandle;
                    std.mem.writeInt(u32, self.memory.?[at..][0..4], abi.encodeResourceWireAbi(number), .little);
                },
                else => {},
            },
            .compound => |def| switch (def) {
                .list => |list| _ = try self.checkedList(self.storedPointer(at), list.element),
                .map => |map| _ = try self.checkedMap(self.storedPointer(at), map),
                .record => |record| try self.checkFields(record.fields, at),
                .tuple => |tuple| try self.checkFields(tuple.fields, at),
                .enum_ => |enumeration| _ = try self.storedCase(at, enumeration.names.len),
                .variant, .option, .result => {
                    const arm = try self.storedArm(def, at);
                    if (arm.type) |payload| try self.checkStored(payload, arm.at);
                },
                else => {},
            },
        }
    }

    fn checkFields(self: *Lift, fields: anytype, start: u32) Error!void {
        var at = start;
        for (fields) |field| {
            at = abi.alignUp(at, abi.alignOfType(self.registry, typeOf(field)));
            try self.checkStored(typeOf(field), at);
            at += abi.sizeOfType(self.registry, typeOf(field));
        }
    }

    /// `element` is null if the type is not known.
    fn checkedList(self: *Lift, list: PtrLen, element: ?ValType) Error!PtrLen {
        const invalid_forms = if (element) |t| self.hasInvalidForms(t) catch null else null;
        if (invalid_forms == null) {
            try self.checkRange(list.ptr, list.len, 1);
            return list;
        }
        const size = @max(1, abi.sizeOfType(self.registry, element.?));
        try self.checkRange(list.ptr, @as(u64, list.len) * size, abi.alignOfType(self.registry, element.?));
        if (invalid_forms.?) {
            try self.spend(@as(u64, list.len) * size);
            for (0..list.len) |i| try self.checkStored(element.?, @intCast(list.ptr + i * size));
        }
        return list;
    }

    fn checkedMap(self: *Lift, map: PtrLen, t: ctypes.MapType) Error!PtrLen {
        const key = self.hasInvalidForms(t.key) catch return self.checkedList(map, null);
        const value = self.hasInvalidForms(t.value) catch return self.checkedList(map, null);
        const entry = abi.mapEntryLayout(self.registry, t);
        try self.checkRange(map.ptr, @as(u64, map.len) * entry.size, entry.alignment);
        if (key or value) {
            try self.spend(@as(u64, map.len) * entry.size);
            for (0..map.len) |i| {
                const at: u32 = @intCast(map.ptr + i * entry.size);
                try self.checkStored(t.key, at);
                try self.checkStored(t.value, at + entry.val_offset);
            }
        }
        return map;
    }

    /// Check a string whose length is in the units of the encoding.
    pub fn checkedString(self: *Lift, string: PtrLen) Error!PtrLen {
        const utf16_tag: u32 = 1 << 31;
        const units: ?u32 = switch (self.encoding) {
            .utf8 => null,
            .utf16 => string.len,
            .latin1_utf16 => if (string.len & utf16_tag != 0) string.len ^ utf16_tag else null,
        };
        const len: usize = if (units) |n| @as(usize, n) * 2 else string.len;
        try self.checkRange(string.ptr, len, if (self.encoding == .utf8) 1 else 2);
        try self.spend(len);
        const bytes = self.memory.?[string.ptr..][0..len];
        if (units != null) {
            if (!validUtf16(bytes)) return error.InvalidUtf16;
        } else if (self.encoding == .utf8) {
            if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidUtf8;
        }
        return string;
    }

    fn spend(self: *Lift, bytes: u64) error{TooMuchData}!void {
        self.checked += bytes;
        if (self.checked > @max(self.limit, self.memory.?.len)) return error.TooMuchData;
    }

    fn checkRange(self: *const Lift, ptr: u32, len: u64, alignment: u32) Error!void {
        const memory = self.memory orelse return error.MemoryNotAvailable;
        if (ptr % alignment != 0) return error.UnalignedPointer;
        if (ptr + len > memory.len) return error.PointerOutOfBounds;
    }

    /// Whether some bits are no value of type `t`. An error if a part of the type is
    /// not known, and so its size neither.
    fn hasInvalidForms(self: *const Lift, t: ValType) error{InvalidTypeIndex}!bool {
        return switch (try self.shape(t)) {
            .scalar => |scalar| switch (scalar) {
                .char, .string, .list, .map, .own, .borrow => true,
                else => false,
            },
            .compound => |def| switch (def) {
                .record => |record| self.anyInvalidForms(record.fields),
                .tuple => |tuple| self.anyInvalidForms(tuple.fields),
                .variant => |variant| blk: {
                    for (variant.cases) |case| if (case.type) |payload| {
                        _ = try self.hasInvalidForms(payload);
                    };
                    break :blk true;
                },
                .option => |option| if (self.hasInvalidForms(option.inner)) |_| true else |err| err,
                .result => |result| blk: {
                    for ([_]?ValType{ result.ok, result.err }) |arm| if (arm) |payload| {
                        _ = try self.hasInvalidForms(payload);
                    };
                    break :blk true;
                },
                .flags => false,
                else => true,
            },
        };
    }

    fn anyInvalidForms(self: *const Lift, fields: anytype) error{InvalidTypeIndex}!bool {
        var any = false;
        for (fields) |field| any = try self.hasInvalidForms(typeOf(field)) or any;
        return any;
    }

    fn shape(self: *const Lift, t: ValType) error{InvalidTypeIndex}!Shape {
        const index = switch (t) {
            .record, .variant, .list, .map, .tuple, .flags, .enum_, .option, .result, .type_idx => |index| index,
            else => return .{ .scalar = t },
        };
        const def = self.registry.get(index) orelse return switch (t) {
            .list, .map => .{ .scalar = t },
            else => error.InvalidTypeIndex,
        };
        return switch (def) {
            .val => |inner| self.shape(inner),
            .resource => .{ .scalar = .{ .own = index } },
            .func, .component, .instance => error.InvalidTypeIndex,
            else => .{ .compound = def },
        };
    }

    /// The case of the variant, option or result at `at`, with its payload.
    fn storedArm(self: *const Lift, def: ctypes.TypeDef, at: u32) Error!struct { case: u32, type: ?ValType, at: u32 } {
        var buffer: [2]?ValType = undefined;
        const case, const payload, const count = switch (def) {
            .variant => |variant| blk: {
                const case = try self.storedCase(at, variant.cases.len);
                break :blk .{ case, variant.cases[case].type, variant.cases.len };
            },
            .option => |option| blk: {
                buffer = .{ null, option.inner };
                const case = try self.storedCase(at, 2);
                break :blk .{ case, buffer[case], 2 };
            },
            .result => |result| blk: {
                buffer = .{ result.ok, result.err };
                const case = try self.storedCase(at, 2);
                break :blk .{ case, buffer[case], 2 };
            },
            else => unreachable,
        };
        var alignment: u32 = 1;
        if (def == .variant) {
            for (def.variant.cases) |other| if (other.type) |t| {
                alignment = @max(alignment, abi.alignOfType(self.registry, t));
            };
        } else for (buffer) |other| if (other) |t| {
            alignment = @max(alignment, abi.alignOfType(self.registry, t));
        };
        return .{ .case = case, .type = payload, .at = abi.alignUp(at + abi.discriminantSize(count), alignment) };
    }

    fn storedCase(self: *const Lift, at: u32, count: usize) Error!u32 {
        const bytes = self.memory.?[at..];
        return checkedCase(switch (abi.discriminantSize(count)) {
            1 => bytes[0],
            2 => std.mem.readInt(u16, bytes[0..2], .little),
            else => std.mem.readInt(u32, bytes[0..4], .little),
        }, count);
    }

    fn storedPointer(self: *const Lift, at: u32) PtrLen {
        return .{ .ptr = self.word(at), .len = self.word(at + 4) };
    }

    fn word(self: *const Lift, at: u32) u32 {
        return std.mem.readInt(u32, self.memory.?[at..][0..4], .little);
    }
};

/// Whether a stored value of type `t` can have bits that do not belong to it.
pub fn hasUnusedBits(registry: abi.TypeRegistry, t: ValType) bool {
    if (t == .bool) return true;
    return switch (registry.resolve(t) orelse return false) {
        .val => |inner| hasUnusedBits(registry, inner),
        .flags => |flags| flags.names.len != 8 and flags.names.len != 16 and flags.names.len % 32 != 0,
        .record => |record| for (record.fields) |field| {
            if (hasUnusedBits(registry, field.type)) break true;
        } else false,
        .tuple => |tuple| for (tuple.fields) |field| {
            if (hasUnusedBits(registry, field)) break true;
        } else false,
        .variant => |variant| for (variant.cases) |case| {
            if (case.type) |payload| if (hasUnusedBits(registry, payload)) break true;
        } else false,
        .option => |option| hasUnusedBits(registry, option.inner),
        .result => |result| (result.ok != null and hasUnusedBits(registry, result.ok.?)) or
            (result.err != null and hasUnusedBits(registry, result.err.?)),
        else => false,
    };
}

fn pointer(lanes: []const u64) PtrLen {
    return .{ .ptr = @truncate(lanes[0]), .len = @truncate(lanes[1]) };
}

fn typeOf(field: anytype) ValType {
    return if (@TypeOf(field) == ctypes.Field) field.type else field;
}

fn checkedCase(case: u32, count: usize) error{InvalidDiscriminant}!u32 {
    return if (case < count) case else error.InvalidDiscriminant;
}

fn checkedChar(char: u32) error{InvalidChar}!u32 {
    return if (char < 0xD800 or (char > 0xDFFF and char < 0x110000)) char else error.InvalidChar;
}

fn validUtf16(bytes: []const u8) bool {
    var i: usize = 0;
    while (i < bytes.len) : (i += 2) {
        const unit = std.mem.readInt(u16, bytes[i..][0..2], .little);
        if (unit & 0xF800 != 0xD800) continue;
        if (unit >= 0xDC00 or bytes.len - i < 4) return false;
        i += 2;
        if (std.mem.readInt(u16, bytes[i..][0..2], .little) & 0xFC00 != 0xDC00) return false;
    }
    return true;
}

test "Lift.flat: variant cases of different width share their lanes" {
    const types = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &.{ .{ .name = "a", .type = .u32 }, .{ .name = "b", .type = .char } } } },
        .{ .record = .{ .fields = &.{ .{ .name = "a", .type = .f64 }, .{ .name = "b", .type = .f32 } } } },
        .{ .variant = .{ .cases = &.{ .{ .name = "narrow", .type = .{ .record = 0 } }, .{ .name = "wide", .type = .{ .type_idx = 1 } } } } },
        .{ .record = .{ .fields = &.{ .{ .name = "v", .type = .{ .variant = 2 } }, .{ .name = "end", .type = .s64 } } } },
    };
    var lift = Lift{ .registry = .fromTypes(&types), .memory = null, .allocator = std.testing.allocator };
    for ([_]u64{ 0, 1 }) |case| {
        const lanes = [_]u64{ case, 0x4000_0000_0000_0041, 0x42, @bitCast(@as(i64, -5)) };
        const value = try lift.flat(.{ .record = 3 }, &lanes);
        defer value.deinit(std.testing.allocator);
        try std.testing.expectEqual(-5, value.record_val[1].s64);
        const payload = value.record_val[0].variant_val.payload.?.record_val;
        if (case == 0) {
            try std.testing.expectEqual(0x41, payload[0].u32);
            try std.testing.expectEqual(0x42, payload[1].u32);
        } else {
            try std.testing.expectEqual(lanes[1], payload[0].f64);
            try std.testing.expectEqual(0x42, payload[1].f32);
        }
    }
    try std.testing.expectError(error.InvalidDiscriminant, lift.flat(.{ .record = 3 }, &.{ 2, 0, 0, 0 }));
    try std.testing.expectError(error.InvalidChar, lift.flat(.{ .record = 3 }, &.{ 0, 0, 0x110000, 0 }));
}

test "Lift: strings" {
    const Case = struct { ctypes.StringEncoding, []const u8, u32, ?Error };
    const tag: u32 = 1 << 31;
    for ([_]Case{
        .{ .utf8, "\u{e9}\u{10ffff}\u{d7ff}", 9, null },
        .{ .utf8, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\xff", 65, error.InvalidUtf8 },
        .{ .utf8, "\xed\xa0\x80", 3, error.InvalidUtf8 }, // U+D800
        .{ .utf8, "\xc0\x80", 2, error.InvalidUtf8 }, // overlong
        .{ .utf8, "\xf4\x90\x80\x80", 4, error.InvalidUtf8 }, // U+110000
        .{ .utf8, "\u{e9}", 1, error.InvalidUtf8 },
        .{ .utf16, "a\x00\x3d\xd8\x00\xde", 3, null },
        .{ .utf16, "a\x00\x3d\xd8", 2, error.InvalidUtf16 },
        .{ .utf16, "\x3d\xd8a\x00", 2, error.InvalidUtf16 },
        .{ .utf16, "\x00\xde\x3d\xd8", 2, error.InvalidUtf16 },
        .{ .latin1_utf16, "\xff\x00\x80", 3, null },
        .{ .latin1_utf16, "\x3d\xd8\x00\xde", 2 | tag, null },
        .{ .latin1_utf16, "\x00\xde", 1 | tag, error.InvalidUtf16 },
    }, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var buffer: [80]u8 = undefined;
        const memory = buffer[0..case[1].len];
        @memcpy(memory, case[1]);
        var lift = Lift{ .registry = .fromTypes(&.{}), .memory = memory, .encoding = case[0], .allocator = std.testing.failing_allocator };
        const string = lift.flat(.string, &.{ 0, case[2] });
        if (case[3]) |err| {
            try std.testing.expectError(err, string);
        } else {
            try std.testing.expectEqual(case[2], (try string).string.len);
        }
        // The memory has as many bytes, and an empty string has a pointer too.
        try std.testing.expectError(error.PointerOutOfBounds, lift.flat(.string, &.{ 2, memory.len }));
        try std.testing.expectError(error.PointerOutOfBounds, lift.flat(.string, &.{ 1024, 0 }));
        if (case[0] != .utf8) try std.testing.expectError(error.UnalignedPointer, lift.flat(.string, &.{ 1, 0 }));
    }
}

test "Lift: a list cannot make the host read its memory again and again" {
    const strings = 8;
    var memory: [strings * 8 + 192]u8 = @splat('a');
    for (0..strings) |i| {
        std.mem.writeInt(u32, memory[i * 8 ..][0..4], strings * 8, .little);
        std.mem.writeInt(u32, memory[i * 8 + 4 ..][0..4], 192, .little);
    }
    const types = [_]ctypes.TypeDef{.{ .list = .{ .element = .string } }};
    for ([_]u64{ 1, strings }) |len| {
        var lift = Lift{ .registry = .fromTypes(&types), .memory = &memory, .allocator = std.testing.failing_allocator, .limit = 0 };
        const list = lift.flat(.{ .list = 0 }, &.{ 0, len });
        if (len == 1) _ = try list else try std.testing.expectError(error.TooMuchData, list);
    }
}
