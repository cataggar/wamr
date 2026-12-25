//! Moves the values of a call from the memory of one component to that of another.
//!
//! Strings and lists are pointers. The receiver allocates memory with the `realloc`
//! option of its side of the call, gets a copy there, and strings in its own encoding.
//! The lift checked the whole value, also the strings and lists inside lists, and the
//! copy follows it before other guest code of the source runs. The pointers inside a
//! list are read from memory again here, so each range and its alignment are checked
//! where they are read. Text that is converted is checked while it is read; bytes that
//! are copied are checked again only if the source can have changed since the lift
//! (`Transfer.changes`).

const std = @import("std");
const abi = @import("canonical_abi.zig");
const core_types = @import("../runtime/common/types.zig");
const ctypes = @import("types.zig");
const lift = @import("lift.zig");
const ComponentInstance = @import("instance.zig").ComponentInstance;

const Allocator = std.mem.Allocator;
const InterfaceValue = abi.InterfaceValue;
const PtrLen = InterfaceValue.PtrLen;
const TypeRegistry = abi.TypeRegistry;
const ValType = ctypes.ValType;

/// The canonical options of one side of a call.
pub const Side = struct {
    inst: *ComponentInstance,
    memory: ?*core_types.MemoryInstance = null,
    realloc: ?ComponentInstance.ReallocTarget = null,
    encoding: ctypes.StringEncoding = .utf8,
    host: ?*HostMemory = null,

    /// Guest code can move the memory, so nobody keeps the result across `alloc`.
    fn bytes(self: *const Side) error{MemoryNotAvailable}![]u8 {
        if (self.host) |host| return host.memory.data;
        if (self.inst.test_mem) |memory| return memory.buffer;
        const memory = self.memory orelse self.inst.resolveTopLevelMemory(0) orelse return error.MemoryNotAvailable;
        return memory.bytes();
    }

    fn alloc(self: *const Side, size: u32, alignment: u32) error{ MemoryNotAvailable, ReallocFailed }!u32 {
        const ptr = (if (self.host) |memory| memory.alloc(size, alignment) else self.inst.allocGuest(self.realloc, size, alignment)) orelse
            return error.ReallocFailed;
        if (ptr % alignment != 0 or @as(u64, ptr) + size > (try self.bytes()).len) return error.ReallocFailed;
        return ptr;
    }

    /// The memory that `bytes` reads. Unlike its address, it is known while it is empty.
    fn identity(self: *const Side) ?*const anyopaque {
        if (self.host) |host| return &host.memory;
        if (self.inst.test_mem) |memory| return memory;
        return self.memory orelse self.inst.resolveTopLevelMemory(0);
    }

    fn shared(self: *const Side) bool {
        if (self.host != null or self.inst.test_mem != null) return false;
        const memory = self.memory orelse self.inst.resolveTopLevelMemory(0) orelse return false;
        return memory.memory_type.is_shared;
    }
};

/// A range of the source that is read, and the ranges that contain it.
const Reading = struct {
    ptr: u32,
    len: u64,
    outer: ?*const Reading,

    fn overlaps(self: *const Reading, ptr: u32, len: u64) bool {
        var at: ?*const Reading = self;
        while (at) |r| : (at = r.outer) {
            if (len != 0 and r.len != 0 and ptr < r.ptr + r.len and r.ptr < ptr + len) return true;
        }
        return false;
    }
};

pub const Transfer = struct {
    from: Side,
    to: Side,
    registry: TypeRegistry,
    /// An arena that lives as long as the values for the receiver.
    arena: Allocator,
    same_memory: bool,
    /// Whether the source can differ from what was lifted: another thread can write a
    /// shared memory, and `realloc` the memory of its own component.
    changes: bool,
    /// The lists of the source whose elements are being read.
    reading: ?*const Reading = null,

    pub fn init(from: Side, to: Side, registry: TypeRegistry, arena: Allocator) Transfer {
        // The results of a call are moved by a transfer that is made before the callee
        // runs, whose memory can then still be empty.
        const source = from.identity();
        const target = to.identity();
        const same_memory = source != null and target != null and source.? == target.?;
        return .{ .from = from, .to = to, .registry = registry, .arena = arena, .same_memory = same_memory, .changes = same_memory or from.shared() };
    }

    /// The same value for the receiver. It can share parts with `old`.
    pub fn value(self: *const Transfer, t: ValType, old: InterfaceValue) anyerror!InterfaceValue {
        // Without a walk of the type.
        if (t == .string) return .{ .string = try self.string(if (old == .string) old.string else return error.InvalidValue) };
        if (!hasPointers(self.registry, t)) return old;
        switch (try self.resolve(t)) {
            .string => return .{ .string = try self.string(if (old == .string) old.string else return error.InvalidValue) },
            .list => |element| return .{ .list = try self.list(if (old == .list) old.list else return error.InvalidValue, element) },
            .map => |map| {
                const pairs = switch (old) {
                    .map, .list => |pair| pair,
                    else => return error.InvalidValue,
                };
                return .{ .map = try self.entries(pairs, map) };
            },
            .fields => |types| {
                const values = switch (old) {
                    .record_val, .tuple_val => |values| values,
                    else => return error.InvalidValue,
                };
                if (values.len != types.len()) return error.InvalidValue;
                const new = try self.arena.alloc(InterfaceValue, values.len);
                for (values, new, 0..) |field, *out, i| out.* = try self.value(types.at(i), field);
                return if (old == .record_val) .{ .record_val = new } else .{ .tuple_val = new };
            },
            .cases => |def| switch (old) {
                .variant_val => |v| {
                    if (def != .variant or v.discriminant >= def.variant.cases.len) return error.InvalidValue;
                    const new = try self.payload(def.variant.cases[v.discriminant].type, v.payload);
                    return .{ .variant_val = .{ .discriminant = v.discriminant, .payload = new } };
                },
                .option_val => |o| {
                    if (def != .option) return error.InvalidValue;
                    const new = try self.payload(if (o.is_some) def.option.inner else null, o.payload);
                    return .{ .option_val = .{ .is_some = o.is_some, .payload = new } };
                },
                .result_val => |r| {
                    if (def != .result) return error.InvalidValue;
                    const new = try self.payload(if (r.is_ok) def.result.ok else def.result.err, r.payload);
                    return .{ .result_val = .{ .is_ok = r.is_ok, .payload = new } };
                },
                else => return old,
            },
        }
    }

    /// Make `current` the same value for the receiver, in place: its parts stay where
    /// they are, and belong to whoever owns `current`.
    pub fn update(self: *const Transfer, t: ValType, current: *InterfaceValue) anyerror!void {
        if (t != .string and !hasPointers(self.registry, t)) return;
        switch (try self.resolve(t)) {
            .string, .list, .map => current.* = try self.value(t, current.*),
            .fields => |types| {
                const values = switch (current.*) {
                    .record_val, .tuple_val => |values| values,
                    else => return error.InvalidValue,
                };
                if (values.len != types.len()) return error.InvalidValue;
                for (values, 0..) |*field, i| try self.update(types.at(i), @constCast(field));
            },
            .cases => |def| {
                const case: ?ValType, const present = switch (current.*) {
                    .variant_val => |v| .{ if (def == .variant and v.discriminant < def.variant.cases.len) def.variant.cases[v.discriminant].type else return error.InvalidValue, v.payload },
                    .option_val => |o| .{ if (def == .option) (if (o.is_some) def.option.inner else null) else return error.InvalidValue, o.payload },
                    .result_val => |r| .{ if (def == .result) (if (r.is_ok) def.result.ok else def.result.err) else return error.InvalidValue, r.payload },
                    else => return,
                };
                if (case) |inner| if (present) |part| try self.update(inner, @constCast(part));
            },
        }
    }

    fn payload(self: *const Transfer, t: ?ValType, old: ?*const InterfaceValue) anyerror!?*const InterfaceValue {
        const present = old orelse return null;
        const new = try self.arena.create(InterfaceValue);
        new.* = try self.value(t orelse return null, present.*);
        return new;
    }

    const Fields = union(enum) {
        record: []const ctypes.Field,
        tuple: []const ValType,

        fn len(self: Fields) usize {
            return switch (self) {
                inline else => |types| types.len,
            };
        }

        fn at(self: Fields, i: usize) ValType {
            return switch (self) {
                .record => |types| types[i].type,
                .tuple => |types| types[i],
            };
        }
    };

    /// The shapes of types with pointers.
    const Shape = union(enum) { string, list: ValType, map: ctypes.MapType, fields: Fields, cases: ctypes.TypeDef };

    fn resolve(self: *const Transfer, t: ValType) error{InvalidTypeIndex}!Shape {
        if (t == .string) return .string;
        const def = self.registry.resolve(t) orelse return error.InvalidTypeIndex;
        return switch (def) {
            .val => |inner| self.resolve(inner),
            .list => |l| .{ .list = l.element },
            .map => |map| .{ .map = map },
            .record => |record| .{ .fields = .{ .record = record.fields } },
            .tuple => |tuple| .{ .fields = .{ .tuple = tuple.fields } },
            .variant, .option, .result => .{ .cases = def },
            else => error.InvalidTypeIndex,
        };
    }

    fn list(self: *const Transfer, old: PtrLen, element: ValType) anyerror!PtrLen {
        const size = abi.sizeOfType(self.registry, element);
        const alignment = abi.alignOfType(self.registry, element);
        const total = std.math.mul(u32, old.len, size) catch return error.PointerOutOfBounds;
        _ = try range(try self.from.bytes(), old.ptr, total, alignment);
        const source: Reading = .{ .ptr = old.ptr, .len = total, .outer = self.reading };
        const ptr = try self.alloc(&source, total, alignment);
        const recheck = self.changes;
        if (self.copiesAsBytes(element)) {
            @memcpy((try self.to.bytes())[ptr..][0..total], try range(try self.from.bytes(), old.ptr, total, alignment));
            if (recheck) {
                var check = try self.lifted();
                for (0..old.len) |i| try check.check(element, @intCast(ptr + i * size));
            }
        } else {
            var inner = self.*;
            inner.reading = &source;
            for (0..old.len) |i| {
                const at: u32 = @intCast(i * size);
                try inner.stored(element, old.ptr + at, ptr + at, recheck);
            }
        }
        return .{ .ptr = ptr, .len = old.len };
    }

    fn entries(self: *const Transfer, old: PtrLen, map: ctypes.MapType) anyerror!PtrLen {
        const layout = abi.mapEntryLayout(self.registry, map);
        const total = std.math.mul(u32, old.len, layout.size) catch return error.PointerOutOfBounds;
        _ = try range(try self.from.bytes(), old.ptr, total, layout.alignment);
        const source: Reading = .{ .ptr = old.ptr, .len = total, .outer = self.reading };
        const ptr = try self.alloc(&source, total, layout.alignment);
        const recheck = self.changes;
        var inner = self.*;
        inner.reading = &source;
        for (0..old.len) |i| {
            const at: u32 = @intCast(i * layout.size);
            try inner.stored(map.key, old.ptr + at, ptr + at, recheck);
            try inner.stored(map.value, old.ptr + at + layout.val_offset, ptr + at + layout.val_offset, recheck);
        }
        return .{ .ptr = ptr, .len = old.len };
    }

    /// Move the value at `source` to `target`. `recheck` if the source can have changed.
    fn stored(self: *const Transfer, t: ValType, source: u32, target: u32, recheck: bool) anyerror!void {
        const old = try abi.loadValReg(try self.from.bytes(), source, t, self.registry, self.arena);
        if (recheck) try checkChars(old);
        const new = try self.value(t, old);
        try abi.storeValReg(try self.to.bytes(), target, t, new, self.registry);
    }

    /// Memory for the copy of `source`. If both sides have the same memory, it may not
    /// overlap a range of the source that is still read.
    fn alloc(self: *const Transfer, source: *const Reading, size: u32, alignment: u32) anyerror!u32 {
        const ptr = try self.to.alloc(size, alignment);
        if (self.same_memory and source.overlaps(ptr, size)) return error.ReallocFailed;
        return ptr;
    }

    /// A check of values that the receiver has now.
    fn lifted(self: *const Transfer) anyerror!lift.Lift {
        return .{ .registry = self.registry, .memory = try self.to.bytes(), .encoding = self.to.encoding, .allocator = self.arena };
    }

    fn copiesAsBytes(self: *const Transfer, t: ValType) bool {
        return !hasPointers(self.registry, t) and !lift.hasUnusedBits(self.registry, t);
    }

    fn string(self: *const Transfer, old: PtrLen) anyerror!PtrLen {
        // UTF-16 in latin1+utf16 becomes Latin-1 where it fits, so it is converted.
        if (self.from.encoding == self.to.encoding and (self.to.encoding != .latin1_utf16 or old.len & abi.LATIN1_UTF16_TAG == 0)) {
            // The bytes as they are, with the same length and tag. The memory can only
            // grow while `realloc` runs, so the range stays in it.
            const size = try stringSize((try self.text(old)).bytes.len);
            const read: Reading = .{ .ptr = old.ptr, .len = size, .outer = self.reading };
            const ptr = try self.alloc(&read, size, if (self.to.encoding == .utf8) 1 else 2);
            @memcpy((try self.to.bytes())[ptr..][0..size], (try self.from.bytes())[old.ptr..][0..size]);
            const new: PtrLen = .{ .ptr = ptr, .len = old.len };
            if (self.changes) {
                var check = try self.lifted();
                _ = try check.checkedString(new);
            }
            return new;
        }
        const target: Text.Form = switch (self.to.encoding) {
            .utf8 => .utf8,
            .utf16 => .utf16,
            .latin1_utf16 => if (try (try self.text(old)).fitsLatin1()) .latin1 else .utf16,
        };
        const size = try stringSize(try (try self.text(old)).sizeIn(target));
        const read: Reading = .{ .ptr = old.ptr, .len = (try self.text(old)).bytes.len, .outer = self.reading };
        const ptr = try self.alloc(&read, size, if (self.to.encoding == .utf8) 1 else 2);
        const source = try self.text(old);
        try source.write(target, (try self.to.bytes())[ptr..][0..size]);
        const units: u32 = if (target == .utf16) size / 2 else size;
        const tag: u32 = if (self.to.encoding == .latin1_utf16 and target == .utf16) abi.LATIN1_UTF16_TAG else 0;
        const new: PtrLen = .{ .ptr = ptr, .len = units | tag };
        // A conversion checks the text while it reads it; a copy takes the bytes as they are.
        if (target == source.form and self.changes) {
            var check = try self.lifted();
            _ = try check.checkedString(new);
        }
        return new;
    }

    fn text(self: *const Transfer, pair: PtrLen) error{ MemoryNotAvailable, PointerOutOfBounds, UnalignedPointer }!Text {
        return Text.of(try self.from.bytes(), pair, self.from.encoding);
    }
};

/// The canonical ABI refuses a string of more than 2^31 - 1 bytes.
fn stringSize(size: u64) error{TooMuchData}!u32 {
    return if (size > std.math.maxInt(i32)) error.TooMuchData else @intCast(size);
}

/// The `size` bytes at `ptr`, if all of them are in `memory` and `ptr` is aligned.
fn range(memory: []u8, ptr: u32, size: u64, alignment: u32) error{ PointerOutOfBounds, UnalignedPointer }![]u8 {
    if (ptr % alignment != 0) return error.UnalignedPointer;
    if (ptr > memory.len or size > memory.len - ptr) return error.PointerOutOfBounds;
    return memory[ptr..][0..@intCast(size)];
}

/// The chars in a value that was read again. `loadValReg` checks the cases.
fn checkChars(value: InterfaceValue) error{InvalidChar}!void {
    switch (value) {
        .char => |c| if (c >= 0x110000 or (c >= 0xd800 and c <= 0xdfff)) return error.InvalidChar,
        .record_val, .tuple_val => |fields| for (fields) |field| try checkChars(field),
        inline .variant_val, .option_val, .result_val => |arm| if (arm.payload) |payload| try checkChars(payload.*),
        else => {},
    }
}

/// The memory that a host function gets instead of that of its caller. Host functions
/// read and write strings in UTF-8, so a caller with another encoding needs copies.
pub const HostMemory = struct {
    memory: core_types.MemoryInstance = .{ .memory_type = .{ .limits = .{ .min = 0 } }, .data = &.{}, .current_pages = 0, .max_pages = 0 },
    used: u32 = 8,
    allocator: Allocator,

    pub fn deinit(self: *HostMemory) void {
        self.allocator.free(self.memory.data);
    }

    pub fn side(self: *HostMemory, inst: *ComponentInstance) Side {
        return .{ .inst = inst, .memory = &self.memory, .host = self };
    }

    pub fn alloc(self: *HostMemory, size: u32, alignment: u32) ?u32 {
        const at = std.mem.alignForward(u64, self.used, @max(alignment, 1));
        const end = std.math.cast(u32, at + size) orelse return null;
        if (end > self.memory.data.len) {
            const capacity = @max(end, @min(self.memory.data.len * 2, std.math.maxInt(u32)), 1024);
            self.memory.data = self.allocator.realloc(self.memory.data, capacity) catch return null;
        }
        self.used = end;
        return @intCast(at);
    }
};

/// The memory of the call to a host function.
pub fn callMemory(inst: *const ComponentInstance) ?*core_types.MemoryInstance {
    if (inst.activeCanonLowerCallCtx()) |options| if (options.memory) |memory| return memory;
    return inst.canonicalMemory();
}

/// A string in the memory of a component. Its range and alignment are checked when it is
/// read, and its text while it is converted: the source can have changed since the lift.
const Text = struct {
    const Form = enum { utf8, utf16, latin1 };

    bytes: []const u8,
    form: Form,

    fn of(memory: []u8, string: PtrLen, encoding: ctypes.StringEncoding) error{ PointerOutOfBounds, UnalignedPointer }!Text {
        const form: Form = switch (encoding) {
            .utf8 => .utf8,
            .utf16 => .utf16,
            .latin1_utf16 => if (string.len & abi.LATIN1_UTF16_TAG != 0) .utf16 else .latin1,
        };
        const units: u64 = if (encoding == .latin1_utf16) string.len & ~abi.LATIN1_UTF16_TAG else string.len;
        const width: u32 = if (form == .utf16) 2 else 1;
        return .{ .bytes = try range(memory, string.ptr, units * width, if (encoding == .utf8) 1 else 2), .form = form };
    }

    fn next(self: Text, at: *usize) error{InvalidString}!?u21 {
        const rest = self.bytes[at.*..];
        if (rest.len == 0) return null;
        switch (self.form) {
            .latin1 => {
                at.* += 1;
                return rest[0];
            },
            .utf8 => {
                const len = std.unicode.utf8ByteSequenceLength(rest[0]) catch return error.InvalidString;
                if (len > rest.len) return error.InvalidString;
                at.* += len;
                return std.unicode.utf8Decode(rest[0..len]) catch error.InvalidString;
            },
            .utf16 => {
                const high = std.mem.readInt(u16, rest[0..2], .little);
                at.* += 2;
                if (std.unicode.utf16IsLowSurrogate(high)) return error.InvalidString;
                if (!std.unicode.utf16IsHighSurrogate(high)) return high;
                if (rest.len < 4) return error.InvalidString;
                at.* += 2;
                return std.unicode.utf16DecodeSurrogatePair(&.{ high, std.mem.readInt(u16, rest[2..4], .little) }) catch error.InvalidString;
            },
        }
    }

    fn fitsLatin1(self: Text) error{InvalidString}!bool {
        if (self.form == .latin1) return true;
        var at: usize = 0;
        while (try self.next(&at)) |c| if (c > 0xff) return false;
        return true;
    }

    fn sizeIn(self: Text, form: Form) error{InvalidString}!usize {
        if (form == self.form) return self.bytes.len;
        var size: usize = 0;
        var at: usize = 0;
        while (try self.next(&at)) |c| size += try sizeOf(c, form);
        return size;
    }

    fn sizeOf(c: u21, form: Form) error{InvalidString}!usize {
        return switch (form) {
            .latin1 => 1,
            .utf8 => std.unicode.utf8CodepointSequenceLength(c) catch error.InvalidString,
            .utf16 => if (c >= 0x10000) 4 else 2,
        };
    }

    fn write(self: Text, form: Form, target: []u8) error{InvalidString}!void {
        if (form == self.form) return @memcpy(target, self.bytes);
        var used: usize = 0;
        var at: usize = 0;
        while (try self.next(&at)) |c| {
            const size = try sizeOf(c, form);
            if (size > target.len - used) return error.InvalidString;
            const out = target[used..][0..size];
            used += size;
            switch (form) {
                .latin1 => out[0] = std.math.cast(u8, c) orelse return error.InvalidString,
                .utf8 => _ = std.unicode.utf8Encode(c, out) catch return error.InvalidString,
                .utf16 => if (c >= 0x10000) {
                    std.mem.writeInt(u16, out[0..2], @intCast(0xd800 + (c - 0x10000 >> 10)), .little);
                    std.mem.writeInt(u16, out[2..4], @intCast(0xdc00 + (c & 0x3ff)), .little);
                } else std.mem.writeInt(u16, out[0..2], @intCast(c), .little),
            }
        }
        if (used != target.len) return error.InvalidString;
    }
};

/// Whether values of type `t` contain a string, list or map.
pub fn hasPointers(registry: TypeRegistry, t: ValType) bool {
    return contains(registry, t, .pointers);
}

pub fn hasStrings(registry: TypeRegistry, types: []const ValType) bool {
    return for (types) |t| {
        if (contains(registry, t, .strings)) break true;
    } else false;
}

fn contains(registry: TypeRegistry, t: ValType, comptime what: enum { pointers, strings }) bool {
    if (t == .string) return true;
    if (what == .pointers and (t == .list or t == .map)) return true;
    return switch (registry.resolve(t) orelse return false) {
        .val => |inner| contains(registry, inner, what),
        .list => |list| what == .pointers or contains(registry, list.element, what),
        .map => |map| what == .pointers or contains(registry, map.key, what) or contains(registry, map.value, what),
        .record => |record| for (record.fields) |field| {
            if (contains(registry, field.type, what)) break true;
        } else false,
        .tuple => |tuple| for (tuple.fields) |field| {
            if (contains(registry, field, what)) break true;
        } else false,
        .variant => |variant| for (variant.cases) |case| {
            if (case.type) |inner| if (contains(registry, inner, what)) break true;
        } else false,
        .option => |option| contains(registry, option.inner, what),
        .result => |result| for ([_]?ValType{ result.ok, result.err }) |arm| {
            if (arm) |inner| if (contains(registry, inner, what)) break true;
        } else false,
        else => false,
    };
}

test "Transfer: a map with strings" {
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const registry = TypeRegistry.fromTypes(&.{.{ .map = .{ .key = .string, .value = .u8 } }});
    var source: HostMemory = .{ .allocator = testing.allocator };
    defer source.deinit();
    var target: HostMemory = .{ .allocator = testing.allocator };
    defer target.deinit();
    var from = source.side(undefined);
    from.encoding = .utf16;
    const text = source.alloc(4, 2).?;
    const entries = source.alloc(24, 4).?;
    @memcpy(source.memory.data[text..][0..4], "\xe9\x00b\x00");
    for ([_]InterfaceValue.PtrLen{ .{ .ptr = text, .len = 2 }, .{ .ptr = text + 2, .len = 1 } }, 0..) |key, i| {
        const at: u32 = @intCast(entries + i * 12);
        try abi.storeValReg(source.memory.data, at, .string, .{ .string = key }, registry);
        source.memory.data[at + 8] = @intCast(i + 5);
    }
    const transfer: Transfer = .init(from, target.side(undefined), registry, arena.allocator());
    // The memory of the receiver moves when the keys arrive.
    _ = target.alloc(1000 - 24, 1).?;
    const map = (try transfer.value(.{ .map = 0 }, .{ .map = .{ .ptr = entries, .len = 2 } })).map;
    try testing.expectEqual(2, map.len);
    for ([_][]const u8{ "\u{e9}b", "b" }, 0..) |key, i| {
        const at: u32 = @intCast(map.ptr + i * 12);
        const found = (try abi.loadValReg(target.memory.data, at, .string, registry, arena.allocator())).string;
        try testing.expectEqualStrings(key, target.memory.data[found.ptr..][0..found.len]);
        try testing.expectEqual(i + 5, target.memory.data[at + 8]);
    }
}

test "Transfer: results change in place, and their owner frees them" {
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const registry = TypeRegistry.fromTypes(&.{
        .{ .option = .{ .inner = .string } },
        .{ .record = .{ .fields = &.{ .{ .name = "a", .type = .{ .option = 0 } }, .{ .name = "b", .type = .u32 } } } },
    });
    var source: HostMemory = .{ .allocator = testing.allocator };
    defer source.deinit();
    var target: HostMemory = .{ .allocator = testing.allocator };
    defer target.deinit();
    var from = source.side(undefined);
    from.encoding = .utf16;
    const text = source.alloc(4, 2).?;
    @memcpy(source.memory.data[text..][0..4], "h\x00i\x00");
    // As a host function or a lift makes it: every part from `allocator`.
    const gpa = testing.allocator;
    const inner = try gpa.create(InterfaceValue);
    inner.* = .{ .string = .{ .ptr = text, .len = 2 } };
    const fields = try gpa.alloc(InterfaceValue, 2);
    fields[0] = .{ .option_val = .{ .is_some = true, .payload = inner } };
    fields[1] = .{ .u32 = 7 };
    var value: InterfaceValue = .{ .record_val = fields };
    defer value.deinit(gpa);
    const transfer: Transfer = .init(from, target.side(undefined), registry, arena.allocator());
    try transfer.update(.{ .record = 1 }, &value);
    try testing.expectEqual(fields.ptr, value.record_val.ptr);
    const moved = value.record_val[0].option_val.payload.?.string;
    try testing.expectEqualStrings("hi", target.memory.data[moved.ptr..][0..moved.len]);
    try testing.expectEqual(7, value.record_val[1].u32);
}

test "Transfer: a pointer in a list that leaves the memory is an error" {
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const registry = TypeRegistry.fromTypes(&.{
        .{ .list = .{ .element = .string } },
        .{ .list = .{ .element = .{ .list = 2 } } },
        .{ .list = .{ .element = .u8 } },
    });
    var source: HostMemory = .{ .allocator = testing.allocator };
    defer source.deinit();
    var target: HostMemory = .{ .allocator = testing.allocator };
    defer target.deinit();
    const transfer: Transfer = .init(source.side(undefined), target.side(undefined), registry, arena.allocator());
    const items = source.alloc(8, 4).?;
    const end: u32 = @intCast(source.memory.data.len);
    // Another thread can write any pointer into the list after it was lifted.
    for ([_]PtrLen{ .{ .ptr = end - 2, .len = 3 }, .{ .ptr = end + 1, .len = 0 }, .{ .ptr = 0xffff_fff0, .len = 0x20 } }) |outside| {
        // A string and a `list<u8>` have the same layout.
        try abi.storeValReg(source.memory.data, items, .string, .{ .string = outside }, registry);
        for ([_]ValType{ .{ .list = 0 }, .{ .list = 1 } }) |t|
            try testing.expectError(error.PointerOutOfBounds, transfer.value(t, .{ .list = .{ .ptr = items, .len = 1 } }));
    }
}

test "Transfer: a value of another kind than its type is an error" {
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const registry = TypeRegistry.fromTypes(&.{
        .{ .list = .{ .element = .string } },
        .{ .map = .{ .key = .string, .value = .u8 } },
    });
    var source: HostMemory = .{ .allocator = testing.allocator };
    defer source.deinit();
    var target: HostMemory = .{ .allocator = testing.allocator };
    defer target.deinit();
    const transfer: Transfer = .init(source.side(undefined), target.side(undefined), registry, arena.allocator());
    const empty: PtrLen = .{ .ptr = 0, .len = 0 };
    for ([_]struct { ValType, InterfaceValue }{
        .{ .string, .{ .list = empty } },
        .{ .{ .list = 0 }, .{ .string = empty } },
        .{ .{ .map = 1 }, .{ .string = empty } },
        .{ .{ .map = 1 }, .{ .u32 = 0 } },
    }) |wrong| try testing.expectError(error.InvalidValue, transfer.value(wrong[0], wrong[1]));
}

test "Transfer: text and pointers that changed since the lift are errors" {
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const registry = TypeRegistry.fromTypes(&.{
        .{ .list = .{ .element = .string } },
        .{ .list = .{ .element = .{ .list = 2 } } },
        .{ .list = .{ .element = .u32 } },
        .{ .list = .{ .element = .char } },
    });
    var source: HostMemory = .{ .allocator = testing.allocator };
    defer source.deinit();
    var target: HostMemory = .{ .allocator = testing.allocator };
    defer target.deinit();
    const items = source.alloc(8, 4).?;
    const text = source.alloc(8, 4).?;
    const outer: InterfaceValue = .{ .list = .{ .ptr = items, .len = 1 } };
    var utf16 = source.side(undefined);
    utf16.encoding = .utf16;
    const convert: Transfer = .init(utf16, target.side(undefined), registry, arena.allocator());

    // A low surrogate without a high one before it.
    std.mem.writeInt(u16, source.memory.data[text..][0..2], 0xdc00, .little);
    try abi.storeValReg(source.memory.data, items, .string, .{ .string = .{ .ptr = text, .len = 1 } }, registry);
    try testing.expectError(error.InvalidString, convert.value(.{ .list = 0 }, outer));
    // A UTF-16 string at an odd address, and a `list<u32>` at an address that is not a multiple of 4.
    try abi.storeValReg(source.memory.data, items, .string, .{ .string = .{ .ptr = text + 1, .len = 1 } }, registry);
    try testing.expectError(error.UnalignedPointer, convert.value(.{ .list = 0 }, outer));
    try abi.storeValReg(source.memory.data, items, .{ .list = 2 }, .{ .list = .{ .ptr = text + 2, .len = 1 } }, registry);
    try testing.expectError(error.UnalignedPointer, convert.value(.{ .list = 1 }, outer));

    // Within one memory, a copy of bytes is checked again.
    const same: Transfer = .init(source.side(undefined), source.side(undefined), registry, arena.allocator());
    source.memory.data[text] = 0xff;
    try abi.storeValReg(source.memory.data, items, .string, .{ .string = .{ .ptr = text, .len = 1 } }, registry);
    try testing.expectError(error.InvalidUtf8, same.value(.{ .list = 0 }, outer));
    std.mem.writeInt(u32, source.memory.data[text..][0..4], 0xd800, .little);
    try testing.expectError(error.InvalidChar, same.value(.{ .list = 3 }, .{ .list = .{ .ptr = text, .len = 1 } }));
    // And no copy may overwrite what is still read.
    source.used = text;
    try testing.expectError(error.ReallocFailed, same.value(.{ .list = 2 }, .{ .list = .{ .ptr = text, .len = 2 } }));
}

test "Transfer: a list<u32> and a string for a component without a realloc option" {
    const testing = std.testing;
    const instance = @import("instance.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const component: ctypes.Component = .{
        .core_modules = &.{},
        .core_instances = &.{},
        .core_types = &.{},
        .components = &.{},
        .instances = &.{},
        .aliases = &.{},
        .types = &.{.{ .list = .{ .element = .u32 } }},
        .canons = &.{},
        .imports = &.{},
        .exports = &.{},
    };
    const caller = try instance.instantiate(&component, testing.allocator);
    defer caller.deinit();
    try caller.enableTestMem(testing.allocator, 4096);
    defer caller.disableTestMem();
    const callee = try instance.instantiate(&component, testing.allocator);
    defer callee.deinit();
    try callee.enableTestMem(testing.allocator, 4096);
    defer callee.disableTestMem();
    _ = callee.hostAllocGuest(64, 1).?;

    const values = [_]u32{ 1, 0x2222_2222, 0xffff_ffff };
    const bytes = std.mem.sliceAsBytes(&values);
    const list = caller.hostAllocAndWrite(bytes, 4).?;
    const text = caller.hostAllocAndWrite("abc", 1).?;
    // Without `realloc`, the receiver allocates as it does for a host function.
    const transfer: Transfer = .init(.{ .inst = caller }, .{ .inst = callee }, .init(&component), arena.allocator());
    const copied = (try transfer.value(.{ .list = 0 }, .{ .list = .{ .ptr = list, .len = values.len } })).list;
    try testing.expectEqual(values.len, copied.len);
    try testing.expectEqualSlices(u8, bytes, callee.readGuestBytes(copied.ptr, @intCast(bytes.len)).?);
    const string = (try transfer.value(.string, .{ .string = .{ .ptr = text, .len = 3 } })).string;
    try testing.expectEqualStrings("abc", callee.readGuestBytes(string.ptr, string.len).?);
}

test "Transfer: one memory is the same memory, also while it is still empty" {
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const registry = TypeRegistry.fromTypes(&.{});
    var memory: HostMemory = .{ .allocator = testing.allocator };
    defer memory.deinit();
    // The transfer of the results of a call is made before the callee runs, and the callee
    // can grow its memory from nothing.
    const same: Transfer = .init(memory.side(undefined), memory.side(undefined), registry, arena.allocator());
    const text = memory.alloc(8, 4).?;
    // So a copy is checked again,
    memory.memory.data[text] = 0xff;
    try testing.expectError(error.InvalidUtf8, same.value(.string, .{ .string = .{ .ptr = text, .len = 1 } }));
    // and may not overwrite what it reads.
    memory.memory.data[text] = 'a';
    memory.used = text;
    try testing.expectError(error.ReallocFailed, same.value(.string, .{ .string = .{ .ptr = text, .len = 1 } }));
}

test "Transfer: a string of more than 2^31 - 1 bytes is refused" {
    // 2 GiB of address space that is never written. Windows would commit it.
    if (@sizeOf(usize) < 8 or @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const registry = TypeRegistry.fromTypes(&.{});
    var source: HostMemory = .{ .allocator = std.heap.page_allocator };
    defer source.deinit();
    source.memory.data = std.heap.page_allocator.alloc(u8, 1 << 31) catch return error.SkipZigTest;
    var target: HostMemory = .{ .allocator = testing.allocator };
    defer target.deinit();
    for ([_]struct { ctypes.StringEncoding, u32 }{ .{ .utf8, 1 << 31 }, .{ .utf16, 1 << 30 } }) |case| {
        var from = source.side(undefined);
        from.encoding = case[0];
        var to = target.side(undefined);
        to.encoding = case[0];
        const transfer: Transfer = .init(from, to, registry, arena.allocator());
        try testing.expectError(error.TooMuchData, transfer.value(.string, .{ .string = .{ .ptr = 0, .len = case[1] } }));
        try testing.expectEqual(0, target.memory.data.len);
    }
}
