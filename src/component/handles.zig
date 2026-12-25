//! Which resources a component has a handle for.
//!
//! A component names a resource by a number, and it can use any number. So the host
//! remembers which handles it gave to each component, for which resource type, and whether
//! the component owns the resource or borrows it during a call.
//!
//! Host functions number their resources themselves, and read lists of handles from guest
//! memory. Therefore the guest gets the number of the host plus one (`handleWire`), and
//! resources of two types can have the same number. For a resource type that the component
//! itself defines, `resource.new` makes the number, and the host and other components know
//! the resource by its representation.

const std = @import("std");
const abi = @import("canonical_abi.zig");
const ctypes = @import("types.zig");
const resource_types = @import("resource_types.zig");
const stable_resource = @import("../shared/stable_resource.zig");
const ComponentInstance = @import("instance.zig").ComponentInstance;
const ResourceTable = @import("instance.zig").ResourceTable;

const Allocator = std.mem.Allocator;
const Id = resource_types.Id;
const InterfaceValue = abi.InterfaceValue;
const ValType = ctypes.ValType;

pub const Kind = enum { own, borrow };

pub const Error = error{
    /// The component has no such handle.
    UnknownHandle,
    /// The component has the handle, but of another resource type.
    WrongResourceType,
    /// The component gives a resource away that it only borrows.
    HandleNotOwned,
    /// The component gives a resource away that it lent to the same call.
    HandleLent,
    OutOfMemory,
};

pub const Handles = struct {
    const Mutex = stable_resource.ConditionalMutex(stable_resource.LockRank.resource_registry);
    const Key = struct { resource: Id, number: u32 };
    const Count = struct { owned: u32 = 0, borrowed: u32 = 0, lent: u32 = 0 };
    const Map = std.HashMapUnmanaged(Key, Count, Context, std.hash_map.default_max_load_percentage);
    const Context = struct {
        pub fn hash(_: @This(), key: Key) u64 {
            return std.hash.int(key.resource ^ (@as(u64, key.number) << 32));
        }
        pub fn eql(_: @This(), a: Key, b: Key) bool {
            return a.resource == b.resource and a.number == b.number;
        }
    };

    mutex: Mutex = .init,
    entries: Map = .empty,
    /// Entries that were removed since the last rehash.
    removed: u32 = 0,
    /// Resource types whose handles also reach the component where nobody records them.
    unrecorded: std.AutoHashMapUnmanaged(Id, void) = .empty,
    /// The same for handles of an unknown type.
    any_unrecorded: bool = false,
    /// How many borrowed handles the component has.
    borrowed: u32 = 0,
    /// Results of async imports that the host has not stored yet, by the number of the future.
    pending: std.AutoHashMapUnmanaged(u32, Pending) = .empty,

    pub fn deinit(self: *Handles, allocator: Allocator) void {
        self.entries.deinit(allocator);
        self.unrecorded.deinit(allocator);
        self.pending.deinit(allocator);
    }

    pub fn borrowedCount(self: *Handles) u32 {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.borrowed;
    }

    fn add(self: *Handles, allocator: Allocator, kind: Kind, key: Key) error{OutOfMemory}!void {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.isUnrecorded(key.resource)) return;
        const slot = try self.entries.getOrPutValue(allocator, key, .{});
        switch (kind) {
            .own => slot.value_ptr.owned += 1,
            .borrow => {
                slot.value_ptr.borrowed += 1;
                self.borrowed += 1;
            },
        }
    }

    fn isUnrecorded(self: *const Handles, resource: Id) bool {
        return self.any_unrecorded or self.unrecorded.contains(resource);
    }

    /// The entry that `key` refers to. Null if nobody can know whether the handle exists.
    fn find(self: *Handles, key: Key) error{ UnknownHandle, WrongResourceType }!?Map.Entry {
        if (self.isUnrecorded(key.resource)) return null;
        if (self.entries.getEntry(key)) |entry| return entry;
        if (self.entries.getEntry(.{ .resource = resource_types.unknown, .number = key.number })) |entry| return entry;
        var others = self.entries.keyIterator();
        while (others.next()) |other| if (other.number == key.number) {
            return if (key.resource == resource_types.unknown) null else error.WrongResourceType;
        };
        return error.UnknownHandle;
    }

    fn removeIfUnused(self: *Handles, entry: Map.Entry) void {
        if (entry.value_ptr.owned != 0 or entry.value_ptr.borrowed != 0) return;
        self.entries.removeByPtr(entry.key_ptr);
        // A removed entry stays in the way of later searches until a rehash.
        self.removed += 1;
        if (self.removed < self.entries.capacity() / 2) return;
        self.removed = 0;
        self.entries.rehash(Context{});
    }

    /// The component gets handles of `resource`, or of an unknown type if null, where
    /// nobody records them. Any number can be a valid one from now on.
    fn stopRecording(self: *Handles, allocator: Allocator, resource: ?Id) error{OutOfMemory}!void {
        self.mutex.lock();
        defer self.mutex.unlock();
        const id = resource orelse {
            self.any_unrecorded = true;
            self.entries.clearRetainingCapacity();
            self.borrowed = 0;
            return;
        };
        if ((try self.unrecorded.getOrPut(allocator, id)).found_existing) return;
        var entries = self.entries.iterator();
        while (entries.next()) |entry| if (entry.key_ptr.resource == id) {
            self.borrowed -= entry.value_ptr.borrowed;
            self.entries.removeByPtr(entry.key_ptr);
        };
    }

    /// The result of an async import, whose future is `future`, will be stored at `at`.
    pub fn expect(self: *Handles, allocator: Allocator, future: u32, result: Pending) error{OutOfMemory}!void {
        if (!hasHandles(result.registry, result.type)) return;
        self.mutex.lock();
        defer self.mutex.unlock();
        try self.pending.put(allocator, future, result);
    }

    pub fn takePending(self: *Handles, future: u32) ?Pending {
        self.mutex.lock();
        defer self.mutex.unlock();
        return if (self.pending.fetchRemove(future)) |entry| entry.value else null;
    }
};

pub const Pending = struct {
    registry: abi.TypeRegistry,
    type: ValType,
    memory_idx: u32,
    at: u32,

    /// Give the handles in the result, which is in memory now.
    pub fn receive(self: Pending, inst: *ComponentInstance) void {
        var arena = std.heap.ArenaAllocator.init(inst.allocator);
        defer arena.deinit();
        const give: Give = .{
            .instance = inst,
            .registry = self.registry,
            .memory = if (inst.resolveTopLevelMemory(self.memory_idx)) |memory| memory.bytes() else null,
            .arena = arena.allocator(),
        };
        give.stored(self.type, self.at) catch inst.handles.stopRecording(inst.allocator, null) catch unreachable;
    }
};

/// The handles that a component lends to a call. They cannot be given away until
/// `giveBack`.
pub const Lent = struct {
    const Handle = struct { resource: Id, number: u32 };

    instance: *ComponentInstance,
    /// Most calls lend one handle or none, so the first ones need no allocation.
    first: [4]Handle = undefined,
    first_count: u8 = 0,
    more: std.ArrayListUnmanaged(Handle) = .empty,

    fn ensureUnused(self: *Lent) error{OutOfMemory}!void {
        if (self.first_count == self.first.len) try self.more.ensureUnusedCapacity(self.instance.allocator, 1);
    }

    fn appendAssumeCapacity(self: *Lent, handle: Handle) void {
        if (self.first_count == self.first.len) return self.more.appendAssumeCapacity(handle);
        self.first[self.first_count] = handle;
        self.first_count += 1;
    }

    pub fn giveBack(self: *Lent) void {
        self.giveBackAll(self.first[0..self.first_count]);
        self.giveBackAll(self.more.items);
        self.more.deinit(self.instance.allocator);
        self.* = .{ .instance = self.instance };
    }

    fn giveBackAll(self: *Lent, handles: []const Handle) void {
        for (handles) |handle| {
            if (resource_types.definedSlot(handle.resource)) |slot| {
                if (self.instance.getOrCreateResourceTable(slot)) |table| table.returnBorrow(handle.number) else |_| {}
                continue;
            }
            const all = &self.instance.handles;
            all.mutex.lock();
            defer all.mutex.unlock();
            const entry = (all.find(.{ .resource = handle.resource, .number = handle.number }) catch null) orelse continue;
            entry.value_ptr.lent -= 1;
        }
    }
};

/// Take a handle that the component passes on, and return the number that the host has for
/// the resource. The component loses an owned handle and lends a borrowed one.
pub fn take(inst: *ComponentInstance, kind: Kind, resource: Id, wire: u32, lent: *Lent) Error!u32 {
    if (wire == 0) return error.UnknownHandle;
    const number = wire - 1;
    if (resource_types.definedSlot(resource)) |slot| {
        const table = inst.getOrCreateResourceTable(slot) catch return error.OutOfMemory;
        const representation = table.rep(number) orelse return error.UnknownHandle;
        if (kind == .own) return table.drop(number, inst.allocator) orelse error.HandleLent;
        try lent.ensureUnused();
        _ = table.borrow(number);
        lent.appendAssumeCapacity(.{ .resource = resource, .number = number });
        return representation;
    }

    if (kind == .borrow) try lent.ensureUnused();
    const all = &inst.handles;
    all.mutex.lock();
    defer all.mutex.unlock();
    const entry = try all.find(.{ .resource = resource, .number = number }) orelse return number;
    switch (kind) {
        .own => {
            if (entry.value_ptr.owned == 0) return error.HandleNotOwned;
            if (entry.value_ptr.lent != 0) return error.HandleLent;
            entry.value_ptr.owned -= 1;
            all.removeIfUnused(entry);
        },
        .borrow => {
            entry.value_ptr.lent += 1;
            lent.appendAssumeCapacity(.{ .resource = resource, .number = number });
        },
    }
    return number;
}

/// Tell the host that the component dropped its last handle for a resource. Hosts know
/// this function as the member `[resource-drop]NAME` of the instance with the type.
pub fn releaseHostResource(inst: *ComponentInstance, resource: Id, wire: u32, allocator: Allocator) anyerror!void {
    if (wire == 0) return;
    const origin = resource_types.origin(inst.component, resource) orelse return;
    const binding = inst.imports.get(origin.import) orelse return;
    if (binding != .host_instance) return;
    const name = try std.fmt.allocPrint(allocator, "[resource-drop]{s}", .{origin.name});
    defer allocator.free(name);
    const member = binding.host_instance.members.get(name) orelse return;
    if (member != .func) return;
    const call = member.func.call orelse return;
    try call(member.func.context, inst, &.{.{ .handle = wire - 1 }}, &.{}, allocator);
}

/// Release what an instance that ends still owns of the host.
pub fn releaseHostResources(inst: *ComponentInstance, allocator: Allocator) void {
    for (inst.sub_instances) |child| if (child) |instance| releaseHostResources(instance, allocator);
    // A host refuses to release some resources before others that belong to them.
    var progress = true;
    while (progress) {
        progress = false;
        var entries = inst.handles.entries.iterator();
        while (entries.next()) |entry| {
            if (entry.value_ptr.owned == 0) continue;
            releaseHostResource(inst, entry.key_ptr.resource, entry.key_ptr.number + 1, allocator) catch continue;
            entry.value_ptr.owned = 0;
            progress = true;
        }
    }
}

/// `resource.drop`. Returns whether the component owned the resource and has no other
/// handle for it. A host can return the same resource several times.
pub fn drop(inst: *ComponentInstance, resource: Id, wire: u32) Error!bool {
    const number = wire -% 1;
    if (resource_types.definedSlot(resource)) |slot| {
        if (wire == 0) return error.UnknownHandle;
        const table = inst.getOrCreateResourceTable(slot) catch return error.OutOfMemory;
        if (table.rep(number) == null) return error.UnknownHandle;
        _ = table.drop(number, inst.allocator) orelse return error.HandleLent;
        return true;
    }
    const all = &inst.handles;
    all.mutex.lock();
    defer all.mutex.unlock();
    // `call_flat` hosts number the resources of an unrecorded type from zero.
    const entry = try all.find(.{ .resource = resource, .number = number }) orelse return true;
    defer all.removeIfUnused(entry);
    if (entry.value_ptr.borrowed != 0) {
        entry.value_ptr.borrowed -= 1;
        all.borrowed -= 1;
        return false;
    }
    if (entry.value_ptr.lent != 0) return error.HandleLent;
    entry.value_ptr.owned -= 1;
    return entry.value_ptr.owned == 0;
}

/// Gives the handles in values to the component that receives the values.
pub const Give = struct {
    instance: *ComponentInstance,
    registry: abi.TypeRegistry,
    /// The memory of the component, which has the lists.
    memory: ?[]u8,
    /// For the values that change. The caller frees it after lowering them.
    arena: Allocator,

    pub fn all(self: Give, types: []const ValType, values: []const InterfaceValue) ![]const InterfaceValue {
        for (types) |t| {
            if (hasHandles(self.registry, t)) break;
        } else return values;
        const result = try self.arena.alloc(InterfaceValue, values.len);
        for (types, values[0..types.len], result[0..types.len]) |t, value, *given| given.* = try self.one(t, value);
        return result;
    }

    /// Hosts have more than one form for some values. The ones that are not expected here
    /// have no handles, or lowering refuses them.
    fn one(self: Give, t: ValType, value: InterfaceValue) error{ OutOfMemory, UnsupportedHandle }!InterfaceValue {
        if (!hasHandles(self.registry, t)) return value;
        switch (t) {
            .own, .borrow => |index| if (value == .handle) return self.handle(if (t == .own) .own else .borrow, index, value.handle),
            else => switch (self.registry.resolve(t) orelse {
                try receiveUnrecorded(self.instance, self.registry, t);
                return value;
            }) {
                .val => |inner| return self.one(inner, value),
                .resource => return self.one(.{ .own = t.type_idx }, value),
                .list => |list| if (value == .list) {
                    const size = abi.sizeOfType(self.registry, list.element);
                    try self.checkRange(value.list.ptr, value.list.len, size);
                    for (0..value.list.len) |i| try self.stored(list.element, @intCast(value.list.ptr + i * size));
                },
                .map => |map| {
                    const entries = switch (value) {
                        .map, .list => |entries| entries,
                        else => return value,
                    };
                    const layout = abi.mapEntryLayout(self.registry, map);
                    try self.checkRange(entries.ptr, entries.len, layout.size);
                    for (0..entries.len) |i| {
                        const at: u32 = @intCast(entries.ptr + i * layout.size);
                        try self.stored(map.key, at);
                        try self.stored(map.value, at + layout.val_offset);
                    }
                },
                .record => |record| if (value == .record_val and value.record_val.len == record.fields.len) {
                    const fields = try self.arena.alloc(InterfaceValue, record.fields.len);
                    for (record.fields, value.record_val[0..fields.len], fields) |field, old, *new| new.* = try self.one(field.type, old);
                    return .{ .record_val = fields };
                },
                .tuple => |tuple| if (value == .tuple_val and value.tuple_val.len == tuple.fields.len) {
                    const fields = try self.arena.alloc(InterfaceValue, tuple.fields.len);
                    for (tuple.fields, value.tuple_val[0..fields.len], fields) |field, old, *new| new.* = try self.one(field, old);
                    return .{ .tuple_val = fields };
                },
                .variant => |variant| if (value == .variant_val and value.variant_val.discriminant < variant.cases.len) {
                    const case = value.variant_val.discriminant;
                    return .{ .variant_val = .{
                        .discriminant = case,
                        .payload = try self.payload(variant.cases[case].type, value.variant_val.payload),
                    } };
                },
                .option => |option| if (value == .option_val) return .{ .option_val = .{
                    .is_some = value.option_val.is_some,
                    .payload = if (value.option_val.is_some) try self.payload(option.inner, value.option_val.payload) else null,
                } },
                .result => |result| if (value == .result_val) return .{ .result_val = .{
                    .is_ok = value.result_val.is_ok,
                    .payload = try self.payload(if (value.result_val.is_ok) result.ok else result.err, value.result_val.payload),
                } },
                else => {},
            },
        }
        return value;
    }

    fn payload(self: Give, t: ?ValType, value: ?*const InterfaceValue) !?*const InterfaceValue {
        const known = t orelse return value;
        const old = value orelse {
            // The host left the payload out, so the guest gets a number that is no handle.
            try receiveUnrecorded(self.instance, self.registry, known);
            return null;
        };
        const new = try self.arena.create(InterfaceValue);
        new.* = try self.one(known, old.*);
        return new;
    }

    pub fn handle(self: Give, kind: Kind, index: u32, number: u32) !InterfaceValue {
        const resource = self.registry.resourceId(index);
        const slot = resource_types.definedSlot(resource) orelse {
            if (number == std.math.maxInt(u32)) return error.UnsupportedHandle;
            try self.instance.handles.add(self.instance.allocator, kind, .{ .resource = resource, .number = number });
            return .{ .handle = number };
        };
        // The component that defines a resource type borrows by representation.
        if (kind == .borrow) return .{ .u32 = number };
        const table = self.instance.getOrCreateResourceTable(slot) catch return error.OutOfMemory;
        return .{ .handle = table.new(number, true, self.instance.allocator) catch return error.OutOfMemory };
    }

    /// Give the handles in a value that is already in the memory of the component.
    pub fn stored(self: Give, t: ValType, at: u32) error{ OutOfMemory, UnsupportedHandle }!void {
        if (!hasHandles(self.registry, t)) return;
        try self.checkRange(at, 1, abi.sizeOfType(self.registry, t));
        const memory = self.memory.?;
        const value = abi.loadValReg(memory, at, t, self.registry, self.arena) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return receiveUnrecorded(self.instance, self.registry, t);
        };
        const given = try self.one(t, value);
        if (hasDefinedHandles(self.registry, t))
            abi.storeValReg(memory, at, t, given, self.registry) catch return error.UnsupportedHandle;
    }

    fn checkRange(self: Give, ptr: u32, count: u32, size: u32) error{UnsupportedHandle}!void {
        const memory = self.memory orelse return error.UnsupportedHandle;
        if (ptr + @as(u64, count) * size > memory.len) return error.UnsupportedHandle;
    }
};

/// Whether values of type `t` contain handles of resources. The loader does not know
/// every type that an imported instance refers to, and such a type may contain some.
pub fn hasHandles(registry: abi.TypeRegistry, t: ValType) bool {
    return any(registry, t, struct {
        fn matches(_: @This(), _: Part) bool {
            return true;
        }
    }{});
}

/// Whether some of them are for a resource type that the component itself defines.
pub fn hasDefinedHandles(registry: abi.TypeRegistry, t: ValType) bool {
    return any(registry, t, struct {
        registry: abi.TypeRegistry,

        fn matches(self: @This(), part: Part) bool {
            return part == .handle and isDefined(self.registry, part.handle);
        }
    }{ .registry = registry });
}

/// Whether the component itself defines the resource type of an `own` or `borrow`.
pub fn isDefined(registry: abi.TypeRegistry, index: u32) bool {
    return resource_types.definedSlot(registry.resourceId(index)) != null;
}

/// The component gets values of type `t` where nobody records their handles.
pub fn receiveUnrecorded(inst: *ComponentInstance, registry: abi.TypeRegistry, t: ValType) error{OutOfMemory}!void {
    const failed = any(registry, t, struct {
        inst: *ComponentInstance,
        registry: abi.TypeRegistry,

        fn matches(self: @This(), part: Part) bool {
            const resource = switch (part) {
                .handle => |index| self.registry.resourceId(index),
                .unknown => null,
            };
            return if (self.inst.handles.stopRecording(self.inst.allocator, resource)) |_| false else |_| true;
        }
    }{ .inst = inst, .registry = registry });
    if (failed) return error.OutOfMemory;
}

/// A handle with the index of its resource type, or a type that the loader does not know.
const Part = union(enum) { handle: u32, unknown };

/// Whether `visitor` matches a part of the type `t`.
fn any(registry: abi.TypeRegistry, t: ValType, visitor: anytype) bool {
    const index = switch (t) {
        .own, .borrow => |index| return visitor.matches(.{ .handle = index }),
        .record, .variant, .list, .map, .tuple, .option, .result, .type_idx => |index| index,
        else => return false,
    };
    switch (registry.get(index) orelse return visitor.matches(.unknown)) {
        .val => |inner| return any(registry, inner, visitor),
        .resource => return visitor.matches(.{ .handle = index }),
        .list => |list| return any(registry, list.element, visitor),
        .map => |map| return any(registry, map.key, visitor) or any(registry, map.value, visitor),
        .record => |record| for (record.fields) |field| {
            if (any(registry, field.type, visitor)) return true;
        },
        .tuple => |tuple| for (tuple.fields) |field| {
            if (any(registry, field, visitor)) return true;
        },
        .variant => |variant| for (variant.cases) |case| {
            if (case.type) |payload| if (any(registry, payload, visitor)) return true;
        },
        .option => |option| return any(registry, option.inner, visitor),
        .result => |result| for ([_]?ValType{ result.ok, result.err }) |arm| {
            if (arm) |payload| if (any(registry, payload, visitor)) return true;
        },
        else => {},
    }
    return false;
}

test "Handles: removed entries do not pile up in the way of a search" {
    const testing = std.testing;
    var handles: Handles = .{};
    defer handles.deinit(testing.allocator);
    // The first 110 handles stay, and the others come and go.
    for (0..20_000) |number| {
        const key: Handles.Key = .{ .resource = resource_types.foreignSlot(1), .number = @intCast(number) };
        try handles.add(testing.allocator, .own, key);
        if (number < 110) continue;
        const entry = (try handles.find(key)).?;
        entry.value_ptr.owned = 0;
        handles.removeIfUnused(entry);
    }
    try testing.expectEqual(110, handles.entries.count());
    const capacity = handles.entries.capacity();
    try testing.expectEqual(256, capacity);
    var removed: u32 = 0;
    for (handles.entries.metadata.?[0..capacity]) |slot| removed += @intFromBool(slot.isTombstone());
    try testing.expect(removed <= capacity / 2);
}

test "Give: a host that leaves out a handle does not make the guest trap" {
    const testing = std.testing;
    const types = [_]ctypes.TypeDef{
        .{ .result = .{ .ok = .{ .own = 1 }, .err = .{ .own = 2 } } },
        .{ .option = .{ .inner = .{ .own = 1 } } },
    };
    var component = ctypes.Component{
        .core_modules = &.{},
        .core_instances = &.{},
        .core_types = &.{},
        .components = &.{},
        .instances = &.{},
        .aliases = &.{},
        .types = &types,
        .canons = &.{},
        .imports = &.{},
        .exports = &.{},
        .type_indexspace = &.{ 0, null, null, 1 },
        .resource_ids = &.{ resource_types.unknown, resource_types.foreignSlot(1), resource_types.foreignSlot(2), resource_types.unknown },
    };
    const inst = try @import("instance.zig").instantiate(&component, testing.allocator);
    defer inst.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const give = Give{ .instance = inst, .registry = .init(&component), .memory = null, .arena = arena.allocator() };

    const ok: InterfaceValue = .{ .handle = 6 };
    _ = try give.all(&.{.{ .result = 0 }}, &.{.{ .result_val = .{ .is_ok = true, .payload = &ok } }});
    _ = try give.all(&.{.{ .result = 0 }}, &.{.{ .result_val = .{ .is_ok = false, .payload = null } }});
    _ = try give.all(&.{.{ .option = 3 }}, &.{.{ .option_val = .{ .is_some = false, .payload = null } }});
    try testing.expect(try drop(inst, resource_types.foreignSlot(2), 0));
    // The other type is still checked.
    try testing.expectError(error.UnknownHandle, drop(inst, resource_types.foreignSlot(1), 0));
    try testing.expect(try drop(inst, resource_types.foreignSlot(1), 7));
    try testing.expectError(error.UnknownHandle, drop(inst, resource_types.foreignSlot(1), 7));
}
