//! The values of globals for compiled code.
//!
//! Each global has one place where its value is. For a global that only its own instance
//! can change, this is its slot in `AotInstance.globals_storage`. The value of a mutable
//! global that is imported or exported is in its `GlobalInstance`, so every instance, the
//! interpreter and the host see a change at once.
//!
//! Compiled code has another form of references than `Value`. Shared references are in
//! `GlobalInstance.native` while compiled code runs, and `Value` is updated between calls.

const std = @import("std");
const types = @import("../common/types.zig");
const global_slots = @import("../common/global_slots.zig");
const runtime = @import("runtime.zig");

const AotInstance = runtime.AotInstance;
const GlobalInstance = types.GlobalInstance;
const GlobalSlot = global_slots.GlobalSlot;
const Value = types.Value;

comptime {
    std.debug.assert(@offsetOf(GlobalInstance, "value") == 0);
    std.debug.assert(@sizeOf(GlobalInstance) <= @import("../../shared/global_slot.zig").instance_words * 8);
}

/// Space for a global that an instance defines.
pub fn create(slot: GlobalSlot, storage: *types.GlobalStorage, allocator: std.mem.Allocator) error{OutOfMemory}!*GlobalInstance {
    if (slot.kind != .exported) return allocator.create(GlobalInstance);
    storage.retain();
    return @ptrCast(@alignCast(std.mem.sliceAsBytes(storage.words).ptr + slot.offset()));
}

/// Fill the slots from `inst.globals`. This has to happen before guest code runs, and
/// again when an entry of `inst.globals` is replaced.
pub fn publish(inst: *AotInstance) void {
    inst.shares_references = false;
    for (inst.globals, inst.global_offsets, 0..) |global, slot, i| {
        const is_reference = reference(global.value) != null;
        // Only the instance that defines the global knows the functions in its first value.
        const is_defined_here = i >= inst.module.importedGlobals().len;
        if (functionReference(global.value) != null and is_defined_here and
            global.source_aot == null)
            global.source_aot = @ptrCast(inst);
        if (is_reference and is_defined_here) {
            global.native.valid = false;
            toNative(inst, global);
        }
        switch (slot.kind) {
            .private => store(address(inst, i), if (is_reference and global.native.valid) .{ .scalar = global.native.bits } else native(inst, global.value)),
            .exported => std.debug.assert(sharedAddress(global) == slotBytes(inst, i)),
            .address => {
                publishAddress(inst, i);
                if (is_reference) inst.shares_references = true;
            },
        }
    }
}

fn publishAddress(inst: *AotInstance, i: usize) void {
    const at: *usize = @ptrCast(@alignCast(slotBytes(inst, i)));
    at.* = @intFromPtr(sharedAddress(inst.globals[i]));
}

const Native = union(enum) { scalar: u64, vector: u128 };

fn native(inst: *const AotInstance, value: Value) Native {
    return switch (value) {
        .v128 => |bits| .{ .vector = bits },
        else => .{ .scalar = @bitCast(runtime.globalValueToI64(inst, value)) },
    };
}

fn store(at: [*]align(8) u8, value: Native) void {
    switch (value) {
        .vector => |bits| std.mem.writeInt(u128, at[0..16], bits, .little),
        .scalar => |bits| std.mem.writeInt(u64, at[0..8], bits, .little),
    }
}

fn slotBytes(inst: *const AotInstance, i: usize) [*]align(8) u8 {
    return @alignCast(std.mem.sliceAsBytes(inst.globals_storage).ptr + inst.global_offsets[i].offset());
}

fn sharedAddress(global: *GlobalInstance) [*]align(8) u8 {
    return switch (global.value) {
        // Compiled code can write 8 bytes for each number. `Value` has space for 16.
        inline .i32, .i64, .f32, .f64, .v128 => |*number| @ptrCast(@alignCast(number)),
        else => @ptrCast(&global.native.bits),
    };
}

/// Where compiled code reads and writes the global with index `i`.
pub fn address(inst: *const AotInstance, i: usize) [*]align(8) u8 {
    return if (inst.global_offsets[i].kind == .private) slotBytes(inst, i) else sharedAddress(inst.globals[i]);
}

/// The present value of the global with index `i`.
pub fn get(inst: *const AotInstance, i: usize) Value {
    const at = address(inst, i);
    const global = inst.globals[i];
    if (inst.global_offsets[i].kind != .private) if (reference(global.value)) |number| {
        // The host or the interpreter stored the last one.
        if (!global.native.valid or global.native.number != number) return global.value;
    };
    return switch (global.value) {
        .v128 => .{ .v128 = std.mem.readInt(u128, at[0..16], .little) },
        else => |old| runtime.globalValueFromI64(inst, old, @bitCast(std.mem.readInt(u64, at[0..8], .little))),
    };
}

/// Change a global from the host.
pub fn set(inst: *AotInstance, i: usize, value: Value) void {
    const global = inst.globals[i];
    global.value = value;
    global.source_aot = if (functionReference(value) != null) @ptrCast(inst) else null;
    if (inst.global_offsets[i].kind == .private)
        store(address(inst, i), native(inst, value))
    else
        toNative(inst, global);
}

/// The number in a reference, or null if the value is not a reference.
fn reference(value: Value) ??u32 {
    return switch (value) {
        .i32, .i64, .f32, .f64, .v128 => null,
        inline else => |number| @as(?u32, number),
    };
}

fn functionReference(value: Value) ??u32 {
    return switch (value) {
        .funcref, .nonfuncref => |number| @as(?u32, number),
        else => null,
    };
}

/// Take over a reference that the host or the interpreter stored in `global.value`.
pub fn toNative(inst: *const AotInstance, global: *GlobalInstance) void {
    const number = reference(global.value) orelse return;
    const is_function = functionReference(global.value) != null;
    const owner = if (is_function) owner: {
        const owner_ptr = global.source_aot orelse break :owner inst;
        break :owner @as(*const AotInstance, @ptrCast(@alignCast(owner_ptr)));
    } else inst;
    const owner_opaque: ?*anyopaque = if (is_function)
        @ptrCast(@constCast(owner))
    else
        null;
    if (global.native.valid and
        global.native.number == number and
        global.native.owner == owner_opaque)
        return;
    global.native = .{
        .bits = @bitCast(runtime.globalValueToI64(owner, global.value)),
        .number = number,
        .owner = owner_opaque,
        .valid = true,
    };
}

/// Show the host the reference that compiled code stored. It is null if `inst` does not
/// know the function.
pub fn fromNative(inst: *const AotInstance, global: *GlobalInstance) void {
    if (!global.native.valid) return;
    const is_function = functionReference(global.value) != null;
    if (is_function) {
        if (runtime.resolveFuncref(inst, global.native.bits)) |resolved| {
            global.source_aot = @ptrCast(resolved.inst);
            global.native.owner = @ptrCast(resolved.inst);
            global.value = switch (global.value) {
                .funcref => .{ .funcref = resolved.func_idx },
                .nonfuncref => .{ .nonfuncref = resolved.func_idx },
                else => unreachable,
            };
        } else {
            global.value = runtime.globalValueFromI64(inst, global.value, @bitCast(global.native.bits));
            switch (global.value) {
                .funcref, .nonfuncref => |value| if (value == null) {
                    global.source_aot = null;
                    global.native.owner = null;
                },
                else => unreachable,
            }
        }
    } else {
        global.value = runtime.globalValueFromI64(inst, global.value, @bitCast(global.native.bits));
    }
    global.native.number = reference(global.value) orelse null;
}

pub fn beginCall(inst: *AotInstance) void {
    _ = @atomicRmw(usize, &inst.active_calls, .Add, 1, .acq_rel);
    if (inst.shares_references) forSharedReferences(inst, toNative);
}

pub fn endCall(inst: *AotInstance) void {
    if (inst.shares_references) forSharedReferences(inst, fromNative);
    _ = @atomicRmw(usize, &inst.active_calls, .Sub, 1, .acq_rel);
}

fn forSharedReferences(inst: *AotInstance, comptime update: fn (*const AotInstance, *GlobalInstance) void) void {
    while (inst.references_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    defer inst.references_lock.store(0, .release);
    for (inst.globals, inst.global_offsets) |global, slot| {
        if (slot.kind == .address and reference(global.value) != null) update(inst, global);
    }
}

/// Give a new thread its own globals, with the values that `parent` has now.
pub fn cloneInto(parent: *const AotInstance, child: *AotInstance) void {
    child.shares_references = parent.shares_references;
    for (child.globals, child.global_offsets, 0..) |global, slot, i| {
        global.value = get(parent, i);
        switch (slot.kind) {
            // The code of both is the same, so a reference has the same form too.
            .private => @memcpy(slotBytes(child, i)[0..size(global)], slotBytes(parent, i)[0..size(global)]),
            .exported => {},
            .address => {
                global.native = parent.globals[i].native;
                publishAddress(child, i);
            },
        }
    }
}

fn size(global: *const GlobalInstance) usize {
    return if (global.value == .v128) 16 else 8;
}

test "an exported number lives as long as somebody uses it" {
    const allocator = std.testing.allocator;
    const loader = @import("loader.zig");
    const defining = loader.AotModule{
        .global_inits = &.{
            .{ .val_type = @backingInt(types.ValType.i32), .mutability = 1, .init_i64 = 5 },
            .{ .val_type = @backingInt(types.ValType.i64), .mutability = 1, .init_i64 = 6 },
            .{ .val_type = @backingInt(types.ValType.v128), .mutability = 1, .init_v128 = 7 },
        },
        .exports = &.{ .{ .name = "word", .kind = .global, .index = 0 }, .{ .name = "vector", .kind = .global, .index = 2 } },
    };
    const importing = loader.AotModule{
        .imported_globals = &.{
            .{ .module_name = "a", .name = "word", .val_type = .i32, .mutable = true },
            .{ .module_name = "a", .name = "vector", .val_type = .v128, .mutable = true },
        },
    };
    const a = try runtime.instantiate(&defining, allocator);
    const b = blk: {
        defer runtime.destroy(a);
        const b = try runtime.instantiateWithOverrides(&importing, allocator, &.{}, &.{}, &.{ a.globals[0], a.globals[2] }, &.{}, &.{});
        // The instance that defines a number needs no address for it.
        try std.testing.expectEqual(@intFromPtr(a.globals_storage.ptr) + a.global_offsets[2].offset(), @intFromPtr(address(b, 1)));
        a.globals[2].value.v128 = 8;
        try std.testing.expectEqual(8, get(b, 1).v128);
        try std.testing.expectEqual(6, get(a, 1).i64);
        break :blk b;
    };
    defer runtime.destroy(b);
    set(b, 0, .{ .i32 = -9 });
    try std.testing.expectEqual(-9, get(b, 0).i32);
    try std.testing.expectEqual(8, get(b, 1).v128);
}

test "a thread has its own copy of a global that is imported twice, and only one" {
    const config = @import("../../config.zig");
    if (comptime !config.lib_wasi_threads or config.lazy_jit) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const import = @import("loader.zig").ImportedGlobalDesc{ .module_name = "a", .name = "g", .val_type = .i32, .mutable = true };
    const module = @import("loader.zig").AotModule{ .imported_globals = &.{ import, import } };
    const global = try allocator.create(GlobalInstance);
    global.* = .{ .global_type = .{ .val_type = .i32, .mutability = .mutable }, .value = .{ .i32 = 7 } };
    defer global.release(allocator);
    const parent = try runtime.instantiateWithOverrides(&module, allocator, &.{}, &.{}, &.{ global, global }, &.{}, &.{});
    defer runtime.destroy(parent);
    const child = try runtime.cloneForThread(parent, allocator);
    defer runtime.destroy(child);
    try std.testing.expectEqual(address(child, 0), address(child, 1));
    std.mem.writeInt(u64, address(child, 0)[0..8], 42, .little);
    try std.testing.expectEqual(42, get(child, 1).i32);
    try std.testing.expectEqual(7, get(parent, 1).i32);
}

test "two instances and the host share a reference" {
    const allocator = std.testing.allocator;
    const loader = @import("loader.zig");
    const defining = loader.AotModule{
        .global_inits = &.{.{ .val_type = @backingInt(types.ValType.externref), .mutability = 1, .init_i64 = 5 }},
        .exports = &.{.{ .name = "g", .kind = .global, .index = 0 }},
    };
    const importing = loader.AotModule{
        .imported_globals = &.{.{ .module_name = "a", .name = "g", .val_type = .externref, .mutable = true }},
    };
    const a = try runtime.instantiate(&defining, allocator);
    defer runtime.destroy(a);
    const b = try runtime.instantiateWithOverrides(&importing, allocator, &.{}, &.{}, &.{a.globals[0]}, &.{}, &.{});
    defer runtime.destroy(b);
    try std.testing.expectEqual(4, get(b, 0).externref);

    const bits: *u64 = @ptrCast(address(a, 0));
    try std.testing.expectEqual(address(a, 0), address(b, 0));
    beginCall(a);
    try std.testing.expectEqual(5, bits.*);
    bits.* = 7;
    // A call from one instance to the other keeps what is not visible for the host yet.
    beginCall(b);
    try std.testing.expectEqual(7, bits.*);
    bits.* = 8;
    endCall(b);
    try std.testing.expectEqual(8, bits.*);
    bits.* = 0;
    endCall(a);
    try std.testing.expectEqual(null, a.globals[0].value.externref);

    a.globals[0].value = .{ .externref = 11 };
    try std.testing.expectEqual(11, get(b, 0).externref);
    beginCall(b);
    try std.testing.expectEqual(12, bits.*);
    endCall(b);
    set(b, 0, .{ .externref = 1 });
    try std.testing.expectEqual(2, bits.*);
}

test "every number in a Value has 8 bytes at the same place" {
    var value: Value = .{ .v128 = 0 };
    const start = @intFromPtr(&value.v128);
    try std.testing.expect(start + 16 <= @intFromPtr(&value) + @sizeOf(Value));
    inline for (.{ "i32", "i64", "f32", "f64" }) |name| {
        value = @unionInit(Value, name, 0);
        try std.testing.expectEqual(start, @intFromPtr(&@field(value, name)));
    }
}
