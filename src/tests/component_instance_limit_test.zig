//! A component and its nested components may make at most 10,000 core instances, memories and
//! tables (`core_backend.Counts`), the default limits of a Wasmtime store. The tests make the
//! largest number that is allowed and one more; `std.testing.allocator` checks that a refused
//! instantiation frees everything it made. Core modules that no core instance names are not made.

const std = @import("std");
const zamr = @import("zamr");
const aot_harness = @import("aot_harness.zig");

const instance = zamr.component_instance;
const allocator = std.testing.allocator;

fn writeLeb(out: *std.ArrayList(u8), v: u32) !void {
    var x = v;
    while (true) {
        const b: u8 = @intCast(x & 0x7f);
        x >>= 7;
        try out.append(allocator, if (x != 0) b | 0x80 else b);
        if (x == 0) break;
    }
}

fn writeSection(out: *std.ArrayList(u8), id: u8, body: []const u8) !void {
    try out.append(allocator, id);
    try writeLeb(out, @intCast(body.len));
    try out.appendSlice(allocator, body);
}

/// A core module that defines `memories` memories and `tables` tables, all empty.
fn coreModule(memories: u32, tables: u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "\x00asm\x01\x00\x00\x00");
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    if (tables > 0) {
        try writeLeb(&body, tables);
        for (0..tables) |_| try body.appendSlice(allocator, &.{ 0x70, 0x00, 0x00 });
        try writeSection(&out, 4, body.items);
        body.clearRetainingCapacity();
    }
    if (memories > 0) {
        try writeLeb(&body, memories);
        for (0..memories) |_| try body.appendSlice(allocator, &.{ 0x00, 0x00 });
        try writeSection(&out, 5, body.items);
    }
    return out.toOwnedSlice(allocator);
}

/// A component that instantiates `module` `cores` times and then `sub` `subs` times.
fn component(module: []const u8, cores: u32, sub: []const u8, subs: u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 });
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    if (cores > 0) {
        try writeSection(&out, 1, module);
        try writeLeb(&body, cores);
        for (0..cores) |_| try body.appendSlice(allocator, &.{ 0x00, 0x00, 0x00 });
        try writeSection(&out, 2, body.items);
        body.clearRetainingCapacity();
    }
    if (subs > 0) {
        try writeSection(&out, 4, sub);
        try writeLeb(&body, subs);
        for (0..subs) |_| try body.appendSlice(allocator, &.{ 0x00, 0x00, 0x00 });
        try writeSection(&out, 5, body.items);
    }
    return out.toOwnedSlice(allocator);
}

/// Instantiates `bytes` on the interpreter, or with precompiled cores if `aot`, and returns the
/// number of core instances the outermost component made.
fn instantiate(bytes: []const u8, aot: bool) !usize {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const loaded = try zamr.component_loader.load(bytes, arena.allocator());
    if (!aot) {
        const inst = try instance.instantiate(&loaded, allocator);
        defer inst.deinit();
        return inst.core_instances.len;
    }
    var in_mem = try zamr.component_aot_compile.precompileComponentInMemory(allocator, bytes, .{});
    defer in_mem.deinit();
    const inst = try instance.instantiateWithOptions(&loaded, allocator, in_mem.instantiationOptions());
    defer inst.deinit();
    for (inst.core_instances) |core| if (core.aot_inst == null) return error.NotPrecompiled;
    return inst.core_instances.len;
}

fn expectLimit(module: []const u8, per_instance: u32, aot: bool) !void {
    const most = 10_000 / per_instance;
    const allowed = try component(module, most, "", 0);
    defer allocator.free(allowed);
    try std.testing.expectEqual(@as(usize, most), try instantiate(allowed, aot));
    const refused = try component(module, most + 1, "", 0);
    defer allocator.free(refused);
    try std.testing.expectError(error.InstanceLimitExceeded, instantiate(refused, aot));
}

test "component instance limit: 10,000 core instances" {
    const module = try coreModule(0, 0);
    defer allocator.free(module);
    try expectLimit(module, 1, false);
}

test "component instance limit: 10,000 memories" {
    const module = try coreModule(100, 0);
    defer allocator.free(module);
    try expectLimit(module, 100, false);
}

test "component instance limit: 10,000 tables" {
    const module = try coreModule(0, 100);
    defer allocator.free(module);
    try expectLimit(module, 100, false);
}

test "component instance limit: precompiled cores count the same" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const module = try coreModule(0, 100);
    defer allocator.free(module);
    try expectLimit(module, 100, true);
}

test "component instance limit: nested components count for the outermost one" {
    const module = try coreModule(0, 0);
    defer allocator.free(module);
    const sub = try component(module, 100, "", 0);
    defer allocator.free(sub);

    const allowed = try component(module, 0, sub, 100);
    defer allocator.free(allowed);
    try std.testing.expectEqual(@as(usize, 0), try instantiate(allowed, false));
    // Twice: each outermost component counts for itself.
    try std.testing.expectEqual(@as(usize, 0), try instantiate(allowed, false));

    const refused = try component(module, 1, sub, 100);
    defer allocator.free(refused);
    try std.testing.expectError(error.InstanceLimitExceeded, instantiate(refused, false));
}

test "component instance limit: core modules that no core instance instantiates are not made" {
    // (module (func unreachable) (start 0))
    const trapping = "\x00asm\x01\x00\x00\x00\x01\x04\x01\x60\x00\x00\x03\x02\x01\x00\x08\x01\x00\x0a\x05\x01\x03\x00\x00\x0b";
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 });
    try writeSection(&out, 1, trapping);
    try std.testing.expectEqual(@as(usize, 0), try instantiate(out.items, false));

    // 10,100 memories in all, which would be refused if they were made.
    const memories = try coreModule(101, 0);
    defer allocator.free(memories);
    for (0..100) |_| try writeSection(&out, 1, memories);
    try std.testing.expectEqual(@as(usize, 0), try instantiate(out.items, false));
}
