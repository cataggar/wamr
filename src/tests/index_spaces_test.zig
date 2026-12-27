//! What the index spaces of components name: aliases and exports add indices in binary order.

const std = @import("std");
const zamr = @import("zamr");
const ctypes = zamr.component_types;
const component_fixture = @import("component_fixture.zig");

test "outer aliases and exports name the component or core module that is instantiated" {
    for (component_fixture.all_modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        var fixture = try component_fixture.Fixture.init(@embedFile("index_spaces_outer-alias"), mode);
        defer fixture.deinit();
        for ([_][]const u8{ "root", "alias-first", "alias-last", "two-levels", "exported", "module-first", "module-last", "module-exported" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            try std.testing.expectEqual(7, try fixture.call(try std.fmt.allocPrint(fixture.arena.allocator(), "{s}/f", .{name})));
        }
    }
}

test "a component that only an outer alias instantiates runs its start function" {
    for (component_fixture.all_modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        try std.testing.expectError(error.StartFunctionFailed, component_fixture.Fixture.init(@embedFile("index_spaces_outer-alias-start"), mode));
    }
}

test "exports of functions add indices, and lifts and aliases count in binary order" {
    for (component_fixture.all_modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        var fixture = try component_fixture.Fixture.init(@embedFile("index_spaces_func-exports"), mode);
        defer fixture.deinit();
        for ([_][]const u8{ "lift-before-alias/f", "after-export/f", "export-of-export/f", "shim/f", "direct", "exported", "exported-again" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            try std.testing.expectEqual(7, try fixture.call(name));
        }
    }
}

test "the index spaces of components and core modules" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const root = try zamr.component_loader.load(@embedFile("index_spaces_outer-alias"), arena.allocator());
    const seven = root.componentAt(0).?.component;
    const seven_module = root.coreModuleAt(0).?;
    // $alias_first: the alias, then $nine. `outer` counts the components out to the one that defines it.
    const alias_first = root.componentAt(1).?.component;
    try std.testing.expectEqual(ctypes.ComponentRef{ .component = seven, .outer = 1 }, alias_first.componentAt(0).?);
    try std.testing.expectEqual(ctypes.ComponentRef{ .component = alias_first.components[0] }, alias_first.componentAt(1).?);
    // $two_levels: $nine, $inner, and in $inner the alias.
    const inner = root.componentAt(3).?.component.componentAt(1).?.component;
    try std.testing.expectEqual(ctypes.ComponentRef{ .component = seven, .outer = 2 }, inner.componentAt(0).?);
    // $exported: $nine, $own_seven, and the export of $own_seven.
    const exported = root.componentAt(4).?.component;
    try std.testing.expectEqual(ctypes.ComponentRef{ .component = exported.components[1] }, exported.componentAt(2).?);
    // $module_last: $nine, then the alias.
    const module_last = root.componentAt(6).?.component;
    try std.testing.expectEqual(seven_module.data.ptr, module_last.coreModuleAt(1).?.data.ptr);
    try std.testing.expect(module_last.coreModuleAt(2) == null);
}

test "types of a component that an outer alias instantiates come from the component that defines it" {
    for (component_fixture.all_modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        var fixture = try component_fixture.Fixture.init(@embedFile("index_spaces_outer-alias-types"), mode);
        fixture.deinit();
    }
}

test "instantiate of an imported component fails" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const bytes = try std.mem.concat(arena.allocator(), u8, &.{
        &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 },
        &.{ 0x07, 0x03, 0x01, 0x41, 0x00 }, // (type (component))
        &.{ 0x0a, 0x06, 0x01, 0x00, 0x01, 'c', 0x04, 0x00 }, // (import "c" (component (type 0)))
        &.{ 0x05, 0x04, 0x01, 0x00, 0x00, 0x00 }, // (instance (instantiate 0))
    });
    const component = try zamr.component_loader.load(bytes, arena.allocator());
    try std.testing.expectError(error.SubComponentInstantiateFailed, zamr.component_instance.instantiate(&component, std.testing.allocator));
}

test "an alias or export of an index that does not exist is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    // One section of a component that is otherwise empty.
    const sections = [_][]const u8{
        &.{ 0x06, 0x05, 0x01, 0x04, 0x02, 0x01, 0x00 }, // (alias outer 1 0 (component)) at the top
        &.{ 0x06, 0x05, 0x01, 0x04, 0x02, 0x00, 0x00 }, // (alias outer 0 0 (component))
        &.{ 0x06, 0x06, 0x01, 0x00, 0x11, 0x02, 0x00, 0x00 }, // (alias outer 0 0 (core module))
        &.{ 0x0b, 0x07, 0x01, 0x00, 0x01, 'a', 0x04, 0x00, 0x00 }, // (export "a" (component 0))
        &.{ 0x0b, 0x08, 0x01, 0x00, 0x01, 'a', 0x00, 0x11, 0x00, 0x00 }, // (export "a" (core module 0))
        &.{ 0x0b, 0x07, 0x01, 0x00, 0x01, 'a', 0x01, 0x00, 0x00 }, // (export "a" (func 0))
    };
    for (sections) |section| {
        const bytes = try std.mem.concat(arena.allocator(), u8, &.{ &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 }, section });
        try std.testing.expectError(error.InvalidEncoding, zamr.component_loader.load(bytes, arena.allocator()));
    }
}

test "an outer alias of a function or an instance is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    // Sort (func, value, instance, core func), then `outer 0 0`.
    for ([_][]const u8{ "\x01", "\x02", "\x05", "\x00\x00" }) |sort| {
        const body = try std.mem.concat(arena.allocator(), u8, &.{ "\x01", sort, "\x02\x00\x00" });
        const bytes = try std.mem.concat(arena.allocator(), u8, &.{ "\x00asm\x0d\x00\x01\x00\x06", &.{@intCast(body.len)}, body });
        try std.testing.expectError(error.InvalidEncoding, zamr.component_loader.load(bytes, arena.allocator()));
    }
}

test "functions of the host are passed to nested components" {
    const instance_mod = zamr.component_instance;
    const Host = struct {
        fn get(_: ?*anyopaque, _: *instance_mod.ComponentInstance, _: []const zamr.canonical_abi.InterfaceValue, results: []zamr.canonical_abi.InterfaceValue, _: std.mem.Allocator) anyerror!void {
            results[0] = .{ .u32 = 41 };
        }
    };
    const allocator = std.testing.allocator;
    const get: instance_mod.HostFunc = .{ .call = Host.get };
    var host: instance_mod.HostInstance = .{};
    defer host.deinit(allocator);
    try host.members.put(allocator, "get", .{ .func = get });
    var providers: std.StringHashMapUnmanaged(instance_mod.ImportBinding) = .empty;
    defer providers.deinit(allocator);
    try providers.put(allocator, "host", .{ .host_instance = &host });
    try providers.put(allocator, "get", .{ .host_func = get });
    for (component_fixture.all_modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        var fixture = try component_fixture.Fixture.load(@embedFile("index_spaces_host-func-args"), mode);
        defer fixture.deinit();
        try fixture.inst.linkImports(providers);
        for ([_][]const u8{ "member/f", "import/f", "two-levels/f" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            try std.testing.expectEqual(42, try fixture.call(name));
        }
    }
}

test "linkImports names the import that it cannot bind" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    // (component (import "missing" (instance (export "f" (func)))))
    const bytes = "\x00asm\x0d\x00\x01\x00" ++ "\x07\x0e\x01\x42\x02\x01\x40\x00\x01\x00\x04\x00\x01f\x01\x00" ++ "\x0a\x0c\x01\x00\x07missing\x05\x00";
    const component = try zamr.component_loader.load(bytes, arena.allocator());
    const inst = try zamr.component_instance.instantiate(&component, std.testing.allocator);
    defer inst.deinit();
    try std.testing.expectError(error.MissingImport, inst.linkImports(.empty));
    try std.testing.expectEqualStrings("missing", inst.link_failure.?.name);
    try std.testing.expect(!inst.link_failure.?.nested);
}
