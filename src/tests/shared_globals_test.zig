//! A mutable global that several core modules use has one value for all of them, for the
//! interpreter and for the host.

const std = @import("std");
const wamr = @import("wamr");
const aot_harness = @import("aot_harness.zig");
const component_fixture = @import("component_fixture.zig");

const ComponentInstance = wamr.component_instance.ComponentInstance;
const InterfaceValue = wamr.canonical_abi.InterfaceValue;

/// The global "word" of module $A in cores.wat.
fn word(inst: *const ComponentInstance) *i32 {
    const entry = inst.core_instances[@intFromBool(inst.core_instances[0].inline_exports.len > 0)];
    if (entry.aot_inst) |ai| return &ai.globals[ai.module.findExport("g.word", .global).?.index].value.i32;
    const mi = entry.module_inst.?;
    return &mi.globals[mi.module.findExport("g.word", .global).?.index].value.i32;
}

fn triple(_: ?*anyopaque, inst: *ComponentInstance, _: []const InterfaceValue, results: []InterfaceValue, _: std.mem.Allocator) anyerror!void {
    results[0] = .{ .u32 = @bitCast(word(inst).*) };
    word(inst).* *= 3;
}

test "core modules, the interpreter and the host share the value of a global" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var host: wamr.component_instance.HostInstance = .{};
    defer host.deinit(gpa);
    try host.members.put(gpa, "triple", .{ .func = .{ .call = &triple } });
    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try providers.put(gpa, "h", .{ .host_instance = &host });
    for (component_fixture.all_modes) |mode| {
        errdefer std.debug.print("mode {s}\n", .{mode.name});
        var fixture = try component_fixture.Fixture.load(@embedFile("shared_globals_cores"), mode);
        defer fixture.deinit();
        try fixture.inst.linkImports(providers);
        for ([_][]const u8{ "out", "in", "alias", "loop", "host", "again", "in", "out" }) |name| {
            errdefer std.debug.print("export {s}\n", .{name});
            try std.testing.expectEqual(0, try fixture.call(name));
        }
        // The interpreter does not record which instance a function in a global belongs to. The
        // lazy JIT does not compile a function that only the initial value of a global refers to.
        const has_functions = if (mode.options) |options| !options.lazy_jit else false;
        if (has_functions) try std.testing.expectEqual(0, try fixture.call("function"));
        // A trap does not take back what was stored before it.
        try std.testing.expectEqual(-20, word(fixture.inst).*);
        try std.testing.expect(std.meta.isError(fixture.call("trap")));
        try std.testing.expectEqual(77, word(fixture.inst).*);
    }
}
