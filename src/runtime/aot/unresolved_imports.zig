//! What compiled code calls for a function import that nothing was linked to.
//!
//! Compiled code calls imports without a check, and a function reference is the
//! address of the function. So each of these imports gets an address of its own:
//! a stub that passes the import to a function which traps. That works for every
//! signature, because the arguments are not read and the call does not return.

const std = @import("std");
const builtin = @import("builtin");
const AotImportDesc = @import("loader.zig").AotImportDesc;
const tiering = @import("tiering.zig");

const stub_size = 32;

pub const Trap = fn (import: *const AotImportDesc) callconv(.c) noreturn;

/// The stubs of an instance and of its thread clones. They live as long as its code.
pub const Stubs = struct {
    mapping: ?*tiering.SharedCodeMapping = null,

    /// Fill the null entries of `host_functions`, which has an entry for each
    /// function in `imports`.
    pub fn link(imports: []const AotImportDesc, host_functions: []?*const anyopaque, trap: *const Trap, allocator: std.mem.Allocator) !Stubs {
        if (std.mem.indexOfScalar(?*const anyopaque, host_functions, null) == null) return .{};

        const code = try allocator.alloc([stub_size]u8, host_functions.len);
        defer allocator.free(code);
        var count: usize = 0;
        for (imports) |*import| {
            if (import.kind != .function) continue;
            encode(&code[count], @intFromPtr(import), @intFromPtr(trap));
            count += 1;
        }
        if (count == 0) return .{};
        const mapping = try tiering.SharedCodeMapping.create(allocator, std.mem.sliceAsBytes(code[0..count]));

        for (host_functions[0..count], 0..) |*function, i| {
            if (function.* == null) function.* = mapping.code.addr + i * stub_size;
        }
        return .{ .mapping = mapping };
    }

    pub fn retain(self: Stubs) Stubs {
        if (self.mapping) |mapping| mapping.retain();
        return self;
    }

    pub fn release(self: Stubs) void {
        if (self.mapping) |mapping| mapping.release();
    }

    pub fn contains(self: Stubs, address: ?*const anyopaque) bool {
        const mapping = self.mapping orelse return false;
        return mapping.code.contains(@intFromPtr(address));
    }
};

/// `trap(argument)`, as a jump: the stack stays as the caller left it.
fn encode(stub: *[stub_size]u8, argument: usize, trap: usize) void {
    @memset(stub, 0xcc); // int3
    switch (builtin.cpu.arch) {
        .x86_64 => {
            stub[0..2].* = if (builtin.os.tag == .windows) .{ 0x48, 0xb9 } else .{ 0x48, 0xbf }; // mov rcx or rdi, argument
            std.mem.writeInt(u64, stub[2..10], argument, .little);
            stub[10..12].* = .{ 0x49, 0xbb }; // mov r11, trap
            std.mem.writeInt(u64, stub[12..20], trap, .little);
            stub[20..23].* = .{ 0x41, 0xff, 0xe3 }; // jmp r11
        },
        .aarch64 => {
            std.mem.writeInt(u32, stub[0..4], 0x58000080, .little); // ldr x0, stub + 16
            std.mem.writeInt(u32, stub[4..8], 0x580000b0, .little); // ldr x16, stub + 24
            std.mem.writeInt(u32, stub[8..12], 0xd61f0200, .little); // br x16
            std.mem.writeInt(u64, stub[16..24], argument, .little);
            std.mem.writeInt(u64, stub[24..32], trap, .little);
        },
        else => @compileError("no compiled code on this architecture"),
    }
}

test "AOT thread clone traps when it calls an unresolved import" {
    const runtime = @import("runtime.zig");
    if (comptime !@import("../../config.zig").lib_wasi_threads or (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64))
        return error.SkipZigTest;

    const testing = std.testing;
    const module = @import("loader.zig").AotModule{
        .imports = &.{
            .{ .module_name = "env", .field_name = "other", .kind = .function },
            .{ .module_name = "env", .field_name = "missing", .kind = .function },
        },
        .import_function_count = 2,
        .func_types = &.{.{ .params = &.{}, .results = &.{} }},
    };
    // The clone keeps the stubs when its parent is gone.
    const child = child: {
        const parent = try runtime.instantiate(&module, testing.allocator);
        defer runtime.destroy(parent);
        try runtime.mapCodeExecutable(parent);
        break :child try runtime.cloneForThread(parent, testing.allocator);
    };
    defer runtime.destroy(child);

    runtime.ensurePosixTrapHandlerInstalled();
    const Worker = struct {
        fn run(inst: *runtime.AotInstance, trapped: *bool) void {
            var no_results: [0]runtime.ScalarResult = .{};
            _ = runtime.callFuncScalar(inst, 1, &.{}, &.{}, &.{}, &no_results) catch |err| {
                trapped.* = err == error.WasmTrap;
            };
        }
    };
    var trapped = false;
    const thread = try std.Thread.spawn(.{}, Worker.run, .{ child, &trapped });
    thread.join();
    try testing.expect(trapped);
    try testing.expectEqual(.unresolved_import, runtime.lastTrapReason(child));
}
