//! Native function-reference thunks that enter the function's owning VmCtx.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("../../platform/platform.zig");
const tiering = @import("tiering.zig");

pub const slot_bytes: usize = 32;

const Registration = struct {
    base: usize,
    end: usize,
    owner: *anyopaque,
    func_indices: []const u32,
};

var registrations: std.ArrayListUnmanaged(Registration) = .empty;
var registration_mutex: platform.Mutex = .init;

pub const Resolved = struct {
    owner: *anyopaque,
    func_idx: u32,
};

pub const Pool = struct {
    code: tiering.LazyCompiledFunc,
    func_indices: []u32,
    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        owner: *anyopaque,
        vmctx: *const anyopaque,
        func_indices: []const u32,
        funcptrs: []usize,
    ) !Pool {
        if (func_indices.len == 0) return error.InvalidCount;
        if (comptime !supported) return error.UnsupportedPlatform;

        const stubs = try allocator.alloc([slot_bytes]u8, func_indices.len);
        defer allocator.free(stubs);
        for (stubs, func_indices) |*stub, func_idx| {
            if (func_idx >= funcptrs.len) return error.InvalidFunction;
            write(stub, @intFromPtr(vmctx), @intFromPtr(&funcptrs[func_idx]));
        }
        const code = try tiering.mapTrackedExecutableCode(std.mem.sliceAsBytes(stubs));
        errdefer tiering.unmapTracked(code);
        const owned_indices = try allocator.dupe(u32, func_indices);
        errdefer allocator.free(owned_indices);
        try register(.{
            .base = @intFromPtr(code.addr),
            .end = @intFromPtr(code.addr) + code.size,
            .owner = owner,
            .func_indices = owned_indices,
        });
        return .{
            .code = code,
            .func_indices = owned_indices,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Pool) void {
        unregister(@intFromPtr(self.code.addr));
        tiering.unmapTracked(self.code);
        self.allocator.free(self.func_indices);
        self.* = undefined;
    }

    pub fn address(self: *const Pool, index: usize) usize {
        std.debug.assert(index < self.func_indices.len);
        return @intFromPtr(self.code.addr) + index * slot_bytes;
    }
};

pub fn resolve(address: usize) ?Resolved {
    if (address == 0) return null;
    registration_mutex.lock();
    defer registration_mutex.unlock();
    const upper = upperBound(address);
    if (upper == 0) return null;
    const registration = registrations.items[upper - 1];
    if (address >= registration.end) return null;
    const offset = address - registration.base;
    if (offset % slot_bytes != 0) return null;
    const index = offset / slot_bytes;
    if (index >= registration.func_indices.len) return null;
    return .{
        .owner = registration.owner,
        .func_idx = registration.func_indices[index],
    };
}

const supported = switch (builtin.cpu.arch) {
    .x86_64, .aarch64 => true,
    else => false,
};

fn upperBound(address: usize) usize {
    var low: usize = 0;
    var high = registrations.items.len;
    while (low < high) {
        const mid = low + (high - low) / 2;
        if (registrations.items[mid].base <= address)
            low = mid + 1
        else
            high = mid;
    }
    return low;
}

fn register(registration: Registration) !void {
    registration_mutex.lock();
    defer registration_mutex.unlock();
    const index = upperBound(registration.base);
    if (index > 0 and registrations.items[index - 1].end > registration.base)
        return error.OverlappingPool;
    if (index < registrations.items.len and registration.end > registrations.items[index].base)
        return error.OverlappingPool;
    try registrations.insert(std.heap.page_allocator, index, registration);
}

fn unregister(base: usize) void {
    registration_mutex.lock();
    defer registration_mutex.unlock();
    const upper = upperBound(base);
    if (upper == 0 or registrations.items[upper - 1].base != base) return;
    _ = registrations.orderedRemove(upper - 1);
}

fn write(stub: *[slot_bytes]u8, vmctx: usize, target_cell: usize) void {
    writeForTarget(stub, vmctx, target_cell, builtin.cpu.arch, builtin.os.tag);
}

fn writeForTarget(
    stub: *[slot_bytes]u8,
    vmctx: usize,
    target_cell: usize,
    arch: std.Target.Cpu.Arch,
    os: std.Target.Os.Tag,
) void {
    @memset(stub, if (arch == .x86_64) 0xCC else 0);
    switch (arch) {
        .x86_64 => {
            const vmctx_reg: u8 = if (os == .windows) 0xB9 else 0xBF;
            stub[0] = 0x48;
            stub[1] = vmctx_reg;
            std.mem.writeInt(u64, stub[2..10], vmctx, .little);
            stub[10] = 0x49;
            stub[11] = 0xBB;
            std.mem.writeInt(u64, stub[12..20], target_cell, .little);
            stub[20] = 0x41;
            stub[21] = 0xFF;
            stub[22] = 0x23;
        },
        .aarch64 => {
            std.mem.writeInt(u32, stub[0..4], 0x5800_0080, .little); // ldr x0, 16
            std.mem.writeInt(u32, stub[4..8], 0x5800_00B0, .little); // ldr x16, 20
            std.mem.writeInt(u32, stub[8..12], 0xF940_0210, .little); // ldr x16, [x16]
            std.mem.writeInt(u32, stub[12..16], 0xD61F_0200, .little); // br x16
            std.mem.writeInt(u64, stub[16..24], vmctx, .little);
            std.mem.writeInt(u64, stub[24..32], target_cell, .little);
        },
        else => unreachable,
    }
}

test "AArch64 thunk encoding is independent of the operating system" {
    var linux: [slot_bytes]u8 = undefined;
    var windows: [slot_bytes]u8 = undefined;
    writeForTarget(&linux, 0x1122_3344, 0x5566_7788, .aarch64, .linux);
    writeForTarget(&windows, 0x1122_3344, 0x5566_7788, .aarch64, .windows);
    try std.testing.expectEqualSlices(u8, &linux, &windows);
    try std.testing.expectEqual(@as(u32, 0x5800_0080), std.mem.readInt(u32, linux[0..4], .little));
    try std.testing.expectEqual(@as(u32, 0x5800_00B0), std.mem.readInt(u32, linux[4..8], .little));
    try std.testing.expectEqual(@as(u32, 0xF940_0210), std.mem.readInt(u32, linux[8..12], .little));
    try std.testing.expectEqual(@as(u32, 0xD61F_0200), std.mem.readInt(u32, linux[12..16], .little));
    try std.testing.expectEqual(@as(u64, 0x1122_3344), std.mem.readInt(u64, linux[16..24], .little));
    try std.testing.expectEqual(@as(u64, 0x5566_7788), std.mem.readInt(u64, linux[24..32], .little));
}

test "context thunk replaces only the hidden VmCtx argument" {
    if (comptime !supported) return error.SkipZigTest;
    const Target = struct {
        fn call(ctx: *const anyopaque, value: u64) callconv(.c) u64 {
            const number: *const u64 = @ptrCast(@alignCast(ctx));
            return number.* + value;
        }
    };
    var owner: u8 = 0;
    var target_context: u64 = 7;
    var caller_context: u64 = 100;
    var targets: [8]usize = @splat(0);
    targets[7] = @intFromPtr(&Target.call);
    var pool = try Pool.init(
        std.testing.allocator,
        &owner,
        &target_context,
        &.{7},
        &targets,
    );
    defer pool.deinit();
    const address = pool.address(0);
    const resolved = resolve(address).?;
    try std.testing.expectEqual(@as(*anyopaque, @ptrCast(&owner)), resolved.owner);
    try std.testing.expectEqual(@as(u32, 7), resolved.func_idx);
    const thunk: *const fn (*const anyopaque, u64) callconv(.c) u64 = @ptrFromInt(address);
    try std.testing.expectEqual(@as(u64, 10), thunk(&caller_context, 3));
}
