const std = @import("std");
const abi = @import("canonical_abi.zig");
const ComponentInstance = @import("instance.zig").ComponentInstance;

pub fn testInstance(allocator: std.mem.Allocator) ComponentInstance {
    var instance: ComponentInstance = undefined;
    instance.sandbox_cancelled = .init(false);
    instance.initAsyncTablesForTest(allocator) catch
        @panic("failed to initialize HTTP test tables");
    return instance;
}

pub fn deinitTestInstance(instance: *ComponentInstance) void {
    instance.deinitAsyncTablesForTest();
}

pub const CountingAllocator = struct {
    parent: std.mem.Allocator,
    bytes_in_use: usize = 0,

    pub fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    fn alloc(
        context: *anyopaque,
        len: usize,
        alignment: std.mem.Alignment,
        return_address: usize,
    ) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(context));
        const result = self.parent.rawAlloc(
            len,
            alignment,
            return_address,
        ) orelse return null;
        self.bytes_in_use += len;
        return result;
    }

    fn resize(
        context: *anyopaque,
        buffer: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        return_address: usize,
    ) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(context));
        if (!self.parent.rawResize(
            buffer,
            alignment,
            new_len,
            return_address,
        )) return false;
        if (new_len > buffer.len)
            self.bytes_in_use += new_len - buffer.len
        else
            self.bytes_in_use -= buffer.len - new_len;
        return true;
    }

    fn remap(
        context: *anyopaque,
        buffer: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        return_address: usize,
    ) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(context));
        const result = self.parent.rawRemap(
            buffer,
            alignment,
            new_len,
            return_address,
        ) orelse return null;
        if (new_len > buffer.len)
            self.bytes_in_use += new_len - buffer.len
        else
            self.bytes_in_use -= buffer.len - new_len;
        return result;
    }

    fn free(
        context: *anyopaque,
        buffer: []u8,
        alignment: std.mem.Alignment,
        return_address: usize,
    ) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(context));
        self.parent.rawFree(buffer, alignment, return_address);
        self.bytes_in_use -= buffer.len;
    }
};

pub fn decodeClientSend(
    bytes: []const u8,
) struct { is_ok: bool, payload: u32 } {
    const is_ok = bytes[0] == 0;
    if (is_ok) {
        const wire = std.mem.readInt(u32, bytes[8..12], .little);
        return .{
            .is_ok = true,
            .payload = abi.decodeResourceWireAbi(wire),
        };
    }
    return .{ .is_ok = false, .payload = bytes[8] };
}

pub fn drainPending(
    adapter: anytype,
    instance: *ComponentInstance,
    future_handle: u32,
    iterations: usize,
) void {
    for (0..iterations) |_| {
        const future = instance.futures.getPtr(future_handle) orelse return;
        if (future.state != .pending) return;
        adapter.drainPendingHttpFetchesP3(
            instance,
            instance.allocator,
        );
        if (future.state != .pending) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        const duration: std.Io.Clock.Duration = .{
            .raw = .{ .nanoseconds = std.time.ns_per_ms },
            .clock = .awake,
        };
        duration.sleep(io) catch {};
    }
}
