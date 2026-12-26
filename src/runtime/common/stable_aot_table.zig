//! Address-stable AOT table caches used by native thread clones.

const std = @import("std");
const config = @import("../../config.zig");
const platform = @import("../../platform/platform.zig");

pub const StableAotTableBacking = if (config.lib_wasi_threads) struct {
    const pointer_alignment = std.heap.page_size_min;
    // 64 KiB is a multiple of supported host page sizes (including 64 KiB
    // kernels), so committed prefixes remain valid without querying a
    // process-global runtime page size.
    const commit_granularity: usize = 64 * 1024;

    native_base: ?[*]align(pointer_alignment) u8 = null,
    native_reserved_bytes: usize = 0,
    native_committed_bytes: usize = 0,
    reference_base: ?[*]align(pointer_alignment) u8 = null,
    reference_reserved_bytes: usize = 0,
    reference_committed_bytes: usize = 0,
    type_base: ?[*]align(pointer_alignment) u8 = null,
    type_reserved_bytes: usize = 0,
    type_committed_bytes: usize = 0,
    capacity: usize = 0,
    retired_native_backing: []usize = &.{},
    retired_reference_backing: []usize = &.{},
    retired_type_backing: []u32 = &.{},
    thread_stable: bool = false,

    fn roundedBytes(element_count: usize, element_size: usize) !usize {
        const bytes = std.math.mul(usize, element_count, element_size) catch
            return error.OutOfMemory;
        if (bytes == 0) return 0;
        const with_slack = std.math.add(
            usize,
            bytes,
            commit_granularity - 1,
        ) catch return error.OutOfMemory;
        return with_slack & ~(commit_granularity - 1);
    }

    pub fn reserve(self: *@This(), capacity: usize) !void {
        std.debug.assert(self.native_base == null);
        std.debug.assert(self.reference_base == null);
        std.debug.assert(self.type_base == null);
        if (!platform.supports_reserved_memory) return error.OutOfMemory;

        const native_bytes = try roundedBytes(capacity, @sizeOf(usize));
        const type_bytes = try roundedBytes(capacity, @sizeOf(u32));
        if (native_bytes == 0 or type_bytes == 0) {
            self.capacity = capacity;
            return;
        }

        const native_base = platform.reserveAddressSpace(native_bytes) orelse
            return error.OutOfMemory;
        errdefer platform.releaseAddressSpace(native_base, native_bytes);
        const reference_base = platform.reserveAddressSpace(native_bytes) orelse
            return error.OutOfMemory;
        errdefer platform.releaseAddressSpace(reference_base, native_bytes);
        const type_base = platform.reserveAddressSpace(type_bytes) orelse
            return error.OutOfMemory;

        self.native_base = native_base;
        self.native_reserved_bytes = native_bytes;
        self.reference_base = reference_base;
        self.reference_reserved_bytes = native_bytes;
        self.type_base = type_base;
        self.type_reserved_bytes = type_bytes;
        self.capacity = capacity;
    }

    pub fn commitThrough(self: *@This(), element_count: usize) !void {
        if (element_count > self.capacity) return error.OutOfMemory;
        const native_target = try roundedBytes(element_count, @sizeOf(usize));
        const type_target = try roundedBytes(element_count, @sizeOf(u32));

        if (native_target > self.native_committed_bytes) {
            const base = self.native_base orelse return error.OutOfMemory;
            const start: [*]align(pointer_alignment) u8 =
                @alignCast(base + self.native_committed_bytes);
            platform.commitPages(
                start,
                native_target - self.native_committed_bytes,
            ) catch return error.OutOfMemory;
            self.native_committed_bytes = native_target;
        }
        if (native_target > self.reference_committed_bytes) {
            const base = self.reference_base orelse return error.OutOfMemory;
            const start: [*]align(pointer_alignment) u8 =
                @alignCast(base + self.reference_committed_bytes);
            platform.commitPages(
                start,
                native_target - self.reference_committed_bytes,
            ) catch return error.OutOfMemory;
            self.reference_committed_bytes = native_target;
        }
        if (type_target > self.type_committed_bytes) {
            const base = self.type_base orelse return error.OutOfMemory;
            const start: [*]align(pointer_alignment) u8 =
                @alignCast(base + self.type_committed_bytes);
            platform.commitPages(
                start,
                type_target - self.type_committed_bytes,
            ) catch return error.OutOfMemory;
            self.type_committed_bytes = type_target;
        }
    }

    pub fn nativeSlice(self: *const @This(), len: usize) []usize {
        if (len == 0) return &.{};
        const base = self.native_base orelse unreachable;
        const ptr: [*]usize = @ptrCast(base);
        return ptr[0..len];
    }

    pub fn referenceSlice(self: *const @This(), len: usize) []usize {
        if (len == 0) return &.{};
        const base = self.reference_base orelse unreachable;
        const ptr: [*]usize = @ptrCast(base);
        return ptr[0..len];
    }

    pub fn typeSlice(self: *const @This(), len: usize) []u32 {
        if (len == 0) return &.{};
        const base = self.type_base orelse unreachable;
        const ptr: [*]u32 = @ptrCast(base);
        return ptr[0..len];
    }

    pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
        if (self.native_base) |base|
            platform.releaseAddressSpace(base, self.native_reserved_bytes);
        if (self.reference_base) |base|
            platform.releaseAddressSpace(base, self.reference_reserved_bytes);
        if (self.type_base) |base|
            platform.releaseAddressSpace(base, self.type_reserved_bytes);
        if (self.retired_native_backing.len > 0)
            allocator.free(self.retired_native_backing);
        if (self.retired_reference_backing.len > 0)
            allocator.free(self.retired_reference_backing);
        if (self.retired_type_backing.len > 0)
            allocator.free(self.retired_type_backing);
        self.* = .{};
    }
} else void;
