//! The component instance behind `wamr serve`.
//!
//! One instance answers many requests. A trap ends its life, because no component
//! may be entered again after one, so the server then continues with a new
//! instance, which has the state of a freshly started component.

const std = @import("std");
const adapter_mod = @import("wasi_cli_adapter.zig");
const core_backend = @import("core_backend.zig");
const ctypes = @import("types.zig");
const http_message_ends = @import("http_message_ends.zig");
const instance_mod = @import("instance.zig");
const loader = @import("loader.zig");
const timeout_watchdog = @import("../runtime/common/timeout_watchdog.zig");

const WasiCliAdapter = adapter_mod.WasiCliAdapter;

pub const HttpInstance = struct {
    memory: *Memory,
    inst: *instance_mod.ComponentInstance,
    providers: std.StringHashMapUnmanaged(instance_mod.ImportBinding) = .empty,

    pub fn init(
        component: *const ctypes.Component,
        adapter: *WasiCliAdapter,
        options: adapter_mod.ServeHttpOptions,
        opts: core_backend.Options,
    ) anyerror!HttpInstance {
        const gpa = adapter.allocator;
        const memory = try Memory.create(gpa);
        errdefer memory.destroy();
        const inst = instance_mod.instantiateWithOptions(component, memory.allocator(), opts) catch |err| switch (err) {
            error.AotImportUnresolvable => return error.AotImportUnresolvable,
            error.MemoryLimitExceeded => return error.MemoryLimitExceeded,
            error.TableLimitExceeded => return error.TableLimitExceeded,
            else => return error.InstantiateFailed,
        };
        errdefer releaseInstance(inst, adapter);
        if (options.request_fuel != null and !inst.allAotCoresFuelMetered()) return error.UnsupportedFuelArtifact;
        if (options.request_timeout_ms != null and !inst.allAotCoresHaveCancelPoints()) return error.UnsupportedTimeoutArtifact;
        inst.prepareSandboxRun(options.request_fuel);

        var self = HttpInstance{ .memory = memory, .inst = inst };
        errdefer self.providers.deinit(gpa);
        adapter_mod.populateWasiProviders(adapter, component, &self.providers) catch return error.OutOfMemory;
        try self.link(adapter, options.request_timeout_ms);

        // Mirror the P3 cli/run path so `incoming-handler.handle` can use
        // `wasi:clocks` timers / cancel propagation while servicing a
        // request. (#570 / #551.)
        inst.async_event_driver = &WasiCliAdapter.driveAsyncEvents;
        inst.async_event_driver_ctx = adapter;
        inst.async_cancel_driver = &WasiCliAdapter.cancelAllPendingTimers;
        inst.async_future_drop_driver = &WasiCliAdapter.cancelPendingHttpFetchForFuture;
        return self;
    }

    /// Bind the imports and run the start functions under the request deadline.
    fn link(self: *HttpInstance, adapter: *WasiCliAdapter, timeout_ms: ?u64) anyerror!void {
        const inst = self.inst;
        adapter.sandbox_cancelled.store(false, .release);
        adapter.sandbox_timeout_active.store(timeout_ms != null, .release);
        inst.setSandboxTimeoutActive(timeout_ms != null);
        var target = adapter_mod.ComponentWatchdogTarget{ .ci = inst, .adapter = adapter };
        var watchdog = timeout_watchdog.Watchdog.init(std.Io.Threaded.global_single_threaded.io());
        watchdog.start(timeout_ms, adapter_mod.ComponentWatchdogTarget.trigger, @ptrCast(&target), true) catch {
            adapter.sandbox_timeout_active.store(false, .release);
            inst.setSandboxTimeoutActive(false);
            return error.OutOfMemory;
        };
        defer {
            watchdog.stop();
            adapter.sandbox_timeout_active.store(false, .release);
            adapter.sandbox_cancelled.store(false, .release);
            inst.clearSandboxCancel();
        }
        inst.linkImports(self.providers) catch |err| switch (err) {
            error.StartFunctionFailed => {
                watchdog.stop();
                if (watchdog.didTimeout() or inst.lastSandboxTrapReason() == .timed_out) return error.ExecutionTimedOut;
                if (inst.lastSandboxTrapReason() == .fuel_exhausted) return error.FuelExhausted;
                return error.StartTrapped;
            },
            else => return error.LinkFailed,
        };
    }

    pub fn deinit(self: *HttpInstance, adapter: *WasiCliAdapter) void {
        releaseInstance(self.inst, adapter);
        self.providers.deinit(adapter.allocator);
        self.memory.destroy();
    }

    /// The bytes that the instance has taken from the system.
    pub fn heldBytes(self: *HttpInstance) usize {
        return self.memory.pages.held();
    }
};

/// The memory of one instance. Memory that it frees is used again, so that one
/// instance can answer requests for ever. When it ends, all of it goes back to the
/// system, also what it did not free, so that a server that replaces instances
/// does not grow either.
const Memory = struct {
    gpa: std.mem.Allocator,
    general: std.heap.DebugAllocator(.{
        .stack_trace_frames = 0,
        .page_size = Pages.bucket_size,
        .backing_allocator_zeroes = false,
    }),
    pages: Pages,

    fn create(gpa: std.mem.Allocator) error{OutOfMemory}!*Memory {
        const self = try gpa.create(Memory);
        self.* = .{ .gpa = gpa, .general = .init, .pages = .{ .gpa = gpa } };
        self.general.backing_allocator = self.pages.allocator();
        return self;
    }

    fn allocator(self: *Memory) std.mem.Allocator {
        return self.general.allocator();
    }

    fn destroy(self: *Memory) void {
        self.general.deinitWithoutLeakChecks();
        self.pages.deinit();
        self.gpa.destroy(self);
    }
};

/// The pages of the system that an instance holds. The general allocator takes a
/// bucket for each size of allocation and gives it back as soon as it is empty, which
/// every request does with some. Buckets therefore come from larger chunks, and an
/// empty one waits for the next request. Larger blocks come from the system and are
/// recorded.
const Pages = struct {
    gpa: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    chunks: std.ArrayListUnmanaged([*]align(bucket_size) u8) = .empty,
    /// The bytes of the last chunk that buckets have.
    carved: usize = chunk_size,
    free_buckets: ?*FreeBucket = null,
    blocks: std.AutoHashMapUnmanaged(usize, Block) = .empty,
    /// Blocks removed since the last rehash. They stay in the way of searches until then.
    removed: usize = 0,
    /// The bytes of `blocks`.
    bytes: usize = 0,

    const Block = struct { len: usize, alignment: std.mem.Alignment };
    const FreeBucket = struct { next: ?*FreeBucket };
    const bucket_size = 16 * 1024;
    const bucket_alignment: std.mem.Alignment = .fromByteUnits(bucket_size);
    const chunk_size = 16 * bucket_size;
    const system = std.heap.page_allocator;

    fn allocator(self: *Pages) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn isBucket(len: usize, alignment: std.mem.Alignment) bool {
        return len == bucket_size and alignment == bucket_alignment;
    }

    fn held(self: *Pages) usize {
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        return self.chunks.items.len * chunk_size + self.bytes;
    }

    fn alloc(context: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *Pages = @ptrCast(@alignCast(context));
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        if (isBucket(len, alignment)) return self.bucket();
        self.blocks.ensureUnusedCapacity(self.gpa, 1) catch return null;
        const ptr = system.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.blocks.putAssumeCapacityNoClobber(@intFromPtr(ptr), .{ .len = len, .alignment = alignment });
        self.bytes += len;
        return ptr;
    }

    fn bucket(self: *Pages) ?[*]u8 {
        if (self.free_buckets) |free_bucket| {
            self.free_buckets = free_bucket.next;
            return @ptrCast(free_bucket);
        }
        if (self.carved == chunk_size) {
            self.chunks.ensureUnusedCapacity(self.gpa, 1) catch return null;
            const chunk = system.rawAlloc(chunk_size, bucket_alignment, @returnAddress()) orelse return null;
            self.chunks.appendAssumeCapacity(@alignCast(chunk));
            self.carved = 0;
        }
        defer self.carved += bucket_size;
        return self.chunks.items[self.chunks.items.len - 1] + self.carved;
    }

    /// A block never takes the shape of a bucket, which `free` would keep.
    fn resize(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *Pages = @ptrCast(@alignCast(context));
        if (isBucket(memory.len, alignment) or isBucket(new_len, alignment)) return false;
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        if (!system.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.blocks.getPtr(@intFromPtr(memory.ptr)).?.len = new_len;
        self.bytes = self.bytes - memory.len + new_len;
        return true;
    }

    fn remap(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *Pages = @ptrCast(@alignCast(context));
        if (isBucket(memory.len, alignment) or isBucket(new_len, alignment)) return null;
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        self.blocks.ensureUnusedCapacity(self.gpa, 1) catch return null;
        const ptr = system.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.remove(memory.ptr);
        self.blocks.putAssumeCapacityNoClobber(@intFromPtr(ptr), .{ .len = new_len, .alignment = alignment });
        self.bytes = self.bytes - memory.len + new_len;
        return ptr;
    }

    fn free(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *Pages = @ptrCast(@alignCast(context));
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        if (isBucket(memory.len, alignment)) {
            const free_bucket: *FreeBucket = @ptrCast(@alignCast(memory.ptr));
            free_bucket.* = .{ .next = self.free_buckets };
            self.free_buckets = free_bucket;
            return;
        }
        self.remove(memory.ptr);
        self.bytes -= memory.len;
        system.rawFree(memory, alignment, ret_addr);
    }

    fn remove(self: *Pages, ptr: [*]u8) void {
        _ = self.blocks.remove(@intFromPtr(ptr));
        self.removed += 1;
        if (self.removed < self.blocks.capacity() / 2) return;
        self.removed = 0;
        self.blocks.rehash(std.hash_map.AutoContext(usize){});
    }

    /// Give back what is left.
    fn deinit(self: *Pages) void {
        var blocks = self.blocks.iterator();
        while (blocks.next()) |block| {
            const ptr: [*]u8 = @ptrFromInt(block.key_ptr.*);
            system.rawFree(ptr[0..block.value_ptr.len], block.value_ptr.alignment, @returnAddress());
        }
        for (self.chunks.items) |chunk| system.rawFree(chunk[0..chunk_size], bucket_alignment, @returnAddress());
        self.blocks.deinit(self.gpa);
        self.chunks.deinit(self.gpa);
    }
};

fn releaseInstance(
    inst: *instance_mod.ComponentInstance,
    adapter: *WasiCliAdapter,
) void {
    // The adapter lives as long as the server.
    http_message_ends.releaseInstance(adapter, inst);
    inst.deinit();
}

test "component resource safety: a failed serve instance releases host resources" {
    const testing = std.testing;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const component = try loader.load(
        @embedFile("testdata/start-trap.wasm"),
        arena.allocator(),
    );
    var adapter = WasiCliAdapter.init(testing.allocator);
    defer adapter.deinit();
    const listen: std.Io.net.IpAddress = .{
        .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 0 },
    };
    try testing.expectError(
        error.StartTrapped,
        HttpInstance.init(
            &component,
            &adapter,
            .{ .listen_address = listen },
            .{},
        ),
    );
    try testing.expectEqual(
        @as(usize, 0),
        adapter.stream_table.publishedCount(),
    );
}
