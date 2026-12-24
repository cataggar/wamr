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
    /// Owns everything of this instance, so that a server which replaces
    /// instances does not grow.
    arena: *std.heap.ArenaAllocator,
    inst: *instance_mod.ComponentInstance,
    providers: std.StringHashMapUnmanaged(instance_mod.ImportBinding) = .empty,

    pub fn init(
        component: *const ctypes.Component,
        adapter: *WasiCliAdapter,
        options: adapter_mod.ServeHttpOptions,
        opts: core_backend.Options,
    ) anyerror!HttpInstance {
        const gpa = adapter.allocator;
        const arena = try gpa.create(std.heap.ArenaAllocator);
        // `gpa` does not reuse all memory of earlier instances, so a component that
        // traps often would make the server grow.
        arena.* = .init(std.heap.page_allocator);
        errdefer {
            arena.deinit();
            gpa.destroy(arena);
        }
        const inst = instance_mod.instantiateWithOptions(component, arena.allocator(), opts) catch |err| switch (err) {
            error.AotImportUnresolvable => return error.AotImportUnresolvable,
            error.MemoryLimitExceeded => return error.MemoryLimitExceeded,
            error.TableLimitExceeded => return error.TableLimitExceeded,
            else => return error.InstantiateFailed,
        };
        errdefer releaseInstance(inst, adapter);
        if (options.request_fuel != null and !inst.allAotCoresFuelMetered()) return error.UnsupportedFuelArtifact;
        if (options.request_timeout_ms != null and !inst.allAotCoresHaveCancelPoints()) return error.UnsupportedTimeoutArtifact;
        inst.prepareSandboxRun(options.request_fuel);

        var self = HttpInstance{ .arena = arena, .inst = inst };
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
        self.arena.deinit();
        adapter.allocator.destroy(self.arena);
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
