//! Compiles the functions of a module on several threads, ahead of layout.
//!
//! A function body does not depend on its position until its calls are patched,
//! so only the loop that concatenates the bodies has to run in order. It takes
//! each body from here instead of compiling it on the spot.

const std = @import("std");
const ir = @import("../ir/ir.zig");
const parallel = @import("../parallel.zig");
const weightOf = @import("../ir/pass_jobs.zig").weightOf;
const codegen_cache = @import("../codegen_cache.zig");
const ScratchArena = @import("../scratch_arena.zig").ScratchArena;

const Allocator = std.mem.Allocator;
const CachedFunction = codegen_cache.CachedFunction;

/// Function bodies compiled ahead of the layout loop.
pub const Ahead = struct {
    allocator: Allocator,
    /// Indexed by local function. Only the hash is set where the reuse cache
    /// already holds a body for the same IR.
    functions: []CachedFunction,
    failure: ?parallel.Failure = null,

    pub fn deinit(self: *Ahead) void {
        for (self.functions) |entry| entry.deinit(self.allocator);
        self.allocator.free(self.functions);
    }

    /// Hand the body of function `index`, or the error of compiling it, to the
    /// caller. Bodies past the first error must not be asked for.
    pub fn take(self: *Ahead, index: usize) anyerror!CachedFunction {
        if (self.failure) |failure| if (index == failure.index) return failure.err;
        const entry = self.functions[index];
        self.functions[index] = empty;
        return entry;
    }
};

const empty: CachedFunction = .{ .ir_sha256 = @splat(0), .code = &.{}, .call_patches = &.{} };

/// Whether `options` ask for output or accounting that follows function order.
/// Such runs use the calling thread only.
fn needsFunctionOrder(options: anytype) bool {
    const Options = @TypeOf(options);
    if (@hasField(Options, "control") and options.control != null) return true;
    if (@hasField(Options, "allocator_trace_func10") and options.allocator_trace_func10) return true;
    return options.codegen_timing.enabled or options.spill_metric.enabled or options.frame_attribution.enabled;
}

/// Compile every function with up to `options.jobs` threads, or return null if
/// the caller's own loop should compile them one by one.
///
/// `backend` supplies `CompileOptions` and `compileForCache`.
pub fn compileAhead(
    comptime backend: type,
    ir_module: *const ir.IrModule,
    reuse: ?*const codegen_cache.Cache,
    allocator: Allocator,
    options: backend.CompileOptions,
) !?Ahead {
    if (options.jobs <= 1 or needsFunctionOrder(options)) return null;
    const functions = ir_module.functions.items;
    const weights = try allocator.alloc(u32, functions.len);
    defer allocator.free(weights);
    for (functions, weights, 0..) |*func, *weight, i| {
        const deferred = i < options.lazy_skip.len and options.lazy_skip[i];
        weight.* = if (deferred) 0 else weightOf(func);
    }
    if (parallel.workerCount(weights, options.jobs) <= 1) return null;

    var ahead: Ahead = .{ .allocator = allocator, .functions = try allocator.alloc(CachedFunction, functions.len) };
    @memset(ahead.functions, empty);
    errdefer ahead.deinit();

    const Worker = struct {
        pub const Shared = struct {
            ir_module: *const ir.IrModule,
            reuse: ?*const codegen_cache.Cache,
            options: backend.CompileOptions,
            functions: []CachedFunction,
            allocator: Allocator,
        };
        shared: *Shared,
        scratch: ScratchArena,

        pub fn init(shared: *Shared, _: usize) @This() {
            return .{ .shared = shared, .scratch = .init(shared.allocator) };
        }

        pub fn deinit(self: *@This()) void {
            self.scratch.deinit();
        }

        pub fn run(self: *@This(), index: usize) anyerror!void {
            const shared = self.shared;
            const entry = &shared.functions[index];
            entry.ir_sha256 = codegen_cache.hashFunction(&shared.ir_module.functions.items[index]);
            if (codegen_cache.findReusable(shared.reuse, index, &entry.ir_sha256) != null) return;
            entry.* = try backend.compileForCache(
                shared.ir_module,
                index,
                entry.ir_sha256,
                shared.options,
                .{},
                &self.scratch,
                shared.allocator,
            );
        }

        pub fn keepFailure(_: *@This()) void {}
    };
    var shared: Worker.Shared = .{
        .ir_module = ir_module,
        .reuse = reuse,
        .options = options,
        .functions = ahead.functions,
        .allocator = allocator,
    };
    ahead.failure = try parallel.forEach(Worker, &shared, weights, options.jobs, allocator);
    return ahead;
}

const StubBackend = struct {
    const Diagnostic = struct { enabled: bool = false };

    pub const CompileOptions = struct {
        jobs: u32 = 1,
        lazy_skip: []const bool = &.{},
        control: ?*u8 = null,
        allocator_trace_func10: bool = false,
        codegen_timing: Diagnostic = .{},
        spill_metric: Diagnostic = .{},
        frame_attribution: Diagnostic = .{},
        failing: []const usize = &.{},
    };

    pub fn compileForCache(
        _: *const ir.IrModule,
        index: usize,
        ir_sha256: [32]u8,
        options: CompileOptions,
        _: struct {},
        scratch: *ScratchArena,
        allocator: Allocator,
    ) !CachedFunction {
        defer scratch.reset();
        const draft = try scratch.allocator().dupe(u8, &.{ @intCast(index), 0xC3 });
        if (std.mem.indexOfScalar(usize, options.failing, index)) |which| {
            return if (which == 0) error.FirstListed else error.OtherListed;
        }
        return .{ .ir_sha256 = ir_sha256, .code = try allocator.dupe(u8, draft), .call_patches = &.{} };
    }

    fn module(allocator: Allocator, count: u32) !ir.IrModule {
        var result = ir.IrModule.init(allocator);
        errdefer result.deinit();
        for (0..count) |i| {
            var func = ir.IrFunction.init(allocator, 0, 0, 0);
            errdefer func.deinit();
            const block = func.getBlock(try func.newBlock());
            for (0..500 + 10 * i) |_| try block.append(.{ .op = .{ .iconst_32 = @intCast(i) }, .dest = func.newVReg() });
            try block.append(.{ .op = .{ .ret = null } });
            _ = try result.addFunction(func);
        }
        return result;
    }
};

test "compileAhead hands out every body once and reuses cached ones" {
    if (!parallel.supported) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var module = try StubBackend.module(allocator, 40);
    defer module.deinit();
    var skip: [40]bool = @splat(false);
    skip[7] = true;

    var cached: [40]CachedFunction = @splat(empty);
    cached[12].ir_sha256 = codegen_cache.hashFunction(&module.functions.items[12]);
    const reuse: codegen_cache.Cache = .{
        .wamr_build_id = "",
        .target_arch = .x86_64,
        .target_abi = .x86_64_sysv,
        .module_epoch = @splat(0),
        .functions = &cached,
    };

    var ahead = (try compileAhead(StubBackend, &module, &reuse, allocator, .{ .jobs = 8, .lazy_skip = &skip })).?;
    defer ahead.deinit();
    for (module.functions.items, 0..) |*func, i| {
        if (i == 7) continue;
        try std.testing.expectEqual(codegen_cache.hashFunction(func), ahead.functions[i].ir_sha256);
        const body = try ahead.take(i);
        defer body.deinit(allocator);
        if (i == 12) {
            try std.testing.expectEqual(0, body.code.len);
        } else try std.testing.expectEqualSlices(u8, &.{ @intCast(i), 0xC3 }, body.code);
    }
}

test "compileAhead parks the error of the lowest failing function" {
    if (!parallel.supported) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var module = try StubBackend.module(allocator, 40);
    defer module.deinit();
    for (0..50) |_| {
        var ahead = (try compileAhead(StubBackend, &module, null, allocator, .{ .jobs = 8, .failing = &.{ 11, 38, 39, 12 } })).?;
        defer ahead.deinit();
        for (0..11) |i| (try ahead.take(i)).deinit(allocator);
        try std.testing.expectError(error.FirstListed, ahead.take(11));
    }
}

test "compileAhead leaves ordered output to the caller's loop" {
    const allocator = std.testing.allocator;
    var module = try StubBackend.module(allocator, 40);
    defer module.deinit();
    var control: u8 = 0;
    const ordered = [_]StubBackend.CompileOptions{
        .{ .jobs = 1 },
        .{ .jobs = 8, .control = &control },
        .{ .jobs = 8, .allocator_trace_func10 = true },
        .{ .jobs = 8, .codegen_timing = .{ .enabled = true } },
        .{ .jobs = 8, .spill_metric = .{ .enabled = true } },
        .{ .jobs = 8, .frame_attribution = .{ .enabled = true } },
    };
    for (ordered) |options| {
        try std.testing.expect(try compileAhead(StubBackend, &module, null, allocator, options) == null);
    }
}
