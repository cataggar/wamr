//! Spreads the per-function stages of the optimizer over several threads.
//!
//! Between rounds of module-level inlining, optimizing one function neither
//! reads nor writes another one. What is left to share is thread-local pass
//! configuration and the verifier's failure report, both handled here.

const std = @import("std");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");
const passes = @import("passes.zig");
const verifier = @import("verifier.zig");
const parallel = @import("../parallel.zig");
const ScratchArena = @import("../scratch_arena.zig").ScratchArena;

const Allocator = std.mem.Allocator;
const RunOptions = passes.RunOptions;

/// Whether `opts` asks for output or accounting that follows function order.
/// Such runs use the calling thread only.
fn needsFunctionOrder(opts: RunOptions) bool {
    return opts.control != null or
        opts.dump_hook != null or
        opts.phi_spill_measure != null or
        !opts.bisect.isEmpty() or
        opts.pass_timing.enabled or
        opts.analysis_timing.enabled or
        opts.tail_duplication.log;
}

/// Cost estimate of optimizing or compiling `func`, never zero.
pub fn weightOf(func: *const ir.IrFunction) u32 {
    return @intCast(@min(analysis.countInstructions(func) + 1, std.math.maxInt(u32)));
}

pub fn jobsFor(opts: RunOptions) u32 {
    return if (needsFunctionOrder(opts)) 1 else opts.jobs;
}

/// Run `passes.inlineIntoCaller` on every function not deferred by `lazy_skip`
/// and store the number of inlined calls of each in `counts`.
pub fn inlineIntoCallers(
    module: *ir.IrModule,
    eligible: []const bool,
    lazy_skip: []const bool,
    counts: []u32,
    jobs: u32,
    allocator: Allocator,
) !void {
    @memset(counts, 0);
    const weights = try allocator.alloc(u32, counts.len);
    defer allocator.free(weights);
    for (module.functions.items, weights, 0..) |*func, *weight, i| {
        const skip = i < lazy_skip.len and lazy_skip[i];
        weight.* = if (skip) 0 else inlineWeightOf(func);
    }
    const Worker = struct {
        pub const Shared = struct { module: *ir.IrModule, eligible: []const bool, counts: []u32, allocator: Allocator };
        shared: *Shared,

        pub fn init(shared: *Shared, _: usize) @This() {
            return .{ .shared = shared };
        }

        pub fn deinit(_: *@This()) void {}

        pub fn run(self: *@This(), index: usize) anyerror!void {
            const shared = self.shared;
            shared.counts[index] = try passes.inlineIntoCaller(shared.module, index, shared.eligible, shared.allocator);
        }

        pub fn keepFailure(_: *@This()) void {}
    };
    var shared: Worker.Shared = .{ .module = module, .eligible = eligible, .counts = counts, .allocator = allocator };
    if (try parallel.forEach(Worker, &shared, weights, jobs, allocator)) |failure| return failure.err;
}

/// Inlining costs far less per instruction than optimizing.
pub fn inlineWeightOf(func: *const ir.IrFunction) u32 {
    return weightOf(func) / 8 + 1;
}

/// Run the function pipeline on every function in `only` (all if null) that is
/// not deferred by `opts.lazy_skip`, and return the number of changes. On
/// failure the error and `verifier.last_failure` are those of the lowest
/// failing function.
///
/// `scratch` serves the calling thread and may stay warm from call to call.
pub fn runFunctionPipelines(
    module: *ir.IrModule,
    pipeline: []const passes.PassFn,
    allocator: Allocator,
    scratch: *ScratchArena,
    opts: RunOptions,
    outer_iter: u32,
    only: ?*const std.DynamicBitSet,
) !u32 {
    const functions = module.functions.items;
    const weights = try allocator.alloc(u32, functions.len);
    defer allocator.free(weights);
    for (functions, weights, 0..) |*func, *weight, i| {
        const skip = (i < opts.lazy_skip.len and opts.lazy_skip[i]) or (only != null and !only.?.isSet(i));
        weight.* = if (skip) 0 else weightOf(func);
    }

    var shared: PipelineWorker.Shared = .{
        .module = module,
        .pipeline = pipeline,
        .allocator = allocator,
        .callers_scratch = scratch,
        .opts = opts,
        .outer_iter = outer_iter,
    };
    if (try parallel.forEach(PipelineWorker, &shared, weights, jobsFor(opts), allocator)) |failure| {
        shared.report.restore();
        return failure.err;
    }
    return shared.changes.load(.monotonic);
}

const PipelineWorker = struct {
    pub const Shared = struct {
        module: *ir.IrModule,
        pipeline: []const passes.PassFn,
        allocator: Allocator,
        callers_scratch: *ScratchArena,
        opts: RunOptions,
        outer_iter: u32,
        changes: std.atomic.Value(u32) = .init(0),
        report: VerifierReport = .{},
    };

    shared: *Shared,
    is_caller: bool,
    own_scratch: ScratchArena,
    tail_duplication: passes.TailDuplicationOptionsScope,

    pub fn init(shared: *Shared, number: usize) PipelineWorker {
        return .{
            .shared = shared,
            .is_caller = number == 0,
            .own_scratch = .init(shared.allocator),
            .tail_duplication = passes.pushTailDuplicationOptions(shared.opts.tail_duplication),
        };
    }

    pub fn deinit(self: *PipelineWorker) void {
        self.tail_duplication.deinit();
        self.own_scratch.deinit();
    }

    pub fn run(self: *PipelineWorker, index: usize) anyerror!void {
        const shared = self.shared;
        const changes = try passes.runFunctionPassPipeline(
            &shared.module.functions.items[index],
            @intCast(index),
            shared.module.import_count,
            shared.pipeline,
            shared.allocator,
            if (self.is_caller) shared.callers_scratch else &self.own_scratch,
            shared.opts,
            shared.outer_iter,
        );
        _ = shared.changes.fetchAdd(changes, .monotonic);
    }

    pub fn keepFailure(self: *PipelineWorker) void {
        self.shared.report.capture();
    }
};

/// Copy of a thread's `verifier.last_failure`, whose `detail` may point into
/// that thread's own storage.
const VerifierReport = struct {
    failure: verifier.LastFailure = .{},
    detail: [512]u8 = undefined,

    threadlocal var restored_detail: [512]u8 = undefined;

    fn capture(self: *VerifierReport) void {
        self.failure = verifier.last_failure;
        const len = @min(self.failure.detail.len, self.detail.len);
        @memcpy(self.detail[0..len], self.failure.detail[0..len]);
        self.failure.detail.len = len;
    }

    fn restore(self: *const VerifierReport) void {
        const detail = restored_detail[0..self.failure.detail.len];
        @memcpy(detail, self.detail[0..detail.len]);
        verifier.last_failure = self.failure;
        verifier.last_failure.detail = detail;
    }
};

/// `passes.applyPostOptCodegenLoweringWithSkip` on up to `jobs` threads.
pub fn applyPostOptCodegenLowering(
    module: *ir.IrModule,
    target: passes.TargetArch,
    lazy_skip: []const bool,
    jobs: u32,
    allocator: Allocator,
) Allocator.Error!void {
    const functions = module.functions.items;
    const weights = try allocator.alloc(u32, functions.len);
    defer allocator.free(weights);
    for (functions, weights, 0..) |*func, *weight, i| {
        const skip = i < lazy_skip.len and lazy_skip[i];
        weight.* = if (skip) 0 else weightOf(func);
    }
    const Worker = struct {
        pub const Shared = struct { functions: []ir.IrFunction, target: passes.TargetArch, allocator: Allocator };
        shared: *Shared,
        scratch: ScratchArena,

        pub fn init(shared: *Shared, _: usize) @This() {
            return .{ .shared = shared, .scratch = .init(shared.allocator) };
        }

        pub fn deinit(self: *@This()) void {
            self.scratch.deinit();
        }

        pub fn run(self: *@This(), index: usize) Allocator.Error!void {
            defer self.scratch.reset();
            try passes.applyFunctionPostOptCodegenLowering(&self.shared.functions[index], self.shared.target, self.scratch.allocator());
        }

        pub fn keepFailure(_: *@This()) void {}
    };
    var shared: Worker.Shared = .{ .functions = functions, .target = target, .allocator = allocator };
    if (try parallel.forEach(Worker, &shared, weights, jobs, allocator)) |failure| return @errorCast(failure.err);
}

const TestModule = struct {
    /// `count` functions, each with one block of growing size, so that later
    /// functions are heavier and start first.
    fn init(allocator: Allocator, count: u32) !ir.IrModule {
        var module = ir.IrModule.init(allocator);
        errdefer module.deinit();
        for (0..count) |i| {
            var func = ir.IrFunction.init(allocator, 0, 0, 0);
            errdefer func.deinit();
            const block = func.getBlock(try func.newBlock());
            for (0..1000 + i) |_| {
                try block.append(.{ .op = .{ .iconst_32 = @intCast(i) }, .dest = func.newVReg() });
            }
            try block.append(.{ .op = .{ .ret = null } });
            _ = try module.addFunction(func);
        }
        return module;
    }

    fn indexOf(func: *const ir.IrFunction) usize {
        return @intCast(func.blocks.items[0].instructions.items[0].op.iconst_32);
    }
};

test "the lowest failing function decides the error and the verifier report" {
    const allocator = std.testing.allocator;
    const breakSome = struct {
        fn dropTerminator(func: *ir.IrFunction, _: Allocator) anyerror!bool {
            const index = TestModule.indexOf(func);
            if (index == 21) return error.LaterFailure;
            if (index != 9 and index != 20) return false;
            const instructions = &func.blocks.items[0].instructions;
            _ = instructions.pop();
            // Something the message can tell the two apart by.
            if (index == 20) instructions.shrinkRetainingCapacity(100);
            return true;
        }
    }.dropTerminator;
    for (0..20) |_| for ([_]u32{ 1, 2, 8 }) |jobs| {
        var module = try TestModule.init(allocator, 24);
        defer module.deinit();
        verifier.last_failure.reset();
        try std.testing.expectError(error.MissingTerminator, passes.runPassesWithOptions(&module, &.{&breakSome}, allocator, .{
            .verify_mode = .after_each_pass,
            .jobs = jobs,
        }));
        try std.testing.expectEqual(9, verifier.last_failure.func_index.?);
        try std.testing.expectEqual(error.MissingTerminator, verifier.last_failure.kind);
        try std.testing.expect(verifier.last_failure.pass_name.len != 0);
    };
}

test "options that follow function order keep every pass on the calling thread" {
    if (!parallel.supported) return error.SkipZigTest;
    const Probe = struct {
        var strays: std.atomic.Value(u32) = .init(0);
        threadlocal var is_caller = false;

        fn pass(_: *ir.IrFunction, _: Allocator) anyerror!bool {
            if (!is_caller) _ = strays.fetchAdd(1, .monotonic);
            // Leave the other workers time to take their share.
            std.Thread.yield() catch {};
            return false;
        }

        fn hook(ctx: *anyopaque, info: passes.DumpInfo) anyerror!void {
            const next: *u32 = @ptrCast(@alignCast(ctx));
            try std.testing.expectEqual(next.*, info.func_index);
            next.* += 1;
        }

        fn measure(_: *const ir.IrFunction, _: Allocator) void {}

        fn straysWith(opts: RunOptions) !u32 {
            var module = try TestModule.init(std.testing.allocator, 24);
            defer module.deinit();
            strays.store(0, .monotonic);
            _ = try passes.runPassesWithOptions(&module, &.{&pass}, std.testing.allocator, opts);
            return strays.load(.monotonic);
        }
    };
    Probe.is_caller = true;
    defer Probe.is_caller = false;

    // Without diagnostics other threads do take part; otherwise the rest of
    // this test would prove nothing. A busy machine may need a few tries.
    for (0..1000) |_| {
        if (try Probe.straysWith(.{ .jobs = 8 }) != 0) break;
    } else return error.NoOtherThreadRan;

    var next_function: u32 = 0;
    var control: @import("../control.zig").Control = .{ .remaining_polls = 1_000_000 };
    const ordered = [_]RunOptions{
        .{ .jobs = 1 },
        .{ .jobs = 8, .dump_hook = .{ .ctx = &next_function, .callback = Probe.hook } },
        .{ .jobs = 8, .control = &control },
        .{ .jobs = 8, .phi_spill_measure = Probe.measure },
        .{ .jobs = 8, .bisect = .{ .skip_inline_small = &.{0} } },
        // Filtered to a module that does not exist, so nothing is printed.
        .{ .jobs = 8, .pass_timing = .{ .enabled = true, .module_filter = 99 } },
        .{ .jobs = 8, .analysis_timing = .{ .enabled = true, .module_filter = 99 } },
        .{ .jobs = 8, .tail_duplication = .{ .log = true } },
    };
    for (ordered) |opts| try std.testing.expectEqual(0, try Probe.straysWith(opts));
    try std.testing.expectEqual(24, next_function);
}

test "callers are inlined into the same way on several threads" {
    const allocator = std.heap.smp_allocator;
    const hashFunction = @import("../codegen_cache.zig").hashFunction;
    var hashes: [2][30][32]u8 = undefined;
    for ([_]u32{ 1, 8 }, &hashes) |jobs, *hashes_of_run| {
        var module = ir.IrModule.init(allocator);
        defer module.deinit();
        for (0..hashes_of_run.len) |i| {
            var func = ir.IrFunction.init(allocator, 1, 1, 1);
            const block = func.getBlock(try func.newBlock());
            _ = func.newVReg();
            var last = func.newVReg();
            try block.append(.{ .op = .{ .local_get = 0 }, .dest = last });
            // Every fifth function is small enough to be inlined.
            const calls: usize = if (i % 5 == 0) 0 else 10 + i;
            for (0..calls) |call| {
                for (0..60) |_| try block.append(.{ .op = .{ .iconst_32 = @intCast(i) }, .dest = func.newVReg() });
                const args = try allocator.dupe(ir.VReg, &.{last});
                last = func.newVReg();
                try block.append(.{ .op = .{ .call = .{ .func_idx = @intCast((call * 7) % 30), .args = args } }, .dest = last });
            }
            const sum = func.newVReg();
            try block.append(.{ .op = .{ .add = .{ .lhs = last, .rhs = last } }, .dest = sum });
            try block.append(.{ .op = .{ .ret = sum } });
            _ = try module.addFunction(func);
        }
        const blocks_before = module.functions.items[29].blocks.items.len;
        _ = try passes.runPassesWithOptions(&module, &.{}, allocator, .{ .verify_mode = .after_each_pass, .jobs = jobs });
        try std.testing.expect(module.functions.items[29].blocks.items.len > blocks_before);
        for (module.functions.items, hashes_of_run) |*func, *hash| hash.* = hashFunction(func);
    }
    try std.testing.expectEqualDeep(hashes[0], hashes[1]);
}
