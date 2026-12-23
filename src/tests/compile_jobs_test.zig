//! Compiling with several threads must not show in the output.

const std = @import("std");
const wamr = @import("wamr");

const testing = std.testing;
const Bytes = std.ArrayList(u8);
// `testing.allocator` records a stack trace per allocation, which would take
// minutes here.
const allocator = std.heap.smp_allocator;

const leaf_count = 6;
const caller_count = 32;

fn leb(out: *Bytes, value: u32) !void {
    var rest = value;
    while (rest >= 0x80) : (rest >>= 7) try out.append(allocator, @as(u8, @truncate(rest)) | 0x80);
    try out.append(allocator, @intCast(rest));
}

fn section(out: *Bytes, id: u8, body: []const u8) !void {
    try out.append(allocator, id);
    try leb(out, @intCast(body.len));
    try out.appendSlice(allocator, body);
}

/// A module of small leaf functions, which get inlined, and of callers of very
/// different size with loops, memory traffic and calls among themselves.
fn buildModule() !Bytes {
    var out: Bytes = .empty;
    errdefer out.deinit(allocator);
    var body: Bytes = .empty;
    defer body.deinit(allocator);
    try out.appendSlice(allocator, "\x00asm\x01\x00\x00\x00");
    // (type (func (param i32 i32) (result i32)))
    try section(&out, 1, &.{ 1, 0x60, 2, 0x7F, 0x7F, 1, 0x7F });
    try leb(&body, leaf_count + caller_count);
    try body.appendNTimes(allocator, 0, leaf_count + caller_count);
    try section(&out, 3, body.items);
    try section(&out, 5, &.{ 1, 0, 1 });

    body.clearRetainingCapacity();
    try leb(&body, leaf_count + caller_count);
    var func: Bytes = .empty;
    defer func.deinit(allocator);
    for (0..leaf_count) |i| {
        func.clearRetainingCapacity();
        // local.get 0; local.get 1; i32.add; i32.const i + 1; i32.xor
        try func.appendSlice(allocator, &.{ 0, 0x20, 0, 0x20, 1, 0x6A, 0x41, @intCast(i + 1), 0x73, 0x0B });
        try leb(&body, @intCast(func.items.len));
        try body.appendSlice(allocator, func.items);
    }
    var prng = std.Random.DefaultPrng.init(0x10b5);
    const random = prng.random();
    for (0..caller_count) |i| {
        func.clearRetainingCapacity();
        // Two more i32 locals. Nops make the module worth lowering on several threads.
        try func.appendSlice(allocator, &.{ 1, 2, 0x7F });
        try func.appendNTimes(allocator, 0x01, 1000);
        // loop ... br_if 0 (local 2 counts down from 9).
        try func.appendSlice(allocator, &.{ 0x41, 9, 0x21, 2, 0x03, 0x40 });
        for (0..random.intRangeAtMost(usize, 1, 60)) |_| switch (random.uintLessThan(u8, 5)) {
            // local 3 = leaf(local 3, local 0)
            0 => try func.appendSlice(allocator, &.{ 0x20, 3, 0x20, 0, 0x10, random.uintLessThan(u8, leaf_count), 0x21, 3 }),
            // local 3 = another caller(local 3, local 1), if local 1 is zero
            1 => try func.appendSlice(allocator, &.{ 0x20, 1, 0x45, 0x04, 0x40, 0x20, 3, 0x20, 1, 0x10, leaf_count + random.uintLessThan(u8, caller_count), 0x21, 3, 0x0B }),
            // i32.store offset=4k (local 0 & 60), local 3
            2 => try func.appendSlice(allocator, &.{ 0x20, 0, 0x41, 60, 0x71, 0x20, 3, 0x36, 2, random.uintLessThan(u8, 16) * 4 }),
            // local 3 += i32.load offset=4k (local 0 & 60)
            3 => try func.appendSlice(allocator, &.{ 0x20, 3, 0x20, 0, 0x41, 60, 0x71, 0x28, 2, random.uintLessThan(u8, 16) * 4, 0x6A, 0x21, 3 }),
            // local 3 = local 3 * small constant - local 1
            else => try func.appendSlice(allocator, &.{ 0x20, 3, 0x41, random.uintLessThan(u8, 60), 0x6C, 0x20, 1, 0x6B, 0x21, 3 }),
        };
        try func.appendSlice(allocator, &.{ 0x20, 2, 0x41, 1, 0x6B, 0x22, 2, 0x0D, 0, 0x0B, 0x20, 3, 0x41, @intCast(i), 0x6A, 0x0B });
        try leb(&body, @intCast(func.items.len));
        try body.appendSlice(allocator, func.items);
    }
    try section(&out, 10, body.items);
    return out;
}

test "the artifact is the same at every job count" {
    var wasm = try buildModule();
    defer wasm.deinit(allocator);
    for ([_]wamr.passes.TargetArch{ .x86_64, .aarch64 }) |target| for ([_]bool{ true, false }) |optimize| {
        const compile = wamr.component_aot_compile.compileCoreWasm;
        const expected = try compile(allocator, wasm.items, .{ .target_arch = target, .optimize = optimize });
        defer allocator.free(expected);
        for ([_]u32{ 2, 3, 8, 8, 8, 64 }) |jobs| {
            const actual = try compile(allocator, wasm.items, .{ .target_arch = target, .optimize = optimize, .jobs = jobs });
            defer allocator.free(actual);
            try testing.expectEqualSlices(u8, expected, actual);
        }
    };
}

test "a codegen cache reuses the same functions at every job count" {
    var wasm = try buildModule();
    defer wasm.deinit(allocator);
    const compile = wamr.component_aot_compile.compileCoreWasmCached;

    var produced: ?wamr.codegen_cache.Cache = null;
    defer if (produced) |*cache| cache.deinit(allocator);
    const expected = try compile(allocator, wasm.items, .{ .target_arch = .x86_64 }, .{ .produced = &produced });
    defer allocator.free(expected);
    const full = &produced.?;
    // Invalidate every third entry.
    for (full.functions, 0..) |*entry, i| if (i % 3 == 0) {
        entry.ir_sha256 = @splat(0);
    };
    for ([_]u32{ 1, 8 }) |jobs| {
        const actual = try compile(allocator, wasm.items, .{ .target_arch = .x86_64, .jobs = jobs }, .{ .reuse = full });
        defer allocator.free(actual);
        try testing.expectEqualSlices(u8, expected, actual);
    }
}

const Options = wamr.component_aot_compile.PrecompileOptions;
const Control = std.meta.Child(std.meta.Child(@FieldType(Options, "control")));
const Metrics = std.meta.Child(std.meta.Child(@FieldType(Options, "metrics")));

/// Interrupts a compile at the `stop_after`th poll of codegen.
const Interrupter = struct {
    stop_after: u32,
    by_deadline: bool,
    metrics: Metrics = .{},
    codegen_polls: u32 = 0,
    strays: u32 = 0,

    const deadline = 1000;
    threadlocal var is_caller = false;

    fn cancelled(context: ?*anyopaque) bool {
        const self: *Interrupter = @ptrCast(@alignCast(context.?));
        if (!is_caller) _ = @atomicRmw(u32, &self.strays, .Add, 1, .monotonic);
        // Set once optimization is over; the next poll belongs to codegen.
        if (self.metrics.optimize_ns == null) return false;
        self.codegen_polls += 1;
        return !self.by_deadline and self.codegen_polls == self.stop_after;
    }

    fn now(context: ?*anyopaque) error{ClockFailed}!u64 {
        const self: *Interrupter = @ptrCast(@alignCast(context.?));
        return if (self.by_deadline and self.codegen_polls >= self.stop_after) deadline else 1;
    }

    fn control(self: *Interrupter) Control {
        return .{
            .context = self,
            .cancelled = cancelled,
            .monotonic_ns = now,
            .deadline_ns = deadline,
            .remaining_polls = 1_000_000,
        };
    }
};

test "a control interrupts codegen between functions at any job count" {
    var wasm = try buildModule();
    defer wasm.deinit(allocator);
    Interrupter.is_caller = true;
    defer Interrupter.is_caller = false;
    const compile = wamr.component_aot_compile.compileCoreWasm;
    for ([_]wamr.passes.TargetArch{ .x86_64, .aarch64 }) |target| for ([_]u32{ 1, 8 }) |jobs| {
        for ([_]bool{ false, true }) |by_deadline| {
            var interrupter: Interrupter = .{ .stop_after = 5, .by_deadline = by_deadline };
            var control = interrupter.control();
            try testing.expectError(error.CompileCancelled, compile(allocator, wasm.items, .{
                .target_arch = target,
                .jobs = jobs,
                .control = &control,
                .metrics = &interrupter.metrics,
            }));
            try testing.expectEqual(5, interrupter.codegen_polls);
            try testing.expectEqual(0, interrupter.metrics.code_bytes);
            try testing.expectEqual(0, interrupter.strays);
        }

        var plain: Interrupter = .{ .stop_after = std.math.maxInt(u32), .by_deadline = false };
        var generous = plain.control();
        const expected = try compile(allocator, wasm.items, .{ .target_arch = target });
        defer allocator.free(expected);
        const actual = try compile(allocator, wasm.items, .{
            .target_arch = target,
            .jobs = jobs,
            .control = &generous,
            .metrics = &plain.metrics,
        });
        defer allocator.free(actual);
        try testing.expectEqualSlices(u8, expected, actual);
        try testing.expectEqual(0, plain.strays);

        var small = plain.control();
        small.max_code_bytes = plain.metrics.code_bytes / 2;
        try testing.expectError(error.CodeLimitExceeded, compile(allocator, wasm.items, .{ .target_arch = target, .jobs = jobs, .control = &small }));
        var brief: Control = .{ .remaining_polls = 1 };
        try testing.expectError(error.CompileLimitExceeded, compile(allocator, wasm.items, .{ .target_arch = target, .jobs = jobs, .control = &brief }));
    };
}

test "a code size limit holds for functions taken from a codegen cache" {
    var wasm = try buildModule();
    defer wasm.deinit(allocator);
    const compile = wamr.component_aot_compile.compileCoreWasmCached;
    for ([_]wamr.passes.TargetArch{ .x86_64, .aarch64 }) |target| {
        var metrics: Metrics = .{};
        var produced: ?wamr.codegen_cache.Cache = null;
        defer if (produced) |*cache| cache.deinit(allocator);
        const expected = try compile(allocator, wasm.items, .{ .target_arch = target, .metrics = &metrics }, .{ .produced = &produced });
        defer allocator.free(expected);
        const cache = &produced.?;

        // First every function comes from the cache, then two in three do.
        for ([_]bool{ false, true }) |partial| {
            if (partial) for (cache.functions, 0..) |*entry, i| if (i % 3 == 0) {
                entry.ir_sha256 = @splat(0);
            };
            for ([_]u32{ 1, 8 }) |jobs| {
                // Too small for one function, for the last one, and just right.
                for ([_]usize{ 1, metrics.code_bytes - 1 }) |limit| {
                    var control: Control = .{ .remaining_polls = 1_000_000, .max_code_bytes = limit };
                    try testing.expectError(error.CodeLimitExceeded, compile(
                        allocator,
                        wasm.items,
                        .{ .target_arch = target, .jobs = jobs, .control = &control },
                        .{ .reuse = cache },
                    ));
                }
                var control: Control = .{ .remaining_polls = 1_000_000, .max_code_bytes = metrics.code_bytes };
                const actual = try compile(
                    allocator,
                    wasm.items,
                    .{ .target_arch = target, .jobs = jobs, .control = &control },
                    .{ .reuse = cache },
                );
                defer allocator.free(actual);
                try testing.expectEqualSlices(u8, expected, actual);
            }
        }
    }
}

test "a code size limit counts lazy entry stubs" {
    var wasm = try buildModule();
    defer wasm.deinit(allocator);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const module = try wamr.loader.load(wasm.items, arena.allocator());
    var ir_module = try wamr.frontend.lowerModule(&module, allocator);
    defer ir_module.deinit();

    const all: [leaf_count + caller_count]bool = @splat(true);
    const stubs_only = struct {
        fn compile(module_ir: *const wamr.ir.IrModule, limit: usize) !usize {
            var control: Control = .{ .remaining_polls = 1_000_000, .max_code_bytes = limit };
            const result = try wamr.x86_64_compile.compileModuleCachedWithOptions(module_ir, null, allocator, .{
                .control = &control,
                .lazy_skip = &all,
                .lazy_entry_stubs = &all,
            });
            defer {
                allocator.free(result.code);
                allocator.free(result.offsets);
                for (result.cache_functions) |entry| entry.deinit(allocator);
                allocator.free(result.cache_functions);
            }
            return result.code.len;
        }
    }.compile;
    const size = try stubs_only(&ir_module, std.math.maxInt(usize));
    try testing.expectEqual(size, try stubs_only(&ir_module, size));
    try testing.expectError(error.CodeLimitExceeded, stubs_only(&ir_module, size - 1));
}

test "AArch64 code generation without a cache obeys the compile control" {
    var wasm = try buildModule();
    defer wasm.deinit(allocator);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var wasm_module = try wamr.loader.load(wasm.items, arena.allocator());
    var module = try wamr.frontend.lowerModule(&wasm_module, allocator);
    defer module.deinit();
    const compile = wamr.aarch64_compile;
    const leaf = &module.functions.items[0];

    const module_code = try compile.compileModule(&module, allocator);
    defer allocator.free(module_code.code);
    defer allocator.free(module_code.offsets);
    const leaf_code = try compile.compileFunction(leaf, allocator);
    defer allocator.free(leaf_code);

    for ([_]Control{
        .{ .remaining_polls = module.functions.items.len, .max_code_bytes = module_code.code.len - 1 },
        .{ .remaining_polls = module.functions.items.len, .max_code_bytes = 1 },
    }) |limits| {
        var control = limits;
        try testing.expectError(error.CodeLimitExceeded, compile.compileModuleWithOptions(&module, allocator, .{ .control = &control }));
    }
    var brief: Control = .{ .remaining_polls = module.functions.items.len - 1 };
    try testing.expectError(error.CompileLimitExceeded, compile.compileModuleWithOptions(&module, allocator, .{ .control = &brief }));
    var exact: Control = .{ .remaining_polls = module.functions.items.len, .max_code_bytes = module_code.code.len };
    const again = try compile.compileModuleWithOptions(&module, allocator, .{ .control = &exact });
    defer allocator.free(again.code);
    defer allocator.free(again.offsets);
    try testing.expectEqualSlices(u8, module_code.code, again.code);

    var small: Control = .{ .remaining_polls = 1, .max_code_bytes = leaf_code.len - 1 };
    try testing.expectError(error.CodeLimitExceeded, compile.compileFunctionWithOptions(leaf, allocator, .{ .control = &small }));
    var spent: Control = .{ .remaining_polls = 0 };
    try testing.expectError(error.CompileLimitExceeded, compile.compileFunctionWithOptions(leaf, allocator, .{ .control = &spent }));
}
