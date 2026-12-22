//! Lowers the functions of a module to IR on several threads.

const std = @import("std");
const types = @import("../runtime/common/types.zig");
const ir = @import("ir/ir.zig");
const frontend = @import("frontend.zig");
const parallel = @import("parallel.zig");

const Allocator = std.mem.Allocator;

/// Bytes of wasm code that take about as long to lower as one IR instruction
/// takes to optimize.
const bytes_per_weight = 4;

/// Append every function of `wasm_module` to `ir_module` in order, using up to
/// `jobs` threads. Returns false, having done nothing, if the module is better
/// lowered by the caller's own loop.
pub fn lowerFunctions(wasm_module: *const types.WasmModule, ir_module: *ir.IrModule, jobs: u32) frontend.LowerError!bool {
    if (jobs <= 1) return false;
    const allocator = ir_module.allocator;
    const functions = wasm_module.functions;
    const weights = try allocator.alloc(u32, functions.len);
    defer allocator.free(weights);
    for (functions, weights) |*func, *weight| weight.* = @intCast(func.code.len / bytes_per_weight + 1);
    if (parallel.workerCount(weights, jobs) <= 1) return false;

    try ir_module.functions.ensureUnusedCapacity(allocator, functions.len);
    const lowered = try allocator.alloc(?ir.IrFunction, functions.len);
    defer allocator.free(lowered);
    @memset(lowered, null);
    errdefer for (lowered) |*slot| if (slot.*) |*func| func.deinit();

    var shared: Worker.Shared = .{ .wasm_module = wasm_module, .lowered = lowered, .allocator = allocator };
    if (try parallel.forEach(Worker, &shared, weights, jobs, allocator)) |failure| {
        // Lower it once more to print what the workers kept to themselves.
        const func = &functions[failure.index];
        var unexpected = try frontend.lowerFunction(func, &wasm_module.types[func.type_idx], wasm_module, allocator);
        unexpected.deinit();
        return @errorCast(failure.err);
    }
    for (lowered) |slot| ir_module.functions.appendAssumeCapacity(slot.?);
    return true;
}

const Worker = struct {
    pub const Shared = struct {
        wasm_module: *const types.WasmModule,
        lowered: []?ir.IrFunction,
        allocator: Allocator,
    };

    shared: *Shared,
    reports_suppressed: bool,

    pub fn init(shared: *Shared, _: usize) Worker {
        const previous = frontend.suppress_reports;
        frontend.suppress_reports = true;
        return .{ .shared = shared, .reports_suppressed = previous };
    }

    pub fn deinit(self: *Worker) void {
        frontend.suppress_reports = self.reports_suppressed;
    }

    pub fn run(self: *Worker, index: usize) frontend.LowerError!void {
        const shared = self.shared;
        const func = &shared.wasm_module.functions[index];
        shared.lowered[index] = try frontend.lowerFunction(
            func,
            &shared.wasm_module.types[func.type_idx],
            shared.wasm_module,
            shared.allocator,
        );
    }

    pub fn keepFailure(_: *Worker) void {}
};

test "threaded lowering keeps function order and reports the lowest bad function" {
    if (!parallel.supported) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const func_type: types.FuncType = .{ .params = &.{}, .results = &.{.i32} };
    var bodies: [40][4096]u8 = undefined;
    var functions: [bodies.len]types.WasmFunction = undefined;
    for (&bodies, &functions, 0..) |*body, *func, i| {
        // i32.const i; then nops up to a size that grows with the index.
        body[0] = 0x41;
        body[1] = @intCast(i);
        const len = 2000 + 40 * i;
        @memset(body[2 .. len - 1], 0x01);
        body[len - 1] = 0x0B;
        func.* = .{ .type_idx = 0, .func_type = func_type, .local_count = 0, .locals = &.{}, .code = body[0..len] };
    }
    const wasm_module: types.WasmModule = .{ .types = &.{func_type}, .functions = &functions };
    {
        var module = try frontend.lowerModuleControlled(&wasm_module, allocator, null, 8);
        defer module.deinit();
        try std.testing.expectEqual(functions.len, module.functions.items.len);
        for (module.functions.items, 0..) |*func, i| {
            try std.testing.expectEqual(@as(i32, @intCast(i)), func.blocks.items[0].instructions.items[0].op.iconst_32);
        }
    }
    // global.get of a missing global, and heavier functions with an opcode
    // that does not exist.
    bodies[9][2] = 0x23;
    bodies[9][3] = 0x05;
    for (30..bodies.len) |i| bodies[i][2] = 0xFF;
    for (0..50) |_| for ([_]u32{ 1, 8 }) |jobs| {
        try std.testing.expectError(error.InvalidBytecode, frontend.lowerModuleControlled(&wasm_module, allocator, null, jobs));
        try std.testing.expect(!frontend.suppress_reports);
    };
}
