//! `--invoke <export>[=arg1,arg2,...]` support for `wamr run`.
//!
//! Parses named export invocation specifications, validates and parses typed
//! scalar arguments (`i32`, `i64`, `f32`, `f64`), executes the export in
//! interpreter or AOT/JIT mode with all active sandbox limits, and formats
//! typed return values deterministically to stdout (one per line; empty for void).

const std = @import("std");
const wamr = @import("wamr");
const sandbox = @import("sandbox.zig");

pub const InvokeSpec = struct {
    export_name: []const u8,
    raw_args: []const u8,
};

pub const ParseOutcome = sandbox.ParseOutcome;

pub const ParseArgsError = error{
    ArgCountMismatch,
    InvalidArgumentLiteral,
    UnsupportedParamType,
    OutOfMemory,
};

pub const ArgParseDetail = struct {
    expected_count: usize = 0,
    actual_count: usize = 0,
    arg_index: usize = 0,
    bad_token: []const u8 = "",
    bad_type: ?wamr.types.ValType = null,
};

/// Split `<export>[=arg1,arg2,...]` into export name and raw comma-separated args.
pub fn parseSpec(spec: []const u8) error{EmptyExportName}!InvokeSpec {
    if (spec.len == 0) return error.EmptyExportName;
    if (std.mem.indexOfScalar(u8, spec, '=')) |eq| {
        if (eq == 0) return error.EmptyExportName;
        return .{
            .export_name = spec[0..eq],
            .raw_args = spec[eq + 1 ..],
        };
    }
    return .{ .export_name = spec, .raw_args = "" };
}

/// Parse `--invoke <export>[=args]` or `--invoke=<export>[=args]`.
pub fn tryParseArg(out: *?InvokeSpec, args: []const []const u8, index: *usize) ParseOutcome {
    const arg = args[index.*];
    const is_exact = std.mem.eql(u8, arg, "--invoke");
    const is_eq = std.mem.startsWith(u8, arg, "--invoke=");
    if (!is_exact and !is_eq) return .not_matched;

    if (out.* != null) {
        std.debug.print("error: --invoke specified more than once\n", .{});
        return .{ .err = 2 };
    }
    const raw = if (is_exact) blk: {
        if (index.* + 1 >= args.len) {
            std.debug.print("error: --invoke requires <export>[=arg1,arg2,...]\n", .{});
            return .{ .err = 2 };
        }
        index.* += 1;
        break :blk args[index.*];
    } else arg["--invoke=".len..];

    out.* = parseSpec(raw) catch {
        std.debug.print("error: invalid --invoke value '{s}' (missing export name)\n", .{raw});
        return .{ .err = 2 };
    };
    return .matched;
}

fn parseSignedInt(comptime I: type, comptime U: type, token: []const u8) error{InvalidArgumentLiteral}!I {
    if (token.len == 0) return error.InvalidArgumentLiteral;
    for (token) |c| {
        if (c == '_' or std.ascii.isWhitespace(c)) return error.InvalidArgumentLiteral;
    }

    var negative = false;
    var rest = token;
    if (rest[0] == '-') {
        negative = true;
        rest = rest[1..];
    } else if (rest[0] == '+') {
        rest = rest[1..];
    }
    if (rest.len == 0) return error.InvalidArgumentLiteral;

    if (rest.len >= 2 and rest[0] == '0' and (rest[1] == 'x' or rest[1] == 'X')) {
        const digits = rest[2..];
        if (digits.len == 0) return error.InvalidArgumentLiteral;
        if (digits[0] == '+' or digits[0] == '-') return error.InvalidArgumentLiteral;
        const uval = std.fmt.parseInt(U, digits, 16) catch return error.InvalidArgumentLiteral;
        if (!negative) return @bitCast(uval);
        if (uval == 0) return 0;
        const min_mag: U = @as(U, 1) << (@bitSizeOf(I) - 1);
        if (uval == min_mag) return std.math.minInt(I);
        if (uval > min_mag) return error.InvalidArgumentLiteral;
        return -@as(I, @intCast(uval));
    }

    return std.fmt.parseInt(I, token, 10) catch return error.InvalidArgumentLiteral;
}

fn parseFloat(comptime F: type, token: []const u8) error{InvalidArgumentLiteral}!F {
    if (token.len == 0) return error.InvalidArgumentLiteral;
    for (token) |c| {
        if (c == '_' or std.ascii.isWhitespace(c)) return error.InvalidArgumentLiteral;
    }
    if (std.ascii.eqlIgnoreCase(token, "nan") or std.ascii.eqlIgnoreCase(token, "+nan")) {
        return std.math.nan(F);
    }
    if (std.ascii.eqlIgnoreCase(token, "-nan")) {
        return -std.math.nan(F);
    }
    if (std.ascii.eqlIgnoreCase(token, "inf") or
        std.ascii.eqlIgnoreCase(token, "+inf") or
        std.ascii.eqlIgnoreCase(token, "infinity") or
        std.ascii.eqlIgnoreCase(token, "+infinity"))
    {
        return std.math.inf(F);
    }
    if (std.ascii.eqlIgnoreCase(token, "-inf") or std.ascii.eqlIgnoreCase(token, "-infinity")) {
        return -std.math.inf(F);
    }
    return std.fmt.parseFloat(F, token) catch return error.InvalidArgumentLiteral;
}

/// Parse comma-separated CLI argument tokens against `param_types`.
/// Caller owns the returned slice and must free it with `allocator`.
pub fn parseTypedArgs(
    allocator: std.mem.Allocator,
    raw_args: []const u8,
    param_types: []const wamr.types.ValType,
    detail_out: ?*ArgParseDetail,
) ParseArgsError![]wamr.types.Value {
    var tokens: std.ArrayListUnmanaged([]const u8) = .empty;
    defer tokens.deinit(allocator);

    if (raw_args.len > 0) {
        var it = std.mem.splitScalar(u8, raw_args, ',');
        while (it.next()) |tok| {
            if (tok.len == 0) {
                if (detail_out) |d| d.* = .{
                    .expected_count = param_types.len,
                    .actual_count = tokens.items.len + 1,
                    .arg_index = tokens.items.len,
                    .bad_token = tok,
                };
                return error.InvalidArgumentLiteral;
            }
            try tokens.append(allocator, tok);
        }
    }

    if (tokens.items.len != param_types.len) {
        if (detail_out) |d| d.* = .{
            .expected_count = param_types.len,
            .actual_count = tokens.items.len,
        };
        return error.ArgCountMismatch;
    }

    for (param_types, 0..) |pt, idx| {
        switch (pt) {
            .i32, .i64, .f32, .f64 => {},
            else => {
                if (detail_out) |d| d.* = .{
                    .expected_count = param_types.len,
                    .actual_count = tokens.items.len,
                    .arg_index = idx,
                    .bad_type = pt,
                };
                return error.UnsupportedParamType;
            },
        }
    }

    const values = try allocator.alloc(wamr.types.Value, param_types.len);
    errdefer allocator.free(values);

    for (param_types, tokens.items, 0..) |pt, tok, idx| {
        values[idx] = switch (pt) {
            .i32 => .{ .i32 = parseSignedInt(i32, u32, tok) catch {
                if (detail_out) |d| d.* = .{ .arg_index = idx, .bad_token = tok, .bad_type = pt };
                return error.InvalidArgumentLiteral;
            } },
            .i64 => .{ .i64 = parseSignedInt(i64, u64, tok) catch {
                if (detail_out) |d| d.* = .{ .arg_index = idx, .bad_token = tok, .bad_type = pt };
                return error.InvalidArgumentLiteral;
            } },
            .f32 => .{ .f32 = parseFloat(f32, tok) catch {
                if (detail_out) |d| d.* = .{ .arg_index = idx, .bad_token = tok, .bad_type = pt };
                return error.InvalidArgumentLiteral;
            } },
            .f64 => .{ .f64 = parseFloat(f64, tok) catch {
                if (detail_out) |d| d.* = .{ .arg_index = idx, .bad_token = tok, .bad_type = pt };
                return error.InvalidArgumentLiteral;
            } },
            else => unreachable,
        };
    }

    return values;
}

pub fn printParseArgsError(export_name: []const u8, err: ParseArgsError, detail: ArgParseDetail) void {
    switch (err) {
        error.ArgCountMismatch => std.debug.print(
            "error: export '{s}' expects {d} argument(s), got {d}\n",
            .{ export_name, detail.expected_count, detail.actual_count },
        ),
        error.UnsupportedParamType => std.debug.print(
            "error: export '{s}' parameter {d} has unsupported type '{s}' for --invoke (supported: i32, i64, f32, f64)\n",
            .{ export_name, detail.arg_index, if (detail.bad_type) |t| @tagName(t) else "unknown" },
        ),
        error.InvalidArgumentLiteral => {
            if (detail.bad_type) |t| {
                std.debug.print(
                    "error: invalid {s} argument '{s}' for export '{s}' parameter {d}\n",
                    .{ @tagName(t), detail.bad_token, export_name, detail.arg_index },
                );
            } else {
                std.debug.print(
                    "error: invalid empty argument at position {d} for export '{s}'\n",
                    .{ detail.arg_index, export_name },
                );
            }
        },
        error.OutOfMemory => std.debug.print("error: out of memory parsing --invoke arguments\n", .{}),
    }
}

fn formatFloat(comptime F: type, buf: []u8, v: F) ![]const u8 {
    if (std.math.isNan(v)) return if (std.math.signbit(v)) "-nan" else "nan";
    if (std.math.isPositiveInf(v)) return "inf";
    if (std.math.isNegativeInf(v)) return "-inf";
    return std.fmt.bufPrint(buf, "{d}", .{v});
}

/// Format a single scalar `Value` into `buf`.
pub fn formatValue(buf: []u8, val: wamr.types.Value) error{ NoSpaceLeft, UnsupportedResultType }![]const u8 {
    return switch (val) {
        .i32 => |v| std.fmt.bufPrint(buf, "{d}", .{v}),
        .i64 => |v| std.fmt.bufPrint(buf, "{d}", .{v}),
        .f32 => |v| formatFloat(f32, buf, v),
        .f64 => |v| formatFloat(f64, buf, v),
        else => error.UnsupportedResultType,
    };
}

/// Format a slice of return values as newline-terminated lines (empty for void).
pub fn allocFormatResults(allocator: std.mem.Allocator, results: []const wamr.types.Value) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    var scratch: [128]u8 = undefined;
    for (results) |val| {
        const text = try formatValue(&scratch, val);
        try out.appendSlice(allocator, text);
        try out.append(allocator, '\n');
    }
    return out.toOwnedSlice(allocator);
}

fn writeStdout(io: std.Io, text: []const u8) void {
    if (text.len == 0) return;
    var stdout_file = std.Io.File.stdout();
    stdout_file.writeStreamingAll(io, text) catch {};
}

fn scalarResultToValue(res: wamr.aot_runtime.ScalarResult) ?wamr.types.Value {
    return switch (res) {
        .i32 => |v| .{ .i32 = v },
        .i64 => |v| .{ .i64 = v },
        .f32 => |v| .{ .f32 = v },
        .f64 => |v| .{ .f64 = v },
        .void, .funcref, .externref => null,
    };
}

/// Pre-validate `--invoke` against a core `.wasm` module before JIT compilation
/// so bad export names, arity mismatches, invalid literals, and unsupported
/// parameter/result types (e.g. `v128`) fail fast with exit code 2.
pub fn validateCoreWasm(allocator: std.mem.Allocator, wasm_data: []const u8, spec: InvokeSpec) u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const module = wamr.loader.load(wasm_data, arena.allocator()) catch return 0;
    const exp = module.findExport(spec.export_name, .function) orelse {
        std.debug.print("error: exported function '{s}' not found\n", .{spec.export_name});
        return 2;
    };
    const func_type = module.getFuncType(exp.index) orelse {
        std.debug.print("error: exported function '{s}' has no function type\n", .{spec.export_name});
        return 2;
    };
    for (func_type.results, 0..) |rt, idx| {
        switch (rt) {
            .i32, .i64, .f32, .f64 => {},
            else => {
                std.debug.print(
                    "error: export '{s}' result {d} has unsupported type '{s}' for --invoke\n",
                    .{ spec.export_name, idx, @tagName(rt) },
                );
                return 2;
            },
        }
    }
    var detail: ArgParseDetail = .{};
    const parsed = parseTypedArgs(allocator, spec.raw_args, func_type.params, &detail) catch |err| {
        printParseArgsError(spec.export_name, err, detail);
        return 2;
    };
    allocator.free(parsed);
    return 0;
}

/// Execute a named export in interpreter mode using caller-owned watchdog,
/// cancellation flag, and shared fuel budget (so lifetimes outlive `endThreadGroup`).
pub fn executeInterpreter(
    io: std.Io,
    allocator: std.mem.Allocator,
    module: *const wamr.types.WasmModule,
    module_inst: *wamr.types.ModuleInstance,
    wasi_ctx: *wamr.WasiProcessState,
    manager: ?*wamr.thread_manager.ThreadManager,
    wd: *const sandbox.Watchdog,
    cancel_ptr: ?*const std.atomic.Value(u32),
    remaining_fuel: *u64,
    stack_size: u32,
    spec: InvokeSpec,
) u8 {
    const exp = module.findExport(spec.export_name, .function) orelse {
        std.debug.print("error: exported function '{s}' not found\n", .{spec.export_name});
        return 2;
    };
    const func_type = module.getFuncType(exp.index) orelse {
        std.debug.print("error: exported function '{s}' has no function type\n", .{spec.export_name});
        return 2;
    };
    for (func_type.results, 0..) |rt, idx| {
        switch (rt) {
            .i32, .i64, .f32, .f64 => {},
            else => {
                std.debug.print(
                    "error: export '{s}' result {d} has unsupported type '{s}' for --invoke\n",
                    .{ spec.export_name, idx, @tagName(rt) },
                );
                return 2;
            },
        }
    }

    var detail: ArgParseDetail = .{};
    const parsed_args = parseTypedArgs(allocator, spec.raw_args, func_type.params, &detail) catch |err| {
        printParseArgsError(spec.export_name, err, detail);
        return 2;
    };
    defer allocator.free(parsed_args);

    if (module.start_function != null) {
        wamr.instance.runStartFunctionWithOptions(module_inst, .{
            .fuel = remaining_fuel.*,
            .cancel_flag = cancel_ptr,
            .remaining_fuel_out = remaining_fuel,
        }) catch |err| {
            if (manager) |tm| tm.signalTrap();
            if (wasi_ctx.getExitCode()) |code| return @truncate(code);
            sandbox.printInterpTrapError(err, wd.didTimeout());
            return 1;
        };
    }

    const env = wamr.exec_env.ExecEnv.create(module_inst, stack_size, allocator) catch |err| {
        std.debug.print("Error: failed to create execution environment: {s}\n", .{@errorName(err)});
        return 1;
    };
    defer env.destroy();

    for (parsed_args) |v| {
        env.push(v) catch |err| {
            std.debug.print("Error: failed to push argument: {s}\n", .{@errorName(err)});
            return 1;
        };
    }

    wamr.interp.executeFunctionWithOptions(env, exp.index, .{
        .fuel = remaining_fuel.*,
        .cancel_flag = cancel_ptr,
        .remaining_fuel_out = remaining_fuel,
    }) catch |err| {
        if (manager) |tm| tm.signalTrap();
        if (wasi_ctx.terminalOutcome()) |winner| {
            if (winner.kind == .exit) return @truncate(winner.code);
        }
        sandbox.printInterpTrapError(err, wd.didTimeout());
        return 1;
    };

    if (wasi_ctx.terminalOutcome()) |winner| {
        if (winner.kind == .exit) return @truncate(winner.code);
    }

    const result_count = func_type.results.len;
    const results = allocator.alloc(wamr.types.Value, result_count) catch return 1;
    defer allocator.free(results);
    var i: usize = result_count;
    while (i > 0) {
        i -= 1;
        results[i] = env.pop() catch return 1;
    }

    const formatted = allocFormatResults(allocator, results) catch return 1;
    defer allocator.free(formatted);
    writeStdout(io, formatted);
    return 0;
}

/// Execute a named export in AOT/JIT mode using caller-owned watchdog
/// (so its lifetime outlives `endThreadGroup`).
pub fn executeAot(
    io: std.Io,
    allocator: std.mem.Allocator,
    aot_module: *const wamr.aot_loader.AotModule,
    aot_inst: *wamr.aot_runtime.AotInstance,
    ctx: *wamr.WasiCtx,
    manager: ?*wamr.thread_manager.ThreadManager,
    wd: *const sandbox.Watchdog,
    spec: InvokeSpec,
) u8 {
    const func_idx = wamr.aot_runtime.findExportFunc(aot_inst, spec.export_name) orelse {
        std.debug.print("error: exported function '{s}' not found\n", .{spec.export_name});
        return 2;
    };
    const func_type = wamr.aot_runtime.findExportFuncType(aot_inst, func_idx) orelse {
        std.debug.print("error: exported function '{s}' has no function type metadata\n", .{spec.export_name});
        return 2;
    };
    for (func_type.results, 0..) |rt, idx| {
        switch (rt) {
            .i32, .i64, .f32, .f64 => {},
            else => {
                std.debug.print(
                    "error: export '{s}' result {d} has unsupported type '{s}' for --invoke\n",
                    .{ spec.export_name, idx, @tagName(rt) },
                );
                return 2;
            },
        }
    }
    if (func_type.results.len > 16) {
        std.debug.print("error: export '{s}' returns too many values ({d} > 16)\n", .{ spec.export_name, func_type.results.len });
        return 2;
    }

    var detail: ArgParseDetail = .{};
    const parsed_args = parseTypedArgs(allocator, spec.raw_args, func_type.params, &detail) catch |err| {
        printParseArgsError(spec.export_name, err, detail);
        return 2;
    };
    defer allocator.free(parsed_args);

    if (aot_module.start_function) |start_idx| {
        var start_results: [0]wamr.aot_runtime.ScalarResult = .{};
        _ = wamr.aot_runtime.callFuncScalar(
            aot_inst,
            start_idx,
            &.{},
            &.{},
            &.{},
            &start_results,
        ) catch |err| {
            if (manager) |tm| tm.signalTrap();
            if (ctx.terminalOutcome()) |winner| {
                if (winner.kind == .exit) return @intCast(winner.code & 0xFF);
            }
            sandbox.printAotTrapError(aot_inst, err, wd.didTimeout());
            return 1;
        };
    }

    var raw_results: [16]wamr.aot_runtime.ScalarResult = undefined;
    const out_slice = wamr.aot_runtime.callFuncScalar(
        aot_inst,
        func_idx,
        func_type.params,
        func_type.results,
        parsed_args,
        raw_results[0..func_type.results.len],
    ) catch |err| {
        if (manager) |tm| tm.signalTrap();
        if (ctx.terminalOutcome()) |winner| {
            if (winner.kind == .exit) return @intCast(winner.code & 0xFF);
        }
        sandbox.printAotTrapError(aot_inst, err, wd.didTimeout());
        return 1;
    };

    if (ctx.terminalOutcome()) |winner| {
        if (winner.kind == .exit) return @intCast(winner.code & 0xFF);
    }

    var values_buf: [16]wamr.types.Value = undefined;
    for (out_slice, 0..) |sr, idx| {
        values_buf[idx] = scalarResultToValue(sr) orelse {
            std.debug.print("error: unsupported result value for --invoke\n", .{});
            return 2;
        };
    }
    const formatted = allocFormatResults(allocator, values_buf[0..out_slice.len]) catch return 1;
    defer allocator.free(formatted);
    writeStdout(io, formatted);
    return 0;
}

// ── Unit tests ──────────────────────────────────────────────────────────────

const testing = std.testing;

test "invoke: parseSpec handles zero-arg, args, and rejects empty names" {
    const s0 = try parseSpec("foo");
    try testing.expectEqualStrings("foo", s0.export_name);
    try testing.expectEqualStrings("", s0.raw_args);

    const s1 = try parseSpec("add=1,2");
    try testing.expectEqualStrings("add", s1.export_name);
    try testing.expectEqualStrings("1,2", s1.raw_args);

    const s2 = try parseSpec("fn=");
    try testing.expectEqualStrings("fn", s2.export_name);
    try testing.expectEqualStrings("", s2.raw_args);

    try testing.expectError(error.EmptyExportName, parseSpec(""));
    try testing.expectError(error.EmptyExportName, parseSpec("=1,2"));
}

test "invoke: tryParseArg accepts --invoke VAL and --invoke=VAL and rejects duplicates" {
    var spec: ?InvokeSpec = null;
    const args1 = [_][]const u8{ "--invoke", "add=3,4" };
    var i: usize = 0;
    try testing.expectEqual(ParseOutcome.matched, tryParseArg(&spec, &args1, &i));
    try testing.expectEqual(@as(usize, 1), i);
    try testing.expectEqualStrings("add", spec.?.export_name);
    try testing.expectEqualStrings("3,4", spec.?.raw_args);

    // Duplicate rejected
    const args2 = [_][]const u8{"--invoke=other"};
    var j: usize = 0;
    try testing.expectEqual(ParseOutcome{ .err = 2 }, tryParseArg(&spec, &args2, &j));

    // Missing value rejected
    var spec3: ?InvokeSpec = null;
    const args3 = [_][]const u8{"--invoke"};
    var k: usize = 0;
    try testing.expectEqual(ParseOutcome{ .err = 2 }, tryParseArg(&spec3, &args3, &k));
}

test "invoke: parseTypedArgs parses i32/i64 decimal & hex and f32/f64 specials" {
    const param_types = [_]wamr.types.ValType{ .i32, .i32, .i32, .i64, .i64, .f32, .f64, .f64, .f64 };
    const vals = try parseTypedArgs(
        testing.allocator,
        "-42,0xffffffff,-0x80000000,9223372036854775807,0xffffffffffffffff,3.5,nan,inf,-inf",
        &param_types,
        null,
    );
    defer testing.allocator.free(vals);

    try testing.expectEqual(@as(i32, -42), vals[0].i32);
    try testing.expectEqual(@as(i32, -1), vals[1].i32);
    try testing.expectEqual(std.math.minInt(i32), vals[2].i32);
    try testing.expectEqual(std.math.maxInt(i64), vals[3].i64);
    try testing.expectEqual(@as(i64, -1), vals[4].i64);
    try testing.expectEqual(@as(f32, 3.5), vals[5].f32);
    try testing.expect(std.math.isNan(vals[6].f64));
    try testing.expect(std.math.isPositiveInf(vals[7].f64));
    try testing.expect(std.math.isNegativeInf(vals[8].f64));
}

test "invoke: parseTypedArgs rejects bad arity, overflow, empty tokens, and unsupported types" {
    // Arity mismatch
    try testing.expectError(
        error.ArgCountMismatch,
        parseTypedArgs(testing.allocator, "1,2", &.{.i32}, null),
    );
    try testing.expectError(
        error.ArgCountMismatch,
        parseTypedArgs(testing.allocator, "", &.{.i32}, null),
    );
    // Overflow & bad literals
    try testing.expectError(
        error.InvalidArgumentLiteral,
        parseTypedArgs(testing.allocator, "2147483648", &.{.i32}, null),
    );
    try testing.expectError(
        error.InvalidArgumentLiteral,
        parseTypedArgs(testing.allocator, "-0x80000001", &.{.i32}, null),
    );
    try testing.expectError(
        error.InvalidArgumentLiteral,
        parseTypedArgs(testing.allocator, "1,,2", &.{ .i32, .i32, .i32 }, null),
    );
    try testing.expectError(
        error.InvalidArgumentLiteral,
        parseTypedArgs(testing.allocator, "not_a_float", &.{.f64}, null),
    );
    // Unsupported param type
    try testing.expectError(
        error.UnsupportedParamType,
        parseTypedArgs(testing.allocator, "0", &.{.v128}, null),
    );
}

test "invoke: allocFormatResults formats void, scalar, multi-value, nan, and inf" {
    const empty = try allocFormatResults(testing.allocator, &.{});
    defer testing.allocator.free(empty);
    try testing.expectEqualStrings("", empty);

    const vals = [_]wamr.types.Value{
        .{ .i32 = -7 },
        .{ .i64 = 1234567890123 },
        .{ .f32 = 2.5 },
        .{ .f64 = std.math.nan(f64) },
        .{ .f64 = std.math.inf(f64) },
        .{ .f64 = -std.math.inf(f64) },
    };
    const out = try allocFormatResults(testing.allocator, &vals);
    defer testing.allocator.free(out);
    try testing.expectEqualStrings("-7\n1234567890123\n2.5\nnan\ninf\n-inf\n", out);
}
