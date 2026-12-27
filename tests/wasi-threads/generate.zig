const std = @import("std");
const zabt = @import("zabt");

const AtomicMarkers = struct {
    loads: usize,
    stores: usize,
    rmw_adds: usize,
    cmpxchgs: usize,
    wait32s: usize,
    wait64s: usize,
    notifies: usize,
};

fn replaceAll(
    allocator: std.mem.Allocator,
    input: []const u8,
    needle: []const u8,
    replacement: []const u8,
) ![]u8 {
    var output: std.ArrayListUnmanaged(u8) = .empty;
    errdefer output.deinit(allocator);
    var cursor: usize = 0;
    while (std.mem.indexOfPos(u8, input, cursor, needle)) |found| {
        try output.appendSlice(allocator, input[cursor..found]);
        try output.appendSlice(allocator, replacement);
        cursor = found + needle.len;
    }
    try output.appendSlice(allocator, input[cursor..]);
    return output.toOwnedSlice(allocator);
}

fn rewriteAtomicText(
    allocator: std.mem.Allocator,
    source: []const u8,
) !struct { source: []u8, markers: AtomicMarkers } {
    const markers = AtomicMarkers{
        .loads = std.mem.count(u8, source, "i32.atomic.load"),
        .stores = std.mem.count(u8, source, "i32.atomic.store"),
        .rmw_adds = std.mem.count(u8, source, "i32.atomic.rmw.add"),
        .cmpxchgs = std.mem.count(u8, source, "i32.atomic.rmw.cmpxchg"),
        .wait32s = std.mem.count(u8, source, "memory.atomic.wait32"),
        .wait64s = std.mem.count(u8, source, "memory.atomic.wait64"),
        .notifies = std.mem.count(u8, source, "memory.atomic.notify"),
    };
    // `memory.atomic.wait32` consumes [addr:i32, expected:i32, timeout:i64]
    // and produces i32; `drop drop` has the same stack effect and leaves a
    // recognisable byte pattern.
    var rewritten = try replaceAll(
        allocator,
        source,
        "memory.atomic.notify",
        "nop nop nop nop nop drop",
    );
    errdefer allocator.free(rewritten);
    var next = try replaceAll(
        allocator,
        rewritten,
        "memory.atomic.wait64",
        "nop nop nop nop drop drop",
    );
    allocator.free(rewritten);
    rewritten = next;
    next = try replaceAll(
        allocator,
        rewritten,
        "memory.atomic.wait32",
        "nop nop nop drop drop",
    );
    allocator.free(rewritten);
    rewritten = next;
    next = try replaceAll(
        allocator,
        rewritten,
        "i32.atomic.rmw.cmpxchg",
        "drop drop i32.load",
    );
    allocator.free(rewritten);
    rewritten = next;
    next = try replaceAll(
        allocator,
        rewritten,
        "i32.atomic.rmw.add",
        "nop nop nop i32.rotr",
    );
    allocator.free(rewritten);
    rewritten = next;
    next = try replaceAll(
        allocator,
        rewritten,
        "i32.atomic.load",
        "nop nop nop nop i32.load",
    );
    allocator.free(rewritten);
    rewritten = next;
    next = try replaceAll(
        allocator,
        rewritten,
        "i32.atomic.store",
        "nop nop i32.store",
    );
    allocator.free(rewritten);
    return .{ .source = next, .markers = markers };
}

fn lowerAtomicMarkers(
    allocator: std.mem.Allocator,
    module: *zabt.Module.Module,
    expected: AtomicMarkers,
) !void {
    var actual = AtomicMarkers{
        .loads = 0,
        .stores = 0,
        .rmw_adds = 0,
        .cmpxchgs = 0,
        .wait32s = 0,
        .wait64s = 0,
        .notifies = 0,
    };
    for (module.funcs.items) |*function| {
        if (function.is_import or function.code_bytes.len == 0) continue;
        var output: std.ArrayListUnmanaged(u8) = .empty;
        errdefer output.deinit(allocator);
        var i: usize = 0;
        while (i < function.code_bytes.len) : (i += 1) {
            const remaining = function.code_bytes[i..];
            if (std.mem.startsWith(u8, remaining, &.{ 0x01, 0x01, 0x01, 0x01, 0x01, 0x1A })) {
                // memory.atomic.notify align=2 (4-byte) offset=0
                try output.appendSlice(allocator, &.{ 0xfe, 0x00, 0x02, 0x00 });
                i += 5;
                actual.notifies += 1;
            } else if (std.mem.startsWith(u8, remaining, &.{ 0x01, 0x01, 0x01, 0x01, 0x1A, 0x1A })) {
                // memory.atomic.wait64 align=3 (8-byte) offset=0
                try output.appendSlice(allocator, &.{ 0xfe, 0x02, 0x03, 0x00 });
                i += 5;
                actual.wait64s += 1;
            } else if (std.mem.startsWith(u8, remaining, &.{ 0x01, 0x01, 0x01, 0x1A, 0x1A })) {
                // memory.atomic.wait32 align=2 (4-byte) offset=0
                try output.appendSlice(allocator, &.{ 0xfe, 0x01, 0x02, 0x00 });
                i += 4;
                actual.wait32s += 1;
            } else if (std.mem.startsWith(u8, remaining, &.{ 0x01, 0x01, 0x01, 0x78 })) {
                try output.appendSlice(allocator, &.{ 0xfe, 0x1e, 0x02, 0x00 });
                i += 3;
                actual.rmw_adds += 1;
            } else if (std.mem.startsWith(u8, remaining, &.{ 0x1a, 0x1a, 0x28, 0x02, 0x00 })) {
                try output.appendSlice(allocator, &.{ 0xfe, 0x48, 0x02, 0x00 });
                i += 4;
                actual.cmpxchgs += 1;
            } else if (std.mem.startsWith(u8, remaining, &.{ 0x01, 0x01, 0x36, 0x02 })) {
                try output.appendSlice(allocator, &.{ 0xfe, 0x17, 0x02 });
                i += 3;
                actual.stores += 1;
            } else if (std.mem.startsWith(u8, remaining, &.{ 0x01, 0x01, 0x01, 0x01, 0x28, 0x02 })) {
                // With a single `nop`, `local.get 1` before a plain load would match as well.
                try output.appendSlice(allocator, &.{ 0xfe, 0x10, 0x02 });
                i += 5;
                actual.loads += 1;
            } else {
                try output.append(allocator, function.code_bytes[i]);
            }
        }
        if (function.owns_code_bytes) allocator.free(function.code_bytes);
        function.code_bytes = try output.toOwnedSlice(allocator);
        function.owns_code_bytes = true;
    }
    if (actual.loads != expected.loads or
        actual.stores != expected.stores or
        actual.rmw_adds != expected.rmw_adds or
        actual.cmpxchgs != expected.cmpxchgs or
        actual.wait32s != expected.wait32s or
        actual.wait64s != expected.wait64s or
        actual.notifies != expected.notifies)
    {
        std.debug.print(
            "atomic marker mismatch: expected {d}/{d}/{d}/{d}/{d}/{d}/{d}, found {d}/{d}/{d}/{d}/{d}/{d}/{d}\n",
            .{
                expected.loads,
                expected.stores,
                expected.rmw_adds,
                expected.cmpxchgs,
                expected.wait32s,
                expected.wait64s,
                expected.notifies,
                actual.loads,
                actual.stores,
                actual.rmw_adds,
                actual.cmpxchgs,
                actual.wait32s,
                actual.wait64s,
                actual.notifies,
            },
        );
        return error.AtomicMarkerMismatch;
    }
}

pub fn main(init: std.process.Init) !u8 {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3 or args.len % 2 == 0) {
        std.debug.print(
            "usage: generate-wasi-thread-fixtures <input.wat> <output.wasm> [...]\n",
            .{},
        );
        return 2;
    }

    const cwd = std.Io.Dir.cwd();
    var i: usize = 1;
    while (i < args.len) : (i += 2) {
        const source = try cwd.readFileAlloc(
            init.io,
            args[i],
            allocator,
            std.Io.Limit.limited(zabt.max_input_file_size),
        );
        defer allocator.free(source);

        const rewritten = try rewriteAtomicText(allocator, source);
        defer allocator.free(rewritten.source);
        var module = zabt.text.Parser.parseModule(allocator, rewritten.source) catch |err| {
            std.debug.print("{s}: parse failed: {s}\n", .{ args[i], @errorName(err) });
            return 1;
        };
        defer module.deinit();

        // wazig-dev/zabt currently parses thread opcodes but does not accept
        // the WAT `shared` limits keyword. Keep the checked-in source readable
        // and set the corresponding binary-format bit before validation.
        for (module.memories.items) |*memory| {
            memory.type.limits.is_shared = true;
            if (!memory.type.limits.has_max) return error.SharedMemoryNeedsMaximum;
        }
        for (module.imports.items) |*import| {
            if (import.memory) |*memory| {
                memory.limits.is_shared = true;
                if (!memory.limits.has_max) return error.SharedMemoryNeedsMaximum;
            }
        }
        zabt.Validator.validate(&module, .{}) catch |err| {
            const basename = std.fs.path.basename(args[i]);
            const passive_data_validator_gap =
                (std.mem.eql(u8, basename, "passive-clobber.wat") and
                    err == error.InvalidDataIndex) or
                (std.mem.eql(u8, basename, "passive-clobber-v128.wat") and
                    err == error.TypeMismatch);
            const segment_offset_validator_gap =
                std.mem.eql(u8, basename, "mixed-active-passive.wat") and
                err == error.InvalidGlobalIndex;
            const tail_call_validator_gap =
                std.mem.eql(u8, basename, "terminate-recursive-child.wat") and
                err == error.TypeMismatch;
            if (!passive_data_validator_gap and !segment_offset_validator_gap and !tail_call_validator_gap) {
                std.debug.print(
                    "{s}: placeholder validation failed: {s}\n",
                    .{ args[i], @errorName(err) },
                );
                return 1;
            }
            // The pinned Zabt parser/writer supports passive data and
            // return_call syntax, but its validator does not fully model
            // data-count indices or tail-call typing, and only accepts an
            // imported global in a segment offset. Zamr's loader validates
            // the emitted binary in both fixture suites, so narrowly bypass
            // only these known cases.
            std.debug.print(
                "{s}: ignoring pinned Zabt validator gap ({s})\n",
                .{ args[i], @errorName(err) },
            );
        };
        try lowerAtomicMarkers(allocator, &module, rewritten.markers);
        const wasm = zabt.binary.writer.writeModule(allocator, &module) catch |err| {
            std.debug.print("{s}: write failed: {s}\n", .{ args[i], @errorName(err) });
            return 1;
        };
        defer allocator.free(wasm);
        try cwd.writeFile(init.io, .{ .sub_path = args[i + 1], .data = wasm });
    }
    return 0;
}
