//! Random, always-terminating Wasm modules for OSR differential testing.
//!
//! Programs are dominated by what on-stack replacement has to reconstruct:
//! nested loops with parameters and results, operands kept on the stack across
//! them, branches of every kind out of (and back into) enclosing frames, latches
//! that test a counter's value from before its update, and a local set wide
//! enough to spill to the stack-argument area. Every function folds all of its
//! locals into its results, so one misplaced value shows up.
//!
//! Float NaN payloads are not observable in generated programs: Wasm leaves
//! them nondeterministic, so they may differ between correct tiers.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const Kind = enum(u8) {
    i32 = 0x7F,
    i64 = 0x7E,
    f32 = 0x7D,
    f64 = 0x7C,
};

const Signature = struct { params: []const Kind, results: []const Kind };

const Label = struct {
    is_loop: bool,
    /// Values a branch to this label carries.
    kinds: []const Kind,
};

pub const Module = struct {
    bytes: []const u8,
    /// Signature of the exported `run`; parameters are all i32 or i64.
    params: []const Kind,
    results: []const Kind,
};

/// Generate a module exporting `run` whose body has about `statements`
/// statements. All memory comes from `arena`.
pub fn generate(arena: Allocator, seed: u64, statements: u32) !Module {
    var prng = std.Random.DefaultPrng.init(seed);
    var gen: Generator = .{ .arena = arena, .rand = prng.random(), .statements_wanted = statements };

    const run_params = try gen.kinds(gen.rand.intRangeAtMost(usize, 0, 8), true);
    const run_type = try gen.typeIndex(.{ .params = run_params, .results = try gen.kinds(gen.rand.intRangeAtMost(usize, 1, 4), false) });
    gen.helper = .{ .params = try gen.kinds(gen.rand.intRangeAtMost(usize, 0, 7), false), .results = try gen.kinds(1, false) };
    const helper_type = try gen.typeIndex(gen.helper);

    const run_body = try gen.function(gen.types.items[run_type], true);
    const helper_body = try gen.function(gen.helper, false);

    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(arena, "\x00asm\x01\x00\x00\x00");

    var section: std.ArrayList(u8) = .empty;
    try uleb(arena, &section, gen.types.items.len);
    for (gen.types.items) |ty| {
        try section.append(arena, 0x60);
        for ([_][]const Kind{ ty.params, ty.results }) |list| {
            try uleb(arena, &section, list.len);
            for (list) |k| try section.append(arena, @backingInt(k));
        }
    }
    try appendSection(arena, &out, 1, &section);

    try uleb(arena, &section, 2);
    try uleb(arena, &section, run_type);
    try uleb(arena, &section, helper_type);
    try appendSection(arena, &out, 3, &section);
    try section.appendSlice(arena, &.{ 1, 0x01, 1, 8 }); // memory 1..8 pages
    try appendSection(arena, &out, 5, &section);
    try section.appendSlice(arena, &.{ 2, 0x7F, 1, 0x41, 7, 0x0B, 0x7E, 1, 0x42, 9, 0x0B });
    try appendSection(arena, &out, 6, &section);
    try section.appendSlice(arena, &.{ 1, 3, 'r', 'u', 'n', 0, 0 });
    try appendSection(arena, &out, 7, &section);
    try uleb(arena, &section, 2);
    for ([_][]const u8{ run_body, helper_body }) |body| {
        try uleb(arena, &section, body.len);
        try section.appendSlice(arena, body);
    }
    try appendSection(arena, &out, 10, &section);
    return .{ .bytes = out.items, .params = run_params, .results = gen.types.items[run_type].results };
}

fn uleb(arena: Allocator, out: *std.ArrayList(u8), value: usize) !void {
    var rest = value;
    while (rest >= 0x80) : (rest >>= 7) try out.append(arena, @as(u8, @truncate(rest)) | 0x80);
    try out.append(arena, @intCast(rest));
}

fn appendSection(arena: Allocator, out: *std.ArrayList(u8), id: u8, payload: *std.ArrayList(u8)) !void {
    try out.append(arena, id);
    try uleb(arena, out, payload.items.len);
    try out.appendSlice(arena, payload.items);
    payload.clearRetainingCapacity();
}

const Generator = struct {
    arena: Allocator,
    rand: std.Random,
    types: std.ArrayList(Signature) = .empty,
    helper: Signature = undefined,

    code: std.ArrayList(u8) = .empty,
    locals: std.ArrayList(Kind) = .empty,
    labels: std.ArrayList(Label) = .empty,
    results: []const Kind = &.{},
    fuel: u32 = 0,
    /// First of `max_counters` locals that count the iterations of `while (n--)`
    /// loops, and how many of them the enclosing loops use.
    counters: u32 = 0,
    counters_used: u32 = 0,
    can_call: bool = false,
    statements_wanted: u32,
    /// Statements left; bounds code size whatever the nesting.
    budget: u32 = 0,

    const Error = Allocator.Error;
    const max_counters = 3;

    fn kinds(self: *Generator, count: usize, ints_only: bool) ![]const Kind {
        const out = try self.arena.alloc(Kind, count);
        for (out) |*k| k.* = if (ints_only) self.pick(Kind, &.{ .i32, .i64 }) else self.pick(Kind, &.{ .i32, .i32, .i64, .f32, .f64 });
        return out;
    }

    fn pick(self: *Generator, comptime T: type, options: []const T) T {
        return options[self.rand.uintLessThan(usize, options.len)];
    }

    fn chance(self: *Generator, percent: u32) bool {
        return self.rand.uintLessThan(u32, 100) < percent;
    }

    fn typeIndex(self: *Generator, sig: Signature) !u32 {
        for (self.types.items, 0..) |ty, i| {
            if (std.mem.eql(Kind, ty.params, sig.params) and std.mem.eql(Kind, ty.results, sig.results)) return @intCast(i);
        }
        try self.types.append(self.arena, sig);
        return @intCast(self.types.items.len - 1);
    }

    fn function(self: *Generator, sig: Signature, can_call: bool) ![]const u8 {
        self.code = .empty;
        self.locals = .empty;
        self.labels = .empty;
        self.results = sig.results;
        self.can_call = can_call;
        self.budget = if (can_call) self.statements_wanted else self.statements_wanted / 4;
        try self.locals.appendSlice(self.arena, sig.params);
        for ([_]Kind{ .i32, .i64, .f32, .f64 }) |k| {
            for (0..self.rand.intRangeAtMost(usize, 1, 5)) |_| try self.locals.append(self.arena, k);
        }
        self.rand.shuffle(Kind, self.locals.items[sig.params.len..]);
        self.fuel = @intCast(self.locals.items.len);
        self.counters = self.fuel + 1;
        try self.locals.appendNTimes(self.arena, .i32, 1 + max_counters);

        const declared = self.locals.items[sig.params.len..];
        try uleb(self.arena, &self.code, declared.len);
        for (declared) |k| try self.code.appendSlice(self.arena, &.{ 1, @backingInt(k) });

        try self.constant(.i32, self.rand.intRangeAtMost(u32, if (can_call) 20 else 4, if (can_call) 120 else 12));
        try self.opIndex(0x21, self.fuel);
        try self.labels.append(self.arena, .{ .is_loop = false, .kinds = sig.results });
        while (self.budget > 0) try self.statement(0);
        for (sig.results) |k| try self.fold(k);
        try self.op(0x0B);
        return self.code.items;
    }

    // ── Encoding ────────────────────────────────────────────────────────

    fn op(self: *Generator, byte: u8) Error!void {
        try self.code.append(self.arena, byte);
    }

    fn opIndex(self: *Generator, byte: u8, index: usize) Error!void {
        try self.op(byte);
        try uleb(self.arena, &self.code, index);
    }

    fn sleb(self: *Generator, value: i64) Error!void {
        var rest = value;
        while (true) {
            const low: u8 = @intCast(rest & 0x7F);
            rest >>= 7;
            if ((rest == 0 and low & 0x40 == 0) or (rest == -1 and low & 0x40 != 0)) return self.op(low);
            try self.op(low | 0x80);
        }
    }

    fn constant(self: *Generator, kind: Kind, bits: u64) Error!void {
        switch (kind) {
            .i32 => {
                try self.op(0x41);
                try self.sleb(@as(i32, @bitCast(@as(u32, @truncate(bits)))));
            },
            .i64 => {
                try self.op(0x42);
                try self.sleb(@bitCast(bits));
            },
            .f32 => {
                try self.op(0x43);
                const v: f32 = @as(f32, @floatFromInt(@as(i16, @bitCast(@as(u16, @truncate(bits)))))) / 8;
                try self.code.appendSlice(self.arena, std.mem.asBytes(&v));
            },
            .f64 => {
                try self.op(0x44);
                const v: f64 = @as(f64, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(bits)))))) / 32;
                try self.code.appendSlice(self.arena, std.mem.asBytes(&v));
            },
        }
    }

    fn blockType(self: *Generator, sig: Signature) Error!void {
        if (sig.params.len == 0 and sig.results.len == 0) return self.op(0x40);
        if (sig.params.len == 0 and sig.results.len == 1) return self.op(@backingInt(sig.results[0]));
        try self.sleb(try self.typeIndex(sig));
    }

    fn localOf(self: *Generator, kind: Kind) usize {
        while (true) {
            const i = self.rand.uintLessThan(usize, self.locals.items.len);
            if ((i < self.fuel or i >= self.counters + max_counters) and self.locals.items[i] == kind) return i;
        }
    }

    // ── Expressions: push exactly one value ─────────────────────────────

    fn expr(self: *Generator, kind: Kind, depth: u32) Error!void {
        const roll = self.rand.uintLessThan(u32, 100);
        if (depth >= 3 or roll < 25) return self.opIndex(0x20, self.localOf(kind));
        if (roll < 35) return self.constant(kind, if (self.chance(50)) self.rand.int(u64) else self.rand.uintLessThan(u64, 9));
        if (roll < 42) {
            try self.expr(kind, depth + 1);
            return self.opIndex(0x22, self.localOf(kind));
        }
        if (roll < 48) {
            try self.expr(kind, depth + 1);
            try self.expr(kind, depth + 1);
            try self.expr(.i32, depth + 1);
            return self.op(0x1B);
        }
        if (roll < 54) {
            try self.expr(.i32, depth + 1);
            try self.op(0x04);
            try self.op(@backingInt(kind));
            try self.labels.append(self.arena, .{ .is_loop = false, .kinds = try self.arena.dupe(Kind, &.{kind}) });
            try self.expr(kind, depth + 1);
            try self.op(0x05);
            try self.expr(kind, depth + 1);
            try self.op(0x0B);
            _ = self.labels.pop();
            return;
        }
        if (roll < 57 and self.can_call and self.helper.results[0] == kind) {
            for (self.helper.params) |k| try self.expr(k, depth + 1);
            return self.opIndex(0x10, 1);
        }
        switch (kind) {
            .i32 => switch (self.rand.uintLessThan(u32, 8)) {
                0 => {
                    const k = self.pick(Kind, &.{ .i32, .i64, .f32, .f64 });
                    try self.expr(k, depth + 1);
                    try self.expr(k, depth + 1);
                    try self.op(self.rand.intRangeAtMost(u8, switch (k) {
                        .i32 => 0x46,
                        .i64 => 0x51,
                        .f32 => 0x5B,
                        .f64 => 0x61,
                    }, switch (k) {
                        .i32 => 0x4F,
                        .i64 => 0x5A,
                        .f32 => 0x60,
                        .f64 => 0x66,
                    }));
                },
                1 => {
                    try self.expr(.i64, depth + 1);
                    try self.op(0xA7);
                },
                2 => {
                    try self.address(depth);
                    try self.memory(self.pick(u8, &.{ 0x28, 0x2C, 0x2D, 0x2E, 0x2F }));
                },
                3 => try self.opIndex(0x23, 0),
                4 => {
                    try self.expr(.i32, depth + 1);
                    try self.op(self.pick(u8, &.{ 0x45, 0x67, 0x68, 0x69, 0xC0, 0xC1 }));
                },
                5 => {
                    // Usually safe divisors; the rest must trap identically.
                    try self.expr(.i32, depth + 1);
                    try self.expr(.i32, depth + 1);
                    if (!self.chance(3)) {
                        try self.constant(.i32, 1);
                        try self.op(0x72);
                    }
                    try self.op(self.pick(u8, &.{ 0x6E, 0x70 }));
                },
                6 => {
                    const from_f32 = self.chance(50);
                    try self.expr(if (from_f32) .f32 else .f64, depth + 1);
                    try self.code.appendSlice(self.arena, &.{ 0xFC, if (from_f32) 0 else 2 });
                },
                else => try self.binary(.i32, &.{ 0x6A, 0x6B, 0x6C, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78 }, depth),
            },
            .i64 => switch (self.rand.uintLessThan(u32, 6)) {
                0 => {
                    try self.expr(.i32, depth + 1);
                    try self.op(self.pick(u8, &.{ 0xAC, 0xAD }));
                },
                1 => {
                    try self.address(depth);
                    try self.memory(self.pick(u8, &.{ 0x29, 0x30, 0x31, 0x34, 0x35 }));
                },
                2 => try self.opIndex(0x23, 1),
                3 => {
                    try self.expr(.f64, depth + 1);
                    try self.code.appendSlice(self.arena, &.{ 0xFC, 6 });
                },
                else => try self.binary(.i64, &.{ 0x7C, 0x7D, 0x7E, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A }, depth),
            },
            .f32 => switch (self.rand.uintLessThan(u32, 4)) {
                0 => {
                    try self.expr(.i32, depth + 1);
                    try self.op(self.pick(u8, &.{ 0xB2, 0xB3 }));
                },
                1 => {
                    try self.expr(.f64, depth + 1);
                    try self.op(0xB6);
                },
                else => try self.binary(.f32, &.{ 0x92, 0x93, 0x94, 0x96, 0x97 }, depth),
            },
            .f64 => switch (self.rand.uintLessThan(u32, 4)) {
                0 => {
                    try self.expr(.i64, depth + 1);
                    try self.op(self.pick(u8, &.{ 0xB9, 0xBA }));
                },
                1 => {
                    try self.expr(.f32, depth + 1);
                    try self.op(0xBB);
                },
                else => try self.binary(.f64, &.{ 0xA0, 0xA1, 0xA2, 0xA4, 0xA5 }, depth),
            },
        }
    }

    fn binary(self: *Generator, kind: Kind, ops: []const u8, depth: u32) Error!void {
        try self.expr(kind, depth + 1);
        try self.expr(kind, depth + 1);
        try self.op(self.pick(u8, ops));
    }

    fn address(self: *Generator, depth: u32) Error!void {
        try self.expr(.i32, depth + 1);
        try self.constant(.i32, 0xFF8);
        try self.op(0x71);
    }

    fn memory(self: *Generator, opcode: u8) Error!void {
        try self.code.appendSlice(self.arena, &.{ opcode, 0, self.rand.uintLessThan(u8, 64) });
    }

    /// Push `kind` computed from every local, both globals and some memory.
    fn fold(self: *Generator, kind: Kind) Error!void {
        try self.constant(.i64, self.rand.int(u64));
        for (self.locals.items, 0..) |k, i| {
            try self.opIndex(0x20, i);
            switch (k) {
                .i32 => try self.op(0xAC),
                .i64 => {},
                .f32 => try self.code.appendSlice(self.arena, &.{ 0xFC, 4 }),
                .f64 => try self.code.appendSlice(self.arena, &.{ 0xFC, 6 }),
            }
            try self.op(0x85);
            try self.constant(.i64, 0x100000001b3);
            try self.op(0x7E);
        }
        try self.opIndex(0x23, 1);
        try self.op(0x7C);
        for (0..4) |_| {
            try self.address(2);
            try self.memory(0x29);
            try self.op(0x7C);
        }
        switch (kind) {
            .i32 => try self.op(0xA7),
            .i64 => {},
            .f32 => try self.op(0xB4),
            .f64 => try self.op(0xB9),
        }
    }

    // ── Statements: leave the stack as they found it ────────────────────

    fn statement(self: *Generator, depth: u32) Error!void {
        self.budget -|= 1;
        const structured = depth < 6;
        switch (self.rand.uintLessThan(u32, 20)) {
            0...3 => {
                const k = self.pick(Kind, &.{ .i32, .i64, .f32, .f64 });
                try self.expr(k, 0);
                try self.opIndex(0x21, self.localOf(k));
            },
            4 => {
                const wide = self.chance(50);
                try self.address(0);
                try self.expr(if (wide) .i64 else .i32, 1);
                try self.memory(if (wide) self.pick(u8, &.{ 0x37, 0x3C, 0x3D, 0x3E }) else self.pick(u8, &.{ 0x36, 0x3A, 0x3B }));
            },
            5 => {
                const global: usize = self.rand.uintLessThan(usize, 2);
                try self.expr(if (global == 0) .i32 else .i64, 1);
                try self.opIndex(0x24, global);
            },
            6 => try self.branch(),
            7 => try self.branchTable(),
            8 => if (self.chance(25)) {
                try self.expr(.i32, 1);
                try self.code.appendSlice(self.arena, &.{ 0x04, 0x40 });
                for (self.results) |k| try self.expr(k, 2);
                try self.code.appendSlice(self.arena, &.{ 0x0F, 0x0B });
            },
            9 => if (self.chance(20)) {
                try self.constant(.i32, 1);
                try self.code.appendSlice(self.arena, &.{ 0x40, 0 });
                try self.opIndex(0x21, self.localOf(.i32));
            },
            10...14 => if (structured) try self.block(true, depth),
            15, 16 => if (structured) try self.block(false, depth),
            17, 18 => if (structured) {
                try self.expr(.i32, 1);
                try self.code.appendSlice(self.arena, &.{ 0x04, 0x40 });
                try self.labels.append(self.arena, .{ .is_loop = false, .kinds = &.{} });
                try self.statements(depth);
                if (self.chance(60)) {
                    try self.op(0x05);
                    try self.statements(depth);
                }
                try self.op(0x0B);
                _ = self.labels.pop();
            },
            // Hold operands on the stack across other statements.
            else => {
                const held = try self.kinds(self.rand.intRangeAtMost(usize, 1, 3), false);
                for (held) |k| try self.expr(k, 1);
                if (structured) try self.block(true, depth) else try self.branch();
                try self.sink(held);
            },
        }
    }

    fn statements(self: *Generator, depth: u32) Error!void {
        for (0..self.rand.intRangeAtMost(usize, 1, 4)) |_| {
            if (self.budget > 0) try self.statement(depth + 1);
        }
    }

    /// Pop `held` into locals.
    fn sink(self: *Generator, held: []const Kind) Error!void {
        var i = held.len;
        while (i > 0) {
            i -= 1;
            if (self.chance(15)) try self.op(0x1A) else try self.opIndex(0x21, self.localOf(held[i]));
        }
    }

    fn block(self: *Generator, is_loop: bool, depth: u32) Error!void {
        const wide = self.chance(35);
        const sig: Signature = .{
            .params = try self.kinds(if (wide) self.rand.uintLessThan(usize, 4) else 0, false),
            .results = try self.kinds(if (wide) self.rand.uintLessThan(usize, 4) else 0, false),
        };
        const counter: ?u32 = if (is_loop and self.counters_used < max_counters and self.chance(50)) self.counters + self.counters_used else null;
        if (counter) |c| {
            self.counters_used += 1;
            try self.constant(.i32, self.rand.intRangeAtMost(u32, 1, 6));
            try self.opIndex(0x21, c);
        }
        for (sig.params) |k| try self.expr(k, 1);
        try self.op(if (is_loop) 0x03 else 0x02);
        try self.blockType(sig);
        try self.labels.append(self.arena, .{ .is_loop = is_loop, .kinds = if (is_loop) sig.params else sig.results });
        if (is_loop) {
            try self.opIndex(0x20, self.fuel);
            try self.constant(.i32, 1);
            try self.op(0x6B);
            try self.opIndex(0x21, self.fuel);
        }
        // Sometimes leave the parameters below the first statements.
        if (self.chance(50)) try self.statements(depth);
        try self.sink(sig.params);
        try self.statements(depth);
        if (is_loop) {
            if (counter) |c| {
                self.counters_used -= 1;
                try self.countingLatch(c, sig.params);
            } else {
                for (sig.params) |k| try self.expr(k, 1);
                try self.guard(true, self.chance(70));
                try self.opIndex(0x0D, 0);
                for (sig.params) |_| try self.op(0x1A);
            }
        }
        for (sig.results) |k| try self.expr(k, 1);
        try self.op(0x0B);
        _ = self.labels.pop();
        try self.sink(sig.results);
    }

    /// End a loop with `while (counter--)`. Nothing else writes `counter`, so it
    /// bounds the iterations that get here; those that `continue` cost fuel.
    fn countingLatch(self: *Generator, counter: u32, params: []const Kind) Error!void {
        const shape = self.rand.uintLessThan(u32, if (params.len == 0) 4 else 2);
        for (params) |k| try self.expr(k, 1);
        if (shape == 3) try self.code.appendSlice(self.arena, &.{ 0x02, 0x40 });
        try self.opIndex(0x20, counter);
        // The old value is an operand, or in a local that outlives the loop.
        const saved: ?usize = if (self.chance(50)) self.localOf(.i32) else null;
        if (saved) |local| try self.opIndex(0x22, local) else try self.opIndex(0x20, counter);
        try self.constant(.i32, 1);
        try self.op(0x6B);
        try self.opIndex(0x21, counter);
        if (saved) |local| try self.opIndex(0x20, local);
        if (self.chance(30)) {
            try self.constant(.i32, 0);
            try self.op(0x4A);
        }
        switch (shape) {
            0, 1 => {
                try self.opIndex(0x0D, 0);
                for (params) |_| try self.op(0x1A);
            },
            2 => try self.code.appendSlice(self.arena, &.{ 0x04, 0x40, 0x0C, 1, 0x0B }),
            else => try self.code.appendSlice(self.arena, &.{ 0x0E, 1, 0, 1, 0x0B }),
        }
    }

    /// Push a branch condition. Back edges are only taken while fuel lasts.
    fn guard(self: *Generator, back_edge: bool, always: bool) Error!void {
        if (!back_edge) return self.expr(.i32, 1);
        try self.opIndex(0x20, self.fuel);
        try self.constant(.i32, 0);
        try self.op(0x4A);
        if (always) return;
        try self.expr(.i32, 1);
        try self.op(0x71);
    }

    fn label(self: *Generator, depth: usize) Label {
        return self.labels.items[self.labels.items.len - 1 - depth];
    }

    fn branch(self: *Generator) Error!void {
        const depth = self.rand.uintLessThan(usize, self.labels.items.len);
        const target = self.label(depth);
        if (self.chance(50)) {
            for (target.kinds) |k| try self.expr(k, 1);
            try self.guard(target.is_loop, false);
            try self.opIndex(0x0D, depth);
            for (target.kinds) |_| try self.op(0x1A);
        } else {
            try self.guard(target.is_loop, false);
            try self.code.appendSlice(self.arena, &.{ 0x04, 0x40 });
            for (target.kinds) |k| try self.expr(k, 1);
            try self.opIndex(0x0C, depth + 1);
            try self.op(0x0B);
        }
    }

    fn branchTable(self: *Generator) Error!void {
        const default = self.rand.uintLessThan(usize, self.labels.items.len);
        const carried = self.label(default).kinds;
        var back_edge = self.label(default).is_loop;
        var targets: [5]usize = undefined;
        var count: usize = 0;
        for (0..12) |_| {
            if (count == targets.len) break;
            const depth = self.rand.uintLessThan(usize, self.labels.items.len);
            if (!std.mem.eql(Kind, self.label(depth).kinds, carried)) continue;
            back_edge = back_edge or self.label(depth).is_loop;
            targets[count] = depth;
            count += 1;
        }
        try self.guard(back_edge, false);
        try self.code.appendSlice(self.arena, &.{ 0x04, 0x40 });
        for (carried) |k| try self.expr(k, 1);
        try self.expr(.i32, 1);
        try self.constant(.i32, 7);
        try self.op(0x71);
        try self.opIndex(0x0E, count);
        for (targets[0..count]) |depth| try uleb(self.arena, &self.code, depth + 1);
        try uleb(self.arena, &self.code, default + 1);
        try self.op(0x0B);
    }
};
