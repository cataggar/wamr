//! Checks function bodies and constant expressions against the rules of the
//! WebAssembly 3.0 standard, with the algorithm of its appendix: a stack of the
//! types of the operands, and one of the blocks around an instruction. The
//! threads, wide arithmetic and legacy exceptions proposals are included.
//!
//! The interpreter and the compilers rely on what is checked here.

const std = @import("std");
const types = @import("../common/types.zig");
const immediates = @import("immediates.zig");
const opcode = @import("opcode.zig");
const relations = @import("type_relations.zig");

const FuncType = types.FuncType;
const Instruction = immediates.Instruction;
const Type = immediates.Type;
const ValType = types.ValType;

const i32_type: Type = .{ .vt = .i32 };
const i64_type: Type = .{ .vt = .i64 };
const v128_type: Type = .{ .vt = .v128 };

pub const Error = immediates.Error || error{
    DataCountRequired,
    ImmutableArray,
    InvalidAlignment,
    InvalidArrayElemType,
    InvalidInitExpr,
    InvalidTypeIndex,
    OutOfMemory,
    TooManyOperands,
    TypeMismatch,
    UndeclaredFuncRef,
    UnknownDataSegment,
    UnknownElemSegment,
    UnknownFunction,
    UnknownGlobal,
    UnknownLocal,
    UnknownMemory,
    UnknownTable,
    UnknownTag,
};

/// What an index in an instruction can refer to, imports first.
pub const Spaces = struct {
    types: []const FuncType,
    canonical_types: []const u32,
    /// The index of the type of each function.
    functions: []const u32,
    tables: []const types.TableType,
    memories: []const types.MemoryType,
    globals: []const types.GlobalType,
    /// The index of the type of each tag.
    tags: []const u32,
    /// The type of the elements of each segment.
    elements: []const Type,
    data_segments: ?u32,

    pub fn canonical(self: *const Spaces, value: Type) Type {
        var result = value;
        if (value.isIndexed()) result.tidx = self.canonical_types[value.tidx];
        return result;
    }

    pub fn memoryAddress(self: *const Spaces, index: u32) Type {
        return if (self.memories[index].is_memory64) i64_type else i32_type;
    }

    pub fn tableAddress(self: *const Spaces, index: u32) Type {
        return if (self.tables[index].is_table64) i64_type else i32_type;
    }

    pub fn tableElement(self: *const Spaces, index: u32) Type {
        return self.canonical(.{ .vt = self.tables[index].elem_type, .tidx = self.tables[index].elem_tidx });
    }

    pub fn globalType(self: *const Spaces, index: u32) Type {
        return self.canonical(.{ .vt = self.globals[index].val_type, .tidx = self.globals[index].type_idx });
    }

    fn typeOfKind(self: *const Spaces, index: u32, kind: FuncType.Kind) Error!*const FuncType {
        if (index >= self.types.len or self.types[index].kind != kind) return error.InvalidTypeIndex;
        return &self.types[index];
    }

    /// A reference to the type with this index.
    fn reference(self: *const Spaces, index: u32) Type {
        return .{ .vt = .nonfuncref, .tidx = self.canonical_types[index] };
    }

    fn nullableReference(self: *const Spaces, index: u32) Type {
        return .{ .vt = .funcref, .tidx = self.canonical_types[index] };
    }

    fn matches(self: *const Spaces, actual: Type, expected: Type) bool {
        return relations.matches(self.types, actual, expected);
    }
};

/// The parameters or results of a block or a function.
const Types = struct {
    vts: []const ValType = &.{},
    tidxs: []const u32 = &.{},
    single: ?Type = null,

    fn params(func: *const FuncType) Types {
        return .{ .vts = func.params, .tidxs = func.param_tidxs };
    }

    fn results(func: *const FuncType) Types {
        return .{ .vts = func.results, .tidxs = func.result_tidxs };
    }

    fn len(self: Types) usize {
        return if (self.single == null) self.vts.len else 1;
    }

    fn at(self: Types, i: usize) Type {
        return self.single orelse .{ .vt = self.vts[i], .tidx = relations.indexAt(self.tidxs, i) };
    }

    fn withoutLast(self: Types) Types {
        if (self.single != null) return .{};
        return .{ .vts = self.vts[0 .. self.vts.len - 1], .tidxs = self.tidxs[0 .. self.tidxs.len - 1] };
    }
};

const Frame = struct {
    kind: enum { function, block, loop, @"if", @"else", @"try", @"catch", catch_all },
    /// The rest of the block cannot be reached; missing operands are of any type.
    dead: bool = false,
    /// The index of a function type, or `one_result` or `no_results`.
    signature: u32,
    /// The result for `one_result`.
    value: Type = .{ .vt = .i32 },
    /// The height of the stack below the operands of the block.
    base: u32 = 0,
    /// How many locals had been given a value before the block.
    initialized: u32 = 0,

    const no_results: u32 = std.math.maxInt(u32);
    const one_result: u32 = no_results - 1;
};

/// The parameters and locals of a function. Locals stay as they are declared, in
/// runs of one type.
const Locals = struct {
    /// The types of the first ones, which most instructions are about.
    first: [64]Type = undefined,
    params: Types = .{},
    runs: []const types.LocalDecl = &.{},
    /// The index behind the last local of each run.
    ends: std.ArrayList(u32) = .empty,
    total: u32 = 0,

    fn set(self: *Locals, allocator: std.mem.Allocator, spaces: *const Spaces, params: Types, runs: []const types.LocalDecl) Error!void {
        self.params = params;
        self.runs = runs;
        self.ends.clearRetainingCapacity();
        self.total = @intCast(params.len());
        for (self.first[0..@min(self.total, self.first.len)], 0..) |*local, i| local.* = params.at(i);
        for (runs) |run| {
            const start = self.total;
            self.total += run.count;
            try self.ends.append(allocator, self.total);
            if (start < self.first.len) {
                @memset(self.first[start..@min(self.total, self.first.len)], spaces.canonical(.{ .vt = run.val_type, .tidx = run.type_idx }));
            }
        }
    }

    fn get(self: *const Locals, spaces: *const Spaces, index: u32) Type {
        if (index < self.first.len) return self.first[index];
        if (index < self.params.len()) return self.params.at(index);
        const run = self.runs[std.sort.upperBound(u32, self.ends.items, index, orderIndex)];
        return spaces.canonical(.{ .vt = run.val_type, .tidx = run.type_idx });
    }

    fn orderIndex(a: u32, b: u32) std.math.Order {
        return std.math.order(a, b);
    }
};

/// Checks one function or expression after another and keeps its memory.
pub const Checker = struct {
    spaces: *const Spaces,
    allocator: std.mem.Allocator,
    /// The functions that a `ref.func` in a body may name: those that occur
    /// outside of the bodies. Constant expressions add to them.
    declared: *std.DynamicBitSetUnmanaged,
    operands: std.ArrayList(Type) = .empty,
    frames: std.ArrayList(Frame) = .empty,
    /// The last of `frames`.
    top: *Frame = undefined,
    locals: Locals = .{},
    /// The locals of types without a default that have a value, and the order they got it in.
    has_value: std.DynamicBitSetUnmanaged = .{},
    initialized: std.ArrayList(u32) = .empty,
    /// Whether memory 0 is there and has addresses of 32 bits.
    has_plain_memory: bool = false,

    /// What the interpreter and the compilers can handle is far less.
    const max_operands = 1 << 20;

    pub fn deinit(self: *Checker) void {
        self.initialized.deinit(self.allocator);
        self.has_value.deinit(self.allocator);
        self.locals.ends.deinit(self.allocator);
        self.frames.deinit(self.allocator);
        self.operands.deinit(self.allocator);
    }

    pub fn checkFunction(self: *Checker, func: *const types.WasmFunction) Error!void {
        const func_type = &self.spaces.types[func.type_idx];
        try self.locals.set(self.allocator, self.spaces, .params(func_type), func.locals);
        self.has_plain_memory = self.spaces.memories.len > 0 and !self.spaces.memories[0].is_memory64;
        try self.begin(.{ .kind = .function, .signature = func.type_idx });
        var pos: usize = 0;
        while (pos < func.code.len) {
            if (try self.checkSimple(func.code, pos)) |next| {
                if (std.debug.runtime_safety) {
                    const ins = immediates.next(func.code, &pos) catch unreachable;
                    std.debug.assert(pos == next and ins.memory == 0);
                }
                pos = next;
                continue;
            }
            const ins = try immediates.next(func.code, &pos);
            try self.check(ins, func.code);
            if (self.frames.items.len == 0) return if (pos < func.code.len) error.UnexpectedEnd;
        }
        return error.UnexpectedEnd;
    }

    /// Does what `check` does for the instructions that most code consists of, if
    /// their operands are there and have exactly the expected types. Returns where
    /// the next instruction begins. For everything else, right or wrong, it returns
    /// null and changes nothing.
    inline fn checkSimple(self: *Checker, code: []const u8, start: usize) Error!?usize {
        const op = code[start];
        const operands = self.operands.items[self.top.base..];
        switch (op) {
            0x20, 0x21, 0x22 => { // local.get, local.set, local.tee
                if (code.len - start < 2) return null;
                const index = code[start + 1];
                if (index >= @min(self.locals.total, self.locals.first.len)) return null;
                const local = self.locals.first[index];
                if (!relations.hasDefault(local)) return null;
                if (op == 0x20) {
                    try self.push(local);
                } else {
                    if (operands.len == 0 or !operands[operands.len - 1].eql(local)) return null;
                    if (op == 0x21) self.operands.items.len -= 1;
                }
                return start + 2;
            },
            0x41, 0x42 => { // i32.const, i64.const
                const next = shortNumberEnd(code, start + 1) orelse return null;
                try self.push(if (op == 0x41) i32_type else i64_type);
                return next;
            },
            0x28...0x3E => { // loads and stores
                if (!self.has_plain_memory or code.len - start < 3) return null;
                const is_store = op >= 0x36;
                // No other bits than those of the alignment.
                if (code[start + 1] > scalarAlignment(op)) return null;
                const next = shortNumberEnd(code, start + 2) orelse return null;
                const value: Type = .{ .vt = scalarType(op) };
                const count: usize = if (is_store) 2 else 1;
                if (operands.len < count or !operands[operands.len - count].eql(i32_type)) return null;
                if (is_store) {
                    if (!operands[operands.len - 1].eql(value)) return null;
                    self.operands.items.len -= 2;
                } else operands[operands.len - 1] = value;
                return next;
            },
            0x45...0xC4 => {
                const signature = numeric[op];
                if (operands.len < signature.count) return null;
                for (operands[operands.len - signature.count ..]) |operand| if (!operand.eql(.{ .vt = signature.operand })) return null;
                self.operands.items.len -= signature.count - 1;
                self.operands.items[self.operands.items.len - 1] = .{ .vt = signature.result };
                return start + 1;
            },
            else => return null,
        }
    }

    /// The end of a number that is so short that it fits in any type: four bytes.
    inline fn shortNumberEnd(code: []const u8, start: usize) ?usize {
        for (start..@min(start + 4, code.len)) |i| if (code[i] < 0x80) return i + 1;
        return null;
    }

    /// Checks a constant expression without its `end`. It can use the first
    /// `visible_globals` globals.
    pub fn checkConstant(self: *Checker, code: []const u8, expected: Type, visible_globals: usize) Error!void {
        if (code.len == 0) return error.TypeMismatch;
        try self.begin(.{ .kind = .function, .signature = Frame.one_result, .value = self.spaces.canonical(expected) });
        var pos: usize = 0;
        while (pos < code.len) {
            const ins = try immediates.next(code, &pos);
            if (!isConstant(ins)) return error.InvalidInitExpr;
            if (ins.op == 0x23) {
                if (ins.index >= visible_globals) return error.UnknownGlobal;
                if (self.spaces.globals[ins.index].mutability == .mutable) return error.TypeMismatch;
            }
            if (ins.op == 0xD2 and ins.index < self.spaces.functions.len) self.declared.set(ins.index);
            try self.check(ins, code);
        }
        _ = try self.popFrame();
    }

    fn begin(self: *Checker, frame: Frame) Error!void {
        // What a function that was refused has left behind.
        while (self.initialized.pop()) |index| self.has_value.unset(index);
        self.operands.clearRetainingCapacity();
        self.frames.clearRetainingCapacity();
        try self.pushFrame(frame);
    }

    // ── Operands ────────────────────────────────────────────────────────

    inline fn push(self: *Checker, operand: Type) Error!void {
        if (self.operands.items.len == self.operands.capacity) try self.growOperands(self.operands.items.len + 1);
        self.operands.appendAssumeCapacity(operand);
    }

    /// The capacity never exceeds the limit, so `push` needs no check of its own.
    fn growOperands(self: *Checker, needed: usize) Error!void {
        @branchHint(.cold);
        if (needed > max_operands) return error.TooManyOperands;
        try self.operands.ensureTotalCapacityPrecise(self.allocator, @min(max_operands, @max(64, needed, self.operands.capacity * 2)));
    }

    inline fn pop(self: *Checker, expected: Type) Error!void {
        const actual = try self.popAny();
        if (!actual.eql(expected) and !self.spaces.matches(actual, expected)) return error.TypeMismatch;
    }

    inline fn popAny(self: *Checker) Error!Type {
        if (self.operands.items.len == self.top.base) return if (self.top.dead) relations.unknown else error.TypeMismatch;
        return self.operands.pop().?;
    }

    /// Whether the operands below are of any type and number.
    fn isUnknown(self: *const Checker) bool {
        return self.top.dead and self.operands.items.len == self.top.base;
    }

    fn popReference(self: *Checker) Error!Type {
        const actual = try self.popAny();
        if (actual.eql(relations.unknown)) return relations.unknown_reference;
        return if (actual.vt.isRef()) actual else error.TypeMismatch;
    }

    fn pushTypes(self: *Checker, list: Types) Error!void {
        const needed = self.operands.items.len + list.len();
        if (needed > self.operands.capacity) try self.growOperands(needed);
        for (self.operands.addManyAsSliceAssumeCapacity(list.len()), 0..) |*operand, i| operand.* = list.at(i);
    }

    fn popTypes(self: *Checker, list: Types) Error!void {
        var i = list.len();
        while (i > 0 and !self.isUnknown()) {
            i -= 1;
            try self.pop(list.at(i));
        }
    }

    /// Checks for the last operands what `popTypes` does, and leaves them.
    fn peekTypes(self: *Checker, list: Types) Error!void {
        const present = self.operands.items[self.top.base..];
        if (present.len < list.len() and !self.top.dead) return error.TypeMismatch;
        const count = @min(present.len, list.len());
        for (present[present.len - count ..], list.len() - count..) |actual, i| {
            if (!self.spaces.matches(actual, list.at(i))) return error.TypeMismatch;
        }
    }

    /// Pops `count` operands of one type. In unreachable code any number of them
    /// may be missing.
    fn popMany(self: *Checker, expected: Type, count: u32) Error!void {
        const present = @min(self.operands.items.len - self.top.base, count);
        if (present < count and !self.top.dead) return error.TypeMismatch;
        for (0..present) |_| try self.pop(expected);
    }

    // ── Blocks ──────────────────────────────────────────────────────────

    fn pushFrame(self: *Checker, frame: Frame) Error!void {
        const new = try self.frames.addOne(self.allocator);
        new.* = frame;
        new.base = @intCast(self.operands.items.len);
        new.initialized = @intCast(self.initialized.items.len);
        self.top = new;
    }

    fn params(self: *const Checker, frame: *const Frame) Types {
        return if (frame.signature < Frame.one_result) .params(&self.spaces.types[frame.signature]) else .{};
    }

    fn results(self: *const Checker, frame: *const Frame) Types {
        return switch (frame.signature) {
            Frame.no_results => .{},
            Frame.one_result => .{ .single = frame.value },
            else => |index| .results(&self.spaces.types[index]),
        };
    }

    /// Ends the innermost block, whose results have to be there and nothing else.
    fn popFrame(self: *Checker) Error!Frame {
        try self.popTypes(self.results(self.top));
        if (self.operands.items.len != self.top.base) return error.TypeMismatch;
        while (self.initialized.items.len > self.top.initialized) self.has_value.unset(self.initialized.pop().?);
        const frame = self.frames.pop().?;
        if (self.frames.items.len > 0) self.top = &self.frames.items[self.frames.items.len - 1];
        return frame;
    }

    /// What follows in the block cannot be reached.
    fn leave(self: *Checker) void {
        self.operands.shrinkRetainingCapacity(self.top.base);
        self.top.dead = true;
    }

    fn frameOf(self: *const Checker, label: u32) Error!*const Frame {
        if (label >= self.frames.items.len) return error.TypeMismatch;
        return &self.frames.items[self.frames.items.len - 1 - label];
    }

    fn labelTypes(self: *const Checker, label: u32) Error!Types {
        const frame = try self.frameOf(label);
        return if (frame.kind == .loop) self.params(frame) else self.results(frame);
    }

    /// The types of a label whose last operand is a reference.
    fn referenceLabelTypes(self: *const Checker, label: u32) Error!Types {
        const list = try self.labelTypes(label);
        if (list.len() == 0 or !list.at(list.len() - 1).vt.isRef()) return error.TypeMismatch;
        return list;
    }

    fn block(self: *Checker, kind: @FieldType(Frame, "kind"), block_type: immediates.BlockType) Error!void {
        const frame: Frame = switch (block_type) {
            .empty => .{ .kind = kind, .signature = Frame.no_results },
            .value => |value| .{ .kind = kind, .signature = Frame.one_result, .value = try self.existing(value) },
            .index => |index| blk: {
                _ = try self.spaces.typeOfKind(index, .func);
                break :blk .{ .kind = kind, .signature = index };
            },
        };
        const operands = self.params(&frame);
        try self.popTypes(operands);
        try self.pushFrame(frame);
        try self.pushTypes(operands);
    }

    /// The operands that a catch clause brings to its label have to fit there.
    fn checkCatchClauses(self: *const Checker, code: []const u8, start: usize) Error!void {
        var pos = start;
        for (0..try immediates.count(code, &pos)) |_| {
            const clause = try immediates.catchClause(code, &pos);
            const list = try self.labelTypes(clause.label);
            var given: Types = .{};
            if (clause.tag) |tag| given = .params(try self.tagType(tag));
            if (list.len() != given.len() + @intFromBool(clause.with_reference)) return error.TypeMismatch;
            for (0..given.len()) |i| if (!self.spaces.matches(given.at(i), list.at(i))) return error.TypeMismatch;
            if (clause.with_reference and !self.spaces.matches(relations.exnref.nonNull(), list.at(given.len()))) return error.TypeMismatch;
        }
    }

    // ── Indices ─────────────────────────────────────────────────────────

    /// A type in the code, which has to exist.
    fn existing(self: *const Checker, value: Type) Error!Type {
        if (value.isIndexed() and value.tidx >= self.spaces.types.len) return error.InvalidTypeIndex;
        return self.spaces.canonical(value);
    }

    fn tagType(self: *const Checker, index: u32) Error!*const FuncType {
        if (index >= self.spaces.tags.len) return error.UnknownTag;
        return &self.spaces.types[self.spaces.tags[index]];
    }

    fn checkTable(self: *const Checker, index: u32) Error!void {
        if (index >= self.spaces.tables.len) return error.UnknownTable;
    }

    fn checkMemory(self: *const Checker, index: u32) Error!void {
        if (index >= self.spaces.memories.len) return error.UnknownMemory;
    }

    fn elementSegment(self: *const Checker, index: u32) Error!Type {
        if (index >= self.spaces.elements.len) return error.UnknownElemSegment;
        return self.spaces.canonical(self.spaces.elements[index]);
    }

    fn checkDataSegment(self: *const Checker, index: u32) Error!void {
        if (index >= self.spaces.data_segments orelse return error.DataCountRequired) return error.UnknownDataSegment;
    }

    /// Returns the type of the address of a memory access.
    fn memoryOperand(self: *const Checker, ins: Instruction) Error!Type {
        try self.checkMemory(ins.memory);
        if (ins.align_flags & ~@as(u32, 0x7F) != 0) return error.InvalidAlignment;
        const address = self.spaces.memoryAddress(ins.memory);
        if (ins.offset > std.math.maxInt(u32) and address.vt != .i64) return error.Overflow;
        return address;
    }

    // ── Instructions ────────────────────────────────────────────────────

    /// The type of the results of an instruction that does not depend on others,
    /// after its operands.
    fn apply(self: *Checker, signature: Signature) Error!void {
        for (0..signature.count) |_| try self.pop(.{ .vt = signature.operand });
        try self.push(.{ .vt = signature.result });
    }

    fn call(self: *Checker, callee: *const FuncType, is_tail_call: bool) Error!void {
        try self.popTypes(.params(callee));
        if (!is_tail_call) return self.pushTypes(.results(callee));
        const expected = self.results(&self.frames.items[0]);
        if (callee.results.len != expected.len()) return error.TypeMismatch;
        for (0..expected.len()) |i| {
            if (!self.spaces.matches(relations.result(callee, i), expected.at(i))) return error.TypeMismatch;
        }
        self.leave();
    }

    /// Moves operands from one type of address to another: the count fits both.
    fn popCopy(self: *Checker, destination: Type, source: Type) Error!void {
        try self.pop(if (destination.vt == .i64) source else destination);
        try self.pop(source);
        try self.pop(destination);
    }

    fn check(self: *Checker, ins: Instruction, code: []const u8) Error!void {
        const spaces = self.spaces;
        switch (ins.op) {
            0x00 => self.leave(), // unreachable
            0x01 => {}, // nop
            0x02 => try self.block(.block, ins.block),
            0x03 => try self.block(.loop, ins.block),
            0x04 => { // if
                try self.pop(i32_type);
                try self.block(.@"if", ins.block);
            },
            0x05 => { // else
                if (self.top.kind != .@"if") return error.TypeMismatch;
                const frame = try self.popFrame();
                try self.pushFrame(.{ .kind = .@"else", .signature = frame.signature, .value = frame.value });
                try self.pushTypes(self.params(&frame));
            },
            0x0B => { // end
                const frame = try self.popFrame();
                if (frame.kind == .@"if") {
                    // Without an `else` the parameters are the results.
                    const given = self.params(&frame);
                    const expected = self.results(&frame);
                    if (given.len() != expected.len()) return error.TypeMismatch;
                    for (0..given.len()) |i| if (!spaces.matches(given.at(i), expected.at(i))) return error.TypeMismatch;
                }
                if (self.frames.items.len > 0) try self.pushTypes(self.results(&frame));
            },

            // Exceptions, legacy ones first
            0x06 => try self.block(.@"try", ins.block),
            0x07, 0x19 => { // catch, catch_all
                if (self.top.kind != .@"try" and self.top.kind != .@"catch") return error.TypeMismatch;
                const caught: Types = if (ins.op == 0x07) .params(try self.tagType(ins.index)) else .{};
                const frame = try self.popFrame();
                try self.pushFrame(.{
                    .kind = if (ins.op == 0x07) .@"catch" else .catch_all,
                    .signature = frame.signature,
                    .value = frame.value,
                });
                try self.pushTypes(caught);
            },
            0x09 => { // rethrow
                switch ((try self.frameOf(ins.index)).kind) {
                    .@"catch", .catch_all => self.leave(),
                    else => return error.TypeMismatch,
                }
            },
            0x18 => { // delegate
                if (self.top.kind != .@"try") return error.TypeMismatch;
                const frame = try self.popFrame();
                _ = try self.frameOf(ins.index);
                try self.pushTypes(self.results(&frame));
            },
            0x08 => { // throw
                try self.popTypes(.params(try self.tagType(ins.index)));
                self.leave();
            },
            0x0A => { // throw_ref
                try self.pop(relations.exnref);
                self.leave();
            },
            0x1F => { // try_table
                try self.checkCatchClauses(code, ins.list);
                try self.block(.block, ins.block);
            },

            // Branches
            0x0C => { // br
                try self.popTypes(try self.labelTypes(ins.index));
                self.leave();
            },
            0x0D => { // br_if
                try self.pop(i32_type);
                const list = try self.labelTypes(ins.index);
                try self.popTypes(list);
                try self.pushTypes(list);
            },
            0x0E => { // br_table
                try self.pop(i32_type);
                var pos = ins.list;
                var previous: ?u32 = null;
                var arity: usize = 0;
                for (0..@as(usize, try immediates.count(code, &pos)) + 1) |_| {
                    const label = try immediates.count(code, &pos);
                    if (label == previous) continue;
                    const list = try self.labelTypes(label);
                    if (previous != null and list.len() != arity) return error.TypeMismatch;
                    try self.peekTypes(list);
                    arity = list.len();
                    previous = label;
                }
                self.leave();
            },
            0x0F => { // return
                try self.popTypes(self.results(&self.frames.items[0]));
                self.leave();
            },
            0x10, 0x12 => { // call, return_call
                if (ins.index >= spaces.functions.len) return error.UnknownFunction;
                try self.call(&spaces.types[spaces.functions[ins.index]], ins.op == 0x12);
            },
            0x11, 0x13 => { // call_indirect, return_call_indirect
                const callee = try spaces.typeOfKind(ins.index, .func);
                try self.checkTable(ins.index2);
                if (!spaces.matches(spaces.tableElement(ins.index2), relations.funcref)) return error.TypeMismatch;
                try self.pop(spaces.tableAddress(ins.index2));
                try self.call(callee, ins.op == 0x13);
            },
            0x14, 0x15 => { // call_ref, return_call_ref
                const callee = try spaces.typeOfKind(ins.index, .func);
                try self.pop(spaces.nullableReference(ins.index));
                try self.call(callee, ins.op == 0x15);
            },

            // Operands and variables
            0x1A => _ = try self.popAny(), // drop
            0x1B => { // select
                try self.pop(i32_type);
                const second = try self.popAny();
                const first = try self.popAny();
                if (first.vt.isRef() or second.vt.isRef()) return error.TypeMismatch;
                if (!first.eql(second) and !first.eql(relations.unknown) and !second.eql(relations.unknown)) return error.TypeMismatch;
                try self.push(if (first.eql(relations.unknown)) second else first);
            },
            0x1C => { // select with a type
                if (ins.index != 1) return error.TypeMismatch;
                const value = try self.existing(ins.type);
                try self.pop(i32_type);
                try self.pop(value);
                try self.pop(value);
                try self.push(value);
            },
            0x20 => { // local.get
                const local = try self.localType(ins.index);
                if (!relations.hasDefault(local) and !self.isInitialized(ins.index)) return error.TypeMismatch;
                try self.push(local);
            },
            0x21, 0x22 => { // local.set, local.tee
                const local = try self.localType(ins.index);
                try self.pop(local);
                if (!relations.hasDefault(local)) try self.initialize(ins.index);
                if (ins.op == 0x22) try self.push(local);
            },
            0x23, 0x24 => { // global.get, global.set
                if (ins.index >= spaces.globals.len) return error.UnknownGlobal;
                if (ins.op == 0x23) return self.push(spaces.globalType(ins.index));
                if (spaces.globals[ins.index].mutability != .mutable) return error.TypeMismatch;
                try self.pop(spaces.globalType(ins.index));
            },
            0x25 => { // table.get
                try self.checkTable(ins.index);
                try self.pop(spaces.tableAddress(ins.index));
                try self.push(spaces.tableElement(ins.index));
            },
            0x26 => { // table.set
                try self.checkTable(ins.index);
                try self.pop(spaces.tableElement(ins.index));
                try self.pop(spaces.tableAddress(ins.index));
            },

            // Memory
            0x28...0x3E => {
                const address = try self.memoryOperand(ins);
                if (ins.alignment() > scalarAlignment(ins.op)) return error.InvalidAlignment;
                const value: Type = .{ .vt = scalarType(ins.op) };
                if (ins.op >= 0x36) try self.pop(value);
                try self.pop(address);
                if (ins.op < 0x36) try self.push(value);
            },
            0x3F, 0x40 => { // memory.size, memory.grow
                try self.checkMemory(ins.memory);
                if (ins.op == 0x40) try self.pop(spaces.memoryAddress(ins.memory));
                try self.push(spaces.memoryAddress(ins.memory));
            },

            // Numbers
            0x41 => try self.push(i32_type),
            0x42 => try self.push(i64_type),
            0x43 => try self.push(.{ .vt = .f32 }),
            0x44 => try self.push(.{ .vt = .f64 }),
            0x45...0xC4 => try self.apply(numeric[ins.op]),

            // References
            0xD0 => try self.push(try self.existing(ins.type)), // ref.null
            0xD1 => { // ref.is_null
                _ = try self.popReference();
                try self.push(i32_type);
            },
            0xD2 => { // ref.func
                if (ins.index >= spaces.functions.len) return error.UnknownFunction;
                if (!self.declared.isSet(ins.index)) return error.UndeclaredFuncRef;
                try self.push(spaces.reference(spaces.functions[ins.index]));
            },
            0xD3 => { // ref.eq
                try self.pop(relations.eqref);
                try self.pop(relations.eqref);
                try self.push(i32_type);
            },
            0xD4 => try self.push((try self.popReference()).nonNull()), // ref.as_non_null
            0xD5 => { // br_on_null
                const reference = try self.popReference();
                const list = try self.labelTypes(ins.index);
                try self.popTypes(list);
                try self.pushTypes(list);
                try self.push(reference.nonNull());
            },
            0xD6 => { // br_on_non_null
                const list = try self.referenceLabelTypes(ins.index);
                const reference = try self.popReference();
                if (!spaces.matches(reference.nonNull(), list.at(list.len() - 1))) return error.TypeMismatch;
                try self.popTypes(list.withoutLast());
                try self.pushTypes(list.withoutLast());
            },

            0xFB => try self.checkComposite(ins),
            0xFC => try self.checkBulk(ins),
            0xFD => try self.checkVector(ins),
            0xFE => try self.checkAtomic(ins),
            else => return error.IllegalOpcode,
        }
    }

    fn localType(self: *const Checker, index: u32) Error!Type {
        if (index >= self.locals.total) return error.UnknownLocal;
        return self.locals.get(self.spaces, index);
    }

    fn isInitialized(self: *const Checker, index: u32) bool {
        return index < self.locals.params.len() or (index < self.has_value.bit_length and self.has_value.isSet(index));
    }

    fn initialize(self: *Checker, index: u32) Error!void {
        if (index >= self.has_value.bit_length) try self.has_value.resize(self.allocator, self.locals.total, false);
        if (self.has_value.isSet(index)) return;
        try self.initialized.append(self.allocator, index);
        self.has_value.set(index);
    }

    /// Structs, arrays, casts and i31 values.
    fn checkComposite(self: *Checker, ins: Instruction) Error!void {
        const spaces = self.spaces;
        switch (ins.sub) {
            0x00, 0x01 => { // struct.new, struct.new_default
                const composite = try spaces.typeOfKind(ins.index, .struct_);
                if (ins.sub == 0x00) {
                    var i = composite.field_types.len;
                    while (i > 0 and !self.isUnknown()) {
                        i -= 1;
                        try self.pop(unpacked(relations.field(composite, i)));
                    }
                } else if (!composite.has_defaults) return error.TypeMismatch;
                try self.push(spaces.reference(ins.index));
            },
            0x02...0x05 => { // struct.get, get_s, get_u, set
                const composite = try spaces.typeOfKind(ins.index, .struct_);
                if (ins.index2 >= composite.field_types.len) return error.InvalidTypeIndex;
                const field = relations.field(composite, ins.index2);
                if (ins.sub == 0x05) {
                    if (!relations.isMutable(composite, ins.index2)) return error.TypeMismatch;
                    try self.pop(unpacked(field));
                } else if ((ins.sub == 0x02) != (field.pack == 0)) return error.TypeMismatch;
                try self.pop(spaces.nullableReference(ins.index));
                if (ins.sub != 0x05) try self.push(unpacked(field));
            },
            0x06...0x0A => { // array.new, new_default, new_fixed, new_data, new_elem
                const element = relations.field(try spaces.typeOfKind(ins.index, .array), 0);
                switch (ins.sub) {
                    0x06 => {
                        try self.pop(i32_type);
                        try self.pop(unpacked(element));
                    },
                    0x07 => {
                        if (!relations.hasDefault(element)) return error.TypeMismatch;
                        try self.pop(i32_type);
                    },
                    0x08 => try self.popMany(unpacked(element), ins.index2),
                    else => {
                        try self.checkSegment(ins, element);
                        try self.pop(i32_type);
                        try self.pop(i32_type);
                    },
                }
                try self.push(spaces.reference(ins.index));
            },
            0x0B...0x0E => { // array.get, get_s, get_u, set
                const composite = try spaces.typeOfKind(ins.index, .array);
                const element = relations.field(composite, 0);
                if (ins.sub == 0x0E) {
                    if (!relations.isMutable(composite, 0)) return error.ImmutableArray;
                    try self.pop(unpacked(element));
                } else if ((ins.sub == 0x0B) != (element.pack == 0)) return error.TypeMismatch;
                try self.pop(i32_type);
                try self.pop(spaces.nullableReference(ins.index));
                if (ins.sub != 0x0E) try self.push(unpacked(element));
            },
            0x0F => { // array.len
                try self.pop(relations.arrayref);
                try self.push(i32_type);
            },
            0x10...0x13 => { // array.fill, copy, init_data, init_elem
                const composite = try spaces.typeOfKind(ins.index, .array);
                const element = relations.field(composite, 0);
                if (!relations.isMutable(composite, 0)) return error.ImmutableArray;
                try self.pop(i32_type);
                switch (ins.sub) {
                    0x10 => try self.pop(unpacked(element)),
                    0x11 => {
                        const source = relations.field(try spaces.typeOfKind(ins.index2, .array), 0);
                        if (!relations.storageMatches(spaces.types, source, element)) return error.TypeMismatch;
                        try self.pop(i32_type);
                        try self.pop(spaces.nullableReference(ins.index2));
                    },
                    else => {
                        try self.checkSegment(ins, element);
                        try self.pop(i32_type);
                    },
                }
                try self.pop(i32_type);
                try self.pop(spaces.nullableReference(ins.index));
            },
            0x14...0x17 => { // ref.test, ref.cast
                const target = try self.existing(ins.type);
                try self.pop(relations.topType(spaces.types, target));
                try self.push(if (ins.sub <= 0x15) i32_type else target);
            },
            0x18, 0x19 => { // br_on_cast, br_on_cast_fail
                const source = try self.existing(ins.source);
                const target = try self.existing(ins.type);
                if (!spaces.matches(target, source)) return error.TypeMismatch;
                // What is left when the cast fails can only be null if the target is not.
                const rest = if (relations.isNullable(target)) source.nonNull() else source;
                const list = try self.referenceLabelTypes(ins.index);
                const branch = if (ins.sub == 0x18) target else rest;
                if (!spaces.matches(branch, list.at(list.len() - 1))) return error.TypeMismatch;
                try self.pop(source);
                try self.popTypes(list.withoutLast());
                try self.pushTypes(list.withoutLast());
                try self.push(if (ins.sub == 0x18) rest else target);
            },
            0x1A, 0x1B => { // any.convert_extern, extern.convert_any
                const from, const to = if (ins.sub == 0x1A)
                    .{ relations.externref, relations.anyref }
                else
                    .{ relations.anyref, relations.externref };
                const reference = try self.popReference();
                if (!spaces.matches(reference, from)) return error.TypeMismatch;
                try self.push(if (relations.isNullable(reference)) to else to.nonNull());
            },
            0x1C => { // ref.i31
                try self.pop(i32_type);
                try self.push(relations.i31ref.nonNull());
            },
            0x1D, 0x1E => { // i31.get_s, i31.get_u
                try self.pop(relations.i31ref);
                try self.push(i32_type);
            },
            else => return error.IllegalOpcode,
        }
    }

    /// The segment that array.new_data, new_elem, init_data or init_elem reads from.
    fn checkSegment(self: *const Checker, ins: Instruction, element: Type) Error!void {
        if (ins.sub == 0x09 or ins.sub == 0x12) {
            try self.checkDataSegment(ins.index2);
            if (element.vt.isRef()) return error.InvalidArrayElemType;
        } else if (!relations.storageMatches(self.spaces.types, try self.elementSegment(ins.index2), element)) return error.TypeMismatch;
    }

    /// Saturating conversions, bulk operations and wide arithmetic.
    fn checkBulk(self: *Checker, ins: Instruction) Error!void {
        const spaces = self.spaces;
        switch (ins.sub) {
            0...7 => try self.apply(saturating[ins.sub]),
            8 => { // memory.init
                try self.checkDataSegment(ins.index);
                try self.checkMemory(ins.memory);
                try self.pop(i32_type);
                try self.pop(i32_type);
                try self.pop(spaces.memoryAddress(ins.memory));
            },
            9 => try self.checkDataSegment(ins.index), // data.drop
            10 => { // memory.copy
                try self.checkMemory(@max(ins.index, ins.index2));
                try self.popCopy(spaces.memoryAddress(ins.index), spaces.memoryAddress(ins.index2));
            },
            11 => { // memory.fill
                try self.checkMemory(ins.memory);
                try self.pop(spaces.memoryAddress(ins.memory));
                try self.pop(i32_type);
                try self.pop(spaces.memoryAddress(ins.memory));
            },
            12 => { // table.init
                const element = try self.elementSegment(ins.index);
                try self.checkTable(ins.index2);
                if (!spaces.matches(element, spaces.tableElement(ins.index2))) return error.TypeMismatch;
                try self.pop(i32_type);
                try self.pop(i32_type);
                try self.pop(spaces.tableAddress(ins.index2));
            },
            13 => _ = try self.elementSegment(ins.index), // elem.drop
            14 => { // table.copy
                try self.checkTable(@max(ins.index, ins.index2));
                if (!spaces.matches(spaces.tableElement(ins.index2), spaces.tableElement(ins.index))) return error.TypeMismatch;
                try self.popCopy(spaces.tableAddress(ins.index), spaces.tableAddress(ins.index2));
            },
            15 => { // table.grow
                try self.checkTable(ins.index);
                try self.pop(spaces.tableAddress(ins.index));
                try self.pop(spaces.tableElement(ins.index));
                try self.push(spaces.tableAddress(ins.index));
            },
            16 => { // table.size
                try self.checkTable(ins.index);
                try self.push(spaces.tableAddress(ins.index));
            },
            17 => { // table.fill
                try self.checkTable(ins.index);
                try self.pop(spaces.tableAddress(ins.index));
                try self.pop(spaces.tableElement(ins.index));
                try self.pop(spaces.tableAddress(ins.index));
            },
            0x13, 0x14 => { // i64.add128, i64.sub128
                for (0..4) |_| try self.pop(i64_type);
                try self.push(i64_type);
                try self.push(i64_type);
            },
            0x15, 0x16 => { // i64.mul_wide_s, i64.mul_wide_u
                for (0..2) |_| try self.pop(i64_type);
                try self.push(i64_type);
                try self.push(i64_type);
            },
            else => return error.IllegalOpcode,
        }
    }

    fn checkVector(self: *Checker, ins: Instruction) Error!void {
        if (opcode.simdMemoryNaturalAlignment(ins.sub) != null) {
            const address = try self.memoryOperand(ins);
            // Stores and lane accesses have a vector as operand; the others and lane loads return one.
            const is_store = ins.sub == 0x0B or (ins.sub >= 0x58 and ins.sub <= 0x5B);
            if (is_store or (ins.sub >= 0x54 and ins.sub <= 0x57)) try self.pop(v128_type);
            try self.pop(address);
            if (!is_store) try self.push(v128_type);
            return;
        }
        for (vectorOperands(ins.sub)) |operand| try self.pop(.{ .vt = operand });
        try self.push(.{
            .vt = switch (ins.sub) {
                // extract_lane, any_true, all_true, bitmask
                0x15, 0x16, 0x18, 0x19, 0x1B, 0x53, 0x63, 0x64, 0x83, 0x84, 0xA3, 0xA4, 0xC3, 0xC4 => .i32,
                0x1D => .i64,
                0x1F => .f32,
                0x21 => .f64,
                else => .v128,
            },
        });
    }

    fn checkAtomic(self: *Checker, ins: Instruction) Error!void {
        if (ins.sub == 0x03) return; // atomic.fence
        const address = try self.memoryOperand(ins);
        switch (ins.sub) {
            0x00...0x02 => { // notify, wait32, wait64
                if (ins.alignment() != @as(u32, if (ins.sub == 0x02) 3 else 2)) return error.InvalidAlignment;
                if (ins.sub != 0x00) try self.pop(i64_type); // timeout
                try self.pop(if (ins.sub == 0x02) i64_type else i32_type);
                try self.pop(address);
                try self.push(i32_type);
            },
            0x10...0x4E => {
                // Seven instructions for each operation, always in the same order: i32,
                // i64, i32 with 8 and 16 bits, i64 with 8, 16 and 32 bits.
                const variant = (ins.sub - 0x10) % 7;
                if (ins.alignment() != ([_]u32{ 2, 3, 0, 1, 0, 1, 2 })[variant]) return error.InvalidAlignment;
                const value = if (variant == 0 or variant == 2 or variant == 3) i32_type else i64_type;
                const operands: usize = switch (ins.sub) {
                    0x10...0x16 => 0, // load
                    0x48...0x4E => 2, // cmpxchg
                    else => 1,
                };
                for (0..operands) |_| try self.pop(value);
                try self.pop(address);
                if (ins.sub < 0x17 or ins.sub > 0x1D) try self.push(value); // not a store
            },
            else => return error.IllegalOpcode,
        }
    }
};

/// The type an operand has that comes from a field or an element, or goes there.
fn unpacked(storage: Type) Type {
    return .{ .vt = storage.vt, .tidx = storage.tidx };
}

fn isConstant(ins: Instruction) bool {
    return switch (ins.op) {
        0x23, 0x41...0x44, 0xD0, 0xD2 => true, // global.get, constants, ref.null, ref.func
        0x6A...0x6C, 0x7C...0x7E => true, // add, sub, mul
        0xFB => switch (ins.sub) {
            0x00, 0x01, 0x06...0x08, 0x1A...0x1C => true, // struct.new*, array.new, new_default, new_fixed, conversions, ref.i31
            else => false,
        },
        0xFD => ins.sub == 0x0C,
        else => false,
    };
}

/// The base-2 logarithm of the access size of a scalar load or store.
fn scalarAlignment(op: u8) u32 {
    return switch (op) {
        0x2C, 0x2D, 0x30, 0x31, 0x3A, 0x3C => 0,
        0x2E, 0x2F, 0x32, 0x33, 0x3B, 0x3D => 1,
        0x29, 0x2B, 0x37, 0x39 => 3,
        else => 2,
    };
}

/// The type of what a scalar load returns or a store writes.
fn scalarType(op: u8) ValType {
    return switch (op) {
        0x28, 0x2C...0x2F, 0x36, 0x3A, 0x3B => .i32,
        0x2A, 0x38 => .f32,
        0x2B, 0x39 => .f64,
        else => .i64,
    };
}

/// An instruction that takes operands of one type.
const Signature = struct { count: u8, operand: ValType, result: ValType };

const numeric = blk: {
    var table: [256]Signature = undefined;
    for ([_]struct { u8, u8, u8, ValType, ValType }{
        // first, last, operands, their type, result
        .{ 0x45, 0x45, 1, .i32, .i32 }, // eqz
        .{ 0x46, 0x4F, 2, .i32, .i32 }, // comparisons
        .{ 0x50, 0x50, 1, .i64, .i32 },
        .{ 0x51, 0x5A, 2, .i64, .i32 },
        .{ 0x5B, 0x60, 2, .f32, .i32 },
        .{ 0x61, 0x66, 2, .f64, .i32 },
        .{ 0x67, 0x69, 1, .i32, .i32 }, // clz, ctz, popcnt
        .{ 0x6A, 0x78, 2, .i32, .i32 },
        .{ 0x79, 0x7B, 1, .i64, .i64 },
        .{ 0x7C, 0x8A, 2, .i64, .i64 },
        .{ 0x8B, 0x91, 1, .f32, .f32 }, // abs to sqrt
        .{ 0x92, 0x98, 2, .f32, .f32 },
        .{ 0x99, 0x9F, 1, .f64, .f64 },
        .{ 0xA0, 0xA6, 2, .f64, .f64 },
        .{ 0xA7, 0xA7, 1, .i64, .i32 }, // conversions
        .{ 0xA8, 0xA9, 1, .f32, .i32 },
        .{ 0xAA, 0xAB, 1, .f64, .i32 },
        .{ 0xAC, 0xAD, 1, .i32, .i64 },
        .{ 0xAE, 0xAF, 1, .f32, .i64 },
        .{ 0xB0, 0xB1, 1, .f64, .i64 },
        .{ 0xB2, 0xB3, 1, .i32, .f32 },
        .{ 0xB4, 0xB5, 1, .i64, .f32 },
        .{ 0xB6, 0xB6, 1, .f64, .f32 },
        .{ 0xB7, 0xB8, 1, .i32, .f64 },
        .{ 0xB9, 0xBA, 1, .i64, .f64 },
        .{ 0xBB, 0xBB, 1, .f32, .f64 },
        .{ 0xBC, 0xBC, 1, .f32, .i32 }, // reinterpretations
        .{ 0xBD, 0xBD, 1, .f64, .i64 },
        .{ 0xBE, 0xBE, 1, .i32, .f32 },
        .{ 0xBF, 0xBF, 1, .i64, .f64 },
        .{ 0xC0, 0xC1, 1, .i32, .i32 }, // sign extensions
        .{ 0xC2, 0xC4, 1, .i64, .i64 },
    }) |range| {
        for (range[0]..@as(usize, range[1]) + 1) |op| table[op] = .{ .count = range[2], .operand = range[3], .result = range[4] };
    }
    break :blk table;
};

const saturating = [8]Signature{
    .{ .count = 1, .operand = .f32, .result = .i32 },
    .{ .count = 1, .operand = .f32, .result = .i32 },
    .{ .count = 1, .operand = .f64, .result = .i32 },
    .{ .count = 1, .operand = .f64, .result = .i32 },
    .{ .count = 1, .operand = .f32, .result = .i64 },
    .{ .count = 1, .operand = .f32, .result = .i64 },
    .{ .count = 1, .operand = .f64, .result = .i64 },
    .{ .count = 1, .operand = .f64, .result = .i64 },
};

/// The operands of a vector instruction that does not access memory, last first.
fn vectorOperands(sub: u32) []const ValType {
    return switch (sub) {
        0x0C => &.{}, // v128.const
        0x0F...0x11 => &.{.i32}, // splat
        0x12 => &.{.i64},
        0x13 => &.{.f32},
        0x14 => &.{.f64},
        0x17, 0x1A, 0x1C => &.{ .i32, .v128 }, // replace_lane
        0x1E => &.{ .i64, .v128 },
        0x20 => &.{ .f32, .v128 },
        0x22 => &.{ .f64, .v128 },
        0x6B...0x6D, 0x8B...0x8D, 0xAB...0xAD, 0xCB...0xCD => &.{ .i32, .v128 }, // shifts
        0x52, 0x105...0x10C, 0x113 => &.{ .v128, .v128, .v128 }, // bitselect, relaxed madd, laneselect and dot
        0x15,
        0x16,
        0x18,
        0x19,
        0x1B,
        0x1D,
        0x1F,
        0x21, // extract_lane
        0x4D,
        0x53,
        0x5E...0x64,
        0x67...0x6A,
        0x74,
        0x75,
        0x7A,
        0x7C...0x81,
        0x83,
        0x84,
        0x87...0x8A,
        0x94, // not, any_true, i8x16, rounding, i16x8
        0xA0,
        0xA1,
        0xA3,
        0xA4,
        0xA7...0xAA,
        0xC0,
        0xC1,
        0xC3,
        0xC4,
        0xC7...0xCA, // i32x4, i64x2
        0xE0,
        0xE1,
        0xE3,
        0xEC,
        0xED,
        0xEF,
        0xF8...0xFF,
        0x101...0x104, // f32x4, f64x2, conversions
        => &.{.v128},
        else => &.{ .v128, .v128 },
    };
}
