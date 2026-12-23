//! Reads the immediates of wasm instructions.
//!
//! Whatever walks a function body without executing it has to step over the
//! immediates of every instruction, also of those it does not care about: a
//! byte of a `v128.const` or of a memory offset may have the value of any
//! opcode. This is the one place that knows what follows which opcode.

const std = @import("std");
const leb128 = @import("../../shared/utils/leb128.zig");
const opcode = @import("opcode.zig");
const ValType = @import("../common/types.zig").ValType;

pub const Error = leb128.Error || error{ IllegalOpcode, InvalidValType };

/// `Type.tidx` of a type that is not given by its index.
pub const no_index: u32 = 0xFFFF_FFFF;
/// `Type.tidx` of `nofunc` and `none`.
pub const bottom_func: u32 = 0xFFFF_FFFE;
/// `Type.tidx` of `noextern` and `noexn`.
pub const bottom_extern: u32 = 0xFFFF_FFFD;
/// `Type.tidx` of a reference that cannot be null, where `Type.vt` does not say so.
pub const non_null: u32 = 0xFFFF_FFFC;
/// The same for `noexn`.
pub const non_null_bottom: u32 = 0xFFFF_FFFB;
pub const first_reserved_index: u32 = 0xFFFF_FFF0;

/// A value type. A reference to a type of the module has the `vt` of a function
/// reference and the index of the type, whatever kind of type it is.
pub const Type = packed struct(u64) {
    vt: ValType,
    /// The width of a field or an element: 1 for i8, 2 for i16, 0 for all others.
    pack: u8 = 0,
    _: u16 = 0,
    tidx: u32 = no_index,

    pub fn eql(a: Type, b: Type) bool {
        return @as(u64, @bitCast(a)) == @as(u64, @bitCast(b));
    }

    pub fn isIndexed(self: Type) bool {
        return self.tidx < first_reserved_index;
    }

    /// The type without null.
    pub fn nonNull(self: Type) Type {
        var result = self;
        switch (self.vt) {
            .funcref => result.vt = .nonfuncref,
            .externref => result.vt = .nonexternref,
            .anyref, .eqref, .i31ref, .structref, .arrayref, .nullref => result.tidx = non_null,
            .exnref => result.tidx = if (self.tidx == no_index or self.tidx == non_null) non_null else non_null_bottom,
            else => {},
        }
        return result;
    }
};

pub const BlockType = union(enum) {
    empty,
    /// One result.
    value: Type,
    /// The index of a function type.
    index: u32,
};

/// Where a `try_table` branches for one kind of exception.
pub const CatchClause = struct {
    /// Null for exceptions of every tag.
    tag: ?u32,
    /// Whether a reference to the exception follows its values.
    with_reference: bool,
    label: u32,
};

pub const Instruction = struct {
    /// The opcode, or the prefix byte of `sub`.
    op: u8,
    sub: u32 = 0,
    /// Function, type, local, global, table, segment, tag or label index.
    index: u32 = 0,
    /// The second index of an instruction that has two.
    index2: u32 = 0,
    memory: u32 = 0,
    /// Alignment and flag bits of a memory access, as encoded.
    align_flags: u32 = 0,
    offset: u64 = 0,
    block: BlockType = .empty,
    /// Where the labels of a `br_table` or the clauses of a `try_table` begin,
    /// with their number.
    list: usize = 0,
    /// The type a `ref.null` or the operands of a `select` have, or a test or cast looks for.
    type: Type = .{ .vt = .anyref },
    /// The type that `br_on_cast` and `br_on_cast_fail` begin with.
    source: Type = .{ .vt = .anyref },
    /// The bytes of a v128.const, the lanes of a shuffle, or one lane index.
    bytes: []const u8 = &.{},

    /// The base-2 logarithm of the alignment of a memory access.
    pub fn alignment(self: Instruction) u32 {
        return self.align_flags & 0x3F;
    }
};

const Layout = enum {
    none,
    index,
    two_indices,
    memory_access,
    memory_index,
    block_type,
    try_table,
    br_table,
    value_types,
    i32_const,
    i64_const,
    f32_const,
    f64_const,
    heap_type,
    gc,
    misc,
    simd,
    atomic,
    illegal,
};

const layouts = blk: {
    var table: [256]Layout = @splat(.illegal);
    for ([_]u8{ 0x00, 0x01, 0x05, 0x0A, 0x0B, 0x0F, 0x19, 0x1A, 0x1B, 0xD1, 0xD3, 0xD4 }) |op| table[op] = .none;
    for (0x45..0xC5) |op| table[op] = .none;
    // catch, throw, rethrow, br, br_if, call, return_call, call_ref,
    // return_call_ref, delegate, ref.func, br_on_null, br_on_non_null
    for ([_]u8{ 0x07, 0x08, 0x09, 0x0C, 0x0D, 0x10, 0x12, 0x14, 0x15, 0x18, 0xD2, 0xD5, 0xD6 }) |op| table[op] = .index;
    for (0x20..0x27) |op| table[op] = .index; // locals, globals, table.get, table.set
    for ([_]u8{ 0x02, 0x03, 0x04, 0x06 }) |op| table[op] = .block_type;
    for ([_]u8{ 0x11, 0x13 }) |op| table[op] = .two_indices; // indirect calls
    for (0x28..0x3F) |op| table[op] = .memory_access;
    for ([_]u8{ 0x3F, 0x40 }) |op| table[op] = .memory_index;
    table[0x0E] = .br_table;
    table[0x1C] = .value_types;
    table[0x1F] = .try_table;
    table[0x41] = .i32_const;
    table[0x42] = .i64_const;
    table[0x43] = .f32_const;
    table[0x44] = .f64_const;
    table[0xD0] = .heap_type;
    table[0xFB] = .gc;
    table[0xFC] = .misc;
    table[0xFD] = .simd;
    table[0xFE] = .atomic;
    break :blk table;
};

/// Reads the instruction at `pos` and moves `pos` behind it.
pub inline fn next(code: []const u8, pos: *usize) Error!Instruction {
    if (pos.* >= code.len) return error.UnexpectedEnd;
    const op = code[pos.*];
    pos.* += 1;
    return after(code, pos, op);
}

/// Reads what follows `op`, whose own byte has been read already.
pub inline fn after(code: []const u8, pos: *usize, op: u8) Error!Instruction {
    return read(.everything, code, pos, op);
}

/// Moves `pos` behind what follows `op`, in code that `next` has accepted
/// before. The interpreter does this each time it enters a block.
pub inline fn skip(code: []const u8, pos: *usize, op: u8) Error!void {
    _ = try read(.position, code, pos, op);
}

/// What an instruction means for somebody who looks for the end of a block.
const Step = enum { plain, number, memory_access, block, @"else", end, delegate, other };

const steps = blk: {
    var table: [256]Step = undefined;
    for (&table, layouts, 0..) |*step, layout, op| step.* = switch (layout) {
        .none => if (op == 0x05) .@"else" else if (op == 0x0B) .end else .plain,
        .index, .memory_index, .i32_const, .i64_const => if (op == 0x18) .delegate else .number,
        .memory_access => .memory_access,
        .block_type, .try_table => .block,
        else => .other,
    };
    break :blk table;
};

pub const BlockExtent = struct { end: usize, else_body: ?usize };

/// Finds the end of the block whose body begins at `start`, and what is behind
/// its `else`, in code that `next` has accepted before. The interpreter does this
/// each time it enters a block.
pub fn blockExtent(code: []const u8, start: usize) BlockExtent {
    var depth: u32 = 1;
    var pos = start;
    var else_body: ?usize = null;
    while (pos < code.len) {
        const op = code[pos];
        pos += 1;
        switch (steps[op]) {
            .plain => {},
            .number => skipNumber(code, &pos),
            .memory_access => {
                // Bit 6, in the first byte, says that the index of the memory follows.
                const flags = if (pos < code.len) code[pos] else break;
                skipNumber(code, &pos);
                if (flags & 0x40 != 0) skipNumber(code, &pos);
                skipNumber(code, &pos);
            },
            .block => {
                depth += 1;
                pos = positionAfter(code, pos, op) orelse break;
            },
            .@"else" => if (depth == 1) {
                else_body = pos;
            },
            .end => {
                depth -= 1;
                if (depth == 0) break;
            },
            .delegate => { // ends its `try` without an `end`
                skipNumber(code, &pos);
                depth -= 1;
                if (depth == 0) break;
            },
            .other => pos = positionAfter(code, pos, op) orelse break,
        }
    }
    return .{ .end = pos, .else_body = else_body };
}

/// `skip` for walks that keep the position in a register.
fn positionAfter(code: []const u8, pos: usize, op: u8) ?usize {
    var end = pos;
    skip(code, &end, op) catch return null;
    return end;
}

inline fn read(comptime wanted: enum { everything, position }, code: []const u8, pos: *usize, op: u8) Error!Instruction {
    var result: Instruction = .{ .op = op };
    const layout = layouts[op];
    if (wanted == .position) switch (layout) {
        .index, .memory_index, .i32_const, .i64_const => {
            skipNumber(code, pos);
            return result;
        },
        .memory_access => {
            if (try unsigned(u32, code, pos) & 0x40 != 0) skipNumber(code, pos);
            skipNumber(code, pos);
            return result;
        },
        else => {},
    };
    switch (layout) {
        .none => {},
        .index => result.index = try unsigned(u32, code, pos),
        .two_indices => {
            result.index = try unsigned(u32, code, pos);
            result.index2 = try unsigned(u32, code, pos);
        },
        .memory_access => try memoryAccess(code, pos, &result),
        .memory_index => result.memory = try unsigned(u32, code, pos),
        .block_type => result.block = try blockType(code, pos),
        .i32_const => _ = try signed(i32, code, pos),
        .i64_const => _ = try signed(i64, code, pos),
        .f32_const => _ = try fixed(code, pos, 4),
        .f64_const => _ = try fixed(code, pos, 8),
        .heap_type => result.type = try heapType(code, pos),
        .br_table => {
            result.list = pos.*;
            var labels = @as(u64, try unsigned(u32, code, pos)) + 1;
            while (labels > 0) : (labels -= 1) _ = try unsigned(u32, code, pos);
        },
        .value_types => {
            result.index = try unsigned(u32, code, pos);
            for (0..result.index) |_| result.type = try valueType(code, pos);
        },
        .try_table => {
            result.block = try blockType(code, pos);
            result.list = pos.*;
            for (0..try unsigned(u32, code, pos)) |_| _ = try catchClause(code, pos);
        },
        .gc => return prefixed(gc, code, pos),
        .misc => return prefixed(misc, code, pos),
        .simd => return prefixed(simd, code, pos),
        .atomic => return prefixed(atomic, code, pos),
        .illegal => return error.IllegalOpcode,
    }
    return result;
}

/// Calls `reader` without giving away the address of `pos` or of a result, which
/// would keep both in memory. Walks that only want to get to the end of a block
/// are a third slower then.
inline fn prefixed(comptime reader: fn ([]const u8, *usize) Error!Instruction, code: []const u8, pos: *usize) Error!Instruction {
    var end = pos.*;
    const result = try reader(code, &end);
    pos.* = end;
    return result;
}

fn gc(code: []const u8, pos: *usize) Error!Instruction {
    var result: Instruction = .{ .op = 0xFB, .sub = try unsigned(u32, code, pos) };
    switch (result.sub) {
        // struct.new*, array.new, array.new_default, array.get*, array.set, array.fill
        0x00, 0x01, 0x06, 0x07, 0x0B...0x0E, 0x10 => result.index = try unsigned(u32, code, pos),
        // struct.get*, struct.set, array.new_fixed, array.new_data, array.new_elem,
        // array.copy, array.init_data, array.init_elem
        0x02...0x05, 0x08...0x0A, 0x11...0x13 => {
            result.index = try unsigned(u32, code, pos);
            result.index2 = try unsigned(u32, code, pos);
        },
        // ref.test, ref.cast, each without and with null
        0x14...0x17 => {
            const target = try heapType(code, pos);
            result.type = if (result.sub & 1 == 0) target.nonNull() else target;
        },
        // br_on_cast, br_on_cast_fail
        0x18, 0x19 => {
            const flags = (try fixed(code, pos, 1))[0];
            if (flags > 3) return error.IllegalOpcode;
            result.index = try unsigned(u32, code, pos);
            const source = try heapType(code, pos);
            const target = try heapType(code, pos);
            result.source = if (flags & 1 == 0) source.nonNull() else source;
            result.type = if (flags & 2 == 0) target.nonNull() else target;
        },
        // array.len, any.convert_extern, extern.convert_any, i31 operations
        0x0F, 0x1A...0x1E => {},
        else => return error.IllegalOpcode,
    }
    return result;
}

fn misc(code: []const u8, pos: *usize) Error!Instruction {
    var result: Instruction = .{ .op = 0xFC, .sub = try unsigned(u32, code, pos) };
    switch (result.sub) {
        0...7 => {}, // saturating truncations
        8 => { // memory.init
            result.index = try unsigned(u32, code, pos);
            result.memory = try unsigned(u32, code, pos);
        },
        9, 13, 15...17 => result.index = try unsigned(u32, code, pos), // data.drop, elem.drop, table.grow, size, fill
        10, 12, 14 => { // memory.copy, table.init, table.copy
            result.index = try unsigned(u32, code, pos);
            result.index2 = try unsigned(u32, code, pos);
        },
        11 => result.memory = try unsigned(u32, code, pos), // memory.fill
        0x13...0x16 => {}, // wide arithmetic: i64.add128, sub128, mul_wide_s, mul_wide_u
        else => return error.IllegalOpcode,
    }
    return result;
}

fn simd(code: []const u8, pos: *usize) Error!Instruction {
    var result: Instruction = .{ .op = 0xFD, .sub = try unsigned(u32, code, pos) };
    if (opcode.simdMemoryNaturalAlignment(result.sub)) |natural| {
        try memoryAccess(code, pos, &result);
        if (result.align_flags & ~@as(u32, 0x40) > natural) return error.IllegalOpcode;
    }
    switch (result.sub) {
        0x0C => result.bytes = try fixed(code, pos, 16), // v128.const
        0x0D => { // i8x16.shuffle
            result.bytes = try fixed(code, pos, 16);
            for (result.bytes) |lane| if (lane >= 32) return error.IllegalOpcode;
        },
        else => if (opcode.simdLaneCount(result.sub)) |lanes| {
            result.bytes = try fixed(code, pos, 1);
            if (result.bytes[0] >= lanes) return error.IllegalOpcode;
        } else if (!opcode.isValidSimdSubopcode(result.sub)) return error.IllegalOpcode,
    }
    return result;
}

fn atomic(code: []const u8, pos: *usize) Error!Instruction {
    var result: Instruction = .{ .op = 0xFE, .sub = try unsigned(u32, code, pos) };
    switch (result.sub) {
        0x03 => if ((try fixed(code, pos, 1))[0] != 0) return error.IllegalOpcode, // atomic.fence
        0x00...0x02, 0x10...0x4E => try memoryAccess(code, pos, &result),
        else => return error.IllegalOpcode,
    }
    return result;
}

inline fn memoryAccess(code: []const u8, pos: *usize, result: *Instruction) Error!void {
    result.align_flags = try unsigned(u32, code, pos);
    if (result.align_flags & 0x40 != 0) result.memory = try unsigned(u32, code, pos);
    result.offset = try unsigned(u64, code, pos);
}

inline fn blockType(code: []const u8, pos: *usize) Error!BlockType {
    if (pos.* >= code.len) return error.UnexpectedEnd;
    switch (code[pos.*]) {
        0x40 => {
            pos.* += 1;
            return .empty;
        },
        0x41...0x7F => return .{ .value = try valueType(code, pos) },
        else => return .{ .index = try typeIndex(code, pos) },
    }
}

/// Reads the number of labels, clauses or values that follow, or a label.
pub fn count(code: []const u8, pos: *usize) Error!u32 {
    return unsigned(u32, code, pos);
}

/// Reads a clause of a `try_table`. Labels count the blocks around it.
pub fn catchClause(code: []const u8, pos: *usize) Error!CatchClause {
    const kind = (try fixed(code, pos, 1))[0];
    if (kind > 3) return error.IllegalOpcode;
    return .{
        .tag = if (kind < 2) try unsigned(u32, code, pos) else null,
        .with_reference = kind & 1 != 0,
        .label = try unsigned(u32, code, pos),
    };
}

/// Reads a type index, which is written like a signed number of 33 bits.
fn typeIndex(code: []const u8, pos: *usize) Error!u32 {
    const start = pos.*;
    const index = try signed(i64, code, pos);
    if (pos.* - start > 5 or index < 0 or index >= first_reserved_index) return error.InvalidValType;
    return @intCast(index);
}

/// Reads the type of a value.
pub fn valueType(code: []const u8, pos: *usize) Error!Type {
    if (pos.* >= code.len) return error.UnexpectedEnd;
    const vt: ValType = switch (code[pos.*]) {
        0x7F => .i32,
        0x7E => .i64,
        0x7D => .f32,
        0x7C => .f64,
        0x7B => .v128,
        0x63 => { // ref null
            pos.* += 1;
            return heapType(code, pos);
        },
        0x64 => { // ref
            pos.* += 1;
            return (try heapType(code, pos)).nonNull();
        },
        0x69...0x74 => return heapType(code, pos), // short for ref null
        else => return error.InvalidValType,
    };
    pos.* += 1;
    return .{ .vt = vt };
}

/// Reads the type of a field or of the elements of an array.
pub fn storageType(code: []const u8, pos: *usize) Error!Type {
    if (pos.* >= code.len) return error.UnexpectedEnd;
    const pack: u8 = switch (code[pos.*]) {
        0x78 => 1,
        0x77 => 2,
        else => return valueType(code, pos),
    };
    pos.* += 1;
    return .{ .vt = .i32, .pack = pack };
}

/// Reads a heap type and returns the type of a reference to it that may be null.
pub fn heapType(code: []const u8, pos: *usize) Error!Type {
    if (pos.* >= code.len) return error.UnexpectedEnd;
    const byte = code[pos.*];
    if (byte < 0x40 or byte >= 0x80) return .{ .vt = .funcref, .tidx = try typeIndex(code, pos) };
    pos.* += 1;
    return switch (byte) {
        0x69 => .{ .vt = .exnref },
        0x6A => .{ .vt = .arrayref },
        0x6B => .{ .vt = .structref },
        0x6C => .{ .vt = .i31ref },
        0x6D => .{ .vt = .eqref },
        0x6E => .{ .vt = .anyref },
        0x6F => .{ .vt = .externref },
        0x70 => .{ .vt = .funcref },
        0x71 => .{ .vt = .nullref, .tidx = bottom_func }, // none
        0x72 => .{ .vt = .externref, .tidx = bottom_extern }, // noextern
        0x73 => .{ .vt = .funcref, .tidx = bottom_func }, // nofunc
        0x74 => .{ .vt = .exnref, .tidx = bottom_extern }, // noexn
        else => error.InvalidValType,
    };
}

inline fn skipNumber(code: []const u8, pos: *usize) void {
    while (pos.* < code.len) {
        const byte = code[pos.*];
        pos.* += 1;
        if (byte < 0x80) break;
    }
}

inline fn unsigned(comptime T: type, code: []const u8, pos: *usize) Error!T {
    const result = try leb128.readUnsigned(T, code[pos.*..]);
    pos.* += result.bytes_read;
    return result.value;
}

inline fn signed(comptime T: type, code: []const u8, pos: *usize) Error!T {
    const result = try leb128.readSigned(T, code[pos.*..]);
    pos.* += result.bytes_read;
    return result.value;
}

inline fn fixed(code: []const u8, pos: *usize, len: usize) Error![]const u8 {
    if (code.len - pos.* < len) return error.UnexpectedEnd;
    defer pos.* += len;
    return code[pos.*..][0..len];
}

test "every immediate is read to its end" {
    const cases = [_][]const u8{
        &.{ 0x02, 0x40 }, // block
        &.{ 0x03, 0x63, 0xD2, 0x01 }, // loop (result (ref null 210))
        &.{ 0x04, 0xD2, 0x01 }, // if (type 210)
        &.{ 0x1F, 0x7F, 4, 0, 0xD2, 0x01, 11, 1, 2, 11, 2, 11, 3, 0xD2, 0x01 }, // try_table
        &.{ 0x0E, 2, 0xD2, 0x01, 11, 0x80, 0x01 }, // br_table
        &.{ 0x1C, 2, 0x64, 0xD2, 0x01, 0x7F }, // select (result (ref 210) i32)
        &.{ 0x11, 0xD2, 0x01, 11 }, // call_indirect
        &.{ 0x28, 0x02, 0xD2, 0x01 }, // i32.load offset=210
        &.{ 0x3E, 0x42, 11, 0xD2, 0x81, 0x80, 0x80, 0x10 }, // i64.store32 in memory 11, offset beyond 32 bits
        &.{ 0x41, 0xD2, 0x01 }, // i32.const
        &.{ 0x42, 0xD2, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x00 }, // i64.const
        &.{ 0x43, 11, 0xD2, 1, 11 }, // f32.const
        &.{ 0x44, 11, 0xD2, 1, 11, 11, 11, 11, 11 }, // f64.const
        &.{ 0xD0, 0xD2, 0x01 }, // ref.null 210
        &.{ 0xD0, 0x70 }, // ref.null func
        &.{ 0xFB, 0x08, 0xD2, 0x01, 11 }, // array.new_fixed
        &.{ 0xFB, 0x14, 0xD2, 0x01 }, // ref.test
        &.{ 0xFB, 0x18, 3, 11, 0x6E, 0xD2, 0x01 }, // br_on_cast 11 anyref (ref null 210)
        &.{ 0xFC, 0x08, 0xD2, 0x01, 11 }, // memory.init
        &.{ 0xFC, 0x09, 11 }, // data.drop
        &.{ 0xFC, 0x0A, 11, 2 }, // memory.copy
        &.{ 0xFC, 0x11, 0xD2, 0x01 }, // table.fill
        &.{ 0xFC, 0x16 }, // i64.mul_wide_u
        &.{ 0xFD, 0x00, 0x00, 0xD2, 0x01 }, // v128.load offset=210 align=1
        &([_]u8{ 0xFD, 0x0C } ++ @as([16]u8, @splat(0xD2))), // v128.const
        &([_]u8{ 0xFD, 0x0D } ++ @as([16]u8, @splat(11))), // i8x16.shuffle
        &.{ 0xFD, 0x16, 11 }, // i8x16.extract_lane_u
        &.{ 0xFD, 0x54, 0x40, 11, 0xD2, 0x01, 11 }, // v128.load8_lane in memory 11
        &.{ 0xFD, 0x5C, 0x00, 11 }, // v128.load32_zero
        &.{ 0xFD, 0x93, 0x02 }, // i32x4.relaxed_dot_i8x16_i7x16_add_s
        &.{ 0xFE, 0x03, 0x00 }, // atomic.fence
        &.{ 0xFE, 0x10, 0x42, 11, 0xD2, 0x01 }, // i32.atomic.load in memory 11
    };
    for (cases) |code| {
        var pos: usize = 0;
        const ins = try next(code, &pos);
        try std.testing.expectEqual(code[0], ins.op);
        try std.testing.expectEqual(code.len, pos);
        pos = 1;
        try skip(code, &pos, code[0]);
        try std.testing.expectEqual(code.len, pos);
        for (0..code.len) |len| {
            pos = 0;
            try std.testing.expectError(error.UnexpectedEnd, next(code[0..len], &pos));
        }
    }
}

test "the end of a block is found behind everything that can be in it" {
    const inner = [_]u8{
        0x02, 0x40, 0x05, 0x0B, // block with an else of its own (only its place counts)
        0x06, 0x40, 0x01, 0x18, 0x00, // try, nop, delegate 0
        0x06, 0x40, 0x07, 0x05, 0x19, 0x0B, // try, catch 5, catch_all, end
        0x1F, 0x40, 1, 2, 0x0B, 0x0B, // try_table with catch_all 11
        0x41, 0x8B, 0x00, // i32.const 11, longer than needed
        0x28, 0x02, 0x0B, 0x28, 0x42, 0x0B, 0x05, 0x28, 0xC2, 0x00, 0x05, 0x0B, // loads
        0x44, 11, 5, 11, 5, 11, 5, 11, 5, // f64.const
        0xFC, 0x0A, 0x05, 0x0B, // memory.copy
        0x0E, 1, 0x05, 0x0B, // br_table
    };
    const code = inner ++ [_]u8{0x05} ++ inner ++ [_]u8{ 0x0B, 0x0B };
    const extent = blockExtent(&code, 0);
    try std.testing.expectEqual(code.len - 1, extent.end);
    try std.testing.expectEqual(inner.len + 1, extent.else_body.?);
}

test "immediates that are not wasm are refused" {
    const cases = [_][]const u8{
        &.{0xFF},
        &.{ 0xFB, 0x1F },
        &.{ 0xFC, 0x12 },
        &.{ 0xFD, 0x9A, 0x01 },
        &.{ 0xFE, 0x04 },
        &.{ 0xFE, 0x03, 0x01 },
        &.{ 0x1F, 0x40, 1, 4, 0 },
    };
    for (cases) |code| {
        var pos: usize = 0;
        try std.testing.expectError(error.IllegalOpcode, next(code, &pos));
    }
}
