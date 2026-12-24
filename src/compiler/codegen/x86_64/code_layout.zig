//! Placement of hot code relative to the 64-byte blocks in which x86-64
//! processors fetch instructions and cache decoded ones.
//!
//! A tight loop whose last branch straddles two blocks can run 10-30% slower
//! than the same bytes placed elsewhere, so without this the speed of a loop
//! depends on the size of everything emitted before it.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const emit = @import("emit.zig");

pub const block_size = 64;

fn padding(offset: usize) usize {
    return -%offset % block_size;
}

/// Starts the next function in `text` on a new block, so that alignment
/// within the function means something. The gap traps if it is ever reached.
pub fn alignFunction(text: *std.ArrayList(u8), allocator: std.mem.Allocator) !void {
    try text.appendNTimes(allocator, 0xcc, padding(text.items.len));
}

/// Reduces `headers` (by BlockId) to those worth aligning: innermost loops
/// without calls. A loop that calls out is not limited by instruction fetch,
/// but would pay for the NOPs whenever it is entered, which in a recursive
/// function is every activation.
pub fn keepHotLoops(func: *const ir.IrFunction, block_order: []const ir.BlockId, depth: []const u8, headers: []bool) void {
    for (block_order, 0..) |b, i| {
        if (headers[b]) headers[b] = depth[b] > 0 and isHotLoop(func, block_order[i..], depth, headers);
    }
}

/// `body` starts at the loop's header; `reorderBlocks` keeps loops contiguous.
fn isHotLoop(func: *const ir.IrFunction, body: []const ir.BlockId, depth: []const u8, headers: []const bool) bool {
    for (body, 0..) |b, i| {
        if (depth[b] < depth[body[0]]) break;
        // The next loop: either inside this one or right behind it.
        if (i > 0 and headers[b]) return depth[b] == depth[body[0]];
        for (func.blocks.items[b].instructions.items) |inst| switch (inst.op) {
            .call, .call_indirect, .call_ref => return false,
            else => {},
        };
    }
    return true;
}

pub fn alignLoop(code: *emit.CodeBuffer) !void {
    var left = padding(code.len());
    while (left > 0) {
        const n = @min(left, nops.len);
        try code.emitSlice(nops[n - 1]);
        left -= n;
    }
}

/// The recommended multi-byte forms, by length.
const nops = [_][]const u8{
    &.{0x90},
    &.{ 0x66, 0x90 },
    &.{ 0x0f, 0x1f, 0x00 },
    &.{ 0x0f, 0x1f, 0x40, 0x00 },
    &.{ 0x0f, 0x1f, 0x44, 0x00, 0x00 },
    &.{ 0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00 },
    &.{ 0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00 },
    &.{ 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 },
    &.{ 0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 },
};

/// The `rel32` of a branch, filled in once every block has its offset.
pub const BranchPatch = struct {
    patch_offset: usize,
    target_block: ir.BlockId,
};

/// Lets the block that starts at `start` and ends `code` fall through to
/// `next`, the block laid out behind it, if it ends in `jmp next` or in
/// `jcc next; jmp other`. The latter becomes `jncc other`. Returns whether the
/// final jump was dropped.
pub fn fallThrough(code: *emit.CodeBuffer, patches: *std.ArrayList(BranchPatch), start: usize, next: ir.BlockId) bool {
    const items = patches.items;
    if (items.len == 0) return false;
    const jmp = items[items.len - 1];
    if (jmp.patch_offset + 4 != code.len()) return false;
    if (jmp.target_block != next) {
        if (items.len < 2) return false;
        const jcc = &items[items.len - 2];
        // In front of a block that only jumps there is the `jcc` of another one.
        if (jcc.patch_offset < start or jcc.patch_offset + 5 != jmp.patch_offset) return false;
        const opcode = &code.bytes.items[jcc.patch_offset - 1];
        if (jcc.target_block != next or opcode.* & 0xf0 != 0x80) return false;
        // The lowest bit of a condition code negates it.
        opcode.* ^= 1;
        jcc.target_block = jmp.target_block;
    }
    code.truncate(code.len() - 5);
    _ = patches.pop();
    return true;
}

const testing = std.testing;
const compile = @import("compile.zig");

test "a block falls through to the next one whichever way its branch goes" {
    const Branch = struct { enum(u8) { jb = 0x82, jae = 0x83, jmp = 0xe9 }, ir.BlockId };
    const Case = struct { blocks: []const []const Branch, left: []const Branch };
    for ([_]Case{
        .{ .blocks = &.{&.{ .{ .jb, 5 }, .{ .jmp, 1 } }}, .left = &.{.{ .jb, 5 }} },
        .{ .blocks = &.{&.{ .{ .jb, 1 }, .{ .jmp, 5 } }}, .left = &.{.{ .jae, 5 }} },
        .{ .blocks = &.{&.{ .{ .jb, 1 }, .{ .jmp, 1 } }}, .left = &.{.{ .jb, 1 }} },
        .{ .blocks = &.{&.{ .{ .jb, 5 }, .{ .jmp, 6 } }}, .left = &.{ .{ .jb, 5 }, .{ .jmp, 6 } } },
        // Other blocks may branch to the second one, so its jump has to stay.
        .{ .blocks = &.{ &.{ .{ .jb, 2 }, .{ .jmp, 1 } }, &.{.{ .jmp, 5 }} }, .left = &.{ .{ .jb, 2 }, .{ .jmp, 5 } } },
    }) |case| {
        var code: emit.CodeBuffer = .init(testing.allocator);
        defer code.deinit();
        var patches: std.ArrayList(BranchPatch) = .empty;
        defer patches.deinit(testing.allocator);
        for (case.blocks, 1..) |branches, next| {
            const start = code.len();
            for (branches) |b| {
                if (b[0] != .jmp) try code.emitByte(0x0f);
                try code.emitByte(@backingInt(b[0]));
                try patches.append(testing.allocator, .{ .patch_offset = code.len(), .target_block = b[1] });
                try code.emitI32(0);
            }
            _ = fallThrough(&code, &patches, start, @intCast(next));
        }
        try testing.expectEqual(case.left.len, patches.items.len);
        for (patches.items, case.left) |p, b| {
            try testing.expectEqual(@backingInt(b[0]), code.bytes.items[p.patch_offset - 1]);
            try testing.expectEqual(b[1], p.target_block);
        }
        try testing.expectEqual(patches.items[patches.items.len - 1].patch_offset + 4, code.len());
    }
}

/// `depth` nested loops, each of a header and a latch, around one `xor` or
/// one call.
fn testLoops(depth: u32, call: bool) !ir.IrFunction {
    var func = ir.IrFunction.init(testing.allocator, 1, 1, 1);
    errdefer func.deinit();
    const entry = try func.newBlock();
    const n = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .local_get = 0 }, .dest = n, .type = .i32 });
    for (0..2 * depth + 1) |_| _ = try func.newBlock();
    const exit = 2 * depth + 1;
    try func.getBlock(entry).append(.{ .op = .{ .br = 1 }, .type = .void });
    for (1..depth) |h| try func.getBlock(@intCast(h)).append(.{ .op = .{ .br = @intCast(h + 1) }, .type = .void });

    const v = func.newVReg();
    try func.getBlock(depth).append(if (call)
        .{ .op = .{ .call = .{ .func_idx = 0, .args = try testing.allocator.dupe(ir.VReg, &.{n}) } }, .dest = v, .type = .i32 }
    else
        .{ .op = .{ .xor = .{ .lhs = n, .rhs = n } }, .dest = v, .type = .i32 });
    try func.getBlock(depth).append(.{ .op = .{ .br = depth + 1 }, .type = .void });
    for (0..depth) |i| {
        const latch: ir.BlockId = @intCast(depth + 1 + i);
        const header: ir.BlockId = @intCast(depth - i);
        const next: ir.BlockId = if (i + 1 == depth) exit else latch + 1;
        try func.getBlock(latch).append(.{ .op = .{ .br_if = .{ .cond = v, .then_block = header, .else_block = next } }, .type = .void });
    }
    try func.getBlock(exit).append(.{ .op = .{ .ret = v }, .type = .i32 });
    return func;
}

/// Offsets of the targets of backward `jcc rel32`s in `text`, outermost last.
fn loopStarts(text: []const u8, out: *std.ArrayList(usize)) !void {
    for (0..text.len -| 6) |at| {
        if (text[at] != 0x0f or text[at + 1] & 0xf0 != 0x80) continue;
        const target = @as(i64, @intCast(at + 6)) + std.mem.readInt(i32, text[at + 2 ..][0..4], .little);
        if (target >= 0 and target < at) try out.append(testing.allocator, @intCast(target));
    }
}

test "innermost loops without calls start on a fetch block in every function" {
    var module = ir.IrModule.init(testing.allocator);
    defer module.deinit();
    for ([_]bool{ false, true, false }) |call| _ = try module.addFunction(try testLoops(2, call));
    const result = try compile.compileModule(&module, testing.allocator);
    defer testing.allocator.free(result.code);
    defer testing.allocator.free(result.offsets);

    for (result.offsets, [_]bool{ true, false, true }, 0..) |start, aligned, i| {
        try testing.expectEqual(0, start % block_size);
        const end = if (i + 1 < result.offsets.len) result.offsets[i + 1] else result.code.len;
        var loops: std.ArrayList(usize) = .empty;
        defer loops.deinit(testing.allocator);
        try loopStarts(result.code[start..end], &loops);
        try testing.expectEqual(2, loops.items.len);
        try testing.expectEqual(aligned, loops.items[0] % block_size == 0);
        try testing.expect(loops.items[1] % block_size != 0);
    }
}
