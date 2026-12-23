//! Active segments of compiled modules. The elements of an instance are written before its data, each
//! kind in the order of the module. What precedes a segment that is out of bounds stays written.

const std = @import("std");
const types = @import("../common/types.zig");
const link_values = @import("../common/link_values.zig");
const loader = @import("loader.zig");

const ElementError = error{ElemSegmentOutOfBounds};
const DataError = error{DataSegmentOutOfBounds};

/// The first element of a table that a segment writes. The caller holds the lock of the table.
pub fn elementStart(seg: loader.AotElemSegment, table: *const types.TableInstance, globals: []const *types.GlobalInstance) ElementError!usize {
    return start(seg.offset, globals, seg.func_indices.len, table.elements.len) orelse error.ElemSegmentOutOfBounds;
}

fn dataDestination(seg: loader.AotDataSegment, memories: []const *types.MemoryInstance, globals: []const *types.GlobalInstance) DataError![]u8 {
    if (seg.memory_idx >= memories.len) return error.DataSegmentOutOfBounds;
    const mem = memories[seg.memory_idx];
    const first = start(seg.offset, globals, seg.data.len, mem.byteLen()) orelse return error.DataSegmentOutOfBounds;
    return mem.data[first..][0..seg.data.len];
}

fn start(offset: link_values.SegmentOffset, globals: []const *types.GlobalInstance, len: usize, size: usize) ?usize {
    const first = offset.resolve(globals) orelse return null;
    return if (len <= size and first <= size - len) @intCast(first) else null;
}

/// Only a damaged file refers to functions that do not exist.
pub fn checkFunctions(module: *const loader.AotModule) error{InvalidElementFunction}!void {
    const count = module.import_function_count + module.func_count;
    for (module.tables) |table| {
        if (table.init_expr) |initial| if (initial.ref_func >= count) return error.InvalidElementFunction;
    }
    for (module.elem_segments) |seg| {
        for (seg.func_indices) |index| {
            if (index != std.math.maxInt(u32) and index >= count) return error.InvalidElementFunction;
        }
    }
}

/// For embedders that want to know before anything is written. Fails like writing would.
pub fn validate(
    module: *const loader.AotModule,
    tables: []const *types.TableInstance,
    memories: []const *types.MemoryInstance,
    globals: []const *types.GlobalInstance,
) (error{InvalidElementFunction} || ElementError || DataError)!void {
    try checkFunctions(module);
    for (module.elem_segments) |seg| {
        if (seg.offset == .passive) continue;
        if (seg.table_idx >= tables.len) return error.ElemSegmentOutOfBounds;
        const table = tables[seg.table_idx];
        table.lock();
        defer table.unlock();
        _ = try elementStart(seg, table, globals);
    }
    for (module.data_segments) |seg| {
        if (seg.offset != .passive) _ = try dataDestination(seg, memories, globals);
    }
}

pub fn writeData(module: *const loader.AotModule, memories: []const *types.MemoryInstance, globals: []const *types.GlobalInstance) DataError!void {
    for (module.data_segments) |seg| {
        if (seg.offset != .passive) @memcpy(try dataDestination(seg, memories, globals), seg.data);
    }
}
