const std = @import("std");
const types = @import("../common/types.zig");
const loader = @import("loader.zig");

const Error = error{DataSegmentOutOfBounds};

fn destination(seg: loader.AotDataSegment, memories: []const *types.MemoryInstance, globals: []const *types.GlobalInstance) Error![]u8 {
    if (seg.memory_idx >= memories.len) return error.DataSegmentOutOfBounds;
    const mem = memories[seg.memory_idx];
    const start: usize = seg.offset.resolve(globals) orelse return error.DataSegmentOutOfBounds;
    const end = std.math.add(usize, start, seg.data.len) catch return error.DataSegmentOutOfBounds;
    if (end > mem.byteLen()) return error.DataSegmentOutOfBounds;
    return mem.data[start..end];
}

pub fn validate(module: *const loader.AotModule, memories: []const *types.MemoryInstance, globals: []const *types.GlobalInstance) Error!void {
    for (module.data_segments) |seg| {
        if (seg.offset == .passive) continue;
        _ = try destination(seg, memories, globals);
    }
}

pub fn apply(module: *const loader.AotModule, memories: []*types.MemoryInstance, globals: []const *types.GlobalInstance) Error!void {
    for (module.data_segments) |seg| {
        if (seg.offset == .passive) continue;
        @memcpy(try destination(seg, memories, globals), seg.data);
    }
}
