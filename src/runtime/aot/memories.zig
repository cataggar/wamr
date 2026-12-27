//! Memories as compiled code sees them.
//!
//! Memory 0 has its base, size and page count in fixed `VmCtx` fields, and its
//! base stays in a register. Code that reaches another memory reads them from
//! that memory's `MemoryInfo` instead. Growth refreshes every index of every
//! instance that names the grown memory, because two imports can name one
//! memory and several instances can share it.

const std = @import("std");
const types = @import("../common/types.zig");
const runtime = @import("runtime.zig");

const AotInstance = runtime.AotInstance;
const VmCtx = runtime.VmCtx;

/// What compiled code reads about a memory other than the first one.
pub const MemoryInfo = extern struct {
    base: usize = 0,
    /// Visible bytes, published after growth.
    byte_len: usize = 0,
    pages: u32 = 0,
    _pad: u32 = 0,

    comptime {
        if (@sizeOf(usize) == 8) std.debug.assert(@sizeOf(MemoryInfo) == 24 and
            @offsetOf(MemoryInfo, "byte_len") == 8 and @offsetOf(MemoryInfo, "pages") == 16);
    }
};

/// Code compiled for a host with guard pages reaches memory 0 without bounds
/// checks, unless the module has a memory64 or shared memory. Refuse a memory 0
/// without them, which a failed address-space reservation leaves: such code
/// would read and write what lies behind it.
pub fn requireGuardPages(memories: []const *types.MemoryInstance) error{OutOfMemory}!void {
    if (!types.MemoryInstance.guard_pages_supported or memories.len == 0) return;
    for (memories) |mem| if (mem.memory_type.is_memory64 or mem.memory_type.is_shared) return;
    if (!memories[0].has_guard_pages) return error.OutOfMemory;
}

fn refreshInfo(info: *MemoryInfo, mem: *types.MemoryInstance) void {
    info.base = @intFromPtr(mem.data.ptr);
    @atomicStore(usize, &info.byte_len, mem.byteLen(), .release);
    @atomicStore(u32, &info.pages, mem.pageCount(), .release);
}

/// Fill the descriptors of `inst` and point its `VmCtx` at them.
pub fn refreshInfos(inst: *AotInstance) void {
    for (inst.memories_info, inst.memories) |*info, mem| refreshInfo(info, mem);
    inst.vmctx.memories_info_ptr = if (inst.memories_info.len > 0) @intFromPtr(inst.memories_info.ptr) else 0;
}

fn trapOutOfBounds(vmctx: *VmCtx) noreturn {
    const trap_fn: *const fn (*VmCtx) callconv(.c) noreturn = @ptrFromInt(vmctx.trap_oob_fn);
    trap_fn(vmctx);
}

fn memory(vmctx: *VmCtx, memory_idx: u32) *types.MemoryInstance {
    if (vmctx.instance_ptr == 0) trapOutOfBounds(vmctx);
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    if (memory_idx >= inst.memories.len) trapOutOfBounds(vmctx);
    return inst.memories[memory_idx];
}

/// Host helper invoked from AOT-compiled `memory.grow` sites.
/// Grows `inst.memories[0]` by `delta_pages`, reallocating or
/// committing the host buffer if needed (see `MemoryInstance.grow`),
/// updates `vmctx` mirror fields (memory_base/size/pages) so
/// subsequent loads/stores see the new buffer, and returns the previous
/// page count. Returns -1 on failure (OOM or exceeds max).
pub fn growHelper(vmctx: *VmCtx, delta_pages: i32) callconv(.c) i32 {
    return growIndexedHelper(vmctx, 0, @bitCast(delta_pages));
}

pub fn growIndexedHelper(vmctx: *VmCtx, memory_idx: u32, delta_pages: u32) callconv(.c) i32 {
    if (vmctx.instance_ptr == 0) return -1;
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    if (memory_idx >= inst.memories.len) return -1;
    const mem = inst.memories[memory_idx];
    // Route through `MemoryInstance.grow` so reserved (mmap-backed)
    // memories take the `mprotect`/commit path and legacy ones take
    // the `allocator.realloc` path. (#752: the legacy path may move
    // `data.ptr`; the reserved path keeps it pinned, preserving
    // external aliases held outside the vmctx-subscriber mechanism.)
    const old_pages = mem.grow(delta_pages, inst.allocator) catch return -1;
    // `grow` refreshed every subscribed instance; `vmctx` may be a copy that is not subscribed.
    if (vmctx != &inst.vmctx and inst.memories[0] == mem) runtime.refreshVmCtxMemory(vmctx, mem);

    if (comptime runtime.windows_trap_supported) {
        // Subscriber vmctxs may be inactive or on another thread, so only
        // the active grow caller updates its own VEH diagnostics frame.
        if (runtime.activeAotCallState()) |state| {
            state.trap_decode.mem_base = vmctx.memory_base;
            state.trap_decode.mem_size = vmctx.memory_size;
        }
    }
    return @intCast(old_pages);
}

/// The `grow_observer` of every memory an instance subscribes to: after `mem`
/// grew, refresh every index of every subscribed instance that names it. Two
/// indices may name one memory, so memory 0 may be among them.
pub fn refreshSubscribers(mem: *types.MemoryInstance) void {
    mem.subscriber_mutex.lock();
    defer mem.subscriber_mutex.unlock();
    for (mem.vmctx_subscribers.items) |subscriber| refreshSubscriber(@ptrCast(@alignCast(subscriber)), mem);
}

/// Call after subscribing `vmctx` to `mem`: another thread may have grown `mem`
/// since `vmctx` got its size.
pub fn refreshNewSubscriber(vmctx: *VmCtx, mem: *types.MemoryInstance) void {
    mem.subscriber_mutex.lock();
    defer mem.subscriber_mutex.unlock();
    refreshSubscriber(vmctx, mem);
}

fn refreshSubscriber(vmctx: *VmCtx, mem: *types.MemoryInstance) void {
    if (vmctx.instance_ptr == 0) return;
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    for (inst.memories, 0..) |candidate, memory_idx| {
        if (candidate != mem) continue;
        if (memory_idx < inst.memories_info.len) refreshInfo(&inst.memories_info[memory_idx], mem);
        if (memory_idx == 0) runtime.refreshVmCtxMemory(vmctx, mem);
    }
}

/// Host helper invoked from AOT-compiled `memory.fill` sites.
/// wasm: `memory.fill(dst, val, len)` → writes `val & 0xFF` to `len`
/// bytes starting at `dst`. Traps (via `vmctx.trap_oob_fn`) if
/// `dst + len > memory_size`. `len == 0` is a no-op even at the
/// boundary, matching the wasm spec's pure-inequality check.
pub fn fillHelper(vmctx: *VmCtx, dst: u32, val: u32, len: u32) callconv(.c) void {
    const end: u64 = @as(u64, dst) + @as(u64, len);
    if (end > vmctx.memory_size) trapOutOfBounds(vmctx);
    if (len == 0) return;
    const base: [*]u8 = @ptrFromInt(vmctx.memory_base);
    const b: u8 = @truncate(val);
    @memset(base[dst..@intCast(end)], b);
}

/// `memory.fill` of memory `packed_memory_value & 0xffffffff` with the byte
/// in the upper half; `packed_dst_len` holds `dst | len << 32`.
pub fn fillIndexedHelper(vmctx: *VmCtx, packed_memory_value: u64, packed_dst_len: u64) callconv(.c) void {
    const mem = memory(vmctx, @truncate(packed_memory_value));
    const val: u8 = @truncate(packed_memory_value >> 32);
    const dst: u32 = @truncate(packed_dst_len);
    const len: u32 = @truncate(packed_dst_len >> 32);
    const end = @as(u64, dst) + len;
    if (end > mem.byteLen()) trapOutOfBounds(vmctx);
    if (len == 0) return;
    @memset(mem.data[dst..@intCast(end)], val);
}

/// Host helper invoked from AOT-compiled `memory.copy` sites.
/// wasm: `memory.copy(dst, src, len)` — bounds-checks both ranges
/// then performs a memmove-style copy (correct for overlapping
/// regions).
pub fn copyHelper(vmctx: *VmCtx, dst: u32, src: u32, len: u32) callconv(.c) void {
    const d_end: u64 = @as(u64, dst) + @as(u64, len);
    const s_end: u64 = @as(u64, src) + @as(u64, len);
    if (d_end > vmctx.memory_size or s_end > vmctx.memory_size) trapOutOfBounds(vmctx);
    if (len == 0 or dst == src) return;
    const base: [*]u8 = @ptrFromInt(vmctx.memory_base);
    const d_slice = base[dst..@intCast(d_end)];
    const s_slice = base[src..@intCast(s_end)];
    @memmove(d_slice, s_slice);
}

/// `memory.copy` between the memories `packed_memory_indices` names, the
/// destination in the lower half; `packed_dst_src` holds `dst | src << 32`.
pub fn copyIndexedHelper(
    vmctx: *VmCtx,
    packed_memory_indices: u64,
    packed_dst_src: u64,
    len: u32,
) callconv(.c) void {
    const dst_mem = memory(vmctx, @truncate(packed_memory_indices));
    const src_mem = memory(vmctx, @truncate(packed_memory_indices >> 32));
    const dst: u32 = @truncate(packed_dst_src);
    const src: u32 = @truncate(packed_dst_src >> 32);
    const dst_end = @as(u64, dst) + len;
    const src_end = @as(u64, src) + len;
    if (dst_end > dst_mem.byteLen() or src_end > src_mem.byteLen()) trapOutOfBounds(vmctx);
    if (len == 0) return;
    const dst_slice = dst_mem.data[dst..@intCast(dst_end)];
    const src_slice = src_mem.data[src..@intCast(src_end)];
    // Two indices can name one memory.
    if (dst_mem == src_mem)
        @memmove(dst_slice, src_slice)
    else
        @memcpy(dst_slice, src_slice);
}

test "a memory 0 without guard pages is refused where code relies on them" {
    if (!types.MemoryInstance.guard_pages_supported) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const guarded = types.MemoryInstance.createReserved(.{ .limits = .{ .min = 1, .max = 1 } }, 1, 1, allocator) orelse
        return error.SkipZigTest;
    defer guarded.release(allocator);
    var plain: types.MemoryInstance = .{ .memory_type = .{ .limits = .{ .min = 0, .max = 0 } }, .data = &.{}, .current_pages = 0, .max_pages = 0 };
    var wide: types.MemoryInstance = .{ .memory_type = .{ .limits = .{ .min = 0, .max = 0 }, .is_memory64 = true }, .data = &.{}, .current_pages = 0, .max_pages = 0 };

    try requireGuardPages(&.{});
    try requireGuardPages(&.{ guarded, &plain });
    try std.testing.expectError(error.OutOfMemory, requireGuardPages(&.{ &plain, guarded }));
    // Code of a module with a memory64 checks every access.
    try requireGuardPages(&.{ &plain, &wide });
}
