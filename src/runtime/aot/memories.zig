//! Host helpers of the memory instructions of compiled code.

const runtime = @import("runtime.zig");

const AotInstance = runtime.AotInstance;
const VmCtx = runtime.VmCtx;

fn trapOutOfBounds(vmctx: *VmCtx) noreturn {
    const trap_fn: *const fn (*VmCtx) callconv(.c) noreturn = @ptrFromInt(vmctx.trap_oob_fn);
    trap_fn(vmctx);
}

/// Host helper invoked from AOT-compiled `memory.grow` sites.
/// Grows `inst.memories[0]` by `delta_pages`, reallocating or
/// committing the host buffer if needed (see `MemoryInstance.grow`),
/// updates `vmctx` mirror fields (memory_base/size/pages) so
/// subsequent loads/stores see the new buffer, and returns the previous
/// page count. Returns -1 on failure (OOM or exceeds max).
pub fn growHelper(vmctx: *VmCtx, delta_pages: i32) callconv(.c) i32 {
    if (vmctx.instance_ptr == 0) return -1;
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    if (inst.memories.len == 0) return -1;
    const mem = inst.memories[0];
    if (delta_pages < 0) return -1;
    const delta: u32 = @intCast(delta_pages);
    const old_data_ptr = mem.data.ptr;
    // Route through `MemoryInstance.grow` so reserved (mmap-backed)
    // memories take the `mprotect`/commit path and legacy ones take
    // the `allocator.realloc` path. (#752: the legacy path may move
    // `data.ptr`; the reserved path keeps it pinned, preserving
    // external aliases held outside the vmctx-subscriber mechanism.)
    const old_pages = mem.grow(delta, inst.allocator) catch return -1;
    const new_pages = mem.pageCount();
    runtime.refreshVmCtxMemory(vmctx, mem);

    if (mem.data.ptr != old_data_ptr or new_pages != old_pages) {
        mem.subscriber_mutex.lock();
        defer mem.subscriber_mutex.unlock();
        for (mem.vmctx_subscribers.items) |subscriber_opaque| {
            const subscriber: *VmCtx = @ptrCast(@alignCast(subscriber_opaque));
            if (subscriber == vmctx) continue;
            runtime.refreshVmCtxMemory(subscriber, mem);
        }
    }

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
