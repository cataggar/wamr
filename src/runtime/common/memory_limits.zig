const types = @import("types.zig");

/// The most pages a memory can have. A memory64 stops one page short of 4 GiB:
/// compiled code uses the last addresses below for all that lie beyond, see
/// `frontend_index.zig`.
pub fn maxPages(memory: types.MemoryType) u32 {
    return types.MemoryInstance.max_addressable_pages - @intFromBool(memory.is_memory64);
}

/// The maximum to reserve for a shared memory, or null if its limits are invalid.
/// A larger declared maximum of a memory64 is valid, growing stops earlier.
pub fn maxSharedPages(memory: types.MemoryType) ?u32 {
    const declared = memory.limits.max orelse return null;
    if (memory.limits.min > declared) return null;
    const cap = maxPages(memory);
    if (declared > cap and !memory.is_memory64) return null;
    return if (memory.limits.min > cap) null else @intCast(@min(declared, cap));
}
