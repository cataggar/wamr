//! The value of a global, which several instances and the host can use.

const std = @import("std");
const types = @import("types.zig");
const stable_resource = @import("../../shared/stable_resource.zig");
const type_digest = @import("type_digest.zig");

/// Runtime global instance
pub const GlobalInstance = struct {
    global_type: types.GlobalType,
    value: types.Value,
    owned: bool = true,
    ref_count: stable_resource.ConditionalLifetimeRefCount =
        stable_resource.ConditionalLifetimeRefCount.init(1),
    /// For funcref globals: the module instance that owns the referenced function
    source_module: ?*types.ModuleInstance = null,
    /// For compiled funcref globals: the AOT instance that owns the reference.
    source_aot: ?*anyopaque = null,
    /// The reference in a mutable global that compiled code uses.
    native: NativeReference = .{},
    /// What the value refers to, see `type_digest.ofReference`.
    reference: type_digest.Digest = type_digest.none,
    /// The types that `reference` is declared below. The global owns the list.
    supertypes: []const type_digest.Digest = &.{},
    /// The memory that this is a part of, or null if it was allocated alone.
    storage: ?*GlobalStorage = null,

    pub const NativeReference = struct {
        /// The form that compiled code has: the address of a function, or a number plus one.
        bits: u64 = 0,
        /// The reference in `value` that `bits` belongs to.
        number: ?u32 = null,
        /// AOT owner of a function reference.
        owner: ?*anyopaque = null,
        valid: bool = false,
    };

    pub fn retain(self: *GlobalInstance) void {
        self.ref_count.retain();
    }

    pub fn release(self: *GlobalInstance, allocator: std.mem.Allocator) void {
        if (!self.ref_count.release()) return;
        allocator.free(self.supertypes);
        if (self.storage) |storage| storage.release(allocator) else allocator.destroy(self);
    }

    pub fn referenceCount(self: *const GlobalInstance) usize {
        return self.ref_count.count();
    }
};

/// Two imports can be the same global. The first index that has the global with index `i`,
/// or null if no index before `i` has it.
pub fn earlierImport(globals: []const *GlobalInstance, imported: usize, i: usize) ?usize {
    if (i >= imported) return null;
    return std.mem.indexOfScalar(*GlobalInstance, globals[0..i], globals[i]);
}

/// The globals of an instance with compiled code. It can live longer than the instance,
/// because the `GlobalInstance` of an exported number is a part of it.
pub const GlobalStorage = struct {
    words: []u128,
    ref_count: stable_resource.ConditionalLifetimeRefCount = stable_resource.ConditionalLifetimeRefCount.init(1),

    pub fn create(allocator: std.mem.Allocator, bytes: usize) error{OutOfMemory}!*GlobalStorage {
        const self = try allocator.create(GlobalStorage);
        errdefer allocator.destroy(self);
        self.* = .{ .words = try allocator.alloc(u128, std.math.divCeil(usize, bytes, 16) catch unreachable) };
        @memset(self.words, 0);
        return self;
    }

    pub fn retain(self: *GlobalStorage) void {
        self.ref_count.retain();
    }

    pub fn release(self: *GlobalStorage, allocator: std.mem.Allocator) void {
        if (!self.ref_count.release()) return;
        allocator.free(self.words);
        allocator.destroy(self);
    }
};
