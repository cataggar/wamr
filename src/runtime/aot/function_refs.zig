const std = @import("std");
const config = @import("../../config.zig");
const context_thunks = @import("context_thunks.zig");
const loader = @import("loader.zig");
const types = @import("../common/types.zig");

/// Native pointer-to-signature entry, sorted by `ptr`.
pub const PtrSigEntry = extern struct {
    ptr: u64 = 0,
    sig_id: u32 = 0,
    func_idx: u32 = 0,
};

pub fn escapingLocalFunctions(
    module: *const loader.AotModule,
    allocator: std.mem.Allocator,
) error{OutOfMemory}![]u32 {
    if (module.func_count == 0) return &.{};
    var marked = try std.DynamicBitSetUnmanaged.initEmpty(allocator, module.func_count);
    defer marked.deinit(allocator);
    const imports = module.import_function_count;
    const Mark = struct {
        fn one(bits: *std.DynamicBitSetUnmanaged, import_count: u32, func_idx: u32) void {
            const local_idx = std.math.sub(u32, func_idx, import_count) catch return;
            if (local_idx < bits.bit_length) bits.set(local_idx);
        }
    };
    for (module.exports) |exp| {
        if (exp.kind == .function) Mark.one(&marked, imports, exp.index);
    }
    for (module.elem_segments) |segment| {
        for (segment.func_indices) |func_idx| {
            if (func_idx != std.math.maxInt(u32)) Mark.one(&marked, imports, func_idx);
        }
    }
    for (module.funcref_targets) |func_idx| Mark.one(&marked, imports, func_idx);
    for (module.tables) |table| {
        if (table.init_expr) |initial| Mark.one(&marked, imports, initial.ref_func);
    }
    for (module.global_inits) |global| {
        const val_type: types.ValType = @fromBackingInt(global.val_type);
        if (val_type.isFuncRef() and global.init_i64 > 0)
            Mark.one(&marked, imports, @intCast(global.init_i64 - 1));
    }
    const result = try allocator.alloc(u32, marked.count());
    var out: usize = 0;
    var iterator = marked.iterator(.{});
    while (iterator.next()) |local_idx| {
        result[out] = imports + @as(u32, @intCast(local_idx));
        out += 1;
    }
    return result;
}

pub fn escapes(module: *const loader.AotModule, func_idx: u32) bool {
    for (module.exports) |exp| {
        if (exp.kind == .function and exp.index == func_idx) return true;
    }
    for (module.elem_segments) |segment| {
        if (std.mem.indexOfScalar(u32, segment.func_indices, func_idx) != null)
            return true;
    }
    if (std.mem.indexOfScalar(u32, module.funcref_targets, func_idx) != null)
        return true;
    for (module.tables) |table| {
        if (table.init_expr) |initial| if (initial.ref_func == func_idx) return true;
    }
    for (module.global_inits) |global| {
        const val_type: types.ValType = @fromBackingInt(global.val_type);
        if (val_type.isFuncRef() and global.init_i64 == @as(i64, func_idx) + 1)
            return true;
    }
    return false;
}

pub fn buildPtrToSig(inst: anytype) error{OutOfMemory}!void {
    if (inst.func_sig_ids.len == 0) return;
    var n_entries: usize = 0;
    for (inst.funcptrs) |ptr| n_entries += @intFromBool(ptr != 0);
    for (inst.funcref_ptrs, 0..) |ptr, i| {
        if (ptr != 0 and (i >= inst.funcptrs.len or ptr != inst.funcptrs[i]))
            n_entries += 1;
    }
    if (n_entries == 0) return;

    const entries = inst.allocator.alloc(PtrSigEntry, n_entries) catch
        return error.OutOfMemory;
    var out: usize = 0;
    for (inst.funcptrs, 0..) |ptr, func_idx| {
        if (ptr == 0) continue;
        entries[out] = .{
            .ptr = ptr,
            .sig_id = if (func_idx < inst.func_sig_ids.len) inst.func_sig_ids[func_idx] else 0,
            .func_idx = @intCast(func_idx),
        };
        out += 1;
    }
    for (inst.funcref_ptrs, 0..) |ptr, func_idx| {
        if (ptr == 0 or (func_idx < inst.funcptrs.len and ptr == inst.funcptrs[func_idx]))
            continue;
        entries[out] = .{
            .ptr = ptr,
            .sig_id = if (func_idx < inst.func_sig_ids.len) inst.func_sig_ids[func_idx] else 0,
            .func_idx = @intCast(func_idx),
        };
        out += 1;
    }
    std.mem.sort(PtrSigEntry, entries, {}, struct {
        fn lessThan(_: void, a: PtrSigEntry, b: PtrSigEntry) bool {
            return a.ptr < b.ptr;
        }
    }.lessThan);
    inst.ptr_to_sig = entries;
}

pub fn ensureContextThunks(
    inst: anytype,
    comptime build_ptr_to_sig: anytype,
    comptime publish_globals: anytype,
    comptime refresh_vmctx: anytype,
) !void {
    inst.context_thunk_mutex.lock();
    defer inst.context_thunk_mutex.unlock();
    if (inst.context_thunk_pool != null) return;

    const indices = try escapingLocalFunctions(inst.module, inst.allocator);
    defer if (indices.len > 0) inst.allocator.free(indices);
    if (indices.len == 0) return;

    const refs = try inst.allocator.dupe(usize, inst.funcref_ptrs);
    errdefer inst.allocator.free(refs);
    var pool = try context_thunks.Pool.init(
        inst.allocator,
        @ptrCast(inst),
        @ptrCast(&inst.vmctx),
        indices,
        inst.funcptrs,
    );
    errdefer pool.deinit();
    for (indices, 0..) |func_idx, i| refs[func_idx] = pool.address(i);
    const old_refs = inst.funcref_ptrs;
    const old_owns_refs = inst.owns_funcref_ptrs;
    const old_ptr_to_sig = inst.ptr_to_sig;
    inst.funcref_ptrs = refs;
    inst.owns_funcref_ptrs = true;
    inst.context_thunk_pool = pool;
    inst.ptr_to_sig = &.{};
    build_ptr_to_sig(inst) catch |err| {
        inst.ptr_to_sig = old_ptr_to_sig;
        inst.context_thunk_pool = null;
        inst.funcref_ptrs = old_refs;
        inst.owns_funcref_ptrs = old_owns_refs;
        return err;
    };
    if (old_owns_refs) inst.allocator.free(old_refs);
    if (old_ptr_to_sig.len > 0) inst.allocator.free(old_ptr_to_sig);
    publish_globals(inst);
    refresh_vmctx(inst);
}

pub fn needsContextThunks(inst: anytype) bool {
    for (inst.tables) |table| {
        if (table.hasOtherVmCtx(&inst.vmctx) and !table.hasThreadStableAotBacking())
            return true;
    }
    for (inst.globals) |global| {
        if (global.global_type.val_type.isFuncRef() and global.referenceCount() > 1)
            return true;
    }
    return false;
}

pub const Resolved = struct {
    owner: *anyopaque,
    func_idx: u32,
};

pub fn Owned(comptime Instance: type) type {
    return struct { inst: *Instance, func_idx: u32 };
}

pub fn resolve(inst: anytype, ptr: u64) ?Resolved {
    if (findIndex(inst, ptr)) |func_idx| {
        return .{ .owner = @ptrCast(@constCast(inst)), .func_idx = func_idx };
    }
    const resolved = context_thunks.resolve(@intCast(ptr)) orelse return null;
    return .{ .owner = resolved.owner, .func_idx = resolved.func_idx };
}

pub fn findIndex(inst: anytype, ptr: u64) ?u32 {
    if (ptr == 0) return null;
    for (inst.funcref_ptrs, 0..) |func_ptr, i| {
        if (func_ptr == ptr) return @intCast(i);
    }
    for (inst.funcptrs, 0..) |*func_ptr, i| {
        if (@atomicLoad(usize, func_ptr, .acquire) == ptr) return @intCast(i);
    }
    if (comptime !config.unikraft_jit) {
        if (inst.tiering.findLocalByAddr(@intCast(ptr))) |local_idx| {
            return inst.module.import_function_count + local_idx;
        }
    }
    return null;
}

pub fn callableAddress(inst: anytype, func_idx: u32) ?[*]const u8 {
    if (func_idx < inst.funcptrs.len and inst.funcptrs[func_idx] != 0)
        return @ptrFromInt(inst.funcptrs[func_idx]);
    if (func_idx < inst.module.import_function_count) return null;
    const local_idx = func_idx - inst.module.import_function_count;
    if (local_idx >= inst.module.func_count) return null;
    const offset = inst.module.func_offsets[local_idx];
    if (inst.code_base) |base| {
        if (offset >= inst.code_size) return null;
        return base + offset;
    }
    const text = inst.module.text_section orelse return null;
    if (offset >= text.len) return null;
    return text.ptr + offset;
}

pub fn overrideImported(
    inst: anytype,
    overrides: []const ?usize,
    comptime build_ptr_to_sig: anytype,
    comptime normalize_table: anytype,
    comptime refresh_vmctx: anytype,
) !void {
    if (overrides.len == 0) return;
    if (overrides.len != inst.module.import_function_count or
        overrides.len > inst.funcref_ptrs.len)
        return error.InvalidElementFunction;
    var changes: usize = 0;
    for (overrides, 0..) |maybe, i| if (maybe) |address| {
        changes += @intFromBool(address != inst.funcref_ptrs[i]);
    };
    if (changes == 0) return;
    if (!inst.owns_funcref_ptrs) {
        inst.funcref_ptrs = try inst.allocator.dupe(usize, inst.funcptrs);
        inst.owns_funcref_ptrs = true;
    }
    for (overrides, 0..) |maybe, i| {
        if (maybe) |address| inst.funcref_ptrs[i] = address;
    }
    if (inst.ptr_to_sig.len > 0) {
        inst.allocator.free(inst.ptr_to_sig);
        inst.ptr_to_sig = &.{};
    }
    try build_ptr_to_sig(inst);
    for (inst.tables) |table| {
        table.lock();
        normalize_table(inst, table) catch |err| {
            table.unlock();
            return err;
        };
        table.unlock();
    }
    refresh_vmctx(inst);
}
