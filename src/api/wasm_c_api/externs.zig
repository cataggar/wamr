//! Runtime extern objects for `wasm.h`:
//! `wasm_global_t`, `wasm_table_t`, `wasm_memory_t`, polymorphic `wasm_extern_t`
//! casts/queries, and `wasm_val_t` <-> runtime `Value` conversion helpers.

const std = @import("std");
const config = @import("../../config.zig");
const core_types = @import("../../runtime/common/types.zig");
const sig_registry = @import("../../runtime/common/sig_registry.zig");
const aot_runtime = @import("../../runtime/aot/runtime.zig");
const c = @import("c_types.zig");
const refs = @import("refs.zig");
const ty = @import("types.zig");
const engine = @import("engine.zig");
const func_mod = @import("func.zig");
const instance_mod = @import("instance.zig");

const alloc = c.allocator;

/// Static-lifetime dummy ValType buffer used only to convey parameter/result
/// counts to `TrampolinePool.allocDirectCallbackSlot` (`directDispatcher` reads
/// exact types from `FuncObj.func_type`).
const static_dummy_valtypes: [16]core_types.ValType = @splat(.i32);

/// Validate that `fn_obj` matches concrete typed funcref index `tidx` on
/// `owner_inst` (when `tidx != 0xFFFFFFFF`).
pub fn checkTypedFuncRefMatch(
    owner_inst: ?*const instance_mod.InstanceObj,
    tidx: u32,
    fn_obj: *const func_mod.FuncObj,
) bool {
    if (tidx == 0xFFFF_FFFF) return true;
    const inst = owner_inst orelse return false;
    if (comptime config.interp) {
        if (inst.interp_inst) |ii| {
            if (tidx >= ii.module.types.len) return false;
            const expected = ii.module.types[tidx];
            return fn_obj.func_type.funcMatches(expected.params, expected.results);
        }
    }
    if (comptime config.aot) {
        if (inst.aot_inst) |ai| {
            if (tidx >= ai.module.func_types.len) return false;
            const expected = ai.module.func_types[tidx];
            return fn_obj.func_type.funcMatches(expected.params, expected.results);
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Value conversion helpers shared across externs.zig and func.zig
// ---------------------------------------------------------------------------

/// Convert a C `wasm_val_t` into a core runtime `Value`. When `target_inst` is
/// non-null, non-null `funcref` values are verified to belong to `target_inst`
/// so a foreign instance's raw `func_idx` is never remapped into the wrong
/// module/VmCtx.
pub fn wasmValToCore(
    store: *engine.StoreObj,
    val: c.WasmVal,
    expected: core_types.ValType,
    target_inst: ?*const instance_mod.InstanceObj,
) ?core_types.Value {
    const kind = val.kindEnum() orelse return null;
    return switch (expected) {
        .i32 => if (kind == .i32) .{ .i32 = val.of.i32 } else null,
        .i64 => if (kind == .i64) .{ .i64 = val.of.i64 } else null,
        .f32 => if (kind == .f32) .{ .f32 = val.of.f32 } else null,
        .f64 => if (kind == .f64) .{ .f64 = val.of.f64 } else null,
        .externref, .nonexternref => blk: {
            if (kind != .externref) break :blk null;
            const handle = store.internExternRef(val.of.ref) catch break :blk null;
            if (expected == .nonexternref and handle == null) break :blk null;
            break :blk if (expected == .externref) .{ .externref = handle } else .{ .nonexternref = handle };
        },
        .funcref, .nonfuncref => blk: {
            if (kind != .funcref) break :blk null;
            if (val.of.ref == null) {
                if (expected == .nonfuncref) break :blk null;
                break :blk .{ .funcref = null };
            }
            const f = func_mod.FuncObj.fromRef(val.of.ref) orelse break :blk null;
            if (target_inst) |tinst| {
                const owner = f.ownerInstance() orelse break :blk null;
                if (owner != tinst) break :blk null;
            }
            const fidx: ?u32 = f.moduleFuncIndex();
            if (expected == .nonfuncref and fidx == null) break :blk null;
            break :blk if (expected == .funcref) .{ .funcref = fidx } else .{ .nonfuncref = fidx };
        },
        else => null,
    };
}

pub fn coreValToWasm(
    store: *engine.StoreObj,
    val: core_types.Value,
    source_module: ?*core_types.ModuleInstance,
) ?c.WasmVal {
    return switch (val) {
        .i32 => |v| .{ .kind = @backingInt(c.WasmValKind.i32), .of = .{ .i32 = v } },
        .i64 => |v| .{ .kind = @backingInt(c.WasmValKind.i64), .of = .{ .i64 = v } },
        .f32 => |v| .{ .kind = @backingInt(c.WasmValKind.f32), .of = .{ .f32 = v } },
        .f64 => |v| .{ .kind = @backingInt(c.WasmValKind.f64), .of = .{ .f64 = v } },
        .externref, .nonexternref => |h| .{
            .kind = @backingInt(c.WasmValKind.externref),
            .of = .{ .ref = store.lookupExternRefCopy(h) },
        },
        .funcref, .nonfuncref => |maybe_idx| blk: {
            if (maybe_idx) |fidx| {
                const source = source_module orelse break :blk null;
                const inst = store.findInterpInstance(source) orelse break :blk null;
                const fn_obj = inst.createExportedFunc(fidx) orelse break :blk null;
                break :blk .{
                    .kind = @backingInt(c.WasmValKind.funcref),
                    .of = .{ .ref = @ptrCast(fn_obj) },
                };
            }
            break :blk .{ .kind = @backingInt(c.WasmValKind.funcref), .of = .{ .ref = null } };
        },
        else => .{ .kind = @backingInt(c.WasmValKind.externref), .of = .{ .ref = null } },
    };
}

/// Encode a C `wasm_val_t` to the raw 64-bit AOT ABI representation.
/// Matches `runtime.zig:valueToRawBits` (`externref` uses `+1` tagging so
/// non-null handles are distinct from `0 = null`). Non-null `funcref` values
/// fail closed on AOT/JIT because `.cwasm` does not carry concrete typed-ref
/// signature metadata for `call_ref`.
pub fn wasmValToRawU64(
    store: *engine.StoreObj,
    val: c.WasmVal,
) ?u64 {
    const kind = val.kindEnum() orelse return null;
    return switch (kind) {
        .i32 => @as(u64, @as(u32, @bitCast(val.of.i32))),
        .i64 => @bitCast(val.of.i64),
        .f32 => @as(u64, @as(u32, @bitCast(val.of.f32))),
        .f64 => @bitCast(val.of.f64),
        .externref => blk: {
            const handle = store.internExternRef(val.of.ref) catch break :blk null;
            break :blk if (handle) |h| @as(u64, h) + 1 else 0;
        },
        .funcref => if (val.of.ref == null) 0 else null,
    };
}

/// Decode a raw 64-bit AOT ABI value into a C `wasm_val_t`.
/// Matches `runtime.zig:decodeScalarResult` (`externref` subtracts 1 from
/// non-zero raw values; `0` is `null`).
pub fn rawU64ToWasmVal(
    store: *engine.StoreObj,
    kind: c.WasmValKind,
    raw: u64,
    source_aot: ?*aot_runtime.AotInstance,
) ?c.WasmVal {
    return switch (kind) {
        .i32 => .{ .kind = @backingInt(c.WasmValKind.i32), .of = .{ .i32 = @bitCast(@as(u32, @truncate(raw))) } },
        .i64 => .{ .kind = @backingInt(c.WasmValKind.i64), .of = .{ .i64 = @bitCast(raw) } },
        .f32 => .{ .kind = @backingInt(c.WasmValKind.f32), .of = .{ .f32 = @bitCast(@as(u32, @truncate(raw))) } },
        .f64 => .{ .kind = @backingInt(c.WasmValKind.f64), .of = .{ .f64 = @bitCast(raw) } },
        .externref => .{
            .kind = @backingInt(c.WasmValKind.externref),
            .of = .{ .ref = if (raw <= 1) null else store.lookupExternRefCopy(@truncate(raw - 1)) },
        },
        .funcref => blk: {
            if (raw == 0) break :blk .{
                .kind = @backingInt(c.WasmValKind.funcref),
                .of = .{ .ref = null },
            };
            if (source_aot) |aot_inst| {
                if (aot_runtime.findFuncIndex(aot_inst, raw)) |fidx| {
                    const inst = store.findAotInstance(aot_inst) orelse break :blk null;
                    const fn_obj = inst.createExportedFunc(fidx) orelse break :blk null;
                    break :blk .{
                        .kind = @backingInt(c.WasmValKind.funcref),
                        .of = .{ .ref = @ptrCast(fn_obj) },
                    };
                }
            }
            const ref = store.findDirectStubFuncCopy(@intCast(raw)) orelse break :blk null;
            break :blk .{
                .kind = @backingInt(c.WasmValKind.funcref),
                .of = .{ .ref = ref },
            };
        },
    };
}

// ---------------------------------------------------------------------------
// GlobalObj
// ---------------------------------------------------------------------------

fn lockAotGlobals(inst: *aot_runtime.AotInstance) void {
    while (inst.globals_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn unlockAotGlobals(inst: *aot_runtime.AotInstance) void {
    inst.globals_lock.store(0, .release);
}

fn aotGlobalOffset(inst: *const aot_runtime.AotInstance, idx: usize) ?usize {
    if (idx < inst.global_offsets.len) return inst.global_offsets[idx];
    const off = idx * 8;
    if (off + 8 <= inst.global_storage_size) return off;
    return null;
}

/// Mirror `runtime.zig:globalValueFromI64`: decode AOT `funcref`/`nonfuncref`
/// native code pointers via `inst.funcptrs` lookup (NOT `raw - 1`).
fn decodeAotGlobalSlot(aot_inst: *const aot_runtime.AotInstance, vt: core_types.ValType, raw_i64: i64) core_types.Value {
    const raw_u64: u64 = @bitCast(raw_i64);
    return switch (vt) {
        .i32 => .{ .i32 = @bitCast(@as(u32, @truncate(raw_u64))) },
        .i64 => .{ .i64 = raw_i64 },
        .f32 => .{ .f32 = @bitCast(@as(u32, @truncate(raw_u64))) },
        .f64 => .{ .f64 = @bitCast(raw_u64) },
        .externref => .{ .externref = if (raw_u64 <= 1) null else @truncate(raw_u64 - 1) },
        .nonexternref => .{ .nonexternref = if (raw_u64 <= 1) null else @truncate(raw_u64 - 1) },
        .funcref => .{ .funcref = aot_runtime.findFuncIndex(aot_inst, raw_u64) },
        .nonfuncref => .{ .nonfuncref = aot_runtime.findFuncIndex(aot_inst, raw_u64) },
        else => .{ .i64 = raw_i64 },
    };
}

pub const GlobalObj = struct {
    header: c.RefHeader,
    store: *engine.StoreObj,
    core_global: *core_types.GlobalInstance,
    owner_instance: ?*instance_mod.InstanceObj = null,
    aot_global_idx: ?usize = null,
    /// Retains a C `wasm_ref_t*` directly when holding a reference value so
    /// standalone funcref/externref globals preserve exact C ref identity.
    ref_value: ?*c.WasmRef = null,

    fn destroyHdr(hdr: *c.RefHeader) void {
        const self: *GlobalObj = @fieldParentPtr("header", hdr);
        if (self.ref_value) |r| refs.refDelete(r);
        self.core_global.release(alloc());
        if (self.owner_instance) |inst| inst.header.release();
        alloc().destroy(self);
    }

    fn sameHdr(a_hdr: *const c.RefHeader, b_hdr: *const c.RefHeader) bool {
        const a: *const GlobalObj = @fieldParentPtr("header", a_hdr);
        const b: *const GlobalObj = @fieldParentPtr("header", b_hdr);
        return a.core_global == b.core_global;
    }

    pub fn wrapCore(
        store: *engine.StoreObj,
        core_global: *core_types.GlobalInstance,
        owner_instance: ?*instance_mod.InstanceObj,
        aot_global_idx: ?usize,
    ) ?*GlobalObj {
        const obj = alloc().create(GlobalObj) catch return null;
        core_global.retain();
        if (owner_instance) |inst| inst.header.retain();
        obj.* = .{
            .header = c.RefHeader.init(.global, destroyHdr, sameHdr),
            .store = store,
            .core_global = core_global,
            .owner_instance = owner_instance,
            .aot_global_idx = aot_global_idx,
        };
        return obj;
    }

    pub fn fromC(ptr: ?*c.WasmGlobal) ?*GlobalObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmGlobal) ?*const GlobalObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromExtern(ptr: ?*c.WasmExtern) ?*GlobalObj {
        const hdr: *c.RefHeader = @ptrCast(@alignCast(ptr orelse return null));
        if (hdr.kind != .global) return null;
        return @fieldParentPtr("header", hdr);
    }

    /// Read ONLY this global's live slot from `AotInstance.globals_storage`
    /// while an AOT call is active, leaving all other globals untouched.
    fn syncFromAotIfActive(self: *const GlobalObj) void {
        if (comptime !config.aot) return;
        if (aot_runtime.currentActiveInstance()) |active_inst| {
            if (self.syncFromAotInstanceIfActiveByCore(active_inst)) return;
        }
        if (self.owner_instance) |inst| {
            if (self.syncFromAotInstanceIfActive(inst, self.aot_global_idx)) return;
        }
        var ordinal: usize = 0;
        while (self.store.aotGlobalBindingAt(self.core_global, ordinal)) |inst| : (ordinal += 1) {
            if (self.owner_instance == inst) continue;
            if (self.syncFromAotInstanceIfActive(inst, null)) return;
        }
    }

    fn syncFromAotInstanceIfActiveByCore(
        self: *const GlobalObj,
        aot_inst: *aot_runtime.AotInstance,
    ) bool {
        for (aot_inst.globals, 0..) |global, i| {
            if (global == self.core_global) {
                return self.syncFromAotStorageIfActive(aot_inst, i);
            }
        }
        return false;
    }

    fn syncFromAotInstanceIfActive(
        self: *const GlobalObj,
        inst: *instance_mod.InstanceObj,
        known_global_idx: ?usize,
    ) bool {
        const aot_inst = inst.aot_inst orelse return false;
        const gidx = known_global_idx orelse blk: {
            for (aot_inst.globals, 0..) |global, i| {
                if (global == self.core_global) break :blk i;
            }
            return false;
        };
        return self.syncFromAotStorageIfActive(aot_inst, gidx);
    }

    fn syncFromAotStorageIfActive(
        self: *const GlobalObj,
        aot_inst: *aot_runtime.AotInstance,
        gidx: usize,
    ) bool {
        lockAotGlobals(aot_inst);
        defer unlockAotGlobals(aot_inst);

        if (aot_inst.globals_active_calls == 0 or aot_inst.globals_storage.len == 0) return false;
        const wc = aot_runtime.globalStorageWordCount(aot_inst);
        if (wc == 0 or wc > aot_inst.globals_storage.len) return false;
        const storage = std.mem.sliceAsBytes(aot_inst.globals_storage[0..wc]);
        const off = aotGlobalOffset(aot_inst, gidx) orelse return false;
        const vt = self.core_global.global_type.val_type;
        if (vt == .v128) {
            if (off + 16 <= storage.len) {
                self.core_global.value = .{ .v128 = std.mem.readInt(u128, storage[off..][0..16], .little) };
                return true;
            }
        } else if (off + 8 <= storage.len) {
            const raw = std.mem.readInt(i64, storage[off..][0..8], .little);
            self.core_global.value = decodeAotGlobalSlot(aot_inst, vt, raw);
            return true;
        }
        return false;
    }

    /// Write ONLY this global's slot into `AotInstance.globals_storage` while
    /// an AOT call is active (never clobbering sibling in-flight globals).
    fn syncToAotIfActive(self: *GlobalObj) void {
        if (comptime !config.aot) return;
        if (self.owner_instance) |inst| {
            if (inst.aot_inst) |aot_inst| {
                if (self.aot_global_idx) |gidx| {
                    writeSingleGlobalSlot(aot_inst, gidx, self.core_global.value);
                }
            }
        }
        self.store.state_mutex.lock();
        defer self.store.state_mutex.unlock();
        for (self.store.live_aot_instances.items) |inst| {
            if (self.owner_instance != null and inst == self.owner_instance.?) continue;
            const aot_inst = inst.aot_inst orelse continue;
            for (aot_inst.globals, 0..) |candidate, gidx| {
                if (candidate == self.core_global) {
                    writeSingleGlobalSlot(aot_inst, gidx, self.core_global.value);
                }
            }
        }
    }
};

fn writeSingleGlobalSlot(aot_inst: *aot_runtime.AotInstance, gidx: usize, val: core_types.Value) void {
    lockAotGlobals(aot_inst);
    defer unlockAotGlobals(aot_inst);
    if (aot_inst.globals_active_calls == 0 or aot_inst.globals_storage.len == 0) return;
    const wc = aot_runtime.globalStorageWordCount(aot_inst);
    if (wc == 0 or wc > aot_inst.globals_storage.len) return;
    const storage = std.mem.sliceAsBytes(aot_inst.globals_storage[0..wc]);
    const off = aotGlobalOffset(aot_inst, gidx) orelse return;
    switch (val) {
        .v128 => |x| {
            if (off + 16 <= storage.len) std.mem.writeInt(u128, storage[off..][0..16], x, .little);
        },
        else => {
            if (off + 8 <= storage.len) {
                std.mem.writeInt(i64, storage[off..][0..8], aot_runtime.globalValueToI64(aot_inst, val), .little);
            }
        },
    }
}

// ---------------------------------------------------------------------------
// TableObj & AOT table vmctx refresh helpers
// ---------------------------------------------------------------------------

fn refreshSingleAotInstanceTable(
    aot_inst: *aot_runtime.AotInstance,
    table_idx: usize,
    table: *core_types.TableInstance,
) void {
    const backing = table.native_backing;
    const type_backing_ptr: u64 = if (table.type_backing.len > 0)
        @intFromPtr(table.type_backing.ptr)
    else
        0;
    if (table_idx == 0) {
        aot_inst.func_table = backing;
        aot_inst.vmctx.func_table_ptr = if (backing.len > 0) @intFromPtr(backing.ptr) else 0;
        aot_inst.vmctx.func_table_type_backing_ptr = type_backing_ptr;
    } else if (table_idx - 1 < aot_inst.extra_tables_storage.len) {
        aot_inst.extra_tables_storage[table_idx - 1] = backing;
    }
    if (table_idx < aot_inst.tables_info.len) {
        const info = &aot_inst.tables_info[table_idx];
        info.ptr = if (backing.len > 0) @intFromPtr(backing.ptr) else 0;
        info.type_backing_ptr = type_backing_ptr;
        @atomicStore(u32, &info.len, @intCast(backing.len), .release);
    }
    if (table_idx == 0) {
        @atomicStore(u32, &aot_inst.vmctx.func_table_len, @intCast(backing.len), .release);
    }
}

pub fn refreshAotTableUsers(
    store: *engine.StoreObj,
    owner_instance: ?*instance_mod.InstanceObj,
    core_table: *core_types.TableInstance,
) void {
    if (comptime !config.aot) return;
    if (owner_instance) |owner| {
        if (owner.aot_inst) |ai| {
            for (ai.tables, 0..) |candidate, ti| {
                if (candidate == core_table) refreshSingleAotInstanceTable(ai, ti, core_table);
            }
        }
    }
    store.state_mutex.lock();
    defer store.state_mutex.unlock();
    for (store.live_aot_instances.items) |inst| {
        if (owner_instance != null and inst == owner_instance.?) continue;
        const ai = inst.aot_inst orelse continue;
        for (ai.tables, 0..) |candidate, ti| {
            if (candidate == core_table) refreshSingleAotInstanceTable(ai, ti, core_table);
        }
    }
    if (comptime config.lib_wasi_threads) {
        core_table.subscriber_mutex.lock();
        defer core_table.subscriber_mutex.unlock();
        for (core_table.vmctx_subscribers.items) |sub_opaque| {
            const vmctx: *aot_runtime.VmCtx = @ptrCast(@alignCast(sub_opaque));
            if (vmctx.instance_ptr == 0) continue;
            const ai: *aot_runtime.AotInstance = @ptrFromInt(vmctx.instance_ptr);
            for (ai.tables, 0..) |candidate, ti| {
                if (candidate == core_table) refreshSingleAotInstanceTable(ai, ti, core_table);
            }
        }
    }
}

fn internFuncTypeSigId(ft: *const ty.ExternTypeObj) ?u32 {
    const p_slice = ft.payload.func.params.slice();
    const r_slice = ft.payload.func.results.slice();
    var p_buf: [16]core_types.ValType = undefined;
    var r_buf: [16]core_types.ValType = undefined;
    if (p_slice.len > p_buf.len or r_slice.len > r_buf.len) return null;
    for (p_slice, 0..) |maybe_vt, i| {
        const vt = ty.ValTypeObj.fromCConst(maybe_vt) orelse return null;
        const k = c.WasmValKind.fromByte(vt.kind) orelse return null;
        p_buf[i] = k.toCore();
    }
    for (r_slice, 0..) |maybe_vt, i| {
        const vt = ty.ValTypeObj.fromCConst(maybe_vt) orelse return null;
        const k = c.WasmValKind.fromByte(vt.kind) orelse return null;
        r_buf[i] = k.toCore();
    }
    const core_ft = core_types.FuncType{
        .params = p_buf[0..p_slice.len],
        .results = r_buf[0..r_slice.len],
    };
    return sig_registry.global().intern(&core_ft) catch null;
}

const ResolvedAotFuncEntry = struct {
    addr: usize,
    sig_id: u32,
};

pub const TableObj = struct {
    header: c.RefHeader,
    store: *engine.StoreObj,
    core_table: *core_types.TableInstance,
    owner_instance: ?*instance_mod.InstanceObj = null,
    /// Sidecar retaining C `wasm_ref_t*` entries explicitly written through
    /// `wasm_table_new` / `wasm_table_set` / `wasm_table_grow` on this handle.
    /// Trampolines and instances themselves are owned by `StoreObj` so dropping
    /// a transient handle from `wasm_instance_exports` never invalidates stubs.
    ref_slots: std.ArrayListUnmanaged(?*c.WasmRef) = .empty,

    fn destroyHdr(hdr: *c.RefHeader) void {
        const self: *TableObj = @fieldParentPtr("header", hdr);
        for (self.ref_slots.items) |maybe_r| {
            if (maybe_r) |r| refs.refDelete(r);
        }
        self.ref_slots.deinit(alloc());
        self.core_table.release(alloc());
        if (self.owner_instance) |inst| inst.header.release();
        alloc().destroy(self);
    }

    fn sameHdr(a_hdr: *const c.RefHeader, b_hdr: *const c.RefHeader) bool {
        const a: *const TableObj = @fieldParentPtr("header", a_hdr);
        const b: *const TableObj = @fieldParentPtr("header", b_hdr);
        return a.core_table == b.core_table;
    }

    pub fn wrapCore(
        store: *engine.StoreObj,
        core_table: *core_types.TableInstance,
        owner_instance: ?*instance_mod.InstanceObj,
    ) ?*TableObj {
        const obj = alloc().create(TableObj) catch return null;
        core_table.retain();
        if (owner_instance) |inst| inst.header.retain();
        obj.* = .{
            .header = c.RefHeader.init(.table, destroyHdr, sameHdr),
            .store = store,
            .core_table = core_table,
            .owner_instance = owner_instance,
        };
        return obj;
    }

    pub fn fromC(ptr: ?*c.WasmTable) ?*TableObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmTable) ?*const TableObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromExtern(ptr: ?*c.WasmExtern) ?*TableObj {
        const hdr: *c.RefHeader = @ptrCast(@alignCast(ptr orelse return null));
        if (hdr.kind != .table) return null;
        return @fieldParentPtr("header", hdr);
    }

    fn resolveAotFuncEntry(self: *TableObj, fn_obj: *func_mod.FuncObj) ?ResolvedAotFuncEntry {
        if (comptime !config.aot) return null;
        const sig_id = internFuncTypeSigId(fn_obj.func_type) orelse return null;

        // Direct native code pointer is sound ONLY when `fn_obj` is an AOT
        // export belonging to the sole AOT instance bound to this table.
        const bound_aot = self.store.findAotTableOwner(self.core_table) orelse self.owner_instance;
        if (bound_aot != null and fn_obj.variant == .aot_export and fn_obj.ownerInstance() == bound_aot.?) {
            const addr = fn_obj.aotNativeAddr() orelse return null;
            return .{ .addr = addr, .sig_id = sig_id };
        }

        // Wrap host, interpreter, or cross-instance AOT functions in a
        // store-lived VmCtx-isolating DirectCallback trampoline.
        if (fn_obj.variant == .wasi) return null;
        const p_len = fn_obj.func_type.payload.func.params.size;
        const r_len = fn_obj.func_type.payload.func.results.size;
        if (p_len > static_dummy_valtypes.len or r_len > static_dummy_valtypes.len) return null;
        const stub = self.store.allocStoreDirectCallback(
            fn_obj,
            .{
                .param_types = static_dummy_valtypes[0..p_len],
                .result_types = static_dummy_valtypes[0..r_len],
                .has_retptr = r_len > 1,
            },
            &func_mod.aotHostCallbackAdapter,
            &func_mod.aotHostCallbackAdapterWide,
            "<table_set>",
            "<funcref>",
        ) catch return null;
        return .{ .addr = @intFromPtr(stub), .sig_id = sig_id };
    }

    fn needsAotBackingLocked(self: *const TableObj) bool {
        // Backing capacity can outlive a failed attempt to bind the table.
        return config.aot and (self.core_table.initialization != null or self.store.findAotTableOwner(self.core_table) != null);
    }

    fn setSlotLocked(self: *TableObj, index: usize, ref: ?*c.WasmRef, has_aot_backing: bool) bool {
        const elem_vt = self.core_table.table_type.elem_type;
        if (ref == null and (elem_vt == .nonfuncref or elem_vt == .nonexternref)) {
            return false;
        }
        if (ref != null and elem_vt.isFuncRef()) {
            const fn_obj = func_mod.FuncObj.fromRef(ref) orelse return false;
            if (fn_obj.store != self.store) return false;
            if (!checkTypedFuncRefMatch(self.owner_instance, self.core_table.table_type.elem_tidx, fn_obj)) {
                return false;
            }
        }

        // Resolve AOT entry up front so failures leave table state untouched.
        var aot_entry: ?ResolvedAotFuncEntry = null;
        if (comptime config.aot) {
            if (has_aot_backing and elem_vt.isFuncRef() and ref != null) {
                const fn_obj = func_mod.FuncObj.fromRef(ref).?;
                aot_entry = self.resolveAotFuncEntry(fn_obj) orelse return false;
            }
        }

        if (self.ref_slots.items.len <= index) {
            const old_len = self.ref_slots.items.len;
            self.ref_slots.resize(alloc(), index + 1) catch return false;
            @memset(self.ref_slots.items[old_len..], null);
        }

        var c_api_funcref: ?u32 = null;
        var extern_handle: ?u32 = null;
        if (elem_vt.isFuncRef()) {
            if (func_mod.FuncObj.fromRef(ref)) |fn_obj| {
                c_api_funcref = self.store.internCApiFuncref(fn_obj) orelse return false;
            }
        } else {
            extern_handle = self.store.internExternRef(ref) catch return false;
        }

        const new_slot: ?*c.WasmRef = if (ref) |r| @ptrCast(refs.refCopy(r).?) else null;
        if (self.ref_slots.items[index]) |old| refs.refDelete(old);
        self.ref_slots.items[index] = new_slot;

        if (elem_vt.isFuncRef()) {
            if (func_mod.FuncObj.fromRef(ref)) |fn_obj| {
                const fidx = fn_obj.moduleFuncIndex();
                var mod_inst: ?*core_types.ModuleInstance = null;
                if (comptime config.interp) {
                    if (fn_obj.variant == .interp_export) {
                        mod_inst = fn_obj.variant.interp_export.instance.interp_inst;
                    }
                }
                self.core_table.elements[index] = .{
                    .value = .{ .funcref = fidx },
                    .module_inst = mod_inst,
                    .c_api_funcref = c_api_funcref,
                };
                if (comptime config.aot) {
                    if (aot_entry) |ae| {
                        if (index < self.core_table.native_backing.len) {
                            self.core_table.native_backing[index] = ae.addr;
                        }
                        if (index < self.core_table.type_backing.len) {
                            self.core_table.type_backing[index] = ae.sig_id;
                        }
                    }
                }
            } else {
                self.core_table.elements[index] = core_types.TableElement.nullForType(elem_vt);
                if (comptime config.aot) {
                    if (index < self.core_table.native_backing.len) self.core_table.native_backing[index] = 0;
                    if (index < self.core_table.type_backing.len) self.core_table.type_backing[index] = 0;
                }
            }
        } else {
            self.core_table.elements[index] = .{ .value = .{ .externref = extern_handle } };
            if (comptime config.aot) {
                const encoded: usize = if (extern_handle) |h| @as(usize, h) + 1 else 0;
                if (index < self.core_table.native_backing.len) self.core_table.native_backing[index] = encoded;
                if (index < self.core_table.type_backing.len) self.core_table.type_backing[index] = 0;
            }
        }
        return true;
    }

    /// Synchronize any pre-populated `ref_slots` (from `wasm_table_new` /
    /// `wasm_table_set`) into an AOT table's `native_backing` / `type_backing`
    /// when this table is imported by an AOT instance.
    pub fn syncRefSlotsToAotBacking(self: *TableObj) bool {
        if (comptime !config.aot) return true;
        self.core_table.mutex.lock();
        defer self.core_table.mutex.unlock();

        const len = self.core_table.elements.len;
        const ResolvedSlot = struct { index: usize, entry: ResolvedAotFuncEntry };
        var resolved: std.ArrayListUnmanaged(ResolvedSlot) = .empty;
        defer resolved.deinit(alloc());
        for (self.core_table.elements, 0..) |elem, i| {
            if (!self.core_table.table_type.elem_type.isFuncRef()) break;
            const handle = elem.c_api_funcref orelse continue;
            const r = self.store.lookupCApiFuncrefCopy(handle) orelse return false;
            defer refs.refDelete(r);
            const fn_obj = func_mod.FuncObj.fromRef(r) orelse return false;
            const entry = self.resolveAotFuncEntry(fn_obj) orelse return false;
            resolved.append(alloc(), .{ .index = i, .entry = entry }) catch return false;
        }
        if (len > 0 and self.core_table.native_backing.len < len) {
            self.core_table.resizeAotBacking(alloc(), len) catch return false;
        }
        var next: usize = 0;
        for (self.core_table.elements, 0..) |elem, i| {
            if (self.core_table.table_type.elem_type.isFuncRef()) {
                if (next < resolved.items.len and resolved.items[next].index == i) {
                    const ae = resolved.items[next].entry;
                    self.core_table.native_backing[i] = ae.addr;
                    self.core_table.type_backing[i] = ae.sig_id;
                    next += 1;
                } else {
                    if (elem.aot_inst != null and switch (elem.value) {
                        .funcref, .nonfuncref => |index| index != null,
                        else => false,
                    }) {
                        continue;
                    }
                    self.core_table.native_backing[i] = 0;
                    self.core_table.type_backing[i] = 0;
                }
            } else {
                const handle = switch (elem.value) {
                    .externref, .nonexternref => |h| h,
                    else => null,
                };
                self.core_table.native_backing[i] = if (handle) |h| @as(usize, h) + 1 else 0;
                self.core_table.type_backing[i] = 0;
            }
        }
        refreshAotTableUsers(self.store, self.owner_instance, self.core_table);
        return true;
    }
};

// ---------------------------------------------------------------------------
// MemoryObj
// ---------------------------------------------------------------------------

pub const MemoryObj = struct {
    header: c.RefHeader,
    store: *engine.StoreObj,
    core_memory: *core_types.MemoryInstance,

    fn destroyHdr(hdr: *c.RefHeader) void {
        const self: *MemoryObj = @fieldParentPtr("header", hdr);
        self.core_memory.release(alloc());
        alloc().destroy(self);
    }

    fn sameHdr(a_hdr: *const c.RefHeader, b_hdr: *const c.RefHeader) bool {
        const a: *const MemoryObj = @fieldParentPtr("header", a_hdr);
        const b: *const MemoryObj = @fieldParentPtr("header", b_hdr);
        return a.core_memory == b.core_memory;
    }

    pub fn wrapCore(store: *engine.StoreObj, core_memory: *core_types.MemoryInstance) ?*MemoryObj {
        const obj = alloc().create(MemoryObj) catch return null;
        core_memory.retain();
        obj.* = .{
            .header = c.RefHeader.init(.memory, destroyHdr, sameHdr),
            .store = store,
            .core_memory = core_memory,
        };
        return obj;
    }

    pub fn fromC(ptr: ?*c.WasmMemory) ?*MemoryObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmMemory) ?*const MemoryObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromExtern(ptr: ?*c.WasmExtern) ?*MemoryObj {
        const hdr: *c.RefHeader = @ptrCast(@alignCast(ptr orelse return null));
        if (hdr.kind != .memory) return null;
        return @fieldParentPtr("header", hdr);
    }
};

// ---------------------------------------------------------------------------
// Exported C API: Global Instances
// ---------------------------------------------------------------------------

pub export fn wasm_global_new(
    store_ptr: ?*c.WasmStore,
    gt_ptr: ?*const c.WasmGlobaltype,
    val_ptr: ?*const c.WasmVal,
) callconv(.c) ?*c.WasmGlobal {
    const store = engine.StoreObj.fromC(store_ptr) orelse return null;
    const gt: *const ty.ExternTypeObj = @ptrCast(@alignCast(gt_ptr orelse return null));
    if (gt.kind != .global) return null;
    const val = val_ptr orelse return null;

    const kind = c.WasmValKind.fromByte(gt.payload.global.content.kind) orelse return null;
    const core_vt = kind.toCore();
    if (kind == .funcref and val.of.ref != null) {
        const fn_obj = func_mod.FuncObj.fromRef(val.of.ref) orelse return null;
        if (fn_obj.store != store) return null;
    }
    const core_val = wasmValToCore(store, val.*, core_vt, null) orelse return null;

    var source_mod: ?*core_types.ModuleInstance = null;
    if (comptime config.interp) {
        if (kind == .funcref) {
            if (func_mod.FuncObj.fromRef(val.of.ref)) |fn_obj| {
                if (fn_obj.variant == .interp_export) {
                    source_mod = fn_obj.variant.interp_export.instance.interp_inst;
                }
            }
        }
    }

    const cg = alloc().create(core_types.GlobalInstance) catch return null;
    cg.* = .{
        .global_type = .{
            .val_type = core_vt,
            .mutability = if (gt.payload.global.mutability == @backingInt(c.WasmMutability.@"var"))
                .mutable
            else
                .immutable,
        },
        .value = core_val,
        .owned = true,
        .source_module = source_mod,
    };
    const obj = GlobalObj.wrapCore(store, cg, null, null) orelse {
        cg.release(alloc());
        return null;
    };
    cg.release(alloc());
    if (kind.isRef() and val.of.ref != null) {
        obj.ref_value = @ptrCast(refs.refCopy(val.of.ref));
    }
    return @ptrCast(obj);
}

pub export fn wasm_global_type(g_ptr: ?*const c.WasmGlobal) callconv(.c) ?*c.WasmGlobaltype {
    const obj = GlobalObj.fromCConst(g_ptr) orelse return null;
    const et = ty.ExternTypeObj.createGlobalFromCore(obj.core_global.global_type) orelse return null;
    return @ptrCast(et);
}

pub export fn wasm_global_get(g_ptr: ?*const c.WasmGlobal, out: ?*c.WasmVal) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{};
    const obj = GlobalObj.fromCConst(g_ptr) orelse return;
    obj.syncFromAotIfActive();
    const vt = obj.core_global.global_type.val_type;
    if (vt.isFuncRef() and obj.owner_instance == null) {
        if (obj.ref_value) |r| {
            const k = c.WasmValKind.fromCore(vt) orelse .externref;
            dst.* = .{ .kind = @backingInt(k), .of = .{ .ref = @ptrCast(refs.refCopy(r)) } };
            return;
        }
    }
    if (comptime config.aot) {
        const maybe_idx = switch (obj.core_global.value) {
            .funcref, .nonfuncref => |idx| idx,
            else => null,
        };
        if (maybe_idx) |fidx| {
            // A host-created mutable funcref global has no owner on its C
            // wrapper, but instantiation permits only one AOT binding.
            if (obj.owner_instance orelse obj.store.aotGlobalBindingAt(obj.core_global, 0)) |owner| {
                if (owner.aot_inst != null) {
                    const fn_obj = owner.createExportedFunc(fidx) orelse return;
                    dst.* = .{
                        .kind = @backingInt(c.WasmValKind.funcref),
                        .of = .{ .ref = @ptrCast(fn_obj) },
                    };
                    return;
                }
            }
        }
    }
    dst.* = coreValToWasm(
        obj.store,
        obj.core_global.value,
        obj.core_global.source_module,
    ) orelse return;
}

pub export fn wasm_global_set(g_ptr: ?*c.WasmGlobal, val_ptr: ?*const c.WasmVal) callconv(.c) void {
    const obj = GlobalObj.fromC(g_ptr) orelse return;
    const val = val_ptr orelse return;
    if (obj.core_global.global_type.mutability != .mutable) return;
    const core_vt = obj.core_global.global_type.val_type;

    if (core_vt.isFuncRef() and val.of.ref != null) {
        const fn_obj = func_mod.FuncObj.fromRef(val.of.ref) orelse return;
        if (fn_obj.store != obj.store) return;
        // Fail closed for non-null funcref writes on any AOT/JIT-bound global
        // (`.cwasm` lacks concrete typed-ref signature metadata for `call_ref`).
        if (comptime config.aot) {
            if ((obj.owner_instance != null and obj.owner_instance.?.aot_inst != null) or
                obj.store.hasAnyAotGlobalBinding(obj.core_global))
                return;
        }
        // Enforce concrete typed funcref signature when declared.
        if (!checkTypedFuncRefMatch(obj.owner_instance, obj.core_global.global_type.type_idx, fn_obj)) return;
        // Enforce interpreter provenance when owned by an interpreter instance.
        if (comptime config.interp) {
            if (obj.owner_instance) |owner| {
                if (owner.interp_inst != null and fn_obj.variant != .interp_export) return;
            }
        }
    }

    const core_val = wasmValToCore(obj.store, val.*, core_vt, obj.owner_instance) orelse return;
    obj.core_global.value = core_val;
    if (core_vt.isFuncRef()) {
        if (comptime config.interp) {
            if (func_mod.FuncObj.fromRef(val.of.ref)) |fn_obj| {
                obj.core_global.source_module = if (fn_obj.variant == .interp_export)
                    fn_obj.variant.interp_export.instance.interp_inst
                else
                    null;
            } else {
                obj.core_global.source_module = null;
            }
        }
    }
    if (core_vt.isRef()) {
        if (obj.ref_value) |old| refs.refDelete(old);
        obj.ref_value = if (val.of.ref) |r| @ptrCast(refs.refCopy(r)) else null;
    }
    obj.syncToAotIfActive();
}

// ---------------------------------------------------------------------------
// Exported C API: Table Instances
// ---------------------------------------------------------------------------

pub export fn wasm_table_new(
    store_ptr: ?*c.WasmStore,
    tt_ptr: ?*const c.WasmTabletype,
    init_ref: ?*c.WasmRef,
) callconv(.c) ?*c.WasmTable {
    const store = engine.StoreObj.fromC(store_ptr) orelse return null;
    const tt: *const ty.ExternTypeObj = @ptrCast(@alignCast(tt_ptr orelse return null));
    if (tt.kind != .table) return null;

    const lim = tt.payload.table.limits;
    if (lim.max != c.wasm_limits_max_default and lim.min > lim.max) return null;
    const cap_limit = store.engine.cfg.max_table_elements;
    if (cap_limit > 0 and lim.min > cap_limit) return null;

    const elem_kind = c.WasmValKind.fromByte(tt.payload.table.element.kind) orelse return null;
    if (!elem_kind.isRef()) return null;
    if (init_ref != null and elem_kind == .funcref) {
        const fn_obj = func_mod.FuncObj.fromRef(init_ref) orelse return null;
        if (fn_obj.store != store) return null;
    }

    const core_vt = elem_kind.toCore();
    const elems = if (lim.min > 0)
        alloc().alloc(core_types.TableElement, lim.min) catch return null
    else
        @as([]core_types.TableElement, &.{});
    errdefer if (elems.len > 0) alloc().free(elems);
    @memset(elems, core_types.TableElement.nullForType(core_vt));

    var core_limits = lim.toCore();
    if (cap_limit > 0) {
        core_limits.max = @min(core_limits.max orelse @as(u64, cap_limit), @as(u64, cap_limit));
    }

    const ct = alloc().create(core_types.TableInstance) catch {
        if (elems.len > 0) alloc().free(elems);
        return null;
    };
    ct.* = .{
        .table_type = .{
            .elem_type = core_vt,
            .limits = core_limits,
        },
        .elements = elems,
    };

    const obj = TableObj.wrapCore(store, ct, null) orelse {
        ct.release(alloc());
        return null;
    };
    ct.release(alloc());

    if (init_ref != null) {
        for (0..lim.min) |i| {
            if (!obj.setSlotLocked(i, init_ref, false)) {
                obj.header.release();
                return null;
            }
        }
    }
    return @ptrCast(obj);
}

pub export fn wasm_table_type(t_ptr: ?*const c.WasmTable) callconv(.c) ?*c.WasmTabletype {
    const obj = TableObj.fromCConst(t_ptr) orelse return null;
    var tt = obj.core_table.table_type;
    tt.limits.min = obj.core_table.elements.len;
    const et = ty.ExternTypeObj.createTableFromCore(tt) orelse return null;
    return @ptrCast(et);
}

pub export fn wasm_table_get(t_ptr: ?*const c.WasmTable, index: u32) callconv(.c) ?*c.WasmRef {
    const obj = TableObj.fromCConst(t_ptr) orelse return null;
    obj.core_table.mutex.lock();
    defer obj.core_table.mutex.unlock();
    if (index >= obj.core_table.elements.len) return null;
    const elem = obj.core_table.elements[index];
    if (elem.c_api_funcref) |handle| {
        return obj.store.lookupCApiFuncrefCopy(handle);
    }
    switch (elem.value) {
        .funcref, .nonfuncref => |maybe_idx| {
            const fidx = maybe_idx orelse return null;
            if (comptime config.aot) {
                if (elem.aot_inst) |opaque_inst| {
                    const aot_inst: *aot_runtime.AotInstance = @ptrCast(@alignCast(opaque_inst));
                    const inst = obj.store.findAotInstance(aot_inst) orelse return null;
                    const fn_obj = inst.createExportedFunc(fidx) orelse return null;
                    return @ptrCast(fn_obj);
                }
            }
            const wval = coreValToWasm(obj.store, elem.value, elem.module_inst) orelse return null;
            return wval.of.ref;
        },
        else => {},
    }
    const wval = coreValToWasm(obj.store, elem.value, elem.module_inst) orelse return null;
    return wval.of.ref;
}

pub export fn wasm_table_set(t_ptr: ?*c.WasmTable, index: u32, ref: ?*c.WasmRef) callconv(.c) bool {
    const obj = TableObj.fromC(t_ptr) orelse return false;
    obj.core_table.mutex.lock();
    defer obj.core_table.mutex.unlock();
    if (index >= obj.core_table.elements.len) return false;
    return obj.setSlotLocked(index, ref, obj.needsAotBackingLocked());
}

pub export fn wasm_table_size(t_ptr: ?*const c.WasmTable) callconv(.c) u32 {
    const obj = TableObj.fromCConst(t_ptr) orelse return 0;
    return @intCast(obj.core_table.elements.len);
}

pub export fn wasm_table_grow(
    t_ptr: ?*c.WasmTable,
    delta: u32,
    init_ref: ?*c.WasmRef,
) callconv(.c) bool {
    const obj = TableObj.fromC(t_ptr) orelse return false;
    obj.core_table.mutex.lock();
    defer obj.core_table.mutex.unlock();

    const elem_vt = obj.core_table.table_type.elem_type;
    if (init_ref == null and (elem_vt == .nonfuncref or elem_vt == .nonexternref)) {
        return false;
    }
    if (init_ref != null and elem_vt.isFuncRef()) {
        const fn_obj = func_mod.FuncObj.fromRef(init_ref) orelse return false;
        if (fn_obj.store != obj.store) return false;
        if (!checkTypedFuncRefMatch(obj.owner_instance, obj.core_table.table_type.elem_tidx, fn_obj)) {
            return false;
        }
    }

    const old_len: u32 = @intCast(obj.core_table.elements.len);
    const new_len = std.math.add(u32, old_len, delta) catch return false;
    if (obj.core_table.table_type.limits.max) |max| {
        if (new_len > max) return false;
    }
    const cap_limit = obj.store.engine.cfg.max_table_elements;
    if (cap_limit > 0 and new_len > cap_limit) return false;
    if (delta == 0) return true;

    const has_aot = obj.needsAotBackingLocked();

    var init_elem = core_types.TableElement.nullForType(elem_vt);
    var aot_entry: ?ResolvedAotFuncEntry = null;
    var extern_handle: ?u32 = null;
    if (elem_vt.isFuncRef()) {
        if (func_mod.FuncObj.fromRef(init_ref)) |fn_obj| {
            var mod_inst: ?*core_types.ModuleInstance = null;
            if (comptime config.interp) {
                if (fn_obj.variant == .interp_export) {
                    mod_inst = fn_obj.variant.interp_export.instance.interp_inst;
                }
            }
            init_elem = .{
                .value = .{ .funcref = fn_obj.moduleFuncIndex() },
                .module_inst = mod_inst,
                .c_api_funcref = obj.store.internCApiFuncref(fn_obj) orelse return false,
            };
            if (comptime config.aot) {
                if (has_aot) {
                    aot_entry = obj.resolveAotFuncEntry(fn_obj) orelse return false;
                }
            }
        }
    } else {
        extern_handle = obj.store.internExternRef(init_ref) catch return false;
        init_elem = .{ .value = .{ .externref = extern_handle } };
    }

    if (comptime config.aot) {
        if (has_aot and elem_vt.isFuncRef() and init_ref != null) {
            const fn_obj = func_mod.FuncObj.fromRef(init_ref) orelse return false;
            if (fn_obj.variant == .wasi) return false;
            const p_len = fn_obj.func_type.payload.func.params.size;
            const r_len = fn_obj.func_type.payload.func.results.size;
            if (p_len + @intFromBool(r_len > 1) > 15 or r_len > 16) return false;
        }
    }

    const new_elems = alloc().alloc(core_types.TableElement, new_len) catch return false;
    if (old_len > 0) @memcpy(new_elems[0..old_len], obj.core_table.elements[0..old_len]);
    for (new_elems[old_len..new_len]) |*elem| elem.* = init_elem;

    const old_ref_slots_len = obj.ref_slots.items.len;
    if (init_ref != null and old_ref_slots_len < new_len) {
        obj.ref_slots.resize(alloc(), new_len) catch {
            alloc().free(new_elems);
            return false;
        };
        @memset(obj.ref_slots.items[old_ref_slots_len..new_len], null);
    }

    if (comptime config.aot) {
        if (has_aot) {
            obj.core_table.resizeAotBacking(alloc(), new_len) catch {
                obj.ref_slots.shrinkRetainingCapacity(old_ref_slots_len);
                alloc().free(new_elems);
                return false;
            };
        }
    }

    const old_elems = obj.core_table.elements;
    obj.core_table.elements = new_elems;
    if (old_elems.len > 0) alloc().free(old_elems);

    for (old_len..new_len) |i| {
        if (init_ref) |r| {
            obj.ref_slots.items[i] = @ptrCast(refs.refCopy(r));
        }
        if (comptime config.aot) {
            if (has_aot) {
                if (aot_entry) |ae| {
                    obj.core_table.native_backing[i] = ae.addr;
                    obj.core_table.type_backing[i] = ae.sig_id;
                } else if (extern_handle) |h| {
                    obj.core_table.native_backing[i] = @as(usize, h) + 1;
                    obj.core_table.type_backing[i] = 0;
                } else {
                    obj.core_table.native_backing[i] = 0;
                    obj.core_table.type_backing[i] = 0;
                }
            }
        }
    }

    obj.core_table.table_type.limits.min = new_len;
    if (comptime config.aot) {
        if (has_aot) {
            refreshAotTableUsers(obj.store, obj.owner_instance, obj.core_table);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Exported C API: Memory Instances
// ---------------------------------------------------------------------------

pub export fn wasm_memory_new(
    store_ptr: ?*c.WasmStore,
    mt_ptr: ?*const c.WasmMemorytype,
) callconv(.c) ?*c.WasmMemory {
    const store = engine.StoreObj.fromC(store_ptr) orelse return null;
    const mt: *const ty.ExternTypeObj = @ptrCast(@alignCast(mt_ptr orelse return null));
    if (mt.kind != .memory) return null;

    const lim = mt.payload.memory.limits;
    if (lim.max != c.wasm_limits_max_default and lim.min > lim.max) return null;
    if (lim.min > core_types.MemoryInstance.max_addressable_pages) return null;

    const cap_limit = store.engine.cfg.max_memory_pages;
    if (cap_limit > 0 and lim.min > cap_limit) return null;

    const eff_max: u32 = blk: {
        var m: u32 = @intCast(@min(
            if (lim.max == c.wasm_limits_max_default) @as(u64, 65536) else @as(u64, lim.max),
            core_types.MemoryInstance.max_addressable_pages,
        ));
        if (cap_limit > 0) m = @min(m, cap_limit);
        break :blk m;
    };

    var core_limits = lim.toCore();
    if (cap_limit > 0) {
        core_limits.max = @min(core_limits.max orelse @as(u64, cap_limit), @as(u64, cap_limit));
    }
    const core_mt = core_types.MemoryType{ .limits = core_limits };
    const cm: *core_types.MemoryInstance = if (core_types.MemoryInstance.createReserved(core_mt, lim.min, eff_max, alloc())) |reserved|
        reserved
    else fallback: {
        const byte_len = core_types.MemoryInstance.byteSizeForPages(lim.min) orelse return null;
        const data = if (byte_len > 0)
            alloc().alloc(u8, byte_len) catch return null
        else
            @as([]u8, &.{});
        @memset(data, 0);
        const m = alloc().create(core_types.MemoryInstance) catch {
            if (data.len > 0) alloc().free(data);
            return null;
        };
        m.* = .{
            .memory_type = core_mt,
            .data = data,
            .current_pages = lim.min,
            .max_pages = eff_max,
        };
        break :fallback m;
    };

    const obj = MemoryObj.wrapCore(store, cm) orelse {
        cm.release(alloc());
        return null;
    };
    cm.release(alloc());
    return @ptrCast(obj);
}

pub export fn wasm_memory_type(m_ptr: ?*const c.WasmMemory) callconv(.c) ?*c.WasmMemorytype {
    const obj = MemoryObj.fromCConst(m_ptr) orelse return null;
    var mt = obj.core_memory.memory_type;
    mt.limits.min = obj.core_memory.pageCount();
    const et = ty.ExternTypeObj.createMemoryFromCore(mt) orelse return null;
    return @ptrCast(et);
}

pub export fn wasm_memory_data(m_ptr: ?*c.WasmMemory) callconv(.c) ?[*]u8 {
    const obj = MemoryObj.fromC(m_ptr) orelse return null;
    const b = obj.core_memory.bytes();
    return if (b.len > 0) b.ptr else null;
}

pub export fn wasm_memory_data_size(m_ptr: ?*const c.WasmMemory) callconv(.c) usize {
    const obj = MemoryObj.fromCConst(m_ptr) orelse return 0;
    return obj.core_memory.byteLen();
}

pub export fn wasm_memory_size(m_ptr: ?*const c.WasmMemory) callconv(.c) u32 {
    const obj = MemoryObj.fromCConst(m_ptr) orelse return 0;
    return obj.core_memory.pageCount();
}

pub export fn wasm_memory_grow(m_ptr: ?*c.WasmMemory, delta: u32) callconv(.c) bool {
    const obj = MemoryObj.fromC(m_ptr) orelse return false;
    const mem = obj.core_memory;
    const cur = mem.pageCount();
    const next = std.math.add(u32, cur, delta) catch return false;
    const cap_limit = obj.store.engine.cfg.max_memory_pages;
    if (cap_limit > 0 and next > cap_limit) return false;
    _ = mem.grow(delta, alloc()) catch return false;

    if (comptime config.aot) {
        mem.subscriber_mutex.lock();
        defer mem.subscriber_mutex.unlock();
        for (mem.vmctx_subscribers.items) |sub_opaque| {
            const vmctx: *aot_runtime.VmCtx = @ptrCast(@alignCast(sub_opaque));
            vmctx.memory_base = @intFromPtr(mem.data.ptr);
            vmctx.memory_size = mem.byteLen();
            vmctx.memory_max_size = if (mem.shared_control) |ctrl| ctrl.reserved_bytes else mem.data.len;
            vmctx.memory_pages = mem.pageCount();
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Exported C API: Externals (polymorphic casts & queries)
// ---------------------------------------------------------------------------

pub export fn wasm_extern_kind(e_ptr: ?*const c.WasmExtern) callconv(.c) u8 {
    const hdr: *const c.RefHeader = @ptrCast(@alignCast(e_ptr orelse return 0));
    const k = hdr.kind.toExternKind() orelse return 0;
    return @backingInt(k);
}

pub export fn wasm_extern_type(e_ptr: ?*const c.WasmExtern) callconv(.c) ?*c.WasmExterntype {
    const hdr: *const c.RefHeader = @ptrCast(@alignCast(e_ptr orelse return null));
    return switch (hdr.kind) {
        .func => @ptrCast(func_mod.wasm_func_type(@ptrCast(e_ptr))),
        .global => @ptrCast(wasm_global_type(@ptrCast(e_ptr))),
        .table => @ptrCast(wasm_table_type(@ptrCast(e_ptr))),
        .memory => @ptrCast(wasm_memory_type(@ptrCast(e_ptr))),
        else => null,
    };
}

pub export fn wasm_func_as_extern(p: ?*c.WasmFunc) callconv(.c) ?*c.WasmExtern {
    return @ptrCast(p);
}
pub export fn wasm_global_as_extern(p: ?*c.WasmGlobal) callconv(.c) ?*c.WasmExtern {
    return @ptrCast(p);
}
pub export fn wasm_table_as_extern(p: ?*c.WasmTable) callconv(.c) ?*c.WasmExtern {
    return @ptrCast(p);
}
pub export fn wasm_memory_as_extern(p: ?*c.WasmMemory) callconv(.c) ?*c.WasmExtern {
    return @ptrCast(p);
}

pub export fn wasm_extern_as_func(p: ?*c.WasmExtern) callconv(.c) ?*c.WasmFunc {
    const hdr: *c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    return if (hdr.kind == .func) @ptrCast(hdr) else null;
}
pub export fn wasm_extern_as_global(p: ?*c.WasmExtern) callconv(.c) ?*c.WasmGlobal {
    const hdr: *c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    return if (hdr.kind == .global) @ptrCast(hdr) else null;
}
pub export fn wasm_extern_as_table(p: ?*c.WasmExtern) callconv(.c) ?*c.WasmTable {
    const hdr: *c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    return if (hdr.kind == .table) @ptrCast(hdr) else null;
}
pub export fn wasm_extern_as_memory(p: ?*c.WasmExtern) callconv(.c) ?*c.WasmMemory {
    const hdr: *c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    return if (hdr.kind == .memory) @ptrCast(hdr) else null;
}

pub export fn wasm_func_as_extern_const(p: ?*const c.WasmFunc) callconv(.c) ?*const c.WasmExtern {
    return @ptrCast(p);
}
pub export fn wasm_global_as_extern_const(p: ?*const c.WasmGlobal) callconv(.c) ?*const c.WasmExtern {
    return @ptrCast(p);
}
pub export fn wasm_table_as_extern_const(p: ?*const c.WasmTable) callconv(.c) ?*const c.WasmExtern {
    return @ptrCast(p);
}
pub export fn wasm_memory_as_extern_const(p: ?*const c.WasmMemory) callconv(.c) ?*const c.WasmExtern {
    return @ptrCast(p);
}

pub export fn wasm_extern_as_func_const(p: ?*const c.WasmExtern) callconv(.c) ?*const c.WasmFunc {
    const hdr: *const c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    return if (hdr.kind == .func) @ptrCast(hdr) else null;
}
pub export fn wasm_extern_as_global_const(p: ?*const c.WasmExtern) callconv(.c) ?*const c.WasmGlobal {
    const hdr: *const c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    return if (hdr.kind == .global) @ptrCast(hdr) else null;
}
pub export fn wasm_extern_as_table_const(p: ?*const c.WasmExtern) callconv(.c) ?*const c.WasmTable {
    const hdr: *const c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    return if (hdr.kind == .table) @ptrCast(hdr) else null;
}
pub export fn wasm_extern_as_memory_const(p: ?*const c.WasmExtern) callconv(.c) ?*const c.WasmMemory {
    const hdr: *const c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    return if (hdr.kind == .memory) @ptrCast(hdr) else null;
}
