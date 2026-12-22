//! Reference counting, host_info, values, frames, traps, foreign objects,
//! and polymorphic `wasm_*_as_ref` / `wasm_ref_as_*` casts.

const std = @import("std");
const c = @import("c_types.zig");

const alloc = c.allocator;

// ---------------------------------------------------------------------------
// Thread-local pending host trap (propagates host-returned wasm_trap_t* across
// interpreter HostFnError.Trap and AOT aotTrapHost boundaries).
// ---------------------------------------------------------------------------

threadlocal var g_pending_host_trap: ?*TrapObj = null;

pub fn setPendingHostTrap(trap: ?*TrapObj) void {
    if (g_pending_host_trap) |old| {
        old.header.release();
    }
    g_pending_host_trap = trap;
}

pub fn takePendingHostTrap() ?*TrapObj {
    const trap = g_pending_host_trap;
    g_pending_host_trap = null;
    return trap;
}

// ---------------------------------------------------------------------------
// FrameObj
// ---------------------------------------------------------------------------

pub const FrameObj = struct {
    instance: ?*c.WasmInstance = null,
    func_index: u32 = 0,
    func_offset: usize = 0,
    module_offset: usize = 0,

    pub fn create(
        inst: ?*c.WasmInstance,
        func_index: u32,
        func_offset: usize,
        module_offset: usize,
    ) ?*FrameObj {
        const obj = alloc().create(FrameObj) catch return null;
        if (inst) |i| {
            const hdr: *c.RefHeader = @ptrCast(@alignCast(i));
            hdr.retain();
        }
        obj.* = .{
            .instance = inst,
            .func_index = func_index,
            .func_offset = func_offset,
            .module_offset = module_offset,
        };
        return obj;
    }

    pub fn copy(self: *const FrameObj) ?*FrameObj {
        return create(self.instance, self.func_index, self.func_offset, self.module_offset);
    }

    pub fn destroy(self: *FrameObj) void {
        if (self.instance) |i| {
            const hdr: *c.RefHeader = @ptrCast(@alignCast(i));
            hdr.release();
        }
        alloc().destroy(self);
    }
};

// ---------------------------------------------------------------------------
// TrapObj
// ---------------------------------------------------------------------------

pub const TrapObj = struct {
    header: c.RefHeader,
    /// NUL-terminated UTF-8 trap message (length excludes trailing NUL).
    message: []u8,
    origin: ?*FrameObj = null,

    fn destroyHdr(hdr: *c.RefHeader) void {
        const self: *TrapObj = @fieldParentPtr("header", hdr);
        if (self.message.len > 0) alloc().free(self.message);
        if (self.origin) |f| f.destroy();
        alloc().destroy(self);
    }

    pub fn create(msg: []const u8) ?*TrapObj {
        // Trim any trailing NULs from caller input so stored message is clean.
        var clean = msg;
        while (clean.len > 0 and clean[clean.len - 1] == 0) {
            clean = clean[0 .. clean.len - 1];
        }
        const owned = if (clean.len > 0)
            alloc().dupe(u8, clean) catch return null
        else
            @as([]u8, &.{});
        const obj = alloc().create(TrapObj) catch {
            if (owned.len > 0) alloc().free(owned);
            return null;
        };
        obj.* = .{
            .header = c.RefHeader.init(.trap, destroyHdr, null),
            .message = owned,
            .origin = null,
        };
        return obj;
    }

    pub fn createWithFrame(msg: []const u8, inst: ?*c.WasmInstance, func_idx: u32) ?*TrapObj {
        const trap = create(msg) orelse return null;
        trap.origin = FrameObj.create(inst, func_idx, 0, 0);
        return trap;
    }

    pub fn asC(self: *TrapObj) *c.WasmTrap {
        return @ptrCast(self);
    }

    pub fn fromC(ptr: ?*c.WasmTrap) ?*TrapObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmTrap) ?*const TrapObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }
};

// ---------------------------------------------------------------------------
// ForeignObj
// ---------------------------------------------------------------------------

pub const ForeignObj = struct {
    header: c.RefHeader,

    fn destroyHdr(hdr: *c.RefHeader) void {
        const self: *ForeignObj = @fieldParentPtr("header", hdr);
        alloc().destroy(self);
    }

    pub fn create() ?*ForeignObj {
        const obj = alloc().create(ForeignObj) catch return null;
        obj.* = .{
            .header = c.RefHeader.init(.foreign, destroyHdr, null),
        };
        return obj;
    }
};

// ---------------------------------------------------------------------------
// Generic RefHeader helpers
// ---------------------------------------------------------------------------

pub fn refDelete(ptr: ?*anyopaque) void {
    const hdr: *c.RefHeader = @ptrCast(@alignCast(ptr orelse return));
    hdr.release();
}

pub fn refCopy(ptr: ?*const anyopaque) ?*anyopaque {
    const hdr: *c.RefHeader = @ptrCast(@alignCast(@constCast(ptr orelse return null)));
    hdr.retain();
    return @ptrCast(hdr);
}

pub fn refSame(a_ptr: ?*const anyopaque, b_ptr: ?*const anyopaque) bool {
    if (a_ptr == b_ptr) return true;
    const a: *const c.RefHeader = @ptrCast(@alignCast(a_ptr orelse return false));
    const b: *const c.RefHeader = @ptrCast(@alignCast(b_ptr orelse return false));
    if (a.kind != b.kind) return false;
    if (a.same_fn) |f| return f(a, b);
    return false;
}

pub fn refGetHostInfo(ptr: ?*const anyopaque) ?*anyopaque {
    const hdr: *const c.RefHeader = @ptrCast(@alignCast(ptr orelse return null));
    return hdr.host_info;
}

pub fn refSetHostInfo(ptr: ?*anyopaque, info: ?*anyopaque) void {
    refSetHostInfoWithFinalizer(ptr, info, null);
}

pub fn refSetHostInfoWithFinalizer(ptr: ?*anyopaque, info: ?*anyopaque, fin: ?c.WasmFinalizer) void {
    const hdr: *c.RefHeader = @ptrCast(@alignCast(ptr orelse return));
    if (hdr.host_info_finalizer) |old_fin| {
        old_fin(hdr.host_info);
    }
    hdr.host_info = info;
    hdr.host_info_finalizer = fin;
}

fn refAsKind(ptr: ?*anyopaque, expected: c.RefKind) ?*anyopaque {
    const hdr: *c.RefHeader = @ptrCast(@alignCast(ptr orelse return null));
    if (hdr.kind != expected) return null;
    return @ptrCast(hdr);
}

fn refAsKindConst(ptr: ?*const anyopaque, expected: c.RefKind) ?*const anyopaque {
    const hdr: *const c.RefHeader = @ptrCast(@alignCast(ptr orelse return null));
    if (hdr.kind != expected) return null;
    return @ptrCast(hdr);
}

// ---------------------------------------------------------------------------
// Exported C API: Values
// ---------------------------------------------------------------------------

pub export fn wasm_val_delete(v: ?*c.WasmVal) callconv(.c) void {
    const val = v orelse return;
    const k = val.kindEnum() orelse return;
    if (k.isRef()) {
        if (val.of.ref) |r| {
            refDelete(r);
            val.of.ref = null;
        }
    }
}

pub export fn wasm_val_copy(out: ?*c.WasmVal, src: ?*const c.WasmVal) callconv(.c) void {
    const dst = out orelse return;
    const s = src orelse {
        dst.* = .{};
        return;
    };
    dst.* = s.*;
    const k = s.kindEnum() orelse return;
    if (k.isRef()) {
        if (s.of.ref) |r| {
            dst.of.ref = @ptrCast(refCopy(r));
        }
    }
}

// ---------------------------------------------------------------------------
// Exported C API: Base Ref
// ---------------------------------------------------------------------------

pub export fn wasm_ref_delete(r: ?*c.WasmRef) callconv(.c) void {
    refDelete(r);
}
pub export fn wasm_ref_copy(r: ?*const c.WasmRef) callconv(.c) ?*c.WasmRef {
    return @ptrCast(refCopy(r));
}
pub export fn wasm_ref_same(a: ?*const c.WasmRef, b: ?*const c.WasmRef) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_ref_get_host_info(r: ?*const c.WasmRef) callconv(.c) ?*anyopaque {
    return refGetHostInfo(r);
}
pub export fn wasm_ref_set_host_info(r: ?*c.WasmRef, info: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(r, info);
}
pub export fn wasm_ref_set_host_info_with_finalizer(r: ?*c.WasmRef, info: ?*anyopaque, fin: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(r, info, fin);
}

// ---------------------------------------------------------------------------
// Exported C API: Frames
// ---------------------------------------------------------------------------

pub export fn wasm_frame_delete(f: ?*c.WasmFrame) callconv(.c) void {
    const obj: *FrameObj = @ptrCast(@alignCast(f orelse return));
    obj.destroy();
}

pub export fn wasm_frame_copy(f: ?*const c.WasmFrame) callconv(.c) ?*c.WasmFrame {
    const obj: *const FrameObj = @ptrCast(@alignCast(f orelse return null));
    return @ptrCast(obj.copy() orelse return null);
}

pub export fn wasm_frame_instance(f: ?*const c.WasmFrame) callconv(.c) ?*c.WasmInstance {
    const obj: *const FrameObj = @ptrCast(@alignCast(f orelse return null));
    return obj.instance;
}

pub export fn wasm_frame_func_index(f: ?*const c.WasmFrame) callconv(.c) u32 {
    const obj: *const FrameObj = @ptrCast(@alignCast(f orelse return 0));
    return obj.func_index;
}

pub export fn wasm_frame_func_offset(f: ?*const c.WasmFrame) callconv(.c) usize {
    const obj: *const FrameObj = @ptrCast(@alignCast(f orelse return 0));
    return obj.func_offset;
}

pub export fn wasm_frame_module_offset(f: ?*const c.WasmFrame) callconv(.c) usize {
    const obj: *const FrameObj = @ptrCast(@alignCast(f orelse return 0));
    return obj.module_offset;
}

// ---------------------------------------------------------------------------
// Exported C API: Traps
// ---------------------------------------------------------------------------

pub export fn wasm_trap_new(store: ?*c.WasmStore, msg: ?*const c.WasmMessage) callconv(.c) ?*c.WasmTrap {
    _ = store;
    const text: []const u8 = if (msg) |m| m.slice() else "";
    const trap = TrapObj.create(text) orelse return null;
    return trap.asC();
}

pub export fn wasm_trap_message(t: ?*const c.WasmTrap, out: ?*c.WasmMessage) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{};
    const trap = TrapObj.fromCConst(t) orelse return;
    const total = trap.message.len + 1;
    const buf = alloc().alloc(u8, total) catch return;
    if (trap.message.len > 0) @memcpy(buf[0..trap.message.len], trap.message);
    buf[trap.message.len] = 0;
    dst.* = .{ .size = total, .data = buf.ptr };
}

pub export fn wasm_trap_origin(t: ?*const c.WasmTrap) callconv(.c) ?*c.WasmFrame {
    const trap = TrapObj.fromCConst(t) orelse return null;
    const frame = trap.origin orelse return null;
    return @ptrCast(frame.copy() orelse return null);
}

pub export fn wasm_trap_trace(t: ?*const c.WasmTrap, out: ?*c.WasmFrameVec) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{};
    const trap = TrapObj.fromCConst(t) orelse return;
    const origin = trap.origin orelse return;
    const dup = origin.copy() orelse return;
    const buf = alloc().alloc(?*c.WasmFrame, 1) catch {
        dup.destroy();
        return;
    };
    buf[0] = @ptrCast(dup);
    dst.* = .{ .size = 1, .data = buf.ptr };
}

// ---------------------------------------------------------------------------
// Exported C API: Foreign Objects
// ---------------------------------------------------------------------------

pub export fn wasm_foreign_new(store: ?*c.WasmStore) callconv(.c) ?*c.WasmForeign {
    _ = store;
    return @ptrCast(ForeignObj.create() orelse return null);
}

// ---------------------------------------------------------------------------
// Exported C API: Ref operations for all WASM_DECLARE_REF subtypes
// ---------------------------------------------------------------------------

// trap
pub export fn wasm_trap_delete(p: ?*c.WasmTrap) callconv(.c) void {
    refDelete(p);
}
pub export fn wasm_trap_copy(p: ?*const c.WasmTrap) callconv(.c) ?*c.WasmTrap {
    return @ptrCast(refCopy(p));
}
pub export fn wasm_trap_same(a: ?*const c.WasmTrap, b: ?*const c.WasmTrap) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_trap_get_host_info(p: ?*const c.WasmTrap) callconv(.c) ?*anyopaque {
    return refGetHostInfo(p);
}
pub export fn wasm_trap_set_host_info(p: ?*c.WasmTrap, i: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(p, i);
}
pub export fn wasm_trap_set_host_info_with_finalizer(p: ?*c.WasmTrap, i: ?*anyopaque, f: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(p, i, f);
}
pub export fn wasm_trap_as_ref(p: ?*c.WasmTrap) callconv(.c) ?*c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_trap(p: ?*c.WasmRef) callconv(.c) ?*c.WasmTrap {
    return @ptrCast(refAsKind(p, .trap));
}
pub export fn wasm_trap_as_ref_const(p: ?*const c.WasmTrap) callconv(.c) ?*const c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_trap_const(p: ?*const c.WasmRef) callconv(.c) ?*const c.WasmTrap {
    return @ptrCast(refAsKindConst(p, .trap));
}

// foreign
pub export fn wasm_foreign_delete(p: ?*c.WasmForeign) callconv(.c) void {
    refDelete(p);
}
pub export fn wasm_foreign_copy(p: ?*const c.WasmForeign) callconv(.c) ?*c.WasmForeign {
    return @ptrCast(refCopy(p));
}
pub export fn wasm_foreign_same(a: ?*const c.WasmForeign, b: ?*const c.WasmForeign) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_foreign_get_host_info(p: ?*const c.WasmForeign) callconv(.c) ?*anyopaque {
    return refGetHostInfo(p);
}
pub export fn wasm_foreign_set_host_info(p: ?*c.WasmForeign, i: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(p, i);
}
pub export fn wasm_foreign_set_host_info_with_finalizer(p: ?*c.WasmForeign, i: ?*anyopaque, f: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(p, i, f);
}
pub export fn wasm_foreign_as_ref(p: ?*c.WasmForeign) callconv(.c) ?*c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_foreign(p: ?*c.WasmRef) callconv(.c) ?*c.WasmForeign {
    return @ptrCast(refAsKind(p, .foreign));
}
pub export fn wasm_foreign_as_ref_const(p: ?*const c.WasmForeign) callconv(.c) ?*const c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_foreign_const(p: ?*const c.WasmRef) callconv(.c) ?*const c.WasmForeign {
    return @ptrCast(refAsKindConst(p, .foreign));
}

// module
pub export fn wasm_module_delete(p: ?*c.WasmModule) callconv(.c) void {
    refDelete(p);
}
pub export fn wasm_module_copy(p: ?*const c.WasmModule) callconv(.c) ?*c.WasmModule {
    return @ptrCast(refCopy(p));
}
pub export fn wasm_module_same(a: ?*const c.WasmModule, b: ?*const c.WasmModule) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_module_get_host_info(p: ?*const c.WasmModule) callconv(.c) ?*anyopaque {
    return refGetHostInfo(p);
}
pub export fn wasm_module_set_host_info(p: ?*c.WasmModule, i: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(p, i);
}
pub export fn wasm_module_set_host_info_with_finalizer(p: ?*c.WasmModule, i: ?*anyopaque, f: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(p, i, f);
}
pub export fn wasm_module_as_ref(p: ?*c.WasmModule) callconv(.c) ?*c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_module(p: ?*c.WasmRef) callconv(.c) ?*c.WasmModule {
    return @ptrCast(refAsKind(p, .module));
}
pub export fn wasm_module_as_ref_const(p: ?*const c.WasmModule) callconv(.c) ?*const c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_module_const(p: ?*const c.WasmRef) callconv(.c) ?*const c.WasmModule {
    return @ptrCast(refAsKindConst(p, .module));
}

// func
pub export fn wasm_func_delete(p: ?*c.WasmFunc) callconv(.c) void {
    refDelete(p);
}
pub export fn wasm_func_copy(p: ?*const c.WasmFunc) callconv(.c) ?*c.WasmFunc {
    return @ptrCast(refCopy(p));
}
pub export fn wasm_func_same(a: ?*const c.WasmFunc, b: ?*const c.WasmFunc) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_func_get_host_info(p: ?*const c.WasmFunc) callconv(.c) ?*anyopaque {
    return refGetHostInfo(p);
}
pub export fn wasm_func_set_host_info(p: ?*c.WasmFunc, i: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(p, i);
}
pub export fn wasm_func_set_host_info_with_finalizer(p: ?*c.WasmFunc, i: ?*anyopaque, f: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(p, i, f);
}
pub export fn wasm_func_as_ref(p: ?*c.WasmFunc) callconv(.c) ?*c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_func(p: ?*c.WasmRef) callconv(.c) ?*c.WasmFunc {
    return @ptrCast(refAsKind(p, .func));
}
pub export fn wasm_func_as_ref_const(p: ?*const c.WasmFunc) callconv(.c) ?*const c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_func_const(p: ?*const c.WasmRef) callconv(.c) ?*const c.WasmFunc {
    return @ptrCast(refAsKindConst(p, .func));
}

// global
pub export fn wasm_global_delete(p: ?*c.WasmGlobal) callconv(.c) void {
    refDelete(p);
}
pub export fn wasm_global_copy(p: ?*const c.WasmGlobal) callconv(.c) ?*c.WasmGlobal {
    return @ptrCast(refCopy(p));
}
pub export fn wasm_global_same(a: ?*const c.WasmGlobal, b: ?*const c.WasmGlobal) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_global_get_host_info(p: ?*const c.WasmGlobal) callconv(.c) ?*anyopaque {
    return refGetHostInfo(p);
}
pub export fn wasm_global_set_host_info(p: ?*c.WasmGlobal, i: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(p, i);
}
pub export fn wasm_global_set_host_info_with_finalizer(p: ?*c.WasmGlobal, i: ?*anyopaque, f: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(p, i, f);
}
pub export fn wasm_global_as_ref(p: ?*c.WasmGlobal) callconv(.c) ?*c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_global(p: ?*c.WasmRef) callconv(.c) ?*c.WasmGlobal {
    return @ptrCast(refAsKind(p, .global));
}
pub export fn wasm_global_as_ref_const(p: ?*const c.WasmGlobal) callconv(.c) ?*const c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_global_const(p: ?*const c.WasmRef) callconv(.c) ?*const c.WasmGlobal {
    return @ptrCast(refAsKindConst(p, .global));
}

// table
pub export fn wasm_table_delete(p: ?*c.WasmTable) callconv(.c) void {
    refDelete(p);
}
pub export fn wasm_table_copy(p: ?*const c.WasmTable) callconv(.c) ?*c.WasmTable {
    return @ptrCast(refCopy(p));
}
pub export fn wasm_table_same(a: ?*const c.WasmTable, b: ?*const c.WasmTable) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_table_get_host_info(p: ?*const c.WasmTable) callconv(.c) ?*anyopaque {
    return refGetHostInfo(p);
}
pub export fn wasm_table_set_host_info(p: ?*c.WasmTable, i: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(p, i);
}
pub export fn wasm_table_set_host_info_with_finalizer(p: ?*c.WasmTable, i: ?*anyopaque, f: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(p, i, f);
}
pub export fn wasm_table_as_ref(p: ?*c.WasmTable) callconv(.c) ?*c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_table(p: ?*c.WasmRef) callconv(.c) ?*c.WasmTable {
    return @ptrCast(refAsKind(p, .table));
}
pub export fn wasm_table_as_ref_const(p: ?*const c.WasmTable) callconv(.c) ?*const c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_table_const(p: ?*const c.WasmRef) callconv(.c) ?*const c.WasmTable {
    return @ptrCast(refAsKindConst(p, .table));
}

// memory
pub export fn wasm_memory_delete(p: ?*c.WasmMemory) callconv(.c) void {
    refDelete(p);
}
pub export fn wasm_memory_copy(p: ?*const c.WasmMemory) callconv(.c) ?*c.WasmMemory {
    return @ptrCast(refCopy(p));
}
pub export fn wasm_memory_same(a: ?*const c.WasmMemory, b: ?*const c.WasmMemory) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_memory_get_host_info(p: ?*const c.WasmMemory) callconv(.c) ?*anyopaque {
    return refGetHostInfo(p);
}
pub export fn wasm_memory_set_host_info(p: ?*c.WasmMemory, i: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(p, i);
}
pub export fn wasm_memory_set_host_info_with_finalizer(p: ?*c.WasmMemory, i: ?*anyopaque, f: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(p, i, f);
}
pub export fn wasm_memory_as_ref(p: ?*c.WasmMemory) callconv(.c) ?*c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_memory(p: ?*c.WasmRef) callconv(.c) ?*c.WasmMemory {
    return @ptrCast(refAsKind(p, .memory));
}
pub export fn wasm_memory_as_ref_const(p: ?*const c.WasmMemory) callconv(.c) ?*const c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_memory_const(p: ?*const c.WasmRef) callconv(.c) ?*const c.WasmMemory {
    return @ptrCast(refAsKindConst(p, .memory));
}

// extern (polymorphic over func / global / table / memory)
pub export fn wasm_extern_delete(p: ?*c.WasmExtern) callconv(.c) void {
    refDelete(p);
}
pub export fn wasm_extern_copy(p: ?*const c.WasmExtern) callconv(.c) ?*c.WasmExtern {
    return @ptrCast(refCopy(p));
}
pub export fn wasm_extern_same(a: ?*const c.WasmExtern, b: ?*const c.WasmExtern) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_extern_get_host_info(p: ?*const c.WasmExtern) callconv(.c) ?*anyopaque {
    return refGetHostInfo(p);
}
pub export fn wasm_extern_set_host_info(p: ?*c.WasmExtern, i: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(p, i);
}
pub export fn wasm_extern_set_host_info_with_finalizer(p: ?*c.WasmExtern, i: ?*anyopaque, f: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(p, i, f);
}
pub export fn wasm_extern_as_ref(p: ?*c.WasmExtern) callconv(.c) ?*c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_extern(p: ?*c.WasmRef) callconv(.c) ?*c.WasmExtern {
    const hdr: *c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    if (!hdr.kind.isExtern()) return null;
    return @ptrCast(hdr);
}
pub export fn wasm_extern_as_ref_const(p: ?*const c.WasmExtern) callconv(.c) ?*const c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_extern_const(p: ?*const c.WasmRef) callconv(.c) ?*const c.WasmExtern {
    const hdr: *const c.RefHeader = @ptrCast(@alignCast(p orelse return null));
    if (!hdr.kind.isExtern()) return null;
    return @ptrCast(hdr);
}

// instance
pub export fn wasm_instance_delete(p: ?*c.WasmInstance) callconv(.c) void {
    refDelete(p);
}
pub export fn wasm_instance_copy(p: ?*const c.WasmInstance) callconv(.c) ?*c.WasmInstance {
    return @ptrCast(refCopy(p));
}
pub export fn wasm_instance_same(a: ?*const c.WasmInstance, b: ?*const c.WasmInstance) callconv(.c) bool {
    return refSame(a, b);
}
pub export fn wasm_instance_get_host_info(p: ?*const c.WasmInstance) callconv(.c) ?*anyopaque {
    return refGetHostInfo(p);
}
pub export fn wasm_instance_set_host_info(p: ?*c.WasmInstance, i: ?*anyopaque) callconv(.c) void {
    refSetHostInfo(p, i);
}
pub export fn wasm_instance_set_host_info_with_finalizer(p: ?*c.WasmInstance, i: ?*anyopaque, f: ?c.WasmFinalizer) callconv(.c) void {
    refSetHostInfoWithFinalizer(p, i, f);
}
pub export fn wasm_instance_as_ref(p: ?*c.WasmInstance) callconv(.c) ?*c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_instance(p: ?*c.WasmRef) callconv(.c) ?*c.WasmInstance {
    return @ptrCast(refAsKind(p, .instance));
}
pub export fn wasm_instance_as_ref_const(p: ?*const c.WasmInstance) callconv(.c) ?*const c.WasmRef {
    return @ptrCast(p);
}
pub export fn wasm_ref_as_instance_const(p: ?*const c.WasmRef) callconv(.c) ?*const c.WasmInstance {
    return @ptrCast(refAsKindConst(p, .instance));
}
