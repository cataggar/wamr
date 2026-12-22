//! Vector helpers and all `wasm_*_vec_*` C API exports defined by `wasm.h`.

const std = @import("std");
const c = @import("c_types.zig");
const refs = @import("refs.zig");
const ty = @import("types.zig");

const alloc = c.allocator;

// ---------------------------------------------------------------------------
// Generic vector implementation for owned-pointer vectors
// ---------------------------------------------------------------------------

fn PtrVecOps(
    comptime T: type,
    comptime copyElem: *const fn (?*const T) callconv(.c) ?*T,
    comptime deleteElem: *const fn (?*T) callconv(.c) void,
) type {
    const Vec = c.PtrVec(T);
    return struct {
        pub fn newEmpty(out: ?*Vec) void {
            const dst = out orelse return;
            dst.* = .{ .size = 0, .data = null };
        }

        pub fn newUninitialized(out: ?*Vec, size: usize) void {
            const dst = out orelse return;
            if (size == 0) {
                dst.* = .{ .size = 0, .data = null };
                return;
            }
            const buf = alloc().alloc(?*T, size) catch {
                dst.* = .{ .size = 0, .data = null };
                return;
            };
            @memset(buf, null);
            dst.* = .{ .size = size, .data = buf.ptr };
        }

        pub fn newFrom(out: ?*Vec, size: usize, src: ?[*]const ?*T) void {
            const dst = out orelse return;
            if (size == 0 or src == null) {
                dst.* = .{ .size = 0, .data = null };
                return;
            }
            const buf = alloc().alloc(?*T, size) catch {
                dst.* = .{ .size = 0, .data = null };
                return;
            };
            @memcpy(buf, src.?[0..size]);
            dst.* = .{ .size = size, .data = buf.ptr };
        }

        pub fn copy(out: ?*Vec, src_opt: ?*const Vec) void {
            const dst = out orelse return;
            dst.* = .{ .size = 0, .data = null };
            const src = src_opt orelse return;
            if (src.size == 0 or src.data == null) return;
            const buf = alloc().alloc(?*T, src.size) catch return;
            var initialized: usize = 0;
            errdefer {
                for (buf[0..initialized]) |elem| deleteElem(elem);
                alloc().free(buf);
            }
            for (src.data.?[0..src.size], 0..) |elem, i| {
                buf[i] = if (elem != null) copyElem(elem) else null;
                initialized += 1;
            }
            dst.* = .{ .size = src.size, .data = buf.ptr };
        }

        pub fn delete(vec_opt: ?*Vec) void {
            const vec = vec_opt orelse return;
            if (vec.data) |ptr| {
                for (ptr[0..vec.size]) |elem| {
                    if (elem != null) deleteElem(elem);
                }
                if (vec.size > 0) alloc().free(ptr[0..vec.size]);
            }
            vec.* = .{ .size = 0, .data = null };
        }
    };
}

// ---------------------------------------------------------------------------
// Byte vector (`wasm_byte_vec_*` / `wasm_name_*`)
// ---------------------------------------------------------------------------

pub export fn wasm_byte_vec_new_empty(out: ?*c.WasmByteVec) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{ .size = 0, .data = null };
}

pub export fn wasm_byte_vec_new_uninitialized(out: ?*c.WasmByteVec, size: usize) callconv(.c) void {
    const dst = out orelse return;
    if (size == 0) {
        dst.* = .{ .size = 0, .data = null };
        return;
    }
    const buf = alloc().alloc(u8, size) catch {
        dst.* = .{ .size = 0, .data = null };
        return;
    };
    @memset(buf, 0);
    dst.* = .{ .size = size, .data = buf.ptr };
}

pub export fn wasm_byte_vec_new(out: ?*c.WasmByteVec, size: usize, src: ?[*]const u8) callconv(.c) void {
    const dst = out orelse return;
    if (size == 0 or src == null) {
        dst.* = .{ .size = 0, .data = null };
        return;
    }
    const buf = alloc().alloc(u8, size) catch {
        dst.* = .{ .size = 0, .data = null };
        return;
    };
    @memcpy(buf, src.?[0..size]);
    dst.* = .{ .size = size, .data = buf.ptr };
}

pub export fn wasm_byte_vec_copy(out: ?*c.WasmByteVec, src_opt: ?*const c.WasmByteVec) callconv(.c) void {
    const dst = out orelse return;
    const src = src_opt orelse {
        dst.* = .{ .size = 0, .data = null };
        return;
    };
    wasm_byte_vec_new(dst, src.size, src.data);
}

pub export fn wasm_byte_vec_delete(vec_opt: ?*c.WasmByteVec) callconv(.c) void {
    const vec = vec_opt orelse return;
    if (vec.data) |ptr| {
        if (vec.size > 0) alloc().free(ptr[0..vec.size]);
    }
    vec.* = .{ .size = 0, .data = null };
}

// ---------------------------------------------------------------------------
// Val vector (`wasm_val_vec_*`)
// ---------------------------------------------------------------------------

pub export fn wasm_val_vec_new_empty(out: ?*c.WasmValVec) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{ .size = 0, .data = null };
}

pub export fn wasm_val_vec_new_uninitialized(out: ?*c.WasmValVec, size: usize) callconv(.c) void {
    const dst = out orelse return;
    if (size == 0) {
        dst.* = .{ .size = 0, .data = null };
        return;
    }
    const buf = alloc().alloc(c.WasmVal, size) catch {
        dst.* = .{ .size = 0, .data = null };
        return;
    };
    @memset(buf, c.WasmVal{});
    dst.* = .{ .size = size, .data = buf.ptr };
}

pub export fn wasm_val_vec_new(out: ?*c.WasmValVec, size: usize, src: ?[*]const c.WasmVal) callconv(.c) void {
    const dst = out orelse return;
    if (size == 0 or src == null) {
        dst.* = .{ .size = 0, .data = null };
        return;
    }
    const buf = alloc().alloc(c.WasmVal, size) catch {
        dst.* = .{ .size = 0, .data = null };
        return;
    };
    @memcpy(buf, src.?[0..size]);
    dst.* = .{ .size = size, .data = buf.ptr };
}

pub export fn wasm_val_vec_copy(out: ?*c.WasmValVec, src_opt: ?*const c.WasmValVec) callconv(.c) void {
    const dst = out orelse return;
    dst.* = .{ .size = 0, .data = null };
    const src = src_opt orelse return;
    if (src.size == 0 or src.data == null) return;
    const buf = alloc().alloc(c.WasmVal, src.size) catch return;
    for (src.data.?[0..src.size], 0..) |*v, i| {
        refs.wasm_val_copy(&buf[i], v);
    }
    dst.* = .{ .size = src.size, .data = buf.ptr };
}

pub export fn wasm_val_vec_delete(vec_opt: ?*c.WasmValVec) callconv(.c) void {
    const vec = vec_opt orelse return;
    if (vec.data) |ptr| {
        for (ptr[0..vec.size]) |*v| {
            refs.wasm_val_delete(v);
        }
        if (vec.size > 0) alloc().free(ptr[0..vec.size]);
    }
    vec.* = .{ .size = 0, .data = null };
}

// ---------------------------------------------------------------------------
// Pointer vectors
// ---------------------------------------------------------------------------

const ValtypeVecOps = PtrVecOps(c.WasmValtype, ty.wasm_valtype_copy, ty.wasm_valtype_delete);
pub export fn wasm_valtype_vec_new_empty(o: ?*c.WasmValtypeVec) callconv(.c) void {
    ValtypeVecOps.newEmpty(o);
}
pub export fn wasm_valtype_vec_new_uninitialized(o: ?*c.WasmValtypeVec, n: usize) callconv(.c) void {
    ValtypeVecOps.newUninitialized(o, n);
}
pub export fn wasm_valtype_vec_new(o: ?*c.WasmValtypeVec, n: usize, s: ?[*]const ?*c.WasmValtype) callconv(.c) void {
    ValtypeVecOps.newFrom(o, n, s);
}
pub export fn wasm_valtype_vec_copy(o: ?*c.WasmValtypeVec, s: ?*const c.WasmValtypeVec) callconv(.c) void {
    ValtypeVecOps.copy(o, s);
}
pub export fn wasm_valtype_vec_delete(v: ?*c.WasmValtypeVec) callconv(.c) void {
    ValtypeVecOps.delete(v);
}

const FunctypeVecOps = PtrVecOps(c.WasmFunctype, ty.wasm_functype_copy, ty.wasm_functype_delete);
pub export fn wasm_functype_vec_new_empty(o: ?*c.WasmFunctypeVec) callconv(.c) void {
    FunctypeVecOps.newEmpty(o);
}
pub export fn wasm_functype_vec_new_uninitialized(o: ?*c.WasmFunctypeVec, n: usize) callconv(.c) void {
    FunctypeVecOps.newUninitialized(o, n);
}
pub export fn wasm_functype_vec_new(o: ?*c.WasmFunctypeVec, n: usize, s: ?[*]const ?*c.WasmFunctype) callconv(.c) void {
    FunctypeVecOps.newFrom(o, n, s);
}
pub export fn wasm_functype_vec_copy(o: ?*c.WasmFunctypeVec, s: ?*const c.WasmFunctypeVec) callconv(.c) void {
    FunctypeVecOps.copy(o, s);
}
pub export fn wasm_functype_vec_delete(v: ?*c.WasmFunctypeVec) callconv(.c) void {
    FunctypeVecOps.delete(v);
}

const GlobaltypeVecOps = PtrVecOps(c.WasmGlobaltype, ty.wasm_globaltype_copy, ty.wasm_globaltype_delete);
pub export fn wasm_globaltype_vec_new_empty(o: ?*c.WasmGlobaltypeVec) callconv(.c) void {
    GlobaltypeVecOps.newEmpty(o);
}
pub export fn wasm_globaltype_vec_new_uninitialized(o: ?*c.WasmGlobaltypeVec, n: usize) callconv(.c) void {
    GlobaltypeVecOps.newUninitialized(o, n);
}
pub export fn wasm_globaltype_vec_new(o: ?*c.WasmGlobaltypeVec, n: usize, s: ?[*]const ?*c.WasmGlobaltype) callconv(.c) void {
    GlobaltypeVecOps.newFrom(o, n, s);
}
pub export fn wasm_globaltype_vec_copy(o: ?*c.WasmGlobaltypeVec, s: ?*const c.WasmGlobaltypeVec) callconv(.c) void {
    GlobaltypeVecOps.copy(o, s);
}
pub export fn wasm_globaltype_vec_delete(v: ?*c.WasmGlobaltypeVec) callconv(.c) void {
    GlobaltypeVecOps.delete(v);
}

const TabletypeVecOps = PtrVecOps(c.WasmTabletype, ty.wasm_tabletype_copy, ty.wasm_tabletype_delete);
pub export fn wasm_tabletype_vec_new_empty(o: ?*c.WasmTabletypeVec) callconv(.c) void {
    TabletypeVecOps.newEmpty(o);
}
pub export fn wasm_tabletype_vec_new_uninitialized(o: ?*c.WasmTabletypeVec, n: usize) callconv(.c) void {
    TabletypeVecOps.newUninitialized(o, n);
}
pub export fn wasm_tabletype_vec_new(o: ?*c.WasmTabletypeVec, n: usize, s: ?[*]const ?*c.WasmTabletype) callconv(.c) void {
    TabletypeVecOps.newFrom(o, n, s);
}
pub export fn wasm_tabletype_vec_copy(o: ?*c.WasmTabletypeVec, s: ?*const c.WasmTabletypeVec) callconv(.c) void {
    TabletypeVecOps.copy(o, s);
}
pub export fn wasm_tabletype_vec_delete(v: ?*c.WasmTabletypeVec) callconv(.c) void {
    TabletypeVecOps.delete(v);
}

const MemorytypeVecOps = PtrVecOps(c.WasmMemorytype, ty.wasm_memorytype_copy, ty.wasm_memorytype_delete);
pub export fn wasm_memorytype_vec_new_empty(o: ?*c.WasmMemorytypeVec) callconv(.c) void {
    MemorytypeVecOps.newEmpty(o);
}
pub export fn wasm_memorytype_vec_new_uninitialized(o: ?*c.WasmMemorytypeVec, n: usize) callconv(.c) void {
    MemorytypeVecOps.newUninitialized(o, n);
}
pub export fn wasm_memorytype_vec_new(o: ?*c.WasmMemorytypeVec, n: usize, s: ?[*]const ?*c.WasmMemorytype) callconv(.c) void {
    MemorytypeVecOps.newFrom(o, n, s);
}
pub export fn wasm_memorytype_vec_copy(o: ?*c.WasmMemorytypeVec, s: ?*const c.WasmMemorytypeVec) callconv(.c) void {
    MemorytypeVecOps.copy(o, s);
}
pub export fn wasm_memorytype_vec_delete(v: ?*c.WasmMemorytypeVec) callconv(.c) void {
    MemorytypeVecOps.delete(v);
}

const TagtypeVecOps = PtrVecOps(c.WasmTagtype, ty.wasm_tagtype_copy, ty.wasm_tagtype_delete);
pub export fn wasm_tagtype_vec_new_empty(o: ?*c.WasmTagtypeVec) callconv(.c) void {
    TagtypeVecOps.newEmpty(o);
}
pub export fn wasm_tagtype_vec_new_uninitialized(o: ?*c.WasmTagtypeVec, n: usize) callconv(.c) void {
    TagtypeVecOps.newUninitialized(o, n);
}
pub export fn wasm_tagtype_vec_new(o: ?*c.WasmTagtypeVec, n: usize, s: ?[*]const ?*c.WasmTagtype) callconv(.c) void {
    TagtypeVecOps.newFrom(o, n, s);
}
pub export fn wasm_tagtype_vec_copy(o: ?*c.WasmTagtypeVec, s: ?*const c.WasmTagtypeVec) callconv(.c) void {
    TagtypeVecOps.copy(o, s);
}
pub export fn wasm_tagtype_vec_delete(v: ?*c.WasmTagtypeVec) callconv(.c) void {
    TagtypeVecOps.delete(v);
}

const ExterntypeVecOps = PtrVecOps(c.WasmExterntype, ty.wasm_externtype_copy, ty.wasm_externtype_delete);
pub export fn wasm_externtype_vec_new_empty(o: ?*c.WasmExterntypeVec) callconv(.c) void {
    ExterntypeVecOps.newEmpty(o);
}
pub export fn wasm_externtype_vec_new_uninitialized(o: ?*c.WasmExterntypeVec, n: usize) callconv(.c) void {
    ExterntypeVecOps.newUninitialized(o, n);
}
pub export fn wasm_externtype_vec_new(o: ?*c.WasmExterntypeVec, n: usize, s: ?[*]const ?*c.WasmExterntype) callconv(.c) void {
    ExterntypeVecOps.newFrom(o, n, s);
}
pub export fn wasm_externtype_vec_copy(o: ?*c.WasmExterntypeVec, s: ?*const c.WasmExterntypeVec) callconv(.c) void {
    ExterntypeVecOps.copy(o, s);
}
pub export fn wasm_externtype_vec_delete(v: ?*c.WasmExterntypeVec) callconv(.c) void {
    ExterntypeVecOps.delete(v);
}

const ImporttypeVecOps = PtrVecOps(c.WasmImporttype, ty.wasm_importtype_copy, ty.wasm_importtype_delete);
pub export fn wasm_importtype_vec_new_empty(o: ?*c.WasmImporttypeVec) callconv(.c) void {
    ImporttypeVecOps.newEmpty(o);
}
pub export fn wasm_importtype_vec_new_uninitialized(o: ?*c.WasmImporttypeVec, n: usize) callconv(.c) void {
    ImporttypeVecOps.newUninitialized(o, n);
}
pub export fn wasm_importtype_vec_new(o: ?*c.WasmImporttypeVec, n: usize, s: ?[*]const ?*c.WasmImporttype) callconv(.c) void {
    ImporttypeVecOps.newFrom(o, n, s);
}
pub export fn wasm_importtype_vec_copy(o: ?*c.WasmImporttypeVec, s: ?*const c.WasmImporttypeVec) callconv(.c) void {
    ImporttypeVecOps.copy(o, s);
}
pub export fn wasm_importtype_vec_delete(v: ?*c.WasmImporttypeVec) callconv(.c) void {
    ImporttypeVecOps.delete(v);
}

const ExporttypeVecOps = PtrVecOps(c.WasmExporttype, ty.wasm_exporttype_copy, ty.wasm_exporttype_delete);
pub export fn wasm_exporttype_vec_new_empty(o: ?*c.WasmExporttypeVec) callconv(.c) void {
    ExporttypeVecOps.newEmpty(o);
}
pub export fn wasm_exporttype_vec_new_uninitialized(o: ?*c.WasmExporttypeVec, n: usize) callconv(.c) void {
    ExporttypeVecOps.newUninitialized(o, n);
}
pub export fn wasm_exporttype_vec_new(o: ?*c.WasmExporttypeVec, n: usize, s: ?[*]const ?*c.WasmExporttype) callconv(.c) void {
    ExporttypeVecOps.newFrom(o, n, s);
}
pub export fn wasm_exporttype_vec_copy(o: ?*c.WasmExporttypeVec, s: ?*const c.WasmExporttypeVec) callconv(.c) void {
    ExporttypeVecOps.copy(o, s);
}
pub export fn wasm_exporttype_vec_delete(v: ?*c.WasmExporttypeVec) callconv(.c) void {
    ExporttypeVecOps.delete(v);
}

const ExternVecOps = PtrVecOps(c.WasmExtern, refs.wasm_extern_copy, refs.wasm_extern_delete);
pub export fn wasm_extern_vec_new_empty(o: ?*c.WasmExternVec) callconv(.c) void {
    ExternVecOps.newEmpty(o);
}
pub export fn wasm_extern_vec_new_uninitialized(o: ?*c.WasmExternVec, n: usize) callconv(.c) void {
    ExternVecOps.newUninitialized(o, n);
}
pub export fn wasm_extern_vec_new(o: ?*c.WasmExternVec, n: usize, s: ?[*]const ?*c.WasmExtern) callconv(.c) void {
    ExternVecOps.newFrom(o, n, s);
}
pub export fn wasm_extern_vec_copy(o: ?*c.WasmExternVec, s: ?*const c.WasmExternVec) callconv(.c) void {
    ExternVecOps.copy(o, s);
}
pub export fn wasm_extern_vec_delete(v: ?*c.WasmExternVec) callconv(.c) void {
    ExternVecOps.delete(v);
}

const FrameVecOps = PtrVecOps(c.WasmFrame, refs.wasm_frame_copy, refs.wasm_frame_delete);
pub export fn wasm_frame_vec_new_empty(o: ?*c.WasmFrameVec) callconv(.c) void {
    FrameVecOps.newEmpty(o);
}
pub export fn wasm_frame_vec_new_uninitialized(o: ?*c.WasmFrameVec, n: usize) callconv(.c) void {
    FrameVecOps.newUninitialized(o, n);
}
pub export fn wasm_frame_vec_new(o: ?*c.WasmFrameVec, n: usize, s: ?[*]const ?*c.WasmFrame) callconv(.c) void {
    FrameVecOps.newFrom(o, n, s);
}
pub export fn wasm_frame_vec_copy(o: ?*c.WasmFrameVec, s: ?*const c.WasmFrameVec) callconv(.c) void {
    FrameVecOps.copy(o, s);
}
pub export fn wasm_frame_vec_delete(v: ?*c.WasmFrameVec) callconv(.c) void {
    FrameVecOps.delete(v);
}
