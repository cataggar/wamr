//! Type representations for `wasm.h`: valtype, functype, globaltype,
//! tabletype, memorytype, tagtype, externtype, importtype, exporttype.

const std = @import("std");
const c = @import("c_types.zig");
const core_types = @import("../../runtime/common/types.zig");

const alloc = c.allocator;

// ---------------------------------------------------------------------------
// ValTypeObj
// ---------------------------------------------------------------------------

pub const ValTypeObj = struct {
    kind: u8,

    pub fn create(kind: u8) ?*ValTypeObj {
        if (c.WasmValKind.fromByte(kind) == null) return null;
        const obj = alloc().create(ValTypeObj) catch return null;
        obj.* = .{ .kind = kind };
        return obj;
    }

    pub fn createFromCore(vt: core_types.ValType) ?*ValTypeObj {
        const k = c.WasmValKind.fromCore(vt) orelse return null;
        return create(@backingInt(k));
    }

    pub fn copy(self: *const ValTypeObj) ?*ValTypeObj {
        return create(self.kind);
    }

    pub fn destroy(self: *ValTypeObj) void {
        alloc().destroy(self);
    }

    pub fn asC(self: *ValTypeObj) *c.WasmValtype {
        return @ptrCast(self);
    }

    pub fn fromC(ptr: ?*c.WasmValtype) ?*ValTypeObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmValtype) ?*const ValTypeObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }
};

// ---------------------------------------------------------------------------
// Internal helpers for valtype vecs & byte vecs owned by type objects
// ---------------------------------------------------------------------------

fn freeValtypeVec(vec: *c.WasmValtypeVec) void {
    if (vec.data) |ptr| {
        for (ptr[0..vec.size]) |maybe_vt| {
            if (maybe_vt) |vt| ValTypeObj.fromC(vt).?.destroy();
        }
        alloc().free(ptr[0..vec.size]);
    }
    vec.* = .{};
}

fn cloneValtypeVec(src: c.WasmValtypeVec) ?c.WasmValtypeVec {
    if (src.size == 0) return .{};
    const src_data = src.data orelse return .{};
    const buf = alloc().alloc(?*c.WasmValtype, src.size) catch return null;
    var initialized: usize = 0;
    errdefer {
        for (buf[0..initialized]) |maybe_vt| {
            if (maybe_vt) |vt| ValTypeObj.fromC(vt).?.destroy();
        }
        alloc().free(buf);
    }
    for (0..src.size) |i| {
        if (src_data[i]) |vt| {
            const dup = ValTypeObj.fromCConst(vt).?.copy() orelse return null;
            buf[i] = dup.asC();
        } else {
            buf[i] = null;
        }
        initialized += 1;
    }
    return .{ .size = src.size, .data = buf.ptr };
}

fn valtypeVecFromCore(vts: []const core_types.ValType) ?c.WasmValtypeVec {
    if (vts.len == 0) return .{};
    const buf = alloc().alloc(?*c.WasmValtype, vts.len) catch return null;
    var initialized: usize = 0;
    errdefer {
        for (buf[0..initialized]) |maybe_vt| {
            if (maybe_vt) |vt| ValTypeObj.fromC(vt).?.destroy();
        }
        alloc().free(buf);
    }
    for (vts, 0..) |vt, i| {
        const obj = ValTypeObj.createFromCore(vt) orelse ValTypeObj.create(@backingInt(c.WasmValKind.externref)) orelse return null;
        buf[i] = obj.asC();
        initialized += 1;
    }
    return .{ .size = vts.len, .data = buf.ptr };
}

fn freeByteVec(vec: *c.WasmByteVec) void {
    if (vec.data) |ptr| {
        if (vec.size > 0) alloc().free(ptr[0..vec.size]);
    }
    vec.* = .{};
}

pub fn cloneBytesToVec(bytes: []const u8) ?c.WasmByteVec {
    if (bytes.len == 0) return .{};
    const buf = alloc().dupe(u8, bytes) catch return null;
    return .{ .size = buf.len, .data = buf.ptr };
}

// ---------------------------------------------------------------------------
// Unified ExternTypeObj (backs functype, globaltype, tabletype, memorytype,
// tagtype, and externtype so zero-cost `as_externtype` / `externtype_as_*`
// casts preserve exact C pointer identity and ownership semantics).
// ---------------------------------------------------------------------------

pub const ExternTypeObj = struct {
    kind: c.WasmExternKind,
    payload: Payload,

    pub const FuncData = struct {
        params: c.WasmValtypeVec,
        results: c.WasmValtypeVec,
    };

    pub const GlobalData = struct {
        content: *ValTypeObj,
        mutability: u8,
    };

    pub const TableData = struct {
        element: *ValTypeObj,
        limits: c.WasmLimits,
    };

    pub const MemoryData = struct {
        limits: c.WasmLimits,
    };

    pub const TagData = struct {
        functype: *ExternTypeObj,
    };

    pub const Payload = union {
        func: FuncData,
        global: GlobalData,
        table: TableData,
        memory: MemoryData,
        tag: TagData,
    };

    pub fn createFunc(params: c.WasmValtypeVec, results: c.WasmValtypeVec) ?*ExternTypeObj {
        const obj = alloc().create(ExternTypeObj) catch return null;
        obj.* = .{
            .kind = .func,
            .payload = .{ .func = .{ .params = params, .results = results } },
        };
        return obj;
    }

    pub fn createFuncFromSlices(params: []const core_types.ValType, results: []const core_types.ValType) ?*ExternTypeObj {
        var p = valtypeVecFromCore(params) orelse return null;
        var r = valtypeVecFromCore(results) orelse {
            freeValtypeVec(&p);
            return null;
        };
        return createFunc(p, r) orelse {
            freeValtypeVec(&p);
            freeValtypeVec(&r);
            return null;
        };
    }

    pub fn createGlobal(content: *ValTypeObj, mutability: u8) ?*ExternTypeObj {
        const obj = alloc().create(ExternTypeObj) catch return null;
        obj.* = .{
            .kind = .global,
            .payload = .{ .global = .{ .content = content, .mutability = mutability } },
        };
        return obj;
    }

    pub fn createGlobalFromCore(gt: core_types.GlobalType) ?*ExternTypeObj {
        const content = ValTypeObj.createFromCore(gt.val_type) orelse return null;
        const mut_byte: u8 = if (gt.mutability == .mutable)
            @backingInt(c.WasmMutability.@"var")
        else
            @backingInt(c.WasmMutability.@"const");
        return createGlobal(content, mut_byte) orelse {
            content.destroy();
            return null;
        };
    }

    pub fn createTable(element: *ValTypeObj, limits: c.WasmLimits) ?*ExternTypeObj {
        const obj = alloc().create(ExternTypeObj) catch return null;
        obj.* = .{
            .kind = .table,
            .payload = .{ .table = .{ .element = element, .limits = limits } },
        };
        return obj;
    }

    pub fn createTableFromCore(tt: core_types.TableType) ?*ExternTypeObj {
        const elem = ValTypeObj.createFromCore(tt.elem_type) orelse return null;
        return createTable(elem, c.WasmLimits.fromCore(tt.limits)) orelse {
            elem.destroy();
            return null;
        };
    }

    pub fn createMemory(limits: c.WasmLimits) ?*ExternTypeObj {
        const obj = alloc().create(ExternTypeObj) catch return null;
        obj.* = .{
            .kind = .memory,
            .payload = .{ .memory = .{ .limits = limits } },
        };
        return obj;
    }

    pub fn createMemoryFromCore(mt: core_types.MemoryType) ?*ExternTypeObj {
        return createMemory(c.WasmLimits.fromCore(mt.limits));
    }

    pub fn createTag(ft: *ExternTypeObj) ?*ExternTypeObj {
        const obj = alloc().create(ExternTypeObj) catch return null;
        obj.* = .{
            .kind = .tag,
            .payload = .{ .tag = .{ .functype = ft } },
        };
        return obj;
    }

    pub fn copy(self: *const ExternTypeObj) ?*ExternTypeObj {
        return switch (self.kind) {
            .func => blk: {
                var p = cloneValtypeVec(self.payload.func.params) orelse return null;
                var r = cloneValtypeVec(self.payload.func.results) orelse {
                    freeValtypeVec(&p);
                    return null;
                };
                break :blk createFunc(p, r) orelse {
                    freeValtypeVec(&p);
                    freeValtypeVec(&r);
                    return null;
                };
            },
            .global => blk: {
                const content = self.payload.global.content.copy() orelse return null;
                break :blk createGlobal(content, self.payload.global.mutability) orelse {
                    content.destroy();
                    return null;
                };
            },
            .table => blk: {
                const elem = self.payload.table.element.copy() orelse return null;
                break :blk createTable(elem, self.payload.table.limits) orelse {
                    elem.destroy();
                    return null;
                };
            },
            .memory => createMemory(self.payload.memory.limits),
            .tag => blk: {
                const ft = self.payload.tag.functype.copy() orelse return null;
                break :blk createTag(ft) orelse {
                    ft.destroy();
                    return null;
                };
            },
        };
    }

    pub fn destroy(self: *ExternTypeObj) void {
        switch (self.kind) {
            .func => {
                freeValtypeVec(&self.payload.func.params);
                freeValtypeVec(&self.payload.func.results);
            },
            .global => self.payload.global.content.destroy(),
            .table => self.payload.table.element.destroy(),
            .memory => {},
            .tag => self.payload.tag.functype.destroy(),
        }
        alloc().destroy(self);
    }

    pub fn funcMatches(self: *const ExternTypeObj, params: []const core_types.ValType, results: []const core_types.ValType) bool {
        if (self.kind != .func) return false;
        const p = self.payload.func.params.slice();
        const r = self.payload.func.results.slice();
        if (p.len != params.len or r.len != results.len) return false;
        for (p, params) |maybe_vt, core_vt| {
            const vt = ValTypeObj.fromCConst(maybe_vt) orelse return false;
            const want = c.WasmValKind.fromCore(core_vt) orelse return false;
            if (vt.kind != @backingInt(want)) return false;
        }
        for (r, results) |maybe_vt, core_vt| {
            const vt = ValTypeObj.fromCConst(maybe_vt) orelse return false;
            const want = c.WasmValKind.fromCore(core_vt) orelse return false;
            if (vt.kind != @backingInt(want)) return false;
        }
        return true;
    }

    pub fn fromExtern(ptr: ?*c.WasmExterntype) ?*ExternTypeObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromExternConst(ptr: ?*const c.WasmExterntype) ?*const ExternTypeObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }
};

// ---------------------------------------------------------------------------
// ImportTypeObj & ExportTypeObj
// ---------------------------------------------------------------------------

pub const ImportTypeObj = struct {
    module_name: c.WasmByteVec,
    name: c.WasmByteVec,
    extern_type: *ExternTypeObj,

    pub fn create(mod_vec: c.WasmByteVec, name_vec: c.WasmByteVec, et: *ExternTypeObj) ?*ImportTypeObj {
        const obj = alloc().create(ImportTypeObj) catch return null;
        obj.* = .{
            .module_name = mod_vec,
            .name = name_vec,
            .extern_type = et,
        };
        return obj;
    }

    pub fn createFromSlices(mod_name: []const u8, field_name: []const u8, et: *ExternTypeObj) ?*ImportTypeObj {
        var mv = cloneBytesToVec(mod_name) orelse return null;
        var nv = cloneBytesToVec(field_name) orelse {
            freeByteVec(&mv);
            return null;
        };
        return create(mv, nv, et) orelse {
            freeByteVec(&mv);
            freeByteVec(&nv);
            return null;
        };
    }

    pub fn copy(self: *const ImportTypeObj) ?*ImportTypeObj {
        const et = self.extern_type.copy() orelse return null;
        return createFromSlices(self.module_name.slice(), self.name.slice(), et) orelse {
            et.destroy();
            return null;
        };
    }

    pub fn destroy(self: *ImportTypeObj) void {
        freeByteVec(&self.module_name);
        freeByteVec(&self.name);
        self.extern_type.destroy();
        alloc().destroy(self);
    }
};

pub const ExportTypeObj = struct {
    name: c.WasmByteVec,
    extern_type: *ExternTypeObj,

    pub fn create(name_vec: c.WasmByteVec, et: *ExternTypeObj) ?*ExportTypeObj {
        const obj = alloc().create(ExportTypeObj) catch return null;
        obj.* = .{
            .name = name_vec,
            .extern_type = et,
        };
        return obj;
    }

    pub fn createFromSlice(field_name: []const u8, et: *ExternTypeObj) ?*ExportTypeObj {
        var nv = cloneBytesToVec(field_name) orelse return null;
        return create(nv, et) orelse {
            freeByteVec(&nv);
            return null;
        };
    }

    pub fn copy(self: *const ExportTypeObj) ?*ExportTypeObj {
        const et = self.extern_type.copy() orelse return null;
        return createFromSlice(self.name.slice(), et) orelse {
            et.destroy();
            return null;
        };
    }

    pub fn destroy(self: *ExportTypeObj) void {
        freeByteVec(&self.name);
        self.extern_type.destroy();
        alloc().destroy(self);
    }
};

// ---------------------------------------------------------------------------
// Exported C API: ValType
// ---------------------------------------------------------------------------

pub export fn wasm_valtype_new(kind: u8) callconv(.c) ?*c.WasmValtype {
    const obj = ValTypeObj.create(kind) orelse return null;
    return obj.asC();
}
pub export fn wasm_valtype_delete(vt: ?*c.WasmValtype) callconv(.c) void {
    const obj = ValTypeObj.fromC(vt) orelse return;
    obj.destroy();
}
pub export fn wasm_valtype_copy(vt: ?*const c.WasmValtype) callconv(.c) ?*c.WasmValtype {
    const obj = ValTypeObj.fromCConst(vt) orelse return null;
    return (obj.copy() orelse return null).asC();
}
pub export fn wasm_valtype_kind(vt: ?*const c.WasmValtype) callconv(.c) u8 {
    const obj = ValTypeObj.fromCConst(vt) orelse return 0;
    return obj.kind;
}

// ---------------------------------------------------------------------------
// Exported C API: FuncType
// ---------------------------------------------------------------------------

pub export fn wasm_functype_new(params: ?*c.WasmValtypeVec, results: ?*c.WasmValtypeVec) callconv(.c) ?*c.WasmFunctype {
    const p = if (params) |pv| blk: {
        const moved = pv.*;
        pv.* = .{};
        break :blk moved;
    } else c.WasmValtypeVec{};
    const r = if (results) |rv| blk: {
        const moved = rv.*;
        rv.* = .{};
        break :blk moved;
    } else c.WasmValtypeVec{};
    const obj = ExternTypeObj.createFunc(p, r) orelse {
        var mp = p;
        var mr = r;
        freeValtypeVec(&mp);
        freeValtypeVec(&mr);
        return null;
    };
    return @ptrCast(obj);
}
pub export fn wasm_functype_delete(ft: ?*c.WasmFunctype) callconv(.c) void {
    const obj: *ExternTypeObj = @ptrCast(@alignCast(ft orelse return));
    obj.destroy();
}
pub export fn wasm_functype_copy(ft: ?*const c.WasmFunctype) callconv(.c) ?*c.WasmFunctype {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(ft orelse return null));
    return @ptrCast(obj.copy() orelse return null);
}
pub export fn wasm_functype_params(ft: ?*const c.WasmFunctype) callconv(.c) ?*const c.WasmValtypeVec {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(ft orelse return null));
    if (obj.kind != .func) return null;
    return &obj.payload.func.params;
}
pub export fn wasm_functype_results(ft: ?*const c.WasmFunctype) callconv(.c) ?*const c.WasmValtypeVec {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(ft orelse return null));
    if (obj.kind != .func) return null;
    return &obj.payload.func.results;
}

// ---------------------------------------------------------------------------
// Exported C API: GlobalType
// ---------------------------------------------------------------------------

pub export fn wasm_globaltype_new(vt: ?*c.WasmValtype, mutability: u8) callconv(.c) ?*c.WasmGlobaltype {
    const content = ValTypeObj.fromC(vt) orelse return null;
    const obj = ExternTypeObj.createGlobal(content, mutability) orelse {
        content.destroy();
        return null;
    };
    return @ptrCast(obj);
}
pub export fn wasm_globaltype_delete(gt: ?*c.WasmGlobaltype) callconv(.c) void {
    const obj: *ExternTypeObj = @ptrCast(@alignCast(gt orelse return));
    obj.destroy();
}
pub export fn wasm_globaltype_copy(gt: ?*const c.WasmGlobaltype) callconv(.c) ?*c.WasmGlobaltype {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(gt orelse return null));
    return @ptrCast(obj.copy() orelse return null);
}
pub export fn wasm_globaltype_content(gt: ?*const c.WasmGlobaltype) callconv(.c) ?*const c.WasmValtype {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(gt orelse return null));
    if (obj.kind != .global) return null;
    return obj.payload.global.content.asC();
}
pub export fn wasm_globaltype_mutability(gt: ?*const c.WasmGlobaltype) callconv(.c) u8 {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(gt orelse return 0));
    if (obj.kind != .global) return 0;
    return obj.payload.global.mutability;
}

// ---------------------------------------------------------------------------
// Exported C API: TableType
// ---------------------------------------------------------------------------

pub export fn wasm_tabletype_new(vt: ?*c.WasmValtype, limits: ?*const c.WasmLimits) callconv(.c) ?*c.WasmTabletype {
    const elem = ValTypeObj.fromC(vt) orelse return null;
    const lim = limits orelse {
        elem.destroy();
        return null;
    };
    const obj = ExternTypeObj.createTable(elem, lim.*) orelse {
        elem.destroy();
        return null;
    };
    return @ptrCast(obj);
}
pub export fn wasm_tabletype_delete(tt: ?*c.WasmTabletype) callconv(.c) void {
    const obj: *ExternTypeObj = @ptrCast(@alignCast(tt orelse return));
    obj.destroy();
}
pub export fn wasm_tabletype_copy(tt: ?*const c.WasmTabletype) callconv(.c) ?*c.WasmTabletype {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(tt orelse return null));
    return @ptrCast(obj.copy() orelse return null);
}
pub export fn wasm_tabletype_element(tt: ?*const c.WasmTabletype) callconv(.c) ?*const c.WasmValtype {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(tt orelse return null));
    if (obj.kind != .table) return null;
    return obj.payload.table.element.asC();
}
pub export fn wasm_tabletype_limits(tt: ?*const c.WasmTabletype) callconv(.c) ?*const c.WasmLimits {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(tt orelse return null));
    if (obj.kind != .table) return null;
    return &obj.payload.table.limits;
}

// ---------------------------------------------------------------------------
// Exported C API: MemoryType
// ---------------------------------------------------------------------------

pub export fn wasm_memorytype_new(limits: ?*const c.WasmLimits) callconv(.c) ?*c.WasmMemorytype {
    const lim = limits orelse return null;
    const obj = ExternTypeObj.createMemory(lim.*) orelse return null;
    return @ptrCast(obj);
}
pub export fn wasm_memorytype_delete(mt: ?*c.WasmMemorytype) callconv(.c) void {
    const obj: *ExternTypeObj = @ptrCast(@alignCast(mt orelse return));
    obj.destroy();
}
pub export fn wasm_memorytype_copy(mt: ?*const c.WasmMemorytype) callconv(.c) ?*c.WasmMemorytype {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(mt orelse return null));
    return @ptrCast(obj.copy() orelse return null);
}
pub export fn wasm_memorytype_limits(mt: ?*const c.WasmMemorytype) callconv(.c) ?*const c.WasmLimits {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(mt orelse return null));
    if (obj.kind != .memory) return null;
    return &obj.payload.memory.limits;
}

// ---------------------------------------------------------------------------
// Exported C API: TagType
// ---------------------------------------------------------------------------

pub export fn wasm_tagtype_new(ft: ?*c.WasmFunctype) callconv(.c) ?*c.WasmTagtype {
    const ft_obj: *ExternTypeObj = @ptrCast(@alignCast(ft orelse return null));
    const obj = ExternTypeObj.createTag(ft_obj) orelse {
        ft_obj.destroy();
        return null;
    };
    return @ptrCast(obj);
}
pub export fn wasm_tagtype_delete(tt: ?*c.WasmTagtype) callconv(.c) void {
    const obj: *ExternTypeObj = @ptrCast(@alignCast(tt orelse return));
    obj.destroy();
}
pub export fn wasm_tagtype_copy(tt: ?*const c.WasmTagtype) callconv(.c) ?*c.WasmTagtype {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(tt orelse return null));
    return @ptrCast(obj.copy() orelse return null);
}
pub export fn wasm_tagtype_functype(tt: ?*const c.WasmTagtype) callconv(.c) ?*const c.WasmFunctype {
    const obj: *const ExternTypeObj = @ptrCast(@alignCast(tt orelse return null));
    if (obj.kind != .tag) return null;
    return @ptrCast(obj.payload.tag.functype);
}

// ---------------------------------------------------------------------------
// Exported C API: ExternType and casts
// ---------------------------------------------------------------------------

pub export fn wasm_externtype_delete(et: ?*c.WasmExterntype) callconv(.c) void {
    const obj = ExternTypeObj.fromExtern(et) orelse return;
    obj.destroy();
}
pub export fn wasm_externtype_copy(et: ?*const c.WasmExterntype) callconv(.c) ?*c.WasmExterntype {
    const obj = ExternTypeObj.fromExternConst(et) orelse return null;
    return @ptrCast(obj.copy() orelse return null);
}
pub export fn wasm_externtype_kind(et: ?*const c.WasmExterntype) callconv(.c) u8 {
    const obj = ExternTypeObj.fromExternConst(et) orelse return 0;
    return @backingInt(obj.kind);
}

pub export fn wasm_functype_as_externtype(p: ?*c.WasmFunctype) callconv(.c) ?*c.WasmExterntype {
    return @ptrCast(p);
}
pub export fn wasm_globaltype_as_externtype(p: ?*c.WasmGlobaltype) callconv(.c) ?*c.WasmExterntype {
    return @ptrCast(p);
}
pub export fn wasm_tabletype_as_externtype(p: ?*c.WasmTabletype) callconv(.c) ?*c.WasmExterntype {
    return @ptrCast(p);
}
pub export fn wasm_memorytype_as_externtype(p: ?*c.WasmMemorytype) callconv(.c) ?*c.WasmExterntype {
    return @ptrCast(p);
}
pub export fn wasm_tagtype_as_externtype(p: ?*c.WasmTagtype) callconv(.c) ?*c.WasmExterntype {
    return @ptrCast(p);
}

pub export fn wasm_externtype_as_functype(p: ?*c.WasmExterntype) callconv(.c) ?*c.WasmFunctype {
    const o = ExternTypeObj.fromExtern(p) orelse return null;
    return if (o.kind == .func) @ptrCast(o) else null;
}
pub export fn wasm_externtype_as_globaltype(p: ?*c.WasmExterntype) callconv(.c) ?*c.WasmGlobaltype {
    const o = ExternTypeObj.fromExtern(p) orelse return null;
    return if (o.kind == .global) @ptrCast(o) else null;
}
pub export fn wasm_externtype_as_tabletype(p: ?*c.WasmExterntype) callconv(.c) ?*c.WasmTabletype {
    const o = ExternTypeObj.fromExtern(p) orelse return null;
    return if (o.kind == .table) @ptrCast(o) else null;
}
pub export fn wasm_externtype_as_memorytype(p: ?*c.WasmExterntype) callconv(.c) ?*c.WasmMemorytype {
    const o = ExternTypeObj.fromExtern(p) orelse return null;
    return if (o.kind == .memory) @ptrCast(o) else null;
}
pub export fn wasm_externtype_as_tagtype(p: ?*c.WasmExterntype) callconv(.c) ?*c.WasmTagtype {
    const o = ExternTypeObj.fromExtern(p) orelse return null;
    return if (o.kind == .tag) @ptrCast(o) else null;
}

pub export fn wasm_functype_as_externtype_const(p: ?*const c.WasmFunctype) callconv(.c) ?*const c.WasmExterntype {
    return @ptrCast(p);
}
pub export fn wasm_globaltype_as_externtype_const(p: ?*const c.WasmGlobaltype) callconv(.c) ?*const c.WasmExterntype {
    return @ptrCast(p);
}
pub export fn wasm_tabletype_as_externtype_const(p: ?*const c.WasmTabletype) callconv(.c) ?*const c.WasmExterntype {
    return @ptrCast(p);
}
pub export fn wasm_memorytype_as_externtype_const(p: ?*const c.WasmMemorytype) callconv(.c) ?*const c.WasmExterntype {
    return @ptrCast(p);
}
pub export fn wasm_tagtype_as_externtype_const(p: ?*const c.WasmTagtype) callconv(.c) ?*const c.WasmExterntype {
    return @ptrCast(p);
}

pub export fn wasm_externtype_as_functype_const(p: ?*const c.WasmExterntype) callconv(.c) ?*const c.WasmFunctype {
    const o = ExternTypeObj.fromExternConst(p) orelse return null;
    return if (o.kind == .func) @ptrCast(o) else null;
}
pub export fn wasm_externtype_as_globaltype_const(p: ?*const c.WasmExterntype) callconv(.c) ?*const c.WasmGlobaltype {
    const o = ExternTypeObj.fromExternConst(p) orelse return null;
    return if (o.kind == .global) @ptrCast(o) else null;
}
pub export fn wasm_externtype_as_tabletype_const(p: ?*const c.WasmExterntype) callconv(.c) ?*const c.WasmTabletype {
    const o = ExternTypeObj.fromExternConst(p) orelse return null;
    return if (o.kind == .table) @ptrCast(o) else null;
}
pub export fn wasm_externtype_as_memorytype_const(p: ?*const c.WasmExterntype) callconv(.c) ?*const c.WasmMemorytype {
    const o = ExternTypeObj.fromExternConst(p) orelse return null;
    return if (o.kind == .memory) @ptrCast(o) else null;
}
pub export fn wasm_externtype_as_tagtype_const(p: ?*const c.WasmExterntype) callconv(.c) ?*const c.WasmTagtype {
    const o = ExternTypeObj.fromExternConst(p) orelse return null;
    return if (o.kind == .tag) @ptrCast(o) else null;
}

// ---------------------------------------------------------------------------
// Exported C API: ImportType & ExportType
// ---------------------------------------------------------------------------

pub export fn wasm_importtype_new(
    mod_name: ?*c.WasmName,
    name: ?*c.WasmName,
    et: ?*c.WasmExterntype,
) callconv(.c) ?*c.WasmImporttype {
    const et_obj = ExternTypeObj.fromExtern(et) orelse {
        if (mod_name) |m| freeByteVec(m);
        if (name) |n| freeByteVec(n);
        return null;
    };
    var mv: c.WasmByteVec = .{};
    if (mod_name) |m| {
        mv = m.*;
        m.* = .{};
    }
    var nv: c.WasmByteVec = .{};
    if (name) |n| {
        nv = n.*;
        n.* = .{};
    }
    const obj = ImportTypeObj.create(mv, nv, et_obj) orelse {
        freeByteVec(&mv);
        freeByteVec(&nv);
        et_obj.destroy();
        return null;
    };
    return @ptrCast(obj);
}
pub export fn wasm_importtype_delete(it: ?*c.WasmImporttype) callconv(.c) void {
    const obj: *ImportTypeObj = @ptrCast(@alignCast(it orelse return));
    obj.destroy();
}
pub export fn wasm_importtype_copy(it: ?*const c.WasmImporttype) callconv(.c) ?*c.WasmImporttype {
    const obj: *const ImportTypeObj = @ptrCast(@alignCast(it orelse return null));
    return @ptrCast(obj.copy() orelse return null);
}
pub export fn wasm_importtype_module(it: ?*const c.WasmImporttype) callconv(.c) ?*const c.WasmName {
    const obj: *const ImportTypeObj = @ptrCast(@alignCast(it orelse return null));
    return &obj.module_name;
}
pub export fn wasm_importtype_name(it: ?*const c.WasmImporttype) callconv(.c) ?*const c.WasmName {
    const obj: *const ImportTypeObj = @ptrCast(@alignCast(it orelse return null));
    return &obj.name;
}
pub export fn wasm_importtype_type(it: ?*const c.WasmImporttype) callconv(.c) ?*const c.WasmExterntype {
    const obj: *const ImportTypeObj = @ptrCast(@alignCast(it orelse return null));
    return @ptrCast(obj.extern_type);
}

pub export fn wasm_exporttype_new(
    name: ?*c.WasmName,
    et: ?*c.WasmExterntype,
) callconv(.c) ?*c.WasmExporttype {
    const et_obj = ExternTypeObj.fromExtern(et) orelse {
        if (name) |n| freeByteVec(n);
        return null;
    };
    var nv: c.WasmByteVec = .{};
    if (name) |n| {
        nv = n.*;
        n.* = .{};
    }
    const obj = ExportTypeObj.create(nv, et_obj) orelse {
        freeByteVec(&nv);
        et_obj.destroy();
        return null;
    };
    return @ptrCast(obj);
}
pub export fn wasm_exporttype_delete(xt: ?*c.WasmExporttype) callconv(.c) void {
    const obj: *ExportTypeObj = @ptrCast(@alignCast(xt orelse return));
    obj.destroy();
}
pub export fn wasm_exporttype_copy(xt: ?*const c.WasmExporttype) callconv(.c) ?*c.WasmExporttype {
    const obj: *const ExportTypeObj = @ptrCast(@alignCast(xt orelse return null));
    return @ptrCast(obj.copy() orelse return null);
}
pub export fn wasm_exporttype_name(xt: ?*const c.WasmExporttype) callconv(.c) ?*const c.WasmName {
    const obj: *const ExportTypeObj = @ptrCast(@alignCast(xt orelse return null));
    return &obj.name;
}
pub export fn wasm_exporttype_type(xt: ?*const c.WasmExporttype) callconv(.c) ?*const c.WasmExterntype {
    const obj: *const ExportTypeObj = @ptrCast(@alignCast(xt orelse return null));
    return @ptrCast(obj.extern_type);
}
