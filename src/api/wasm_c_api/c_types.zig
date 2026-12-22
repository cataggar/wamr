//! Exact C ABI types, constants, and allocator helpers for the standard
//! WebAssembly C API (`include/wasm.h`, `include/wasi.h`, `include/wamr_ext.h`).

const std = @import("std");
const builtin = @import("builtin");
const core_types = @import("../../runtime/common/types.zig");

/// Returns the backing allocator used by all C-API heap allocations.
pub fn allocator() std.mem.Allocator {
    if (builtin.link_libc) return std.heap.c_allocator;
    if (builtin.os.tag == .freestanding or builtin.cpu.arch.isWasm()) return std.heap.page_allocator;
    return std.heap.smp_allocator;
}

// ---------------------------------------------------------------------------
// Opaque C handle types (matching typedef struct wasm_*_t in wasm.h)
// ---------------------------------------------------------------------------

pub const WasmConfig = opaque {};
pub const WasmEngine = opaque {};
pub const WasmStore = opaque {};

pub const WasmValtype = opaque {};
pub const WasmFunctype = opaque {};
pub const WasmGlobaltype = opaque {};
pub const WasmTabletype = opaque {};
pub const WasmMemorytype = opaque {};
pub const WasmTagtype = opaque {};
pub const WasmExterntype = opaque {};
pub const WasmImporttype = opaque {};
pub const WasmExporttype = opaque {};

pub const WasmRef = opaque {};
pub const WasmFrame = opaque {};
pub const WasmTrap = opaque {};
pub const WasmForeign = opaque {};
pub const WasmModule = opaque {};
pub const WasmSharedModule = opaque {};
pub const WasmFunc = opaque {};
pub const WasmGlobal = opaque {};
pub const WasmTable = opaque {};
pub const WasmMemory = opaque {};
pub const WasmExtern = opaque {};
pub const WasmInstance = opaque {};

pub const WasiConfig = opaque {};
pub const WasiInstance = opaque {};

// ---------------------------------------------------------------------------
// Scalar ABI constants and enums
// ---------------------------------------------------------------------------

pub const wasm_limits_max_default: u32 = 0xffff_ffff;
pub const memory_page_size: usize = 0x10000;

pub const WasmMutability = enum(u8) {
    @"const" = 0,
    @"var" = 1,
};

pub const WasmValKind = enum(u8) {
    i32 = 0,
    i64 = 1,
    f32 = 2,
    f64 = 3,
    externref = 128,
    funcref = 129,

    pub fn fromByte(raw: u8) ?WasmValKind {
        return switch (raw) {
            0 => .i32,
            1 => .i64,
            2 => .f32,
            3 => .f64,
            128 => .externref,
            129 => .funcref,
            else => null,
        };
    }

    pub fn isRef(self: WasmValKind) bool {
        return @backingInt(self) >= 128;
    }

    pub fn toCore(self: WasmValKind) core_types.ValType {
        return switch (self) {
            .i32 => .i32,
            .i64 => .i64,
            .f32 => .f32,
            .f64 => .f64,
            .externref => .externref,
            .funcref => .funcref,
        };
    }

    pub fn fromCore(vt: core_types.ValType) ?WasmValKind {
        return switch (vt) {
            .i32 => .i32,
            .i64 => .i64,
            .f32 => .f32,
            .f64 => .f64,
            .externref, .nonexternref => .externref,
            .funcref, .nonfuncref => .funcref,
            else => null,
        };
    }
};

pub const WasmExternKind = enum(u8) {
    func = 0,
    global = 1,
    table = 2,
    memory = 3,
    tag = 4,

    pub fn fromCore(kind: core_types.ExternalKind) WasmExternKind {
        return switch (kind) {
            .function => .func,
            .global => .global,
            .table => .table,
            .memory => .memory,
            .tag => .tag,
        };
    }
};

pub const WamrBackend = enum(u32) {
    auto = 0,
    interp = 1,
    aot = 2,
    jit = 3,

    pub fn fromU32(raw: u32) ?WamrBackend {
        return switch (raw) {
            0 => .auto,
            1 => .interp,
            2 => .aot,
            3 => .jit,
            else => null,
        };
    }
};

// ---------------------------------------------------------------------------
// ABI Structs
// ---------------------------------------------------------------------------

pub const WasmLimits = extern struct {
    min: u32 = 0,
    max: u32 = wasm_limits_max_default,

    pub fn fromCore(limits: core_types.Limits) WasmLimits {
        return .{
            .min = @intCast(@min(limits.min, wasm_limits_max_default)),
            .max = if (limits.max) |m| @intCast(@min(m, wasm_limits_max_default)) else wasm_limits_max_default,
        };
    }

    pub fn toCore(self: WasmLimits) core_types.Limits {
        return .{
            .min = self.min,
            .max = if (self.max == wasm_limits_max_default) null else self.max,
        };
    }
};

pub const WasmValUnion = extern union {
    i32: i32,
    i64: i64,
    f32: f32,
    f64: f64,
    ref: ?*WasmRef,
};

pub const WasmVal = extern struct {
    kind: u8 = @backingInt(WasmValKind.externref),
    of: WasmValUnion = .{ .ref = null },

    pub fn kindEnum(self: WasmVal) ?WasmValKind {
        return WasmValKind.fromByte(self.kind);
    }
};

// ---------------------------------------------------------------------------
// Vector ABI Structs
// ---------------------------------------------------------------------------

pub const WasmByteVec = extern struct {
    size: usize = 0,
    data: ?[*]u8 = null,

    pub fn slice(self: WasmByteVec) []const u8 {
        if (self.size == 0) return &.{};
        const ptr = self.data orelse return &.{};
        return ptr[0..self.size];
    }

    pub fn sliceMut(self: WasmByteVec) []u8 {
        if (self.size == 0) return &.{};
        const ptr = self.data orelse return &.{};
        return ptr[0..self.size];
    }
};

pub const WasmName = WasmByteVec;
pub const WasmMessage = WasmByteVec;

pub fn PtrVec(comptime T: type) type {
    return extern struct {
        size: usize = 0,
        data: ?[*]?*T = null,

        pub fn slice(self: @This()) []const ?*T {
            if (self.size == 0) return &.{};
            const ptr = self.data orelse return &.{};
            return ptr[0..self.size];
        }

        pub fn sliceMut(self: @This()) []?*T {
            if (self.size == 0) return &.{};
            const ptr = self.data orelse return &.{};
            return ptr[0..self.size];
        }
    };
}

pub const WasmValtypeVec = PtrVec(WasmValtype);
pub const WasmFunctypeVec = PtrVec(WasmFunctype);
pub const WasmGlobaltypeVec = PtrVec(WasmGlobaltype);
pub const WasmTabletypeVec = PtrVec(WasmTabletype);
pub const WasmMemorytypeVec = PtrVec(WasmMemorytype);
pub const WasmTagtypeVec = PtrVec(WasmTagtype);
pub const WasmExterntypeVec = PtrVec(WasmExterntype);
pub const WasmImporttypeVec = PtrVec(WasmImporttype);
pub const WasmExporttypeVec = PtrVec(WasmExporttype);
pub const WasmExternVec = PtrVec(WasmExtern);
pub const WasmFrameVec = PtrVec(WasmFrame);

pub const WasmValVec = extern struct {
    size: usize = 0,
    data: ?[*]WasmVal = null,

    pub fn slice(self: WasmValVec) []const WasmVal {
        if (self.size == 0) return &.{};
        const ptr = self.data orelse return &.{};
        return ptr[0..self.size];
    }

    pub fn sliceMut(self: WasmValVec) []WasmVal {
        if (self.size == 0) return &.{};
        const ptr = self.data orelse return &.{};
        return ptr[0..self.size];
    }
};

// ---------------------------------------------------------------------------
// Callback typedefs
// ---------------------------------------------------------------------------

pub const WasmFinalizer = *const fn (?*anyopaque) callconv(.c) void;
pub const WasmFuncCallback = *const fn (?*const WasmValVec, ?*WasmValVec) callconv(.c) ?*WasmTrap;
pub const WasmFuncCallbackWithEnv = *const fn (?*anyopaque, ?*const WasmValVec, ?*WasmValVec) callconv(.c) ?*WasmTrap;

// ---------------------------------------------------------------------------
// Common polymorphic reference header (must be field 0 of every Ref object)
// ---------------------------------------------------------------------------

pub const RefKind = enum(u8) {
    trap,
    foreign,
    module,
    func,
    global,
    table,
    memory,
    instance,

    pub fn isExtern(self: RefKind) bool {
        return switch (self) {
            .func, .global, .table, .memory => true,
            else => false,
        };
    }

    pub fn toExternKind(self: RefKind) ?WasmExternKind {
        return switch (self) {
            .func => .func,
            .global => .global,
            .table => .table,
            .memory => .memory,
            else => null,
        };
    }
};

pub const RefHeader = struct {
    kind: RefKind,
    ref_count: std.atomic.Value(usize),
    host_info: ?*anyopaque = null,
    host_info_finalizer: ?WasmFinalizer = null,
    destroy_fn: *const fn (*RefHeader) void,
    same_fn: ?*const fn (*const RefHeader, *const RefHeader) bool = null,

    pub fn init(
        kind: RefKind,
        destroy_fn: *const fn (*RefHeader) void,
        same_fn: ?*const fn (*const RefHeader, *const RefHeader) bool,
    ) RefHeader {
        return .{
            .kind = kind,
            .ref_count = std.atomic.Value(usize).init(1),
            .destroy_fn = destroy_fn,
            .same_fn = same_fn,
        };
    }

    pub fn retain(self: *RefHeader) void {
        _ = self.ref_count.fetchAdd(1, .monotonic);
    }

    pub fn release(self: *RefHeader) void {
        if (self.ref_count.fetchSub(1, .acq_rel) == 1) {
            if (self.host_info_finalizer) |fin| {
                fin(self.host_info);
            }
            self.destroy_fn(self);
        }
    }
};
