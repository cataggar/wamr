//! Canonical ABI — lifting and lowering between component and core values.
//!
//! Implements the Canonical ABI specification for converting between
//! component-level interface types and core WebAssembly values.
//! See: https://github.com/WebAssembly/component-model/blob/main/design/mvp/CanonicalABI.md

const std = @import("std");
const config = @import("../config.zig");
const ctypes = @import("types.zig");
const Allocator = std.mem.Allocator;

// ── Type registry ───────────────────────────────────────────────────────────

/// Resolves type indices to their definitions from a parsed Component.
///
/// May be augmented with a per-trampoline "extended" type indexspace whose
/// entries cover instance-type-body local type defs that aren't otherwise
/// reachable from the component-level indexspace. When `extended_indexspace`
/// is populated, indices `>= component.type_indexspace.len` are looked up
/// in the extended view first and fall back to direct indexing of
/// `extended_types`.
pub const TypeRegistry = struct {
    types: []const ctypes.TypeDef,
    /// When non-empty, indexed by type-indexspace position to map to a
    /// local `types[]` index (or null for non-materialized slots).
    /// When empty, `get(idx)` falls back to direct indexing of `types`.
    indexspace: []const ?u32 = &.{},

    /// Optional second type-def array consulted for indices that fall
    /// past `indexspace.len` (or `types.len` when `indexspace` is empty).
    /// Populated by canon.lower trampolines that need to resolve
    /// instance-type-body local types.
    extended_types: []const ctypes.TypeDef = &.{},
    /// Maps extended-indexspace positions (relative to the start of the
    /// extension; absolute index = `base + i`) to a local index into
    /// `extended_types`. When empty and `extended_types` is non-empty,
    /// extension lookups index `extended_types` directly.
    extended_indexspace: []const ?u32 = &.{},

    pub fn init(component: *const ctypes.Component) TypeRegistry {
        return .{ .types = component.types, .indexspace = component.type_indexspace };
    }

    pub fn fromTypes(types: []const ctypes.TypeDef) TypeRegistry {
        return .{ .types = types };
    }

    /// Build a registry that looks up `idx` in `(component, extension)`.
    /// `extension_types` and `extension_indexspace` are appended to the
    /// component's view: for an index `i` past the component's indexspace
    /// (or types) length, the extension is consulted with the offset
    /// `i - base`.
    pub fn fromExtended(
        component: *const ctypes.Component,
        extension_types: []const ctypes.TypeDef,
        extension_indexspace: []const ?u32,
    ) TypeRegistry {
        return .{
            .types = component.types,
            .indexspace = component.type_indexspace,
            .extended_types = extension_types,
            .extended_indexspace = extension_indexspace,
        };
    }

    /// Returns the index past which `get` consults the extension.
    fn baseSpan(self: TypeRegistry) u32 {
        if (self.indexspace.len > 0) return @intCast(self.indexspace.len);
        return @intCast(self.types.len);
    }

    /// Resolve a type indexspace position to its TypeDef.
    pub fn get(self: TypeRegistry, idx: u32) ?ctypes.TypeDef {
        const base = self.baseSpan();
        if (idx < base) {
            if (self.indexspace.len > 0) {
                const local = self.indexspace[idx] orelse return null;
                if (local >= self.types.len) return null;
                return self.types[local];
            }
            if (idx >= self.types.len) return null;
            return self.types[idx];
        }
        // Extension lookup. `idx` is offset by `base`.
        if (self.extended_types.len == 0) return null;
        const ext_idx: u32 = idx - base;
        if (self.extended_indexspace.len > 0) {
            if (ext_idx >= self.extended_indexspace.len) return null;
            const local = self.extended_indexspace[ext_idx] orelse return null;
            if (local >= self.extended_types.len) return null;
            return self.extended_types[local];
        }
        if (ext_idx >= self.extended_types.len) return null;
        return self.extended_types[ext_idx];
    }

    /// Resolve a ValType that carries a type index to its TypeDef.
    /// Returns null for primitives and unknown indices.
    pub fn resolve(self: TypeRegistry, t: ctypes.ValType) ?ctypes.TypeDef {
        return switch (t) {
            .record => |idx| self.get(idx),
            .variant => |idx| self.get(idx),
            .list => |idx| self.get(idx),
            .map => |idx| self.get(idx),
            .tuple => |idx| self.get(idx),
            .flags => |idx| self.get(idx),
            .enum_ => |idx| self.get(idx),
            .option => |idx| self.get(idx),
            .result => |idx| self.get(idx),
            .type_idx => |idx| self.get(idx),
            else => null,
        };
    }
};

// ── Interface value representation ──────────────────────────────────────────

/// Encode a host-side resource representation (0-based slot index) into
/// a canon-ABI wire handle. Mirrors `executor.encodeResourceWire` but
/// lives here to avoid a cyclic import. (#520 wave 2)
pub fn encodeResourceWireAbi(rep: u32) u32 {
    if (rep == std.math.maxInt(u32)) return std.math.maxInt(u32);
    return rep +% 1;
}

/// Decode a canon-ABI wire handle into a host-side representation.
/// (#520 wave 2)
pub fn decodeResourceWireAbi(wire: u32) u32 {
    if (wire == 0) return 0;
    return wire -% 1;
}

/// Read the discriminant from an interface value that represents an
/// enum/payload-less variant. Host adapters and codegen both build
/// such values, and they conventionally use either of two equivalent
/// tags interchangeably:
///
///   * `.enum_val = N`                         (the canonical enum form)
///   * `.variant_val = .{ .discriminant = N, .payload = null }`
///     (the variant form, used when the constructor doesn't know
///     whether the registered WIT type is `enum` or a payload-less
///     `variant`).
///
/// Zig's `union(enum)` has no guaranteed in-memory layout, so the two
/// fields do **not** alias — reading `val.enum_val` when the active
/// tag is `.variant_val` returns garbage (0 in practice for our
/// `InterfaceValue` layout). Every `.enum_` store/load branch must
/// therefore go through this helper instead of `val.enum_val`. (#715)
fn enumDiscriminantOf(val: InterfaceValue) StoreError!u32 {
    return switch (val) {
        .enum_val => |e| e,
        .variant_val => |v| v.discriminant,
        else => error.InvalidDiscriminant,
    };
}

/// Runtime representation of a component interface value.
/// Primitives are stored inline; compound types use allocator-owned slices.
pub const InterfaceValue = union(enum) {
    // Primitives
    bool: bool,
    s8: i8,
    u8: u8,
    s16: i16,
    u16: u16,
    s32: i32,
    u32: u32,
    s64: i64,
    u64: u64,
    f32: u32, // bit pattern
    f64: u64, // bit pattern
    char: u32, // Unicode code point
    handle: u32, // resource handle

    // Memory references (ptr+len into guest linear memory)
    string: PtrLen,
    list: PtrLen,
    map: PtrLen,

    // Compound values (fully lifted, allocator-owned)
    record_val: []const InterfaceValue,
    variant_val: VariantVal,
    tuple_val: []const InterfaceValue,
    flags_val: []const u32, // packed bitfields, ceil(n/32) words
    enum_val: u32, // discriminant index
    option_val: OptionVal,
    result_val: ResultVal,

    pub const PtrLen = struct {
        ptr: u32,
        len: u32,
    };

    pub const VariantVal = struct {
        discriminant: u32,
        payload: ?*const InterfaceValue,
    };

    pub const OptionVal = struct {
        is_some: bool,
        payload: ?*const InterfaceValue,
    };

    pub const ResultVal = struct {
        is_ok: bool,
        payload: ?*const InterfaceValue,
    };

    /// Recursively free all allocator-owned memory in this value.
    pub fn deinit(self: InterfaceValue, allocator: Allocator) void {
        switch (self) {
            .record_val => |fields| {
                for (fields) |f| f.deinit(allocator);
                allocator.free(fields);
            },
            .variant_val => |v| {
                if (v.payload) |p| {
                    p.*.deinit(allocator);
                    allocator.destroy(p);
                }
            },
            .tuple_val => |fields| {
                for (fields) |f| f.deinit(allocator);
                allocator.free(fields);
            },
            .flags_val => |words| allocator.free(words),
            .option_val => |o| {
                if (o.payload) |p| {
                    p.*.deinit(allocator);
                    allocator.destroy(p);
                }
            },
            .result_val => |r| {
                if (r.payload) |p| {
                    p.*.deinit(allocator);
                    allocator.destroy(p);
                }
            },
            // Primitives and PtrLen refs own no heap memory.
            else => {},
        }
    }
};

/// Typed flat core value for lift/lower (not just u32 — handles i64/f32/f64).
pub const CoreVal = union(enum) {
    i32: u32,
    i64: u64,
    f32: u32, // bit pattern
    f64: u64, // bit pattern

    /// Get as u32, truncating i64 or reinterpreting floats.
    pub fn asU32(self: CoreVal) u32 {
        return switch (self) {
            .i32 => |v| v,
            .i64 => |v| @truncate(v),
            .f32 => |v| v,
            .f64 => |v| @truncate(v),
        };
    }
};

// ── Alignment and size (primitive-only, no registry) ────────────────────────

/// Byte alignment for primitive and reference types. Returns 0 for compounds
/// (use `alignOfType` with a TypeRegistry for compound types).
pub fn alignment(t: ctypes.ValType) u32 {
    return switch (t) {
        .bool, .s8, .u8 => 1,
        .s16, .u16 => 2,
        .s32, .u32, .f32, .char => 4,
        .s64, .u64, .f64 => 8,
        .string => 4,
        .own, .borrow => 4,
        // Async ABI handle types (future / stream / error-context) share
        // the resource-handle layout: a 4-byte i32 handle. (#478 sub-PR 3.)
        .future, .stream, .error_context => 4,
        .list, .map => 4,
        .record, .variant, .tuple, .flags, .enum_, .option, .result, .type_idx => 0,
    };
}

/// Byte size for primitive and reference types. Returns 0 for compounds
/// (use `sizeOfType` with a TypeRegistry for compound types).
pub fn elemSize(t: ctypes.ValType) u32 {
    return switch (t) {
        .bool, .s8, .u8 => 1,
        .s16, .u16 => 2,
        .s32, .u32, .f32, .char => 4,
        .s64, .u64, .f64 => 8,
        .string => 8,
        .own, .borrow => 4,
        .future, .stream, .error_context => 4,
        .list, .map => 8,
        .record, .variant, .tuple, .flags, .enum_, .option, .result, .type_idx => 0,
    };
}

// ── Compound layout (registry-aware) ────────────────────────────────────────

pub fn alignUp(offset: u32, al: u32) u32 {
    if (al <= 1) return offset;
    const mask: u64 = @as(u64, al) - 1;
    const aligned: u64 = (@as(u64, offset) + mask) & ~mask;
    return if (aligned > std.math.maxInt(u32)) std.math.maxInt(u32) else @intCast(aligned);
}

/// Byte size of a discriminant for n cases.
pub fn discriminantSize(n_cases: usize) u32 {
    if (n_cases <= 0xFF) return 1;
    if (n_cases <= 0xFFFF) return 2;
    return 4;
}

/// Byte alignment for any ValType, resolving compounds via the registry.
pub fn alignOfType(reg: TypeRegistry, t: ctypes.ValType) u32 {
    // Primitives
    const prim = alignment(t);
    if (prim != 0) return prim;

    const td = reg.resolve(t) orelse return 4;
    return alignOfTypeDef(reg, td);
}

fn alignOfTypeDef(reg: TypeRegistry, td: ctypes.TypeDef) u32 {
    return switch (td) {
        .record => |r| blk: {
            var max_align: u32 = 1;
            for (r.fields) |f| {
                max_align = @max(max_align, alignOfType(reg, f.type));
            }
            break :blk max_align;
        },
        .variant => |v| blk: {
            const disc_align = discriminantSize(v.cases.len);
            var payload_align: u32 = 1;
            for (v.cases) |c| {
                if (c.type) |ct| {
                    payload_align = @max(payload_align, alignOfType(reg, ct));
                }
            }
            break :blk @max(disc_align, payload_align);
        },
        .list, .map => 4, // ptr + len
        .tuple => |tup| blk: {
            var max_align: u32 = 1;
            for (tup.fields) |f| {
                max_align = @max(max_align, alignOfType(reg, f));
            }
            break :blk max_align;
        },
        .flags => |fl| if (fl.names.len <= 8) @as(u32, 1) else if (fl.names.len <= 16) @as(u32, 2) else @as(u32, 4),
        .enum_ => |en| discriminantSize(en.names.len),
        .option => |opt| @max(1, alignOfType(reg, opt.inner)),
        .result => |res| blk: {
            var payload_align: u32 = 1;
            if (res.ok) |ok| payload_align = @max(payload_align, alignOfType(reg, ok));
            if (res.err) |er| payload_align = @max(payload_align, alignOfType(reg, er));
            break :blk @max(1, payload_align);
        },
        .resource => 4,
        .val => |v| @max(1, alignOfType(reg, v)),
        else => 4,
    };
}

/// Byte size of any ValType, resolving compounds via the registry.
pub fn sizeOfType(reg: TypeRegistry, t: ctypes.ValType) u32 {
    // Primitives
    const prim = elemSize(t);
    if (prim != 0) return prim;

    const td = reg.resolve(t) orelse return 4;
    return sizeOfTypeDef(reg, td);
}

fn sizeOfTypeDef(reg: TypeRegistry, td: ctypes.TypeDef) u32 {
    return switch (td) {
        .record => |r| blk: {
            var offset: u32 = 0;
            for (r.fields) |f| {
                const fa = alignOfType(reg, f.type);
                offset = alignUp(offset, fa);
                offset += sizeOfType(reg, f.type);
            }
            break :blk alignUp(offset, alignOfTypeDef(reg, td));
        },
        .variant => |v| blk: {
            const disc_sz = discriminantSize(v.cases.len);
            var payload_size: u32 = 0;
            var payload_align: u32 = 1;
            for (v.cases) |c| {
                if (c.type) |ct| {
                    payload_size = @max(payload_size, sizeOfType(reg, ct));
                    payload_align = @max(payload_align, alignOfType(reg, ct));
                }
            }
            const payload_offset = alignUp(disc_sz, payload_align);
            const total_align = @max(disc_sz, payload_align);
            break :blk alignUp(payload_offset + payload_size, total_align);
        },
        .list, .map => 8, // ptr + len
        .tuple => |tup| blk: {
            var offset: u32 = 0;
            for (tup.fields) |f| {
                const fa = alignOfType(reg, f);
                offset = alignUp(offset, fa);
                offset += sizeOfType(reg, f);
            }
            break :blk alignUp(offset, alignOfTypeDef(reg, td));
        },
        .flags => |fl| blk: {
            const n = fl.names.len;
            if (n == 0) break :blk 0;
            if (n <= 8) break :blk 1;
            if (n <= 16) break :blk 2;
            break :blk @as(u32, @intCast(((n + 31) / 32) * 4));
        },
        .enum_ => |en| discriminantSize(en.names.len),
        .option => |opt| blk: {
            // Despecialize: variant { none, some(inner) }
            const inner_size = sizeOfType(reg, opt.inner);
            const inner_align = alignOfType(reg, opt.inner);
            const payload_offset = alignUp(1, inner_align);
            const total_align = @max(@as(u32, 1), inner_align);
            break :blk alignUp(payload_offset + inner_size, total_align);
        },
        .result => |res| blk: {
            var payload_size: u32 = 0;
            var payload_align: u32 = 1;
            if (res.ok) |ok| {
                payload_size = @max(payload_size, sizeOfType(reg, ok));
                payload_align = @max(payload_align, alignOfType(reg, ok));
            }
            if (res.err) |er| {
                payload_size = @max(payload_size, sizeOfType(reg, er));
                payload_align = @max(payload_align, alignOfType(reg, er));
            }
            const payload_offset = alignUp(1, payload_align);
            const total_align = @max(@as(u32, 1), payload_align);
            break :blk alignUp(payload_offset + payload_size, total_align);
        },
        .resource => 4,
        .val => |v| sizeOfType(reg, v),
        else => 4,
    };
}

// ── Flattening ──────────────────────────────────────────────────────────────

/// Maximum number of flattened parameter core values before spilling to memory.
pub const MAX_FLAT_PARAMS: u32 = 16;
/// Maximum number of flattened result core values before spilling to memory.
pub const MAX_FLAT_RESULTS: u32 = 1;

/// Flatten a primitive interface type to a sequence of core value types.
/// For compound types, use `flattenType` with a TypeRegistry.
pub fn flatten(t: ctypes.ValType) []const ctypes.CoreValType {
    return switch (t) {
        .bool, .s8, .u8, .s16, .u16, .s32, .u32, .char, .own, .borrow => &.{.i32},
        .future, .stream, .error_context => &.{.i32},
        .s64, .u64 => &.{.i64},
        .f32 => &.{.f32},
        .f64 => &.{.f64},
        .string => &.{ .i32, .i32 },
        .list, .map => &.{ .i32, .i32 },
        // Compound types: caller must use flattenType() with registry
        .enum_ => &.{.i32},
        .flags, .record, .variant, .tuple, .option, .result, .type_idx => &.{.i32},
    };
}

/// Count the number of flat core values for a type (registry-aware).
/// Used to decide flat vs spill strategy.
pub fn flattenCount(reg: TypeRegistry, t: ctypes.ValType) u32 {
    return switch (t) {
        .bool, .s8, .u8, .s16, .u16, .s32, .u32, .char, .own, .borrow => 1,
        .future, .stream, .error_context => 1,
        .s64, .u64 => 1,
        .f32, .f64 => 1,
        .string => 2,
        .list, .map => 2,
        .enum_ => 1,
        .flags => |idx| blk: {
            const td = reg.get(idx) orelse break :blk 1;
            const fl = td.flags;
            break :blk @as(u32, @intCast((fl.names.len + 31) / 32));
        },
        .record => |idx| blk: {
            const td = reg.get(idx) orelse break :blk 1;
            var count: u32 = 0;
            for (td.record.fields) |f| count += flattenCount(reg, f.type);
            break :blk if (count == 0) 1 else count;
        },
        .tuple => |idx| blk: {
            const td = reg.get(idx) orelse break :blk 1;
            var count: u32 = 0;
            for (td.tuple.fields) |f| count += flattenCount(reg, f);
            break :blk if (count == 0) 1 else count;
        },
        .variant => |idx| blk: {
            const td = reg.get(idx) orelse break :blk 1;
            var max_payload: u32 = 0;
            for (td.variant.cases) |c| {
                if (c.type) |ct| max_payload = @max(max_payload, flattenCount(reg, ct));
            }
            break :blk 1 + max_payload; // discriminant + joined payload
        },
        .option => |idx| blk: {
            const td = reg.get(idx) orelse break :blk 2;
            break :blk 1 + flattenCount(reg, td.option.inner); // disc + payload
        },
        .result => |idx| blk: {
            const td = reg.get(idx) orelse break :blk 2;
            var max_payload: u32 = 0;
            if (td.result.ok) |ok| max_payload = @max(max_payload, flattenCount(reg, ok));
            if (td.result.err) |er| max_payload = @max(max_payload, flattenCount(reg, er));
            break :blk 1 + max_payload; // disc + max payload
        },
        .type_idx => |idx| blk: {
            const td = reg.get(idx) orelse break :blk 1;
            break :blk flattenCountDef(reg, td);
        },
    };
}

pub fn flattenCountDef(reg: TypeRegistry, td: ctypes.TypeDef) u32 {
    return switch (td) {
        .val => |v| flattenCount(reg, v),
        .record => |r| blk: {
            var count: u32 = 0;
            for (r.fields) |f| count += flattenCount(reg, f.type);
            break :blk if (count == 0) 1 else count;
        },
        .tuple => |tup| blk: {
            var count: u32 = 0;
            for (tup.fields) |f| count += flattenCount(reg, f);
            break :blk if (count == 0) 1 else count;
        },
        .variant => |v| blk: {
            var max_payload: u32 = 0;
            for (v.cases) |c| {
                if (c.type) |ct| max_payload = @max(max_payload, flattenCount(reg, ct));
            }
            break :blk 1 + max_payload;
        },
        .flags => |fl| @as(u32, @intCast(@max(@as(usize, 1), (fl.names.len + 31) / 32))),
        .enum_ => 1,
        .option => |opt| 1 + flattenCount(reg, opt.inner),
        .result => |res| blk: {
            var max_payload: u32 = 0;
            if (res.ok) |ok| max_payload = @max(max_payload, flattenCount(reg, ok));
            if (res.err) |er| max_payload = @max(max_payload, flattenCount(reg, er));
            break :blk 1 + max_payload;
        },
        .resource => 1,
        .list, .map => 2,
        else => 1,
    };
}

// ── Loading from linear memory ──────────────────────────────────────────────

/// Load a primitive interface value from linear memory.
/// Compound types return error.CompoundNeedsRegistry.
pub fn loadVal(memory: []const u8, ptr: u32, t: ctypes.ValType) !InterfaceValue {
    return switch (t) {
        .bool => .{ .bool = loadU8(memory, ptr) != 0 },
        .s8 => .{ .s8 = @bitCast(loadU8(memory, ptr)) },
        .u8 => .{ .u8 = loadU8(memory, ptr) },
        .s16 => .{ .s16 = @bitCast(loadU16(memory, ptr)) },
        .u16 => .{ .u16 = loadU16(memory, ptr) },
        .s32 => .{ .s32 = @bitCast(loadU32(memory, ptr)) },
        .u32 => .{ .u32 = loadU32(memory, ptr) },
        .s64 => .{ .s64 = @bitCast(loadU64(memory, ptr)) },
        .u64 => .{ .u64 = loadU64(memory, ptr) },
        .f32 => .{ .f32 = @bitCast(loadU32(memory, ptr)) },
        .f64 => .{ .f64 = @bitCast(loadU64(memory, ptr)) },
        .char => .{ .char = loadU32(memory, ptr) },
        .own, .borrow => .{ .handle = decodeResourceWireAbi(loadU32(memory, ptr)) },
        .future, .stream, .error_context => .{ .handle = loadU32(memory, ptr) },
        .string => .{ .string = .{
            .ptr = loadU32(memory, ptr),
            .len = loadU32At(memory, ptr, 4),
        } },
        .list => .{ .list = .{
            .ptr = loadU32(memory, ptr),
            .len = loadU32At(memory, ptr, 4),
        } },
        .map => .{ .map = .{
            .ptr = loadU32(memory, ptr),
            .len = loadU32At(memory, ptr, 4),
        } },
        .record, .variant, .tuple, .flags, .enum_, .option, .result, .type_idx => error.CompoundNeedsRegistry,
    };
}

/// Errors that can occur during compound value loading/storing.
pub const LoadError = error{
    CompoundNeedsRegistry,
    InvalidTypeIndex,
    InvalidDiscriminant,
    OutOfMemory,
} || CanonPtrLenError;

/// Load any value from linear memory, resolving compound types via registry.
pub fn loadValReg(memory: []const u8, ptr: u32, t: ctypes.ValType, reg: TypeRegistry, alloc: Allocator) LoadError!InterfaceValue {
    return switch (t) {
        // Primitives delegate to existing path
        .bool, .s8, .u8, .s16, .u16, .s32, .u32, .s64, .u64, .f32, .f64, .char, .own, .borrow, .future, .stream, .error_context, .string => loadVal(memory, ptr, t),
        .list, .map => loadVal(memory, ptr, t),
        .enum_ => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            const disc_sz = discriminantSize(td.enum_.names.len);
            const disc: u32 = switch (disc_sz) {
                1 => loadU8(memory, ptr),
                2 => loadU16(memory, ptr),
                else => loadU32(memory, ptr),
            };
            if (disc >= td.enum_.names.len) break :blk error.InvalidDiscriminant;
            break :blk .{ .enum_val = disc };
        },
        .flags => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            const n_flags = td.flags.names.len;
            const n_words: u32 = @intCast(@max(@as(usize, 1), (n_flags + 31) / 32));
            const words = try alloc.alloc(u32, n_words);
            if (n_flags <= 8) {
                words[0] = loadU8(memory, ptr);
            } else if (n_flags <= 16) {
                words[0] = loadU16(memory, ptr);
            } else {
                for (0..n_words) |i| {
                    words[i] = loadU32At(memory, ptr, i * 4);
                }
            }
            break :blk .{ .flags_val = words };
        },
        .record => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            const fields = td.record.fields;
            const vals = try alloc.alloc(InterfaceValue, fields.len);
            var offset: u32 = ptr;
            for (fields, 0..) |f, i| {
                const fa = alignOfType(reg, f.type);
                offset = alignUp(offset, fa);
                vals[i] = try loadValReg(memory, offset, f.type, reg, alloc);
                offset += sizeOfType(reg, f.type);
            }
            break :blk .{ .record_val = vals };
        },
        .tuple => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            const fields = td.tuple.fields;
            const vals = try alloc.alloc(InterfaceValue, fields.len);
            var offset: u32 = ptr;
            for (fields, 0..) |f, i| {
                const fa = alignOfType(reg, f);
                offset = alignUp(offset, fa);
                vals[i] = try loadValReg(memory, offset, f, reg, alloc);
                offset += sizeOfType(reg, f);
            }
            break :blk .{ .tuple_val = vals };
        },
        .variant => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            const cases = td.variant.cases;
            const disc_sz = discriminantSize(cases.len);
            const disc: u32 = switch (disc_sz) {
                1 => loadU8(memory, ptr),
                2 => loadU16(memory, ptr),
                else => loadU32(memory, ptr),
            };
            if (disc >= cases.len) break :blk error.InvalidDiscriminant;
            // Per canon ABI: variant payload alignment is `max` across
            // all case payload types (mirrors `alignOfTypeDef.variant`
            // and the matching `storeValReg.variant` fix). (#520 wave 2)
            var payload_align: u32 = 1;
            for (cases) |c2| {
                if (c2.type) |ct3| {
                    payload_align = @max(payload_align, alignOfType(reg, ct3));
                }
            }
            const payload_ptr = if (cases[disc].type) |ct| p: {
                break :p try allocPayload(alloc, try loadValReg(memory, alignUp(ptr + disc_sz, payload_align), ct, reg, alloc));
            } else null;
            break :blk .{ .variant_val = .{ .discriminant = disc, .payload = payload_ptr } };
        },
        .option => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            const disc = loadU8(memory, ptr);
            if (disc > 1) break :blk error.InvalidDiscriminant;
            if (disc == 0) {
                break :blk .{ .option_val = .{ .is_some = false, .payload = null } };
            }
            const inner_align = alignOfType(reg, td.option.inner);
            const payload_offset = alignUp(ptr + 1, inner_align);
            const payload = try allocPayload(alloc, try loadValReg(memory, payload_offset, td.option.inner, reg, alloc));
            break :blk .{ .option_val = .{ .is_some = true, .payload = payload } };
        },
        .result => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            const disc = loadU8(memory, ptr);
            if (disc > 1) break :blk error.InvalidDiscriminant;
            const is_ok = disc == 0;
            // Mirror `storeValReg.result`: payload offset uses the max
            // alignment across both arms (canon-ABI variant semantics).
            // (#564.)
            var payload_align: u32 = 1;
            if (td.result.ok) |ok_t| payload_align = @max(payload_align, alignOfType(reg, ok_t));
            if (td.result.err) |err_t| payload_align = @max(payload_align, alignOfType(reg, err_t));
            const payload_off = alignUp(ptr + 1, payload_align);
            const payload_type = if (is_ok) td.result.ok else td.result.err;
            const payload_ptr = if (payload_type) |pt|
                try allocPayload(alloc, try loadValReg(memory, payload_off, pt, reg, alloc))
            else
                null;
            break :blk .{ .result_val = .{ .is_ok = is_ok, .payload = payload_ptr } };
        },
        .type_idx => |idx| blk: {
            // Resolve the indirection and re-dispatch
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            break :blk loadValFromDef(memory, ptr, td, reg, alloc);
        },
    };
}

fn loadValFromDef(memory: []const u8, ptr: u32, td: ctypes.TypeDef, reg: TypeRegistry, alloc: Allocator) LoadError!InterfaceValue {
    return switch (td) {
        // `(type (val <vt>))` — re-dispatch on the inner ValType.
        .val => |v| try loadValReg(memory, ptr, v, reg, alloc),
        // `(type (list T))` — list is laid out in linear memory as (ptr, len).
        .list => .{ .list = .{
            .ptr = loadU32(memory, ptr),
            .len = loadU32At(memory, ptr, 4),
        } },
        // `(type (map K V))` — despecialized as `list<tuple<K, V>>`, laid out as (ptr, len).
        .map => .{ .map = .{
            .ptr = loadU32(memory, ptr),
            .len = loadU32At(memory, ptr, 4),
        } },
        .record => |r| blk: {
            const vals = try alloc.alloc(InterfaceValue, r.fields.len);
            var offset: u32 = ptr;
            for (r.fields, 0..) |f, i| {
                const fa = alignOfType(reg, f.type);
                offset = alignUp(offset, fa);
                vals[i] = try loadValReg(memory, offset, f.type, reg, alloc);
                offset += sizeOfType(reg, f.type);
            }
            break :blk .{ .record_val = vals };
        },
        .tuple => |tup| blk: {
            const vals = try alloc.alloc(InterfaceValue, tup.fields.len);
            var offset: u32 = ptr;
            for (tup.fields, 0..) |f, i| {
                const fa = alignOfType(reg, f);
                offset = alignUp(offset, fa);
                vals[i] = try loadValReg(memory, offset, f, reg, alloc);
                offset += sizeOfType(reg, f);
            }
            break :blk .{ .tuple_val = vals };
        },
        .variant => |v| blk: {
            const disc_sz = discriminantSize(v.cases.len);
            const disc: u32 = switch (disc_sz) {
                1 => loadU8(memory, ptr),
                2 => loadU16(memory, ptr),
                else => loadU32(memory, ptr),
            };
            if (disc >= v.cases.len) break :blk error.InvalidDiscriminant;
            // Per canon ABI: variant payload alignment is `max` across
            // all case payload types. (#520 wave 2)
            var payload_align: u32 = 1;
            for (v.cases) |c2| {
                if (c2.type) |ct3| {
                    payload_align = @max(payload_align, alignOfType(reg, ct3));
                }
            }
            const payload_ptr = if (v.cases[disc].type) |ct| p: {
                break :p try allocPayload(alloc, try loadValReg(memory, alignUp(ptr + disc_sz, payload_align), ct, reg, alloc));
            } else null;
            break :blk .{ .variant_val = .{ .discriminant = disc, .payload = payload_ptr } };
        },
        .flags => |fl| blk: {
            const n_words: u32 = @intCast(@max(@as(usize, 1), (fl.names.len + 31) / 32));
            const words = try alloc.alloc(u32, n_words);
            if (fl.names.len <= 8) {
                words[0] = loadU8(memory, ptr);
            } else if (fl.names.len <= 16) {
                words[0] = loadU16(memory, ptr);
            } else {
                for (0..n_words) |i| {
                    words[i] = loadU32At(memory, ptr, i * 4);
                }
            }
            break :blk .{ .flags_val = words };
        },
        .enum_ => |en| blk: {
            const disc_sz = discriminantSize(en.names.len);
            const disc: u32 = switch (disc_sz) {
                1 => loadU8(memory, ptr),
                2 => loadU16(memory, ptr),
                else => loadU32(memory, ptr),
            };
            if (disc >= en.names.len) break :blk error.InvalidDiscriminant;
            break :blk .{ .enum_val = disc };
        },
        .option => |opt| blk: {
            const disc = loadU8(memory, ptr);
            if (disc > 1) break :blk error.InvalidDiscriminant;
            if (disc == 0) break :blk .{ .option_val = .{ .is_some = false, .payload = null } };
            const inner_align = alignOfType(reg, opt.inner);
            const payload = try allocPayload(alloc, try loadValReg(memory, alignUp(ptr + 1, inner_align), opt.inner, reg, alloc));
            break :blk .{ .option_val = .{ .is_some = true, .payload = payload } };
        },
        .result => |res| blk: {
            const disc = loadU8(memory, ptr);
            if (disc > 1) break :blk error.InvalidDiscriminant;
            const is_ok = disc == 0;
            // Mirror the `storeValReg.result` convention: the payload
            // offset is computed from the **max** alignment across the
            // ok and err arms (matching canon-ABI variant semantics).
            // (#564.)
            var payload_align: u32 = 1;
            if (res.ok) |ok_t| payload_align = @max(payload_align, alignOfType(reg, ok_t));
            if (res.err) |err_t| payload_align = @max(payload_align, alignOfType(reg, err_t));
            const payload_off = alignUp(ptr + 1, payload_align);
            const pt = if (is_ok) res.ok else res.err;
            const payload_ptr = if (pt) |payload_type|
                try allocPayload(alloc, try loadValReg(memory, payload_off, payload_type, reg, alloc))
            else
                null;
            break :blk .{ .result_val = .{ .is_ok = is_ok, .payload = payload_ptr } };
        },
        .resource => .{ .handle = decodeResourceWireAbi(loadU32(memory, ptr)) },
        else => .{ .handle = 0 },
    };
}

fn allocPayload(alloc: Allocator, val: InterfaceValue) !*const InterfaceValue {
    const p = try alloc.create(InterfaceValue);
    p.* = val;
    return p;
}

/// Store a primitive interface value to linear memory.
/// Compound types return error.CompoundNeedsRegistry.
pub fn storeVal(memory: []u8, ptr: u32, t: ctypes.ValType, val: InterfaceValue) !void {
    switch (t) {
        .bool => storeU8(memory, ptr, if (val.bool) 1 else 0),
        .s8 => storeU8(memory, ptr, @bitCast(val.s8)),
        .u8 => storeU8(memory, ptr, val.u8),
        .s16 => storeU16(memory, ptr, @bitCast(val.s16)),
        .u16 => storeU16(memory, ptr, val.u16),
        .s32 => storeU32(memory, ptr, @bitCast(val.s32)),
        .u32 => storeU32(memory, ptr, val.u32),
        .s64 => storeU64(memory, ptr, @bitCast(val.s64)),
        .u64 => storeU64(memory, ptr, val.u64),
        .f32 => storeU32(memory, ptr, @bitCast(val.f32)),
        .f64 => storeU64(memory, ptr, @bitCast(val.f64)),
        .char => storeU32(memory, ptr, val.char),
        .own, .borrow => storeU32(memory, ptr, encodeResourceWireAbi(val.handle)),
        .future, .stream, .error_context => storeU32(memory, ptr, val.handle),
        .string => {
            storeU32(memory, ptr, val.string.ptr);
            storeU32At(memory, ptr, 4, val.string.len);
        },
        .list => {
            storeU32(memory, ptr, val.list.ptr);
            storeU32At(memory, ptr, 4, val.list.len);
        },
        .map => {
            const pl = if (val == .map) val.map else val.list;
            storeU32(memory, ptr, pl.ptr);
            storeU32At(memory, ptr, 4, pl.len);
        },
        .record, .variant, .tuple, .flags, .enum_, .option, .result, .type_idx => return error.CompoundNeedsRegistry,
    }
}

/// Errors that can occur during compound value storing.
pub const StoreError = error{
    CompoundNeedsRegistry,
    InvalidTypeIndex,
    InvalidDiscriminant,
} || CanonPtrLenError;

/// Store any value to linear memory, resolving compound types via registry.
pub fn storeValReg(memory: []u8, ptr: u32, t: ctypes.ValType, val: InterfaceValue, reg: TypeRegistry) StoreError!void {
    switch (t) {
        .bool, .s8, .u8, .s16, .u16, .s32, .u32, .s64, .u64, .f32, .f64, .char, .own, .borrow, .future, .stream, .error_context, .string => try storeVal(memory, ptr, t, val),
        .list, .map => try storeVal(memory, ptr, t, val),
        .enum_ => {
            const idx = t.enum_;
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            const disc_sz = discriminantSize(td.enum_.names.len);
            const disc = try enumDiscriminantOf(val);
            switch (disc_sz) {
                1 => storeU8(memory, ptr, @intCast(disc)),
                2 => storeU16(memory, ptr, @intCast(disc)),
                else => storeU32(memory, ptr, disc),
            }
        },
        .flags => {
            const idx = t.flags;
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            const n_flags = td.flags.names.len;
            if (n_flags <= 8) {
                storeU8(memory, ptr, @intCast(val.flags_val[0]));
            } else if (n_flags <= 16) {
                storeU16(memory, ptr, @intCast(val.flags_val[0]));
            } else {
                const n_words = (n_flags + 31) / 32;
                for (0..n_words) |i| {
                    storeU32At(memory, ptr, i * 4, val.flags_val[i]);
                }
            }
        },
        .record => {
            const idx = t.record;
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            const fields = td.record.fields;
            var offset: u32 = ptr;
            for (fields, 0..) |f, i| {
                const fa = alignOfType(reg, f.type);
                offset = alignUp(offset, fa);
                try storeValReg(memory, offset, f.type, val.record_val[i], reg);
                offset += sizeOfType(reg, f.type);
            }
        },
        .tuple => {
            const idx = t.tuple;
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            const fields = td.tuple.fields;
            var offset: u32 = ptr;
            for (fields, 0..) |f, i| {
                const fa = alignOfType(reg, f);
                offset = alignUp(offset, fa);
                try storeValReg(memory, offset, f, val.tuple_val[i], reg);
                offset += sizeOfType(reg, f);
            }
        },
        .variant => {
            const idx = t.variant;
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            const cases = td.variant.cases;
            const disc_sz = discriminantSize(cases.len);
            // Clear the whole variant region first so discriminant-slot
            // padding and any unused tail (smaller active arm) are
            // deterministically zero. See `zeroRange` (#842).
            zeroRange(memory, ptr, sizeOfType(reg, t));
            switch (disc_sz) {
                1 => storeU8(memory, ptr, @intCast(val.variant_val.discriminant)),
                2 => storeU16(memory, ptr, @intCast(val.variant_val.discriminant)),
                else => storeU32(memory, ptr, val.variant_val.discriminant),
            }
            // Per canon ABI: variant payload alignment is the **max**
            // alignment across all case payload types, not the current
            // active arm's alignment. Using the active arm would shift
            // the payload offset for arms with smaller alignment,
            // causing the guest to read garbage (PR #520 wave 2). The
            // memory layout below mirrors `alignOfTypeDef.variant`.
            var payload_align: u32 = 1;
            for (cases) |c| {
                if (c.type) |ct2| {
                    payload_align = @max(payload_align, alignOfType(reg, ct2));
                }
            }
            if (val.variant_val.payload) |payload| {
                const ct = cases[val.variant_val.discriminant].type.?;
                try storeValReg(memory, alignUp(ptr + disc_sz, payload_align), ct, payload.*, reg);
            }
        },
        .option => {
            const idx = t.option;
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            // Clear the whole option region first (discriminant padding +
            // unused `none` payload bytes) so consumers reading the slot
            // as a full word see a clean value. See `zeroRange` (#842).
            zeroRange(memory, ptr, sizeOfType(reg, t));
            if (val.option_val.is_some) {
                storeU8(memory, ptr, 1);
                const inner_align = alignOfType(reg, td.option.inner);
                try storeValReg(memory, alignUp(ptr + 1, inner_align), td.option.inner, val.option_val.payload.?.*, reg);
            } else {
                storeU8(memory, ptr, 0);
            }
        },
        .result => {
            const idx = t.result;
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            // Clear the whole result region first so discriminant-slot
            // padding and any unused tail (smaller active arm, e.g. the
            // `ok` bool of `result<bool, error>`) are deterministically
            // zero. See `zeroRange` (#842).
            zeroRange(memory, ptr, sizeOfType(reg, t));
            // Per canon ABI: a `result<T, E>`'s payload alignment is the
            // **max** alignment across the ok and err arms (matching the
            // `variant` semantics fixed in PR #560 wave 2). Using the
            // active arm's alignment alone shifts the payload offset
            // when arms differ in alignment (e.g.
            // `result<descriptor-flags (align=1), error-code (align=4)>`
            // — the ok arm's flags byte must land at offset 4, not 1)
            // and causes the guest to read garbage. Same shape applies
            // to `result<bool, error-code>` where `error-code` carries
            // `other(option<string>)`. (#561 / #564.)
            var payload_align: u32 = 1;
            if (td.result.ok) |ok_t| payload_align = @max(payload_align, alignOfType(reg, ok_t));
            if (td.result.err) |err_t| payload_align = @max(payload_align, alignOfType(reg, err_t));
            const payload_off = alignUp(ptr + 1, payload_align);
            if (val.result_val.is_ok) {
                storeU8(memory, ptr, 0);
                if (td.result.ok) |ok_type| {
                    if (val.result_val.payload) |payload| {
                        try storeValReg(memory, payload_off, ok_type, payload.*, reg);
                    }
                }
            } else {
                storeU8(memory, ptr, 1);
                if (td.result.err) |err_type| {
                    if (val.result_val.payload) |payload| {
                        try storeValReg(memory, payload_off, err_type, payload.*, reg);
                    }
                }
            }
        },
        .type_idx => {
            const idx = t.type_idx;
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            try storeValFromDef(memory, ptr, td, val, reg);
        },
    }
}

fn storeValFromDef(memory: []u8, ptr: u32, td: ctypes.TypeDef, val: InterfaceValue, reg: TypeRegistry) StoreError!void {
    switch (td) {
        // `(type (val <vt>))` — re-dispatch on the inner ValType.
        .val => |v| try storeValReg(memory, ptr, v, val, reg),
        // `(type (list T))` — store as (ptr, len) pair in linear memory.
        .list => {
            storeU32(memory, ptr, val.list.ptr);
            storeU32At(memory, ptr, 4, val.list.len);
        },
        // `(type (map K V))` — despecialized as `list<tuple<K, V>>`, stored as (ptr, len).
        .map => {
            const pl = if (val == .map) val.map else val.list;
            storeU32(memory, ptr, pl.ptr);
            storeU32At(memory, ptr, 4, pl.len);
        },
        .record => |r| {
            var offset: u32 = ptr;
            for (r.fields, 0..) |f, i| {
                const fa = alignOfType(reg, f.type);
                offset = alignUp(offset, fa);
                try storeValReg(memory, offset, f.type, val.record_val[i], reg);
                offset += sizeOfType(reg, f.type);
            }
        },
        .tuple => |tup| {
            var offset: u32 = ptr;
            for (tup.fields, 0..) |f, i| {
                const fa = alignOfType(reg, f);
                offset = alignUp(offset, fa);
                try storeValReg(memory, offset, f, val.tuple_val[i], reg);
                offset += sizeOfType(reg, f);
            }
        },
        .variant => |v| {
            const disc_sz = discriminantSize(v.cases.len);
            // Clear the whole variant region first (#842).
            zeroRange(memory, ptr, sizeOfTypeDef(reg, td));
            switch (disc_sz) {
                1 => storeU8(memory, ptr, @intCast(val.variant_val.discriminant)),
                2 => storeU16(memory, ptr, @intCast(val.variant_val.discriminant)),
                else => storeU32(memory, ptr, val.variant_val.discriminant),
            }
            // Per canon ABI: variant payload alignment is `max` across
            // all case payload types. (#520 wave 2)
            var payload_align: u32 = 1;
            for (v.cases) |c2| {
                if (c2.type) |ct3| {
                    payload_align = @max(payload_align, alignOfType(reg, ct3));
                }
            }
            if (val.variant_val.payload) |payload| {
                const ct = v.cases[val.variant_val.discriminant].type.?;
                try storeValReg(memory, alignUp(ptr + disc_sz, payload_align), ct, payload.*, reg);
            }
        },
        .flags => |fl| {
            if (fl.names.len <= 8) {
                storeU8(memory, ptr, @intCast(val.flags_val[0]));
            } else if (fl.names.len <= 16) {
                storeU16(memory, ptr, @intCast(val.flags_val[0]));
            } else {
                const n_words = (fl.names.len + 31) / 32;
                for (0..n_words) |i| {
                    storeU32At(memory, ptr, i * 4, val.flags_val[i]);
                }
            }
        },
        .enum_ => |en| {
            const disc_sz = discriminantSize(en.names.len);
            const disc = try enumDiscriminantOf(val);
            switch (disc_sz) {
                1 => storeU8(memory, ptr, @intCast(disc)),
                2 => storeU16(memory, ptr, @intCast(disc)),
                else => storeU32(memory, ptr, disc),
            }
        },
        .option => |opt| {
            // Clear the whole option region first (#842).
            zeroRange(memory, ptr, sizeOfTypeDef(reg, td));
            if (val.option_val.is_some) {
                storeU8(memory, ptr, 1);
                const inner_align = alignOfType(reg, opt.inner);
                try storeValReg(memory, alignUp(ptr + 1, inner_align), opt.inner, val.option_val.payload.?.*, reg);
            } else {
                storeU8(memory, ptr, 0);
            }
        },
        .result => |res| {
            // Per canon ABI: a `result<T, E>`'s payload alignment is the
            // **max** alignment across the ok and err arms (matching the
            // `variant` semantics fixed in PR #560 wave 2). Using the
            // active arm's alignment alone shifts the payload offset
            // when arms differ in alignment (e.g.
            // `result<descriptor-flags (align=1), error-code (align=4)>`
            // — the ok arm's flags byte must land at offset 4, not 1)
            // and causes the guest to read garbage. Same shape applies
            // to `result<bool, error-code>` where `error-code` carries
            // `other(option<string>)`. (#561 / #564.)
            var payload_align: u32 = 1;
            if (res.ok) |ok_t| payload_align = @max(payload_align, alignOfType(reg, ok_t));
            if (res.err) |err_t| payload_align = @max(payload_align, alignOfType(reg, err_t));
            const payload_off = alignUp(ptr + 1, payload_align);
            // Clear the whole result region first (#842).
            zeroRange(memory, ptr, sizeOfTypeDef(reg, td));
            if (val.result_val.is_ok) {
                storeU8(memory, ptr, 0);
                // The WIT type may be `result<_, E>` (no ok payload).
                // Host adapters conventionally still pass a sentinel
                // `tuple_val = &.{}` to signal "ok with nothing"; skip
                // the payload write when the ok arm has no type.
                if (res.ok) |ok_type| {
                    if (val.result_val.payload) |payload| {
                        try storeValReg(memory, payload_off, ok_type, payload.*, reg);
                    }
                }
            } else {
                storeU8(memory, ptr, 1);
                if (res.err) |err_type| {
                    if (val.result_val.payload) |payload| {
                        try storeValReg(memory, payload_off, err_type, payload.*, reg);
                    }
                }
            }
        },
        .resource => storeU32(memory, ptr, encodeResourceWireAbi(val.handle)),
        else => {},
    }
}

// ── Flat lifting (primitive) ────────────────────────────────────────────────

/// Lift a flat sequence of core values to a primitive interface value.
/// Compound types return error.CompoundNeedsRegistry.
pub fn liftFlat(core_vals: []const u32, t: ctypes.ValType) !InterfaceValue {
    if (core_vals.len == 0) return error.EmptyCoreVals;
    return switch (t) {
        .bool => .{ .bool = core_vals[0] != 0 },
        .s8 => .{ .s8 = @bitCast(@as(u8, @truncate(core_vals[0]))) },
        .u8 => .{ .u8 = @truncate(core_vals[0]) },
        .s16 => .{ .s16 = @bitCast(@as(u16, @truncate(core_vals[0]))) },
        .u16 => .{ .u16 = @truncate(core_vals[0]) },
        .s32 => .{ .s32 = @bitCast(core_vals[0]) },
        .u32, .char => .{ .u32 = core_vals[0] },
        .s64 => .{ .s64 = @bitCast(if (core_vals.len > 1) @as(u64, core_vals[1]) << 32 | core_vals[0] else @as(u64, core_vals[0])) },
        .u64 => .{ .u64 = if (core_vals.len > 1) @as(u64, core_vals[1]) << 32 | core_vals[0] else core_vals[0] },
        .f32 => .{ .f32 = core_vals[0] },
        .f64 => .{ .f64 = if (core_vals.len > 1) @as(u64, core_vals[1]) << 32 | core_vals[0] else core_vals[0] },
        .own, .borrow => .{ .handle = decodeResourceWireAbi(core_vals[0]) },
        .future, .stream, .error_context => .{ .handle = core_vals[0] },
        .string => .{ .string = .{
            .ptr = core_vals[0],
            .len = if (core_vals.len > 1) core_vals[1] else 0,
        } },
        .list => .{ .list = .{
            .ptr = core_vals[0],
            .len = if (core_vals.len > 1) core_vals[1] else 0,
        } },
        .map => .{ .map = .{
            .ptr = core_vals[0],
            .len = if (core_vals.len > 1) core_vals[1] else 0,
        } },
        .record, .variant, .tuple, .flags, .enum_, .option, .result, .type_idx => error.CompoundNeedsRegistry,
    };
}

/// Registry-aware flat lift. Handles compound `variant` / `option` /
/// `enum` / `result` / `type_idx` inner types by recursing through the
/// type registry; falls back to `liftFlat` for primitives. Used by the
/// async-canon flat-arg path (executor.popInterfaceValue) when the
/// outer compound's inner type is itself compound — e.g.
/// `option<scheme>` where `scheme = variant { http, https, other(string) }`
/// (#552). Allocates payload nodes through `alloc`.
pub fn liftFlatReg(
    core_vals: []const u32,
    t: ctypes.ValType,
    reg: TypeRegistry,
    alloc: Allocator,
) !InterfaceValue {
    return switch (t) {
        .enum_ => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            if (core_vals.len == 0) break :blk error.EmptyCoreVals;
            const disc = core_vals[0];
            if (disc >= td.enum_.names.len) break :blk error.InvalidDiscriminant;
            break :blk .{ .enum_val = disc };
        },
        .variant => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            if (core_vals.len == 0) break :blk error.EmptyCoreVals;
            const disc = core_vals[0];
            if (disc >= td.variant.cases.len) break :blk error.InvalidDiscriminant;
            const case_type = td.variant.cases[disc].type;
            const payload_ptr: ?*const InterfaceValue = if (case_type) |ct| p: {
                const arm_slots = flattenCount(reg, ct);
                if (1 + arm_slots > core_vals.len) break :blk error.EmptyCoreVals;
                const lifted = try liftFlatReg(core_vals[1 .. 1 + arm_slots], ct, reg, alloc);
                const node = try alloc.create(InterfaceValue);
                node.* = lifted;
                break :p node;
            } else null;
            break :blk .{ .variant_val = .{ .discriminant = disc, .payload = payload_ptr } };
        },
        .option => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            if (core_vals.len == 0) break :blk error.EmptyCoreVals;
            const is_some = core_vals[0] != 0;
            if (!is_some) break :blk .{ .option_val = .{ .is_some = false, .payload = null } };
            const inner = td.option.inner;
            const inner_slots = flattenCount(reg, inner);
            if (1 + inner_slots > core_vals.len) break :blk error.EmptyCoreVals;
            const lifted = try liftFlatReg(core_vals[1 .. 1 + inner_slots], inner, reg, alloc);
            const node = try alloc.create(InterfaceValue);
            node.* = lifted;
            break :blk .{ .option_val = .{ .is_some = true, .payload = node } };
        },
        .result => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            if (core_vals.len == 0) break :blk error.EmptyCoreVals;
            const is_ok = core_vals[0] == 0;
            const arm_type = if (is_ok) td.result.ok else td.result.err;
            const payload_ptr: ?*const InterfaceValue = if (arm_type) |at| p: {
                const arm_slots = flattenCount(reg, at);
                if (1 + arm_slots > core_vals.len) break :blk error.EmptyCoreVals;
                const lifted = try liftFlatReg(core_vals[1 .. 1 + arm_slots], at, reg, alloc);
                const node = try alloc.create(InterfaceValue);
                node.* = lifted;
                break :p node;
            } else null;
            break :blk .{ .result_val = .{ .is_ok = is_ok, .payload = payload_ptr } };
        },
        .type_idx => |idx| blk: {
            const td = reg.get(idx) orelse break :blk error.InvalidTypeIndex;
            const reified: ctypes.ValType = switch (td) {
                .val => |v| v,
                .variant => .{ .variant = idx },
                .option => .{ .option = idx },
                .result => .{ .result = idx },
                .enum_ => .{ .enum_ = idx },
                .list => .{ .list = idx },
                .map => .{ .map = idx },
                .resource => .{ .own = idx },
                else => break :blk error.CompoundNeedsRegistry,
            };
            break :blk try liftFlatReg(core_vals, reified, reg, alloc);
        },
        else => try liftFlat(core_vals, t),
    };
}

/// Lower a primitive interface value to flat core values. Writes into `out`.
/// Returns the number of core values written, or error for compound types.
pub fn lowerFlat(val: InterfaceValue, t: ctypes.ValType, out: []u32) !u32 {
    switch (t) {
        .bool => {
            out[0] = if (val.bool) 1 else 0;
            return 1;
        },
        .s8 => {
            out[0] = @as(u32, @intCast(@as(u8, @bitCast(val.s8))));
            return 1;
        },
        .u8 => {
            out[0] = val.u8;
            return 1;
        },
        .s16 => {
            out[0] = @as(u32, @intCast(@as(u16, @bitCast(val.s16))));
            return 1;
        },
        .u16 => {
            out[0] = val.u16;
            return 1;
        },
        .s32 => {
            out[0] = @bitCast(val.s32);
            return 1;
        },
        .u32, .char => {
            out[0] = val.u32;
            return 1;
        },
        .s64 => {
            const bits: u64 = @bitCast(val.s64);
            out[0] = @truncate(bits);
            if (out.len > 1) out[1] = @truncate(bits >> 32);
            return 2;
        },
        .u64 => {
            out[0] = @truncate(val.u64);
            if (out.len > 1) out[1] = @truncate(val.u64 >> 32);
            return 2;
        },
        .f32 => {
            out[0] = val.f32;
            return 1;
        },
        .f64 => {
            out[0] = @truncate(val.f64);
            if (out.len > 1) out[1] = @truncate(val.f64 >> 32);
            return 2;
        },
        .own, .borrow => {
            out[0] = encodeResourceWireAbi(val.handle);
            return 1;
        },
        .future, .stream, .error_context => {
            out[0] = val.handle;
            return 1;
        },
        .string => {
            out[0] = val.string.ptr;
            if (out.len > 1) out[1] = val.string.len;
            return 2;
        },
        .list => {
            out[0] = val.list.ptr;
            if (out.len > 1) out[1] = val.list.len;
            return 2;
        },
        .map => {
            const pl = if (val == .map) val.map else val.list;
            out[0] = pl.ptr;
            if (out.len > 1) out[1] = pl.len;
            return 2;
        },
        .record, .variant, .tuple, .flags, .enum_, .option, .result, .type_idx => return error.CompoundNeedsRegistry,
    }
}

// ── String encoding ─────────────────────────────────────────────────────────

/// Validate and measure a UTF-8 encoded string in linear memory.
pub fn validateUtf8(memory: []const u8, ptr: u32, len: u32) bool {
    const range = checkedRange(memory.len, ptr, @intCast(len)) orelse return false;
    return std.unicode.utf8ValidateSlice(memory[range.start..range.end]);
}

/// Transcode UTF-8 bytes to UTF-16LE, writing into `out`.
/// Returns the number of u16 code units written.
pub fn utf8ToUtf16(src: []const u8, out: []u16) !u32 {
    var written: u32 = 0;
    var view = std.unicode.Utf8View.initUnchecked(src);
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (written >= out.len) return error.BufferTooSmall;
        if (cp <= 0xFFFF) {
            out[written] = @intCast(cp);
            written += 1;
        } else {
            // Surrogate pair
            if (written + 1 >= out.len) return error.BufferTooSmall;
            const adj = cp - 0x10000;
            out[written] = @intCast(0xD800 + (adj >> 10));
            out[written + 1] = @intCast(0xDC00 + (adj & 0x3FF));
            written += 2;
        }
    }
    return written;
}

/// Decode UTF-16LE bytes from linear memory into a UTF-8 string.
/// Returns a newly-allocated UTF-8 byte slice.
pub fn utf16ToUtf8(mem: []const u8, ptr: u32, code_units: u32, allocator: Allocator) ![]u8 {
    const byte_len = std.math.mul(usize, @intCast(code_units), 2) catch return error.BufferTooSmall;
    const range = checkedRange(mem.len, ptr, byte_len) orelse return error.BufferTooSmall;
    const slice = mem[range.start..range.end];

    // First pass: measure UTF-8 length
    var utf8_len: usize = 0;
    var i: usize = 0;
    while (i < slice.len) : (i += 2) {
        const cu = std.mem.readInt(u16, slice[i..][0..2], .little);
        const cp = blk: {
            if (cu >= 0xD800 and cu <= 0xDBFF) {
                // High surrogate — read low surrogate
                if (i + 2 >= slice.len) return error.BufferTooSmall;
                i += 2;
                const lo = std.mem.readInt(u16, slice[i..][0..2], .little);
                if (lo < 0xDC00 or lo > 0xDFFF) return error.BufferTooSmall;
                break :blk @as(u21, @intCast((@as(u32, cu - 0xD800) << 10) + (lo - 0xDC00) + 0x10000));
            }
            break :blk @as(u21, @intCast(cu));
        };
        utf8_len += std.unicode.utf8CodepointSequenceLength(cp) catch return error.BufferTooSmall;
    }

    // Second pass: encode
    const result = try allocator.alloc(u8, utf8_len);
    errdefer allocator.free(result);
    var out_i: usize = 0;
    i = 0;
    while (i < slice.len) : (i += 2) {
        const cu = std.mem.readInt(u16, slice[i..][0..2], .little);
        const cp = blk: {
            if (cu >= 0xD800 and cu <= 0xDBFF) {
                i += 2;
                const lo = std.mem.readInt(u16, slice[i..][0..2], .little);
                break :blk @as(u21, @intCast((@as(u32, cu - 0xD800) << 10) + (lo - 0xDC00) + 0x10000));
            }
            break :blk @as(u21, @intCast(cu));
        };
        const n = std.unicode.utf8Encode(cp, result[out_i..]) catch return error.BufferTooSmall;
        out_i += n;
    }
    return result;
}

/// latin1+utf16 tagged encoding: bit 31 of length indicates encoding.
/// If bit 31 is clear: Latin-1 (each byte = one code point, all ≤ 0xFF).
/// If bit 31 is set: UTF-16LE, lower 31 bits = code unit count.
pub const LATIN1_UTF16_TAG: u32 = 0x8000_0000;

/// Decode a latin1+utf16 tagged string from linear memory into UTF-8.
pub fn decodeLatin1Utf16(mem: []const u8, ptr: u32, tagged_len: u32, allocator: Allocator) ![]u8 {
    if (tagged_len & LATIN1_UTF16_TAG != 0) {
        // UTF-16 encoded
        const code_units = tagged_len & ~LATIN1_UTF16_TAG;
        return utf16ToUtf8(mem, ptr, code_units, allocator);
    } else {
        // Latin-1 encoded: each byte is a code point ≤ 0xFF
        const range = checkedRange(mem.len, ptr, @intCast(tagged_len)) orelse return error.BufferTooSmall;
        const latin1 = mem[range.start..range.end];
        // Latin-1 → UTF-8: code points 0x80-0xFF become 2-byte sequences
        var utf8_len: usize = 0;
        for (latin1) |b| {
            utf8_len += if (b < 0x80) @as(usize, 1) else @as(usize, 2);
        }
        const result = try allocator.alloc(u8, utf8_len);
        errdefer allocator.free(result);
        var out_i: usize = 0;
        for (latin1) |b| {
            if (b < 0x80) {
                result[out_i] = b;
                out_i += 1;
            } else {
                result[out_i] = 0xC0 | (b >> 6);
                result[out_i + 1] = 0x80 | (b & 0x3F);
                out_i += 2;
            }
        }
        return result;
    }
}

/// Encode a UTF-8 string into UTF-16LE, writing to linear memory at `ptr`.
/// Returns number of UTF-16 code units written.
pub fn encodeUtf16ToMem(mem: []u8, ptr: u32, src: []const u8) !u32 {
    var written: u32 = 0;
    var view = std.unicode.Utf8View.initUnchecked(src);
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        const byte_offset = std.math.mul(usize, @intCast(written), 2) catch return error.BufferTooSmall;
        if (cp <= 0xFFFF) {
            const range = checkedRangeAt(mem.len, ptr, byte_offset, 2) orelse return error.BufferTooSmall;
            std.mem.writeInt(u16, mem[range.start..range.end][0..2], @intCast(cp), .little);
            written += 1;
        } else {
            const range = checkedRangeAt(mem.len, ptr, byte_offset, 4) orelse return error.BufferTooSmall;
            const adj = cp - 0x10000;
            std.mem.writeInt(u16, mem[range.start..][0..2], @intCast(0xD800 + (adj >> 10)), .little);
            std.mem.writeInt(u16, mem[range.start + 2 ..][0..2], @intCast(0xDC00 + (adj & 0x3FF)), .little);
            written += 2;
        }
    }
    return written;
}

// ── Error set ───────────────────────────────────────────────────────────────

pub const AbiError = error{
    CompoundNeedsRegistry,
    InvalidTypeIndex,
    InvalidDiscriminant,
    EmptyCoreVals,
    BufferTooSmall,
    OutOfMemory,
};

pub const strict_canon_max_ptr_len_bytes: usize = 256 * 1024 * 1024;

pub const CanonPtrLenError = error{
    CanonStringLengthExceedsMemory,
    CanonStringRangePastEnd,
    CanonStringImplausibleLength,
    CanonListLengthExceedsMemory,
    CanonListRangePastEnd,
    CanonListImplausibleLength,
    CanonListMisaligned,
};

pub fn validatePtrLen(memory_len: usize, pl: InterfaceValue.PtrLen, kind: enum { string, list }, elem_align: u32, elem_size: u32, context: []const u8) CanonPtrLenError!void {
    if (comptime !config.wamr_strict_canon) return;
    const label = @tagName(kind);
    if (kind == .list and elem_align > 1 and pl.ptr % elem_align != 0) {
        std.log.warn("[{s}] {s} ptr {d} is not aligned to {d}", .{ context, label, pl.ptr, elem_align });
        return error.CanonListMisaligned;
    }
    if (pl.len > strict_canon_max_ptr_len_bytes) {
        std.log.warn("[{s}] {s} length {d} implausibly large — likely garbage register slot", .{ context, label, pl.len });
        return if (kind == .string) error.CanonStringImplausibleLength else error.CanonListImplausibleLength;
    }
    if (pl.len > memory_len) {
        std.log.warn("[{s}] {s} length {d} exceeds memory size {d} (likely wrong memory_idx for canon-lower)", .{ context, label, pl.len, memory_len });
        return if (kind == .string) error.CanonStringLengthExceedsMemory else error.CanonListLengthExceedsMemory;
    }
    const bytes_per_elem = @max(@as(u32, 1), elem_size);
    const byte_len = std.math.mul(usize, @intCast(pl.len), @intCast(bytes_per_elem)) catch {
        std.log.warn("[{s}] {s} length {d} implausibly large — likely garbage register slot", .{ context, label, pl.len });
        return if (kind == .string) error.CanonStringImplausibleLength else error.CanonListImplausibleLength;
    };
    if (byte_len > strict_canon_max_ptr_len_bytes) {
        std.log.warn("[{s}] {s} length {d} implausibly large — likely garbage register slot", .{ context, label, pl.len });
        return if (kind == .string) error.CanonStringImplausibleLength else error.CanonListImplausibleLength;
    }
    const end = std.math.add(usize, @intCast(pl.ptr), byte_len) catch {
        std.log.warn("[{s}] {s} [{d}, {d}) past end of memory size {d}", .{ context, label, pl.ptr, std.math.maxInt(usize), memory_len });
        return if (kind == .string) error.CanonStringRangePastEnd else error.CanonListRangePastEnd;
    };
    if (end > memory_len) {
        std.log.warn("[{s}] {s} [{d}, {d}) past end of memory size {d}", .{ context, label, pl.ptr, end, memory_len });
        return if (kind == .string) error.CanonStringRangePastEnd else error.CanonListRangePastEnd;
    }
}

fn listLayout(reg: TypeRegistry, element: ctypes.ValType) struct { alignment: u32, size: u32 } {
    return .{
        .alignment = @max(@as(u32, 1), alignOfType(reg, element)),
        .size = @max(@as(u32, 1), sizeOfType(reg, element)),
    };
}

/// Canonical ABI entry layout for `map<K, V>` despecialized as `tuple<K, V>`.
pub const MapEntryLayout = struct {
    alignment: u32,
    val_offset: u32,
    size: u32,
};

pub fn mapEntryLayout(reg: TypeRegistry, m: ctypes.MapType) MapEntryLayout {
    const ka = @max(@as(u32, 1), alignOfType(reg, m.key));
    const ks = sizeOfType(reg, m.key);
    const va = @max(@as(u32, 1), alignOfType(reg, m.value));
    const vs = sizeOfType(reg, m.value);
    const entry_align = @max(ka, va);
    const val_offset = alignUp(ks, va);
    const sum: u64 = @as(u64, val_offset) + @as(u64, vs);
    const clamped: u32 = if (sum > std.math.maxInt(u32)) std.math.maxInt(u32) else @intCast(sum);
    const entry_size = alignUp(clamped, entry_align);
    return .{
        .alignment = entry_align,
        .val_offset = val_offset,
        .size = @max(@as(u32, 1), entry_size),
    };
}

pub fn validatePtrLenValue(memory_len: usize, val: InterfaceValue, t: ctypes.ValType, reg: TypeRegistry, context: []const u8) (CanonPtrLenError || error{InvalidTypeIndex})!void {
    if (comptime !config.wamr_strict_canon) return;
    switch (t) {
        .string => try validatePtrLen(memory_len, val.string, .string, 1, 1, context),
        .list => |idx| {
            if (reg.get(idx)) |td| {
                const list = switch (td) {
                    .list => |l| l,
                    else => return error.InvalidTypeIndex,
                };
                const layout = listLayout(reg, list.element);
                try validatePtrLen(memory_len, val.list, .list, layout.alignment, layout.size, context);
            } else {
                try validatePtrLen(memory_len, val.list, .list, 1, 1, context);
            }
        },
        .map => |idx| {
            const pl = if (val == .map) val.map else val.list;
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            const m = switch (td) {
                .map => |mp| mp,
                else => return error.InvalidTypeIndex,
            };
            const layout = mapEntryLayout(reg, m);
            try validatePtrLen(memory_len, pl, .list, layout.alignment, layout.size, context);
        },
        .record => |idx| {
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            for (td.record.fields, val.record_val) |field, field_val| try validatePtrLenValue(memory_len, field_val, field.type, reg, context);
        },
        .tuple => |idx| {
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            for (td.tuple.fields, val.tuple_val) |field_t, field_val| try validatePtrLenValue(memory_len, field_val, field_t, reg, context);
        },
        .variant => |idx| {
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            if (val.variant_val.payload) |payload| if (td.variant.cases[val.variant_val.discriminant].type) |payload_t| try validatePtrLenValue(memory_len, payload.*, payload_t, reg, context);
        },
        .option => |idx| {
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            if (val.option_val.payload) |payload| try validatePtrLenValue(memory_len, payload.*, td.option.inner, reg, context);
        },
        .result => |idx| {
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            const payload_t = if (val.result_val.is_ok) td.result.ok else td.result.err;
            if (payload_t) |pt| if (val.result_val.payload) |payload| try validatePtrLenValue(memory_len, payload.*, pt, reg, context);
        },
        .type_idx => |idx| {
            const td = reg.get(idx) orelse return error.InvalidTypeIndex;
            try validatePtrLenValueFromDef(memory_len, val, td, reg, context);
        },
        else => {},
    }
}

fn validatePtrLenValueFromDef(memory_len: usize, val: InterfaceValue, td: ctypes.TypeDef, reg: TypeRegistry, context: []const u8) (CanonPtrLenError || error{InvalidTypeIndex})!void {
    if (comptime !config.wamr_strict_canon) return;
    switch (td) {
        .val => |inner| try validatePtrLenValue(memory_len, val, inner, reg, context),
        .list => |list| {
            const layout = listLayout(reg, list.element);
            try validatePtrLen(memory_len, val.list, .list, layout.alignment, layout.size, context);
        },
        .map => |m| {
            const pl = if (val == .map) val.map else val.list;
            const layout = mapEntryLayout(reg, m);
            try validatePtrLen(memory_len, pl, .list, layout.alignment, layout.size, context);
        },
        .record => |record| for (record.fields, val.record_val) |field, field_val| try validatePtrLenValue(memory_len, field_val, field.type, reg, context),
        .tuple => |tuple| for (tuple.fields, val.tuple_val) |field_t, field_val| try validatePtrLenValue(memory_len, field_val, field_t, reg, context),
        .variant => |variant| if (val.variant_val.payload) |payload| if (variant.cases[val.variant_val.discriminant].type) |payload_t| try validatePtrLenValue(memory_len, payload.*, payload_t, reg, context),
        .option => |option| if (val.option_val.payload) |payload| try validatePtrLenValue(memory_len, payload.*, option.inner, reg, context),
        .result => |result| {
            const payload_t = if (val.result_val.is_ok) result.ok else result.err;
            if (payload_t) |pt| if (val.result_val.payload) |payload| try validatePtrLenValue(memory_len, payload.*, pt, reg, context);
        },
        else => {},
    }
}

// ── Memory helpers ──────────────────────────────────────────────────────────

const MemRange = struct {
    start: usize,
    end: usize,
};

fn checkedRange(mem_len: usize, ptr: u32, byte_len: usize) ?MemRange {
    return checkedRangeAt(mem_len, ptr, 0, byte_len);
}

fn checkedRangeAt(mem_len: usize, ptr: u32, byte_offset: usize, byte_len: usize) ?MemRange {
    const base: usize = @intCast(ptr);
    const start = std.math.add(usize, base, byte_offset) catch return null;
    const end = std.math.add(usize, start, byte_len) catch return null;
    if (end > mem_len) return null;
    return .{ .start = start, .end = end };
}

fn loadU8(mem: []const u8, ptr: u32) u8 {
    const range = checkedRange(mem.len, ptr, 1) orelse return 0;
    return mem[range.start];
}

fn loadU16(mem: []const u8, ptr: u32) u16 {
    const range = checkedRange(mem.len, ptr, 2) orelse return 0;
    return std.mem.readInt(u16, mem[range.start..range.end][0..2], .little);
}

fn loadU32(mem: []const u8, ptr: u32) u32 {
    return loadU32At(mem, ptr, 0);
}

fn loadU32At(mem: []const u8, ptr: u32, byte_offset: usize) u32 {
    const range = checkedRangeAt(mem.len, ptr, byte_offset, 4) orelse return 0;
    return std.mem.readInt(u32, mem[range.start..range.end][0..4], .little);
}

fn loadU64(mem: []const u8, ptr: u32) u64 {
    const range = checkedRange(mem.len, ptr, 8) orelse return 0;
    return std.mem.readInt(u64, mem[range.start..range.end][0..8], .little);
}

fn storeU8(mem: []u8, ptr: u32, val: u8) void {
    const range = checkedRange(mem.len, ptr, 1) orelse return;
    mem[range.start] = val;
}

/// Zero `byte_len` bytes of `mem` starting at `ptr`, bounded to the
/// backing slice. Used to clear the discriminant-slot padding and
/// unused tail bytes of a `variant` / `option` / `result` before the
/// active arm's data is written, so the lowered region is fully
/// deterministic. Without this, the padding bytes between a 1-byte
/// discriminant and its (wider-aligned) payload retain stale memory
/// from a previous call. Guests that read a discriminant slot as a
/// full `i32` word (rather than a byte load) then observe garbage —
/// e.g. the `wasi:keyvalue` guest helper decodes
/// `result<option<list<u8>>, error>` via `if (w[1] != 1) return null`,
/// so a stale high byte turns a real `some` into a spurious `none`
/// (issue #842). Zeroing here also protects `result<bool, error>`
/// decoders that read the bool slot as a word. (#842)
fn zeroRange(mem: []u8, ptr: u32, byte_len: u32) void {
    const range = checkedRange(mem.len, ptr, byte_len) orelse return;
    @memset(mem[range.start..range.end], 0);
}

fn storeU16(mem: []u8, ptr: u32, val: u16) void {
    const range = checkedRange(mem.len, ptr, 2) orelse return;
    std.mem.writeInt(u16, mem[range.start..range.end][0..2], val, .little);
}

fn storeU32(mem: []u8, ptr: u32, val: u32) void {
    storeU32At(mem, ptr, 0, val);
}

fn storeU32At(mem: []u8, ptr: u32, byte_offset: usize, val: u32) void {
    const range = checkedRangeAt(mem.len, ptr, byte_offset, 4) orelse return;
    std.mem.writeInt(u32, mem[range.start..range.end][0..4], val, .little);
}

fn storeU64(mem: []u8, ptr: u32, val: u64) void {
    const range = checkedRange(mem.len, ptr, 8) orelse return;
    std.mem.writeInt(u64, mem[range.start..range.end][0..8], val, .little);
}

// ── Tests ───────────────────────────────────────────────────────────────────

test "alignment: primitive types" {
    try std.testing.expectEqual(@as(u32, 1), alignment(.bool));
    try std.testing.expectEqual(@as(u32, 4), alignment(.s32));
    try std.testing.expectEqual(@as(u32, 8), alignment(.f64));
    try std.testing.expectEqual(@as(u32, 4), alignment(.string));
    try std.testing.expectEqual(@as(u32, 4), alignment(.{ .own = 0 }));
}

test "alignment: compounds return 0 without registry" {
    try std.testing.expectEqual(@as(u32, 0), alignment(.{ .record = 0 }));
    try std.testing.expectEqual(@as(u32, 0), alignment(.{ .variant = 0 }));
}

test "elemSize: primitive types" {
    try std.testing.expectEqual(@as(u32, 1), elemSize(.bool));
    try std.testing.expectEqual(@as(u32, 4), elemSize(.u32));
    try std.testing.expectEqual(@as(u32, 8), elemSize(.string));
    try std.testing.expectEqual(@as(u32, 8), elemSize(.f64));
}

test "elemSize: compounds return 0 without registry" {
    try std.testing.expectEqual(@as(u32, 0), elemSize(.{ .record = 0 }));
}

test "TypeRegistry: extended types append past component indexspace" {
    // Component with one direct type and a 2-slot indexspace.
    const comp_types = [_]ctypes.TypeDef{
        .{ .val = .u32 },
    };
    const comp_idxspace = [_]?u32{ 0, null };
    var component = std.mem.zeroes(ctypes.Component);
    component.types = &comp_types;
    component.type_indexspace = &comp_idxspace;

    // Extension: two more typedefs (a list and a result), with a
    // compact identity indexspace mapping ext_idx 0 -> 0, 1 -> 1.
    const ext_types = [_]ctypes.TypeDef{
        .{ .list = .{ .element = .u8 } },
        .{ .result = .{ .ok = .u32, .err = null } },
    };
    const ext_idxspace = [_]?u32{ 0, 1 };

    const reg = TypeRegistry.fromExtended(&component, &ext_types, &ext_idxspace);

    // Component-level lookup unchanged.
    const td0 = reg.get(0) orelse return error.TestUnexpectedNull;
    try std.testing.expect(td0 == .val);
    try std.testing.expect(reg.get(1) == null); // null indexspace slot

    // Extension lookups: idx >= base (= component.type_indexspace.len = 2).
    const td_ext0 = reg.get(2) orelse return error.TestUnexpectedNull;
    try std.testing.expect(td_ext0 == .list);
    const td_ext1 = reg.get(3) orelse return error.TestUnexpectedNull;
    try std.testing.expect(td_ext1 == .result);
    try std.testing.expect(reg.get(4) == null); // past extension
}

test "TypeRegistry: fromExtended falls back to component-only when ext empty" {
    const comp_types = [_]ctypes.TypeDef{.{ .val = .u32 }};
    var component = std.mem.zeroes(ctypes.Component);
    component.types = &comp_types;

    const reg = TypeRegistry.fromExtended(&component, &.{}, &.{});
    const td = reg.get(0) orelse return error.TestUnexpectedNull;
    try std.testing.expect(td == .val);
    try std.testing.expect(reg.get(1) == null);
}

test "flatten: basic types" {
    const flat_i32 = flatten(.s32);
    try std.testing.expectEqual(@as(usize, 1), flat_i32.len);
    try std.testing.expectEqual(ctypes.CoreValType.i32, flat_i32[0]);

    const flat_str = flatten(.string);
    try std.testing.expectEqual(@as(usize, 2), flat_str.len);
}

test "loadVal/storeVal: i32 roundtrip" {
    var mem = @as([16]u8, @splat(0));
    try storeVal(&mem, 0, .s32, .{ .s32 = -42 });
    const val = try loadVal(&mem, 0, .s32);
    try std.testing.expectEqual(@as(i32, -42), val.s32);
}

test "loadVal/storeVal: string roundtrip" {
    var mem = @as([16]u8, @splat(0));
    try storeVal(&mem, 0, .string, .{ .string = .{ .ptr = 100, .len = 5 } });
    const val = try loadVal(&mem, 0, .string);
    try std.testing.expectEqual(@as(u32, 100), val.string.ptr);
    try std.testing.expectEqual(@as(u32, 5), val.string.len);
}

test "loadVal: compound types return error" {
    var mem = @as([16]u8, @splat(0));
    try std.testing.expectError(error.CompoundNeedsRegistry, loadVal(&mem, 0, .{ .record = 0 }));
    try std.testing.expectError(error.CompoundNeedsRegistry, loadVal(&mem, 0, .{ .variant = 0 }));
}

test "liftFlat/lowerFlat: bool roundtrip" {
    const vals = [_]u32{1};
    const lifted = try liftFlat(&vals, .bool);
    try std.testing.expect(lifted.bool);

    var out: [2]u32 = undefined;
    const count = try lowerFlat(lifted, .bool, &out);
    try std.testing.expectEqual(@as(u32, 1), count);
    try std.testing.expectEqual(@as(u32, 1), out[0]);
}

test "liftFlat/lowerFlat: string roundtrip" {
    const vals = [_]u32{ 200, 10 };
    const lifted = try liftFlat(&vals, .string);
    try std.testing.expectEqual(@as(u32, 200), lifted.string.ptr);
    try std.testing.expectEqual(@as(u32, 10), lifted.string.len);

    var out: [2]u32 = undefined;
    const count = try lowerFlat(lifted, .string, &out);
    try std.testing.expectEqual(@as(u32, 2), count);
    try std.testing.expectEqual(@as(u32, 200), out[0]);
    try std.testing.expectEqual(@as(u32, 10), out[1]);
}

test "liftFlat: compound types return error" {
    const vals = [_]u32{0};
    try std.testing.expectError(error.CompoundNeedsRegistry, liftFlat(&vals, .{ .record = 0 }));
}

test "validateUtf8: valid and invalid" {
    const mem = "Hello, world!";
    try std.testing.expect(validateUtf8(mem, 0, 13));
    try std.testing.expect(!validateUtf8(mem, 0, 100)); // out of bounds
}

test "canonical memory ranges reject wrapping pointers" {
    const allocator = std.testing.allocator;
    const max_u32 = std.math.maxInt(u32);
    var mem = @as([8]u8, @splat(0));

    try std.testing.expect(!validateUtf8(&mem, max_u32 - 3, 8));
    try std.testing.expectError(error.BufferTooSmall, utf16ToUtf8(&mem, max_u32 - 1, 2, allocator));
    try std.testing.expectError(error.BufferTooSmall, decodeLatin1Utf16(&mem, max_u32 - 3, 8, allocator));
    try std.testing.expectError(error.BufferTooSmall, encodeUtf16ToMem(&mem, max_u32 - 1, "A"));

    const loaded = try loadVal(&mem, max_u32 - 3, .string);
    try std.testing.expectEqual(@as(u32, 0), loaded.string.ptr);
    try std.testing.expectEqual(@as(u32, 0), loaded.string.len);

    try storeVal(&mem, max_u32 - 3, .string, .{ .string = .{ .ptr = 1, .len = 2 } });
    try std.testing.expectEqualSlices(u8, &@as([8]u8, @splat(0)), &mem);
}

test "utf8ToUtf16: basic ASCII" {
    const src = "Hi";
    var out: [4]u16 = undefined;
    const written = try utf8ToUtf16(src, &out);
    try std.testing.expectEqual(@as(u32, 2), written);
    try std.testing.expectEqual(@as(u16, 'H'), out[0]);
    try std.testing.expectEqual(@as(u16, 'i'), out[1]);
}

// ── Compound type layout tests ──────────────────────────────────────────────

test "TypeRegistry: resolve compound types" {
    const types = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &.{
            .{ .name = "x", .type = .s32 },
            .{ .name = "y", .type = .s32 },
        } } },
        .{ .enum_ = .{ .names = &.{ "a", "b", "c" } } },
    };
    const reg = TypeRegistry.fromTypes(&types);

    try std.testing.expect(reg.get(0) != null);
    try std.testing.expect(reg.get(1) != null);
    try std.testing.expect(reg.get(99) == null);
    try std.testing.expect(reg.resolve(.{ .record = 0 }) != null);
    try std.testing.expect(reg.resolve(.s32) == null);
}

test "discriminantSize" {
    try std.testing.expectEqual(@as(u32, 1), discriminantSize(2));
    try std.testing.expectEqual(@as(u32, 1), discriminantSize(255));
    try std.testing.expectEqual(@as(u32, 2), discriminantSize(256));
    try std.testing.expectEqual(@as(u32, 2), discriminantSize(65535));
    try std.testing.expectEqual(@as(u32, 4), discriminantSize(65536));
}

test "sizeOfType/alignOfType: record {s32, s32}" {
    const types = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &.{
            .{ .name = "x", .type = .s32 },
            .{ .name = "y", .type = .s32 },
        } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    try std.testing.expectEqual(@as(u32, 8), sizeOfType(reg, .{ .record = 0 }));
    try std.testing.expectEqual(@as(u32, 4), alignOfType(reg, .{ .record = 0 }));
}

test "sizeOfType/alignOfType: record {u8, u32, u8}" {
    const types = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &.{
            .{ .name = "a", .type = .u8 },
            .{ .name = "b", .type = .u32 },
            .{ .name = "c", .type = .u8 },
        } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    // u8 at 0, pad to 4, u32 at 4, u8 at 8 → size 9 → aligned to 4 → 12
    try std.testing.expectEqual(@as(u32, 12), sizeOfType(reg, .{ .record = 0 }));
    try std.testing.expectEqual(@as(u32, 4), alignOfType(reg, .{ .record = 0 }));
}

test "sizeOfType: enum with 3 cases" {
    const types = [_]ctypes.TypeDef{
        .{ .enum_ = .{ .names = &.{ "a", "b", "c" } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    try std.testing.expectEqual(@as(u32, 1), sizeOfType(reg, .{ .enum_ = 0 }));
}

test "sizeOfType: flags with 33 names" {
    const names = @as([33][]const u8, @splat("f"));
    const types = [_]ctypes.TypeDef{
        .{ .flags = .{ .names = &names } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    // 33 flags → ceil(33/32) = 2 words → 8 bytes
    try std.testing.expectEqual(@as(u32, 8), sizeOfType(reg, .{ .flags = 0 }));
}

test "sizeOfType: option<u32>" {
    const types = [_]ctypes.TypeDef{
        .{ .option = .{ .inner = .u32 } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    // disc(1) + pad to align 4 → offset 4, payload 4 → 8
    try std.testing.expectEqual(@as(u32, 8), sizeOfType(reg, .{ .option = 0 }));
    try std.testing.expectEqual(@as(u32, 4), alignOfType(reg, .{ .option = 0 }));
}

test "sizeOfType: result<u32, u8>" {
    const types = [_]ctypes.TypeDef{
        .{ .result = .{ .ok = .u32, .err = .u8 } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    // disc(1) + pad to 4 → offset 4, max payload = 4 → 8
    try std.testing.expectEqual(@as(u32, 8), sizeOfType(reg, .{ .result = 0 }));
}

test "sizeOfType: variant with mixed payloads" {
    const types = [_]ctypes.TypeDef{
        .{ .variant = .{ .cases = &.{
            .{ .name = "a", .type = .u8 },
            .{ .name = "b", .type = .f64 },
            .{ .name = "c", .type = null },
        } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    // disc 1 byte, max payload align=8 (f64), payload_offset=8, max payload size=8
    // total = alignUp(8+8, 8) = 16
    try std.testing.expectEqual(@as(u32, 16), sizeOfType(reg, .{ .variant = 0 }));
    try std.testing.expectEqual(@as(u32, 8), alignOfType(reg, .{ .variant = 0 }));
}

test "flattenCount: record {s32, f64}" {
    const types = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &.{
            .{ .name = "x", .type = .s32 },
            .{ .name = "y", .type = .f64 },
        } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    try std.testing.expectEqual(@as(u32, 2), flattenCount(reg, .{ .record = 0 }));
}

test "flattenCount: option<u64>" {
    const types = [_]ctypes.TypeDef{
        .{ .option = .{ .inner = .u64 } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    // disc(1) + payload(1) = 2
    try std.testing.expectEqual(@as(u32, 2), flattenCount(reg, .{ .option = 0 }));
}

// ── Compound load/store roundtrip tests ─────────────────────────────────────

test "loadValReg/storeValReg: record {u8, u32} roundtrip" {
    const types = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &.{
            .{ .name = "a", .type = .u8 },
            .{ .name = "b", .type = .u32 },
        } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    var mem = @as([32]u8, @splat(0));

    const val = InterfaceValue{ .record_val = &.{
        .{ .u8 = 42 },
        .{ .u32 = 0xDEADBEEF },
    } };
    try storeValReg(&mem, 0, .{ .record = 0 }, val, reg);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const loaded = try loadValReg(&mem, 0, .{ .record = 0 }, reg, arena.allocator());

    try std.testing.expectEqual(@as(u8, 42), loaded.record_val[0].u8);
    try std.testing.expectEqual(@as(u32, 0xDEADBEEF), loaded.record_val[1].u32);
}

test "loadValReg/storeValReg: enum roundtrip" {
    const types = [_]ctypes.TypeDef{
        .{ .enum_ = .{ .names = &.{ "red", "green", "blue" } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    var mem = @as([4]u8, @splat(0));

    try storeValReg(&mem, 0, .{ .enum_ = 0 }, .{ .enum_val = 2 }, reg);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const loaded = try loadValReg(&mem, 0, .{ .enum_ = 0 }, reg, arena.allocator());
    try std.testing.expectEqual(@as(u32, 2), loaded.enum_val);
}

test "loadValReg/storeValReg: option<u32> some roundtrip" {
    const types = [_]ctypes.TypeDef{
        .{ .option = .{ .inner = .u32 } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    var mem = @as([16]u8, @splat(0));

    var payload_val = InterfaceValue{ .u32 = 999 };
    const val = InterfaceValue{ .option_val = .{ .is_some = true, .payload = &payload_val } };
    try storeValReg(&mem, 0, .{ .option = 0 }, val, reg);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const loaded = try loadValReg(&mem, 0, .{ .option = 0 }, reg, arena.allocator());
    try std.testing.expect(loaded.option_val.is_some);
    try std.testing.expectEqual(@as(u32, 999), loaded.option_val.payload.?.u32);
}

test "loadValReg/storeValReg: option<u32> none roundtrip" {
    const types = [_]ctypes.TypeDef{
        .{ .option = .{ .inner = .u32 } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    var mem = @as([16]u8, @splat(0));

    const val = InterfaceValue{ .option_val = .{ .is_some = false, .payload = null } };
    try storeValReg(&mem, 0, .{ .option = 0 }, val, reg);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const loaded = try loadValReg(&mem, 0, .{ .option = 0 }, reg, arena.allocator());
    try std.testing.expect(!loaded.option_val.is_some);
    try std.testing.expect(loaded.option_val.payload == null);
}

test "loadValReg/storeValReg: result<u32, u8> ok roundtrip" {
    const types = [_]ctypes.TypeDef{
        .{ .result = .{ .ok = .u32, .err = .u8 } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    var mem = @as([16]u8, @splat(0));

    var payload_val = InterfaceValue{ .u32 = 42 };
    const val = InterfaceValue{ .result_val = .{ .is_ok = true, .payload = &payload_val } };
    try storeValReg(&mem, 0, .{ .result = 0 }, val, reg);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const loaded = try loadValReg(&mem, 0, .{ .result = 0 }, reg, arena.allocator());
    try std.testing.expect(loaded.result_val.is_ok);
    try std.testing.expectEqual(@as(u32, 42), loaded.result_val.payload.?.u32);
}

test "loadValReg/storeValReg: flags roundtrip" {
    const types = [_]ctypes.TypeDef{
        .{ .flags = .{ .names = &.{ "read", "write", "exec" } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    var mem = @as([4]u8, @splat(0));

    const words: []const u32 = &.{0b101}; // read + exec
    try storeValReg(&mem, 0, .{ .flags = 0 }, .{ .flags_val = words }, reg);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const loaded = try loadValReg(&mem, 0, .{ .flags = 0 }, reg, arena.allocator());
    try std.testing.expectEqual(@as(u32, 0b101), loaded.flags_val[0]);
}

test "loadValReg/storeValReg: variant roundtrip" {
    const types = [_]ctypes.TypeDef{
        .{ .variant = .{ .cases = &.{
            .{ .name = "none", .type = null },
            .{ .name = "some_u32", .type = .u32 },
        } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    var mem = @as([16]u8, @splat(0));

    // Store case 1 (some_u32) with payload 0x1234
    var payload_val = InterfaceValue{ .u32 = 0x1234 };
    const val = InterfaceValue{ .variant_val = .{ .discriminant = 1, .payload = &payload_val } };
    try storeValReg(&mem, 0, .{ .variant = 0 }, val, reg);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const loaded = try loadValReg(&mem, 0, .{ .variant = 0 }, reg, arena.allocator());
    try std.testing.expectEqual(@as(u32, 1), loaded.variant_val.discriminant);
    try std.testing.expectEqual(@as(u32, 0x1234), loaded.variant_val.payload.?.u32);
}

test "loadValReg: invalid discriminant returns error" {
    const types = [_]ctypes.TypeDef{
        .{ .enum_ = .{ .names = &.{ "a", "b" } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    // Write discriminant 5 (out of range for 2 cases)
    var mem = @as([4]u8, @splat(0));
    mem[0] = 5;

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectError(error.InvalidDiscriminant, loadValReg(&mem, 0, .{ .enum_ = 0 }, reg, arena.allocator()));
}

test "loadValReg: nested record roundtrip" {
    // type 0: record {x: u8, y: u8}
    // type 1: record {inner: type_idx(0), z: u32}
    const types = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &.{
            .{ .name = "x", .type = .u8 },
            .{ .name = "y", .type = .u8 },
        } } },
        .{ .record = .{ .fields = &.{
            .{ .name = "inner", .type = .{ .record = 0 } },
            .{ .name = "z", .type = .u32 },
        } } },
    };
    const reg = TypeRegistry.fromTypes(&types);

    var mem = @as([32]u8, @splat(0));
    // Store nested: inner = {x:10, y:20}, z = 0xABCD
    const inner_val = InterfaceValue{ .record_val = &.{
        .{ .u8 = 10 },
        .{ .u8 = 20 },
    } };
    const outer_val = InterfaceValue{ .record_val = &.{
        inner_val,
        .{ .u32 = 0xABCD },
    } };
    try storeValReg(&mem, 0, .{ .record = 1 }, outer_val, reg);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const loaded = try loadValReg(&mem, 0, .{ .record = 1 }, reg, arena.allocator());

    try std.testing.expectEqual(@as(u8, 10), loaded.record_val[0].record_val[0].u8);
    try std.testing.expectEqual(@as(u8, 20), loaded.record_val[0].record_val[1].u8);
    try std.testing.expectEqual(@as(u32, 0xABCD), loaded.record_val[1].u32);
}

test "loadValReg/storeValReg: tuple roundtrip" {
    const types = [_]ctypes.TypeDef{
        .{ .tuple = .{ .fields = &.{ .u8, .u32, .u8 } } },
    };
    const reg = TypeRegistry.fromTypes(&types);
    var mem = @as([16]u8, @splat(0));

    const val = InterfaceValue{ .tuple_val = &.{
        .{ .u8 = 1 },
        .{ .u32 = 0xFF00 },
        .{ .u8 = 2 },
    } };
    try storeValReg(&mem, 0, .{ .tuple = 0 }, val, reg);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const loaded = try loadValReg(&mem, 0, .{ .tuple = 0 }, reg, arena.allocator());
    try std.testing.expectEqual(@as(u8, 1), loaded.tuple_val[0].u8);
    try std.testing.expectEqual(@as(u32, 0xFF00), loaded.tuple_val[1].u32);
    try std.testing.expectEqual(@as(u8, 2), loaded.tuple_val[2].u8);
}

// ── String encoding tests ──────────────────────────────────────────────────

test "utf16ToUtf8: ASCII" {
    const allocator = std.testing.allocator;
    // "Hi" in UTF-16LE: 0x48 0x00 0x69 0x00
    var mem = [_]u8{ 0x48, 0x00, 0x69, 0x00 };
    const result = try utf16ToUtf8(&mem, 0, 2, allocator);
    defer allocator.free(result);
    try std.testing.expectEqualSlices(u8, "Hi", result);
}

test "utf16ToUtf8: non-ASCII BMP" {
    const allocator = std.testing.allocator;
    // "é" = U+00E9, UTF-16LE: 0xE9 0x00
    var mem = [_]u8{ 0xE9, 0x00 };
    const result = try utf16ToUtf8(&mem, 0, 1, allocator);
    defer allocator.free(result);
    try std.testing.expectEqualSlices(u8, "\xC3\xA9", result);
}

test "utf16ToUtf8: surrogate pair" {
    const allocator = std.testing.allocator;
    // U+1F600 (😀) = D83D DE00 in UTF-16
    var mem = [_]u8{ 0x3D, 0xD8, 0x00, 0xDE };
    const result = try utf16ToUtf8(&mem, 0, 2, allocator);
    defer allocator.free(result);
    try std.testing.expectEqualSlices(u8, "\xF0\x9F\x98\x80", result);
}

test "decodeLatin1Utf16: latin1 mode" {
    const allocator = std.testing.allocator;
    // Latin-1: bytes 0x48 0xE9 → "Hé"
    var mem = [_]u8{ 0x48, 0xE9 };
    const result = try decodeLatin1Utf16(&mem, 0, 2, allocator);
    defer allocator.free(result);
    try std.testing.expectEqualSlices(u8, "H\xC3\xA9", result);
}

test "decodeLatin1Utf16: utf16 mode (tagged)" {
    const allocator = std.testing.allocator;
    // UTF-16 mode: tag bit set, 2 code units for "Hi"
    var mem = [_]u8{ 0x48, 0x00, 0x69, 0x00 };
    const tagged_len = LATIN1_UTF16_TAG | 2;
    const result = try decodeLatin1Utf16(&mem, 0, tagged_len, allocator);
    defer allocator.free(result);
    try std.testing.expectEqualSlices(u8, "Hi", result);
}

test "encodeUtf16ToMem: ASCII" {
    var mem = @as([16]u8, @splat(0));
    const written = try encodeUtf16ToMem(&mem, 0, "Hi");
    try std.testing.expectEqual(@as(u32, 2), written);
    try std.testing.expectEqual(@as(u16, 0x48), std.mem.readInt(u16, mem[0..2], .little));
    try std.testing.expectEqual(@as(u16, 0x69), std.mem.readInt(u16, mem[2..4], .little));
}

test "encodeUtf16ToMem: surrogate pair" {
    var mem = @as([16]u8, @splat(0));
    const written = try encodeUtf16ToMem(&mem, 0, "\xF0\x9F\x98\x80");
    try std.testing.expectEqual(@as(u32, 2), written); // surrogate pair = 2 code units
    try std.testing.expectEqual(@as(u16, 0xD83D), std.mem.readInt(u16, mem[0..2], .little));
    try std.testing.expectEqual(@as(u16, 0xDE00), std.mem.readInt(u16, mem[2..4], .little));
}

test "loadVal/storeVal: list<u8> PtrLen roundtrip" {
    const comp_types = [_]ctypes.TypeDef{
        .{ .list = .{ .element = .u8 } },
    };
    const comp_idxspace = [_]?u32{0};
    var component = std.mem.zeroes(ctypes.Component);
    component.types = &comp_types;
    component.type_indexspace = &comp_idxspace;
    const reg = TypeRegistry.init(&component);

    var mem = @as([32]u8, @splat(0));
    try storeValReg(&mem, 0, .{ .list = 0 }, .{ .list = .{ .ptr = 200, .len = 4 } }, reg);
    const val = try loadValReg(&mem, 0, .{ .list = 0 }, reg, std.testing.allocator);
    try std.testing.expect(val == .list);
    try std.testing.expectEqual(@as(u32, 200), val.list.ptr);
    try std.testing.expectEqual(@as(u32, 4), val.list.len);
}

test "list<u8>: lower elements then load PtrLen roundtrip" {
    const comp_types = [_]ctypes.TypeDef{
        .{ .list = .{ .element = .u8 } },
    };
    const comp_idxspace = [_]?u32{0};
    var component = std.mem.zeroes(ctypes.Component);
    component.types = &comp_types;
    component.type_indexspace = &comp_idxspace;
    const reg = TypeRegistry.init(&component);

    var mem = @as([64]u8, @splat(0));
    const data_off: u32 = 16;
    const bytes_in = [_]u8{ 0xDE, 0xAD, 0xBE, 0xEF };
    for (bytes_in, 0..) |b, i| {
        try storeValReg(&mem, data_off + @as(u32, @intCast(i)), .u8, .{ .u8 = b }, reg);
    }
    try storeValReg(&mem, 0, .{ .list = 0 }, .{ .list = .{ .ptr = data_off, .len = 4 } }, reg);
    const val = try loadValReg(&mem, 0, .{ .list = 0 }, reg, std.testing.allocator);
    try std.testing.expect(val == .list);
    try std.testing.expectEqual(data_off, val.list.ptr);
    try std.testing.expectEqual(@as(u32, 4), val.list.len);
    try std.testing.expectEqualSlices(u8, &bytes_in, mem[val.list.ptr..][0..val.list.len]);
}

test "list<list<u8>>: nested lower/load roundtrip" {
    // type 0: list<u8>; type 1: list<list<u8>>
    const comp_types = [_]ctypes.TypeDef{
        .{ .list = .{ .element = .u8 } },
        .{ .list = .{ .element = .{ .list = 0 } } },
    };
    const comp_idxspace = [_]?u32{ 0, 1 };
    var component = std.mem.zeroes(ctypes.Component);
    component.types = &comp_types;
    component.type_indexspace = &comp_idxspace;
    const reg = TypeRegistry.init(&component);

    var mem = @as([256]u8, @splat(0));
    const inner_a_off: u32 = 16;
    const inner_b_off: u32 = 32;
    @memcpy(mem[inner_a_off..][0..3], &[_]u8{ 0x01, 0x02, 0x03 });
    @memcpy(mem[inner_b_off..][0..2], &[_]u8{ 0x10, 0x20 });

    const outer_off: u32 = 64;
    const inner_a: InterfaceValue = .{ .list = .{ .ptr = inner_a_off, .len = 3 } };
    const inner_b: InterfaceValue = .{ .list = .{ .ptr = inner_b_off, .len = 2 } };
    try storeValReg(&mem, outer_off + 0, .{ .list = 0 }, inner_a, reg);
    try storeValReg(&mem, outer_off + 8, .{ .list = 0 }, inner_b, reg);

    try storeValReg(&mem, 0, .{ .list = 1 }, .{ .list = .{ .ptr = outer_off, .len = 2 } }, reg);

    const outer = try loadValReg(&mem, 0, .{ .list = 1 }, reg, std.testing.allocator);
    try std.testing.expect(outer == .list);
    try std.testing.expectEqual(@as(u32, 2), outer.list.len);

    const child_a = try loadValReg(&mem, outer.list.ptr + 0, .{ .list = 0 }, reg, std.testing.allocator);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0x01, 0x02, 0x03 }, mem[child_a.list.ptr..][0..child_a.list.len]);

    const child_b = try loadValReg(&mem, outer.list.ptr + 8, .{ .list = 0 }, reg, std.testing.allocator);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0x10, 0x20 }, mem[child_b.list.ptr..][0..child_b.list.len]);
}

test "list types: alignment=4, elemSize=8" {
    const comp_types = [_]ctypes.TypeDef{
        .{ .list = .{ .element = .u8 } },
        .{ .list = .{ .element = .{ .list = 0 } } },
    };
    const comp_idxspace = [_]?u32{ 0, 1 };
    var component = std.mem.zeroes(ctypes.Component);
    component.types = &comp_types;
    component.type_indexspace = &comp_idxspace;
    const reg = TypeRegistry.init(&component);

    try std.testing.expectEqual(@as(u32, 4), alignOfType(reg, .{ .list = 0 }));
    try std.testing.expectEqual(@as(u32, 8), sizeOfType(reg, .{ .list = 0 }));
    try std.testing.expectEqual(@as(u32, 4), alignOfType(reg, .{ .list = 1 }));
    try std.testing.expectEqual(@as(u32, 8), sizeOfType(reg, .{ .list = 1 }));
}

test "variant: mixed-arm alignment uses the max across all cases (#520 wave 2)" {
    // Per canon ABI, the variant payload offset is `alignUp(disc_sz, max-payload-align)`.
    // Prior to wave-2 #520, `storeValReg.variant` and `loadValReg.variant`
    // both used the *current arm's* alignment instead of the max, which
    // shifted the payload offset for arms with smaller alignment (e.g.
    // ipv4-sockaddr inside `ip-socket-address` whose ipv6 arm has
    // align=4 vs ipv4 arm's align=2). The guest then read garbage at
    // the shifted offsets — observed end-to-end as
    // `IpAddress::Ipv4((0, 1, 0, 0))` instead of `(127, 0, 0, 1)` for
    // the wasi-testsuite `sockets-tcp-bind` fixture.
    //
    // Mirrors that shape with two cases: case 0 carries u16 (align 2),
    // case 1 carries u32 (align 4). Variant payload must land at
    // offset 4 (alignUp(1, max(2, 4))), not 2 (case-0's alignment).
    const fields_u16 = [_]ctypes.Field{.{ .name = "v", .type = .u16 }};
    const fields_u32 = [_]ctypes.Field{.{ .name = "v", .type = .u32 }};
    const cases = [_]ctypes.Case{
        .{ .name = "a", .type = .{ .record = 0 }, .refines = null },
        .{ .name = "b", .type = .{ .record = 1 }, .refines = null },
    };
    const comp_types = [_]ctypes.TypeDef{
        .{ .record = .{ .fields = &fields_u16 } }, // 0
        .{ .record = .{ .fields = &fields_u32 } }, // 1
        .{ .variant = .{ .cases = &cases } }, // 2
    };
    const comp_idxspace = [_]?u32{ 0, 1, 2 };
    var component = std.mem.zeroes(ctypes.Component);
    component.types = &comp_types;
    component.type_indexspace = &comp_idxspace;
    const reg = TypeRegistry.init(&component);

    // Construct case 0 (the smaller-aligned arm) with value 0xABCD.
    const inner_val = std.testing.allocator.create(InterfaceValue) catch unreachable;
    defer std.testing.allocator.destroy(inner_val);
    const payload_field = std.testing.allocator.alloc(InterfaceValue, 1) catch unreachable;
    defer std.testing.allocator.free(payload_field);
    payload_field[0] = .{ .u16 = 0xABCD };
    inner_val.* = .{ .record_val = payload_field };
    const val: InterfaceValue = .{ .variant_val = .{ .discriminant = 0, .payload = inner_val } };

    var mem: [16]u8 = @splat(0);
    try storeValReg(&mem, 0, .{ .variant = 2 }, val, reg);
    // Payload must land at offset 4 (max align across arms = 4), not 2.
    try std.testing.expectEqual(@as(u8, 0xCD), mem[4]);
    try std.testing.expectEqual(@as(u8, 0xAB), mem[5]);
    // Bytes at offsets 2..3 must remain zero (padding region).
    try std.testing.expectEqual(@as(u8, 0), mem[2]);
    try std.testing.expectEqual(@as(u8, 0), mem[3]);

    // Round-trip: load back and check arm + payload value.
    const loaded = try loadValReg(&mem, 0, .{ .variant = 2 }, reg, std.testing.allocator);
    defer loaded.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 0), loaded.variant_val.discriminant);
    const loaded_payload = loaded.variant_val.payload.?;
    try std.testing.expectEqual(@as(u16, 0xABCD), loaded_payload.record_val[0].u16);
}

test "result<_, E>: store with null ok type does not crash (#520 wave 2)" {
    // `result<_, error-code>` has `ok = null` (no payload). Prior to
    // wave-2 #520 the store path unconditionally unwrapped
    // `res.ok.?`, panicking when the host adapter returned an `ok`
    // variant with the conventional sentinel `tuple_val = &.{}`
    // payload. Confirm the store skips the payload write when
    // `res.ok` is null.
    const err_cases = [_]ctypes.Case{
        .{ .name = "bad", .type = null, .refines = null },
    };
    const comp_types = [_]ctypes.TypeDef{
        .{ .variant = .{ .cases = &err_cases } }, // 0: error-code variant
        .{ .result = .{ .ok = null, .err = .{ .variant = 0 } } }, // 1: result<_, error-code>
    };
    const comp_idxspace = [_]?u32{ 0, 1 };
    var component = std.mem.zeroes(ctypes.Component);
    component.types = &comp_types;
    component.type_indexspace = &comp_idxspace;
    const reg = TypeRegistry.init(&component);

    var mem: [4]u8 = @splat(0);
    const empty_tuple: InterfaceValue = .{ .tuple_val = &.{} };
    const payload = std.testing.allocator.create(InterfaceValue) catch unreachable;
    defer std.testing.allocator.destroy(payload);
    payload.* = empty_tuple;
    const ok_val: InterfaceValue = .{ .result_val = .{ .is_ok = true, .payload = payload } };

    // Must not crash even though `res.ok` is null.
    try storeValReg(&mem, 0, .{ .result = 1 }, ok_val, reg);
    // Discriminant byte 0 == 0 (ok).
    try std.testing.expectEqual(@as(u8, 0), mem[0]);
}

test "encode/decodeResourceWireAbi round-trip (#520 wave 2)" {
    // Wit-bindgen Rust's `Resource<T>::from_handle` asserts
    // `handle != 0 && handle != u32::MAX`. The canon ABI lift/lower
    // layer applies a `slot + 1` offset on `own/borrow` handles so
    // that host-side 0-based slot indices round-trip safely to a
    // non-zero wire value.
    try std.testing.expectEqual(@as(u32, 1), encodeResourceWireAbi(0));
    try std.testing.expectEqual(@as(u32, 2), encodeResourceWireAbi(1));
    try std.testing.expectEqual(@as(u32, 0), decodeResourceWireAbi(1));
    try std.testing.expectEqual(@as(u32, 1), decodeResourceWireAbi(2));
    // The MAX sentinel passes through unchanged so the assertion-
    // failure mode survives observability.
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), encodeResourceWireAbi(std.math.maxInt(u32)));
    // Wire 0 (the "uninitialised" sentinel) decodes to 0, which the
    // adapter-side `lookupSocket(0)` etc. will reject as out-of-range.
    try std.testing.expectEqual(@as(u32, 0), decodeResourceWireAbi(0));
}

test "storeValReg: option discriminant padding is zeroed for full-word reads (#842)" {
    // Regression for #842: `wasi:keyvalue` (and other) guests decode an
    // `option`/`result` discriminant by reading the whole slot as an
    // i32 word (e.g. `if (w[1] != 1) return null`). The discriminant is
    // a single byte, so bytes 1..3 are padding before the (4-aligned)
    // payload. If a prior call left stale bytes there, a real `some`
    // read as a full word looked like a spurious `none`, so results
    // decoded as empty. storeValReg must zero the region first.
    const types = [_]ctypes.TypeDef{
        .{ .option = .{ .inner = .u32 } },
    };
    const reg = TypeRegistry.fromTypes(&types);

    // Pre-dirty the whole buffer so any un-cleared byte is nonzero.
    var mem = @as([16]u8, @splat(0xFF));

    var payload_val = InterfaceValue{ .u32 = 999 };
    const val = InterfaceValue{ .option_val = .{ .is_some = true, .payload = &payload_val } };
    try storeValReg(&mem, 0, .{ .option = 0 }, val, reg);

    // The discriminant slot read as a full little-endian word must be
    // exactly 1 (`some`), not 0x????_??01 with stale high bytes.
    const disc_word = std.mem.readInt(u32, mem[0..4], .little);
    try std.testing.expectEqual(@as(u32, 1), disc_word);
    // Payload lands at offset 4.
    try std.testing.expectEqual(@as(u32, 999), std.mem.readInt(u32, mem[4..8], .little));
}

test "storeValReg: result<option<list<u8>>, error> ok some clears discriminant padding (#842)" {
    // This is the exact shape returned by `wasi:keyvalue` bucket `get`:
    // `result<option<list<u8>>, error>`. The inner `option` has a
    // 4-aligned `list` payload (ptr,len), so the option discriminant
    // slot has 3 padding bytes before the payload. The `wasi:keyvalue`
    // guest decodes the option by reading that slot as a full i32 word
    // (`if (w[1] != 1) return null`), so stale padding turned a real
    // `some` into a spurious `none` and every list decoded as empty
    // (issue #842). Storing into a dirty buffer must leave the option
    // discriminant word == 1.
    const err_cases = [_]ctypes.Case{
        .{ .name = "no-such-store", .type = null, .refines = null },
    };
    const comp_types = [_]ctypes.TypeDef{
        .{ .variant = .{ .cases = &err_cases } }, // 0: error variant
        .{ .list = .{ .element = .u8 } }, // 1: list<u8>
        .{ .option = .{ .inner = .{ .list = 1 } } }, // 2: option<list<u8>>
        .{ .result = .{ .ok = .{ .option = 2 }, .err = .{ .variant = 0 } } }, // 3
    };
    const comp_idxspace = [_]?u32{ 0, 1, 2, 3 };
    var component = std.mem.zeroes(ctypes.Component);
    component.types = &comp_types;
    component.type_indexspace = &comp_idxspace;
    const reg = TypeRegistry.init(&component);

    // Pre-dirty so any un-cleared padding byte is nonzero.
    var mem = @as([32]u8, @splat(0xFF));

    // Build the guest-observed value: ok(some([...])). The list is a
    // PtrLen reference; contents don't matter for this padding check.
    var list_val = InterfaceValue{ .list = .{ .ptr = 100, .len = 3 } };
    var some_val = InterfaceValue{ .option_val = .{ .is_some = true, .payload = &list_val } };
    const ok_val = InterfaceValue{ .result_val = .{ .is_ok = true, .payload = &some_val } };
    try storeValReg(&mem, 0, .{ .result = 3 }, ok_val, reg);

    // result discriminant byte 0 == 0 (ok).
    try std.testing.expectEqual(@as(u8, 0), mem[0]);
    // The inner option starts at offset 4 (4-aligned). Its discriminant
    // slot read as a full word must be exactly 1 (`some`), not
    // 0x????_??01 with stale high bytes — the crux of #842.
    const opt_disc_word = std.mem.readInt(u32, mem[4..8], .little);
    try std.testing.expectEqual(@as(u32, 1), opt_disc_word);
    // list ptr,len land at offsets 8 and 12.
    try std.testing.expectEqual(@as(u32, 100), std.mem.readInt(u32, mem[8..12], .little));
    try std.testing.expectEqual(@as(u32, 3), std.mem.readInt(u32, mem[12..16], .little));
}

test "map<K, V> layout, store/load, flat lift/lower, and validation (WASI 0.3.1)" {
    const types = [_]ctypes.TypeDef{
        .{ .map = .{ .key = .string, .value = .u32 } }, // 0: map<string, u32>
        .{ .map = .{ .key = .u8, .value = .u64 } }, // 1: map<u8, u64>
    };
    const reg = TypeRegistry.fromTypes(&types);

    try std.testing.expectEqual(@as(u32, 4), alignOfType(reg, .{ .map = 0 }));
    try std.testing.expectEqual(@as(u32, 8), sizeOfType(reg, .{ .map = 0 }));
    try std.testing.expectEqual(@as(u32, 2), flattenCount(reg, .{ .map = 0 }));

    const l0 = mapEntryLayout(reg, types[0].map);
    try std.testing.expectEqual(@as(u32, 4), l0.alignment);
    try std.testing.expectEqual(@as(u32, 8), l0.val_offset);
    try std.testing.expectEqual(@as(u32, 12), l0.size);

    const l1 = mapEntryLayout(reg, types[1].map);
    try std.testing.expectEqual(@as(u32, 8), l1.alignment);
    try std.testing.expectEqual(@as(u32, 8), l1.val_offset);
    try std.testing.expectEqual(@as(u32, 16), l1.size);

    var mem: [64]u8 = @splat(0);
    try storeValReg(&mem, 0, .{ .map = 0 }, .{ .map = .{ .ptr = 16, .len = 2 } }, reg);
    const loaded = try loadValReg(&mem, 0, .{ .map = 0 }, reg, std.testing.allocator);
    try std.testing.expect(loaded == .map);
    try std.testing.expectEqual(@as(u32, 16), loaded.map.ptr);
    try std.testing.expectEqual(@as(u32, 2), loaded.map.len);

    var flat: [2]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 2), try lowerFlat(loaded, .{ .map = 0 }, &flat));
    const lifted = try liftFlat(&flat, .{ .map = 0 });
    try std.testing.expect(lifted == .map);
    try std.testing.expectEqual(@as(u32, 16), lifted.map.ptr);
    try std.testing.expectEqual(@as(u32, 2), lifted.map.len);

    try validatePtrLenValue(64, loaded, .{ .map = 0 }, reg, "map-test");
    if (comptime config.wamr_strict_canon) {
        try std.testing.expectError(
            error.CanonListMisaligned,
            validatePtrLenValue(64, .{ .map = .{ .ptr = 4, .len = 1 } }, .{ .map = 1 }, reg, "map-test"),
        );
    }
}
