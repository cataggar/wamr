//! How the types of a module relate to each other: which are the same, and which
//! is a subtype of which (WebAssembly 3.0, §3.1.2 and §3.3).

const std = @import("std");
const types = @import("../common/types.zig");
const immediates = @import("immediates.zig");

const Type = immediates.Type;
const FuncType = types.FuncType;
const no_index = immediates.no_index;

pub const funcref: Type = .{ .vt = .funcref };
pub const externref: Type = .{ .vt = .externref };
pub const anyref: Type = .{ .vt = .anyref };
pub const eqref: Type = .{ .vt = .eqref };
pub const i31ref: Type = .{ .vt = .i31ref };
pub const arrayref: Type = .{ .vt = .arrayref };
pub const exnref: Type = .{ .vt = .exnref };

/// `Type.tidx` of an operand of any type. Only unreachable code has them.
const any_value = immediates.first_reserved_index;
/// `Type.tidx` of an operand that is a reference of any type.
const any_reference = immediates.first_reserved_index + 1;

pub const unknown: Type = .{ .vt = .i32, .tidx = any_value };
pub const unknown_reference: Type = .{ .vt = .nonfuncref, .tidx = any_reference };

const Heap = enum { func, nofunc, external, noextern, any, eq, i31, structure, array, none, exn, noexn };

fn heapOf(module_types: []const FuncType, reference: Type) Heap {
    if (reference.isIndexed()) return switch (module_types[reference.tidx].kind) {
        .func => .func,
        .struct_ => .structure,
        .array => .array,
    };
    return switch (reference.vt) {
        .funcref, .nonfuncref => if (reference.tidx == immediates.bottom_func) .nofunc else .func,
        .externref, .nonexternref => if (reference.tidx == immediates.bottom_extern) .noextern else .external,
        .exnref => if (reference.tidx == immediates.bottom_extern or reference.tidx == immediates.non_null_bottom) .noexn else .exn,
        .anyref => .any,
        .eqref => .eq,
        .i31ref => .i31,
        .structref => .structure,
        .arrayref => .array,
        .nullref => .none,
        .i32, .i64, .f32, .f64, .v128 => unreachable,
    };
}

fn heapMatches(actual: Heap, expected: Heap) bool {
    if (actual == expected) return true;
    return switch (expected) {
        .func => actual == .nofunc,
        .external => actual == .noextern,
        .exn => actual == .noexn,
        .any => switch (actual) {
            .eq, .i31, .structure, .array, .none => true,
            else => false,
        },
        .eq => switch (actual) {
            .i31, .structure, .array, .none => true,
            else => false,
        },
        .i31, .structure, .array => actual == .none,
        .nofunc, .noextern, .noexn, .none => false,
    };
}

pub fn isNullable(reference: Type) bool {
    return switch (reference.vt) {
        .nonfuncref, .nonexternref => false,
        else => reference.tidx != immediates.non_null and reference.tidx != immediates.non_null_bottom,
    };
}

/// Whether a local, an element or a field can begin without a value.
pub fn hasDefault(value: Type) bool {
    return !value.vt.isRef() or isNullable(value);
}

/// The type of all references that can be compared with one of this type.
pub fn topType(module_types: []const FuncType, reference: Type) Type {
    return switch (heapOf(module_types, reference)) {
        .func, .nofunc => funcref,
        .external, .noextern => externref,
        .exn, .noexn => exnref,
        else => anyref,
    };
}

/// Whether a value of one type can be used where another is expected. The indices
/// have to be canonical.
pub fn matches(module_types: []const FuncType, actual: Type, expected: Type) bool {
    if (actual.eql(expected) or actual.tidx == any_value) return true;
    if (!actual.vt.isRef() or !expected.vt.isRef()) return false;
    if (actual.tidx == any_reference) return true;
    if (isNullable(actual) and !isNullable(expected)) return false;
    if (!expected.isIndexed()) return heapMatches(heapOf(module_types, actual), heapOf(module_types, expected));
    if (actual.isIndexed()) return isSubtype(module_types, actual.tidx, expected.tidx);
    return heapOf(module_types, actual) == @as(Heap, if (module_types[expected.tidx].kind == .func) .nofunc else .none);
}

/// Whether the type with canonical index `sub` is `super` or declared below it.
pub fn isSubtype(module_types: []const FuncType, sub: u32, super: u32) bool {
    var index = sub;
    while (index != super) {
        const next = module_types[index].supertype_idx;
        if (next >= index) return false; // has none
        index = next;
    }
    return true;
}

pub fn parameter(func: *const FuncType, i: usize) Type {
    return .{ .vt = func.params[i], .tidx = indexAt(func.param_tidxs, i) };
}

pub fn result(func: *const FuncType, i: usize) Type {
    return .{ .vt = func.results[i], .tidx = indexAt(func.result_tidxs, i) };
}

/// The type of a field, or of the elements of an array for `i` = 0.
pub fn field(composite: *const FuncType, i: usize) Type {
    return .{ .vt = composite.field_types[i], .tidx = indexAt(composite.field_tidxs, i), .pack = composite.field_muts[i] >> 4 };
}

pub fn isMutable(composite: *const FuncType, i: usize) bool {
    return composite.field_muts[i] & 1 != 0;
}

pub fn indexAt(tidxs: []const u32, i: usize) u32 {
    return if (i < tidxs.len) tidxs[i] else no_index;
}

/// Whether the definition of a type fits its supertype.
pub fn fitsSupertype(module_types: []const FuncType, sub: *const FuncType, super: *const FuncType) bool {
    if (super.is_final or sub.kind != super.kind) return false;
    switch (sub.kind) {
        .func => {
            if (sub.params.len != super.params.len or sub.results.len != super.results.len) return false;
            for (0..sub.params.len) |i| if (!matches(module_types, parameter(super, i), parameter(sub, i))) return false;
            for (0..sub.results.len) |i| if (!matches(module_types, result(sub, i), result(super, i))) return false;
        },
        .struct_, .array => {
            if (sub.field_types.len < super.field_types.len) return false;
            for (0..super.field_types.len) |i| {
                const mutable = isMutable(super, i);
                if (isMutable(sub, i) != mutable) return false;
                if (!storageMatches(module_types, field(sub, i), field(super, i))) return false;
                if (mutable and !storageMatches(module_types, field(super, i), field(sub, i))) return false;
            }
        },
    }
    return true;
}

/// Like `matches` for the types of fields and elements.
pub fn storageMatches(module_types: []const FuncType, actual: Type, expected: Type) bool {
    return actual.pack == expected.pack and matches(module_types, actual, expected);
}

/// Finds equivalent types and lets every reference to one of them name the first.
/// Two types are equivalent if they have the same place in groups that are the
/// same. Returns the index of the first equivalent type for each.
pub fn canonicalize(allocator: std.mem.Allocator, module_types: []const FuncType, groups: []const types.RecGroupInfo) error{OutOfMemory}![]const u32 {
    const canonical = try allocator.alloc(u32, module_types.len);
    var known: std.HashMapUnmanaged(u32, void, GroupContext, std.hash_map.default_max_load_percentage) = .empty;
    defer known.deinit(allocator);
    const context: GroupContext = .{ .types = module_types, .groups = groups };
    var start: u32 = 0;
    while (start < module_types.len) {
        const size = groups[start].group_size;
        // References to types before the group are to the first equivalent ones.
        for (module_types[start..][0..size]) |*member| rename(member, 0, start, canonical);
        const entry = try known.getOrPutContext(allocator, start, context);
        const first = entry.key_ptr.*;
        for (canonical[start..][0..size], first..) |*index, i| index.* = @intCast(i);
        if (first != start) {
            for (module_types[start..][0..size]) |*member| rename(member, start, start + size, canonical);
        }
        start += size;
    }
    return canonical;
}

/// Replaces the references of a type to those from `begin` to `end`.
fn rename(member: *const FuncType, begin: u32, end: u32, canonical: []const u32) void {
    // The loader has allocated these for this module.
    for ([_][]const u32{ member.param_tidxs, member.result_tidxs, member.field_tidxs }) |tidxs| {
        for (@constCast(tidxs)) |*index| {
            if (index.* >= begin and index.* < end) index.* = canonical[index.*];
        }
    }
    const super = &@constCast(member).supertype_idx;
    if (super.* >= begin and super.* < end) super.* = canonical[super.*];
}

const GroupContext = struct {
    types: []const FuncType,
    groups: []const types.RecGroupInfo,

    /// A reference to a member of its own group is known by the place in it.
    fn relative(self: GroupContext, start: u32, index: u32) u64 {
        const own = index >= start and index - start < self.groups[start].group_size;
        return if (own) index - start else @as(u64, index) + (1 << 32);
    }

    fn members(self: GroupContext, start: u32) []const FuncType {
        return self.types[start..][0..self.groups[start].group_size];
    }

    pub fn hash(self: GroupContext, start: u32) u64 {
        var hasher: std.hash.Wyhash = .init(self.groups[start].group_size);
        for (self.members(start)) |*member| {
            std.hash.autoHash(&hasher, .{ member.kind, member.is_final, member.params.len, member.results.len, self.relative(start, member.supertype_idx) });
            hasher.update(@ptrCast(member.params));
            hasher.update(@ptrCast(member.results));
            hasher.update(@ptrCast(member.field_types));
            hasher.update(member.field_muts);
            for ([_][]const u32{ member.param_tidxs, member.result_tidxs, member.field_tidxs }) |tidxs| {
                for (tidxs) |index| std.hash.autoHash(&hasher, self.relative(start, index));
            }
        }
        return hasher.final();
    }

    pub fn eql(self: GroupContext, a: u32, b: u32) bool {
        if (self.groups[a].group_size != self.groups[b].group_size) return false;
        for (self.members(a), self.members(b)) |*x, *y| {
            if (x.kind != y.kind or x.is_final != y.is_final or
                self.relative(a, x.supertype_idx) != self.relative(b, y.supertype_idx) or
                !std.mem.eql(types.ValType, x.params, y.params) or
                !std.mem.eql(types.ValType, x.results, y.results) or
                !std.mem.eql(types.ValType, x.field_types, y.field_types) or
                !std.mem.eql(u8, x.field_muts, y.field_muts)) return false;
            for ([_][2][]const u32{
                .{ x.param_tidxs, y.param_tidxs }, .{ x.result_tidxs, y.result_tidxs }, .{ x.field_tidxs, y.field_tidxs },
            }) |pair| {
                for (pair[0], pair[1]) |i, j| if (self.relative(a, i) != self.relative(b, j)) return false;
            }
        }
        return true;
    }
};
