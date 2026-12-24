//! Digests of declared types, to compare types of different modules.
//!
//! The index of a type means something in its own module only. Two types have
//! the same digest if they are equivalent (WebAssembly 3.0, §3.3.2): they have
//! the same place in recursion groups that are the same.

const std = @import("std");
const types = @import("types.zig");

const FuncType = types.FuncType;
const Hash = std.crypto.hash.sha2.Sha256;

/// The first byte tells functions, structs and arrays apart.
pub const Digest = [Hash.digest_length]u8;

/// Stands for what the `ValType`s say completely.
pub const none: Digest = @splat(0);

/// A member of a group: the kind of reference, then an index or a digest.
const Reference = enum(u8) { abstract, own_group, other_group };

/// Indices that do not name a type of the module but say more about a `ValType`.
pub const no_index: u32 = 0xFFFF_FFFF;
/// The type without a value but null: `nofunc` for functions, `none` for the others.
pub const bottom_func: u32 = 0xFFFF_FFFE;
/// `noextern` for `externref`, `noexn` for `exnref`.
pub const bottom_extern: u32 = 0xFFFF_FFFD;
/// A reference that is not null, for a `ValType` that does not say it.
pub const non_null: u32 = 0xFFFF_FFFC;
/// Both.
pub const non_null_bottom: u32 = 0xFFFF_FFFB;

/// Whether the parameters and results say all about a function type: it is
/// final, in no group with others, and names no other type.
fn isPlain(func_type: *const FuncType, group: types.RecGroupInfo) bool {
    if (!func_type.is_final or func_type.supertype_idx != no_index or group.group_size != 1) return false;
    for ([_][]const u32{ func_type.param_tidxs, func_type.result_tidxs }) |tidxs| {
        for (tidxs) |index| if (index != no_index) return false;
    }
    return true;
}

/// Whether a type of the module cannot be compared by its `ValType`s.
pub fn isNeeded(module: *const types.WasmModule) bool {
    for (module.types, module.rec_groups) |*declared, group| {
        if (declared.kind == .func and !isPlain(declared, group)) return true;
    }
    for (module.tables) |table| if (table.elem_tidx != no_index) return true;
    for (module.globals) |global| if (global.global_type.type_idx != no_index) return true;
    for (module.imports) |imp| {
        if (imp.table_type) |table| if (table.elem_tidx != no_index) return true;
        if (imp.global_type) |global| if (global.type_idx != no_index) return true;
    }
    return false;
}

/// Returns the digest of each type of a module whose indices are canonical.
pub fn ofTypes(allocator: std.mem.Allocator, module: *const types.WasmModule) error{OutOfMemory}![]const Digest {
    const digests = try allocator.alloc(Digest, module.types.len);
    var start: u32 = 0;
    while (start < module.types.len) {
        const size = module.rec_groups[start].group_size;
        const first = module.canonical_type_map[start];
        if (first != start) {
            @memcpy(digests[start..][0..size], digests[first..][0..size]);
        } else {
            var group: Hash = .init(.{});
            updateInt(&group, size);
            for (module.types[start..][0..size]) |*member| updateType(&group, member, start, size, digests);
            const of_group = group.finalResult();
            for (digests[start..][0..size], 0..) |*digest, place| {
                var member: Hash = .init(.{});
                member.update(&of_group);
                updateInt(&member, @intCast(place));
                digest.* = member.finalResult();
                digest[0] = 1 + @as(u8, @backingInt(module.types[start + place].kind));
            }
        }
        start += size;
    }
    return digests;
}

fn updateType(hash: *Hash, declared: *const FuncType, start: u32, size: u32, digests: []const Digest) void {
    hash.update(&.{ @backingInt(declared.kind), @intFromBool(declared.is_final) });
    updateReference(hash, declared.supertype_idx, start, size, digests);
    for ([_][]const types.ValType{ declared.params, declared.results, declared.field_types }, [_][]const u32{
        declared.param_tidxs, declared.result_tidxs, declared.field_tidxs,
    }) |value_types, tidxs| {
        updateInt(hash, @intCast(value_types.len));
        hash.update(@ptrCast(value_types));
        for (0..value_types.len) |i| updateReference(hash, if (i < tidxs.len) tidxs[i] else no_index, start, size, digests);
    }
    hash.update(declared.field_muts);
}

fn updateReference(hash: *Hash, index: u32, start: u32, size: u32, digests: []const Digest) void {
    const kind: Reference = if (index >= digests.len) .abstract else if (index >= start and index - start < size) .own_group else .other_group;
    hash.update(&.{@backingInt(kind)});
    switch (kind) {
        .abstract => updateInt(hash, index),
        .own_group => updateInt(hash, index - start),
        .other_group => hash.update(&digests[index]),
    }
}

fn updateInt(hash: *Hash, value: u32) void {
    hash.update(&std.mem.toBytes(std.mem.nativeToLittle(u32, value)));
}

/// The digest of a function type, `none` if its `ValType`s are enough.
pub fn ofSignature(module: *const types.WasmModule, index: u32) Digest {
    if (module.type_digests.len == 0 or isPlain(&module.types[index], module.rec_groups[index])) return none;
    return module.type_digests[index];
}

/// The digest of what a reference refers to, `none` if its `ValType` is enough.
pub fn ofReference(module: *const types.WasmModule, index: u32) Digest {
    return if (index < module.type_digests.len) module.type_digests[index] else ofSpecial(index);
}

/// Whether `ofReference` can have returned the digest.
pub fn isReference(digest: Digest) bool {
    return Referent.kindOf(digest) != null or Referent.specialOf(digest) != null;
}

fn ofSpecial(index: u32) Digest {
    if (index == no_index) return none;
    var hash: Hash = .init(.{});
    updateReference(&hash, index, 0, 0, &.{});
    var digest = hash.finalResult();
    digest[0] = 0xFF;
    return digest;
}

/// The digests of the types that a type is declared below, the nearest first.
pub fn ofSupertypes(allocator: std.mem.Allocator, module: *const types.WasmModule, index: u32) error{OutOfMemory}![]const Digest {
    var supertypes: std.ArrayList(Digest) = .empty;
    errdefer supertypes.deinit(allocator);
    var next = index;
    while (next < module.type_digests.len and module.types[next].supertype_idx < next) {
        next = module.types[next].supertype_idx;
        try supertypes.append(allocator, module.type_digests[next]);
    }
    return supertypes.toOwnedSlice(allocator);
}

/// The digest of the parameters of an exception, for the tag of its type.
pub fn ofParameters(params: []const types.ValType, signature: Digest) Digest {
    var hash: Hash = .init(.{});
    updateInt(&hash, @intCast(params.len));
    hash.update(@ptrCast(params));
    hash.update(&signature);
    return hash.finalResult();
}

// ── Imports ─────────────────────────────────────────────────────────────

pub fn eql(a: Digest, b: Digest) bool {
    return std.mem.eql(u8, &a, &b);
}

/// Whether a table can be imported with this type.
pub fn tableMatches(table: *const types.TableInstance, required: types.TableType, reference: Digest) bool {
    return table.table_type.elem_type == required.elem_type and eql(table.reference, reference) and
        table.table_type.is_table64 == required.is_table64 and
        limitsMatch(table.elements.len, table.table_type.limits.max, required.limits);
}

pub fn memoryMatches(memory: *const types.MemoryInstance, required: types.MemoryType) bool {
    return memory.memory_type.is_memory64 == required.is_memory64 and memory.memory_type.is_shared == required.is_shared and
        limitsMatch(memory.pageCount(), memory.memory_type.limits.max, required.limits);
}

fn limitsMatch(size: u64, max: ?u64, required: types.Limits) bool {
    if (size < required.min) return false;
    const required_max = required.max orelse return true;
    return (max orelse return false) <= required_max;
}

/// An immutable global can also have a subtype of the required type.
pub fn globalMatches(global: *const types.GlobalInstance, required: types.GlobalType, reference: Digest) bool {
    const given = global.global_type;
    if (given.mutability != required.mutability) return false;
    if (given.val_type == required.val_type and eql(global.reference, reference)) return true;
    if (given.mutability == .mutable or !given.val_type.isRef() or !required.val_type.isRef()) return false;
    const wanted: Referent = .of(required.val_type, reference);
    var actual: Referent = .of(given.val_type, global.reference);
    if (wanted.accepts(actual)) return true;
    for (global.supertypes) |supertype| {
        actual.declared = supertype;
        if (wanted.accepts(actual)) return true;
    }
    return false;
}

/// What a reference type of any module refers to.
const Referent = struct {
    /// The abstract type of it. For a declared type it is the one above.
    heap: types.ValType,
    /// The digest of a declared type, else `none`.
    declared: Digest,
    is_bottom: bool,
    is_nullable: bool,

    fn of(value_type: types.ValType, reference: Digest) Referent {
        const nullable_type = value_type.toNullable();
        if (kindOf(reference)) |kind| return .{
            .heap = switch (kind) {
                .func => .funcref,
                .struct_ => .structref,
                .array => .arrayref,
            },
            .declared = reference,
            .is_bottom = false,
            .is_nullable = value_type == nullable_type,
        };
        const special = specialOf(reference) orelse no_index;
        return .{
            .heap = nullable_type,
            .declared = none,
            .is_bottom = value_type == .nullref or special != no_index and special != non_null,
            .is_nullable = value_type == nullable_type and special != non_null and special != non_null_bottom,
        };
    }

    fn kindOf(reference: Digest) ?FuncType.Kind {
        for ([_]FuncType.Kind{ .func, .struct_, .array }) |kind| if (reference[0] == 1 + @as(u8, @backingInt(kind))) return kind;
        return null;
    }

    fn specialOf(reference: Digest) ?u32 {
        for ([_]u32{ no_index, bottom_func, bottom_extern, non_null, non_null_bottom }) |index| if (eql(reference, ofSpecial(index))) return index;
        return null;
    }

    fn accepts(self: Referent, actual: Referent) bool {
        if (actual.is_nullable and !self.is_nullable) return false;
        if (actual.is_bottom) return hierarchy(actual.heap) == hierarchy(self.heap);
        if (!eql(self.declared, none)) return eql(self.declared, actual.declared);
        return !self.is_bottom and actual.heap.isSubtypeOf(self.heap);
    }

    /// Types of different hierarchies have no value in common.
    fn hierarchy(heap: types.ValType) types.ValType {
        return switch (heap) {
            .funcref, .externref, .exnref => heap,
            else => .anyref,
        };
    }
};

/// Whether a function of type `actual` of one module can be used as one of type
/// `expected` of another: the types are the same, or one is declared below.
pub fn functionMatches(actual_module: *const types.WasmModule, actual: u32, expected_module: *const types.WasmModule, expected: u32) bool {
    if (actual >= actual_module.types.len or expected >= expected_module.types.len) return false;
    const wanted = &expected_module.types[expected];
    const wanted_digest = ofSignature(expected_module, expected);
    var index = actual;
    while (true) {
        const candidate = &actual_module.types[index];
        if (candidate.kind == .func and wanted.kind == .func and
            std.mem.eql(types.ValType, candidate.params, wanted.params) and
            std.mem.eql(types.ValType, candidate.results, wanted.results) and
            std.mem.eql(u8, &ofSignature(actual_module, index), &wanted_digest)) return true;
        if (candidate.supertype_idx >= index) return false; // has none
        index = candidate.supertype_idx;
    }
}

test "equivalent types of different modules have the same digest" {
    const testing = std.testing;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const func: FuncType = .{ .params = &.{}, .results = &.{}, .is_final = true };
    const with_ref: FuncType = .{ .params = &.{.funcref}, .results = &.{}, .param_tidxs = &.{0}, .is_final = true };
    const with_second: FuncType = .{ .params = &.{.funcref}, .results = &.{}, .param_tidxs = &.{1}, .is_final = true };
    const with_long: FuncType = .{ .params = &.{.i64}, .results = &.{}, .param_tidxs = &.{no_index}, .is_final = true };
    const alone: types.RecGroupInfo = .{ .group_start = 0, .group_size = 1 };

    var a: types.WasmModule = .{ .types = &.{ func, with_ref, with_long }, .rec_groups = &.{ alone, alone, alone }, .canonical_type_map = &.{ 0, 1, 2 } };
    a.type_digests = try ofTypes(arena.allocator(), &a);
    var b: types.WasmModule = .{ .types = &.{ with_long, func, with_second, with_ref }, .rec_groups = &.{ alone, alone, alone, alone }, .canonical_type_map = &.{ 0, 1, 2, 3 } };
    b.type_digests = try ofTypes(arena.allocator(), &b);

    try testing.expect(functionMatches(&a, 0, &b, 1));
    try testing.expect(functionMatches(&a, 1, &b, 2));
    try testing.expect(!functionMatches(&a, 1, &b, 3)); // refers to another type
    try testing.expect(functionMatches(&a, 2, &b, 0));
    try testing.expectEqualSlices(u8, &none, &ofSignature(&a, 0));
    try testing.expectEqualSlices(u8, &ofReference(&a, 0), &ofReference(&b, 1));
    try testing.expect(!std.mem.eql(u8, &ofReference(&a, 0), &ofReference(&b, 0)));
    try testing.expect(!std.mem.eql(u8, &ofReference(&a, no_index - 1), &none));

    // A group of two is not the same as one of its members alone.
    var c: types.WasmModule = .{
        .types = &.{ func, func },
        .rec_groups = &.{ .{ .group_start = 0, .group_size = 2 }, .{ .group_start = 0, .group_size = 2 } },
        .canonical_type_map = &.{ 0, 1 },
    };
    c.type_digests = try ofTypes(arena.allocator(), &c);
    try testing.expect(!functionMatches(&c, 0, &a, 0));
    try testing.expect(!std.mem.eql(u8, &c.type_digests[0], &c.type_digests[1]));
}

test "an immutable global can be imported as a supertype of its type" {
    const testing = std.testing;
    const Type = struct { types.ValType, Digest };
    var func = none;
    func[0] = 1 + @as(u8, @backingInt(FuncType.Kind.func));
    var other_func = func;
    other_func[1] = 1;
    var structure = none;
    structure[0] = 1 + @as(u8, @backingInt(FuncType.Kind.struct_));

    const funcref: Type = .{ .funcref, none };
    const some_func: Type = .{ .nonfuncref, none };
    const nofunc: Type = .{ .funcref, ofSpecial(bottom_func) };
    const externref: Type = .{ .externref, none };
    const noextern: Type = .{ .externref, ofSpecial(bottom_extern) };
    const exnref: Type = .{ .exnref, none };
    const noexn: Type = .{ .exnref, ofSpecial(bottom_extern) };
    const anyref: Type = .{ .anyref, none };
    const eqref: Type = .{ .eqref, none };
    const i31ref: Type = .{ .i31ref, none };
    const some_i31: Type = .{ .i31ref, ofSpecial(non_null) };
    const structref: Type = .{ .structref, none };
    const nullref: Type = .{ .nullref, ofSpecial(bottom_func) };

    const matching = [_][2]Type{
        .{ some_func, funcref },                                                .{ nofunc, funcref },
        .{ .{ .funcref, func }, funcref },                                      .{ .{ .nonfuncref, func }, some_func },
        .{ nofunc, .{ .funcref, func } },                                       .{ .{ .nonfuncref, func }, .{ .funcref, func } },
        .{ noextern, externref },                                               .{ .{ .nonexternref, none }, externref },
        .{ noexn, exnref },                                                     .{ some_i31, i31ref },
        .{ some_i31, eqref },                                                   .{ i31ref, anyref },
        .{ nullref, i31ref },                                                   .{ nullref, anyref },
        .{ nullref, .{ .funcref, structure } },                                 .{ .{ .funcref, structure }, structref },
        .{ .{ .nonfuncref, structure }, .{ .structref, ofSpecial(non_null) } }, .{ .{ .funcref, structure }, eqref },
    };
    const different = [_][2]Type{
        .{ funcref, some_func },               .{ funcref, nofunc },
        .{ funcref, .{ .funcref, func } },     .{ .{ .funcref, func }, .{ .funcref, other_func } },
        .{ .{ .funcref, func }, some_func },   .{ .{ .funcref, structure }, funcref },
        .{ nofunc, externref },                .{ nofunc, anyref },
        .{ nofunc, some_func },                .{ nofunc, .{ .funcref, structure } },
        .{ noextern, exnref },                 .{ externref, noextern },
        .{ noexn, externref },                 .{ i31ref, some_i31 },
        .{ i31ref, structref },                .{ anyref, eqref },
        .{ nullref, some_i31 },                .{ nullref, funcref },
        .{ nullref, .{ .funcref, func } },     .{ .{ .funcref, structure }, i31ref },
        .{ .{ .i32, none }, .{ .i64, none } }, .{ .{ .i32, none }, funcref },
    };
    // One type is declared below another.
    var below: types.GlobalInstance = .{ .global_type = .{ .val_type = .nonfuncref, .mutability = .immutable }, .value = .{ .i32 = 0 }, .reference = other_func, .supertypes = &.{ structure, func } };
    try testing.expect(globalMatches(&below, .{ .val_type = .funcref, .mutability = .immutable }, func));
    below.global_type.val_type = .funcref;
    try testing.expect(!globalMatches(&below, .{ .val_type = .nonfuncref, .mutability = .immutable }, func));
    below.global_type.mutability = .mutable;
    try testing.expect(!globalMatches(&below, .{ .val_type = .funcref, .mutability = .mutable }, func));

    for ([_][]const [2]Type{ &matching, &different }, [_]bool{ true, false }) |pairs, expected| {
        for (pairs, 0..) |pair, i| {
            errdefer std.debug.print("pair {d} of {}\n", .{ i, expected });
            const given, const required = pair;
            var global: types.GlobalInstance = .{ .global_type = .{ .val_type = given[0], .mutability = .immutable }, .value = .{ .i32 = 0 }, .reference = given[1] };
            try testing.expectEqual(expected, globalMatches(&global, .{ .val_type = required[0], .mutability = .immutable }, required[1]));
            global.global_type.mutability = .mutable;
            try testing.expect(!globalMatches(&global, .{ .val_type = required[0], .mutability = .mutable }, required[1]));
            try testing.expect(globalMatches(&global, global.global_type, given[1]));
        }
    }
}
