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

const no_index: u32 = 0xFFFF_FFFF;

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
    if (index == no_index) return none;
    if (index < module.type_digests.len) return module.type_digests[index];
    var hash: Hash = .init(.{});
    updateReference(&hash, index, 0, 0, &.{});
    var digest = hash.finalResult();
    digest[0] = 0xFF;
    return digest;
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

/// Subtypes are accepted for immutable globals, as far as their digest tells.
pub fn globalMatches(global: *const types.GlobalInstance, required: types.GlobalType, reference: Digest) bool {
    const given = global.global_type;
    if (given.mutability != required.mutability) return false;
    const same_reference = eql(global.reference, reference);
    if (given.val_type == required.val_type and same_reference) return true;
    if (given.mutability == .mutable or !given.val_type.isSubtypeOf(required.val_type)) return false;
    return same_reference or (eql(reference, none) and global.reference[0] == 1 + @backingInt(FuncType.Kind.func));
}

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
