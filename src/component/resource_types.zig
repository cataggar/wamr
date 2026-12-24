//! Names the resource types of a component.
//!
//! A handle has a meaning only together with its resource type, and a component can reach
//! one type by several indices: through an alias of an import, an export, or a name in the
//! type of an imported instance. All of them have the same `Id`.

const std = @import("std");
const ctypes = @import("types.zig");
const indexspace = @import("indexspace.zig");

pub const Id = u64;
/// Not a resource type, or one that cannot be named.
pub const unknown: Id = 0;
const foreign_bit: Id = 1 << 63;

/// What a slot of the type index space comes from, as an index into the component.
pub const Source = union(enum) { type: u32, import: u32, alias: u32, @"export": u32 };

/// The type that the component itself defines in `slot`.
pub fn defined(slot: u32) Id {
    return @as(Id, slot) + 1;
}

/// The slot in which the component itself defines the type.
pub fn definedSlot(id: Id) ?u32 {
    return if (id != unknown and id & foreign_bit == 0) @intCast(id - 1) else null;
}

/// A type that is only known by its slot.
pub fn foreignSlot(slot: u32) Id {
    return foreign_bit | slot;
}

/// The resource type that an imported instance exports as `name`.
fn named(import: u32, name: []const u8) Id {
    return std.hash.Wyhash.hash(import, name) | foreign_bit;
}

pub const Origin = struct { import: []const u8, name: []const u8 };

/// The import and the name of a resource type that an imported instance exports.
pub fn origin(component: *const ctypes.Component, id: Id) ?Origin {
    if (id == unknown or definedSlot(id) != null) return null;
    for (component.imports, 0..) |import, i| {
        const index: u32 = @intCast(i);
        for (instanceDecls(component, index) orelse continue) |decl| {
            if (decl != .@"export") continue;
            const e = decl.@"export";
            if (e.desc != .type or e.desc.type != .sub_resource) continue;
            if (named(index, e.name) == id) return .{ .import = import.name, .name = e.name };
        }
    }
    return null;
}

/// The ids of all slots of the type index space.
pub fn collect(allocator: std.mem.Allocator, sources: []const Source, component: *const ctypes.Component) error{OutOfMemory}![]const Id {
    const ids = try allocator.alloc(Id, sources.len);
    for (ids, sources, 0..) |*id, source, i| {
        const slot: u32 = @intCast(i);
        id.* = switch (source) {
            .type => |index| if (component.types[index] == .resource) defined(slot) else unknown,
            .import => |index| switch (component.imports[index].desc.type) {
                .eq => |target| at(ids[0..i], target),
                .sub_resource => foreignSlot(slot),
            },
            .alias => |index| switch (component.aliases[index]) {
                .instance_export => |alias| member(component, ids[0..i], alias.instance_idx, alias.name),
                .outer => foreignSlot(slot),
            },
            .@"export" => |index| at(ids[0..i], component.exports[index].sort_idx.?.idx),
        };
    }
    return ids;
}

/// The type that an instance of `component` exports as `name`.
fn member(component: *const ctypes.Component, ids: []const Id, instance: u32, name: []const u8) Id {
    switch (indexspace.resolveCompInstance(component, instance) orelse return unknown) {
        .imported => |import| {
            const decls = instanceDecls(component, import) orelse return named(import, name);
            var buffer: [512]Id = undefined;
            const slots = slotCount(decls);
            if (slots > buffer.len) return unknown;
            collectInstance(ids, import, decls, buffer[0..slots]);
            var slot: usize = 0;
            for (decls) |decl| switch (decl) {
                .type, .alias => slot += 1,
                .@"export" => |e| if (e.desc == .type) {
                    if (std.mem.eql(u8, e.name, name)) return buffer[slot];
                    slot += 1;
                },
                else => {},
            };
        },
        .local => |index| switch (component.instances[index]) {
            .exports => |exports| for (exports) |e| {
                if (e.sort_idx.sort == .type and std.mem.eql(u8, e.name, name)) return at(ids, e.sort_idx.idx);
            },
            .instantiate => {},
        },
        .aliased => {},
    }
    return unknown;
}

/// The ids of the slots in the type of the instance that has the function, if `decls` is
/// this type. The function uses its types.
pub fn collectForFunction(
    allocator: std.mem.Allocator,
    component: *const ctypes.Component,
    func_idx: u32,
    decls: ?[]const ctypes.Decl,
) error{OutOfMemory}![]const Id {
    const function = indexspace.resolveCompFunc(component, func_idx) orelse return &.{};
    if (decls == null or function != .aliased) return &.{};
    const instance = component.aliases[function.aliased].instance_export.instance_idx;
    const import = switch (indexspace.resolveCompInstance(component, instance) orelse return &.{}) {
        .imported => |import| import,
        else => return &.{},
    };
    const result = try allocator.alloc(Id, slotCount(decls.?));
    collectInstance(component.resource_ids, import, decls.?, result);
    return result;
}

/// The ids of the slots in the type of an imported instance, which `slotCount` counts.
/// `ids` are those of the component.
fn collectInstance(ids: []const Id, import: u32, decls: []const ctypes.Decl, result: []Id) void {
    var slot: usize = 0;
    for (decls) |decl| {
        const id = switch (decl) {
            .type => unknown,
            .alias => |alias| switch (alias) {
                .outer => |outer| if (outer.outer_count == 1) at(ids, outer.idx) else unknown,
                .instance_export => unknown,
            },
            .@"export" => |e| switch (e.desc) {
                .type => |bound| switch (bound) {
                    .eq => |target| at(result[0..slot], target),
                    .sub_resource => named(import, e.name),
                },
                else => continue,
            },
            else => continue,
        };
        result[slot] = id;
        slot += 1;
    }
}

pub fn slotCount(decls: []const ctypes.Decl) usize {
    var count: usize = 0;
    for (decls) |decl| switch (decl) {
        .type, .alias => count += 1,
        .@"export" => |e| count += @intFromBool(e.desc == .type),
        else => {},
    };
    return count;
}

fn instanceDecls(component: *const ctypes.Component, import: u32) ?[]const ctypes.Decl {
    const slot = switch (component.imports[import].desc) {
        .instance => |slot| slot,
        else => return null,
    };
    const index = if (component.type_indexspace.len == 0)
        slot
    else if (slot < component.type_indexspace.len)
        component.type_indexspace[slot] orelse return null
    else
        return null;
    if (index >= component.types.len) return null;
    return switch (component.types[index]) {
        .instance => |instance| instance.decls,
        else => null,
    };
}

fn at(ids: []const Id, index: u32) Id {
    return if (index < ids.len) ids[index] else unknown;
}
