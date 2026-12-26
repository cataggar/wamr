//! Refuses component types that nest too deeply.
//!
//! The canonical ABI and the code that lifts, lowers and copies values recurse
//! once per level of a value type, and a value nests no deeper than its type.
//! A chain of types such as `option<option<…>>` could otherwise exhaust the
//! native stack. As in wasmparser and Wasmtime, a primitive, a resource and a
//! handle have depth 1; each list, record, option, stream, future and other
//! compound type and each function type adds 1 to its deepest part; an instance
//! type adds 1 to its deepest export, and a component type and a component add
//! 1 to their deepest import or export. A depth above `max_depth` is refused.
//!
//! Each scope of types is a component or an instance or component type declared
//! in it; its slots are its type index space. A scope is checked once, in the
//! order of its declarations, and a type exported by an instance is resolved
//! through the type of the instance. A type may refer only to types before it,
//! so each depth is computed once from known depths, and a reference to a type
//! that is not known yet is refused. Nested scopes are checked with an explicit
//! stack, so nothing recurses here.
//!
//! A type that is not resolved here counts as a primitive: one exported by an
//! instance of a nested component, or aliased from the component around a
//! nested component. The canonical ABI does not resolve such a type either (its
//! slot stays empty), so nothing recurses through it.

const std = @import("std");
const ctypes = @import("types.zig");
const resource_types = @import("resource_types.zig");

pub const max_depth = 100;

pub const Error = error{ TypeNestingTooDeep, InvalidEncoding, OutOfMemory };

const unknown: u8 = 0;

const Ref = struct { scope: *Scope, def: u32 };

/// A type in an index space.
const Slot = union(enum) {
    def: Ref,
    /// A type without a definition: a resource, or a type that is not resolved.
    depth: u8,
    /// A type of the component that the check has not reached yet.
    pending,
};

const opaque_type: Slot = .{ .depth = 1 };

/// What is known of an instance: the declarations of its type, or its inline exports.
const Instance = union(enum) {
    unknown,
    typed: *const Scope,
    inline_exports: *const InlineExports,
};

const InlineExports = struct {
    component: *const Scope,
    by_name: std.StringHashMapUnmanaged(ctypes.SortIdx) = .empty,
};

const Scope = struct {
    parent: ?*const Scope,
    defs: []const ctypes.TypeDef,
    /// Per definition: `unknown` or the depth.
    depths: []u8,
    /// Per definition of a component or instance type: the scope of its declarations.
    bodies: []?*const Scope,
    types: std.ArrayList(Slot) = .empty,
    instances: std.ArrayList(Instance) = .empty,
    /// For the declarations of an instance or component type: the exports, and the depth of the type.
    exports: std.StringHashMapUnmanaged(ctypes.ExternDesc) = .empty,
    depth: u32 = 1,

    /// The type at `index`, which must be known.
    fn slot(scope: *const Scope, index: u32) Error!Slot {
        if (index >= scope.types.items.len) return error.InvalidEncoding;
        return switch (scope.types.items[index]) {
            .pending => error.InvalidEncoding,
            else => |known| known,
        };
    }

    fn instance(scope: *const Scope, index: u32) Instance {
        return if (index < scope.instances.items.len) scope.instances.items[index] else .unknown;
    }
};

/// Check the types of a component, and its imports and exports. `type_sources` says where each
/// type comes from that the loader did not resolve to a definition.
pub fn check(allocator: std.mem.Allocator, component: *const ctypes.Component, type_sources: []const resource_types.Source) Error!void {
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    var checker: Checker = .{ .arena = arena.allocator() };
    const top = try checker.newScope(null, component.types);
    try top.types.ensureTotalCapacityPrecise(checker.arena, component.type_indexspace.len);
    for (component.type_indexspace) |def| {
        const index = def orelse {
            top.types.appendAssumeCapacity(.pending);
            continue;
        };
        if (index >= component.types.len) return error.InvalidEncoding;
        top.types.appendAssumeCapacity(.{ .def = .{ .scope = top, .def = index } });
    }
    // The loader appends the types that it copies out of the types of imported instances after
    // the others. They refer only to each other, each to those before it, and an alias before
    // them can refer to them.
    const copied = @min(type_sources.len, top.types.items.len);
    for (copied..top.types.items.len) |index| try checker.topType(top, component, type_sources, @intCast(index));
    for (0..copied) |index| try checker.topType(top, component, type_sources, @intCast(index));
    for (0..component.types.len) |index| try checker.ensureDef(.{ .scope = top, .def = @intCast(index) });
    for (component.imports) |imp| try limitPart(try externDepth(top, imp.desc));
    for (component.exports) |exp| if (exp.sort_idx) |item| switch (item.sort) {
        .type => try limitPart(try slotDepth(try top.slot(item.idx))),
        .instance => switch (try checker.topInstance(top, component, item.idx)) {
            .typed => |body| try limitPart(body.depth),
            else => {},
        },
        else => {},
    };
}

/// A component or a type around a part of `depth` has depth `depth + 1`.
fn limitPart(depth: u32) Error!void {
    if (depth >= max_depth) return error.TypeNestingTooDeep;
}

/// Declarations of a component or instance type that are being checked.
const Body = struct {
    owner: Ref,
    scope: *Scope,
    decls: []const ctypes.Decl,
    next: usize = 0,
    next_def: u32 = 0,
    deepest: u32 = 0,
};

fn declsOf(ref: Ref) ?[]const ctypes.Decl {
    return switch (ref.scope.defs[ref.def]) {
        .component => |t| t.decls,
        .instance => |t| t.decls,
        else => null,
    };
}

const Checker = struct {
    arena: std.mem.Allocator,
    bodies: std.ArrayList(Body) = .empty,

    fn newScope(checker: *Checker, parent: ?*const Scope, defs: []const ctypes.TypeDef) Error!*Scope {
        const scope = try checker.arena.create(Scope);
        const depths = try checker.arena.alloc(u8, defs.len);
        @memset(depths, unknown);
        const bodies = try checker.arena.alloc(?*const Scope, defs.len);
        @memset(bodies, null);
        scope.* = .{ .parent = parent, .defs = defs, .depths = depths, .bodies = bodies };
        return scope;
    }

    /// Resolve a type of the component. Those before it are resolved.
    fn topType(checker: *Checker, top: *Scope, component: *const ctypes.Component, type_sources: []const resource_types.Source, index: u32) Error!void {
        switch (top.types.items[index]) {
            .def => |ref| return checker.ensureDef(ref),
            .depth => return,
            .pending => {},
        }
        const source: resource_types.Source = if (index < type_sources.len) type_sources[index] else .{ .type = 0 };
        top.types.items[index] = switch (source) {
            .type => opaque_type,
            .alias => |a| if (a >= component.aliases.len) opaque_type else switch (component.aliases[a]) {
                .instance_export => |ie| if (ie.sort != .type) opaque_type else try exportedType(try checker.topInstance(top, component, ie.instance_idx), ie.name),
                .outer => opaque_type,
            },
            .import => |i| if (i < component.imports.len and component.imports[i].desc == .type) try bound(top, component.imports[i].desc.type) else opaque_type,
            .@"export" => |e| if (e < component.exports.len and component.exports[e].sort_idx != null) try top.slot(component.exports[e].sort_idx.?.idx) else opaque_type,
        };
    }

    /// The instance at `index` of the component. Those before it are resolved first, in order.
    fn topInstance(checker: *Checker, top: *Scope, component: *const ctypes.Component, index: u32) Error!Instance {
        if (index >= component.comp_instance_indexspace.len) return .unknown;
        while (top.instances.items.len <= index) {
            const next = try checker.resolveTopInstance(top, component, component.comp_instance_indexspace[top.instances.items.len]);
            try top.instances.append(checker.arena, next);
        }
        return top.instances.items[index];
    }

    fn resolveTopInstance(checker: *Checker, top: *const Scope, component: *const ctypes.Component, contributor: ctypes.CompInstanceContributor) Error!Instance {
        switch (contributor) {
            .import => |i| if (i < component.imports.len and component.imports[i].desc == .instance)
                return instanceOfType(try top.slot(component.imports[i].desc.instance)),
            .instance => |i| if (i < component.instances.len and component.instances[i] == .exports) {
                const exports = try checker.arena.create(InlineExports);
                exports.* = .{ .component = top };
                for (component.instances[i].exports) |exp| try exports.by_name.put(checker.arena, exp.name, exp.sort_idx);
                return .{ .inline_exports = exports };
            },
            .alias => |a| if (a < component.aliases.len and component.aliases[a] == .instance_export) {
                const ie = component.aliases[a].instance_export;
                if (ie.sort == .instance) return exportedInstance(top.instance(ie.instance_idx), ie.name);
            },
            .exported_alias => |e| if (e < component.exports.len) if (component.exports[e].sort_idx) |item|
                return top.instance(item.idx),
        }
        return .unknown;
    }

    /// Compute the depth of a definition. That of a component or instance type is checked with
    /// its declarations, and those of the types declared in it, with an explicit stack of scopes.
    fn ensureDef(checker: *Checker, ref: Ref) Error!void {
        if (ref.scope.depths[ref.def] != unknown) return;
        if (declsOf(ref) == null) return setDepth(ref);
        std.debug.assert(checker.bodies.items.len == 0);
        try checker.open(ref);
        while (checker.bodies.items.len > 0) {
            const body = &checker.bodies.items[checker.bodies.items.len - 1];
            if (body.next == body.decls.len) {
                try checker.close();
                continue;
            }
            const scope = body.scope;
            const decl = body.decls[body.next];
            body.next += 1;
            const depth: u32 = switch (decl) {
                .core_type => continue,
                .type => {
                    const def: Ref = .{ .scope = scope, .def = body.next_def };
                    body.next_def += 1;
                    try scope.types.append(checker.arena, .{ .def = def });
                    if (declsOf(def) != null) try checker.open(def) else try setDepth(def);
                    continue;
                },
                .alias => |a| {
                    try checker.alias(scope, a);
                    continue;
                },
                .import => |imp| try checker.declareExtern(scope, imp.name, imp.desc, false),
                .@"export" => |exp| try checker.declareExtern(scope, exp.name, exp.desc, true),
            };
            const top = &checker.bodies.items[checker.bodies.items.len - 1];
            top.deepest = @max(top.deepest, depth);
        }
    }

    /// Start to check the declarations of the component or instance type `owner`.
    fn open(checker: *Checker, owner: Ref) Error!void {
        const decls = declsOf(owner).?;
        var count: u32 = 0;
        for (decls) |decl| count += @intFromBool(decl == .type);
        const defs = try checker.arena.alloc(ctypes.TypeDef, count);
        count = 0;
        for (decls) |decl| if (decl == .type) {
            defs[count] = decl.type;
            count += 1;
        };
        const scope = try checker.newScope(owner.scope, defs);
        try checker.bodies.append(checker.arena, .{ .owner = owner, .scope = scope, .decls = decls });
    }

    /// Finish the declarations on top of the stack: their type adds 1 to its deepest import or export.
    fn close(checker: *Checker) Error!void {
        const body = checker.bodies.pop().?;
        try limitPart(body.deepest);
        body.scope.depth = body.deepest + 1;
        body.owner.scope.bodies[body.owner.def] = body.scope;
        body.owner.scope.depths[body.owner.def] = @intCast(body.scope.depth);
    }

    fn alias(checker: *Checker, scope: *Scope, a: ctypes.Alias) Error!void {
        switch (a) {
            .outer => |outer| if (outer.sort == .type) try scope.types.append(checker.arena, try outerSlot(scope, outer.outer_count, outer.idx)),
            .instance_export => |ie| switch (ie.sort) {
                .type => try scope.types.append(checker.arena, try exportedType(scope.instance(ie.instance_idx), ie.name)),
                .instance => try scope.instances.append(checker.arena, try exportedInstance(scope.instance(ie.instance_idx), ie.name)),
                else => {},
            },
        }
    }

    /// Add an import or export to the index spaces of `scope`, and return its depth.
    fn declareExtern(checker: *Checker, scope: *Scope, name: []const u8, desc: ctypes.ExternDesc, is_export: bool) Error!u32 {
        switch (desc) {
            .type => |type_bound| try scope.types.append(checker.arena, try bound(scope, type_bound)),
            .instance => |index| try scope.instances.append(checker.arena, instanceOfType(try scope.slot(index))),
            else => {},
        }
        if (is_export) try scope.exports.put(checker.arena, name, desc);
        return externDepth(scope, desc);
    }
};

fn externDepth(scope: *const Scope, desc: ctypes.ExternDesc) Error!u32 {
    return switch (desc) {
        .module => 1,
        .type => |type_bound| slotDepth(try bound(scope, type_bound)),
        .func, .component, .instance => |index| slotDepth(try scope.slot(index)),
        .value => |val_type| valDepth(scope, val_type),
    };
}

fn slotDepth(slot: Slot) Error!u32 {
    return switch (slot) {
        .def => |ref| if (ref.scope.depths[ref.def] == unknown) error.InvalidEncoding else ref.scope.depths[ref.def],
        .depth => |depth| depth,
        .pending => error.InvalidEncoding,
    };
}

fn setDepth(ref: Ref) Error!void {
    const depth = try defDepth(ref.scope, ref.scope.defs[ref.def]);
    if (depth > max_depth) return error.TypeNestingTooDeep;
    ref.scope.depths[ref.def] = @intCast(depth);
}

fn bound(scope: *const Scope, type_bound: ctypes.TypeBound) Error!Slot {
    return switch (type_bound) {
        .eq => |index| scope.slot(index),
        .sub_resource => opaque_type,
    };
}

fn outerSlot(scope: *const Scope, outer_count: u32, index: u32) Error!Slot {
    var outer = scope;
    for (0..outer_count) |_| outer = outer.parent orelse return opaque_type;
    return outer.slot(index);
}

fn instanceOfType(slot: Slot) Instance {
    const ref = switch (slot) {
        .def => |ref| ref,
        else => return .unknown,
    };
    if (ref.scope.defs[ref.def] != .instance) return .unknown;
    return if (ref.scope.bodies[ref.def]) |body| .{ .typed = body } else .unknown;
}

fn exportedType(instance: Instance, name: []const u8) Error!Slot {
    switch (instance) {
        .unknown => {},
        .typed => |body| if (body.exports.get(name)) |desc| if (desc == .type) return bound(body, desc.type),
        .inline_exports => |exports| if (exports.by_name.get(name)) |item| if (item.sort == .type) return exports.component.slot(item.idx),
    }
    return opaque_type;
}

fn exportedInstance(instance: Instance, name: []const u8) Error!Instance {
    switch (instance) {
        .unknown => {},
        .typed => |body| if (body.exports.get(name)) |desc| if (desc == .instance) return instanceOfType(try body.slot(desc.instance)),
        .inline_exports => |exports| if (exports.by_name.get(name)) |item| if (item.sort == .instance) return exports.component.instance(item.idx),
    }
    return .unknown;
}

/// The depth of a definition other than a component or instance type, from the known depths of
/// the types it refers to.
fn defDepth(scope: *const Scope, def: ctypes.TypeDef) Error!u32 {
    var deepest: u32 = 0;
    switch (def) {
        .val => |v| return valDepth(scope, v),
        .record => |r| for (r.fields) |field| {
            deepest = @max(deepest, try valDepth(scope, field.type));
        },
        .variant => |v| for (v.cases) |case| if (case.type) |t| {
            deepest = @max(deepest, try valDepth(scope, t));
        },
        .list => |l| deepest = try valDepth(scope, l.element),
        .map => |m| deepest = @max(try valDepth(scope, m.key), try valDepth(scope, m.value)),
        .tuple => |t| for (t.fields) |field| {
            deepest = @max(deepest, try valDepth(scope, field));
        },
        .option => |o| deepest = try valDepth(scope, o.inner),
        .result => |r| for ([_]?ctypes.ValType{ r.ok, r.err }) |maybe| if (maybe) |t| {
            deepest = @max(deepest, try valDepth(scope, t));
        },
        .func => |f| {
            for (f.params) |param| deepest = @max(deepest, try valDepth(scope, param.type));
            switch (f.results) {
                .none => {},
                .unnamed => |t| deepest = @max(deepest, try valDepth(scope, t)),
                .named => |named| for (named) |result| {
                    deepest = @max(deepest, try valDepth(scope, result.type));
                },
            }
        },
        .flags, .enum_, .resource => {},
        .component, .instance => return error.InvalidEncoding,
    }
    return deepest + 1;
}

/// A stream or future adds a level to its payload; any other value type refers to a type or is a primitive.
fn valDepth(scope: *const Scope, val_type: ctypes.ValType) Error!u32 {
    const index: u32, const own_level: u32 = switch (val_type) {
        .record, .variant, .list, .map, .tuple, .flags, .enum_, .option, .result, .type_idx => |i| .{ i, 0 },
        .future, .stream => |payload| switch (ctypes.decodeStreamFutureInner(payload)) {
            .typeidx => |i| .{ i, 1 },
            .primitive => return 2,
            .empty => return 1,
        },
        else => return 1,
    };
    return try slotDepth(try scope.slot(index)) + own_level;
}

fn emptyComponent() ctypes.Component {
    return .{ .core_modules = &.{}, .core_instances = &.{}, .core_types = &.{}, .components = &.{}, .instances = &.{}, .aliases = &.{}, .types = &.{}, .canons = &.{}, .imports = &.{}, .exports = &.{} };
}

/// Check a component with only the types `defs`, each in the slot of its index.
fn checkTypes(defs: []const ctypes.TypeDef) Error!void {
    const indexspace = try std.testing.allocator.alloc(?u32, defs.len);
    defer std.testing.allocator.free(indexspace);
    for (indexspace, 0..) |*slot, i| slot.* = @intCast(i);
    var component = emptyComponent();
    component.types = defs;
    component.type_indexspace = indexspace;
    return check(std.testing.allocator, &component, &.{});
}

fn optionChain(defs: []ctypes.TypeDef, deepest_first: bool) void {
    for (defs, 0..) |*def, i| {
        const last = if (deepest_first) i + 1 == defs.len else i == 0;
        def.* = .{ .option = .{ .inner = if (last) .u8 else .{ .type_idx = @intCast(if (deepest_first) i + 1 else i - 1) } } };
    }
}

test "depth 100 is accepted and 101 refused" {
    var defs: [100]ctypes.TypeDef = undefined;
    optionChain(defs[0..99], false);
    try checkTypes(defs[0..99]);
    optionChain(&defs, false);
    try std.testing.expectError(error.TypeNestingTooDeep, checkTypes(&defs));
}

test "a type may refer only to the types before it" {
    var chain: [3]ctypes.TypeDef = undefined;
    optionChain(&chain, true);
    try std.testing.expectError(error.InvalidEncoding, checkTypes(&chain));
    // A tuple of 40,000 types is checked in one pass, before or after them.
    const count = 40_000;
    const allocator = std.testing.allocator;
    const fields = try allocator.alloc(ctypes.ValType, count);
    defer allocator.free(fields);
    const defs = try allocator.alloc(ctypes.TypeDef, count + 1);
    defer allocator.free(defs);
    for (fields, defs[0..count], 0..) |*field, *def, i| {
        field.* = .{ .type_idx = @intCast(i) };
        def.* = .{ .list = .{ .element = .u8 } };
    }
    defs[count] = .{ .tuple = .{ .fields = fields } };
    try checkTypes(defs);
    for (fields) |*field| field.type_idx += 1;
    std.mem.rotate(ctypes.TypeDef, defs, count);
    try std.testing.expectError(error.InvalidEncoding, checkTypes(defs));
}

test "a function adds a level" {
    var defs: [100]ctypes.TypeDef = undefined;
    optionChain(defs[0..99], false);
    const params = [_]ctypes.NamedValType{.{ .name = "x", .type = .{ .type_idx = 98 } }};
    defs[99] = .{ .func = .{ .params = &params, .results = .none } };
    try std.testing.expectError(error.TypeNestingTooDeep, checkTypes(&defs));
}

test "a stream or a future adds a level" {
    var defs: [100]ctypes.TypeDef = undefined;
    for ([_]bool{ false, true }) |future| {
        // `list<u8>` has depth 2, so the 99th type has depth 100.
        for (&defs, 0..) |*def, i| def.* = if (i == 0) .{ .list = .{ .element = .u8 } } else .{ .val = if (future) .{ .future = @intCast(i - 1) } else .{ .stream = @intCast(i - 1) } };
        try checkTypes(defs[0..99]);
        try std.testing.expectError(error.TypeNestingTooDeep, checkTypes(&defs));
    }
}

test "a type that refers to itself is refused" {
    const defs = [_]ctypes.TypeDef{.{ .list = .{ .element = .{ .type_idx = 0 } } }};
    try std.testing.expectError(error.InvalidEncoding, checkTypes(&defs));
}

/// `lists` lists of lists of `u8`, an instance type that exports the last one as "t", and an
/// import of that instance, an alias of its "t" and `options` options of options of it, either
/// in the component itself or in a component type.
fn checkExportedType(lists: u32, options: u32, in_component: bool) Error!void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var defs: std.ArrayList(ctypes.TypeDef) = .empty;
    for (0..lists) |i| try defs.append(allocator, .{ .list = .{ .element = if (i == 0) .u8 else .{ .type_idx = @intCast(i - 1) } } });
    try defs.append(allocator, .{ .instance = .{ .decls = try allocator.dupe(ctypes.Decl, &.{
        .{ .alias = .{ .outer = .{ .sort = .type, .outer_count = 1, .idx = lists - 1 } } },
        .{ .@"export" = .{ .name = "t", .desc = .{ .type = .{ .eq = 0 } } } },
    }) } });
    var indexspace: std.ArrayList(?u32) = .empty;
    for (0..defs.items.len) |i| try indexspace.append(allocator, @intCast(i));
    var sources: std.ArrayList(resource_types.Source) = .empty;
    for (0..defs.items.len) |i| try sources.append(allocator, .{ .type = @intCast(i) });
    var decls: std.ArrayList(ctypes.Decl) = .empty;
    try decls.append(allocator, .{ .alias = .{ .outer = .{ .sort = .type, .outer_count = 1, .idx = lists } } });
    try decls.append(allocator, .{ .import = .{ .name = "i", .desc = .{ .instance = 0 } } });
    try decls.append(allocator, .{ .alias = .{ .instance_export = .{ .sort = .type, .instance_idx = 0, .name = "t" } } });
    // In the component, the alias is the first slot after the definitions above.
    if (in_component) {
        try indexspace.append(allocator, null);
        try sources.append(allocator, .{ .alias = 0 });
    }
    const alias_slot: u32 = if (in_component) lists + 1 else 1;
    for (0..options) |i| {
        const option: ctypes.TypeDef = .{ .option = .{ .inner = .{ .type_idx = alias_slot + @as(u32, @intCast(i)) } } };
        if (in_component) {
            try indexspace.append(allocator, @intCast(defs.items.len));
            try sources.append(allocator, .{ .type = @intCast(defs.items.len) });
            try defs.append(allocator, option);
        } else try decls.append(allocator, .{ .type = option });
    }
    const aliases = [_]ctypes.Alias{decls.items[2].alias};
    const imports = [_]ctypes.ImportDecl{.{ .name = "i", .desc = .{ .instance = lists } }};
    const instances = [_]ctypes.CompInstanceContributor{.{ .import = 0 }};
    var component = emptyComponent();
    if (in_component) {
        component.aliases = &aliases;
        component.imports = &imports;
        component.comp_instance_indexspace = &instances;
    } else {
        try defs.append(allocator, .{ .component = .{ .decls = decls.items } });
        try indexspace.append(allocator, @intCast(defs.items.len - 1));
        try sources.append(allocator, .{ .type = @intCast(defs.items.len - 1) });
    }
    component.types = defs.items;
    component.type_indexspace = indexspace.items;
    return check(std.testing.allocator, &component, sources.items);
}

test "a type exported by an instance counts with its depth" {
    for ([_]bool{ false, true }) |in_component| {
        // The instance type has depth 99 and its type "t" 98.
        try checkExportedType(97, 2, in_component);
        try std.testing.expectError(error.TypeNestingTooDeep, checkExportedType(97, 3, in_component));
        // As in Wasmtime, an import of an instance type of depth 100 is too deep.
        try std.testing.expectError(error.TypeNestingTooDeep, checkExportedType(98, 0, in_component));
    }
}

const component_header = "\x00asm\x0d\x00\x01\x00";

fn appendSection(out: *std.ArrayList(u8), allocator: std.mem.Allocator, id: u8, body: []const u8) !void {
    try out.append(allocator, id);
    var size: [5]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&size);
    try writer.writeUleb128(body.len);
    try out.appendSlice(allocator, writer.buffered());
    try out.appendSlice(allocator, body);
}

/// A component whose type section defines `option<u8>` and then `count - 1` options of the type before.
fn optionChainComponent(allocator: std.mem.Allocator, count: u32) ![]u8 {
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    var buffer: [16]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try writer.writeUleb128(count);
    for (0..count) |i| {
        try writer.writeByte(0x6b);
        if (i == 0) try writer.writeByte(0x7d) else try writer.writeSleb128(i - 1);
        try body.appendSlice(allocator, writer.buffered());
        _ = writer.consumeAll();
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, component_header);
    try appendSection(&out, allocator, 7, body.items);
    return out.toOwnedSlice(allocator);
}

fn nestedComponent(allocator: std.mem.Allocator, levels: u32) ![]u8 {
    var inner: std.ArrayList(u8) = .empty;
    defer inner.deinit(allocator);
    try inner.appendSlice(allocator, component_header);
    for (0..levels) |_| {
        var outer: std.ArrayList(u8) = .empty;
        try outer.appendSlice(allocator, component_header);
        try appendSection(&outer, allocator, 4, inner.items);
        inner.deinit(allocator);
        inner = outer;
    }
    return inner.toOwnedSlice(allocator);
}

/// A component whose type section has an instance (0x42) or component (0x41) type nested
/// `levels` deep in types of the same kind, each declared in the one around it.
fn nestedTypeComponent(allocator: std.mem.Allocator, levels: u32, kind: u8) ![]u8 {
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(allocator);
    try body.appendSlice(allocator, &.{ 1, 0x7d });
    for (0..levels) |_| try body.insertSlice(allocator, 1, &.{ kind, 1, 0x01 });
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, component_header);
    try appendSection(&out, allocator, 7, body.items);
    return out.toOwnedSlice(allocator);
}

test "the component loader refuses types and components that nest too deeply" {
    const loader = @import("loader.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    _ = try loader.load(try optionChainComponent(allocator, max_depth - 1), allocator);
    try std.testing.expectError(error.TypeNestingTooDeep, loader.load(try optionChainComponent(allocator, max_depth), allocator));
}

test "components and component and instance types nest 100 levels on a stack of 256 KiB, and no deeper" {
    if (@import("builtin").single_threaded) return error.SkipZigTest;
    const Load = struct {
        fn run(levels: u32, kind: u8, result: *anyerror!void) void {
            var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
            defer arena.deinit();
            result.* = load(arena.allocator(), levels, kind);
        }

        fn load(allocator: std.mem.Allocator, levels: u32, kind: u8) anyerror!void {
            const bytes = if (kind == 0) try nestedComponent(allocator, levels) else try nestedTypeComponent(allocator, levels, kind);
            _ = try @import("loader.zig").load(bytes, allocator);
        }
    };
    for ([_]u8{ 0, 0x41, 0x42 }) |kind| for ([_]u32{ max_depth, max_depth + 1 }) |levels| {
        var result: anyerror!void = undefined;
        const thread = try std.Thread.spawn(.{ .stack_size = 256 * 1024 }, Load.run, .{ levels, kind, &result });
        thread.join();
        if (levels == max_depth) try result else try std.testing.expectError(if (kind == 0) error.ComponentNestingTooDeep else error.TypeNestingTooDeep, result);
    };
}
