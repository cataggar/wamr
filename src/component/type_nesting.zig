//! Refuses component types that nest too deeply or are too large.
//!
//! The canonical ABI and the code that lifts, lowers and copies values recurse
//! once per level of a value type, and a value nests no deeper than its type.
//! A chain of types such as `option<option<…>>` could otherwise exhaust the
//! native stack. They also walk every part of a type without remembering what
//! they saw, so a type that uses another twice per level, as
//! `tuple<t, t>`, takes time exponential in its depth. As in wasmparser and
//! Wasmtime, a primitive, a resource and a handle have depth and size 1; each
//! list, record, option, stream, future and other compound type and each
//! function type adds 1 to the deepest of its parts and to the sum of their
//! sizes; an instance type does the same with its exports, and a component type
//! and a component with their imports and exports, where functions and
//! components count with their types. A depth above `max_depth` or a size of
//! `max_size` or more is refused. Each instantiation of a component adds the size
//! of its type to a budget of the same size for the whole binary, as wasmparser's
//! `instantiate_type_size`: a small binary could otherwise make exponentially
//! many instances by instantiating a nested component several times per level.
//!
//! Each scope of types is a component or an instance or component type declared
//! in it; its slots are its type index space. A component is checked in the
//! order of its binary after its nested components, and a type declaration in
//! the order of its declarations, so that what an item refers to is known; a
//! type, function, component or instance exported by an instance is resolved
//! through the type of the instance or the check of the nested component. A type
//! may refer only to types before it, so each is computed once from known parts,
//! and a reference to a type that is not known yet is refused. Nested scopes are
//! checked with an explicit stack, so nothing recurses here.
//!
//! A component aliased from a component around a nested component counts with
//! its check, which the loader finds through the component index space.
//!
//! Less than wasmparser is counted in these cases, which the code here does not
//! recurse through: a core module counts 1 (wasmparser adds its imports and
//! exports); a type aliased from the component around a nested component counts
//! 1 (the canonical ABI does not resolve such a type either), and so does a
//! component aliased from there that the component around imports or aliases
//! from an instance (the runtime does not instantiate it); and the work of
//! aliasing outer types is not budgeted.

const std = @import("std");
const ctypes = @import("types.zig");
const resource_types = @import("resource_types.zig");

pub const max_depth = 100;
pub const max_size = 1_000_000;

pub const Error = error{ TypeNestingTooDeep, TypeTooLarge, InvalidEncoding, OutOfMemory };

/// The depth and effective size of a type, as wasmparser's `TypeInfo`.
const Info = struct {
    depth: u8 = 1,
    size: u32 = 1,

    /// Add a part to a type.
    fn add(info: *Info, part: Info) Error!void {
        if (part.depth >= max_depth) return error.TypeNestingTooDeep;
        info.depth = @max(info.depth, part.depth + 1);
        info.size += part.size;
        if (info.size >= max_size) return error.TypeTooLarge;
    }
};

const unknown: Info = .{ .depth = 0, .size = 0 };

const Ref = struct { scope: *Scope, def: u32 };

/// A type in an index space.
const Slot = union(enum) {
    def: Ref,
    /// A type without a definition: a resource, or a type that is not resolved.
    known: Info,
    /// A type of the component that the check has not reached yet.
    pending,
};

const opaque_type: Slot = .{ .known = .{} };

/// What is known of an instance: the declarations of its type, or its exports.
const Instance = union(enum) {
    unknown,
    typed: *const Scope,
    exports: *const Exports,
};

/// The exports of an instance that a component makes of its own or from a nested component.
const Exports = struct {
    component: *const Scope,
    by_name: std.StringHashMapUnmanaged(ctypes.SortIdx) = .empty,
    /// The type of the instance.
    info: Info = .{},
};

const Scope = struct {
    parent: ?*const Scope,
    defs: []const ctypes.TypeDef,
    /// Per definition: `unknown` or what it is.
    infos: []Info,
    /// Per definition of a component or instance type: the scope of its declarations.
    bodies: []?*const Scope,
    types: std.ArrayList(Slot) = .empty,
    instances: std.ArrayList(Instance) = .empty,
    /// For a component: the types of its functions and components.
    funcs: std.ArrayList(Info) = .empty,
    components: std.ArrayList(Component) = .empty,
    /// For the declarations of an instance or component type: the exports, the type, and the
    /// type of an instance of it, which only counts the exports.
    exports: std.StringHashMapUnmanaged(ctypes.ExternDesc) = .empty,
    info: Info = .{},
    exports_info: Info = .{},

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

    fn func(scope: *const Scope, index: u32) Info {
        return if (index < scope.funcs.items.len) scope.funcs.items[index] else .{};
    }

    fn component(scope: *const Scope, index: u32) Component {
        return if (index < scope.components.items.len) scope.components.items[index] else .{};
    }
};

/// What is known of a component: its type, and what an instance of it exports.
const Component = struct {
    info: Info = .{},
    instance: Instance = .unknown,
};

/// What the checks of a component and of its nested components keep until all are loaded.
pub const Checks = struct {
    arena: std.heap.ArenaAllocator,
    /// As wasmparser's `instantiate_type_size` for the whole component: the sizes of the types of
    /// all components it and its nested components instantiate, and 1 for each core module.
    instantiated: u32 = 0,
    /// Each component checked so far. An outer alias can only name a component that comes before
    /// the nested component, which is checked before it.
    checked: std.AutoHashMapUnmanaged(*const ctypes.Component, Checked) = .empty,

    pub fn init(allocator: std.mem.Allocator) Checks {
        return .{ .arena = .init(allocator) };
    }

    pub fn deinit(checks: *Checks) void {
        checks.arena.deinit();
    }

    fn instantiate(checks: *Checks, size: u32) Error!void {
        checks.instantiated += size;
        if (checks.instantiated >= max_size) return error.TypeTooLarge;
    }
};

/// What the component around a checked component knows of it.
pub const Checked = *const Component;

/// What the loader records of a component for the check besides the component itself.
pub const Sources = struct {
    /// Per type index: where it comes from.
    types: std.ArrayListUnmanaged(resource_types.Source) = .empty,
    /// After each section: how many items of each kind the component has.
    marks: std.ArrayListUnmanaged(Mark) = .empty,

    pub fn deinit(sources: *Sources, allocator: std.mem.Allocator) void {
        sources.types.deinit(allocator);
        sources.marks.deinit(allocator);
    }
};

/// Numbers of items after a section, by which the check goes through them in the order of the binary.
pub const Mark = struct { types: usize = 0, imports: usize = 0, aliases: usize = 0, canons: usize = 0, instances: usize = 0, core_instances: usize = 0, exports: usize = 0, components: usize = 0 };

/// Check the types of a component, its imports, exports and instantiations, going through them in
/// the order of the binary that `marks` describe. `type_sources` says where each type comes from
/// that the loader did not resolve to a definition, and `children` are the checks of the nested
/// components.
pub fn check(checks: *Checks, component: *const ctypes.Component, type_sources: []const resource_types.Source, marks: []const Mark, children: []const Checked) Error!Checked {
    var checker: Checker = .{ .arena = checks.arena.allocator(), .checks = checks, .component = component, .type_sources = type_sources, .children = children };
    const top = try checker.newScope(null, component.types);
    checker.top = top;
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
    for (copied..top.types.items.len) |index| try checker.topType(@intCast(index));
    const summary = try checker.arena.create(Component);
    const exports = try checker.arena.create(Exports);
    exports.* = .{ .component = top };
    summary.* = .{ .instance = .{ .exports = exports } };
    var before: Mark = .{};
    for (marks) |mark| {
        for (before.types..mark.types) |_| try checker.nextType();
        for (component.imports[before.imports..mark.imports]) |imp| try summary.info.add(try checker.topImport(imp));
        for (component.aliases[before.aliases..mark.aliases]) |a| try checker.topAlias(a);
        for (component.canons[before.canons..mark.canons]) |canon| if (canon == .lift) try top.funcs.append(checker.arena, try slotInfo(try top.slot(canon.lift.type_idx)));
        for (component.instances[before.instances..mark.instances]) |inst| try top.instances.append(checker.arena, try checker.instanceExpr(inst));
        for (before.core_instances..mark.core_instances) |i| if (component.core_instances[i] == .instantiate) try checks.instantiate(1);
        for (component.exports[before.exports..mark.exports]) |exp| {
            const part = try checker.topExport(exp);
            try summary.info.add(part);
            try exports.info.add(part);
            try exports.by_name.put(checker.arena, exp.name, exp.sort_idx.?);
        }
        for (children[before.components..mark.components]) |child| try top.components.append(checker.arena, child.*);
        before = mark;
    }
    // Types that the binary did not reach, which only a component built by hand has.
    for (@min(checker.next_type, copied)..copied) |index| try checker.topType(@intCast(index));
    for (0..component.types.len) |index| try checker.ensureDef(.{ .scope = top, .def = @intCast(index) });
    try checks.checked.put(checker.arena, component, summary);
    return summary;
}

/// Declarations of a component or instance type that are being checked.
const Body = struct {
    owner: Ref,
    scope: *Scope,
    decls: []const ctypes.Decl,
    next: usize = 0,
    next_def: u32 = 0,
    info: Info = .{},
    exports_info: Info = .{},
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
    checks: *Checks,
    component: *const ctypes.Component,
    type_sources: []const resource_types.Source,
    children: []const Checked,
    top: *Scope = undefined,
    /// The next type of the component in the order of the binary.
    next_type: u32 = 0,
    bodies: std.ArrayList(Body) = .empty,

    fn newScope(checker: *Checker, parent: ?*const Scope, defs: []const ctypes.TypeDef) Error!*Scope {
        const scope = try checker.arena.create(Scope);
        const infos = try checker.arena.alloc(Info, defs.len);
        @memset(infos, unknown);
        const bodies = try checker.arena.alloc(?*const Scope, defs.len);
        @memset(bodies, null);
        scope.* = .{ .parent = parent, .defs = defs, .infos = infos, .bodies = bodies };
        return scope;
    }

    /// Resolve a type of the component. Those before it are resolved.
    fn topType(checker: *Checker, index: u32) Error!void {
        const top = checker.top;
        const component = checker.component;
        switch (top.types.items[index]) {
            .def => |ref| return checker.ensureDef(ref),
            .known => return,
            .pending => {},
        }
        const source: resource_types.Source = if (index < checker.type_sources.len) checker.type_sources[index] else .{ .type = 0 };
        top.types.items[index] = switch (source) {
            .type => opaque_type,
            .alias => |a| if (a >= component.aliases.len) opaque_type else switch (component.aliases[a]) {
                .instance_export => |ie| if (ie.sort != .type) opaque_type else try exportedType(top.instance(ie.instance_idx), ie.name),
                .outer => opaque_type,
            },
            .import => |i| if (i < component.imports.len and component.imports[i].desc == .type) try bound(top, component.imports[i].desc.type) else opaque_type,
            .@"export" => |e| if (e < component.exports.len and component.exports[e].sort_idx != null) try top.slot(component.exports[e].sort_idx.?.idx) else opaque_type,
        };
    }

    fn nextType(checker: *Checker) Error!void {
        if (checker.next_type >= checker.top.types.items.len) return error.InvalidEncoding;
        try checker.topType(checker.next_type);
        checker.next_type += 1;
    }

    /// Add an import of the component to its index spaces, and return what it is.
    fn topImport(checker: *Checker, imp: ctypes.ImportDecl) Error!Info {
        const top = checker.top;
        switch (imp.desc) {
            .type => try checker.nextType(),
            .instance => |t| try top.instances.append(checker.arena, instanceOfType(try top.slot(t))),
            .func => |t| try top.funcs.append(checker.arena, try slotInfo(try top.slot(t))),
            .component => |t| try top.components.append(checker.arena, try componentOfType(try top.slot(t))),
            .value, .module => {},
        }
        return externInfo(top, imp.desc);
    }

    fn topAlias(checker: *Checker, a: ctypes.Alias) Error!void {
        const top = checker.top;
        switch (a) {
            .instance_export => |ie| {
                const instance = top.instance(ie.instance_idx);
                switch (ie.sort) {
                    .type => try checker.nextType(),
                    .instance => try top.instances.append(checker.arena, try exportedInstance(instance, ie.name)),
                    .func => try top.funcs.append(checker.arena, try exportedFunc(instance, ie.name)),
                    .component => try top.components.append(checker.arena, try exportedComponent(instance, ie.name)),
                    .value, .core => {},
                }
            },
            // The types of the component around a nested component are not known here.
            .outer => |outer| switch (outer.sort) {
                .type => try checker.nextType(),
                .component => try top.components.append(checker.arena, checker.outerComponent()),
                else => {},
            },
        }
    }

    /// The component that an outer alias names, which the loader resolved and is the next one of
    /// the component index space.
    fn outerComponent(checker: *const Checker) Component {
        const ref = checker.component.componentAt(@intCast(checker.top.components.items.len)) orelse return .{};
        const checked = checker.checks.checked.get(ref.component) orelse return .{};
        return checked.*;
    }

    /// An instance of inline exports, or of a component.
    fn instanceExpr(checker: *Checker, inst: ctypes.InstanceExpr) Error!Instance {
        switch (inst) {
            .exports => |inline_exports| {
                const exports = try checker.arena.create(Exports);
                exports.* = .{ .component = checker.top };
                for (inline_exports) |exp| {
                    try exports.info.add(try itemInfo(checker.top, exp.sort_idx));
                    try exports.by_name.put(checker.arena, exp.name, exp.sort_idx);
                }
                return .{ .exports = exports };
            },
            .instantiate => |i| {
                const instantiated = checker.top.component(i.component_idx);
                try checker.checks.instantiate(instantiated.info.size);
                return instantiated.instance;
            },
        }
    }

    /// Add an export of the component to its index spaces, and return what it is.
    fn topExport(checker: *Checker, exp: ctypes.ExportDecl) Error!Info {
        const top = checker.top;
        const item = exp.sort_idx orelse return error.InvalidEncoding;
        switch (item.sort) {
            .type => try checker.nextType(),
            .instance => try top.instances.append(checker.arena, top.instance(item.idx)),
            .func => try top.funcs.append(checker.arena, top.func(item.idx)),
            .component => try top.components.append(checker.arena, top.component(item.idx)),
            .value, .core => {},
        }
        return itemInfo(top, item);
    }

    /// Compute what a definition is. A component or instance type is checked with its
    /// declarations, and those of the types declared in it, with an explicit stack of scopes.
    fn ensureDef(checker: *Checker, ref: Ref) Error!void {
        if (ref.scope.infos[ref.def].depth != unknown.depth) return;
        if (declsOf(ref) == null) return setInfo(ref);
        std.debug.assert(checker.bodies.items.len == 0);
        try checker.open(ref);
        while (checker.bodies.items.len > 0) {
            const body = &checker.bodies.items[checker.bodies.items.len - 1];
            if (body.next == body.decls.len) {
                checker.close();
                continue;
            }
            const scope = body.scope;
            const decl = body.decls[body.next];
            body.next += 1;
            const part: Info = switch (decl) {
                .core_type => continue,
                .type => {
                    const def: Ref = .{ .scope = scope, .def = body.next_def };
                    body.next_def += 1;
                    try scope.types.append(checker.arena, .{ .def = def });
                    if (declsOf(def) != null) try checker.open(def) else try setInfo(def);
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
            try top.info.add(part);
            if (decl == .@"export") try top.exports_info.add(part);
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

    /// Finish the declarations on top of the stack.
    fn close(checker: *Checker) void {
        const body = checker.bodies.pop().?;
        body.scope.info = body.info;
        body.scope.exports_info = body.exports_info;
        body.owner.scope.bodies[body.owner.def] = body.scope;
        body.owner.scope.infos[body.owner.def] = body.info;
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

    /// Add an import or export to the index spaces of `scope`, and return what it is.
    fn declareExtern(checker: *Checker, scope: *Scope, name: []const u8, desc: ctypes.ExternDesc, is_export: bool) Error!Info {
        switch (desc) {
            .type => |type_bound| try scope.types.append(checker.arena, try bound(scope, type_bound)),
            .instance => |index| try scope.instances.append(checker.arena, instanceOfType(try scope.slot(index))),
            else => {},
        }
        if (is_export) try scope.exports.put(checker.arena, name, desc);
        return externInfo(scope, desc);
    }
};

fn externInfo(scope: *const Scope, desc: ctypes.ExternDesc) Error!Info {
    return switch (desc) {
        .module => .{},
        .type => |type_bound| slotInfo(try bound(scope, type_bound)),
        .func, .component, .instance => |index| slotInfo(try scope.slot(index)),
        .value => |val_type| valInfo(scope, val_type),
    };
}

/// What an item of a component is that the component or an instance of inline exports exports.
/// A core module counts 1, less than in wasmparser, which counts its imports and exports.
fn itemInfo(top: *const Scope, item: ctypes.SortIdx) Error!Info {
    return switch (item.sort) {
        .type => slotInfo(try top.slot(item.idx)),
        .instance => instanceInfo(top.instance(item.idx)),
        .func => top.func(item.idx),
        .component => top.component(item.idx).info,
        .value, .core => .{},
    };
}

/// The type of an instance: its exports.
fn instanceInfo(instance: Instance) Info {
    return switch (instance) {
        .unknown => .{},
        .typed => |body| body.exports_info,
        .exports => |exports| exports.info,
    };
}

fn slotInfo(slot: Slot) Error!Info {
    return switch (slot) {
        .def => |ref| if (ref.scope.infos[ref.def].depth == unknown.depth) error.InvalidEncoding else ref.scope.infos[ref.def],
        .known => |info| info,
        .pending => error.InvalidEncoding,
    };
}

fn setInfo(ref: Ref) Error!void {
    ref.scope.infos[ref.def] = try defInfo(ref.scope, ref.scope.defs[ref.def]);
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

/// A component of a component type, which an instance of it can be made from.
fn componentOfType(slot: Slot) Error!Component {
    const info = try slotInfo(slot);
    const ref = switch (slot) {
        .def => |ref| ref,
        else => return .{ .info = info },
    };
    if (ref.scope.defs[ref.def] != .component) return .{ .info = info };
    return .{ .info = info, .instance = if (ref.scope.bodies[ref.def]) |body| .{ .typed = body } else .unknown };
}

fn exportedFunc(instance: Instance, name: []const u8) Error!Info {
    switch (instance) {
        .unknown => {},
        .typed => |body| if (body.exports.get(name)) |desc| if (desc == .func) return slotInfo(try body.slot(desc.func)),
        .exports => |exports| if (exports.by_name.get(name)) |item| if (item.sort == .func) return exports.component.func(item.idx),
    }
    return .{};
}

fn exportedComponent(instance: Instance, name: []const u8) Error!Component {
    switch (instance) {
        .unknown => {},
        .typed => |body| if (body.exports.get(name)) |desc| if (desc == .component) return componentOfType(try body.slot(desc.component)),
        .exports => |exports| if (exports.by_name.get(name)) |item| if (item.sort == .component) return exports.component.component(item.idx),
    }
    return .{};
}

fn exportedType(instance: Instance, name: []const u8) Error!Slot {
    switch (instance) {
        .unknown => {},
        .typed => |body| if (body.exports.get(name)) |desc| if (desc == .type) return bound(body, desc.type),
        .exports => |exports| if (exports.by_name.get(name)) |item| if (item.sort == .type) return exports.component.slot(item.idx),
    }
    return opaque_type;
}

fn exportedInstance(instance: Instance, name: []const u8) Error!Instance {
    switch (instance) {
        .unknown => {},
        .typed => |body| if (body.exports.get(name)) |desc| if (desc == .instance) return instanceOfType(try body.slot(desc.instance)),
        .exports => |exports| if (exports.by_name.get(name)) |item| if (item.sort == .instance) return exports.component.instance(item.idx),
    }
    return .unknown;
}

/// What a definition other than a component or instance type is, from the known types it
/// refers to.
fn defInfo(scope: *const Scope, def: ctypes.TypeDef) Error!Info {
    var info: Info = .{};
    switch (def) {
        .val => |v| return valInfo(scope, v),
        .record => |r| for (r.fields) |field| try info.add(try valInfo(scope, field.type)),
        .variant => |v| for (v.cases) |case| if (case.type) |t| try info.add(try valInfo(scope, t)),
        .list => |l| try info.add(try valInfo(scope, l.element)),
        .map => |m| for ([_]ctypes.ValType{ m.key, m.value }) |t| try info.add(try valInfo(scope, t)),
        .tuple => |t| for (t.fields) |field| try info.add(try valInfo(scope, field)),
        .option => |o| try info.add(try valInfo(scope, o.inner)),
        .result => |r| for ([_]?ctypes.ValType{ r.ok, r.err }) |maybe| if (maybe) |t| try info.add(try valInfo(scope, t)),
        .func => |f| {
            for (f.params) |param| try info.add(try valInfo(scope, param.type));
            switch (f.results) {
                .none => {},
                .unnamed => |t| try info.add(try valInfo(scope, t)),
                .named => |named| for (named) |result| try info.add(try valInfo(scope, result.type)),
            }
        },
        .flags, .enum_, .resource => {},
        .component, .instance => return error.InvalidEncoding,
    }
    return info;
}

/// A stream or future adds to its payload; any other value type refers to a type or is a primitive.
fn valInfo(scope: *const Scope, val_type: ctypes.ValType) Error!Info {
    switch (val_type) {
        .record, .variant, .list, .map, .tuple, .flags, .enum_, .option, .result, .type_idx => |i| return slotInfo(try scope.slot(i)),
        .future, .stream => |payload| {
            var info: Info = .{};
            switch (ctypes.decodeStreamFutureInner(payload)) {
                .typeidx => |i| try info.add(try slotInfo(try scope.slot(i))),
                .primitive => try info.add(.{}),
                .empty => {},
            }
            return info;
        },
        else => return .{},
    }
}

fn emptyComponent() ctypes.Component {
    return .{ .core_modules = &.{}, .core_instances = &.{}, .core_types = &.{}, .components = &.{}, .instances = &.{}, .aliases = &.{}, .types = &.{}, .canons = &.{}, .imports = &.{}, .exports = &.{} };
}

/// Check a component on its own.
fn checkAlone(component: *const ctypes.Component, type_sources: []const resource_types.Source, marks: []const Mark) Error!void {
    var checks: Checks = .init(std.testing.allocator);
    defer checks.deinit();
    _ = try check(&checks, component, type_sources, marks, &.{});
}

/// A component with only the types `defs`, each in the slot of its index.
fn typesOnly(defs: []const ctypes.TypeDef, indexspace: []?u32) ctypes.Component {
    for (indexspace, 0..) |*slot, i| slot.* = @intCast(i);
    var component = emptyComponent();
    component.types = defs;
    component.type_indexspace = indexspace;
    return component;
}

fn checkTypes(defs: []const ctypes.TypeDef) Error!void {
    const indexspace = try std.testing.allocator.alloc(?u32, defs.len);
    defer std.testing.allocator.free(indexspace);
    const component = typesOnly(defs, indexspace);
    return checkAlone(&component, &.{}, &.{});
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
    var component = emptyComponent();
    if (in_component) {
        component.aliases = &aliases;
        component.imports = &imports;
    } else {
        try defs.append(allocator, .{ .component = .{ .decls = decls.items } });
        try indexspace.append(allocator, @intCast(defs.items.len - 1));
        try sources.append(allocator, .{ .type = @intCast(defs.items.len - 1) });
    }
    component.types = defs.items;
    component.type_indexspace = indexspace.items;
    // The types, and in the component the import, the alias and the options.
    const marks = [_]Mark{
        .{ .types = lists + 1 },                             .{ .types = lists + 1, .imports = 1 },
        .{ .types = lists + 1, .imports = 1, .aliases = 1 }, .{ .types = defs.items.len, .imports = 1, .aliases = 1 },
    };
    return checkAlone(&component, sources.items, if (in_component) &marks else &.{.{ .types = defs.items.len }});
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

/// `lists` lists of lists of `u8` and an instance of inline exports that exports the last one,
/// which the component exports.
fn checkInlineExport(lists: u32) Error!void {
    var defs: [100]ctypes.TypeDef = undefined;
    for (defs[0..lists], 0..) |*def, i| def.* = .{ .list = .{ .element = if (i == 0) .u8 else .{ .type_idx = @intCast(i - 1) } } };
    var indexspace: [100]?u32 = undefined;
    var component = typesOnly(defs[0..lists], indexspace[0..lists]);
    const inline_exports = [_]ctypes.InlineExport{.{ .name = "t", .sort_idx = .{ .sort = .type, .idx = lists - 1 } }};
    const instances = [_]ctypes.InstanceExpr{.{ .exports = &inline_exports }};
    const exports = [_]ctypes.ExportDecl{.{ .name = "i", .desc = .{ .instance = 0 }, .sort_idx = .{ .sort = .instance, .idx = 0 } }};
    component.instances = &instances;
    component.exports = &exports;
    const marks = [_]Mark{ .{ .types = lists }, .{ .types = lists, .instances = 1 }, .{ .types = lists, .instances = 1, .exports = 1 } };
    return checkAlone(&component, &.{}, &marks);
}

test "an instance of inline exports counts with its depth" {
    // The instance has depth 99 + 1, and the component around it one more.
    try checkInlineExport(97);
    try std.testing.expectError(error.TypeNestingTooDeep, checkInlineExport(98));
}

/// A component with the types `defs` that exports the last one as "t", checked in `checks`.
fn checkExporter(checks: *Checks, defs: []const ctypes.TypeDef) Error!Checked {
    const count: u32 = @intCast(defs.len);
    var indexspace: [101]?u32 = undefined;
    var sources: [101]resource_types.Source = undefined;
    var component = typesOnly(defs, indexspace[0..count]);
    indexspace[count] = null;
    for (sources[0..count], 0..) |*source, i| source.* = .{ .type = @intCast(i) };
    sources[count] = .{ .@"export" = 0 };
    const exports = [_]ctypes.ExportDecl{.{ .name = "t", .desc = .{ .type = .{ .eq = count - 1 } }, .sort_idx = .{ .sort = .type, .idx = count - 1 } }};
    component.type_indexspace = indexspace[0 .. count + 1];
    component.exports = &exports;
    return check(checks, &component, sources[0 .. count + 1], &.{ .{ .types = count }, .{ .types = count, .exports = 1 } }, &.{});
}

/// A nested component that exports a type `lists` lists deep, and a component that instantiates
/// it `instances` times, aliases the "t" of the first instance and defines `options` options of
/// options of it.
fn checkNestedExport(lists: u32, instances: u32, options: u32) Error!void {
    var checks: Checks = .init(std.testing.allocator);
    defer checks.deinit();
    var child_defs: [100]ctypes.TypeDef = undefined;
    for (child_defs[0..lists], 0..) |*def, i| def.* = .{ .list = .{ .element = if (i == 0) .u8 else .{ .type_idx = @intCast(i - 1) } } };
    const checked = try checkExporter(&checks, child_defs[0..lists]);

    var defs: [8]ctypes.TypeDef = undefined;
    var indexspace: [9]?u32 = undefined;
    var sources: [9]resource_types.Source = undefined;
    indexspace[0] = null;
    sources[0] = .{ .alias = 0 };
    for (defs[0..options], 0..) |*def, i| {
        def.* = .{ .option = .{ .inner = .{ .type_idx = @intCast(i) } } };
        indexspace[i + 1] = @intCast(i);
        sources[i + 1] = .{ .type = @intCast(i) };
    }
    var component = emptyComponent();
    const instantiation: ctypes.InstanceExpr = .{ .instantiate = .{ .component_idx = 0, .args = &.{} } };
    const all: [4]ctypes.InstanceExpr = @splat(instantiation);
    const aliases = [_]ctypes.Alias{.{ .instance_export = .{ .sort = .type, .instance_idx = 0, .name = "t" } }};
    component.types = defs[0..options];
    component.type_indexspace = indexspace[0 .. options + 1];
    component.instances = all[0..instances];
    component.aliases = &aliases;
    const marks = [_]Mark{
        .{ .components = 1 },                                       .{ .components = 1, .instances = instances },
        .{ .components = 1, .instances = instances, .aliases = 1 }, .{ .components = 1, .instances = instances, .aliases = 1, .types = options },
    };
    _ = try check(&checks, &component, sources[0 .. options + 1], &marks, &.{checked});
}

test "a type exported by a nested component counts with its depth" {
    // The nested component exports a type of depth 98.
    try checkNestedExport(97, 1, 2);
    try std.testing.expectError(error.TypeNestingTooDeep, checkNestedExport(97, 1, 3));
}

test "a type that uses another twice per level is refused when it gets too large" {
    // `tuple<u8, u8>` has size 3, and each tuple of the one before twice 2 * size + 1, so the 18th
    // has size 2^20 - 1.
    var defs: [19]ctypes.TypeDef = undefined;
    var fields: [19][2]ctypes.ValType = undefined;
    for (&defs, &fields, 0..) |*def, *pair, i| {
        pair.* = @splat(if (i == 0) .u8 else .{ .type_idx = @intCast(i - 1) });
        def.* = .{ .tuple = .{ .fields = pair } };
    }
    try checkTypes(defs[0..18]);
    try std.testing.expectError(error.TypeTooLarge, checkTypes(&defs));
}

/// `tuple<u8, u8>` and 16 tuples of the type before twice: the last has size 2^18 - 1.
fn doubledTuples(defs: *[17]ctypes.TypeDef, fields: *[17][2]ctypes.ValType) void {
    for (defs, fields, 0..) |*def, *pair, i| {
        pair.* = @splat(if (i == 0) .u8 else .{ .type_idx = @intCast(i - 1) });
        def.* = .{ .tuple = .{ .fields = pair } };
    }
}

/// A component that imports a function taking the largest doubled tuple and exports it `count` times.
fn checkFunctionExports(count: u32) Error!void {
    var defs: [18]ctypes.TypeDef = undefined;
    var fields: [17][2]ctypes.ValType = undefined;
    doubledTuples(defs[0..17], &fields);
    const params = [_]ctypes.NamedValType{.{ .name = "x", .type = .{ .type_idx = 16 } }};
    defs[17] = .{ .func = .{ .params = &params, .results = .none } };
    var indexspace: [18]?u32 = undefined;
    var component = typesOnly(&defs, &indexspace);
    const imports = [_]ctypes.ImportDecl{.{ .name = "f", .desc = .{ .func = 17 } }};
    const exports = [_]ctypes.ExportDecl{
        .{ .name = "a", .desc = .{ .func = 17 }, .sort_idx = .{ .sort = .func, .idx = 0 } },
        .{ .name = "b", .desc = .{ .func = 17 }, .sort_idx = .{ .sort = .func, .idx = 0 } },
        .{ .name = "c", .desc = .{ .func = 17 }, .sort_idx = .{ .sort = .func, .idx = 0 } },
    };
    component.imports = &imports;
    component.exports = exports[0..count];
    const marks = [_]Mark{ .{ .types = 18 }, .{ .types = 18, .imports = 1 }, .{ .types = 18, .imports = 1, .exports = count } };
    return checkAlone(&component, &.{}, &marks);
}

test "a function counts with its type" {
    // Each of the import and the exports adds 2^18 to the size of the component.
    try checkFunctionExports(2);
    try std.testing.expectError(error.TypeTooLarge, checkFunctionExports(3));
}

/// A nested component that exports the largest doubled tuple, instantiated `count` times.
fn checkInstantiations(count: u32) Error!void {
    var checks: Checks = .init(std.testing.allocator);
    defer checks.deinit();
    var defs: [17]ctypes.TypeDef = undefined;
    var fields: [17][2]ctypes.ValType = undefined;
    doubledTuples(&defs, &fields);
    const checked = try checkExporter(&checks, &defs);
    var component = emptyComponent();
    const instantiation: ctypes.InstanceExpr = .{ .instantiate = .{ .component_idx = 0, .args = &.{} } };
    const all: [4]ctypes.InstanceExpr = @splat(instantiation);
    component.instances = all[0..count];
    _ = try check(&checks, &component, &.{}, &.{ .{ .components = 1 }, .{ .components = 1, .instances = count } }, &.{checked});
}

test "each instantiation of a component counts with its type" {
    // The nested component has size 2^18, so four instantiations reach 2^20.
    try checkInstantiations(3);
    try std.testing.expectError(error.TypeTooLarge, checkInstantiations(4));
}

test "a stream exported by an imported instance is copied with the type of its payload" {
    // (component
    //   (type $I (instance (type $x (list u8)) (type $s (stream $x)) (export "s" (type (eq $s)))))
    //   (import "i" (instance $i (type $I)))
    //   (alias export $i "s" (type $a))
    //   (type $v (option $a)))
    const bytes = component_header ++ "\x07\x11\x01\x42\x03\x01\x70\x7d\x01\x66\x01\x00\x04\x00\x01\x73\x03\x00\x01" ++
        "\x0a\x06\x01\x00\x01\x69\x05\x00" ++ "\x06\x06\x01\x03\x00\x00\x01\x73" ++ "\x07\x03\x01\x6b\x01";
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const component = try @import("loader.zig").load(bytes, arena.allocator());
    const alias = component.types[component.type_indexspace[component.alias_type_slot[0].?].?];
    const payload = ctypes.payloadTypeIndex(alias.val).?;
    try std.testing.expect(alias.val == .stream);
    const list = component.types[component.type_indexspace[payload].?];
    try std.testing.expectEqual(ctypes.ValType.u8, list.list.element);
    try std.testing.expectEqual(ctypes.ValType{ .type_idx = 1 }, component.types[component.type_indexspace[2].?].option.inner);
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

/// A component that defines an empty component and `levels` components after it, each of which
/// aliases the one before from the component around it, instantiates it four times and exports
/// the four instances.
fn outerAliasChain(allocator: std.mem.Allocator, levels: u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, component_header);
    try appendSection(&out, allocator, 4, component_header);
    for (0..levels) |level| {
        var child: std.ArrayList(u8) = .empty;
        defer child.deinit(allocator);
        try child.appendSlice(allocator, component_header);
        try appendSection(&child, allocator, 6, &.{ 1, 0x04, 0x02, 1, @intCast(level) });
        try appendSection(&child, allocator, 5, &.{ 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
        var exports: [29]u8 = undefined;
        exports[0] = 4;
        for (0..4) |i| exports[1 + 7 * i ..][0..7].* = .{ 0, 2, 'i', '0' + @as(u8, @intCast(i)), 0x05, @intCast(i), 0 };
        try appendSection(&child, allocator, 11, &exports);
        try appendSection(&out, allocator, 4, child.items);
    }
    return out.toOwnedSlice(allocator);
}

test "each instantiation of a component aliased from an outer component counts with its type" {
    // As `wasm-tools validate`: with four instantiations per level, 9 levels are accepted and the
    // 10th makes the effective type size exceed 1,000,000.
    const loader = @import("loader.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    _ = try loader.load(try outerAliasChain(allocator, 9), allocator);
    try std.testing.expectError(error.TypeTooLarge, loader.load(try outerAliasChain(allocator, 10), allocator));
}

test "components and component and instance types nest 100 levels on a small stack, and no deeper" {
    const builtin = @import("builtin");
    if (builtin.single_threaded) return error.SkipZigTest;
    // Debug builds need more for each level.
    const stack_size: usize = if (builtin.mode == .debug) 384 * 1024 else 256 * 1024;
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
        const thread = try std.Thread.spawn(.{ .stack_size = stack_size }, Load.run, .{ levels, kind, &result });
        thread.join();
        if (levels == max_depth) try result else try std.testing.expectError(if (kind == 0) error.ComponentNestingTooDeep else error.TypeNestingTooDeep, result);
    };
}
