//! The component, core module and component function index spaces of a
//! component.
//!
//! Definitions, imports, aliases and exports add to them in binary order. An
//! outer alias names a component or core module of an enclosing component; it
//! can only name what comes before the nested component, so the loader resolves
//! it when it loads the nested component.

const std = @import("std");
const ctypes = @import("types.zig");

/// The index spaces of the enclosing components, the innermost first.
pub const Scope = struct {
    outer: ?*const Scope,
    components: []const ?ctypes.ComponentRef,
    core_modules: []const ?ctypes.CoreModule,
};

pub const Error = error{ OutOfMemory, InvalidEncoding };

/// A nested component, which the loader loads after the component around it, and how many
/// entries each index space of that component had before it.
pub const Nested = struct {
    data: []const u8,
    components: usize,
    core_modules: usize,

    /// The scope of the nested component, in `component` around it.
    pub fn scope(n: Nested, component: *const ctypes.Component, outer: ?*const Scope) Scope {
        return .{
            .outer = outer,
            .components = component.component_indexspace[0..n.components],
            .core_modules = component.core_module_indexspace[0..n.core_modules],
        };
    }
};

/// Collects the index spaces of one component during loading. An import of a
/// component or core module, or an alias of an instance export, is null: there
/// is nothing here to instantiate.
pub const Builder = struct {
    components: std.ArrayListUnmanaged(*ctypes.Component) = .empty,
    core_modules: std.ArrayListUnmanaged(ctypes.CoreModule) = .empty,
    component_indexspace: std.ArrayListUnmanaged(?ctypes.ComponentRef) = .empty,
    core_module_indexspace: std.ArrayListUnmanaged(?ctypes.CoreModule) = .empty,
    comp_funcs: std.ArrayListUnmanaged(ctypes.CompFuncContributor) = .empty,

    pub fn defineComponent(self: *Builder, allocator: std.mem.Allocator, child: *ctypes.Component) Error!void {
        try self.components.append(allocator, child);
        try self.component_indexspace.append(allocator, .{ .component = child });
    }

    pub fn defineCoreModule(self: *Builder, allocator: std.mem.Allocator, module: ctypes.CoreModule) Error!void {
        try self.core_modules.append(allocator, module);
        try self.core_module_indexspace.append(allocator, module);
    }

    /// A component that is nested here, before it is defined.
    pub fn nest(self: *const Builder, data: []const u8) Nested {
        return .{ .data = data, .components = self.component_indexspace.items.len, .core_modules = self.core_module_indexspace.items.len };
    }

    /// The scope of this component, so far.
    fn scope(self: *const Builder, outer: ?*const Scope) Scope {
        return .{
            .outer = outer,
            .components = self.component_indexspace.items,
            .core_modules = self.core_module_indexspace.items,
        };
    }

    /// `index` is the place of `a` in the aliases of the component.
    pub fn alias(self: *Builder, allocator: std.mem.Allocator, a: ctypes.Alias, index: u32, outer: ?*const Scope) Error!void {
        switch (a) {
            .instance_export => |ie| {
                if (ie.sort == .func) try self.comp_funcs.append(allocator, .{ .alias = index });
                try self.addUnknown(allocator, ie.sort);
            },
            .outer => |o| {
                // An outer alias names a component, a core module or a type, nothing else.
                switch (o.sort) {
                    .component => {},
                    .type => return,
                    .core => |core| switch (core) {
                        .module => {},
                        .type => return,
                        else => return error.InvalidEncoding,
                    },
                    else => return error.InvalidEncoding,
                }
                var target = self.scope(outer);
                for (0..o.outer_count) |_| target = (target.outer orelse return error.InvalidEncoding).*;
                // With a count of 0 the target is this component: copy before `append` moves it.
                if (o.sort == .component) {
                    if (o.idx >= target.components.len) return error.InvalidEncoding;
                    const aliased = target.components[o.idx];
                    try self.component_indexspace.append(allocator, if (aliased) |ref| .{ .component = ref.component, .outer = ref.outer + o.outer_count } else null);
                } else {
                    if (o.idx >= target.core_modules.len) return error.InvalidEncoding;
                    const aliased = target.core_modules[o.idx];
                    try self.core_module_indexspace.append(allocator, aliased);
                }
            },
        }
    }

    pub fn import(self: *Builder, allocator: std.mem.Allocator, desc: ctypes.ExternDesc, index: u32) Error!void {
        switch (desc) {
            .func => try self.comp_funcs.append(allocator, .{ .import = index }),
            .component => try self.addUnknown(allocator, .component),
            .module => try self.addUnknown(allocator, .{ .core = .module }),
            else => {},
        }
    }

    /// `canon` is the place of a `canon lift` in the canons of the component.
    pub fn lift(self: *Builder, allocator: std.mem.Allocator, canon: u32) Error!void {
        try self.comp_funcs.append(allocator, .{ .lift = canon });
    }

    /// A top-level export adds an index for what it exports.
    pub fn exportItem(self: *Builder, allocator: std.mem.Allocator, sort_idx: ?ctypes.SortIdx) Error!void {
        const si = sort_idx orelse return;
        // Copy before `append` moves the items.
        if (si.sort == .func) {
            if (si.idx >= self.comp_funcs.items.len) return error.InvalidEncoding;
            const exported = self.comp_funcs.items[si.idx];
            try self.comp_funcs.append(allocator, exported);
        } else if (si.sort == .component) {
            if (si.idx >= self.component_indexspace.items.len) return error.InvalidEncoding;
            const exported = self.component_indexspace.items[si.idx];
            try self.component_indexspace.append(allocator, exported);
        } else if (isCoreModule(si.sort)) {
            if (si.idx >= self.core_module_indexspace.items.len) return error.InvalidEncoding;
            const exported = self.core_module_indexspace.items[si.idx];
            try self.core_module_indexspace.append(allocator, exported);
        }
    }

    fn addUnknown(self: *Builder, allocator: std.mem.Allocator, sort: ctypes.Sort) Error!void {
        if (sort == .component) try self.component_indexspace.append(allocator, null);
        if (isCoreModule(sort)) try self.core_module_indexspace.append(allocator, null);
    }
};

fn isCoreModule(sort: ctypes.Sort) bool {
    return switch (sort) {
        .core => |core| core == .module,
        else => false,
    };
}
