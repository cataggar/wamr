//! Imports of interfaces with only types: which ones still need a binding.

const std = @import("std");
const ctypes = @import("types.zig");
const instance_mod = @import("instance.zig");

const instantiate = instance_mod.instantiate;

test "linkImports: an instance import with a resource of its own needs a binding" {
    const sub_resource = [_]ctypes.Decl{
        .{ .@"export" = .{ .name = "resource", .desc = .{ .type = .sub_resource } } },
    };
    // Defined by a type declaration of the instance, which the loader accepts too.
    const defined = [_]ctypes.Decl{
        .{ .type = .{ .resource = .{} } },
        .{ .@"export" = .{ .name = "resource", .desc = .{ .type = .{ .eq = 0 } } } },
    };
    const nested = [_]ctypes.Decl{
        .{ .type = .{ .instance = .{ .decls = &sub_resource } } },
        .{ .@"export" = .{ .name = "inner", .desc = .{ .instance = 0 } } },
    };
    for ([_][]const ctypes.Decl{ &sub_resource, &defined, &nested }) |decls| {
        const types = [_]ctypes.TypeDef{.{ .instance = .{ .decls = decls } }};
        const component = ctypes.Component{
            .core_modules = &.{},
            .core_instances = &.{},
            .core_types = &.{},
            .components = &.{},
            .instances = &.{},
            .aliases = &.{},
            .types = &types,
            .canons = &.{},
            .imports = &.{.{ .name = "resource", .desc = .{ .instance = 0 } }},
            .exports = &.{},
        };
        const inst = try instantiate(&component, std.testing.allocator);
        defer inst.deinit();
        try std.testing.expectError(error.MissingImport, inst.linkImports(.empty));
    }
}

test "linkImports: a nested component needs an instance for its instance import" {
    const fields = [_]ctypes.Field{.{ .name = "value", .type = .u32 }};
    const decls = [_]ctypes.Decl{
        .{ .type = .{ .record = .{ .fields = &fields } } },
        .{ .@"export" = .{ .name = "record", .desc = .{ .type = .{ .eq = 0 } } } },
    };
    const child = ctypes.Component{
        .core_modules = &.{},
        .core_instances = &.{},
        .core_types = &.{},
        .components = &.{},
        .instances = &.{},
        .aliases = &.{},
        .types = &.{.{ .instance = .{ .decls = &decls } }},
        .canons = &.{},
        .imports = &.{.{ .name = "types", .desc = .{ .instance = 0 } }},
        .exports = &.{},
    };
    const children = [_]*const ctypes.Component{&child};
    const wrong_sort = [_]ctypes.InstantiateArg{.{ .name = "types", .sort_idx = .{ .sort = .func, .idx = 0 } }};
    for ([_][]const ctypes.InstantiateArg{ &.{}, &wrong_sort }) |args| {
        const instances = [_]ctypes.InstanceExpr{.{ .instantiate = .{ .component_idx = 0, .args = args } }};
        const component = ctypes.Component{
            .core_modules = &.{},
            .core_instances = &.{},
            .core_types = &.{},
            .components = @ptrCast(&children),
            .instances = &instances,
            .aliases = &.{},
            .types = &.{},
            .canons = &.{},
            .imports = &.{},
            .exports = &.{},
        };
        const inst = try instantiate(&component, std.testing.allocator);
        defer inst.deinit();
        try std.testing.expectError(error.SubComponentLinkFailed, inst.linkImports(.empty));
    }
}

test "linkImports: an outer alias reaches the instance types of the parents" {
    const fields = [_]ctypes.Field{.{ .name = "value", .type = .u32 }};
    const records = [_]ctypes.Decl{
        .{ .type = .{ .record = .{ .fields = &fields } } },
        .{ .@"export" = .{ .name = "record", .desc = .{ .type = .{ .eq = 0 } } } },
    };
    const funcs = [_]ctypes.Decl{.{ .@"export" = .{ .name = "f", .desc = .{ .func = 0 } } }};
    // (instance (alias outer 1 N (type)) (export "inner" (instance (type 0))))
    const outer_records = [_]ctypes.Decl{
        .{ .alias = .{ .outer = .{ .sort = .type, .outer_count = 1, .idx = 0 } } },
        .{ .@"export" = .{ .name = "inner", .desc = .{ .instance = 0 } } },
    };
    const outer_funcs = [_]ctypes.Decl{
        .{ .alias = .{ .outer = .{ .sort = .type, .outer_count = 1, .idx = 1 } } },
        .{ .@"export" = .{ .name = "inner", .desc = .{ .instance = 0 } } },
    };
    const types = [_]ctypes.TypeDef{
        .{ .instance = .{ .decls = &records } },
        .{ .instance = .{ .decls = &funcs } },
        .{ .instance = .{ .decls = &outer_records } },
        .{ .instance = .{ .decls = &outer_funcs } },
    };
    // A nested component that declares its import with an outer alias of type 0 or 1.
    for ([_]u32{ 0, 1 }) |parent_type| {
        const child = ctypes.Component{
            .core_modules = &.{},
            .core_instances = &.{},
            .core_types = &.{},
            .components = &.{},
            .instances = &.{},
            .aliases = &.{.{ .outer = .{ .sort = .type, .outer_count = 1, .idx = parent_type } }},
            .types = &.{},
            .type_indexspace = &.{null},
            .alias_type_slot = &.{0},
            .canons = &.{},
            .imports = &.{.{ .name = "types", .desc = .{ .instance = 0 } }},
            .exports = &.{},
        };
        const children = [_]*const ctypes.Component{&child};
        const args = [_]ctypes.InstantiateArg{.{ .name = "types", .sort_idx = .{ .sort = .instance, .idx = 0 } }};
        const instances = [_]ctypes.InstanceExpr{.{ .instantiate = .{ .component_idx = 0, .args = &args } }};
        // The import of the parent: an instance that exports one of the two, or the nested one.
        for ([_]u32{ parent_type + 2, parent_type }) |import_type| {
            const nested: []const ctypes.InstanceExpr = if (import_type == parent_type) &instances else &.{};
            const component = ctypes.Component{
                .core_modules = &.{},
                .core_instances = &.{},
                .core_types = &.{},
                .components = @ptrCast(&children),
                .instances = nested,
                .aliases = &.{},
                .types = &types,
                .canons = &.{},
                .imports = &.{.{ .name = "types", .desc = .{ .instance = import_type } }},
                .exports = &.{},
            };
            const inst = try instantiate(&component, std.testing.allocator);
            defer inst.deinit();
            if (parent_type == 0) {
                try inst.linkImports(.empty);
            } else {
                try std.testing.expectError(error.MissingImport, inst.linkImports(.empty));
            }
        }
    }
}

test "linkImports: outer aliases reach only the component that defines the importer" {
    const fields = [_]ctypes.Field{.{ .name = "value", .type = .u32 }};
    const records = [_]ctypes.Decl{
        .{ .type = .{ .record = .{ .fields = &fields } } },
        .{ .@"export" = .{ .name = "record", .desc = .{ .type = .{ .eq = 0 } } } },
    };
    const types = [_]ctypes.TypeDef{.{ .instance = .{ .decls = &records } }};
    const child = ctypes.Component{
        .core_modules = &.{},
        .core_instances = &.{},
        .core_types = &.{},
        .components = &.{},
        .instances = &.{},
        .aliases = &.{.{ .outer = .{ .sort = .type, .outer_count = 1, .idx = 0 } }},
        .types = &.{},
        .type_indexspace = &.{null},
        .alias_type_slot = &.{0},
        .canons = &.{},
        .imports = &.{.{ .name = "types", .desc = .{ .instance = 0 } }},
        .exports = &.{},
    };
    const children = [_]*const ctypes.Component{&child};
    var parents: [2]ctypes.Component = undefined;
    for (&parents, [_][]const *ctypes.Component{ @ptrCast(&children), &.{} }) |*parent, components| {
        parent.* = .{
            .core_modules = &.{},
            .core_instances = &.{},
            .core_types = &.{},
            .components = components,
            .instances = &.{},
            .aliases = &.{},
            .types = &types,
            .canons = &.{},
            .imports = &.{},
            .exports = &.{},
        };
    }
    // The instance of the second parent did not get the child from its own component.
    for (&parents, [_]bool{ false, true }) |*parent_component, needs_binding| {
        const parent = try instantiate(parent_component, std.testing.allocator);
        defer parent.deinit();
        const inst = try instantiate(&child, std.testing.allocator);
        defer inst.deinit();
        inst.parent = parent;
        if (needs_binding) {
            try std.testing.expectError(error.MissingImport, inst.linkImports(.empty));
        } else {
            try inst.linkImports(.empty);
        }
    }
}

test "linkImports: an outer alias reaches through many levels of components" {
    const fields = [_]ctypes.Field{.{ .name = "value", .type = .u32 }};
    const records = [_]ctypes.Decl{
        .{ .type = .{ .record = .{ .fields = &fields } } },
        .{ .@"export" = .{ .name = "record", .desc = .{ .type = .{ .eq = 0 } } } },
    };
    const types = [_]ctypes.TypeDef{.{ .instance = .{ .decls = &records } }};
    // components[0] is the outermost one, and each defines the next.
    const levels = 40;
    var components: [levels + 1]ctypes.Component = undefined;
    var children: [levels][1]*ctypes.Component = undefined;
    for (&children, components[1..]) |*child, *component| child.* = .{component};
    for (&components, 0..) |*component, i| component.* = .{
        .core_modules = &.{},
        .core_instances = &.{},
        .core_types = &.{},
        .components = if (i < levels) &children[i] else &.{},
        .instances = &.{},
        .aliases = &.{},
        .types = if (i == 0) &types else &.{},
        .canons = &.{},
        .imports = &.{},
        .exports = &.{},
    };
    const innermost = &components[levels];
    innermost.aliases = &.{.{ .outer = .{ .sort = .type, .outer_count = levels, .idx = 0 } }};
    innermost.type_indexspace = &.{null};
    innermost.alias_type_slot = &.{0};
    innermost.imports = &.{.{ .name = "types", .desc = .{ .instance = 0 } }};

    var instances: [levels + 1]*instance_mod.ComponentInstance = undefined;
    var made: usize = 0;
    defer while (made > 0) {
        made -= 1;
        instances[made].deinit();
    };
    for (&components, &instances) |*component, *inst| {
        inst.* = try instantiate(component, std.testing.allocator);
        if (made > 0) inst.*.parent = instances[made - 1];
        made += 1;
    }
    try instances[levels].linkImports(.empty);
}

test "linkImports: a type that refers to another one very many times needs a binding" {
    const fields = [_]ctypes.Field{.{ .name = "value", .type = .u32 }};
    const records = [_]ctypes.Decl{
        .{ .type = .{ .record = .{ .fields = &fields } } },
        .{ .@"export" = .{ .name = "record", .desc = .{ .type = .{ .eq = 0 } } } },
    };
    // Type i exports type i - 1 twice, so that a naive walk of type 60 takes 2^60 steps.
    var decls: [60][3]ctypes.Decl = undefined;
    var types: [61]ctypes.TypeDef = undefined;
    types[0] = .{ .instance = .{ .decls = &records } };
    for (&decls, 1..) |*d, i| {
        d.* = .{
            .{ .alias = .{ .outer = .{ .sort = .type, .outer_count = 1, .idx = @intCast(i - 1) } } },
            .{ .@"export" = .{ .name = "a", .desc = .{ .instance = 0 } } },
            .{ .@"export" = .{ .name = "b", .desc = .{ .instance = 0 } } },
        };
        types[i] = .{ .instance = .{ .decls = d } };
    }
    for ([_]u32{ 5, 60 }, [_]bool{ false, true }) |import_type, needs_binding| {
        const component = ctypes.Component{
            .core_modules = &.{},
            .core_instances = &.{},
            .core_types = &.{},
            .components = &.{},
            .instances = &.{},
            .aliases = &.{},
            .types = &types,
            .canons = &.{},
            .imports = &.{.{ .name = "deep", .desc = .{ .instance = import_type } }},
            .exports = &.{},
        };
        const inst = try instantiate(&component, std.testing.allocator);
        defer inst.deinit();
        if (needs_binding) {
            try std.testing.expectError(error.MissingImport, inst.linkImports(.empty));
        } else {
            try inst.linkImports(.empty);
        }
    }
}
