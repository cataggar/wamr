//! A component of core modules for tests, in every mode that `wamr run` has.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");

const aot_compile = wamr.component_aot_compile;
const config = wamr.config;

/// Without `options`, every core module runs in the interpreter.
pub const Mode = struct { name: []const u8, options: ?aot_compile.PrecompileOptions };

pub const native_modes = [_]Mode{
    .{ .name = "aot", .options = .{} },
    .{ .name = "jit", .options = .{ .pass_preset = .fast } },
} ++ (if (builtin.cpu.arch == .x86_64) [_]Mode{
    .{ .name = "baseline", .options = .{ .jit_tier = .baseline } },
    .{ .name = "tiered", .options = .{ .jit_tier = .tiered, .tier1_threshold = 1 } },
    // Every loop moves into optimized code when it starts.
    .{ .name = "osr", .options = .{ .jit_tier = .tiered, .tier1_threshold = 1, .osr = .force } },
} else [_]Mode{}) ++
    // Like `wamr run`, which compiles components lazily on x86_64 only.
    (if (config.lazy_jit and builtin.cpu.arch == .x86_64) [_]Mode{
        .{ .name = "lazy", .options = .{ .pass_preset = .fast, .lazy_jit = true } },
    } else [_]Mode{});

pub const all_modes = native_modes ++ (if (config.interp) [_]Mode{
    .{ .name = "interpreter", .options = null },
} else [_]Mode{});

pub const Fixture = struct {
    arena: *std.heap.ArenaAllocator,
    precompiled: ?aot_compile.InMemoryPrecompiled,
    inst: *wamr.component_instance.ComponentInstance,

    pub fn init(bytes: []const u8, mode: Mode) !Fixture {
        var self = try load(bytes, mode);
        errdefer self.deinit();
        try self.inst.linkImports(.empty);
        return self;
    }

    /// The caller has to link the imports.
    pub fn load(bytes: []const u8, mode: Mode) !Fixture {
        return loadWithAotOnly(bytes, mode, true);
    }

    /// Keep interpreter fallback enabled after an AOT core has already
    /// published active-segment state. Tests use this to inspect the retained
    /// failed AOT instance.
    pub fn loadAllowAotFallback(bytes: []const u8, mode: Mode) !Fixture {
        return loadWithAotOnly(bytes, mode, false);
    }

    fn loadWithAotOnly(bytes: []const u8, mode: Mode, aot_only: bool) !Fixture {
        const gpa = std.testing.allocator;
        const arena = try gpa.create(std.heap.ArenaAllocator);
        errdefer gpa.destroy(arena);
        arena.* = .init(gpa);
        errdefer arena.deinit();
        var self = Fixture{
            .arena = arena,
            .precompiled = if (mode.options) |options| try aot_compile.precompileComponentInMemory(gpa, bytes, options) else null,
            .inst = undefined,
        };
        errdefer if (self.precompiled) |*p| p.deinit();
        const component = try arena.allocator().create(wamr.component_types.Component);
        component.* = try wamr.component_loader.load(bytes, arena.allocator());
        var options: wamr.component_core_backend.Options = .{};
        if (self.precompiled) |*p| {
            options = p.instantiationOptions();
            options.aot_only = aot_only;
        }
        self.inst = try wamr.component_instance.instantiateWithOptions(component, gpa, options);
        return self;
    }

    pub fn deinit(self: *Fixture) void {
        self.inst.deinit();
        if (self.precompiled) |*p| p.deinit();
        self.arena.deinit();
        std.testing.allocator.destroy(self.arena);
    }

    /// Call an export without parameters that returns a u32.
    pub fn call(self: *Fixture, name: []const u8) !u32 {
        var results: [1]wamr.canonical_abi.InterfaceValue = undefined;
        try wamr.component_executor.callComponentFunc(self.inst, name, &.{}, &results, std.testing.allocator);
        return results[0].u32;
    }
};
