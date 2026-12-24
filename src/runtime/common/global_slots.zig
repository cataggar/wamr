//! The globals of an instance as compiled code sees them: slots of 8 or 16 bytes that
//! start at `VmCtx.globals_ptr`. The compiler and the runtime compute the same layout.

const std = @import("std");
const types = @import("types.zig");
const global_slot = @import("../../shared/global_slot.zig");
const instance_words = global_slot.instance_words;

pub const GlobalSlot = global_slot.GlobalSlot;

pub const Global = struct { type: types.ValType, mutable: bool, imported: bool };

pub const Layout = struct {
    slots: []GlobalSlot = &.{},
    size: u32 = 0,
};

/// `globals.at(i)` describes the global with index `i`.
pub fn layout(globals: anytype, count: usize, exports: []const types.ExportDesc, allocator: std.mem.Allocator) error{OutOfMemory}!Layout {
    if (count == 0) return .{};
    const slots = try allocator.alloc(GlobalSlot, count);
    for (slots, 0..) |*slot, i| slot.* = .{ .kind = if (globals.at(i).imported) .address else .private };
    for (exports) |exp| if (exp.kind == .global and exp.index < count and slots[exp.index].kind == .private) {
        slots[exp.index].kind = if (globals.at(exp.index).type.isRef()) .address else .exported;
    };
    var words: u29 = 0;
    for (slots, 0..) |*slot, i| {
        const global: Global = globals.at(i);
        if (!global.mutable) slot.kind = .private;
        const vector = global.type == .v128 and slot.kind == .private;
        words = std.mem.alignForward(u29, words, if (vector or slot.kind == .exported) 2 else 1);
        slot.words = words;
        words += switch (slot.kind) {
            .private => if (vector) 2 else 1,
            .exported => instance_words,
            .address => 1,
        };
    }
    return .{ .slots = slots, .size = @as(u32, words) * 8 };
}

/// The layout of a module that is compiled.
pub fn ofModule(module: *const types.WasmModule, allocator: std.mem.Allocator) error{OutOfMemory}!Layout {
    var imports: std.ArrayList(types.GlobalType) = .empty;
    defer imports.deinit(allocator);
    for (module.imports) |imp| if (imp.kind == .global) {
        if (imp.global_type) |global_type| try imports.append(allocator, global_type);
    };
    const Globals = struct {
        imported: []const types.GlobalType,
        module: *const types.WasmModule,

        pub fn at(self: @This(), i: usize) Global {
            const imported = i < self.imported.len;
            const global_type = if (imported) self.imported[i] else self.module.globals[i - self.imported.len].global_type;
            return .{ .type = global_type.val_type, .mutable = global_type.mutability == .mutable, .imported = imported };
        }
    };
    return layout(Globals{ .imported = imports.items, .module = module }, imports.items.len + module.globals.len, module.exports, allocator);
}

test "layout: only mutable globals that are imported or exported are shared" {
    const Globals = struct {
        const all = [_]Global{
            .{ .type = .i32, .mutable = true, .imported = true },
            .{ .type = .i32, .mutable = false, .imported = true },
            .{ .type = .v128, .mutable = true, .imported = false },
            .{ .type = .v128, .mutable = true, .imported = false },
            .{ .type = .i64, .mutable = false, .imported = false },
            .{ .type = .externref, .mutable = true, .imported = false },
            .{ .type = .f64, .mutable = true, .imported = false },
        };
        pub fn at(_: @This(), i: usize) Global {
            return all[i];
        }
    };
    const exports = [_]types.ExportDesc{
        .{ .name = "function", .kind = .function, .index = 6 },
        .{ .name = "imported", .kind = .global, .index = 0 },
        .{ .name = "vector", .kind = .global, .index = 2 },
        .{ .name = "constant", .kind = .global, .index = 4 },
        .{ .name = "reference", .kind = .global, .index = 5 },
    };
    const result = try layout(Globals{}, Globals.all.len, &exports, std.testing.allocator);
    defer std.testing.allocator.free(result.slots);
    const expected = [_]struct { GlobalSlot.Kind, u32 }{
        .{ .address, 0 },
        .{ .private, 8 },
        .{ .exported, 16 },
        .{ .private, 16 + instance_words * 8 },
        .{ .private, 32 + instance_words * 8 },
        .{ .address, 40 + instance_words * 8 },
        .{ .private, 48 + instance_words * 8 },
    };
    for (result.slots, expected) |slot, want| {
        try std.testing.expectEqual(want[0], slot.kind);
        try std.testing.expectEqual(want[1], slot.offset());
    }
    try std.testing.expectEqual(56 + instance_words * 8, result.size);
}
