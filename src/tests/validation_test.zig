//! Validation rules about references and declared types. Each pair is a module
//! that is valid and one that differs in the type the rule is about.
//!
//! Part of the `trap_order_test.zig` binary.

const std = @import("std");

const expectModesPass = @import("trap_order_test.zig").expectModesPass;

const Pair = struct { valid: []const u8, invalid: []const u8 };

fn expectRules(definitions: []const u8, pairs: []const Pair) !void {
    for (pairs) |pair| {
        errdefer std.debug.print("{s}\n", .{pair.valid});
        // The assembler leaks what it knows about some modules.
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const script = try std.mem.concat(arena.allocator(), u8, &.{
            "(module ", definitions, pair.valid, ")\n(assert_invalid (module ", definitions, pair.invalid, ") \"\")\n",
        });
        try expectModesPass(&.{.interp}, arena.allocator(), "validation", script);
    }
}

test "a declared type fits its supertype" {
    try expectRules("(type $a (sub (func (param i64)))) (type $s (sub (struct (field i32) (field (mut i64)))))", &.{
        .{
            .valid = "(type (sub $a (func (param i64))))",
            .invalid = "(type (sub $a (func (param f64))))",
        },
        .{
            .valid = "(type $p (sub (func (param (ref $a))))) (type (sub $p (func (param (ref func)))))",
            .invalid = "(type $p (sub (func (param (ref func))))) (type (sub $p (func (param (ref $a)))))",
        },
        .{
            .valid = "(type $p (sub (func (result (ref func))))) (type (sub $p (func (result (ref $a)))))",
            .invalid = "(type $p (sub (func (result (ref $a))))) (type (sub $p (func (result (ref func)))))",
        },
        .{
            .valid = "(type (sub $s (struct (field i32) (field (mut i64)) (field f32))))",
            .invalid = "(type (sub $s (struct (field i32))))",
        },
        .{
            .valid = "(type (sub $s (struct (field i32) (field (mut i64)))))",
            .invalid = "(type (sub $s (struct (field i32) (field i64))))",
        },
        .{
            .valid = "(type $p (sub (array (ref null func)))) (type (sub $p (array (ref $a))))",
            .invalid = "(type $p (sub (array (mut (ref null func))))) (type (sub $p (array (mut (ref $a)))))",
        },
        .{
            .valid = "(type $p (sub (array i8))) (type (sub $p (array i8)))",
            .invalid = "(type $p (sub (array i8))) (type (sub $p (array i32)))",
        },
        .{
            .valid = "(type $p (sub (func))) (type (sub $p (func)))",
            .invalid = "(type $p (func)) (type (sub $p (func)))",
        },
        .{
            .valid = "(type $p (sub (func))) (type (sub $p (func)))",
            .invalid = "(type $p (sub (struct))) (type (sub $p (func)))",
        },
    });
}
