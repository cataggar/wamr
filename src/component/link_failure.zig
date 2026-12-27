//! Which import of a component could not be linked, so that `wamr run` and `wamr serve` can name it.

const std = @import("std");

pub const LinkFailure = struct {
    /// The name of the import.
    name: []const u8,
    /// Whether a nested component imports it from an argument of `instantiate`.
    nested: bool,

    /// Records on the outermost instance the first import of `inst` that could not be linked.
    pub fn note(inst: anytype, name: []const u8) void {
        var root = inst;
        while (root.parent) |parent| root = parent;
        if (root.link_failure == null) root.link_failure = .{ .name = name, .nested = inst.parent != null };
    }

    /// `error.LinkFailed`, after keeping in `adapter` which import of `inst` failed.
    pub fn failed(adapter: anytype, inst: anytype) error{LinkFailed} {
        adapter.link_failure = inst.link_failure;
        return error.LinkFailed;
    }

    pub fn print(failure: ?LinkFailure) void {
        const f = failure orelse return std.debug.print("Error: the imports of the component cannot be linked.\n", .{});
        if (f.nested)
            std.debug.print("Error: the import `{s}` of a nested component cannot be linked.\n", .{f.name})
        else
            std.debug.print("Error: the component imports `{s}`, which this host does not provide.\n", .{f.name});
    }
};
