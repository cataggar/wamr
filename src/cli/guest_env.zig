const std = @import("std");
const builtin = @import("builtin");

pub const ParseResult = union(enum) {
    not_matched,
    matched,
    err: u8,
};

pub const Flags = struct {
    env: std.ArrayListUnmanaged([]const u8) = .empty,
    inherit: bool = false,

    pub fn deinit(self: *Flags, allocator: std.mem.Allocator) void {
        self.env.deinit(allocator);
    }

    pub fn tryParseArg(
        self: *Flags,
        allocator: std.mem.Allocator,
        args: []const []const u8,
        index: *usize,
    ) !ParseResult {
        const arg = args[index.*];
        if (std.mem.eql(u8, arg, "--inherit-env")) {
            self.inherit = true;
            return .matched;
        }
        if (!std.mem.eql(u8, arg, "--env") and !std.mem.startsWith(u8, arg, "--env=")) {
            return .not_matched;
        }
        const spec = if (std.mem.eql(u8, arg, "--env")) blk: {
            index.* += 1;
            if (index.* >= args.len) {
                std.debug.print("error: --env requires NAME[=VALUE]\n", .{});
                return .{ .err = 2 };
            }
            break :blk args[index.*];
        } else arg["--env=".len..];
        try self.env.append(allocator, spec);
        return .matched;
    }
};

pub const Var = struct {
    name: []const u8,
    value: []const u8,
};

pub const Environment = struct {
    allocator: std.mem.Allocator,
    vars: std.ArrayListUnmanaged(Var) = .empty,
    encoded: std.ArrayListUnmanaged([]const u8) = .empty,

    pub fn deinit(self: *Environment) void {
        for (self.encoded.items) |entry| self.allocator.free(entry);
        self.encoded.deinit(self.allocator);
        self.vars.deinit(self.allocator);
    }

    pub fn allocEntries(
        self: *const Environment,
        comptime Entry: type,
        allocator: std.mem.Allocator,
    ) ![]Entry {
        const entries = try allocator.alloc(Entry, self.vars.items.len);
        for (self.vars.items, entries) |source, *dest| {
            dest.* = .{ .name = source.name, .value = source.value };
        }
        return entries;
    }
};

pub fn build(
    allocator: std.mem.Allocator,
    host: *const std.process.Environ.Map,
    flags: Flags,
) !Environment {
    var result: Environment = .{ .allocator = allocator };
    errdefer result.deinit();

    if (flags.inherit) {
        var it = host.array_hash_map.iterator();
        while (it.next()) |entry| {
            try put(&result.vars, allocator, entry.key_ptr.*, entry.value_ptr.*);
        }
    }
    for (flags.env.items) |spec| {
        if (std.mem.indexOfScalar(u8, spec, '=')) |separator| {
            try put(&result.vars, allocator, spec[0..separator], spec[separator + 1 ..]);
        } else if (host.get(spec)) |value| {
            try put(&result.vars, allocator, spec, value);
        }
    }

    try result.encoded.ensureTotalCapacity(allocator, result.vars.items.len);
    for (result.vars.items) |entry| {
        const encoded = try std.fmt.allocPrint(allocator, "{s}={s}", .{ entry.name, entry.value });
        result.encoded.appendAssumeCapacity(encoded);
    }
    return result;
}

/// Windows ignores case in the names of environment variables.
fn sameName(a: []const u8, b: []const u8) bool {
    return if (builtin.os.tag == .windows) std.os.windows.eqlIgnoreCaseWtf8(a, b) else std.mem.eql(u8, a, b);
}

fn put(
    vars: *std.ArrayListUnmanaged(Var),
    allocator: std.mem.Allocator,
    name: []const u8,
    value: []const u8,
) !void {
    for (vars.items) |*entry| {
        if (sameName(entry.name, name)) {
            entry.* = .{ .name = name, .value = value };
            return;
        }
    }
    try vars.append(allocator, .{ .name = name, .value = value });
}

test "guest environment is explicit, inherited without duplicates, and last value wins" {
    const allocator = std.testing.allocator;
    var host = std.process.Environ.Map.init(allocator);
    defer host.deinit();
    try host.put("A", "host-a");
    try host.put("B", "host-b");

    var flags: Flags = .{ .inherit = true };
    defer flags.deinit(allocator);
    try flags.env.appendSlice(allocator, &.{ "A=one", "A=two", "B", "KEPT=1", "KEPT", "=empty-name" });
    var environment = try build(allocator, &host, flags);
    defer environment.deinit();

    try std.testing.expectEqualDeep(&[_]Var{
        .{ .name = "A", .value = "two" },
        .{ .name = "B", .value = "host-b" },
        .{ .name = "KEPT", .value = "1" },
        .{ .name = "", .value = "empty-name" },
    }, environment.vars.items);
    try std.testing.expectEqualDeep(&[_][]const u8{ "A=two", "B=host-b", "KEPT=1", "=empty-name" }, environment.encoded.items);
}

test "guest environment: names that differ in case are the same variable on Windows only" {
    const allocator = std.testing.allocator;
    var host = std.process.Environ.Map.init(allocator);
    defer host.deinit();
    try host.put("Straße Ä", "host");
    var flags: Flags = .{ .inherit = true };
    defer flags.deinit(allocator);
    try flags.env.append(allocator, "STRAßE ä=guest");
    var environment = try build(allocator, &host, flags);
    defer environment.deinit();
    const expected: []const Var = if (builtin.os.tag == .windows)
        &.{.{ .name = "STRAßE ä", .value = "guest" }}
    else
        &.{ .{ .name = "Straße Ä", .value = "host" }, .{ .name = "STRAßE ä", .value = "guest" } };
    try std.testing.expectEqualDeep(expected, environment.vars.items);
}
