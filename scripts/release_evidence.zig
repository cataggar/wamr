//! Validate release smoke-test evidence.
const std = @import("std");
const binary = @import("release_binary.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;

pub const Expected = struct {
    target: binary.Target,
    version: []const u8,
    fixture_sha256: [2][]const u8,
    stdout_sha256: [2][]const u8,
};

fn object(value: Value) !std.json.ObjectMap {
    return if (value == .object) value.object else error.InvalidReleaseEvidence;
}

fn array(value: Value) ![]const Value {
    return if (value == .array) value.array.items else error.InvalidReleaseEvidence;
}

fn field(map: std.json.ObjectMap, name: []const u8) !Value {
    return map.get(name) orelse error.InvalidReleaseEvidence;
}

fn text(value: Value) ![]const u8 {
    return if (value == .string) value.string else error.InvalidReleaseEvidence;
}

fn equals(map: std.json.ObjectMap, name: []const u8, expected: []const u8) !bool {
    return std.mem.eql(u8, try text(try field(map, name)), expected);
}

fn isNative(host: []const Value, target: binary.Target) !bool {
    if (host.len != 2) return false;
    return std.mem.eql(u8, try text(host[0]), @tagName(target.system)) and
        std.mem.eql(u8, try text(host[1]), @tagName(target.arch));
}

fn validateSmoke(allocator: Allocator, root: std.json.ObjectMap, expected: Expected) !void {
    const smoke = try object(try field(root, "native_smoke"));
    const host = try array(try field(root, "host"));
    const native = try isNative(host, expected.target);
    if (try equals(smoke, "status", "passed")) {
        if (!native) return error.NonNativeSmokeClaim;
        const versions = try object(try field(smoke, "versions"));
        if (versions.count() != 3) return error.InvalidSmokeVersions;
        const zamr = try std.fmt.allocPrint(allocator, "zamr {s}\n", .{expected.version});
        defer allocator.free(zamr);
        const zamrc = try std.fmt.allocPrint(allocator, "zamrc {s}\n", .{expected.version});
        defer allocator.free(zamrc);
        if (!try equals(versions, "zamr version", zamr) or
            !try equals(versions, "zamr --version", zamr) or
            !try equals(versions, "zamrc version", zamrc))
            return error.InvalidSmokeVersions;

        const cases = try array(try field(smoke, "cases"));
        if (cases.len != 2) return error.InvalidSmokeCases;
        const fixtures = [_][]const u8{
            "tests/coldstart/noop.wasm",
            "tests/regressions/1008-aot-magic-u32/printf-decimal.wasm",
        };
        for (cases, 0..) |case, index| {
            const data = try object(case);
            if (data.count() != 3 or
                !try equals(data, "fixture", fixtures[index]) or
                !try equals(data, "fixture_sha256", expected.fixture_sha256[index]) or
                !try equals(data, "stdout_sha256", expected.stdout_sha256[index]))
                return error.InvalidSmokeCases;
        }
    } else {
        if (expected.target.required_native or native or smoke.count() != 2 or
            !try equals(smoke, "status", "not-run") or
            !try equals(smoke, "reason", "host-target-mismatch"))
            return error.MissingNativeSmoke;
    }
}

pub fn validate(allocator: Allocator, report: Value, expected: Expected) !void {
    const root = try object(report);
    try validateSmoke(allocator, root, expected);
}

test "native smoke evidence requires exact versions, fixture hashes, and host" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        \\{"host":["linux","x86_64"],"native_smoke":{"status":"passed",
        \\"versions":{"zamr version":"zamr 1.2.3\n","zamr --version":"zamr 1.2.3\n","zamrc version":"zamrc 1.2.3\n"},
        \\"cases":[{"fixture":"tests/coldstart/noop.wasm","fixture_sha256":"a","stdout_sha256":"b"},
        \\{"fixture":"tests/regressions/1008-aot-magic-u32/printf-decimal.wasm","fixture_sha256":"c","stdout_sha256":"d"}]}}
    ;
    const report = try std.json.parseFromSliceLeaky(Value, allocator, source, .{});
    var expected: Expected = .{
        .target = binary.target("linux-x64").?,
        .version = "1.2.3",
        .fixture_sha256 = .{ "a", "c" },
        .stdout_sha256 = .{ "b", "d" },
    };
    try validate(allocator, report, expected);
    expected.version = "1.2.4";
    try std.testing.expectError(error.InvalidSmokeVersions, validate(allocator, report, expected));
    expected.version = "1.2.3";
    expected.fixture_sha256[1] = "wrong";
    try std.testing.expectError(error.InvalidSmokeCases, validate(allocator, report, expected));
    expected.fixture_sha256[1] = "c";
    expected.target = binary.target("linux-arm64").?;
    try std.testing.expectError(error.NonNativeSmokeClaim, validate(allocator, report, expected));
}

test "required native smoke cannot be omitted" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        \\{"host":["linux","x86_64"],"native_smoke":{"status":"not-run","reason":"host-target-mismatch"}}
    ;
    const report = try std.json.parseFromSliceLeaky(Value, allocator, source, .{});
    var expected: Expected = .{
        .target = binary.target("windows-arm64").?,
        .version = "1.2.3",
        .fixture_sha256 = .{ "", "" },
        .stdout_sha256 = .{ "", "" },
    };
    try validate(allocator, report, expected);
    expected.target = binary.target("macos-arm64").?;
    try validate(allocator, report, expected);
    expected.target = binary.target("windows-x64").?;
    try std.testing.expectError(error.MissingNativeSmoke, validate(allocator, report, expected));
}
