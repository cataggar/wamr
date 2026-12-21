//! Shared helpers for the `src/` architecture guardrails
//! (`layer_check.zig`, `file_size_ratchet.zig`).

const std = @import("std");

const Allocator = std.mem.Allocator;

/// Lists the repository's `src/**/*.zig` files (tracked plus untracked,
/// honoring `.gitignore`), sorted, as repository-relative `/` paths.
/// Must run from the repository root.
pub fn listZigSources(allocator: Allocator, io: std.Io) ![]const []const u8 {
    const result = try std.process.run(allocator, io, .{
        .argv = &.{ "git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "src" },
        .stdout_limit = .limited(16 * 1024 * 1024),
    });
    if (result.term != .exited or result.term.exited != 0) {
        std.debug.print("git ls-files failed: {s}\n", .{result.stderr});
        return error.GitFailed;
    }
    var paths: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, result.stdout, 0);
    while (it.next()) |path| {
        if (!std.mem.startsWith(u8, path, "src/") or !std.mem.endsWith(u8, path, ".zig")) continue;
        // Skip paths deleted from the working tree but still in the index.
        std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        try paths.append(allocator, path);
    }
    if (paths.items.len == 0) {
        std.debug.print("no src/**/*.zig files found; run from the repository root\n", .{});
        return error.NoSources;
    }
    std.mem.sort([]const u8, paths.items, {}, lessThan);
    return paths.items;
}

/// Reads a source file with the trailing NUL sentinel the Zig tokenizer needs.
pub fn readSource(allocator: Allocator, io: std.Io, path: []const u8) ![:0]u8 {
    return std.Io.Dir.cwd().readFileAllocOptions(io, path, allocator, .limited(64 * 1024 * 1024), .of(u8), 0);
}

pub fn writeBaseline(dir: std.Io.Dir, io: std.Io, path: []const u8, contents: []const u8) !void {
    var pending = try dir.createFileAtomic(io, path, .{ .replace = true });
    defer pending.deinit(io);
    try pending.file.writeStreamingAll(io, contents);
    try pending.file.sync(io);
    try pending.replace(io);
}

pub fn lessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

test "atomic baseline replacement preserves the original on sync or rename failure" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const path = "baseline.txt";
    try tmp.dir.writeFile(io, .{ .sub_path = path, .data = "original\n" });

    var failing = io.vtable.*;
    failing.fileSync = struct {
        fn sync(_: ?*anyopaque, _: std.Io.File) std.Io.File.SyncError!void {
            return error.NoSpaceLeft;
        }
    }.sync;
    const failing_io: std.Io = .{ .userdata = io.userdata, .vtable = &failing };
    try std.testing.expectError(error.NoSpaceLeft, writeBaseline(tmp.dir, failing_io, path, "unpublished\n"));
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("original\n", try tmp.dir.readFile(io, path, &buf));

    failing.fileSync = io.vtable.fileSync;
    failing.dirRename = struct {
        fn rename(_: ?*anyopaque, _: std.Io.Dir, _: []const u8, _: std.Io.Dir, _: []const u8) std.Io.Dir.RenameError!void {
            return error.AccessDenied;
        }
    }.rename;
    try std.testing.expectError(error.AccessDenied, writeBaseline(tmp.dir, failing_io, path, "unpublished\n"));
    try std.testing.expectEqualStrings("original\n", try tmp.dir.readFile(io, path, &buf));

    try writeBaseline(tmp.dir, io, path, "new\n");
    try std.testing.expectEqualStrings("new\n", try tmp.dir.readFile(io, path, &buf));
    var entries = tmp.dir.iterate();
    try std.testing.expectEqualStrings(path, (try entries.next(io)).?.name);
    try std.testing.expect(try entries.next(io) == null);
}
