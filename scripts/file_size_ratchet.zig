//! File-size growth ratchet for `src/**/*.zig`.
//!
//! * Files listed in `scripts/file-size-baseline.txt` are grandfathered
//!   oversized files. They may shrink but never grow past their recorded
//!   ceiling, so decomposition into focused modules can proceed gradually.
//! * Every other file must stay within `hard_limit` lines; files above
//!   `soft_limit` get a non-fatal note so they are split before the gate.
//! * Stale baseline entries (deleted files, or files that are back within
//!   the hard limit) fail so the baseline only ever shrinks.
//!
//! Raising a ceiling is a deliberate, reviewed decision: regenerate the
//! baseline and justify the diff in the pull request.
//!
//! Usage (from the repository root):
//!   zig build check-file-sizes
//!   zig run scripts/file_size_ratchet.zig -- --write-baseline

const std = @import("std");
const source_files = @import("source_files.zig");

const Allocator = std.mem.Allocator;
const baseline_path = "scripts/file-size-baseline.txt";
pub const soft_limit = 1500;
pub const hard_limit = 2000;

pub const Measured = struct {
    path: []const u8,
    lines: usize,
};

pub const Report = struct {
    errors: std.ArrayList([]const u8) = .empty,
    notes: std.ArrayList([]const u8) = .empty,
};

pub fn countLines(contents: []const u8) usize {
    const newlines = std.mem.count(u8, contents, "\n");
    return if (contents.len != 0 and contents[contents.len - 1] != '\n') newlines + 1 else newlines;
}

/// Parses `path<TAB>max_lines` entries; `#` lines and blank lines are ignored.
pub fn parseBaseline(allocator: Allocator, text: []const u8, report: *Report) !std.StringArrayHashMapUnmanaged(usize) {
    var entries: std.StringArrayHashMapUnmanaged(usize) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var number: usize = 0;
    while (lines.next()) |raw| {
        number += 1;
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0 or line[0] == '#') continue;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse {
            try report.errors.append(allocator, try std.fmt.allocPrint(allocator, "{s}:{d}: expected `path<TAB>max_lines`", .{ baseline_path, number }));
            continue;
        };
        const path = line[0..tab];
        const max_lines = std.fmt.parseInt(usize, line[tab + 1 ..], 10) catch {
            try report.errors.append(allocator, try std.fmt.allocPrint(allocator, "{s}:{d}: invalid line count '{s}'", .{ baseline_path, number, line[tab + 1 ..] }));
            continue;
        };
        if (max_lines <= hard_limit) {
            try report.errors.append(allocator, try std.fmt.allocPrint(allocator, "{s}:{d}: {s} ceiling {d} is within the hard limit ({d}); remove the entry", .{ baseline_path, number, path, max_lines, hard_limit }));
            continue;
        }
        const entry = try entries.getOrPut(allocator, path);
        if (entry.found_existing) {
            try report.errors.append(allocator, try std.fmt.allocPrint(allocator, "{s}:{d}: duplicate entry for {s}", .{ baseline_path, number, path }));
            continue;
        }
        entry.value_ptr.* = max_lines;
    }
    return entries;
}

pub fn check(allocator: Allocator, files: []const Measured, baseline_text: []const u8) !Report {
    var report: Report = .{};
    var baseline = try parseBaseline(allocator, baseline_text, &report);
    defer baseline.deinit(allocator);
    var present: std.StringHashMapUnmanaged(void) = .empty;
    defer present.deinit(allocator);
    for (files) |file| {
        try present.put(allocator, file.path, {});
        if (baseline.get(file.path)) |ceiling| {
            if (file.lines > ceiling) {
                try report.errors.append(allocator, try std.fmt.allocPrint(
                    allocator,
                    "{s}: grew from {d} to {d} lines; oversized files may not grow. Move code into a focused module, or justify raising the ceiling in {s}",
                    .{ file.path, ceiling, file.lines, baseline_path },
                ));
            } else if (file.lines <= hard_limit) {
                try report.errors.append(allocator, try std.fmt.allocPrint(
                    allocator,
                    "{s}: now {d} lines, within the hard limit ({d}); remove its entry from {s}",
                    .{ file.path, file.lines, hard_limit, baseline_path },
                ));
            } else if (file.lines < ceiling) {
                try report.notes.append(allocator, try std.fmt.allocPrint(
                    allocator,
                    "{s}: shrank from {d} to {d} lines; run `zig run scripts/file_size_ratchet.zig -- --write-baseline` to lock in the lower ceiling",
                    .{ file.path, ceiling, file.lines },
                ));
            }
        } else if (file.lines > hard_limit) {
            try report.errors.append(allocator, try std.fmt.allocPrint(
                allocator,
                "{s}: {d} lines exceeds the hard limit of {d}; split it into focused modules",
                .{ file.path, file.lines, hard_limit },
            ));
        } else if (file.lines > soft_limit) {
            try report.notes.append(allocator, try std.fmt.allocPrint(
                allocator,
                "{s}: {d} lines exceeds the soft limit of {d} (hard limit {d}); consider splitting it",
                .{ file.path, file.lines, soft_limit, hard_limit },
            ));
        }
    }
    for (baseline.keys()) |path| {
        if (present.contains(path)) continue;
        try report.errors.append(allocator, try std.fmt.allocPrint(allocator, "{s}: stale baseline entry for a missing file; remove it from {s}", .{ path, baseline_path }));
    }
    return report;
}

pub fn renderBaseline(allocator: Allocator, files: []const Measured) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.print(allocator,
        \\# Grandfathered src/**/*.zig files over the {d}-line hard limit (path<TAB>max_lines).
        \\# See scripts/file_size_ratchet.zig. Ceilings may only go down; raising one needs review.
        \\
    , .{hard_limit});
    for (files) |file| {
        if (file.lines <= hard_limit) continue;
        try out.print(allocator, "{s}\t{d}\n", .{ file.path, file.lines });
    }
    return out.items;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len > 2 or (args.len == 2 and !std.mem.eql(u8, args[1], "--write-baseline"))) {
        std.debug.print("usage: file-size-ratchet [--write-baseline]\n", .{});
        return error.InvalidArguments;
    }
    const paths = try source_files.listZigSources(allocator, io);
    const files = try allocator.alloc(Measured, paths.len);
    for (paths, files) |path, *file| {
        const contents = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024));
        file.* = .{ .path = path, .lines = countLines(contents) };
    }
    if (args.len == 2) {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = baseline_path, .data = try renderBaseline(allocator, files) });
        std.debug.print("wrote {s}\n", .{baseline_path});
        return;
    }
    const baseline = try std.Io.Dir.cwd().readFileAlloc(io, baseline_path, allocator, .limited(1024 * 1024));
    const report = try check(allocator, files, baseline);
    for (report.notes.items) |note| std.debug.print("note: {s}\n", .{note});
    for (report.errors.items) |message| std.debug.print("error: {s}\n", .{message});
    if (report.errors.items.len != 0) std.process.exit(1);
    std.debug.print("file-size ratchet: {d} files within limits ({d} notes)\n", .{ files.len, report.notes.items.len });
}

test "count lines matches wc -l for terminated files and counts a trailing partial line" {
    try std.testing.expectEqual(@as(usize, 0), countLines(""));
    try std.testing.expectEqual(@as(usize, 1), countLines("a\n"));
    try std.testing.expectEqual(@as(usize, 2), countLines("a\nb"));
    try std.testing.expectEqual(@as(usize, 2), countLines("\n\n"));
}

test "ratchet gates growth, new oversized files and stale entries" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const baseline = "# header\nsrc/big.zig\t5000\nsrc/split.zig\t3000\n";

    const steady = try check(allocator, &.{
        .{ .path = "src/big.zig", .lines = 5000 },
        .{ .path = "src/split.zig", .lines = 2500 },
        .{ .path = "src/near.zig", .lines = 1800 },
        .{ .path = "src/small.zig", .lines = 100 },
    }, baseline);
    try std.testing.expectEqual(@as(usize, 0), steady.errors.items.len);
    // `split.zig` can be tightened and `near.zig` is over the soft limit.
    try std.testing.expectEqual(@as(usize, 2), steady.notes.items.len);

    const grown = try check(allocator, &.{
        .{ .path = "src/big.zig", .lines = 5001 },
        .{ .path = "src/split.zig", .lines = 3000 },
        .{ .path = "src/new.zig", .lines = hard_limit + 1 },
    }, baseline);
    try std.testing.expectEqual(@as(usize, 2), grown.errors.items.len);
    try std.testing.expect(std.mem.startsWith(u8, grown.errors.items[0], "src/big.zig: grew from 5000 to 5001"));
    try std.testing.expect(std.mem.startsWith(u8, grown.errors.items[1], "src/new.zig: 2001 lines exceeds the hard limit"));

    const stale = try check(allocator, &.{
        .{ .path = "src/big.zig", .lines = hard_limit },
    }, baseline);
    try std.testing.expectEqual(@as(usize, 2), stale.errors.items.len);
    try std.testing.expect(std.mem.startsWith(u8, stale.errors.items[0], "src/big.zig: now 2000 lines, within the hard limit"));
    try std.testing.expect(std.mem.startsWith(u8, stale.errors.items[1], "src/split.zig: stale baseline entry"));
}

test "malformed and redundant baseline entries are rejected" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const report = try check(arena.allocator(), &.{
        .{ .path = "src/big.zig", .lines = 3000 },
    }, "src/big.zig\t3000\nsrc/big.zig\t3000\nsrc/small.zig\t1000\nsrc/bad.zig\tlots\nno-tab\n");
    try std.testing.expectEqual(@as(usize, 4), report.errors.items.len);
}

test "rendered baseline lists only files over the hard limit and round-trips" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const files = [_]Measured{
        .{ .path = "src/a.zig", .lines = hard_limit },
        .{ .path = "src/b.zig", .lines = hard_limit + 1 },
    };
    const text = try renderBaseline(allocator, &files);
    try std.testing.expect(std.mem.endsWith(u8, text, "\nsrc/b.zig\t2001\n"));
    try std.testing.expect(std.mem.indexOf(u8, text, "src/a.zig") == null);
    const report = try check(allocator, &files, text);
    try std.testing.expectEqual(@as(usize, 0), report.errors.items.len);
}
