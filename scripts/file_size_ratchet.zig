//! Pure-Zig file-size growth ratchet for `src/**/*.zig`.
//!
//! Resolves the git repository root so running from any subdirectory scans the
//! full repository's `src/**/*.zig` files and reads/writes the baseline at the
//! repository root.
//!
//! Prevents monolithic source files from growing silently while locking in
//! every reduction during decomposition into focused modules:
//!
//! - Newly created (non-baselined) `src/**/*.zig` files must be `<= 2000` lines.
//! - Existing oversized files must match their recorded exact line count cap in
//!   `scripts/file-size-ratchet-baseline.tsv` (`<path>\t<max_lines>`, sorted
//!   lexicographically by path).
//! - Growing past the baseline FAILS.
//! - Shrinking below the baseline (or dropping to `<= 2000` lines) ALSO FAILS
//!   so freed lines are locked in immediately via `--update` (`zig build
//!   update-file-sizes`) and can never silently grow back.
//! - Deleted baselined files and missing baseline files fail closed.
//! - Passing `--update` refreshes `scripts/file-size-ratchet-baseline.tsv`
//!   downward only (ratcheting down shrunk files, dropping files `<= 2000`
//!   lines and deleted files, and refusing to raise any cap or admit a new
//!   oversized file).
//! - Passing `--update --rename <old> <new>` (repeatable) transfers a
//!   baselined file's cap cleanly across a rename while still forbidding growth.
//!
//! Line-counting rule:
//! - Empty files have 0 lines.
//! - Non-empty files count every `'\n'` byte, plus 1 if the final byte is not
//!   `'\n'`. For standard newline-terminated Zig files this matches `wc -l`
//!   exactly while preventing circumvention via a missing trailing newline.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const baseline_path = "scripts/file-size-ratchet-baseline.tsv";
pub const max_new_file_lines: usize = 2000;

const baseline_header =
    \\# File-size growth ratchet baseline for src/**/*.zig (hard ceiling for new files: 2000 lines).
    \\# Format: <path>\t<max_lines> (sorted lexicographically by path).
    \\# Line count counts '\n' bytes (+1 for a non-empty file without a trailing '\n').
    \\# Refresh after shrinking, splitting, or renaming a file with:
    \\#   zig run scripts/file_size_ratchet.zig -- --update [--rename <old> <new>]...
    \\#   zig build update-file-sizes
    \\
;

pub const BaselineEntry = struct {
    path: []const u8,
    max_lines: usize,
};

pub const FileMeasurement = struct {
    path: []const u8,
    lines: usize,
};

pub const RenameMapping = struct {
    old_path: []const u8,
    new_path: []const u8,
};

pub const CliOptions = struct {
    update_mode: bool = false,
    renames: []RenameMapping = &.{},

    pub fn deinit(self: CliOptions, allocator: Allocator) void {
        allocator.free(self.renames);
    }
};

pub const ViolationKind = enum {
    no_source_files,
    new_file_over_limit,
    baselined_file_grew,
    baselined_file_shrunk,
    baselined_file_under_limit,
    missing_baselined_file,
    baseline_below_limit,
    invalid_rename,
};

pub const Violation = struct {
    kind: ViolationKind,
    path: []const u8,
    lines: usize,
    limit: usize,
    detail: []const u8 = "",
};

pub const Report = struct {
    violations: std.ArrayList(Violation) = .empty,

    pub fn deinit(self: *Report, allocator: Allocator) void {
        self.violations.deinit(allocator);
    }

    pub fn isOk(self: *const Report) bool {
        return self.violations.items.len == 0;
    }
};

pub const ParseBaselineError = error{
    InvalidFormat,
    InvalidLineCount,
    DuplicatePath,
    OutOfMemory,
};

pub const UpdateResult = struct {
    entries: std.ArrayList(BaselineEntry) = .empty,
    violations: std.ArrayList(Violation) = .empty,

    pub fn deinit(self: *UpdateResult, allocator: Allocator) void {
        self.entries.deinit(allocator);
        self.violations.deinit(allocator);
    }

    pub fn isOk(self: *const UpdateResult) bool {
        return self.violations.items.len == 0;
    }
};

/// Count lines consistently with `wc -l` for newline-terminated files, while
/// still counting a final unterminated line in non-empty files.
pub fn countLines(contents: []const u8) usize {
    if (contents.len == 0) return 0;
    var count: usize = 0;
    for (contents) |byte| {
        if (byte == '\n') count += 1;
    }
    if (contents[contents.len - 1] != '\n') count += 1;
    return count;
}

pub fn parseArgs(allocator: Allocator, args: []const []const u8) !CliOptions {
    var update_mode = false;
    var renames: std.ArrayList(RenameMapping) = .empty;
    errdefer renames.deinit(allocator);

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--update")) {
            update_mode = true;
        } else if (std.mem.eql(u8, arg, "--rename")) {
            if (i + 2 >= args.len) return error.InvalidArguments;
            try renames.append(allocator, .{
                .old_path = args[i + 1],
                .new_path = args[i + 2],
            });
            i += 2;
        } else {
            return error.InvalidArguments;
        }
    }

    if (renames.items.len > 0 and !update_mode) {
        return error.InvalidArguments;
    }

    return .{
        .update_mode = update_mode,
        .renames = try renames.toOwnedSlice(allocator),
    };
}

pub fn parseBaseline(allocator: Allocator, contents: []const u8) ParseBaselineError![]BaselineEntry {
    var entries: std.ArrayList(BaselineEntry) = .empty;
    errdefer {
        for (entries.items) |entry| allocator.free(entry.path);
        entries.deinit(allocator);
    }

    var seen: std.StringHashMap(void) = .init(allocator);
    defer seen.deinit();

    var lines = std.mem.splitScalar(u8, contents, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;

        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return error.InvalidFormat;
        const path = line[0..tab];
        const count_str = line[tab + 1 ..];
        if (path.len == 0 or count_str.len == 0 or std.mem.indexOfScalar(u8, count_str, '\t') != null) {
            return error.InvalidFormat;
        }

        const max_lines = std.fmt.parseInt(usize, count_str, 10) catch return error.InvalidLineCount;
        if (max_lines == 0) return error.InvalidLineCount;

        if (seen.contains(path)) return error.DuplicatePath;

        const path_copy = try allocator.dupe(u8, path);
        errdefer allocator.free(path_copy);
        try seen.put(path_copy, {});
        try entries.append(allocator, .{ .path = path_copy, .max_lines = max_lines });
    }

    return entries.toOwnedSlice(allocator);
}

pub fn freeBaseline(allocator: Allocator, entries: []const BaselineEntry) void {
    for (entries) |entry| allocator.free(entry.path);
    allocator.free(entries);
}

pub fn formatBaseline(allocator: Allocator, entries: []const BaselineEntry) ![]u8 {
    const sorted = try allocator.dupe(BaselineEntry, entries);
    defer allocator.free(sorted);
    std.mem.sort(BaselineEntry, sorted, {}, struct {
        fn less(_: void, a: BaselineEntry, b: BaselineEntry) bool {
            return std.mem.order(u8, a.path, b.path) == .lt;
        }
    }.less);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, baseline_header);
    var num_buf: [32]u8 = undefined;
    for (sorted) |entry| {
        try out.appendSlice(allocator, entry.path);
        try out.append(allocator, '\t');
        const num = std.fmt.bufPrint(&num_buf, "{d}", .{entry.max_lines}) catch unreachable;
        try out.appendSlice(allocator, num);
        try out.append(allocator, '\n');
    }
    return out.toOwnedSlice(allocator);
}

/// Evaluate measured `src/**/*.zig` files against the baseline and 2,000-line ceiling.
/// Shrinking a baselined file is a hard failure so freed lines must be ratcheted
/// down immediately with `--update` and can never silently grow back.
pub fn evaluate(
    allocator: Allocator,
    files: []const FileMeasurement,
    baseline: []const BaselineEntry,
) !Report {
    var report: Report = .{};
    errdefer report.deinit(allocator);

    if (files.len == 0) {
        try report.violations.append(allocator, .{
            .kind = .no_source_files,
            .path = "src/",
            .lines = 0,
            .limit = 1,
        });
        return report;
    }

    var base_map: std.StringHashMap(usize) = .init(allocator);
    defer base_map.deinit();

    const base_seen = try allocator.alloc(bool, baseline.len);
    defer allocator.free(base_seen);
    @memset(base_seen, false);

    for (baseline, 0..) |entry, idx| {
        if (entry.max_lines <= max_new_file_lines) {
            try report.violations.append(allocator, .{
                .kind = .baseline_below_limit,
                .path = entry.path,
                .lines = entry.max_lines,
                .limit = max_new_file_lines,
            });
        }
        try base_map.put(entry.path, idx);
    }

    for (files) |file| {
        if (base_map.get(file.path)) |idx| {
            base_seen[idx] = true;
            const max_lines = baseline[idx].max_lines;
            if (file.lines > max_lines) {
                try report.violations.append(allocator, .{
                    .kind = .baselined_file_grew,
                    .path = file.path,
                    .lines = file.lines,
                    .limit = max_lines,
                });
            } else if (file.lines <= max_new_file_lines) {
                try report.violations.append(allocator, .{
                    .kind = .baselined_file_under_limit,
                    .path = file.path,
                    .lines = file.lines,
                    .limit = max_lines,
                });
            } else if (file.lines < max_lines) {
                try report.violations.append(allocator, .{
                    .kind = .baselined_file_shrunk,
                    .path = file.path,
                    .lines = file.lines,
                    .limit = max_lines,
                });
            }
        } else if (file.lines > max_new_file_lines) {
            try report.violations.append(allocator, .{
                .kind = .new_file_over_limit,
                .path = file.path,
                .lines = file.lines,
                .limit = max_new_file_lines,
            });
        }
    }

    for (baseline, 0..) |entry, idx| {
        if (!base_seen[idx]) {
            try report.violations.append(allocator, .{
                .kind = .missing_baselined_file,
                .path = entry.path,
                .lines = 0,
                .limit = entry.max_lines,
            });
        }
    }

    return report;
}

fn isSrcZigPath(path: []const u8) bool {
    return std.mem.startsWith(u8, path, "src/") and std.mem.endsWith(u8, path, ".zig");
}

/// Compute a refreshed baseline for `--update` (optionally with `--rename` pairs).
/// Enforces downward-only ratcheting: shrunk files lower their cap, files
/// `<= 2000` lines and deleted files are dropped, valid `--rename <old> <new>`
/// mappings transfer `<old>`'s cap to `<new>` (still forbidding growth), and
/// any grown or newly oversized file is rejected.
pub fn computeUpdatedBaseline(
    allocator: Allocator,
    files: []const FileMeasurement,
    existing_baseline: []const BaselineEntry,
    renames: []const RenameMapping,
) !UpdateResult {
    var result: UpdateResult = .{};
    errdefer result.deinit(allocator);

    if (files.len == 0) {
        try result.violations.append(allocator, .{
            .kind = .no_source_files,
            .path = "src/",
            .lines = 0,
            .limit = 1,
        });
        return result;
    }

    var file_set: std.StringHashMap(void) = .init(allocator);
    defer file_set.deinit();
    for (files) |file| {
        try file_set.put(file.path, {});
    }

    var existing_map: std.StringHashMap(usize) = .init(allocator);
    defer existing_map.deinit();
    for (existing_baseline) |entry| {
        try existing_map.put(entry.path, entry.max_lines);
    }

    // Validate `--rename <old> <new>` mappings and build effective cap map.
    var effective_caps: std.StringHashMap(usize) = .init(allocator);
    defer effective_caps.deinit();
    for (existing_baseline) |entry| {
        try effective_caps.put(entry.path, entry.max_lines);
    }

    var seen_old: std.StringHashMap(void) = .init(allocator);
    defer seen_old.deinit();
    var seen_new: std.StringHashMap(void) = .init(allocator);
    defer seen_new.deinit();

    for (renames) |r| {
        if (!isSrcZigPath(r.old_path) or !isSrcZigPath(r.new_path) or std.mem.eql(u8, r.old_path, r.new_path)) {
            try result.violations.append(allocator, .{
                .kind = .invalid_rename,
                .path = r.new_path,
                .lines = 0,
                .limit = 0,
                .detail = "both paths must be distinct src/**/*.zig paths",
            });
            continue;
        }
        if (seen_old.contains(r.old_path) or seen_new.contains(r.new_path)) {
            try result.violations.append(allocator, .{
                .kind = .invalid_rename,
                .path = r.new_path,
                .lines = 0,
                .limit = 0,
                .detail = "duplicate --rename source or destination path",
            });
            continue;
        }
        try seen_old.put(r.old_path, {});
        try seen_new.put(r.new_path, {});

        const old_cap = existing_map.get(r.old_path) orelse {
            try result.violations.append(allocator, .{
                .kind = .invalid_rename,
                .path = r.old_path,
                .lines = 0,
                .limit = 0,
                .detail = "rename source is not in the existing baseline",
            });
            continue;
        };
        if (file_set.contains(r.old_path)) {
            try result.violations.append(allocator, .{
                .kind = .invalid_rename,
                .path = r.old_path,
                .lines = 0,
                .limit = old_cap,
                .detail = "rename source still exists in src/ (expected a move, not a copy)",
            });
            continue;
        }
        if (!file_set.contains(r.new_path)) {
            try result.violations.append(allocator, .{
                .kind = .invalid_rename,
                .path = r.new_path,
                .lines = 0,
                .limit = old_cap,
                .detail = "rename destination does not exist in src/",
            });
            continue;
        }
        if (existing_map.contains(r.new_path)) {
            try result.violations.append(allocator, .{
                .kind = .invalid_rename,
                .path = r.new_path,
                .lines = 0,
                .limit = old_cap,
                .detail = "rename destination is already present in the baseline",
            });
            continue;
        }

        _ = effective_caps.remove(r.old_path);
        try effective_caps.put(r.new_path, old_cap);
    }

    for (files) |file| {
        if (effective_caps.get(file.path)) |old_max| {
            if (file.lines > old_max) {
                try result.violations.append(allocator, .{
                    .kind = .baselined_file_grew,
                    .path = file.path,
                    .lines = file.lines,
                    .limit = old_max,
                });
                continue;
            }
        } else if (file.lines > max_new_file_lines) {
            try result.violations.append(allocator, .{
                .kind = .new_file_over_limit,
                .path = file.path,
                .lines = file.lines,
                .limit = max_new_file_lines,
            });
            continue;
        }

        if (file.lines > max_new_file_lines) {
            try result.entries.append(allocator, .{
                .path = file.path,
                .max_lines = file.lines,
            });
        }
    }

    std.mem.sort(BaselineEntry, result.entries.items, {}, struct {
        fn less(_: void, a: BaselineEntry, b: BaselineEntry) bool {
            return std.mem.order(u8, a.path, b.path) == .lt;
        }
    }.less);

    return result;
}

pub fn resolveRepoRoot(allocator: Allocator, io: std.Io) ![]u8 {
    const res = try std.process.run(allocator, io, .{
        .argv = &.{ "git", "rev-parse", "--show-toplevel" },
        .stdout_limit = .limited(64 * 1024),
    });
    defer allocator.free(res.stderr);
    if (res.term != .exited or res.term.exited != 0) {
        allocator.free(res.stdout);
        std.debug.print("git rev-parse --show-toplevel failed: {s}\n", .{res.stderr});
        return error.GitFailed;
    }
    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (trimmed.len == 0) {
        allocator.free(res.stdout);
        return error.GitFailed;
    }
    const out = try allocator.dupe(u8, trimmed);
    allocator.free(res.stdout);
    return out;
}

fn collectMeasurements(
    allocator: Allocator,
    io: std.Io,
    repo_root: []const u8,
    repo_dir: std.Io.Dir,
) ![]FileMeasurement {
    const res = try std.process.run(allocator, io, .{
        .argv = &.{ "git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "src" },
        .cwd = .{ .path = repo_root },
        .stdout_limit = .limited(16 * 1024 * 1024),
    });
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("git ls-files failed: {s}\n", .{res.stderr});
        return error.GitFailed;
    }

    var paths: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, res.stdout, 0);
    while (it.next()) |path| {
        if (path.len == 0) continue;
        if (!isSrcZigPath(path)) continue;
        try paths.append(allocator, path);
    }

    std.mem.sort([]const u8, paths.items, {}, struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.less);

    var measurements: std.ArrayList(FileMeasurement) = .empty;
    for (paths.items) |path| {
        const contents = repo_dir.readFileAlloc(
            io,
            path,
            allocator,
            .limited(16 * 1024 * 1024),
        ) catch |err| switch (err) {
            error.FileNotFound, error.IsDir => continue,
            else => return err,
        };
        try measurements.append(allocator, .{
            .path = path,
            .lines = countLines(contents),
        });
    }

    return measurements.toOwnedSlice(allocator);
}

fn printViolation(v: Violation) void {
    switch (v.kind) {
        .no_source_files => std.debug.print(
            "file-size-ratchet: no src/**/*.zig files were scanned (check repository root / working directory)\n",
            .{},
        ),
        .new_file_over_limit => std.debug.print(
            "file-size-ratchet: {s} has {d} lines (exceeds {d}-line ceiling for new/unbaselined files by +{d}); split into smaller modules or keep <= {d} lines\n",
            .{ v.path, v.lines, v.limit, v.lines - v.limit, v.limit },
        ),
        .baselined_file_grew => std.debug.print(
            "file-size-ratchet: {s} grew to {d} lines (baseline cap: {d}, +{d}); decompose new code into separate modules instead of growing this file\n",
            .{ v.path, v.lines, v.limit, v.lines - v.limit },
        ),
        .baselined_file_shrunk => std.debug.print(
            "file-size-ratchet: {s} shrank to {d} lines (baseline: {d}, -{d}); run `zig run scripts/file_size_ratchet.zig -- --update` or `zig build update-file-sizes` to ratchet down the baseline\n",
            .{ v.path, v.lines, v.limit, v.limit - v.lines },
        ),
        .baselined_file_under_limit => std.debug.print(
            "file-size-ratchet: {s} is now {d} lines (<= {d}, down from baseline {d}); run `zig run scripts/file_size_ratchet.zig -- --update` or `zig build update-file-sizes` to remove it from the baseline\n",
            .{ v.path, v.lines, max_new_file_lines, v.limit },
        ),
        .missing_baselined_file => std.debug.print(
            "file-size-ratchet: stale baseline entry for missing file {s} (baseline: {d}); run `zig run scripts/file_size_ratchet.zig -- --update` (or `--update --rename <old> <new>`) to update the baseline\n",
            .{ v.path, v.limit },
        ),
        .baseline_below_limit => std.debug.print(
            "file-size-ratchet: unnecessary baseline entry for {s} ({d} <= {d}); run `zig run scripts/file_size_ratchet.zig -- --update` to remove it\n",
            .{ v.path, v.lines, v.limit },
        ),
        .invalid_rename => std.debug.print(
            "file-size-ratchet: invalid --rename involving {s}: {s}\n",
            .{ v.path, v.detail },
        ),
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    const opts = parseArgs(allocator, args) catch {
        std.debug.print("usage: file-size-ratchet [--update [--rename <old> <new>]...]\n", .{});
        return error.InvalidArguments;
    };

    const repo_root = try resolveRepoRoot(allocator, init.io);
    var repo_dir = try std.Io.Dir.openDirAbsolute(init.io, repo_root, .{});
    defer repo_dir.close(init.io);

    const baseline_bytes = repo_dir.readFileAlloc(
        init.io,
        baseline_path,
        allocator,
        .limited(4 * 1024 * 1024),
    ) catch |err| {
        std.debug.print("file-size-ratchet: failed to read {s} from repo root {s}: {s}\n", .{
            baseline_path,
            repo_root,
            @errorName(err),
        });
        std.process.exit(1);
    };
    const baseline = try parseBaseline(allocator, baseline_bytes);
    const measurements = try collectMeasurements(allocator, init.io, repo_root, repo_dir);

    if (opts.update_mode) {
        var updated = try computeUpdatedBaseline(allocator, measurements, baseline, opts.renames);
        defer updated.deinit(allocator);

        if (!updated.isOk()) {
            for (updated.violations.items) |v| printViolation(v);
            std.debug.print(
                "file-size-ratchet: --update refused ({d} violation(s))\n",
                .{updated.violations.items.len},
            );
            std.process.exit(1);
        }

        const formatted = try formatBaseline(allocator, updated.entries.items);
        try repo_dir.writeFile(init.io, .{
            .sub_path = baseline_path,
            .data = formatted,
        });
        std.debug.print("file-size-ratchet: updated {s} ({d} baselined file(s) > {d} lines)\n", .{
            baseline_path,
            updated.entries.items.len,
            max_new_file_lines,
        });
        return;
    }

    var report = try evaluate(allocator, measurements, baseline);
    defer report.deinit(allocator);

    if (!report.isOk()) {
        for (report.violations.items) |v| printViolation(v);
        std.debug.print("file-size-ratchet: FAILED ({d} violation(s) across {d} files)\n", .{
            report.violations.items.len,
            measurements.len,
        });
        std.process.exit(1);
    }
}

test "countLines matches newline count and handles unterminated trailing lines" {
    try std.testing.expectEqual(@as(usize, 0), countLines(""));
    try std.testing.expectEqual(@as(usize, 1), countLines("\n"));
    try std.testing.expectEqual(@as(usize, 1), countLines("const x = 1;"));
    try std.testing.expectEqual(@as(usize, 1), countLines("const x = 1;\n"));
    try std.testing.expectEqual(@as(usize, 2), countLines("a\nb\n"));
    try std.testing.expectEqual(@as(usize, 2), countLines("a\nb"));
    try std.testing.expectEqual(@as(usize, 3), countLines("a\r\nb\r\nc\r\n"));
}

test "parseArgs parses default, --update, and --rename flags and rejects invalid usage" {
    const allocator = std.testing.allocator;

    const check_opts = try parseArgs(allocator, &.{"file-size-ratchet"});
    defer check_opts.deinit(allocator);
    try std.testing.expect(!check_opts.update_mode);
    try std.testing.expectEqual(@as(usize, 0), check_opts.renames.len);

    const rename_opts = try parseArgs(allocator, &.{
        "file-size-ratchet",
        "--update",
        "--rename",
        "src/old.zig",
        "src/new.zig",
        "--rename",
        "src/a.zig",
        "src/b.zig",
    });
    defer rename_opts.deinit(allocator);
    try std.testing.expect(rename_opts.update_mode);
    try std.testing.expectEqual(@as(usize, 2), rename_opts.renames.len);
    try std.testing.expectEqualStrings("src/old.zig", rename_opts.renames[0].old_path);
    try std.testing.expectEqualStrings("src/new.zig", rename_opts.renames[0].new_path);

    // --rename without --update, truncated --rename, or unknown flags fail.
    try std.testing.expectError(
        error.InvalidArguments,
        parseArgs(allocator, &.{ "file-size-ratchet", "--rename", "src/a.zig", "src/b.zig" }),
    );
    try std.testing.expectError(
        error.InvalidArguments,
        parseArgs(allocator, &.{ "file-size-ratchet", "--update", "--rename", "src/a.zig" }),
    );
    try std.testing.expectError(
        error.InvalidArguments,
        parseArgs(allocator, &.{ "file-size-ratchet", "--bogus" }),
    );
}

test "parseBaseline parses valid TSV and rejects malformed or duplicate entries" {
    const allocator = std.testing.allocator;
    const valid =
        "# comment line\n" ++
        "\n" ++
        "src/compiler/ir/passes.zig\t19595\n" ++
        "src/component/executor.zig\t15361\n";

    const entries = try parseBaseline(allocator, valid);
    defer freeBaseline(allocator, entries);

    try std.testing.expectEqual(@as(usize, 2), entries.len);
    try std.testing.expectEqualStrings("src/compiler/ir/passes.zig", entries[0].path);
    try std.testing.expectEqual(@as(usize, 19595), entries[0].max_lines);
    try std.testing.expectEqualStrings("src/component/executor.zig", entries[1].path);
    try std.testing.expectEqual(@as(usize, 15361), entries[1].max_lines);

    try std.testing.expectError(error.InvalidFormat, parseBaseline(allocator, "src/foo.zig 2500\n"));
    try std.testing.expectError(error.InvalidFormat, parseBaseline(allocator, "src/foo.zig\t2500\textra\n"));
    try std.testing.expectError(error.InvalidLineCount, parseBaseline(allocator, "src/foo.zig\tabc\n"));
    try std.testing.expectError(error.InvalidLineCount, parseBaseline(allocator, "src/foo.zig\t0\n"));
    try std.testing.expectError(
        error.DuplicatePath,
        parseBaseline(allocator, "src/foo.zig\t2500\nsrc/foo.zig\t2400\n"),
    );
}

test "evaluate enforces 2000-line ceiling, hard-fails shrinkage, growth, missing, and 0 files" {
    const allocator = std.testing.allocator;

    // 0 scanned files fails closed.
    var empty_report = try evaluate(allocator, &.{}, &.{});
    defer empty_report.deinit(allocator);
    try std.testing.expect(!empty_report.isOk());
    try std.testing.expectEqual(ViolationKind.no_source_files, empty_report.violations.items[0].kind);

    const baseline = [_]BaselineEntry{
        .{ .path = "src/big_unchanged.zig", .max_lines = 5000 },
        .{ .path = "src/big_shrunk.zig", .max_lines = 4000 },
        .{ .path = "src/big_under.zig", .max_lines = 2500 },
        .{ .path = "src/big_grew.zig", .max_lines = 3000 },
        .{ .path = "src/deleted.zig", .max_lines = 2200 },
    };
    const files = [_]FileMeasurement{
        .{ .path = "src/new_exact_limit.zig", .lines = 2000 },
        .{ .path = "src/new_over_limit.zig", .lines = 2001 },
        .{ .path = "src/big_unchanged.zig", .lines = 5000 },
        .{ .path = "src/big_shrunk.zig", .lines = 3500 },
        .{ .path = "src/big_under.zig", .lines = 1900 },
        .{ .path = "src/big_grew.zig", .lines = 3001 },
    };

    var report = try evaluate(allocator, &files, &baseline);
    defer report.deinit(allocator);

    // All 5 non-matching conditions MUST fail hard (including shrunk & under-limit!).
    try std.testing.expect(!report.isOk());
    try std.testing.expectEqual(@as(usize, 5), report.violations.items.len);
    try std.testing.expectEqual(ViolationKind.new_file_over_limit, report.violations.items[0].kind);
    try std.testing.expectEqualStrings("src/new_over_limit.zig", report.violations.items[0].path);
    try std.testing.expectEqual(ViolationKind.baselined_file_shrunk, report.violations.items[1].kind);
    try std.testing.expectEqualStrings("src/big_shrunk.zig", report.violations.items[1].path);
    try std.testing.expectEqual(ViolationKind.baselined_file_under_limit, report.violations.items[2].kind);
    try std.testing.expectEqualStrings("src/big_under.zig", report.violations.items[2].path);
    try std.testing.expectEqual(ViolationKind.baselined_file_grew, report.violations.items[3].kind);
    try std.testing.expectEqualStrings("src/big_grew.zig", report.violations.items[3].path);
    try std.testing.expectEqual(ViolationKind.missing_baselined_file, report.violations.items[4].kind);
    try std.testing.expectEqualStrings("src/deleted.zig", report.violations.items[4].path);

    // Exact match passes with zero violations.
    const exact_base = [_]BaselineEntry{.{ .path = "src/big_unchanged.zig", .max_lines = 5000 }};
    const exact_files = [_]FileMeasurement{
        .{ .path = "src/new_exact_limit.zig", .lines = 2000 },
        .{ .path = "src/big_unchanged.zig", .lines = 5000 },
    };
    var ok_report = try evaluate(allocator, &exact_files, &exact_base);
    defer ok_report.deinit(allocator);
    try std.testing.expect(ok_report.isOk());
}

test "evaluate flags unnecessary baseline entry at or below 2000 lines" {
    const allocator = std.testing.allocator;
    const baseline = [_]BaselineEntry{
        .{ .path = "src/small.zig", .max_lines = 2000 },
    };
    const files = [_]FileMeasurement{
        .{ .path = "src/small.zig", .lines = 1800 },
    };

    var report = try evaluate(allocator, &files, &baseline);
    defer report.deinit(allocator);

    try std.testing.expect(!report.isOk());
    try std.testing.expectEqual(ViolationKind.baseline_below_limit, report.violations.items[0].kind);
}

test "computeUpdatedBaseline ratchets downward only and supports --rename transfers" {
    const allocator = std.testing.allocator;
    const existing = [_]BaselineEntry{
        .{ .path = "src/a.zig", .max_lines = 5000 },
        .{ .path = "src/b.zig", .max_lines = 3000 },
        .{ .path = "src/removed.zig", .max_lines = 2500 },
    };

    // Valid downward ratchet with rename: a.zig moved to src/cli/a.zig and shrank,
    // b.zig dropped <= 2000, removed.zig deleted.
    const renamed_files = [_]FileMeasurement{
        .{ .path = "src/cli/a.zig", .lines = 4200 },
        .{ .path = "src/b.zig", .lines = 1950 },
        .{ .path = "src/c.zig", .lines = 1200 },
    };
    const renames = [_]RenameMapping{
        .{ .old_path = "src/a.zig", .new_path = "src/cli/a.zig" },
    };
    var ok_update = try computeUpdatedBaseline(allocator, &renamed_files, &existing, &renames);
    defer ok_update.deinit(allocator);

    try std.testing.expect(ok_update.isOk());
    try std.testing.expectEqual(@as(usize, 1), ok_update.entries.items.len);
    try std.testing.expectEqualStrings("src/cli/a.zig", ok_update.entries.items[0].path);
    try std.testing.expectEqual(@as(usize, 4200), ok_update.entries.items[0].max_lines);

    // Rename that also grows past old cap MUST be rejected.
    const grown_rename_files = [_]FileMeasurement{
        .{ .path = "src/cli/a.zig", .lines = 5050 },
    };
    var grown_rename = try computeUpdatedBaseline(allocator, &grown_rename_files, &existing, &renames);
    defer grown_rename.deinit(allocator);
    try std.testing.expect(!grown_rename.isOk());
    try std.testing.expectEqual(ViolationKind.baselined_file_grew, grown_rename.violations.items[0].kind);

    // Invalid renames: unbaselined source, source still present, missing destination.
    const bad_rename_files = [_]FileMeasurement{
        .{ .path = "src/a.zig", .lines = 4900 },
        .{ .path = "src/cli/a.zig", .lines = 1500 },
    };
    const bad_renames = [_]RenameMapping{
        .{ .old_path = "src/a.zig", .new_path = "src/cli/a.zig" },
        .{ .old_path = "src/not_baselined.zig", .new_path = "src/missing.zig" },
    };
    var bad_rename_res = try computeUpdatedBaseline(allocator, &bad_rename_files, &existing, &bad_renames);
    defer bad_rename_res.deinit(allocator);
    try std.testing.expect(!bad_rename_res.isOk());
    try std.testing.expectEqual(@as(usize, 2), bad_rename_res.violations.items.len);
    try std.testing.expectEqual(ViolationKind.invalid_rename, bad_rename_res.violations.items[0].kind);
    try std.testing.expectEqual(ViolationKind.invalid_rename, bad_rename_res.violations.items[1].kind);

    // Invalid upward ratchet without rename: a grew and new file d exceeds 2000 lines.
    const grown_files = [_]FileMeasurement{
        .{ .path = "src/a.zig", .lines = 5100 },
        .{ .path = "src/d.zig", .lines = 2400 },
    };
    var bad_update = try computeUpdatedBaseline(allocator, &grown_files, &existing, &.{});
    defer bad_update.deinit(allocator);
    try std.testing.expect(!bad_update.isOk());
    try std.testing.expectEqual(@as(usize, 2), bad_update.violations.items.len);
    try std.testing.expectEqual(ViolationKind.baselined_file_grew, bad_update.violations.items[0].kind);
    try std.testing.expectEqual(ViolationKind.new_file_over_limit, bad_update.violations.items[1].kind);

    // 0 scanned files fails closed in --update too.
    var empty_update = try computeUpdatedBaseline(allocator, &.{}, &existing, &.{});
    defer empty_update.deinit(allocator);
    try std.testing.expect(!empty_update.isOk());
    try std.testing.expectEqual(ViolationKind.no_source_files, empty_update.violations.items[0].kind);
}

test "formatBaseline sorts lexicographically and round-trips through parseBaseline" {
    const allocator = std.testing.allocator;
    const unsorted = [_]BaselineEntry{
        .{ .path = "src/z.zig", .max_lines = 2100 },
        .{ .path = "src/a.zig", .max_lines = 9999 },
        .{ .path = "src/m.zig", .max_lines = 3333 },
    };

    const formatted = try formatBaseline(allocator, &unsorted);
    defer allocator.free(formatted);

    const parsed = try parseBaseline(allocator, formatted);
    defer freeBaseline(allocator, parsed);

    try std.testing.expectEqual(@as(usize, 3), parsed.len);
    try std.testing.expectEqualStrings("src/a.zig", parsed[0].path);
    try std.testing.expectEqual(@as(usize, 9999), parsed[0].max_lines);
    try std.testing.expectEqualStrings("src/m.zig", parsed[1].path);
    try std.testing.expectEqual(@as(usize, 3333), parsed[1].max_lines);
    try std.testing.expectEqualStrings("src/z.zig", parsed[2].path);
    try std.testing.expectEqual(@as(usize, 2100), parsed[2].max_lines);
}
