//! Parser and Markdown comparison report generator for `zig build bench`
//! (`src/compiler/bench_codegen.zig`) used by `.github/workflows/bench.yml`.
//!
//! Tracks each table's column schema from its normalized header and separator
//! row so 2-column x86-64 rows (`name`, `ticks`, `bytes`) and 4-column AArch64
//! scheduler rows (`name`, `sched off`, `sched on`, `off bytes`, `on bytes`)
//! are parsed without swallowing timing values into benchmark names.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const max_input_bytes: usize = 4 * 1024 * 1024;
pub const max_raw_output_bytes: usize = 16 * 1024;
pub const max_diagnostics_per_side: usize = 20;
pub const max_diagnostic_detail_bytes: usize = 200;
const spec_tail_bytes: usize = 64 * 1024;

pub const BenchEntry = struct {
    ticks: u64,
    bytes: u64,
    line_number: usize,
};

pub const DiagnosticKind = enum {
    unknown_schema,
    malformed_header,
    malformed_row,
    integer_overflow,
    duplicate_key,
    empty_table,
    input_truncated,

    pub fn label(self: DiagnosticKind) []const u8 {
        return switch (self) {
            .unknown_schema => "unknown table schema",
            .malformed_header => "malformed table header/separator",
            .malformed_row => "malformed benchmark row",
            .integer_overflow => "integer overflow in benchmark row",
            .duplicate_key => "duplicate benchmark name",
            .empty_table => "table contained no benchmark rows",
            .input_truncated => "benchmark output exceeded maximum read size",
        };
    }
};

pub const ParseDiagnostic = struct {
    kind: DiagnosticKind,
    line_number: usize,
    detail: []const u8,
};

pub const ParseResult = struct {
    entries: std.StringArrayHashMapUnmanaged(BenchEntry) = .empty,
    owned_keys: std.ArrayListUnmanaged([]u8) = .empty,
    diagnostics: std.ArrayListUnmanaged(ParseDiagnostic) = .empty,
    owned_details: std.ArrayListUnmanaged([]u8) = .empty,
    tables_seen: usize = 0,

    pub fn deinit(self: *ParseResult, allocator: Allocator) void {
        self.entries.deinit(allocator);
        for (self.owned_keys.items) |key| allocator.free(key);
        self.owned_keys.deinit(allocator);
        self.diagnostics.deinit(allocator);
        for (self.owned_details.items) |detail| allocator.free(detail);
        self.owned_details.deinit(allocator);
    }

    /// Takes ownership of `owned_detail` and transfers it atomically into
    /// `owned_details` and `diagnostics` so OOM cannot double-free or leak.
    fn appendOwnedDiagnostic(
        self: *ParseResult,
        allocator: Allocator,
        kind: DiagnosticKind,
        line_number: usize,
        owned_detail: []u8,
    ) !void {
        errdefer allocator.free(owned_detail);
        try self.owned_details.ensureUnusedCapacity(allocator, 1);
        try self.diagnostics.ensureUnusedCapacity(allocator, 1);
        self.owned_details.appendAssumeCapacity(owned_detail);
        self.diagnostics.appendAssumeCapacity(.{
            .kind = kind,
            .line_number = line_number,
            .detail = owned_detail,
        });
    }

    fn addDiagnostic(
        self: *ParseResult,
        allocator: Allocator,
        kind: DiagnosticKind,
        line_number: usize,
        detail: []const u8,
    ) !void {
        const owned = try allocator.dupe(u8, detail);
        try self.appendOwnedDiagnostic(allocator, kind, line_number, owned);
    }

    /// Inserts `key -> entry`. Always takes ownership of `owned_key` (if
    /// non-null), even on error or duplicate key, so callers never leak.
    fn putEntry(
        self: *ParseResult,
        allocator: Allocator,
        key: []const u8,
        owned_key: ?[]u8,
        entry: BenchEntry,
    ) !void {
        var owns_key = owned_key != null;
        errdefer if (owns_key) allocator.free(owned_key.?);

        if (owns_key) {
            try self.owned_keys.ensureUnusedCapacity(allocator, 1);
        }

        const gop = try self.entries.getOrPut(allocator, key);
        if (gop.found_existing) {
            // Format using the existing live map key before freeing `owned_key`,
            // because `key` aliases `owned_key` for synthesized scheduler keys.
            const existing_key = gop.key_ptr.*;
            const first_line = gop.value_ptr.line_number;
            if (owns_key) {
                owns_key = false;
                allocator.free(owned_key.?);
            }
            const msg = try std.fmt.allocPrint(
                allocator,
                "'{s}' (first seen on line {d}, repeated on line {d})",
                .{ existing_key, first_line, entry.line_number },
            );
            try self.appendOwnedDiagnostic(allocator, .duplicate_key, entry.line_number, msg);
            return;
        }
        if (owns_key) {
            owns_key = false;
            self.owned_keys.appendAssumeCapacity(owned_key.?);
        }
        gop.value_ptr.* = entry;
    }
};

const TableKind = enum {
    codegen_2col,
    aarch64_sched_4col,
    unknown,
};

const ActiveTable = struct {
    kind: TableKind,
    col_widths: [5]usize,
    group_count: usize,
    header_line: usize,
    rows: usize = 0,
};

const PendingHeader = struct {
    kind: TableKind,
    line_number: usize,
    raw: []const u8,
};

fn isHorizontalSpace(c: u8) bool {
    return c == ' ' or c == '\t';
}

fn trimHorizontal(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t");
}

fn trimHorizontalRight(s: []const u8) []const u8 {
    return std.mem.trimEnd(u8, s, " \t");
}

fn isBannerRule(line: []const u8) bool {
    if (!std.mem.startsWith(u8, line, "  ")) return false;
    const rest = trimHorizontalRight(line[2..]);
    if (rest.len < 3) return false;
    for (rest) |c| {
        if (c != '=') return false;
    }
    return true;
}

const SeparatorInfo = struct {
    group_count: usize,
    col_widths: [5]usize = .{ 0, 0, 0, 0, 0 },
};

/// Recognizes a table separator line such as
/// `  ---------------------------------- ------------ ----------`
/// where every whitespace-separated token after two leading spaces is a run
/// of at least 3 ASCII '-' characters.
fn parseSeparator(line: []const u8) ?SeparatorInfo {
    if (!std.mem.startsWith(u8, line, "  ")) return null;
    if (line.len <= 2 or line[2] != '-') return null;
    const rest = trimHorizontalRight(line[2..]);
    var it = std.mem.tokenizeAny(u8, rest, " \t");
    var info: SeparatorInfo = .{ .group_count = 0 };
    while (it.next()) |tok| {
        if (tok.len < 3) return null;
        for (tok) |c| {
            if (c != '-') return null;
        }
        if (info.group_count < info.col_widths.len) {
            info.col_widths[info.group_count] = tok.len;
        }
        info.group_count += 1;
    }
    if (info.group_count == 0) return null;
    return info;
}

/// Classifies an indented `"  operation ..."` table header by its normalized
/// column labels rather than relying on separator dash counts alone.
fn classifyHeader(line: []const u8) ?TableKind {
    if (!std.mem.startsWith(u8, line, "  ")) return null;
    if (line.len <= 2 or isHorizontalSpace(line[2])) return null;
    var tokens: [12][]const u8 = undefined;
    var count: usize = 0;
    var it = std.mem.tokenizeAny(u8, line[2..], " \t");
    while (it.next()) |tok| {
        if (count == 0 and !std.mem.eql(u8, tok, "operation")) return null;
        if (count < tokens.len) {
            tokens[count] = tok;
        }
        count += 1;
    }
    if (count == 0) return null;
    if (count == 4 and
        (std.mem.eql(u8, tokens[1], "cycles/op") or std.mem.eql(u8, tokens[1], "ns/op")) and
        std.mem.eql(u8, tokens[2], "code") and
        std.mem.eql(u8, tokens[3], "bytes"))
    {
        return .codegen_2col;
    }
    if (count == 9 and
        std.mem.eql(u8, tokens[1], "sched") and
        std.mem.eql(u8, tokens[2], "off") and
        std.mem.eql(u8, tokens[3], "sched") and
        std.mem.eql(u8, tokens[4], "on") and
        std.mem.eql(u8, tokens[5], "off") and
        std.mem.eql(u8, tokens[6], "bytes") and
        std.mem.eql(u8, tokens[7], "on") and
        std.mem.eql(u8, tokens[8], "bytes"))
    {
        return .aarch64_sched_4col;
    }
    return .unknown;
}

fn parseStrictDecimalU64(token: []const u8) error{ InvalidDigit, Overflow }!u64 {
    if (token.len == 0) return error.InvalidDigit;
    for (token) |c| {
        if (!std.ascii.isDigit(c)) return error.InvalidDigit;
    }
    return std.fmt.parseUnsigned(u64, token, 10) catch |err| switch (err) {
        error.Overflow => error.Overflow,
        error.InvalidCharacter => error.InvalidDigit,
    };
}

fn ParsedRow(comptime num_cols: usize) type {
    return struct {
        name: []const u8,
        cols: [num_cols]u64,
    };
}

const RowParseError = error{
    MalformedRow,
    IntegerOverflow,
};

/// Parses a right-aligned table row emitted by `bench_codegen.zig`
/// (`"  {s:<W0} {d:>W1} {d:>W2}..."`) and verifies exact column alignment
/// against the separator widths `col_widths[0 .. 1 + num_cols]`.
fn parseTableRow(comptime num_cols: usize, line: []const u8, col_widths: *const [5]usize) RowParseError!ParsedRow(num_cols) {
    if (!std.mem.startsWith(u8, line, "  ") or line.len <= 2 or isHorizontalSpace(line[2])) {
        return error.MalformedRow;
    }

    var pos = line.len;
    while (pos > 2 and isHorizontalSpace(line[pos - 1])) : (pos -= 1) {}

    var cols: [num_cols]u64 = undefined;
    var tok_lens: [num_cols]usize = undefined;
    var gaps: [num_cols]usize = undefined;

    var col_rev: usize = 0;
    while (col_rev < num_cols) : (col_rev += 1) {
        const col_idx = num_cols - 1 - col_rev;
        const tok_end = pos;
        while (pos > 2 and !isHorizontalSpace(line[pos - 1])) : (pos -= 1) {}
        const tok_start = pos;
        if (tok_start == tok_end) return error.MalformedRow;

        const value = parseStrictDecimalU64(line[tok_start..tok_end]) catch |err| switch (err) {
            error.Overflow => return error.IntegerOverflow,
            error.InvalidDigit => return error.MalformedRow,
        };
        cols[col_idx] = value;
        tok_lens[col_idx] = tok_end - tok_start;

        // Require ASCII spaces (never tabs) between columns.
        const space_end = pos;
        while (pos > 2 and line[pos - 1] == ' ') : (pos -= 1) {}
        const gap = space_end - pos;
        if (gap == 0) return error.MalformedRow;
        gaps[col_idx] = gap;
    }

    const name = line[2..pos];
    if (name.len == 0) return error.MalformedRow;
    // Reject multi-space gaps or tabs inside the name, which indicate an extra
    // numeric column was absorbed into the name prefix.
    if (std.mem.indexOf(u8, name, "  ") != null or std.mem.indexOfScalar(u8, name, '\t') != null) {
        return error.MalformedRow;
    }

    // Verify exact `{s:<W0} {d:>W1} {d:>W2}...` alignment derived from the
    // separator row. This accepts normal and over-width names alike while
    // rejecting missing-column rows whose name ends in digits (including
    // over-width names like `abcdefghijklmnopqrstuvwxyz12345678 8      1070316`).
    const name_pad = if (col_widths[0] > name.len) col_widths[0] - name.len else 0;
    const col0_pad = if (col_widths[1] > tok_lens[0]) col_widths[1] - tok_lens[0] else 0;
    if (gaps[0] != name_pad + 1 + col0_pad) return error.MalformedRow;

    for (1..num_cols) |i| {
        const w = col_widths[1 + i];
        const pad = if (w > tok_lens[i]) w - tok_lens[i] else 0;
        if (gaps[i] != 1 + pad) return error.MalformedRow;
    }

    return .{ .name = name, .cols = cols };
}

fn finishActiveTable(
    result: *ParseResult,
    allocator: Allocator,
    active: *?ActiveTable,
    last_table: *?ActiveTable,
) !void {
    if (active.*) |tbl| {
        if (tbl.kind != .unknown and tbl.rows == 0) {
            const msg = try std.fmt.allocPrint(allocator, "table starting at line {d} had 0 data rows", .{tbl.header_line});
            try result.appendOwnedDiagnostic(allocator, .empty_table, tbl.header_line, msg);
        }
        if (tbl.kind != .unknown) {
            last_table.* = tbl;
        }
        active.* = null;
    }
}

const default_2col_widths: [5]usize = .{ 34, 12, 10, 0, 0 };
const default_4col_widths: [5]usize = .{ 34, 12, 12, 10, 10 };

fn matchesRow2(line: []const u8, widths: *const [5]usize) bool {
    return if (parseTableRow(2, line, widths)) |_| true else |err| err == error.IntegerOverflow;
}

fn matchesRow4(line: []const u8, widths: *const [5]usize) bool {
    return if (parseTableRow(4, line, widths)) |_| true else |err| err == error.IntegerOverflow;
}

/// Checks whether a line outside any active table looks like an orphaned 2-col
/// or 4-col benchmark row (e.g. a missing/dropped header or a blank line
/// splitting a table) against both the previous table's widths and the
/// standard 2-column/4-column schemas.
fn looksLikeOrphanedRow(line: []const u8, last_table: ?ActiveTable) bool {
    if (last_table) |prev| {
        switch (prev.kind) {
            .codegen_2col => if (matchesRow2(line, &prev.col_widths)) return true,
            .aarch64_sched_4col => if (matchesRow4(line, &prev.col_widths)) return true,
            .unknown => {},
        }
    }
    return matchesRow2(line, &default_2col_widths) or matchesRow4(line, &default_4col_widths);
}

fn parseActiveRow(
    result: *ParseResult,
    allocator: Allocator,
    tbl: *ActiveTable,
    line: []const u8,
    line_number: usize,
) !void {
    switch (tbl.kind) {
        .unknown => return,
        .codegen_2col => {
            const row = parseTableRow(2, line, &tbl.col_widths) catch |err| {
                const kind: DiagnosticKind = switch (err) {
                    error.IntegerOverflow => .integer_overflow,
                    error.MalformedRow => .malformed_row,
                };
                try result.addDiagnostic(allocator, kind, line_number, trimHorizontal(line));
                return;
            };
            tbl.rows += 1;
            try result.putEntry(allocator, row.name, null, .{
                .ticks = row.cols[0],
                .bytes = row.cols[1],
                .line_number = line_number,
            });
        },
        .aarch64_sched_4col => {
            const row = parseTableRow(4, line, &tbl.col_widths) catch |err| {
                const kind: DiagnosticKind = switch (err) {
                    error.IntegerOverflow => .integer_overflow,
                    error.MalformedRow => .malformed_row,
                };
                try result.addDiagnostic(allocator, kind, line_number, trimHorizontal(line));
                return;
            };
            tbl.rows += 1;
            const off_key = try std.fmt.allocPrint(allocator, "aarch64 sched: {s} (sched off)", .{row.name});
            try result.putEntry(allocator, off_key, off_key, .{
                .ticks = row.cols[0],
                .bytes = row.cols[2],
                .line_number = line_number,
            });
            const on_key = try std.fmt.allocPrint(allocator, "aarch64 sched: {s} (sched on)", .{row.name});
            try result.putEntry(allocator, on_key, on_key, .{
                .ticks = row.cols[1],
                .bytes = row.cols[3],
                .line_number = line_number,
            });
        },
    }
}

/// Parses `zig build bench` text into ordered benchmark entries plus structured
/// parse diagnostics. Borrowed entry names reference slices inside `text`;
/// synthesized AArch64 scheduler keys are owned by `ParseResult`.
pub fn parseBench(allocator: Allocator, text: []const u8) !ParseResult {
    var result: ParseResult = .{};
    errdefer result.deinit(allocator);

    var active: ?ActiveTable = null;
    var last_table: ?ActiveTable = null;
    var pending: ?PendingHeader = null;

    var lines = std.mem.splitScalar(u8, text, '\n');
    var line_number: usize = 0;
    while (lines.next()) |raw_line| {
        line_number += 1;
        const line = std.mem.trimEnd(u8, raw_line, "\r");

        // Blank lines and banner rules terminate any active table.
        if (trimHorizontal(line).len == 0 or isBannerRule(line)) {
            if (pending) |hdr| {
                if (hdr.kind != .unknown) {
                    try result.addDiagnostic(allocator, .malformed_header, hdr.line_number, hdr.raw);
                }
                pending = null;
            }
            try finishActiveTable(&result, allocator, &active, &last_table);
            continue;
        }

        // Check if this line is a column separator.
        if (parseSeparator(line)) |sep| {
            if (pending) |hdr| {
                pending = null;
                const expected_groups: ?usize = switch (hdr.kind) {
                    .codegen_2col => 3,
                    .aarch64_sched_4col => 5,
                    .unknown => null,
                };
                if (expected_groups) |want| {
                    if (sep.group_count == want) {
                        result.tables_seen += 1;
                        active = .{
                            .kind = hdr.kind,
                            .col_widths = sep.col_widths,
                            .group_count = sep.group_count,
                            .header_line = hdr.line_number,
                        };
                    } else {
                        const msg = try std.fmt.allocPrint(
                            allocator,
                            "expected {d} separator groups for header on line {d}, found {d}",
                            .{ want, hdr.line_number, sep.group_count },
                        );
                        try result.appendOwnedDiagnostic(allocator, .malformed_header, line_number, msg);
                        active = .{
                            .kind = .unknown,
                            .col_widths = sep.col_widths,
                            .group_count = sep.group_count,
                            .header_line = hdr.line_number,
                        };
                    }
                } else {
                    active = .{
                        .kind = .unknown,
                        .col_widths = sep.col_widths,
                        .group_count = sep.group_count,
                        .header_line = hdr.line_number,
                    };
                }
            } else if (sep.group_count >= 2) {
                // Multi-column separator without a recognized header (for example
                // if the header label was renamed away from `operation`).
                try finishActiveTable(&result, allocator, &active, &last_table);
                try result.addDiagnostic(allocator, .unknown_schema, line_number, trimHorizontal(line));
                active = .{
                    .kind = .unknown,
                    .col_widths = sep.col_widths,
                    .group_count = sep.group_count,
                    .header_line = line_number,
                };
            } else {
                // Single-group underline (e.g. historical section title underline).
                try finishActiveTable(&result, allocator, &active, &last_table);
            }
            continue;
        }

        // Non-separator line while waiting for a separator means the header was interrupted.
        if (pending) |hdr| {
            if (hdr.kind != .unknown) {
                try result.addDiagnostic(allocator, .malformed_header, hdr.line_number, hdr.raw);
            }
            pending = null;
        }

        // Check if this line starts a new table header. Inside an active known
        // table, first allow a valid benchmark row whose name starts with
        // `operation` (e.g. `operation count`) before treating an unrecognized
        // `operation ...` line as an unknown header.
        if (classifyHeader(line)) |header_kind| {
            if (header_kind == .unknown and active != null and active.?.kind != .unknown) {
                const tbl = &active.?;
                const valid_row = switch (tbl.kind) {
                    .codegen_2col => if (parseTableRow(2, line, &tbl.col_widths)) |_| true else |_| false,
                    .aarch64_sched_4col => if (parseTableRow(4, line, &tbl.col_widths)) |_| true else |_| false,
                    .unknown => false,
                };
                if (valid_row) {
                    try parseActiveRow(&result, allocator, tbl, line, line_number);
                    continue;
                }
            }
            try finishActiveTable(&result, allocator, &active, &last_table);
            if (header_kind == .unknown) {
                try result.addDiagnostic(allocator, .unknown_schema, line_number, trimHorizontal(line));
            }
            pending = .{
                .kind = header_kind,
                .line_number = line_number,
                .raw = trimHorizontal(line),
            };
            continue;
        }

        // Parse as a data row when inside an active table, or diagnose an
        // orphaned row that appears outside an active table (interrupted table
        // or dropped header/separator).
        if (active) |*tbl| {
            try parseActiveRow(&result, allocator, tbl, line, line_number);
        } else if (looksLikeOrphanedRow(line, last_table)) {
            const msg = try std.fmt.allocPrint(
                allocator,
                "benchmark row outside active table (interrupted table or missing header?): {s}",
                .{trimHorizontal(line)},
            );
            try result.appendOwnedDiagnostic(allocator, .malformed_row, line_number, msg);
        }
    }

    if (pending) |hdr| {
        if (hdr.kind != .unknown) {
            try result.addDiagnostic(allocator, .malformed_header, hdr.line_number, hdr.raw);
        }
    }
    try finishActiveTable(&result, allocator, &active, &last_table);

    return result;
}

pub const SpecSummary = struct {
    passed: ?u64 = null,
    failed: ?u64 = null,
    skipped: ?u64 = null,
    total: ?u64 = null,
};

fn parseSummaryField(line: []const u8, label: []const u8) ?u64 {
    if (!std.mem.startsWith(u8, line, label)) return null;
    const rest = line[label.len..];
    if (rest.len == 0 or !isHorizontalSpace(rest[0])) return null;
    return parseStrictDecimalU64(trimHorizontal(rest)) catch null;
}

pub fn parseSpecSummary(text: []const u8) SpecSummary {
    var summary: SpecSummary = .{};
    var saw_header = false;
    var in_summary = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = trimHorizontal(std.mem.trimEnd(u8, raw, "\r"));
        if (std.mem.eql(u8, line, "--- Summary ---")) {
            summary = .{};
            saw_header = true;
            in_summary = true;
            continue;
        }
        if (saw_header and !in_summary) continue;
        if (line.len == 0) {
            if (in_summary) in_summary = false;
            continue;
        }
        var matched_field = false;
        if (parseSummaryField(line, "Files:") != null) {
            matched_field = true;
        } else if (parseSummaryField(line, "Passed:")) |v| {
            summary.passed = v;
            matched_field = true;
        } else if (parseSummaryField(line, "Failed:")) |v| {
            summary.failed = v;
            matched_field = true;
        } else if (parseSummaryField(line, "Skipped:")) |v| {
            summary.skipped = v;
            matched_field = true;
        } else if (parseSummaryField(line, "Total:")) |v| {
            summary.total = v;
            matched_field = true;
        } else if (std.mem.startsWith(u8, line, "Pass rate:")) {
            matched_field = true;
        }
        if (in_summary and !matched_field) {
            in_summary = false;
        }
    }
    return summary;
}

fn formatSpecLine(allocator: Allocator, spec_text: ?[]const u8, spec_outcome: []const u8) ![]u8 {
    if (std.mem.eql(u8, spec_outcome, "skipped")) {
        return allocator.dupe(u8, "ℹ️ Spec-tests (AOT): skipped");
    }
    const summary = if (spec_text) |txt| parseSpecSummary(txt) else SpecSummary{};
    const outcome_known = spec_outcome.len > 0;
    const outcome_ok = !outcome_known or std.mem.eql(u8, spec_outcome, "success");

    if (summary.failed) |failed_count| {
        if (failed_count > 0) {
            if (summary.passed != null and summary.skipped != null) {
                return std.fmt.allocPrint(
                    allocator,
                    "⚠️ Spec-tests (AOT): {d} failed ({d} passed, {d} skipped)",
                    .{ failed_count, summary.passed.?, summary.skipped.? },
                );
            }
            return std.fmt.allocPrint(allocator, "⚠️ Spec-tests (AOT): {d} failed", .{failed_count});
        }
        if (!outcome_ok) {
            return std.fmt.allocPrint(
                allocator,
                "⚠️ Spec-tests (AOT): step {s} despite 0 failed in summary — see job logs",
                .{spec_outcome},
            );
        }
        if (summary.passed) |passed_count| {
            const skipped_count = summary.skipped orelse 0;
            if (passed_count == 0) {
                return std.fmt.allocPrint(
                    allocator,
                    "⚠️ Spec-tests (AOT): 0 passed ({d} skipped, 0 failed)",
                    .{skipped_count},
                );
            }
            if (skipped_count > 0) {
                return std.fmt.allocPrint(
                    allocator,
                    "✅ Spec-tests (AOT): passed ({d} passed, 0 failed, {d} skipped)",
                    .{ passed_count, skipped_count },
                );
            }
            return std.fmt.allocPrint(
                allocator,
                "✅ Spec-tests (AOT): passed ({d} passed, 0 failed)",
                .{passed_count},
            );
        }
        return allocator.dupe(u8, "✅ Spec-tests (AOT): passed (0 failed)");
    }

    if (!outcome_ok) {
        return std.fmt.allocPrint(
            allocator,
            "⚠️ Spec-tests (AOT): step {s} (summary unavailable)",
            .{spec_outcome},
        );
    }
    return allocator.dupe(u8, "ℹ️ Spec-tests (AOT): summary unavailable");
}

fn shortSha(sha: []const u8) []const u8 {
    if (sha.len == 0) return "unknown";
    return sha[0..@min(12, sha.len)];
}

fn outcomeLabel(outcome: []const u8) []const u8 {
    if (outcome.len == 0) return "did not run";
    if (std.mem.eql(u8, outcome, "failure")) return "failed";
    return outcome;
}

fn longestBacktickRun(text: []const u8) usize {
    var max_run: usize = 0;
    var cur: usize = 0;
    for (text) |c| {
        if (c == '`') {
            cur += 1;
            if (cur > max_run) max_run = cur;
        } else {
            cur = 0;
        }
    }
    return max_run;
}

/// Truncates `text` to at most `max_bytes` bytes without splitting a UTF-8
/// codepoint. Returns the valid UTF-8 prefix and whether truncation occurred.
pub fn truncateUtf8(text: []const u8, max_bytes: usize) struct { slice: []const u8, truncated: bool } {
    if (text.len <= max_bytes) return .{ .slice = text, .truncated = false };
    var cut = max_bytes;
    while (cut > 0 and (text[cut] & 0xC0) == 0x80) : (cut -= 1) {}
    return .{ .slice = text[0..cut], .truncated = true };
}

fn appendInlineCode(
    buf: *std.ArrayListUnmanaged(u8),
    allocator: Allocator,
    raw: []const u8,
    escape_pipes: bool,
) !void {
    var sanitized: std.ArrayListUnmanaged(u8) = .empty;
    defer sanitized.deinit(allocator);
    for (raw) |c| {
        switch (c) {
            '|' => if (escape_pipes) {
                try sanitized.appendSlice(allocator, "\\|");
            } else {
                try sanitized.append(allocator, '|');
            },
            '\r', '\n' => try sanitized.append(allocator, ' '),
            else => try sanitized.append(allocator, c),
        }
    }
    const text = sanitized.items;
    const fence_len = longestBacktickRun(text) + 1;
    const needs_pad = text.len > 0 and (text[0] == '`' or text[text.len - 1] == '`');
    for (0..fence_len) |_| try buf.append(allocator, '`');
    if (needs_pad) try buf.append(allocator, ' ');
    try buf.appendSlice(allocator, text);
    if (needs_pad) try buf.append(allocator, ' ');
    for (0..fence_len) |_| try buf.append(allocator, '`');
}

pub const ReportInput = struct {
    base_sha: []const u8 = "",
    target_sha: []const u8 = "",
    base_outcome: []const u8 = "success",
    target_outcome: []const u8 = "success",
    base_text: ?[]const u8 = null,
    target_text: ?[]const u8 = null,
    base_truncated: bool = false,
    target_truncated: bool = false,
    spec_text: ?[]const u8 = null,
    spec_outcome: []const u8 = "",
};

pub const RenderedReport = struct {
    markdown: []u8,
    has_parse_error: bool,
};

fn appendSideDiagnostics(
    buf: *std.ArrayListUnmanaged(u8),
    allocator: Allocator,
    side_label: []const u8,
    parsed: *const ParseResult,
) !void {
    if (parsed.diagnostics.items.len == 0 and parsed.entries.count() == 0) {
        try buf.print(allocator, "- **{s}**: no codegen benchmark rows were parsed (check output format).\n", .{side_label});
        return;
    }
    const shown = @min(parsed.diagnostics.items.len, max_diagnostics_per_side);
    for (parsed.diagnostics.items[0..shown]) |diag| {
        const trunc = truncateUtf8(diag.detail, max_diagnostic_detail_bytes);
        if (diag.line_number > 0) {
            try buf.print(allocator, "- **{s}** (line {d}): {s}: ", .{
                side_label,
                diag.line_number,
                diag.kind.label(),
            });
        } else {
            try buf.print(allocator, "- **{s}**: {s}: ", .{
                side_label,
                diag.kind.label(),
            });
        }
        if (trunc.truncated) {
            const bounded = try std.fmt.allocPrint(allocator, "{s}...", .{trunc.slice});
            defer allocator.free(bounded);
            try appendInlineCode(buf, allocator, bounded, false);
        } else {
            try appendInlineCode(buf, allocator, trunc.slice, false);
        }
        try buf.append(allocator, '\n');
    }
    if (parsed.diagnostics.items.len > max_diagnostics_per_side) {
        const omitted = parsed.diagnostics.items.len - max_diagnostics_per_side;
        try buf.print(
            allocator,
            "- **{s}**: ... and {d} more diagnostic(s) (see workflow artifacts).\n",
            .{ side_label, omitted },
        );
    }
}

pub fn renderReport(allocator: Allocator, input: ReportInput) !RenderedReport {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);

    const base_sha = shortSha(input.base_sha);
    const target_sha = shortSha(input.target_sha);
    try out.print(allocator, "## ⚡ Benchmark comparison (`{s}` → `{s}`)\n\n", .{ base_sha, target_sha });

    const base_ok = std.mem.eql(u8, input.base_outcome, "success");
    const target_ok = std.mem.eql(u8, input.target_outcome, "success");
    var has_parse_error = false;

    if (!base_ok or !target_ok) {
        try out.appendSlice(allocator, "❌ Codegen micro-benchmark did not succeed for ");
        if (!base_ok and !target_ok) {
            try out.print(
                allocator,
                "baseline (`{s}`, {s}) and target (`{s}`, {s})",
                .{ base_sha, outcomeLabel(input.base_outcome), target_sha, outcomeLabel(input.target_outcome) },
            );
        } else if (!base_ok) {
            try out.print(allocator, "baseline (`{s}`, {s})", .{ base_sha, outcomeLabel(input.base_outcome) });
        } else {
            try out.print(allocator, "target (`{s}`, {s})", .{ target_sha, outcomeLabel(input.target_outcome) });
        }
        try out.appendSlice(allocator, " — see job logs.\n");
    } else {
        var base = try parseBench(allocator, input.base_text orelse "");
        defer base.deinit(allocator);
        if (input.base_truncated) {
            try base.addDiagnostic(allocator, .input_truncated, 0, "baseline output exceeded read limit");
        }

        var target = try parseBench(allocator, input.target_text orelse "");
        defer target.deinit(allocator);
        if (input.target_truncated) {
            try target.addDiagnostic(allocator, .input_truncated, 0, "target output exceeded read limit");
        }

        const base_bad = base.diagnostics.items.len > 0 or base.entries.count() == 0;
        const target_bad = target.diagnostics.items.len > 0 or target.entries.count() == 0;

        if (base_bad or target_bad) {
            has_parse_error = true;
            try out.appendSlice(
                allocator,
                "❌ Failed to parse codegen benchmark output cleanly; suppressing comparison table to avoid misleading removed/new rows.\n\n",
            );
            if (base_bad) try appendSideDiagnostics(&out, allocator, "baseline", &base);
            if (target_bad) try appendSideDiagnostics(&out, allocator, "target", &target);
        } else {
            try out.appendSlice(allocator, "| Benchmark | Base (bytes) | Target (bytes) | Δ |\n");
            try out.appendSlice(allocator, "|-----------|:---:|:---:|---|\n");

            // Emit all baseline keys in encounter order, then any target-only keys.
            for (base.entries.keys(), base.entries.values()) |name, b_entry| {
                try out.appendSlice(allocator, "| ");
                try appendInlineCode(&out, allocator, name, true);
                if (target.entries.get(name)) |t_entry| {
                    const diff: i128 = @as(i128, t_entry.bytes) - @as(i128, b_entry.bytes);
                    try out.print(allocator, " | {d} | {d} | ", .{ b_entry.bytes, t_entry.bytes });
                    if (diff < 0) {
                        try out.print(allocator, "✅ **{d}** bytes |\n", .{diff});
                    } else if (diff > 0) {
                        try out.print(allocator, "⚠️ +{d} bytes |\n", .{diff});
                    } else {
                        try out.appendSlice(allocator, "✅ no change |\n");
                    }
                } else {
                    try out.print(allocator, " | {d} | — | *(removed)* |\n", .{b_entry.bytes});
                }
            }
            for (target.entries.keys(), target.entries.values()) |name, t_entry| {
                if (base.entries.contains(name)) continue;
                try out.appendSlice(allocator, "| ");
                try appendInlineCode(&out, allocator, name, true);
                try out.print(allocator, " | — | {d} | 🆕 new |\n", .{t_entry.bytes});
            }
        }
    }

    const spec_line = try formatSpecLine(allocator, input.spec_text, input.spec_outcome);
    defer allocator.free(spec_line);

    try out.print(allocator, "\n{s}\n\n<details><summary>Raw output</summary>\n\n", .{spec_line});

    const raw_source = input.target_text orelse "(not produced)";
    const raw_trimmed = std.mem.trimEnd(u8, raw_source, "\r\n");
    const raw_display = if (raw_trimmed.len == 0) "(not produced)" else raw_trimmed;
    const trunc = truncateUtf8(raw_display, max_raw_output_bytes);
    const fence_len = @max(@as(usize, 3), longestBacktickRun(trunc.slice) + 1);

    for (0..fence_len) |_| try out.append(allocator, '`');
    try out.append(allocator, '\n');
    try out.appendSlice(allocator, trunc.slice);
    if (trunc.truncated or input.target_truncated) {
        try out.appendSlice(allocator, "\n... (truncated)");
    }
    try out.append(allocator, '\n');
    for (0..fence_len) |_| try out.append(allocator, '`');
    try out.appendSlice(allocator, "\n\n</details>\n");

    return .{
        .markdown = try out.toOwnedSlice(allocator),
        .has_parse_error = has_parse_error,
    };
}

const Options = struct {
    base_path: ?[]const u8 = null,
    target_path: ?[]const u8 = null,
    base_sha: []const u8 = "",
    target_sha: []const u8 = "",
    base_outcome: []const u8 = "success",
    target_outcome: []const u8 = "success",
    spec_path: ?[]const u8 = null,
    spec_outcome: []const u8 = "",
    out_path: ?[]const u8 = null,
};

const usage =
    \\Usage: bench-codegen-report [options]
    \\  --base PATH             Path to baseline `zig build bench` output
    \\  --target PATH           Path to target `zig build bench` output
    \\  --base-sha SHA          Baseline commit SHA (hex or empty)
    \\  --target-sha SHA        Target commit SHA (hex or empty)
    \\  --base-outcome STATE    Step outcome for baseline (success|failure|skipped|cancelled)
    \\  --target-outcome STATE  Step outcome for target (success|failure|skipped|cancelled)
    \\  --spec PATH             Optional path to AOT spec-tests output
    \\  --spec-outcome STATE    Step outcome for spec-tests
    \\  --out PATH              Write rendered Markdown report to PATH
    \\  -h, --help              Show this help
    \\
;

fn isKnownFlag(arg: []const u8) bool {
    const eq = std.mem.indexOfScalar(u8, arg, '=');
    const name = if (eq) |idx| arg[0..idx] else arg;
    const known = [_][]const u8{
        "-h",
        "--help",
        "--base",
        "--target",
        "--base-sha",
        "--target-sha",
        "--base-outcome",
        "--target-outcome",
        "--spec",
        "--spec-outcome",
        "--out",
    };
    for (known) |k| {
        if (std.mem.eql(u8, name, k)) return true;
    }
    return false;
}

fn isValidOutcome(val: []const u8) bool {
    return val.len == 0 or
        std.mem.eql(u8, val, "success") or
        std.mem.eql(u8, val, "failure") or
        std.mem.eql(u8, val, "skipped") or
        std.mem.eql(u8, val, "cancelled");
}

fn isValidSha(val: []const u8) bool {
    if (val.len == 0) return true;
    if (val.len < 4 or val.len > 64) return false;
    for (val) |c| {
        if (!std.ascii.isHex(c)) return false;
    }
    return true;
}

fn parseOptions(args: []const []const u8) !Options {
    var opts: Options = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        if (std.mem.eql(u8, raw, "-h") or std.mem.eql(u8, raw, "--help")) {
            return error.HelpRequested;
        }
        const eq = std.mem.indexOfScalar(u8, raw, '=');
        const flag = if (eq) |idx| raw[0..idx] else raw;
        if (!isKnownFlag(flag)) return error.UnknownOption;
        const val = if (eq) |idx| raw[idx + 1 ..] else blk: {
            i += 1;
            if (i >= args.len or isKnownFlag(args[i])) return error.MissingOptionValue;
            break :blk args[i];
        };
        if (std.mem.eql(u8, flag, "--base")) {
            opts.base_path = val;
        } else if (std.mem.eql(u8, flag, "--target")) {
            opts.target_path = val;
        } else if (std.mem.eql(u8, flag, "--base-sha")) {
            if (!isValidSha(val)) return error.InvalidSha;
            opts.base_sha = val;
        } else if (std.mem.eql(u8, flag, "--target-sha")) {
            if (!isValidSha(val)) return error.InvalidSha;
            opts.target_sha = val;
        } else if (std.mem.eql(u8, flag, "--base-outcome")) {
            if (!isValidOutcome(val)) return error.InvalidOutcome;
            opts.base_outcome = val;
        } else if (std.mem.eql(u8, flag, "--target-outcome")) {
            if (!isValidOutcome(val)) return error.InvalidOutcome;
            opts.target_outcome = val;
        } else if (std.mem.eql(u8, flag, "--spec")) {
            opts.spec_path = val;
        } else if (std.mem.eql(u8, flag, "--spec-outcome")) {
            if (!isValidOutcome(val)) return error.InvalidOutcome;
            opts.spec_outcome = val;
        } else if (std.mem.eql(u8, flag, "--out")) {
            if (val.len == 0) return error.MissingOptionValue;
            opts.out_path = val;
        } else {
            return error.UnknownOption;
        }
    }
    return opts;
}

const OptionalFile = struct {
    data: ?[]u8,
    truncated: bool,
};

/// Reads up to `max_bytes` via streaming I/O (safe for regular files, files
/// that change size, and pipes/FIFOs). Always returns an exact-sized slice.
fn readOptionalBounded(allocator: Allocator, io: std.Io, path: ?[]const u8, max_bytes: usize) !OptionalFile {
    const p = path orelse return .{ .data = null, .truncated = false };
    if (p.len == 0) return .{ .data = null, .truncated = false };
    const file = std.Io.Dir.cwd().openFile(io, p, .{}) catch |err| switch (err) {
        error.FileNotFound, error.IsDir => return .{ .data = null, .truncated = false },
        else => return err,
    };
    defer file.close(io);

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    var chunk: [8192]u8 = undefined;
    var truncated = false;

    while (true) {
        var iov = [_][]u8{&chunk};
        const n = file.readStreaming(io, &iov) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) continue;
        const remaining = max_bytes - out.items.len;
        if (n <= remaining) {
            try out.appendSlice(allocator, chunk[0..n]);
        } else {
            try out.appendSlice(allocator, chunk[0..remaining]);
            truncated = true;
            break;
        }
    }
    return .{ .data = try out.toOwnedSlice(allocator), .truncated = truncated };
}

/// Streams a file and retains at most the final `max_bytes` bytes using a
/// bounded ring buffer, working on arbitrarily large files and pipes alike.
fn readOptionalTail(allocator: Allocator, io: std.Io, path: ?[]const u8, max_bytes: usize) !?[]u8 {
    const p = path orelse return null;
    if (p.len == 0 or max_bytes == 0) return null;
    const file = std.Io.Dir.cwd().openFile(io, p, .{}) catch |err| switch (err) {
        error.FileNotFound, error.IsDir => return null,
        else => return err,
    };
    defer file.close(io);

    var ring = try allocator.alloc(u8, max_bytes);
    defer allocator.free(ring);
    var write_pos: usize = 0;
    var filled: usize = 0;
    var chunk: [8192]u8 = undefined;

    while (true) {
        var iov = [_][]u8{&chunk};
        const n = file.readStreaming(io, &iov) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) continue;
        var src = chunk[0..n];
        if (src.len >= max_bytes) {
            const tail = src[src.len - max_bytes ..];
            @memcpy(ring, tail);
            write_pos = 0;
            filled = max_bytes;
            continue;
        }
        const first = @min(src.len, max_bytes - write_pos);
        @memcpy(ring[write_pos .. write_pos + first], src[0..first]);
        const rest = src.len - first;
        if (rest > 0) {
            @memcpy(ring[0..rest], src[first..]);
            write_pos = rest;
        } else {
            write_pos = (write_pos + first) % max_bytes;
        }
        filled = @min(max_bytes, filled + src.len);
    }

    const result = try allocator.alloc(u8, filled);
    if (filled < max_bytes) {
        @memcpy(result, ring[0..filled]);
    } else {
        const tail_len = max_bytes - write_pos;
        @memcpy(result[0..tail_len], ring[write_pos..max_bytes]);
        @memcpy(result[tail_len..], ring[0..write_pos]);
    }
    return result;
}

fn writeFileCreatingParents(io: std.Io, path: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = data });
}

fn execute(allocator: Allocator, io: std.Io, opts: Options) !bool {
    const base_file = try readOptionalBounded(allocator, io, opts.base_path, max_input_bytes);
    defer if (base_file.data) |d| allocator.free(d);
    const target_file = try readOptionalBounded(allocator, io, opts.target_path, max_input_bytes);
    defer if (target_file.data) |d| allocator.free(d);
    const spec_data = try readOptionalTail(allocator, io, opts.spec_path, spec_tail_bytes);
    defer if (spec_data) |d| allocator.free(d);

    const rendered = try renderReport(allocator, .{
        .base_sha = opts.base_sha,
        .target_sha = opts.target_sha,
        .base_outcome = opts.base_outcome,
        .target_outcome = opts.target_outcome,
        .base_text = base_file.data,
        .target_text = target_file.data,
        .base_truncated = base_file.truncated,
        .target_truncated = target_file.truncated,
        .spec_text = spec_data,
        .spec_outcome = opts.spec_outcome,
    });
    defer allocator.free(rendered.markdown);

    if (opts.out_path) |out_path| {
        try writeFileCreatingParents(io, out_path, rendered.markdown);
    } else if (!@import("builtin").is_test) {
        try std.Io.File.stdout().writeStreamingAll(io, rendered.markdown);
    }
    return !rendered.has_parse_error;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    const opts = parseOptions(args[1..]) catch |err| {
        if (err == error.HelpRequested) {
            try std.Io.File.stdout().writeStreamingAll(init.io, usage);
            return;
        }
        std.debug.print("bench-codegen-report: {s}\n{s}", .{ @errorName(err), usage });
        std.process.exit(2);
    };
    const ok = execute(allocator, init.io, opts) catch |err| {
        std.debug.print("bench-codegen-report: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    if (!ok) std.process.exit(1);
}

// ── Tests ───────────────────────────────────────────────────────────────────

const golden_bench_base =
    \\
    \\  x86-64 Codegen Benchmark (10,000 iterations each)
    \\  ===================================================
    \\
    \\  Atomic operations
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  atomic_fence                             682955         28
    \\  atomic_load i32                         1059415         91
    \\  atomic_load i64                         1054124         90
    \\  atomic_store i32                        1002039         99
    \\  atomic_rmw add i32                      1021144        106
    \\  atomic_rmw sub i32                      1006578        108
    \\  atomic_rmw and i32 (CAS)                1406780        121
    \\  atomic_rmw xchg i32                     1002499        104
    \\  atomic_rmw add i8                        985992         84
    \\  atomic_cmpxchg i32                      1380045        115
    \\
    \\  Arithmetic
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  add + sub chain                         1215791         48
    \\  mul + div_u                             1120797         86
    \\  and + or + xor chain                    1226730         56
    \\  shl i32 by const 3                      1261731         38
    \\
    \\  Branches + control flow
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  cmp + br_if diamond                     2494677         58
    \\  br_table (4 targets)                    2861341        130
    \\  select chain (cmov)                     1328482         73
    \\
    \\  Memory
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  load + add + store                      1238907         94
    \\  4× load + sum + store                  1205338        186
    \\  memory.copy fixed 8                     1070316        120
    \\  memory.copy fixed 16                    1071416        136
    \\  memory.copy fixed 32                    1072450        168
    \\  memory.copy fixed 64                    1068748        232
    \\  memory.fill fixed 8                     1073379         95
    \\  memory.fill fixed 16                    1073306         99
    \\  memory.fill fixed 32                    1072065        107
    \\  memory.fill fixed 64                    1070339        123
    \\
    \\  Calls
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  call + ret                              1369140         38
    \\
    \\  Float
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  f64 add + mul                            934963        104
    \\  i32→f64 convert + add                 1007216         88
    \\
    \\  Optimization passes (codegen after default_passes)
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  dead intermediates (DCE)                 985022         32
    \\  mul(x, 8) → shl(x, 3)                  991887         32
    \\  3× load same base (hoisted)            1038510         77
    \\  div_u by const 7 (magic mul)             988815         32
    \\  add base,const → load offset          1056762         96
    \\  base+index*4+16 → lea (#543)          1166636         74
    \\  chained br_if same cond                 2516933         82
    \\  4× load + sum (bounds elide)           1337988        107
    \\  reg pressure (12 live vals)             1023521         32
    \\
    \\  AArch64 scheduler microbenchmarks (cycles/op)
    \\  operation                             sched off     sched on  off bytes   on bytes
    \\  ---------------------------------- ------------ ------------ ---------- ----------
    \\  load/use + independent mul              2827508      2767168        100        100
    \\  independent ALU chains                  2868852      2855264         60         60
    \\  independent mul latency                 2998747      2939874         56         56
    \\  loop-carried-like loads                 2703328      2665468        188        188
    \\  store/load + independent mul            2908911      2701020        136        136
    \\
;

const golden_bench_target_varied_timings =
    \\
    \\  x86-64 Codegen Benchmark (10,000 iterations each)
    \\  ===================================================
    \\
    \\  Atomic operations
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  atomic_fence                             701111         28
    \\  atomic_load i32                         1011111         91
    \\  atomic_load i64                         1022222         90
    \\  atomic_store i32                        1033333         99
    \\  atomic_rmw add i32                      1044444        106
    \\  atomic_rmw sub i32                      1055555        108
    \\  atomic_rmw and i32 (CAS)                1411111        121
    \\  atomic_rmw xchg i32                     1066666        104
    \\  atomic_rmw add i8                        999999         84
    \\  atomic_cmpxchg i32                      1399999        115
    \\
    \\  Arithmetic
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  add + sub chain                         1200001         48
    \\  mul + div_u                             1100002         86
    \\  and + or + xor chain                    1200003         56
    \\  shl i32 by const 3                      1200004         38
    \\
    \\  Branches + control flow
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  cmp + br_if diamond                     2400005         58
    \\  br_table (4 targets)                    2800006        130
    \\  select chain (cmov)                     1300007         73
    \\
    \\  Memory
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  load + add + store                      1200008         94
    \\  4× load + sum + store                  1200009        186
    \\  memory.copy fixed 8                     1000010        120
    \\  memory.copy fixed 16                    1000011        136
    \\  memory.copy fixed 32                    1000012        168
    \\  memory.copy fixed 64                    1000013        232
    \\  memory.fill fixed 8                     1000014         95
    \\  memory.fill fixed 16                    1000015         99
    \\  memory.fill fixed 32                    1000016        107
    \\  memory.fill fixed 64                    1000017        123
    \\
    \\  Calls
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  call + ret                              1300018         38
    \\
    \\  Float
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  f64 add + mul                            900019        104
    \\  i32→f64 convert + add                 1000020         88
    \\
    \\  Optimization passes (codegen after default_passes)
    \\  operation                             cycles/op code bytes
    \\  ---------------------------------- ------------ ----------
    \\  dead intermediates (DCE)                 900021         32
    \\  mul(x, 8) → shl(x, 3)                  900022         32
    \\  3× load same base (hoisted)            1000023         77
    \\  div_u by const 7 (magic mul)             900024         32
    \\  add base,const → load offset          1000025         96
    \\  base+index*4+16 → lea (#543)          1100026         74
    \\  chained br_if same cond                 2500027         82
    \\  4× load + sum (bounds elide)           1300028        107
    \\  reg pressure (12 live vals)             1000029         32
    \\
    \\  AArch64 scheduler microbenchmarks (cycles/op)
    \\  operation                             sched off     sched on  off bytes   on bytes
    \\  ---------------------------------- ------------ ------------ ---------- ----------
    \\  load/use + independent mul               746440       748096        100        100
    \\  independent ALU chains                   741111       742222         60         60
    \\  independent mul latency                  743333       744444         56         56
    \\  loop-carried-like loads                  745555       746666        188        188
    \\  store/load + independent mul             747777       748888        136        136
    \\
;

test "issue 1137 regression: full output with varying timings matches all 49 entries with zero removed or new" {
    const allocator = std.testing.allocator;
    var parsed = try parseBench(allocator, golden_bench_base);
    defer parsed.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 0), parsed.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 8), parsed.tables_seen);
    try std.testing.expectEqual(@as(usize, 49), parsed.entries.count());

    try std.testing.expectEqual(@as(u64, 120), parsed.entries.get("memory.copy fixed 8").?.bytes);
    try std.testing.expectEqual(@as(u64, 74), parsed.entries.get("base+index*4+16 → lea (#543)").?.bytes);
    try std.testing.expectEqual(@as(u64, 2827508), parsed.entries.get("aarch64 sched: load/use + independent mul (sched off)").?.ticks);
    try std.testing.expectEqual(@as(u64, 100), parsed.entries.get("aarch64 sched: load/use + independent mul (sched off)").?.bytes);
    try std.testing.expectEqual(@as(u64, 2767168), parsed.entries.get("aarch64 sched: load/use + independent mul (sched on)").?.ticks);
    try std.testing.expectEqual(@as(u64, 100), parsed.entries.get("aarch64 sched: load/use + independent mul (sched on)").?.bytes);

    const rendered = try renderReport(allocator, .{
        .base_sha = "111111111111aaaa",
        .target_sha = "222222222222bbbb",
        .base_outcome = "success",
        .target_outcome = "success",
        .base_text = golden_bench_base,
        .target_text = golden_bench_target_varied_timings,
        .spec_text = "--- Summary ---\nPassed:  100\nFailed:  0\nSkipped: 0\n",
        .spec_outcome = "success",
    });
    defer allocator.free(rendered.markdown);

    try std.testing.expect(!rendered.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "*(removed)*") == null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "🆕 new") == null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "| `aarch64 sched: load/use + independent mul (sched off)` | 100 | 100 | ✅ no change |") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "| `aarch64 sched: store/load + independent mul (sched on)` | 136 | 136 | ✅ no change |") != null);
    // Code span protects #543 from autolinking in PR comments.
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "| `base+index*4+16 → lea (#543)` | 74 | 74 | ✅ no change |") != null);
    // Full 4.1 KB raw output (including final AArch64 row) is preserved without truncation.
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "... (truncated)") == null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "store/load + independent mul             747777") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "✅ Spec-tests (AOT): passed (100 passed, 0 failed)") != null);
}

test "independent scheduler off/on byte deltas, improvements, regressions, and historical additions" {
    const allocator = std.testing.allocator;
    const base_text =
        \\  Arithmetic
        \\  operation                                 ns/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  add + sub chain                             100         48
        \\  mul + div_u                                 200         86
        \\
        \\  AArch64 scheduler microbenchmarks (ns/op)
        \\  operation                             sched off     sched on  off bytes   on bytes
        \\  ---------------------------------- ------------ ------------ ---------- ----------
        \\  load/use + independent mul                  500          490        100        104
        \\
    ;
    const target_text =
        \\  Arithmetic
        \\  operation                                 ns/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  add + sub chain                             105         44
        \\  mul + div_u                                 205         90
        \\
        \\  AArch64 scheduler microbenchmarks (ns/op)
        \\  operation                             sched off     sched on  off bytes   on bytes
        \\  ---------------------------------- ------------ ------------ ---------- ----------
        \\  load/use + independent mul                  510          480        100         96
        \\  brand new kernel                            300          290         64         60
        \\
    ;

    const rendered = try renderReport(allocator, .{
        .base_sha = "abcdef1234567890",
        .target_sha = "fedcba0987654321",
        .base_text = base_text,
        .target_text = target_text,
    });
    defer allocator.free(rendered.markdown);

    try std.testing.expect(!rendered.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "| `add + sub chain` | 48 | 44 | ✅ **-4** bytes |") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "| `mul + div_u` | 86 | 90 | ⚠️ +4 bytes |") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "| `aarch64 sched: load/use + independent mul (sched off)` | 100 | 100 | ✅ no change |") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "| `aarch64 sched: load/use + independent mul (sched on)` | 104 | 96 | ✅ **-8** bytes |") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "| `aarch64 sched: brand new kernel (sched off)` | — | 64 | 🆕 new |") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "| `aarch64 sched: brand new kernel (sched on)` | — | 60 | 🆕 new |") != null);
}

test "single-char names, operation-prefixed names, over-width 1-space gap, CRLF, historical 28-col width" {
    const allocator = std.testing.allocator;
    const text =
        "warning: some build noise 12 34\r\n" ++
        "  stray indented line                    12345         67\r\n" ++
        "\r\n" ++
        "  DCE benchmark: historical title\r\n" ++
        "  -----------------------------------------------------------------------\r\n" ++
        "\r\n" ++
        "  operation                       cycles/op code bytes\r\n" ++
        "  ---------------------------- ------------ ----------\r\n" ++
        "  x                                     100         12\r\n" ++
        "  operation count                       200         24\r\n" ++
        "  extremely-long-benchmark-name-exceeding-28 123456789012        999\r\n" ++
        "\r\n" ++
        "  AArch64 scheduler microbenchmarks (cycles/op)\r\n" ++
        "  operation                             sched off     sched on  off bytes   on bytes\r\n" ++
        "  ---------------------------------- ------------ ------------ ---------- ----------\r\n" ++
        "  overwidth-aarch64-scheduler-kernel-name 123456789012 123456789013        108        104\r\n";

    var parsed = try parseBench(allocator, text);
    defer parsed.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 0), parsed.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 5), parsed.entries.count());
    try std.testing.expect(parsed.entries.get("stray indented line") == null);
    try std.testing.expectEqual(@as(u64, 12), parsed.entries.get("x").?.bytes);
    try std.testing.expectEqual(@as(u64, 24), parsed.entries.get("operation count").?.bytes);
    try std.testing.expectEqual(@as(u64, 999), parsed.entries.get("extremely-long-benchmark-name-exceeding-28").?.bytes);
    try std.testing.expectEqual(@as(u64, 108), parsed.entries.get("aarch64 sched: overwidth-aarch64-scheduler-kernel-name (sched off)").?.bytes);
    try std.testing.expectEqual(@as(u64, 104), parsed.entries.get("aarch64 sched: overwidth-aarch64-scheduler-kernel-name (sched on)").?.bytes);
}

test "unknown schemas, missing/over-width columns, extra columns, underscores, overflow, and interrupted tables fail closed" {
    const allocator = std.testing.allocator;

    // 1. Unknown 3-column and renamed-header schemas must NOT be accepted or silently dropped.
    const unknown_schema =
        \\  operation                             col1       col2       col3
        \\  ---------------------------------- ------- ---------- ----------
        \\  foo                                     10         20         30
        \\
        \\  benchmark                             cycles/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  bar                                        100         40
        \\
    ;
    var p_unknown = try parseBench(allocator, unknown_schema);
    defer p_unknown.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), p_unknown.entries.count());
    try std.testing.expectEqual(@as(usize, 2), p_unknown.diagnostics.items.len);
    try std.testing.expectEqual(DiagnosticKind.unknown_schema, p_unknown.diagnostics.items[0].kind);
    try std.testing.expectEqual(DiagnosticKind.unknown_schema, p_unknown.diagnostics.items[1].kind);

    // 2. Short and over-width missing-column rows, extra column, underscore, and u64 overflow.
    const bad_rows =
        \\  Memory
        \\  operation                             cycles/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  memory.copy fixed 8 1070316
        \\  abcdefghijklmnopqrstuvwxyz12345678 8      1070316
        \\  overwidth-name-exceeding-34-characters 100 200 300
        \\  extra col                             1000       2000         30
        \\  underscore                                1_000         40
        \\  overflow                  999999999999999999999999999         40
        \\  valid row                                   100         40
        \\
    ;
    var p_bad = try parseBench(allocator, bad_rows);
    defer p_bad.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), p_bad.entries.count());
    try std.testing.expectEqual(@as(usize, 6), p_bad.diagnostics.items.len);
    try std.testing.expectEqual(DiagnosticKind.malformed_row, p_bad.diagnostics.items[0].kind);
    try std.testing.expectEqual(DiagnosticKind.malformed_row, p_bad.diagnostics.items[1].kind);
    try std.testing.expectEqual(DiagnosticKind.malformed_row, p_bad.diagnostics.items[2].kind);
    try std.testing.expectEqual(DiagnosticKind.malformed_row, p_bad.diagnostics.items[3].kind);
    try std.testing.expectEqual(DiagnosticKind.malformed_row, p_bad.diagnostics.items[4].kind);
    try std.testing.expectEqual(DiagnosticKind.integer_overflow, p_bad.diagnostics.items[5].kind);

    // 3. Interrupted header / separator mismatch suppresses comparison rather than emitting false removals.
    const interrupted_hdr =
        \\  Atomic operations
        \\  operation                             cycles/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  atomic_fence                             682955         28
        \\
        \\  AArch64 scheduler microbenchmarks (cycles/op)
        \\  operation                             sched off     sched on  off bytes   on bytes
        \\  interleaved stderr diagnostic
        \\  ---------------------------------- ------------ ------------ ---------- ----------
        \\  load/use + independent mul              2827508      2767168        100        100
        \\
    ;
    const r_hdr = try renderReport(allocator, .{
        .base_sha = "aaaa",
        .target_sha = "bbbb",
        .base_text = golden_bench_base,
        .target_text = interrupted_hdr,
    });
    defer allocator.free(r_hdr.markdown);
    try std.testing.expect(r_hdr.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, r_hdr.markdown, "suppressing comparison table") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_hdr.markdown, "*(removed)*") == null);

    // 4. Blank line splitting an active scheduler table diagnoses orphaned rows instead of false removals.
    const split_table =
        \\  AArch64 scheduler microbenchmarks (cycles/op)
        \\  operation                             sched off     sched on  off bytes   on bytes
        \\  ---------------------------------- ------------ ------------ ---------- ----------
        \\  load/use + independent mul              2827508      2767168        100        100
        \\
        \\  independent ALU chains                  2868852      2855264         60         60
        \\
    ;
    const r_split = try renderReport(allocator, .{
        .base_sha = "aaaa",
        .target_sha = "bbbb",
        .base_text = golden_bench_base,
        .target_text = split_table,
    });
    defer allocator.free(r_split.markdown);
    try std.testing.expect(r_split.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, r_split.markdown, "benchmark row outside active table") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_split.markdown, "*(removed)*") == null);

    // 5. Missing scheduler header/separator after a 2-column table diagnoses orphaned 4-column rows
    // instead of reporting all 10 scheduler entries as removed.
    const missing_sched_hdr =
        \\  Atomic operations
        \\  operation                             cycles/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  atomic_fence                             682955         28
        \\
        \\  AArch64 scheduler microbenchmarks (cycles/op)
        \\  load/use + independent mul              2827508      2767168        100        100
        \\  independent ALU chains                  2868852      2855264         60         60
        \\
    ;
    const r_missing_sched = try renderReport(allocator, .{
        .base_sha = "aaaa",
        .target_sha = "bbbb",
        .base_text = golden_bench_base,
        .target_text = missing_sched_hdr,
    });
    defer allocator.free(r_missing_sched.markdown);
    try std.testing.expect(r_missing_sched.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, r_missing_sched.markdown, "benchmark row outside active table") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_missing_sched.markdown, "*(removed)*") == null);
}

test "duplicate 2-column and 4-column AArch64 scheduler benchmark names report diagnostics safely" {
    const allocator = std.testing.allocator;
    const dup =
        \\  Section A
        \\  operation                             cycles/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  same_name                                  1000         32
        \\
        \\  Section B
        \\  operation                             cycles/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  same_name                                  2000         64
        \\
        \\  AArch64 scheduler microbenchmarks (cycles/op)
        \\  operation                             sched off     sched on  off bytes   on bytes
        \\  ---------------------------------- ------------ ------------ ---------- ----------
        \\  dup sched kernel                        2827508      2767168        100        100
        \\  dup sched kernel                        2827509      2767169        104        104
        \\
    ;
    const rendered = try renderReport(allocator, .{
        .base_sha = "1234",
        .target_sha = "5678",
        .base_text = dup,
        .target_text = dup,
    });
    defer allocator.free(rendered.markdown);
    try std.testing.expect(rendered.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "'same_name' (first seen on line 4, repeated on line 9)") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "'aarch64 sched: dup sched kernel (sched off)' (first seen on line 14, repeated on line 15)") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.markdown, "'aarch64 sched: dup sched kernel (sched on)' (first seen on line 14, repeated on line 15)") != null);
}

test "allocation failure resilience in parseBench and renderReport" {
    const tricky =
        \\  Section
        \\  operation                             cycles/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  ok_row                                     1000         32
        \\  ok_row                                     1001         32
        \\  bad_row 1
        \\
        \\  Empty section
        \\  operation                             cycles/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\
        \\  AArch64 scheduler microbenchmarks (cycles/op)
        \\  operation                             sched off     sched on  off bytes   on bytes
        \\  ---------------------------------- ------------ ------------ ---------- ----------
        \\  sched kernel                            2827508      2767168        100        100
        \\  sched kernel                            2827509      2767169        100        100
        \\
    ;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn check(alloc: Allocator, text: []const u8) !void {
            var parsed = try parseBench(alloc, text);
            defer parsed.deinit(alloc);
            const rendered = try renderReport(alloc, .{
                .base_sha = "111111111111",
                .target_sha = "222222222222",
                .base_text = text,
                .target_text = text,
            });
            alloc.free(rendered.markdown);
        }
    }.check, .{tricky});
}

test "missing/empty side, skipped/failed outcomes, short/empty SHAs, and spec summary details" {
    const allocator = std.testing.allocator;

    // One side succeeded with 0 parsed rows -> parse error, no bogus removed/new rows.
    const empty_target = try renderReport(allocator, .{
        .base_sha = "",
        .target_sha = "abcd",
        .base_outcome = "success",
        .target_outcome = "success",
        .base_text = golden_bench_base,
        .target_text = "",
        .spec_text = "--- Summary ---\nPassed:  5\nFailed:  0\nSkipped: 160\n",
        .spec_outcome = "failure",
    });
    defer allocator.free(empty_target.markdown);
    try std.testing.expect(empty_target.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, empty_target.markdown, "(`unknown` → `abcd`)") != null);
    try std.testing.expect(std.mem.indexOf(u8, empty_target.markdown, "no codegen benchmark rows were parsed") != null);
    try std.testing.expect(std.mem.indexOf(u8, empty_target.markdown, "*(removed)*") == null);
    try std.testing.expect(std.mem.indexOf(u8, empty_target.markdown, "step failure despite 0 failed") != null);

    // Skipped baseline + failed target -> renders accurate statuses without crashing.
    const skipped = try renderReport(allocator, .{
        .base_sha = "",
        .target_sha = "",
        .base_outcome = "skipped",
        .target_outcome = "failure",
        .base_text = null,
        .target_text = null,
        .spec_text = null,
        .spec_outcome = "skipped",
    });
    defer allocator.free(skipped.markdown);
    try std.testing.expect(!skipped.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, skipped.markdown, "baseline (`unknown`, skipped) and target (`unknown`, failed)") != null);
    try std.testing.expect(std.mem.indexOf(u8, skipped.markdown, "ℹ️ Spec-tests (AOT): skipped") != null);
    try std.testing.expect(std.mem.indexOf(u8, skipped.markdown, "(not produced)") != null);

    // All-skipped spec suite must NOT report green passed.
    const all_skipped = try formatSpecLine(allocator, "--- Summary ---\nPassed:  0\nFailed:  0\nSkipped: 165\nTotal:   165\n", "success");
    defer allocator.free(all_skipped);
    try std.testing.expectEqualStrings("⚠️ Spec-tests (AOT): 0 passed (165 skipped, 0 failed)", all_skipped);

    // Partial-skipped passing suite reports passed and skipped counts.
    const partial = try formatSpecLine(allocator, "--- Summary ---\nPassed:  5\nFailed:  0\nSkipped: 160\nTotal:   165\n", "success");
    defer allocator.free(partial);
    try std.testing.expectEqualStrings("✅ Spec-tests (AOT): passed (5 passed, 0 failed, 160 skipped)", partial);

    // Multiple summary blocks -> uses the final summary block, and ignores unrelated trailing Failed: lines.
    const multi_summary = parseSpecSummary("--- Summary ---\nPassed: 10\nFailed: 0\n--- Summary ---\nPassed: 7\nFailed:  3\nSkipped: 2\nTotal:   12\n\nUnrelated log line\nFailed: 0\n");
    try std.testing.expectEqual(@as(?u64, 7), multi_summary.passed);
    try std.testing.expectEqual(@as(?u64, 3), multi_summary.failed);
    try std.testing.expectEqual(@as(?u64, 2), multi_summary.skipped);
    try std.testing.expectEqual(@as(?u64, 12), multi_summary.total);
}

test "markdown escaping for table cells and diagnostics, diagnostic cap, UTF-8 truncation, and dynamic fences" {
    const allocator = std.testing.allocator;

    // Pipe and backticks inside a valid benchmark name.
    const weird =
        \\  Section
        \\  operation                             cycles/op code bytes
        \\  ---------------------------------- ------------ ----------
        \\  a|b `c`                                     100         40
        \\
    ;
    const r1 = try renderReport(allocator, .{
        .base_sha = "111111111111",
        .target_sha = "222222222222",
        .base_text = weird,
        .target_text = weird,
    });
    defer allocator.free(r1.markdown);
    try std.testing.expect(!r1.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, r1.markdown, "| `` a\\|b `c` `` | 40 | 40 | ✅ no change |") != null);

    // Malformed rows with embedded backticks and lone CR cannot break out of inline code,
    // and > max_diagnostics_per_side diagnostics are capped cleanly.
    var many: std.ArrayListUnmanaged(u8) = .empty;
    defer many.deinit(allocator);
    try many.appendSlice(allocator, "  Section\n  operation                             cycles/op code bytes\n  ---------------------------------- ------------ ----------\n");
    try many.appendSlice(allocator, "  x` @team\r</details> `y\n");
    for (0..25) |i| {
        try many.print(allocator, "  bad_{d}\n", .{i});
    }
    const r_diag = try renderReport(allocator, .{
        .base_sha = "1111",
        .target_sha = "2222",
        .base_text = golden_bench_base,
        .target_text = many.items,
    });
    defer allocator.free(r_diag.markdown);
    try std.testing.expect(r_diag.has_parse_error);
    try std.testing.expect(std.mem.indexOf(u8, r_diag.markdown, "``x` @team </details> `y``") != null);
    // 1 backtick/CR malformed row + 25 bad_i rows + 1 empty_table = 27 diagnostics (20 shown, 7 omitted).
    try std.testing.expect(std.mem.indexOf(u8, r_diag.markdown, "... and 7 more diagnostic(s)") != null);

    // UTF-8 boundary truncation: `→` is 3 bytes (0xE2 0x86 0x92).
    const utf8_sample = "ab→cd";
    const t3 = truncateUtf8(utf8_sample, 3);
    try std.testing.expect(t3.truncated);
    try std.testing.expectEqualStrings("ab", t3.slice);
    try std.testing.expect(std.unicode.utf8ValidateSlice(t3.slice));

    // Embedded 4-backtick run in raw output forces a 5-backtick outer fence.
    const fenced_raw = try allocator.alloc(u8, max_raw_output_bytes + 64);
    defer allocator.free(fenced_raw);
    @memset(fenced_raw, 'a');
    @memcpy(fenced_raw[0..5], "````\n");
    const r2 = try renderReport(allocator, .{
        .base_outcome = "failure",
        .target_outcome = "failure",
        .target_text = fenced_raw,
    });
    defer allocator.free(r2.markdown);
    try std.testing.expect(std.mem.indexOf(u8, r2.markdown, "`````\n````\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, r2.markdown, "\n... (truncated)\n`````\n") != null);
}

test "parseOptions validates outcomes, SHAs, and swallowed flags" {
    const valid = try parseOptions(&.{
        "--base=base.txt",
        "--target",
        "target.txt",
        "--base-sha",
        "c63278100fe1",
        "--target-sha=",
        "--base-outcome",
        "success",
        "--target-outcome=skipped",
        "--spec-outcome",
        "cancelled",
        "--out",
        "out.md",
    });
    try std.testing.expectEqualStrings("base.txt", valid.base_path.?);
    try std.testing.expectEqualStrings("target.txt", valid.target_path.?);
    try std.testing.expectEqualStrings("c63278100fe1", valid.base_sha);
    try std.testing.expectEqualStrings("", valid.target_sha);
    try std.testing.expectEqualStrings("skipped", valid.target_outcome);
    try std.testing.expectEqualStrings("out.md", valid.out_path.?);

    try std.testing.expectError(error.HelpRequested, parseOptions(&.{"--help"}));
    try std.testing.expectError(error.InvalidOutcome, parseOptions(&.{ "--base-outcome", "succes" }));
    try std.testing.expectError(error.MissingOptionValue, parseOptions(&.{ "--base-outcome", "--help" }));
    try std.testing.expectError(error.MissingOptionValue, parseOptions(&.{ "--out", "--help" }));
    try std.testing.expectError(error.MissingOptionValue, parseOptions(&.{"--out="}));
    try std.testing.expectError(error.InvalidSha, parseOptions(&.{ "--base-sha", "not-hex!" }));
    try std.testing.expectError(error.InvalidSha, parseOptions(&.{ "--base-sha", "abc" }));
    try std.testing.expectError(error.UnknownOption, parseOptions(&.{"--bogus"}));
}

test "streaming bounded and tail readers handle truncation and ring wrap-around" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "sample.txt", .data = "0123456789abcdef" });
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);
    const sample_path = try std.fs.path.join(allocator, &.{ dir_path, "sample.txt" });
    defer allocator.free(sample_path);

    const bounded = try readOptionalBounded(allocator, io, sample_path, 10);
    defer allocator.free(bounded.data.?);
    try std.testing.expect(bounded.truncated);
    try std.testing.expectEqualStrings("0123456789", bounded.data.?);

    const exact = try readOptionalBounded(allocator, io, sample_path, 16);
    defer allocator.free(exact.data.?);
    try std.testing.expect(!exact.truncated);
    try std.testing.expectEqualStrings("0123456789abcdef", exact.data.?);

    const tail = (try readOptionalTail(allocator, io, sample_path, 6)).?;
    defer allocator.free(tail);
    try std.testing.expectEqualStrings("abcdef", tail);
}

test "execute writes report end-to-end with missing optional files" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "base.txt", .data = golden_bench_base });
    try tmp.dir.writeFile(io, .{ .sub_path = "target.txt", .data = golden_bench_target_varied_timings });
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    const base_path = try std.fs.path.join(allocator, &.{ dir_path, "base.txt" });
    defer allocator.free(base_path);
    const target_path = try std.fs.path.join(allocator, &.{ dir_path, "target.txt" });
    defer allocator.free(target_path);
    const missing_spec = try std.fs.path.join(allocator, &.{ dir_path, "does-not-exist.txt" });
    defer allocator.free(missing_spec);
    const out_path = try std.fs.path.join(allocator, &.{ dir_path, "nested", "bench-comparison.md" });
    defer allocator.free(out_path);

    const ok = try execute(allocator, io, .{
        .base_path = base_path,
        .target_path = target_path,
        .base_sha = "aaaaaaaaaaaa",
        .target_sha = "bbbbbbbbbbbb",
        .base_outcome = "success",
        .target_outcome = "success",
        .spec_path = missing_spec,
        .spec_outcome = "success",
        .out_path = out_path,
    });
    try std.testing.expect(ok);

    const written = try std.Io.Dir.cwd().readFileAlloc(io, out_path, allocator, .limited(1024 * 1024));
    defer allocator.free(written);
    try std.testing.expect(std.mem.indexOf(u8, written, "## ⚡ Benchmark comparison (`aaaaaaaaaaaa` → `bbbbbbbbbbbb`)") != null);
    try std.testing.expect(std.mem.indexOf(u8, written, "ℹ️ Spec-tests (AOT): summary unavailable") != null);
    try std.testing.expect(std.mem.indexOf(u8, written, "*(removed)*") == null);
}

test "producer and workflow contracts stay aligned with bench_codegen.zig and bench.yml" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    // Producer contract: verify bench_codegen.zig still prints the two schemas we parse.
    const producer = try cwd.readFileAlloc(io, "src/compiler/bench_codegen.zig", allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(producer);
    try std.testing.expect(std.mem.indexOf(u8, producer, "std.debug.print(\"  {s:<34} {s:>12} {s:>10}\\n\", .{ \"operation\", metric_label, \"code bytes\" });") != null);
    try std.testing.expect(std.mem.indexOf(u8, producer, "std.debug.print(\"  {s:-<34} {s:->12} {s:->10}\\n\", .{ \"\", \"\", \"\" });") != null);
    try std.testing.expect(std.mem.indexOf(u8, producer, "std.debug.print(\"  {s:<34} {s:>12} {s:>12} {s:>10} {s:>10}\\n\", .{") != null);
    try std.testing.expect(std.mem.indexOf(u8, producer, "\"sched off\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, producer, "\"sched on\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, producer, "\"off bytes\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, producer, "\"on bytes\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, producer, "std.debug.print(\"  {s:-<34} {s:->12} {s:->12} {s:->10} {s:->10}\\n\", .{ \"\", \"\", \"\", \"\", \"\" });") != null);

    // Workflow contract: verify bench.yml pre-builds the Zig report tool to
    // runner.temp before any detached checkout, runs it for rendering, removes
    // inline parseBench JS, caps PR comment length, and gates checkout/failure properly.
    const workflow = try cwd.readFileAlloc(io, ".github/workflows/bench.yml", allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(workflow);

    const build_idx = std.mem.indexOf(u8, workflow, "zig build test-bench-codegen-report build-bench-codegen-report") orelse return error.MissingBuildStep;
    const checkout_idx = std.mem.indexOf(u8, workflow, "git checkout --quiet --detach") orelse return error.MissingDetachedCheckout;
    try std.testing.expect(build_idx < checkout_idx);

    try std.testing.expect(std.mem.indexOf(u8, workflow, "function parseBench") == null);
    try std.testing.expect(std.mem.indexOf(u8, workflow, "\"$OUT_DIR/bench-codegen-report\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, workflow, "--base \"$OUT_DIR/bench-base.txt\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, workflow, "--target \"$OUT_DIR/bench.txt\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, workflow, "--out \"$OUT_DIR/bench-comparison.md\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, workflow, "if: always() && steps.refs.outcome == 'success'") != null);
    try std.testing.expect(std.mem.indexOf(u8, workflow, "steps.render.outcome == 'failure'") != null);
    try std.testing.expect(std.mem.indexOf(u8, workflow, "fs.existsSync(reportPath)") != null);
    try std.testing.expect(std.mem.indexOf(u8, workflow, "MAX_COMMENT_CHARS") != null);
}
