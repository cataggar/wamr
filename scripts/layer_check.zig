//! Pure-Zig module layer dependency checker for `src/**/*.zig`.
//!
//! Resolves the git repository root, rejects symlinks under `src/`, scans all
//! tracked and unignored `src/**/*.zig` files using `std.zig.Ast` (backed by
//! `std.zig.Tokenizer`) so comments, doc comments, and string literals never
//! cause false positives while imports inside `test` declarations are
//! distinguished from production top-level imports.
//!
//! Enforces:
//! 1. Strictly acyclic direct layer-boundary rules (base -> runtime ->
//!    features -> surface), including `src/cli/` mapped to `cli`.
//! 2. Mutual isolation between architecture codegen backends (`x86_64`,
//!    `aarch64`, and `baseline`) and between `runtime/interpreter` and
//!    `runtime/aot`.
//! 3. Fail-closed named-module resolution (unknown non-`.zig` `@import` names
//!    fail instead of being silently ignored) and existence validation for
//!    every resolved `src/**/*.zig` target.
//! 4. Direct and transitive production compiler isolation for AOT-runtime-only
//!    paths (`src/api/aot.zig`, `src/runtime/aot/`, `src/component/aot.zig`,
//!    `src/aot_native*.zig`, `src/native_aot_archive_check.zig`,
//!    `src/native_guest_link_check.zig`). Every non-test edge—including
//!    `layer`-allowlisted edges—participates in the transitive BFS graph; only
//!    explicit, narrowly scoped `aot-isolation` allowlist entries are exempt.
//! 5. A downward-only ratchet allowlist (`scripts/layer-check-allowlist.tsv`)
//!    with explicit `layer`, `test-layer`, and `aot-isolation` kinds that
//!    rejects stale, redundant, or missing allowlist files.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const allowlist_path = "scripts/layer-check-allowlist.tsv";

pub const Layer = enum {
    // Base layers
    config,
    platform,
    shared,

    // Runtime layers
    runtime_common,
    runtime_aot_native,
    runtime_interpreter,
    runtime_aot,

    // Feature layers
    wasi,
    component,
    compiler_support,
    compiler_ir,
    compiler,
    compiler_codegen,
    compiler_codegen_x86_64,
    compiler_codegen_aarch64,
    compiler_baseline,
    component_compile,

    // Surface layers
    api_aot,
    api,
    root,
    bench,
    aot_native,
    jit_native,
    cli,
    main,
    tests,

    pub fn label(self: Layer) []const u8 {
        return switch (self) {
            .config => "config",
            .platform => "platform",
            .shared => "shared",
            .runtime_common => "runtime/common",
            .runtime_aot_native => "runtime/aot/native",
            .runtime_interpreter => "runtime/interpreter",
            .runtime_aot => "runtime/aot",
            .wasi => "wasi",
            .component => "component",
            .compiler_support => "compiler/support",
            .compiler_ir => "compiler/ir",
            .compiler => "compiler",
            .compiler_codegen => "compiler/codegen",
            .compiler_codegen_x86_64 => "compiler/codegen/x86_64",
            .compiler_codegen_aarch64 => "compiler/codegen/aarch64",
            .compiler_baseline => "compiler/baseline",
            .component_compile => "component/aot_compile",
            .api_aot => "api/aot",
            .api => "api",
            .root => "root",
            .bench => "bench",
            .aot_native => "aot_native",
            .jit_native => "jit_native",
            .cli => "cli",
            .main => "main",
            .tests => "tests",
        };
    }

    pub fn isCompiler(self: Layer) bool {
        return switch (self) {
            .compiler_support,
            .compiler_ir,
            .compiler,
            .compiler_codegen,
            .compiler_codegen_x86_64,
            .compiler_codegen_aarch64,
            .compiler_baseline,
            .component_compile,
            => true,
            else => false,
        };
    }

    fn isLibraryLayer(self: Layer) bool {
        return switch (self) {
            .config,
            .platform,
            .shared,
            .runtime_common,
            .runtime_aot_native,
            .runtime_interpreter,
            .runtime_aot,
            .wasi,
            .component,
            .compiler_support,
            .compiler_ir,
            .compiler,
            .compiler_codegen,
            .compiler_codegen_x86_64,
            .compiler_codegen_aarch64,
            .compiler_baseline,
            .component_compile,
            .api_aot,
            .api,
            => true,
            else => false,
        };
    }
};

pub const ImportRef = struct {
    specifier: []const u8,
    line: usize,
    in_test: bool = false,
};

pub const AllowlistKind = enum {
    layer,
    test_layer,
    aot_isolation,

    pub fn label(self: AllowlistKind) []const u8 {
        return switch (self) {
            .layer => "layer",
            .test_layer => "test-layer",
            .aot_isolation => "aot-isolation",
        };
    }

    pub fn parse(raw: []const u8) ?AllowlistKind {
        if (std.mem.eql(u8, raw, "layer")) return .layer;
        if (std.mem.eql(u8, raw, "test-layer")) return .test_layer;
        if (std.mem.eql(u8, raw, "aot-isolation")) return .aot_isolation;
        return null;
    }
};

pub const AllowlistEntry = struct {
    kind: AllowlistKind,
    from: []const u8,
    to: []const u8,
};

pub const ParseAllowlistError = error{
    InvalidFormat,
    InvalidKind,
    DuplicateEntry,
    OutOfMemory,
};

pub const ExtractError = error{
    SyntaxError,
    NonLiteralImport,
    InvalidStringLiteral,
    OutOfMemory,
};

pub const ResolveError = error{
    PathEscapesRoot,
    PathOutsideSrc,
    UnknownNamedModule,
    OutOfMemory,
};

pub const FileImports = struct {
    path: []const u8,
    imports: []const ImportRef,
};

pub const CheckReport = struct {
    diagnostics: std.ArrayList([]const u8) = .empty,

    pub fn deinit(self: *CheckReport, allocator: Allocator) void {
        for (self.diagnostics.items) |msg| allocator.free(msg);
        self.diagnostics.deinit(allocator);
    }

    pub fn isOk(self: *const CheckReport) bool {
        return self.diagnostics.items.len == 0;
    }

    fn add(self: *CheckReport, allocator: Allocator, comptime fmt: []const u8, args: anytype) !void {
        const msg = try std.fmt.allocPrint(allocator, fmt, args);
        try self.diagnostics.append(allocator, msg);
    }
};

const NamedModule = struct {
    name: []const u8,
    target_path: []const u8,
};

/// Internal build-graph modules rooted under `src/` (defined in `build.zig`
/// and `build/*.zig`). Mapped directly to their root source file so imports
/// through named module aliases are checked by the same layer rules.
const internal_named_modules = [_]NamedModule{
    .{ .name = "wamr", .target_path = "src/root.zig" },
    .{ .name = "wamr-aot", .target_path = "src/aot_native.zig" },
    .{ .name = "wamr-jit", .target_path = "src/jit_native.zig" },
    .{ .name = "wamr-jit-aot-sample", .target_path = "src/jit_compare_native.zig" },
    .{ .name = "guest", .target_path = "src/jit_native.zig" },
    .{ .name = "aot_harness", .target_path = "src/tests/aot_harness.zig" },
    .{ .name = "minimal-wasi", .target_path = "src/wasi/minimal.zig" },
    .{ .name = "native-wasi", .target_path = "src/wasi/native_aot.zig" },
};

/// Explicit allowlist of standard, external dependency, script-helper,
/// generated `b.addOptions()`, and generated `b.addWriteFiles()` fixture
/// modules that do not live under `src/`. Any other non-`.zig` import name
/// fails closed with `error.UnknownNamedModule`.
const known_external_modules = [_][]const u8{
    // Zig compiler / standard library modules
    "std",
    "builtin",
    "root",
    // External package dependencies
    "tls",
    "toml",
    "wabt",
    // Script helper modules wired into src/tests/ runners from scripts/
    "process_control",
    "temp_root",
    // Generated b.addOptions() build-option modules
    "build_options",
    "coldstart_options",
    "compiler_ir_suite",
    "config",
    "differential_options",
    "guest_audit_options",
    "ir_property_options",
    // Generated b.addWriteFiles() embedded binary fixture modules
    "fixtures",
    "jit_bench_fixture",
    "jit_fixture",
    "native_fixture",
    "wamr-jit-workload",
};

pub fn classifyPath(path: []const u8) ?Layer {
    if (std.mem.eql(u8, path, "src/config.zig") or
        std.mem.eql(u8, path, "src/threads_feature.zig"))
    {
        return .config;
    }
    if (std.mem.startsWith(u8, path, "src/platform/")) return .platform;
    if (std.mem.startsWith(u8, path, "src/shared/")) return .shared;

    if (std.mem.startsWith(u8, path, "src/runtime/common/")) return .runtime_common;
    if (std.mem.startsWith(u8, path, "src/runtime/interpreter/")) return .runtime_interpreter;
    if (std.mem.startsWith(u8, path, "src/runtime/aot/")) {
        if (std.mem.eql(u8, path, "src/runtime/aot/native_abi.zig") or
            std.mem.eql(u8, path, "src/runtime/aot/native_format.zig") or
            std.mem.eql(u8, path, "src/runtime/aot/trap_jmp.zig"))
        {
            return .runtime_aot_native;
        }
        return .runtime_aot;
    }

    if (std.mem.startsWith(u8, path, "src/wasi/")) return .wasi;

    if (std.mem.startsWith(u8, path, "src/component/")) {
        if (std.mem.eql(u8, path, "src/component/aot_compile.zig")) return .component_compile;
        return .component;
    }

    if (std.mem.startsWith(u8, path, "src/cli/")) return .cli;

    if (std.mem.startsWith(u8, path, "src/compiler/")) {
        if (std.mem.eql(u8, path, "src/compiler/main.zig") or
            std.mem.eql(u8, path, "src/compiler/verify.zig") or
            std.mem.eql(u8, path, "src/compiler/verify_args.zig"))
        {
            return .cli;
        }
        if (std.mem.eql(u8, path, "src/compiler/bench_codegen.zig")) return .bench;
        if (std.mem.eql(u8, path, "src/compiler/control.zig")) return .compiler_support;
        if (std.mem.startsWith(u8, path, "src/compiler/ir/")) return .compiler_ir;
        if (std.mem.startsWith(u8, path, "src/compiler/codegen/x86_64/")) return .compiler_codegen_x86_64;
        if (std.mem.startsWith(u8, path, "src/compiler/codegen/aarch64/")) return .compiler_codegen_aarch64;
        if (std.mem.startsWith(u8, path, "src/compiler/codegen/")) return .compiler_codegen;
        if (std.mem.startsWith(u8, path, "src/compiler/baseline/")) return .compiler_baseline;
        return .compiler;
    }

    if (std.mem.startsWith(u8, path, "src/api/")) {
        if (std.mem.eql(u8, path, "src/api/aot.zig")) return .api_aot;
        return .api;
    }

    if (std.mem.eql(u8, path, "src/root.zig")) return .root;

    if (std.mem.eql(u8, path, "src/main.zig") or
        std.mem.eql(u8, path, "src/main_wasm_host.zig"))
    {
        return .main;
    }

    if (std.mem.startsWith(u8, path, "src/aot_native") or
        std.mem.eql(u8, path, "src/native_aot_archive_check.zig") or
        std.mem.eql(u8, path, "src/native_guest_link_check.zig"))
    {
        return .aot_native;
    }

    if (std.mem.startsWith(u8, path, "src/jit_")) return .jit_native;

    if (std.mem.startsWith(u8, path, "src/bench/") or
        std.mem.eql(u8, path, "src/bench_codegen.zig") or
        std.mem.eql(u8, path, "src/native_bench_linux.zig") or
        std.mem.eql(u8, path, "src/native_jit_bench.zig") or
        std.mem.eql(u8, path, "src/native_jit_aot_compare.zig"))
    {
        return .bench;
    }

    if (std.mem.startsWith(u8, path, "src/tests/") or
        std.mem.eql(u8, path, "src/compiler_ir_tests.zig") or
        std.mem.eql(u8, path, "src/native_bench_tests.zig") or
        std.mem.eql(u8, path, "src/native_guest_protocol_test.zig"))
    {
        return .tests;
    }

    return null;
}

pub fn isAotRuntimeOnlyPath(path: []const u8) bool {
    if (std.mem.eql(u8, path, "src/api/aot.zig")) return true;
    if (std.mem.eql(u8, path, "src/component/aot.zig")) return true;
    if (std.mem.startsWith(u8, path, "src/runtime/aot/")) return true;
    if (std.mem.startsWith(u8, path, "src/aot_native")) return true;
    if (std.mem.eql(u8, path, "src/native_aot_archive_check.zig")) return true;
    if (std.mem.eql(u8, path, "src/native_guest_link_check.zig")) return true;
    return false;
}

/// Strictly acyclic layer-dependency policy (verified by topological-sort unit test).
pub fn isAllowedLayerEdge(from: Layer, to: Layer) bool {
    return switch (from) {
        .config => to == .config,

        .platform => switch (to) {
            .config, .platform => true,
            else => false,
        },

        .shared => switch (to) {
            .config, .platform, .shared => true,
            else => false,
        },

        .runtime_common => switch (to) {
            .config, .platform, .shared, .runtime_common => true,
            else => false,
        },

        .runtime_aot_native => switch (to) {
            .config, .platform, .shared, .runtime_aot_native => true,
            else => false,
        },

        .runtime_interpreter => switch (to) {
            .config, .platform, .shared, .runtime_common, .runtime_interpreter => true,
            else => false,
        },

        .runtime_aot => switch (to) {
            .config,
            .platform,
            .shared,
            .runtime_common,
            .runtime_aot_native,
            .runtime_aot,
            => true,
            else => false,
        },

        .wasi => switch (to) {
            .config, .platform, .shared, .runtime_common, .runtime_interpreter, .wasi => true,
            else => false,
        },

        .component => switch (to) {
            .config,
            .platform,
            .shared,
            .runtime_common,
            .runtime_aot_native,
            .runtime_interpreter,
            .runtime_aot,
            .wasi,
            .component,
            => true,
            else => false,
        },

        .compiler_support => switch (to) {
            .config, .platform, .shared, .compiler_support => true,
            else => false,
        },

        .compiler_ir => switch (to) {
            .config, .platform, .shared, .compiler_support, .compiler_ir => true,
            else => false,
        },

        .compiler => switch (to) {
            .config,
            .platform,
            .shared,
            .runtime_common,
            .runtime_aot_native,
            .runtime_interpreter,
            .runtime_aot,
            .compiler_support,
            .compiler_ir,
            .compiler,
            => true,
            else => false,
        },

        .compiler_codegen => switch (to) {
            .config,
            .platform,
            .shared,
            .compiler_support,
            .compiler_ir,
            .compiler,
            .compiler_codegen,
            => true,
            else => false,
        },

        .compiler_codegen_x86_64 => switch (to) {
            .config,
            .platform,
            .shared,
            .runtime_common,
            .runtime_aot_native,
            .compiler_support,
            .compiler_ir,
            .compiler,
            .compiler_codegen,
            .compiler_codegen_x86_64,
            => true,
            else => false,
        },

        .compiler_codegen_aarch64 => switch (to) {
            .config,
            .platform,
            .shared,
            .runtime_common,
            .runtime_aot_native,
            .compiler_support,
            .compiler_ir,
            .compiler,
            .compiler_codegen,
            .compiler_codegen_aarch64,
            => true,
            else => false,
        },

        .compiler_baseline => switch (to) {
            .config,
            .platform,
            .shared,
            .runtime_common,
            .runtime_interpreter,
            .runtime_aot_native,
            .compiler_support,
            .compiler_ir,
            .compiler,
            .compiler_codegen,
            .compiler_baseline,
            => true,
            else => false,
        },

        .component_compile => switch (to) {
            .config,
            .platform,
            .shared,
            .runtime_common,
            .runtime_aot_native,
            .runtime_interpreter,
            .runtime_aot,
            .wasi,
            .component,
            .component_compile,
            .compiler_support,
            .compiler_ir,
            .compiler,
            .compiler_codegen,
            .compiler_codegen_x86_64,
            .compiler_codegen_aarch64,
            .compiler_baseline,
            => true,
            else => false,
        },

        .api_aot => switch (to) {
            .config, .platform, .shared, .runtime_aot_native, .api_aot => true,
            else => false,
        },

        .api => to.isLibraryLayer(),

        .root => to.isLibraryLayer(),

        .bench => to.isLibraryLayer() or to == .bench,

        .aot_native => switch (to) {
            .config, .platform, .shared, .runtime_aot_native, .api_aot, .bench, .aot_native => true,
            else => false,
        },

        .jit_native => to.isLibraryLayer() or to == .bench or to == .aot_native or to == .jit_native,

        .cli => to.isLibraryLayer() or to == .root or to == .cli,

        .main => to.isLibraryLayer() or to == .root or to == .cli or to == .main,

        .tests => to != .main,
    };
}

const TokenRange = struct {
    first: std.zig.Ast.TokenIndex,
    last: std.zig.Ast.TokenIndex,
};

const RawImport = struct {
    token: std.zig.Ast.TokenIndex,
    specifier: []const u8,
    in_test: bool,
};

/// Extract all `@import("...")` calls using `std.zig.Ast` (backed by
/// `std.zig.Tokenizer`). Ignores comments, doc comments, and string literals,
/// classifies whether each import occurs inside a `test` declaration, and
/// fails closed on parse errors or non-string-literal `@import(...)` calls.
pub fn extractImports(allocator: Allocator, source: [:0]const u8) ExtractError![]ImportRef {
    var tree = try std.zig.Ast.parse(allocator, source, .{ .mode = .zig });
    defer tree.deinit(allocator);

    if (tree.errors.len > 0) return error.SyntaxError;

    var test_ranges: std.ArrayList(TokenRange) = .empty;
    defer test_ranges.deinit(allocator);

    var raw_imports: std.ArrayList(RawImport) = .empty;
    errdefer {
        for (raw_imports.items) |item| allocator.free(item.specifier);
        raw_imports.deinit(allocator);
    }

    // First pass: collect token spans of every `test` declaration (top-level or nested).
    for (0..tree.nodes.len) |idx| {
        const node: std.zig.Ast.Node.Index = @fromBackingInt(@as(u32, @intCast(idx)));
        if (tree.nodeTag(node) == .test_decl) {
            try test_ranges.append(allocator, .{
                .first = tree.firstToken(node),
                .last = tree.lastToken(node),
            });
        }
    }

    // Second pass: extract every `@import(...)` builtin call from the AST.
    var param_buf: [2]std.zig.Ast.Node.Index = undefined;
    for (0..tree.nodes.len) |idx| {
        const node: std.zig.Ast.Node.Index = @fromBackingInt(@as(u32, @intCast(idx)));
        const params = tree.builtinCallParams(&param_buf, node) orelse continue;
        const main_tok = tree.nodeMainToken(node);
        if (!std.mem.eql(u8, tree.tokenSlice(main_tok), "@import")) continue;

        if (params.len != 1 or tree.nodeTag(params[0]) != .string_literal) {
            return error.NonLiteralImport;
        }
        const raw_str = tree.tokenSlice(tree.nodeMainToken(params[0]));
        const parsed = std.zig.string_literal.parseAlloc(allocator, raw_str) catch {
            return error.InvalidStringLiteral;
        };
        errdefer allocator.free(parsed);

        try raw_imports.append(allocator, .{
            .token = main_tok,
            .specifier = parsed,
            .in_test = isTokenInRanges(main_tok, test_ranges.items),
        });
    }

    std.mem.sort(RawImport, raw_imports.items, {}, struct {
        fn less(_: void, a: RawImport, b: RawImport) bool {
            return a.token < b.token;
        }
    }.less);

    // Convert sorted token indices into 1-based line numbers in a single O(N) scan.
    const starts = tree.tokens.items(.start);
    var result = try allocator.alloc(ImportRef, raw_imports.items.len);
    var line: usize = 1;
    var last_offset: usize = 0;
    for (raw_imports.items, 0..) |item, i| {
        const offset = starts[item.token];
        line += countNewlines(source[last_offset..offset]);
        last_offset = offset;
        result[i] = .{
            .specifier = item.specifier,
            .line = line,
            .in_test = item.in_test,
        };
    }
    raw_imports.deinit(allocator);
    return result;
}

fn isTokenInRanges(tok: std.zig.Ast.TokenIndex, ranges: []const TokenRange) bool {
    for (ranges) |r| {
        if (tok >= r.first and tok <= r.last) return true;
    }
    return false;
}

fn countNewlines(slice: []const u8) usize {
    var count: usize = 0;
    for (slice) |byte| {
        if (byte == '\n') count += 1;
    }
    return count;
}

/// Resolve an `@import` specifier from `importer_path` to a normalized
/// repo-relative `src/...` path. Returns `null` ONLY for explicitly allowlisted
/// external/stdlib/generated modules; fails closed (`error.UnknownNamedModule`)
/// for any unrecognized named module.
pub fn resolveImport(allocator: Allocator, importer_path: []const u8, specifier: []const u8) ResolveError!?[]u8 {
    if (std.mem.endsWith(u8, specifier, ".zig")) {
        const resolved = try resolveRelativeZigPath(allocator, importer_path, specifier);
        errdefer allocator.free(resolved);
        if (!std.mem.startsWith(u8, resolved, "src/")) {
            return error.PathOutsideSrc;
        }
        return resolved;
    }

    for (internal_named_modules) |mod| {
        if (std.mem.eql(u8, specifier, mod.name)) {
            return try allocator.dupe(u8, mod.target_path);
        }
    }

    for (known_external_modules) |ext| {
        if (std.mem.eql(u8, specifier, ext)) return null;
    }

    return error.UnknownNamedModule;
}

fn resolveRelativeZigPath(allocator: Allocator, importer_path: []const u8, specifier: []const u8) ResolveError![]u8 {
    if (specifier.len == 0 or specifier[0] == '/' or specifier[0] == '\\') {
        return error.PathEscapesRoot;
    }

    var segments: std.ArrayList([]const u8) = .empty;
    defer segments.deinit(allocator);

    if (std.mem.lastIndexOfAny(u8, importer_path, "/\\")) |slash| {
        var base_it = std.mem.tokenizeAny(u8, importer_path[0..slash], "/\\");
        while (base_it.next()) |seg| {
            if (std.mem.eql(u8, seg, ".")) continue;
            try segments.append(allocator, seg);
        }
    }

    var rel_it = std.mem.tokenizeAny(u8, specifier, "/\\");
    while (rel_it.next()) |seg| {
        if (std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (segments.items.len == 0) return error.PathEscapesRoot;
            _ = segments.pop();
            continue;
        }
        try segments.append(allocator, seg);
    }

    if (segments.items.len == 0) return error.PathEscapesRoot;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (segments.items, 0..) |seg, i| {
        if (i > 0) try out.append(allocator, '/');
        try out.appendSlice(allocator, seg);
    }
    return out.toOwnedSlice(allocator);
}

pub fn parseAllowlist(allocator: Allocator, contents: []const u8) ParseAllowlistError![]AllowlistEntry {
    var entries: std.ArrayList(AllowlistEntry) = .empty;
    errdefer {
        for (entries.items) |entry| {
            allocator.free(entry.from);
            allocator.free(entry.to);
        }
        entries.deinit(allocator);
    }

    var seen: std.StringHashMap(void) = .init(allocator);
    defer {
        var it = seen.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        seen.deinit();
    }

    var lines = std.mem.splitScalar(u8, contents, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;

        const first_tab = std.mem.indexOfScalar(u8, line, '\t') orelse return error.InvalidFormat;
        const kind_str = line[0..first_tab];
        const after_kind = line[first_tab + 1 ..];
        const second_tab = std.mem.indexOfScalar(u8, after_kind, '\t') orelse return error.InvalidFormat;
        const from = after_kind[0..second_tab];
        const to = after_kind[second_tab + 1 ..];

        if (kind_str.len == 0 or from.len == 0 or to.len == 0 or std.mem.indexOfScalar(u8, to, '\t') != null) {
            return error.InvalidFormat;
        }
        const kind = AllowlistKind.parse(kind_str) orelse return error.InvalidKind;

        const key = try typedEdgeKey(allocator, kind, from, to);
        const gop = try seen.getOrPut(key);
        if (gop.found_existing) {
            allocator.free(key);
            return error.DuplicateEntry;
        }

        const from_copy = try allocator.dupe(u8, from);
        errdefer allocator.free(from_copy);
        const to_copy = try allocator.dupe(u8, to);
        errdefer allocator.free(to_copy);
        try entries.append(allocator, .{ .kind = kind, .from = from_copy, .to = to_copy });
    }

    return entries.toOwnedSlice(allocator);
}

pub fn freeAllowlist(allocator: Allocator, entries: []const AllowlistEntry) void {
    for (entries) |entry| {
        allocator.free(entry.from);
        allocator.free(entry.to);
    }
    allocator.free(entries);
}

fn edgeKey(allocator: Allocator, from: []const u8, to: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}\t{s}", .{ from, to });
}

fn typedEdgeKey(allocator: Allocator, kind: AllowlistKind, from: []const u8, to: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}\t{s}\t{s}", .{ kind.label(), from, to });
}

/// Evaluate all extracted imports against the layer policy, the typed ratchet
/// allowlist, target existence, symlink prohibition, and transitive production
/// AOT-runtime compiler isolation.
pub fn checkGraph(
    allocator: Allocator,
    files: []const FileImports,
    allowlist: []const AllowlistEntry,
    symlinks: []const []const u8,
) !CheckReport {
    var report: CheckReport = .{};
    errdefer report.deinit(allocator);

    for (symlinks) |sym| {
        try report.add(
            allocator,
            "symlink under src/ is forbidden: {s} (use regular files so layer checks cannot be bypassed)",
            .{sym},
        );
    }

    if (files.len == 0) {
        try report.add(
            allocator,
            "no src/**/*.zig files were scanned (check repository root / working directory)",
            .{},
        );
        return report;
    }

    var known_files: std.StringHashMap(void) = .init(allocator);
    defer known_files.deinit();
    for (files) |file| {
        try known_files.put(file.path, {});
    }

    // Separate maps for direct layer exemptions (`layer`, `test-layer`) and
    // transitive AOT compiler-isolation exemptions (`aot-isolation`).
    var layer_allow_map: std.StringHashMap(usize) = .init(allocator);
    defer {
        var it = layer_allow_map.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        layer_allow_map.deinit();
    }
    var aot_allow_map: std.StringHashMap(usize) = .init(allocator);
    defer {
        var it = aot_allow_map.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        aot_allow_map.deinit();
    }

    const allow_used = try allocator.alloc(bool, allowlist.len);
    defer allocator.free(allow_used);
    @memset(allow_used, false);
    const allow_valid = try allocator.alloc(bool, allowlist.len);
    defer allocator.free(allow_valid);
    @memset(allow_valid, true);

    for (allowlist, 0..) |entry, idx| {
        const from_layer = classifyPath(entry.from);
        const to_layer = classifyPath(entry.to);
        if (from_layer == null or to_layer == null) {
            allow_valid[idx] = false;
            try report.add(
                allocator,
                "invalid {s} allowlist entry (unclassified path): {s} -> {s}",
                .{ entry.kind.label(), entry.from, entry.to },
            );
            continue;
        }
        switch (entry.kind) {
            .layer, .test_layer => {
                if (isAllowedLayerEdge(from_layer.?, to_layer.?)) {
                    allow_valid[idx] = false;
                    try report.add(
                        allocator,
                        "redundant {s} allowlist entry ({s} -> {s} is already permitted): {s} -> {s}",
                        .{ entry.kind.label(), from_layer.?.label(), to_layer.?.label(), entry.from, entry.to },
                    );
                    continue;
                }
                const key = try edgeKey(allocator, entry.from, entry.to);
                const gop = try layer_allow_map.getOrPut(key);
                if (gop.found_existing) {
                    allocator.free(key);
                    allow_valid[idx] = false;
                    try report.add(
                        allocator,
                        "duplicate direct-layer allowlist entry for edge: {s} -> {s}",
                        .{ entry.from, entry.to },
                    );
                } else {
                    gop.value_ptr.* = idx;
                }
            },
            .aot_isolation => {
                const key = try edgeKey(allocator, entry.from, entry.to);
                const gop = try aot_allow_map.getOrPut(key);
                if (gop.found_existing) {
                    allocator.free(key);
                    allow_valid[idx] = false;
                    try report.add(
                        allocator,
                        "duplicate aot-isolation allowlist entry for edge: {s} -> {s}",
                        .{ entry.from, entry.to },
                    );
                } else {
                    gop.value_ptr.* = idx;
                }
            },
        }
    }

    // Production adjacency graph for transitive AOT compiler-isolation BFS.
    // Includes EVERY non-test resolved edge—including `layer`-allowlisted edges—
    // excluding ONLY edges explicitly listed as `aot-isolation`.
    var prod_adj: std.StringHashMap(std.ArrayList([]const u8)) = .init(allocator);
    defer {
        var it = prod_adj.iterator();
        while (it.next()) |entry| {
            for (entry.value_ptr.items) |target| allocator.free(target);
            entry.value_ptr.deinit(allocator);
        }
        prod_adj.deinit();
    }

    for (files) |file| {
        const from_layer = classifyPath(file.path) orelse {
            try report.add(
                allocator,
                "unclassified source file: {s} (add its layer mapping to scripts/layer_check.zig)",
                .{file.path},
            );
            continue;
        };

        for (file.imports) |imp| {
            const target = resolveImport(allocator, file.path, imp.specifier) catch |err| {
                switch (err) {
                    error.UnknownNamedModule => try report.add(
                        allocator,
                        "{s}:{d}: unknown named module import \"{s}\" (classify it in scripts/layer_check.zig)",
                        .{ file.path, imp.line, imp.specifier },
                    ),
                    else => try report.add(
                        allocator,
                        "{s}:{d}: invalid relative import \"{s}\" ({s})",
                        .{ file.path, imp.line, imp.specifier, @errorName(err) },
                    ),
                }
                continue;
            } orelse continue;
            defer allocator.free(target);

            if (!known_files.contains(target)) {
                try report.add(
                    allocator,
                    "{s}:{d}: import \"{s}\" resolves to {s}, which is not in the scanned src/ file set",
                    .{ file.path, imp.line, imp.specifier, target },
                );
                continue;
            }

            const to_layer = classifyPath(target) orelse {
                try report.add(
                    allocator,
                    "{s}:{d}: import \"{s}\" resolves to unclassified path {s}",
                    .{ file.path, imp.line, imp.specifier, target },
                );
                continue;
            };

            const key = try edgeKey(allocator, file.path, target);
            defer allocator.free(key);

            // Production transitive graph: ALWAYS add non-test edges unless
            // explicitly exempted by an `aot-isolation` allowlist entry.
            if (!imp.in_test) {
                if (aot_allow_map.get(key)) |aot_idx| {
                    allow_used[aot_idx] = true;
                } else {
                    try appendAdjacency(allocator, &prod_adj, file.path, target);
                }
            }

            // Direct layer boundary check (applies to both production and test imports).
            if (isAllowedLayerEdge(from_layer, to_layer)) continue;

            if (layer_allow_map.get(key)) |allow_idx| {
                const entry = allowlist[allow_idx];
                if (entry.kind == .layer or (entry.kind == .test_layer and imp.in_test)) {
                    allow_used[allow_idx] = true;
                    continue;
                }
                try report.add(
                    allocator,
                    "{s}:{d}: forbidden top-level layer import {s} -> {s} ({s} imports {s}; allowlist entry is test-layer only)",
                    .{ file.path, imp.line, from_layer.label(), to_layer.label(), file.path, target },
                );
                continue;
            }

            try report.add(
                allocator,
                "{s}:{d}: forbidden layer import {s} -> {s} ({s} imports {s})",
                .{ file.path, imp.line, from_layer.label(), to_layer.label(), file.path, target },
            );
        }
    }

    // Reject stale allowlist entries so the ratchet only moves downward.
    for (allowlist, 0..) |entry, idx| {
        if (!allow_valid[idx]) continue;
        if (!allow_used[idx]) {
            try report.add(
                allocator,
                "stale {s} allowlist entry (edge no longer present in src/): {s} -> {s}; remove it from {s}",
                .{ entry.kind.label(), entry.from, entry.to, allowlist_path },
            );
            continue;
        }

        // Verify `aot-isolation` entries are actually necessary: `from` must be
        // reachable from an AOT-runtime-only path AND `to` must reach a compiler layer.
        if (entry.kind == .aot_isolation) {
            const from_in_aot = isAotRuntimeOnlyPath(entry.from) or
                try isReachableFromAnyAotRoot(allocator, files, &prod_adj, entry.from);
            const to_is_compiler = blk: {
                if (classifyPath(entry.to).?.isCompiler()) break :blk true;
                if (try findTransitiveCompilerPath(allocator, &prod_adj, entry.to)) |chain| {
                    allocator.free(chain);
                    break :blk true;
                }
                break :blk false;
            };
            if (!from_in_aot or !to_is_compiler) {
                try report.add(
                    allocator,
                    "redundant aot-isolation allowlist entry (edge does not connect AOT runtime to compiler): {s} -> {s}; remove it from {s}",
                    .{ entry.from, entry.to, allowlist_path },
                );
            }
        }
    }

    // Transitive AOT-runtime production compiler-isolation invariant:
    // Runtime-only AOT paths must never transitively reach any compiler layer
    // in production code (including across `layer`-allowlisted edges).
    for (files) |file| {
        if (!isAotRuntimeOnlyPath(file.path)) continue;
        if (try findTransitiveCompilerPath(allocator, &prod_adj, file.path)) |chain| {
            defer allocator.free(chain);
            try report.add(
                allocator,
                "AOT runtime path transitively reaches compiler layer: {s}",
                .{chain},
            );
        }
    }

    return report;
}

fn appendAdjacency(
    allocator: Allocator,
    adj: *std.StringHashMap(std.ArrayList([]const u8)),
    from: []const u8,
    to: []const u8,
) !void {
    const gop = try adj.getOrPut(from);
    if (!gop.found_existing) {
        gop.value_ptr.* = .empty;
    }
    for (gop.value_ptr.items) |existing| {
        if (std.mem.eql(u8, existing, to)) return;
    }
    try gop.value_ptr.append(allocator, try allocator.dupe(u8, to));
}

fn isReachableFromAnyAotRoot(
    allocator: Allocator,
    files: []const FileImports,
    adj: *const std.StringHashMap(std.ArrayList([]const u8)),
    target: []const u8,
) !bool {
    var queue: std.ArrayList([]const u8) = .empty;
    defer queue.deinit(allocator);

    var visited: std.StringHashMap(void) = .init(allocator);
    defer visited.deinit();

    for (files) |file| {
        if (!isAotRuntimeOnlyPath(file.path)) continue;
        if (std.mem.eql(u8, file.path, target)) return true;
        if (!visited.contains(file.path)) {
            try visited.put(file.path, {});
            try queue.append(allocator, file.path);
        }
    }

    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const curr = queue.items[head];
        const neighbors = adj.get(curr) orelse continue;
        for (neighbors.items) |next| {
            if (std.mem.eql(u8, next, target)) return true;
            if (!visited.contains(next)) {
                try visited.put(next, {});
                try queue.append(allocator, next);
            }
        }
    }
    return false;
}

fn findTransitiveCompilerPath(
    allocator: Allocator,
    adj: *const std.StringHashMap(std.ArrayList([]const u8)),
    start: []const u8,
) !?[]u8 {
    var queue: std.ArrayList([]const u8) = .empty;
    defer queue.deinit(allocator);

    var parent: std.StringHashMap(?[]const u8) = .init(allocator);
    defer parent.deinit();

    try parent.put(start, null);
    try queue.append(allocator, start);

    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const curr = queue.items[head];
        const neighbors = adj.get(curr) orelse continue;
        for (neighbors.items) |next| {
            if (parent.contains(next)) continue;
            try parent.put(next, curr);
            if (classifyPath(next)) |next_layer| {
                if (next_layer.isCompiler()) {
                    return try formatChain(allocator, &parent, next);
                }
            }
            try queue.append(allocator, next);
        }
    }
    return null;
}

fn formatChain(
    allocator: Allocator,
    parent: *const std.StringHashMap(?[]const u8),
    end: []const u8,
) ![]u8 {
    var rev: std.ArrayList([]const u8) = .empty;
    defer rev.deinit(allocator);

    var cursor: ?[]const u8 = end;
    while (cursor) |node| {
        try rev.append(allocator, node);
        cursor = parent.get(node) orelse null;
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = rev.items.len;
    while (i > 0) {
        i -= 1;
        if (out.items.len > 0) try out.appendSlice(allocator, " -> ");
        try out.appendSlice(allocator, rev.items[i]);
    }
    return out.toOwnedSlice(allocator);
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

const ScannedRepo = struct {
    zig_paths: [][]const u8,
    symlinks: [][]const u8,
};

fn isSymlinkInDir(dir: std.Io.Dir, io: std.Io, sub_path: []const u8) !bool {
    const st = dir.statFile(io, sub_path, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return err,
    };
    return st.kind == .sym_link;
}

fn collectSrcFilesAndSymlinks(
    allocator: Allocator,
    io: std.Io,
    repo_root: []const u8,
    repo_dir: std.Io.Dir,
) !ScannedRepo {
    var symlink_set: std.StringHashMap(void) = .init(allocator);
    defer symlink_set.deinit();
    var symlinks: std.ArrayList([]const u8) = .empty;

    // 1. Check tracked git index entries under `src/` for symlink mode `120000`.
    const stage_res = try std.process.run(allocator, io, .{
        .argv = &.{ "git", "ls-files", "-s", "-z", "--", "src" },
        .cwd = .{ .path = repo_root },
        .stdout_limit = .limited(16 * 1024 * 1024),
    });
    if (stage_res.term != .exited or stage_res.term.exited != 0) {
        std.debug.print("git ls-files -s failed: {s}\n", .{stage_res.stderr});
        return error.GitFailed;
    }
    var stage_it = std.mem.splitScalar(u8, stage_res.stdout, 0);
    while (stage_it.next()) |entry| {
        if (entry.len == 0) continue;
        if (!std.mem.startsWith(u8, entry, "120000 ")) continue;
        if (std.mem.indexOfScalar(u8, entry, '\t')) |tab| {
            const sym_path = entry[tab + 1 ..];
            if (!symlink_set.contains(sym_path)) {
                try symlink_set.put(sym_path, {});
                try symlinks.append(allocator, sym_path);
            }
        }
    }

    // 2. Collect all tracked and untracked unignored entries under `src/`.
    const files_res = try std.process.run(allocator, io, .{
        .argv = &.{ "git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "src" },
        .cwd = .{ .path = repo_root },
        .stdout_limit = .limited(16 * 1024 * 1024),
    });
    if (files_res.term != .exited or files_res.term.exited != 0) {
        std.debug.print("git ls-files failed: {s}\n", .{files_res.stderr});
        return error.GitFailed;
    }

    if (try isSymlinkInDir(repo_dir, io, "src")) {
        if (!symlink_set.contains("src")) {
            try symlink_set.put("src", {});
            try symlinks.append(allocator, "src");
        }
    }
    var checked_dirs: std.StringHashMap(void) = .init(allocator);
    defer checked_dirs.deinit();
    var zig_paths: std.ArrayList([]const u8) = .empty;

    var it = std.mem.splitScalar(u8, files_res.stdout, 0);
    while (it.next()) |raw_path| {
        if (raw_path.len == 0) continue;
        if (!std.mem.startsWith(u8, raw_path, "src/")) continue;

        // Check intermediate directory prefixes and the path itself for symlinks.
        var pos: usize = 0;
        var path_has_symlink = false;
        while (std.mem.indexOfScalarPos(u8, raw_path, pos, '/')) |slash| {
            const prefix = raw_path[0..slash];
            if (!checked_dirs.contains(prefix)) {
                try checked_dirs.put(prefix, {});
                if (try isSymlinkInDir(repo_dir, io, prefix)) {
                    path_has_symlink = true;
                    if (!symlink_set.contains(prefix)) {
                        try symlink_set.put(prefix, {});
                        try symlinks.append(allocator, prefix);
                    }
                }
            }
            pos = slash + 1;
        }
        if (try isSymlinkInDir(repo_dir, io, raw_path)) {
            path_has_symlink = true;
            if (!symlink_set.contains(raw_path)) {
                try symlink_set.put(raw_path, {});
                try symlinks.append(allocator, raw_path);
            }
        }
        if (path_has_symlink) continue;

        if (std.mem.endsWith(u8, raw_path, ".zig")) {
            try zig_paths.append(allocator, raw_path);
        }
    }

    const less = struct {
        fn cmp(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.cmp;
    std.mem.sort([]const u8, zig_paths.items, {}, less);
    std.mem.sort([]const u8, symlinks.items, {}, less);

    return .{
        .zig_paths = try zig_paths.toOwnedSlice(allocator),
        .symlinks = try symlinks.toOwnedSlice(allocator),
    };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len > 1) {
        std.debug.print("usage: layer-check\n", .{});
        return error.InvalidArguments;
    }

    const repo_root = try resolveRepoRoot(allocator, init.io);
    var repo_dir = try std.Io.Dir.openDirAbsolute(init.io, repo_root, .{});
    defer repo_dir.close(init.io);

    const allowlist_bytes = repo_dir.readFileAlloc(
        init.io,
        allowlist_path,
        allocator,
        .limited(4 * 1024 * 1024),
    ) catch |err| {
        std.debug.print("layer-check: failed to read {s} from repo root {s}: {s}\n", .{
            allowlist_path,
            repo_root,
            @errorName(err),
        });
        std.process.exit(1);
    };
    const allowlist = try parseAllowlist(allocator, allowlist_bytes);

    const scanned = try collectSrcFilesAndSymlinks(allocator, init.io, repo_root, repo_dir);
    var files: std.ArrayList(FileImports) = .empty;

    for (scanned.zig_paths) |path| {
        const source = repo_dir.readFileAllocOptions(
            init.io,
            path,
            allocator,
            .limited(16 * 1024 * 1024),
            .@"1",
            0,
        ) catch |err| switch (err) {
            error.FileNotFound, error.IsDir => continue,
            else => return err,
        };
        const imports = extractImports(allocator, source) catch |err| {
            std.debug.print("layer-check: {s}: failed to parse @import declarations ({s})\n", .{
                path,
                @errorName(err),
            });
            std.process.exit(1);
        };
        try files.append(allocator, .{ .path = path, .imports = imports });
    }

    var report = try checkGraph(allocator, files.items, allowlist, scanned.symlinks);
    defer report.deinit(allocator);

    if (!report.isOk()) {
        for (report.diagnostics.items) |diag| {
            std.debug.print("layer-check: {s}\n", .{diag});
        }
        std.debug.print("layer-check: FAILED ({d} violation(s) across {d} files)\n", .{
            report.diagnostics.items.len,
            files.items.len,
        });
        std.process.exit(1);
    }
}

test "isAllowedLayerEdge defines a strictly acyclic DAG" {
    const layers = std.enums.values(Layer);
    const n = layers.len;
    var in_degree: [n]usize = @splat(0);

    for (layers, 0..) |from, i| {
        for (layers, 0..) |to, j| {
            if (i == j) continue;
            if (isAllowedLayerEdge(from, to)) {
                in_degree[j] += 1;
            }
        }
    }

    var queue: [n]usize = undefined;
    var head: usize = 0;
    var tail: usize = 0;
    for (0..n) |i| {
        if (in_degree[i] == 0) {
            queue[tail] = i;
            tail += 1;
        }
    }

    var visited: usize = 0;
    while (head < tail) : (head += 1) {
        const u = queue[head];
        visited += 1;
        for (layers, 0..) |to, v| {
            if (u == v) continue;
            if (isAllowedLayerEdge(layers[u], to)) {
                in_degree[v] -= 1;
                if (in_degree[v] == 0) {
                    queue[tail] = v;
                    tail += 1;
                }
            }
        }
    }

    try std.testing.expectEqual(n, visited);
}

test "resolveImport normalizes paths, maps internal modules, and fails closed on unknown names" {
    const allocator = std.testing.allocator;

    const a = (try resolveImport(allocator, "src/compiler/codegen/x86_64/compile.zig", "../../../runtime/aot/native_abi.zig")).?;
    defer allocator.free(a);
    try std.testing.expectEqualStrings("src/runtime/aot/native_abi.zig", a);

    const b = (try resolveImport(allocator, "src/config.zig", "./threads_feature.zig")).?;
    defer allocator.free(b);
    try std.testing.expectEqualStrings("src/threads_feature.zig", b);

    const c = (try resolveImport(allocator, "src/compiler/ir/passes.zig", "../codegen/../ir/./ir.zig")).?;
    defer allocator.free(c);
    try std.testing.expectEqualStrings("src/compiler/ir/ir.zig", c);

    const wamr_mod = (try resolveImport(allocator, "src/main.zig", "wamr")).?;
    defer allocator.free(wamr_mod);
    try std.testing.expectEqualStrings("src/root.zig", wamr_mod);

    const guest_mod = (try resolveImport(allocator, "src/jit_guest_link_check.zig", "guest")).?;
    defer allocator.free(guest_mod);
    try std.testing.expectEqualStrings("src/jit_native.zig", guest_mod);

    const wamr_aot = (try resolveImport(allocator, "src/native_guest_link_check.zig", "wamr-aot")).?;
    defer allocator.free(wamr_aot);
    try std.testing.expectEqualStrings("src/aot_native.zig", wamr_aot);

    const harness = (try resolveImport(allocator, "src/tests/fuzz/aot.zig", "aot_harness")).?;
    defer allocator.free(harness);
    try std.testing.expectEqualStrings("src/tests/aot_harness.zig", harness);

    try std.testing.expectEqual(@as(?[]u8, null), try resolveImport(allocator, "src/main.zig", "std"));
    try std.testing.expectEqual(@as(?[]u8, null), try resolveImport(allocator, "src/main.zig", "builtin"));
    try std.testing.expectEqual(@as(?[]u8, null), try resolveImport(allocator, "src/config.zig", "config"));
    try std.testing.expectEqual(@as(?[]u8, null), try resolveImport(allocator, "src/wasi/preview2/streams.zig", "tls"));
    try std.testing.expectEqual(@as(?[]u8, null), try resolveImport(allocator, "src/jit_guest_link_check.zig", "wamr-jit-workload"));

    // Unknown named modules must fail closed.
    try std.testing.expectError(error.UnknownNamedModule, resolveImport(allocator, "src/runtime/aot/runtime.zig", "secret_compiler_alias"));
    try std.testing.expectError(error.PathEscapesRoot, resolveImport(allocator, "src/root.zig", "../../escape.zig"));
    try std.testing.expectError(error.PathOutsideSrc, resolveImport(allocator, "src/root.zig", "../scripts/foo.zig"));
}

test "extractImports uses Zig AST to ignore comments/strings and classify test-block imports" {
    const allocator = std.testing.allocator;
    const sample: [:0]const u8 =
        \\//! Container doc comment with @import("../compiler/frontend.zig")
        \\/// Doc comment with @import("../compiler/ir/ir.zig")
        \\// Line comment with @import("../api/wamr.zig")
        \\const std = @import("std");
        \\const fake_str = "@import(\"../compiler/emit_aot.zig\")";
        \\const fake_multi =
        \\    \\@import("../component/executor.zig")
        \\;
        \\const embedded = @embedFile("fixture.zig");
        \\const real_one = @import("../shared/utils/leb128.zig");
        \\const real_two = @import(
        \\    // comment inside call
        \\    "types.zig",
        \\);
        \\const S = struct {
        \\    test "nested test block" {
        \\        _ = @import("../../tests/nested_test.zig");
        \\    }
        \\};
        \\test {
        \\    _ = @import("../../tests/aot_host_trampolines_test.zig");
        \\}
    ;

    const imports = try extractImports(allocator, sample);
    defer {
        for (imports) |imp| allocator.free(imp.specifier);
        allocator.free(imports);
    }

    try std.testing.expectEqual(@as(usize, 5), imports.len);
    try std.testing.expectEqualStrings("std", imports[0].specifier);
    try std.testing.expectEqual(@as(usize, 4), imports[0].line);
    try std.testing.expect(!imports[0].in_test);

    try std.testing.expectEqualStrings("../shared/utils/leb128.zig", imports[1].specifier);
    try std.testing.expectEqual(@as(usize, 10), imports[1].line);
    try std.testing.expect(!imports[1].in_test);

    try std.testing.expectEqualStrings("types.zig", imports[2].specifier);
    try std.testing.expectEqual(@as(usize, 11), imports[2].line);
    try std.testing.expect(!imports[2].in_test);

    try std.testing.expectEqualStrings("../../tests/nested_test.zig", imports[3].specifier);
    try std.testing.expectEqual(@as(usize, 17), imports[3].line);
    try std.testing.expect(imports[3].in_test);

    try std.testing.expectEqualStrings("../../tests/aot_host_trampolines_test.zig", imports[4].specifier);
    try std.testing.expectEqual(@as(usize, 21), imports[4].line);
    try std.testing.expect(imports[4].in_test);

    // Non-string-literal @import fails closed.
    try std.testing.expectError(
        error.NonLiteralImport,
        extractImports(allocator, "const name = \"foo.zig\"; const x = @import(name);\n"),
    );
}

test "classifyPath maps all architectural layers including src/cli/" {
    try std.testing.expectEqual(Layer.config, classifyPath("src/config.zig").?);
    try std.testing.expectEqual(Layer.platform, classifyPath("src/platform/platform.zig").?);
    try std.testing.expectEqual(Layer.shared, classifyPath("src/shared/utils/leb128.zig").?);
    try std.testing.expectEqual(Layer.runtime_common, classifyPath("src/runtime/common/types.zig").?);
    try std.testing.expectEqual(Layer.runtime_aot_native, classifyPath("src/runtime/aot/native_abi.zig").?);
    try std.testing.expectEqual(Layer.runtime_aot, classifyPath("src/runtime/aot/runtime.zig").?);
    try std.testing.expectEqual(Layer.runtime_interpreter, classifyPath("src/runtime/interpreter/interp.zig").?);
    try std.testing.expectEqual(Layer.wasi, classifyPath("src/wasi/wasi.zig").?);
    try std.testing.expectEqual(Layer.component, classifyPath("src/component/aot.zig").?);
    try std.testing.expectEqual(Layer.component_compile, classifyPath("src/component/aot_compile.zig").?);
    try std.testing.expectEqual(Layer.compiler_support, classifyPath("src/compiler/control.zig").?);
    try std.testing.expectEqual(Layer.compiler_ir, classifyPath("src/compiler/ir/passes.zig").?);
    try std.testing.expectEqual(Layer.compiler, classifyPath("src/compiler/frontend.zig").?);
    try std.testing.expectEqual(Layer.compiler_codegen, classifyPath("src/compiler/codegen/timing.zig").?);
    try std.testing.expectEqual(Layer.compiler_codegen_x86_64, classifyPath("src/compiler/codegen/x86_64/compile.zig").?);
    try std.testing.expectEqual(Layer.compiler_codegen_aarch64, classifyPath("src/compiler/codegen/aarch64/compile.zig").?);
    try std.testing.expectEqual(Layer.compiler_baseline, classifyPath("src/compiler/baseline/emit.zig").?);
    try std.testing.expectEqual(Layer.api_aot, classifyPath("src/api/aot.zig").?);
    try std.testing.expectEqual(Layer.api, classifyPath("src/api/wamr.zig").?);
    try std.testing.expectEqual(Layer.cli, classifyPath("src/cli/args.zig").?);
    try std.testing.expectEqual(Layer.cli, classifyPath("src/cli/sub/run.zig").?);
    try std.testing.expectEqual(Layer.cli, classifyPath("src/compiler/main.zig").?);
    try std.testing.expectEqual(Layer.main, classifyPath("src/main.zig").?);
    try std.testing.expectEqual(Layer.main, classifyPath("src/main_wasm_host.zig").?);
    try std.testing.expectEqual(Layer.aot_native, classifyPath("src/aot_native.zig").?);
    try std.testing.expectEqual(Layer.bench, classifyPath("src/compiler/bench_codegen.zig").?);
    try std.testing.expectEqual(Layer.tests, classifyPath("src/tests/differential.zig").?);
    try std.testing.expectEqual(@as(?Layer, null), classifyPath("src/unclassified/foo.zig"));

    // main -> cli and cli -> library are allowed; library -> cli is forbidden.
    try std.testing.expect(isAllowedLayerEdge(.main, .cli));
    try std.testing.expect(isAllowedLayerEdge(.cli, .api));
    try std.testing.expect(isAllowedLayerEdge(.cli, .runtime_aot));
    try std.testing.expect(isAllowedLayerEdge(.cli, .compiler));
    try std.testing.expect(!isAllowedLayerEdge(.api, .cli));
    try std.testing.expect(!isAllowedLayerEdge(.runtime_aot, .cli));
    try std.testing.expect(!isAllowedLayerEdge(.component, .cli));
}

test "checkGraph rejects cross-arch x86_64 <-> aarch64 imports" {
    const allocator = std.testing.allocator;
    const files = [_]FileImports{
        .{
            .path = "src/compiler/codegen/x86_64/compile.zig",
            .imports = &.{.{ .specifier = "../aarch64/emit.zig", .line = 12 }},
        },
        .{
            .path = "src/compiler/codegen/aarch64/compile.zig",
            .imports = &.{.{ .specifier = "../x86_64/emit.zig", .line = 19 }},
        },
        .{ .path = "src/compiler/codegen/x86_64/emit.zig", .imports = &.{} },
        .{ .path = "src/compiler/codegen/aarch64/emit.zig", .imports = &.{} },
    };

    var report = try checkGraph(allocator, &files, &.{}, &.{});
    defer report.deinit(allocator);

    try std.testing.expect(!report.isOk());
    try std.testing.expectEqual(@as(usize, 2), report.diagnostics.items.len);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[0], "compiler/codegen/x86_64 -> compiler/codegen/aarch64") != null);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[1], "compiler/codegen/aarch64 -> compiler/codegen/x86_64") != null);
}

test "checkGraph enforces transitive AOT isolation EVEN across layer-allowlisted edges" {
    const allocator = std.testing.allocator;

    // `runtime/aot/runtime.zig -> wasi/thread_manager.zig` is layer-allowlisted,
    // and `wasi/thread_manager.zig -> compiler/frontend.zig` is ALSO layer-allowlisted:
    // transitive AOT compiler-isolation BFS MUST STILL CATCH IT!
    const files = [_]FileImports{
        .{
            .path = "src/runtime/aot/runtime.zig",
            .imports = &.{.{ .specifier = "../../wasi/thread_manager.zig", .line = 5 }},
        },
        .{
            .path = "src/wasi/thread_manager.zig",
            .imports = &.{.{ .specifier = "../compiler/frontend.zig", .line = 9 }},
        },
        .{ .path = "src/compiler/frontend.zig", .imports = &.{} },
    };
    const allowlist = [_]AllowlistEntry{
        .{ .kind = .layer, .from = "src/runtime/aot/runtime.zig", .to = "src/wasi/thread_manager.zig" },
        .{ .kind = .layer, .from = "src/wasi/thread_manager.zig", .to = "src/compiler/frontend.zig" },
    };

    var report = try checkGraph(allocator, &files, &allowlist, &.{});
    defer report.deinit(allocator);

    try std.testing.expect(!report.isOk());
    try std.testing.expectEqual(@as(usize, 1), report.diagnostics.items.len);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[0], "transitively reaches compiler layer") != null);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[0], "src/runtime/aot/runtime.zig -> src/wasi/thread_manager.zig -> src/compiler/frontend.zig") != null);
}

test "test-layer allowlist permits test-block import only and fails if moved to top-level" {
    const allocator = std.testing.allocator;
    const allowlist = [_]AllowlistEntry{
        .{
            .kind = .test_layer,
            .from = "src/runtime/aot/host_bridge.zig",
            .to = "src/tests/aot_host_trampolines_test.zig",
        },
    };

    // Inside `test {}` -> allowed and excluded from production transitive BFS.
    const in_test_files = [_]FileImports{
        .{
            .path = "src/runtime/aot/host_bridge.zig",
            .imports = &.{.{
                .specifier = "../../tests/aot_host_trampolines_test.zig",
                .line = 781,
                .in_test = true,
            }},
        },
        .{
            .path = "src/tests/aot_host_trampolines_test.zig",
            .imports = &.{.{ .specifier = "../compiler/frontend.zig", .line = 2 }},
        },
        .{ .path = "src/compiler/frontend.zig", .imports = &.{} },
    };
    var ok_report = try checkGraph(allocator, &in_test_files, &allowlist, &.{});
    defer ok_report.deinit(allocator);
    try std.testing.expect(ok_report.isOk());

    // Moved to top-level `pub const` (`in_test = false`) -> MUST fail BOTH direct
    // test-layer check AND transitive AOT compiler-isolation BFS!
    const top_level_files = [_]FileImports{
        .{
            .path = "src/runtime/aot/host_bridge.zig",
            .imports = &.{.{
                .specifier = "../../tests/aot_host_trampolines_test.zig",
                .line = 12,
                .in_test = false,
            }},
        },
        .{
            .path = "src/tests/aot_host_trampolines_test.zig",
            .imports = &.{.{ .specifier = "../compiler/frontend.zig", .line = 2 }},
        },
        .{ .path = "src/compiler/frontend.zig", .imports = &.{} },
    };
    var bad_report = try checkGraph(allocator, &top_level_files, &allowlist, &.{});
    defer bad_report.deinit(allocator);
    try std.testing.expect(!bad_report.isOk());
    try std.testing.expect(bad_report.diagnostics.items.len >= 2);
    try std.testing.expect(std.mem.indexOf(u8, bad_report.diagnostics.items[0], "test-layer only") != null);
}

test "aot-isolation allowlist is narrowly scoped and rejects stale or redundant entries" {
    const allocator = std.testing.allocator;
    const files = [_]FileImports{
        .{
            .path = "src/component/aot.zig",
            .imports = &.{.{ .specifier = "aot_compile.zig", .line = 356 }},
        },
        .{ .path = "src/component/aot_compile.zig", .imports = &.{} },
        .{
            .path = "src/runtime/aot/runtime.zig",
            .imports = &.{.{ .specifier = "../common/types.zig", .line = 5 }},
        },
        .{ .path = "src/runtime/common/types.zig", .imports = &.{} },
    };

    const valid_allow = [_]AllowlistEntry{
        .{ .kind = .layer, .from = "src/component/aot.zig", .to = "src/component/aot_compile.zig" },
        .{ .kind = .aot_isolation, .from = "src/component/aot.zig", .to = "src/component/aot_compile.zig" },
    };
    var ok_report = try checkGraph(allocator, &files, &valid_allow, &.{});
    defer ok_report.deinit(allocator);
    try std.testing.expect(ok_report.isOk());

    // Redundant aot-isolation entry (runtime -> common never reaches compiler) must fail.
    const redundant_aot = [_]AllowlistEntry{
        .{ .kind = .layer, .from = "src/component/aot.zig", .to = "src/component/aot_compile.zig" },
        .{ .kind = .aot_isolation, .from = "src/component/aot.zig", .to = "src/component/aot_compile.zig" },
        .{ .kind = .aot_isolation, .from = "src/runtime/aot/runtime.zig", .to = "src/runtime/common/types.zig" },
    };
    var redundant_report = try checkGraph(allocator, &files, &redundant_aot, &.{});
    defer redundant_report.deinit(allocator);
    try std.testing.expect(!redundant_report.isOk());
    try std.testing.expect(std.mem.indexOf(u8, redundant_report.diagnostics.items[0], "redundant aot-isolation") != null);
}

test "checkGraph rejects unknown named modules, missing targets, symlinks, and empty file sets" {
    const allocator = std.testing.allocator;

    // 0 scanned files fails closed (e.g. broken root resolution).
    var empty_report = try checkGraph(allocator, &.{}, &.{}, &.{});
    defer empty_report.deinit(allocator);
    try std.testing.expect(!empty_report.isOk());
    try std.testing.expect(std.mem.indexOf(u8, empty_report.diagnostics.items[0], "no src/**/*.zig files") != null);

    // Unknown named module, missing relative target, and symlink under src/.
    const files = [_]FileImports{
        .{
            .path = "src/runtime/aot/runtime.zig",
            .imports = &.{
                .{ .specifier = "unregistered_mod", .line = 10 },
                .{ .specifier = "does_not_exist.zig", .line = 11 },
            },
        },
    };
    const symlinks = [_][]const u8{"src/shared/link.zig"};
    var report = try checkGraph(allocator, &files, &.{}, &symlinks);
    defer report.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 3), report.diagnostics.items.len);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[0], "symlink under src/ is forbidden") != null);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[1], "unknown named module") != null);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[2], "not in the scanned src/ file set") != null);
}

test "isSymlinkInDir detects real symlinks without following them" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "real.zig", .data = "pub const x = 1;\n" });
    try tmp.dir.symLink(io, "real.zig", "link.zig", .{});

    try std.testing.expect(!try isSymlinkInDir(tmp.dir, io, "real.zig"));
    try std.testing.expect(try isSymlinkInDir(tmp.dir, io, "link.zig"));
}

test "checkGraph enforces runtime -> wasi prohibition and base/compiler/backend isolation" {
    const allocator = std.testing.allocator;
    const files = [_]FileImports{
        .{
            .path = "src/platform/platform.zig",
            .imports = &.{.{ .specifier = "../runtime/common/types.zig", .line = 2 }},
        },
        .{
            .path = "src/shared/utils/leb128.zig",
            .imports = &.{.{ .specifier = "../../wasi/wasi.zig", .line = 3 }},
        },
        .{
            .path = "src/runtime/common/types.zig",
            .imports = &.{.{ .specifier = "../../wasi/wasi.zig", .line = 4 }},
        },
        .{
            .path = "src/runtime/interpreter/interp.zig",
            .imports = &.{.{ .specifier = "../../wasi/wasi.zig", .line = 5 }},
        },
        .{
            .path = "src/runtime/aot/runtime.zig",
            .imports = &.{.{ .specifier = "../../wasi/wasi.zig", .line = 6 }},
        },
        .{
            .path = "src/compiler/baseline/emit.zig",
            .imports = &.{.{ .specifier = "../codegen/x86_64/emit.zig", .line = 7 }},
        },
        .{
            .path = "src/compiler/ir/passes.zig",
            .imports = &.{.{ .specifier = "../../api/wamr.zig", .line = 8 }},
        },
        .{ .path = "src/wasi/wasi.zig", .imports = &.{} },
        .{ .path = "src/compiler/codegen/x86_64/emit.zig", .imports = &.{} },
        .{ .path = "src/api/wamr.zig", .imports = &.{} },
    };

    var report = try checkGraph(allocator, &files, &.{}, &.{});
    defer report.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 7), report.diagnostics.items.len);
}

test "parseAllowlist parses typed entries and rejects invalid syntax, kind, or duplicates" {
    const allocator = std.testing.allocator;
    const text =
        "# comment\n" ++
        "layer\tsrc/runtime/common/exec_env.zig\tsrc/wasi/thread_manager.zig\n" ++
        "test-layer\tsrc/runtime/aot/host_bridge.zig\tsrc/tests/aot_host_trampolines_test.zig\n" ++
        "aot-isolation\tsrc/component/aot.zig\tsrc/component/aot_compile.zig\n";

    const entries = try parseAllowlist(allocator, text);
    defer freeAllowlist(allocator, entries);

    try std.testing.expectEqual(@as(usize, 3), entries.len);
    try std.testing.expectEqual(AllowlistKind.layer, entries[0].kind);
    try std.testing.expectEqual(AllowlistKind.test_layer, entries[1].kind);
    try std.testing.expectEqual(AllowlistKind.aot_isolation, entries[2].kind);

    try std.testing.expectError(error.InvalidFormat, parseAllowlist(allocator, "src/a.zig\tsrc/b.zig\n"));
    try std.testing.expectError(error.InvalidKind, parseAllowlist(allocator, "bogus\tsrc/a.zig\tsrc/b.zig\n"));
    try std.testing.expectError(
        error.DuplicateEntry,
        parseAllowlist(allocator, "layer\tsrc/a.zig\tsrc/b.zig\nlayer\tsrc/a.zig\tsrc/b.zig\n"),
    );
}

test "allowlist rejects stale layer/aot-isolation entries and allows transitive aot-isolation without leaks" {
    const allocator = std.testing.allocator;

    // Stale layer and stale aot-isolation entries fail.
    const clean_files = [_]FileImports{
        .{ .path = "src/runtime/common/exec_env.zig", .imports = &.{} },
        .{ .path = "src/wasi/thread_manager.zig", .imports = &.{} },
        .{ .path = "src/component/aot.zig", .imports = &.{} },
        .{ .path = "src/component/aot_compile.zig", .imports = &.{} },
    };
    const stale_allow = [_]AllowlistEntry{
        .{ .kind = .layer, .from = "src/runtime/common/exec_env.zig", .to = "src/wasi/thread_manager.zig" },
        .{ .kind = .aot_isolation, .from = "src/component/aot.zig", .to = "src/component/aot_compile.zig" },
    };
    var stale_report = try checkGraph(allocator, &clean_files, &stale_allow, &.{});
    defer stale_report.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), stale_report.diagnostics.items.len);
    try std.testing.expect(std.mem.indexOf(u8, stale_report.diagnostics.items[0], "stale layer allowlist entry") != null);
    try std.testing.expect(std.mem.indexOf(u8, stale_report.diagnostics.items[1], "stale aot-isolation allowlist entry") != null);

    // Transitive aot-isolation entry where `to` is not itself a compiler layer
    // but transitively reaches one: must pass cleanly without leaking chain memory.
    const transitive_files = [_]FileImports{
        .{
            .path = "src/aot_native.zig",
            .imports = &.{.{ .specifier = "bench/native_guest.zig", .line = 5 }},
        },
        .{
            .path = "src/bench/native_guest.zig",
            .imports = &.{.{ .specifier = "../compiler/frontend.zig", .line = 9 }},
        },
        .{ .path = "src/compiler/frontend.zig", .imports = &.{} },
    };
    const transitive_allow = [_]AllowlistEntry{
        .{ .kind = .aot_isolation, .from = "src/aot_native.zig", .to = "src/bench/native_guest.zig" },
    };
    var trans_report = try checkGraph(allocator, &transitive_files, &transitive_allow, &.{});
    defer trans_report.deinit(allocator);
    try std.testing.expect(trans_report.isOk());
}
