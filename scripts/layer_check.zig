//! Module layer dependency checker for `src/`.
//!
//! Tokenizes every `src/**/*.zig` file, collects its `@import` edges, and
//! enforces the explicit acyclic layer policy declared in `layers` below:
//!
//! * every `src/` file belongs to exactly one layer (most specific pattern);
//! * a file may import its own layer and any layer reachable through its
//!   declared `deps` (permission is transitive), but never a sibling or a
//!   higher layer — so, e.g., `compiler-aarch64` and `compiler-x86_64` cannot
//!   import each other and `runtime-*` cannot import `compiler*`;
//! * the non-test import closure of each `closure_rules` root must not reach
//!   its forbidden prefix (the compiler-free `wamr-aot` library never pulls in
//!   `src/compiler/`).
//!
//! Imports inside `test` declarations are exempt: test code is only compiled
//! into test binaries and may legitimately cross layers. Pre-existing layer
//! violations are recorded in `scripts/layer-check-baseline.txt`; new
//! violations and stale baseline entries both fail the check.
//!
//! Usage (from the repository root):
//!   zig build check-layers
//!   zig run scripts/layer_check.zig -- --write-baseline

const std = @import("std");
const builtin = @import("builtin");
const source_files = @import("source_files.zig");

const Allocator = std.mem.Allocator;
const baseline_path = "scripts/layer-check-baseline.txt";
const baseline_header =
    \\# Pre-existing src/ layer violations (importer<TAB>imported), see scripts/layer_check.zig.
    \\# Remove entries as the dependencies are untangled; never add new ones by hand.
    \\
;

/// Reports a failure detail; silent in unit tests that exercise failures.
fn diagnostic(comptime fmt: []const u8, args: anytype) void {
    if (!builtin.is_test) std.debug.print(fmt, args);
}

pub const Layer = struct {
    name: []const u8,
    /// Repository-relative path patterns owned by the layer: `dir/` matches
    /// every descendant, `dir/*` matches direct children, anything else
    /// matches exactly one file. The longest matching pattern wins.
    paths: []const []const u8,
    /// Layers this layer may import directly. Permission is transitive.
    deps: []const []const u8,
};

/// The `src/` layer policy, from the bottom of the stack to the top.
pub const layers = [_]Layer{
    .{ .name = "config", .paths = &.{ "src/config.zig", "src/threads_feature.zig" }, .deps = &.{} },
    .{ .name = "platform", .paths = &.{"src/platform/"}, .deps = &.{"config"} },
    .{ .name = "shared", .paths = &.{"src/shared/"}, .deps = &.{"config"} },
    .{ .name = "runtime-common", .paths = &.{"src/runtime/common/"}, .deps = &.{ "platform", "shared" } },
    .{ .name = "runtime-interpreter", .paths = &.{"src/runtime/interpreter/"}, .deps = &.{"runtime-common"} },
    .{ .name = "runtime-aot", .paths = &.{"src/runtime/aot/"}, .deps = &.{"runtime-common"} },
    .{ .name = "wasi", .paths = &.{"src/wasi/"}, .deps = &.{"runtime-interpreter"} },
    .{ .name = "compiler-support", .paths = &.{ "src/compiler/control.zig", "src/compiler/parallel.zig", "src/compiler/scratch_arena.zig" }, .deps = &.{} },
    .{ .name = "compiler-ir", .paths = &.{"src/compiler/ir/"}, .deps = &.{ "compiler-support", "config" } },
    .{ .name = "compiler-codegen", .paths = &.{ "src/compiler/codegen/", "src/compiler/codegen_cache.zig" }, .deps = &.{"compiler-ir"} },
    .{ .name = "compiler-aarch64", .paths = &.{"src/compiler/codegen/aarch64/"}, .deps = &.{"compiler-codegen"} },
    // The x86_64 backend shares the precompiled-image ABI constants.
    .{ .name = "compiler-x86_64", .paths = &.{"src/compiler/codegen/x86_64/"}, .deps = &.{ "compiler-codegen", "runtime-aot" } },
    .{ .name = "compiler-baseline", .paths = &.{"src/compiler/baseline/"}, .deps = &.{"runtime-interpreter"} },
    .{ .name = "compiler", .paths = &.{"src/compiler/"}, .deps = &.{ "compiler-aarch64", "compiler-x86_64", "runtime-interpreter" } },
    .{ .name = "component", .paths = &.{"src/component/"}, .deps = &.{ "compiler", "compiler-baseline", "wasi" } },
    .{ .name = "api", .paths = &.{"src/api/"}, .deps = &.{"component"} },
    .{ .name = "library", .paths = &.{"src/root.zig"}, .deps = &.{"api"} },
    .{ .name = "bench", .paths = &.{"src/bench/"}, .deps = &.{ "api", "wasi" } },
    .{
        .name = "cli",
        .paths = &.{ "src/cli/", "src/main.zig", "src/main_wasm_host.zig", "src/compiler/main.zig", "src/compiler/verify.zig", "src/compiler/verify_args.zig", "src/compiler/block_cache.zig", "src/compiler/jobs_option.zig", "src/compiler/usage.zig" },
        .deps = &.{"library"},
    },
    // Remaining top-level build roots: native embedding libraries and harnesses.
    .{ .name = "entry", .paths = &.{"src/*"}, .deps = &.{ "library", "bench", "cli" } },
    .{ .name = "tests", .paths = &.{"src/tests/"}, .deps = &.{"entry"} },
};

/// Check every possible source root, including both bindings of `guest`
/// in build/native_jit.zig, regardless of the active build profile.
pub const named_modules = [_]struct { name: []const u8, paths: []const []const u8 }{
    .{ .name = "wamr", .paths = &.{"src/root.zig"} },
    .{ .name = "wamr-aot", .paths = &.{"src/aot_native.zig"} },
    .{ .name = "wamr-jit", .paths = &.{"src/jit_native.zig"} },
    .{ .name = "wamr-jit-aot-sample", .paths = &.{"src/jit_compare_native.zig"} },
    .{ .name = "guest", .paths = &.{ "src/jit_native.zig", "src/jit_compare_native.zig" } },
    .{ .name = "minimal-wasi", .paths = &.{"src/wasi/minimal.zig"} },
    .{ .name = "native-wasi", .paths = &.{"src/wasi/native_aot.zig"} },
    .{ .name = "aot_harness", .paths = &.{"src/tests/aot_harness.zig"} },
};

/// Only explicitly known imports outside src/ may be omitted from the graph.
const non_source_modules = [_][]const u8{
    "std",
    "builtin",
    "tls",
    "toml",
    "wabt",
    "wabt_simd",
    // Helpers in scripts/.
    "process_control",
    "temp_root",
    // Generated options and fixtures.
    "config",
    "coldstart_options",
    "compiler_ir_suite",
    "differential_options",
    "guest_audit_options",
    "ir_property_options",
    "fixtures",
    "jit_bench_fixture",
    "jit_fixture",
    "native_fixture",
    "wamr-jit-workload",
};

pub const ClosureRule = struct {
    root: []const u8,
    forbidden: []const u8,
    description: []const u8,
};

pub const closure_rules = [_]ClosureRule{
    .{
        .root = "src/aot_native.zig",
        .forbidden = "src/compiler/",
        .description = "the compiler-free native AOT library (wamr-aot)",
    },
};

pub const Policy = struct {
    table: []const Layer,
    /// Row-major `table.len * table.len`; `allowed[from * n + to]`.
    allowed: []bool,

    pub fn init(allocator: Allocator, table: []const Layer) !Policy {
        const n = table.len;
        const deps = try allocator.alloc([]usize, n);
        for (table, 0..) |layer, i| {
            for (table[0..i]) |other| {
                if (std.mem.eql(u8, other.name, layer.name)) {
                    diagnostic("layer policy: duplicate layer '{s}'\n", .{layer.name});
                    return error.InvalidPolicy;
                }
                for (other.paths) |a| for (layer.paths) |b| {
                    if (std.mem.eql(u8, a, b)) {
                        diagnostic("layer policy: pattern '{s}' is owned by both '{s}' and '{s}'\n", .{ a, other.name, layer.name });
                        return error.InvalidPolicy;
                    }
                };
            }
            deps[i] = try allocator.alloc(usize, layer.deps.len);
            for (layer.deps, 0..) |dep, d| {
                deps[i][d] = indexOf(table, dep) orelse {
                    diagnostic("layer policy: '{s}' depends on unknown layer '{s}'\n", .{ layer.name, dep });
                    return error.InvalidPolicy;
                };
            }
        }

        // Reject cycles so the policy stays a strict hierarchy.
        const state = try allocator.alloc(u8, n);
        @memset(state, 0);
        for (0..n) |i| try visit(table, deps, state, i);

        const allowed = try allocator.alloc(bool, n * n);
        @memset(allowed, false);
        var stack: std.ArrayList(usize) = .empty;
        for (0..n) |from| {
            const row = allowed[from * n ..][0..n];
            row[from] = true;
            stack.clearRetainingCapacity();
            try stack.append(allocator, from);
            while (stack.pop()) |current| {
                for (deps[current]) |dep| {
                    if (row[dep]) continue;
                    row[dep] = true;
                    try stack.append(allocator, dep);
                }
            }
        }
        return .{ .table = table, .allowed = allowed };
    }

    fn visit(table: []const Layer, deps: []const []usize, state: []u8, i: usize) !void {
        if (state[i] == 2) return;
        if (state[i] == 1) {
            diagnostic("layer policy: dependency cycle through '{s}'\n", .{table[i].name});
            return error.InvalidPolicy;
        }
        state[i] = 1;
        for (deps[i]) |dep| try visit(table, deps, state, dep);
        state[i] = 2;
    }

    /// Returns the layer owning `path`, or null when no pattern matches.
    pub fn classify(self: Policy, path: []const u8) ?usize {
        var best: ?usize = null;
        var best_len: usize = 0;
        for (self.table, 0..) |layer, i| {
            for (layer.paths) |pattern| {
                if (!matches(pattern, path) or pattern.len < best_len) continue;
                best = i;
                best_len = pattern.len;
            }
        }
        return best;
    }

    pub fn mayImport(self: Policy, from: usize, to: usize) bool {
        return self.allowed[from * self.table.len + to];
    }

    pub fn name(self: Policy, layer: usize) []const u8 {
        return self.table[layer].name;
    }
};

fn indexOf(table: []const Layer, layer_name: []const u8) ?usize {
    for (table, 0..) |layer, i| {
        if (std.mem.eql(u8, layer.name, layer_name)) return i;
    }
    return null;
}

fn matches(pattern: []const u8, path: []const u8) bool {
    if (std.mem.endsWith(u8, pattern, "/*")) {
        const dir = pattern[0 .. pattern.len - 1];
        return std.mem.startsWith(u8, path, dir) and
            std.mem.indexOfScalar(u8, path[dir.len..], '/') == null;
    }
    if (std.mem.endsWith(u8, pattern, "/")) return std.mem.startsWith(u8, path, pattern);
    return std.mem.eql(u8, pattern, path);
}

pub const Import = struct {
    spec: []const u8,
    line: usize,
    test_only: bool,
};

/// Extracts every `@import("...")` in `source`, marking those inside `test`
/// declarations. Comments and string contents never produce imports.
pub fn extractImports(allocator: Allocator, source: [:0]const u8) ![]Import {
    var imports: std.ArrayList(Import) = .empty;
    var tokenizer: std.zig.Tokenizer = .init(source);
    var depth: usize = 0;
    var test_pending = false;
    var test_depth: ?usize = null;
    var state: enum { none, import, import_paren } = .none;
    var line: usize = 1;
    var line_scan: usize = 0;
    while (true) {
        const token = tokenizer.next();
        switch (token.tag) {
            .eof => break,
            .l_paren => if (state == .import) {
                state = .import_paren;
                continue;
            },
            .string_literal => if (state == .import_paren) {
                state = .none;
                line += std.mem.count(u8, source[line_scan..token.loc.start], "\n");
                line_scan = token.loc.start;
                const spec = std.zig.string_literal.parseAlloc(allocator, source[token.loc.start..token.loc.end]) catch |err| switch (err) {
                    error.InvalidLiteral => continue,
                    else => |e| return e,
                };
                try imports.append(allocator, .{ .spec = spec, .line = line, .test_only = test_depth != null });
                continue;
            },
            .builtin => if (std.mem.eql(u8, source[token.loc.start..token.loc.end], "@import")) {
                state = .import;
                continue;
            },
            .keyword_test => if (test_depth == null) {
                test_pending = true;
            },
            .l_brace => {
                if (test_pending) {
                    test_depth = depth;
                    test_pending = false;
                }
                depth += 1;
            },
            .r_brace => {
                depth -|= 1;
                if (test_depth == depth) test_depth = null;
            },
            else => {},
        }
        state = .none;
    }
    return imports.items;
}

/// An unrecognized name could be a new build alias into any layer.
fn resolveNamedModule(spec: []const u8) error{UnregisteredModule}![]const []const u8 {
    for (named_modules) |module| {
        if (std.mem.eql(u8, module.name, spec)) return module.paths;
    }
    for (non_source_modules) |name| {
        if (std.mem.eql(u8, name, spec)) return &.{};
    }
    return error.UnregisteredModule;
}

fn resolvePath(allocator: Allocator, importer: []const u8, spec: []const u8) !?[]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    defer parts.deinit(allocator);
    const dir = importer[0 .. std.mem.lastIndexOfScalar(u8, importer, '/') orelse 0];
    var segments = std.mem.splitScalar(u8, dir, '/');
    while (segments.next()) |segment| {
        if (segment.len != 0) try parts.append(allocator, segment);
    }
    segments = std.mem.splitScalar(u8, spec, '/');
    while (segments.next()) |segment| {
        if (segment.len == 0 or std.mem.eql(u8, segment, ".")) continue;
        if (std.mem.eql(u8, segment, "..")) {
            if (parts.pop() == null) return null;
            continue;
        }
        try parts.append(allocator, segment);
    }
    return try std.mem.join(allocator, "/", parts.items);
}

pub const Graph = std.StringArrayHashMapUnmanaged(std.ArrayList([]const u8));

/// Returns the import chain from `root` to the first file under `forbidden`
/// reachable through `graph`, or null when the closure is clean.
pub fn findForbiddenPath(allocator: Allocator, graph: *const Graph, root: []const u8, forbidden: []const u8) !?[]const []const u8 {
    var parent: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer parent.deinit(allocator);
    var queue: std.ArrayList([]const u8) = .empty;
    defer queue.deinit(allocator);
    try parent.put(allocator, root, "");
    try queue.append(allocator, root);
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const node = queue.items[head];
        if (std.mem.startsWith(u8, node, forbidden)) {
            var chain: std.ArrayList([]const u8) = .empty;
            var current = node;
            while (current.len != 0) : (current = parent.get(current).?) {
                try chain.append(allocator, current);
            }
            std.mem.reverse([]const u8, chain.items);
            return chain.items;
        }
        const edges = graph.get(node) orelse continue;
        for (edges.items) |target| {
            const entry = try parent.getOrPut(allocator, target);
            if (entry.found_existing) continue;
            entry.value_ptr.* = node;
            try queue.append(allocator, target);
        }
    }
    return null;
}

/// Compares the current violation set with the committed baseline. Both new
/// violations and stale baseline entries fail.
pub fn checkBaseline(allocator: Allocator, violations: []const []const u8, baseline: []const u8) !bool {
    var known: std.StringHashMapUnmanaged(bool) = .empty;
    defer known.deinit(allocator);
    var lines = std.mem.splitScalar(u8, baseline, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0 or line[0] == '#') continue;
        try known.put(allocator, line, false);
    }
    var ok = true;
    for (violations) |violation| {
        if (known.getPtr(violation)) |seen| {
            seen.* = true;
        } else {
            ok = false;
        }
    }
    var entries = known.iterator();
    while (entries.next()) |entry| {
        if (entry.value_ptr.*) continue;
        diagnostic("stale layer baseline entry (no longer a violation; remove it from {s}): {s}\n", .{ baseline_path, entry.key_ptr.* });
        ok = false;
    }
    return ok;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len > 2 or (args.len == 2 and !std.mem.eql(u8, args[1], "--write-baseline"))) {
        std.debug.print("usage: layer-check [--write-baseline]\n", .{});
        return error.InvalidArguments;
    }
    const write_baseline = args.len == 2;

    const policy = try Policy.init(allocator, &layers);
    const files = try source_files.listZigSources(allocator, io);
    var present: std.StringHashMapUnmanaged(void) = .empty;
    for (files) |path| try present.put(allocator, path, {});
    var ok = true;
    for (named_modules) |module| for (module.paths) |path| {
        if (present.contains(path)) continue;
        std.debug.print("named module '{s}' maps to missing {s}; update named_modules in scripts/layer_check.zig\n", .{ module.name, path });
        ok = false;
    };

    const Violation = struct {
        key: []const u8,
        message: []const u8,
        fn less(_: void, a: @This(), b: @This()) bool {
            return std.mem.order(u8, a.key, b.key) == .lt;
        }
    };
    var graph: Graph = .empty;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var violations: std.ArrayList(Violation) = .empty;
    var import_count: usize = 0;
    for (files) |path| {
        const from = policy.classify(path) orelse {
            std.debug.print("{s}: not owned by any layer; add it to `layers` in scripts/layer_check.zig\n", .{path});
            ok = false;
            continue;
        };
        const source = try source_files.readSource(allocator, io, path);
        const edges = try graph.getOrPut(allocator, path);
        if (!edges.found_existing) edges.value_ptr.* = .empty;
        for (try extractImports(allocator, source)) |import| {
            if (import.test_only) continue;
            const targets: []const []const u8 = if (std.mem.endsWith(u8, import.spec, ".zig"))
                &.{(try resolvePath(allocator, path, import.spec)) orelse continue}
            else
                resolveNamedModule(import.spec) catch {
                    std.debug.print("{s}:{d}: unregistered module '{s}'; register its src/ roots in named_modules or classify it in non_source_modules in scripts/layer_check.zig\n", .{ path, import.line, import.spec });
                    ok = false;
                    continue;
                };
            for (targets) |target| {
                if (!std.mem.startsWith(u8, target, "src/")) continue;
                if (!present.contains(target)) {
                    std.debug.print("{s}:{d}: import '{s}' resolves to missing source {s}\n", .{ path, import.line, import.spec, target });
                    ok = false;
                    continue;
                }
                import_count += 1;
                try edges.value_ptr.append(allocator, target);
                const to = policy.classify(target) orelse {
                    std.debug.print("{s}:{d}: imports {s}, which is not owned by any layer\n", .{ path, import.line, target });
                    ok = false;
                    continue;
                };
                if (policy.mayImport(from, to)) continue;
                const key = try std.fmt.allocPrint(allocator, "{s}\t{s}", .{ path, target });
                if ((try seen.getOrPut(allocator, key)).found_existing) continue;
                try violations.append(allocator, .{ .key = key, .message = try std.fmt.allocPrint(
                    allocator,
                    "{s}:{d}: layer '{s}' may not import layer '{s}' ({s})",
                    .{ path, import.line, policy.name(from), policy.name(to), target },
                ) });
            }
        }
    }

    for (closure_rules) |rule| {
        if (!present.contains(rule.root)) {
            std.debug.print("closure root {s} is missing; update closure_rules in scripts/layer_check.zig\n", .{rule.root});
            ok = false;
            continue;
        }
        const chain = (try findForbiddenPath(allocator, &graph, rule.root, rule.forbidden)) orelse continue;
        std.debug.print("{s} must not import {s}; offending non-test import chain:\n", .{ rule.description, rule.forbidden });
        for (chain) |node| std.debug.print("  {s}\n", .{node});
        ok = false;
    }

    std.mem.sort(Violation, violations.items, {}, Violation.less);
    const keys = try allocator.alloc([]const u8, violations.items.len);
    for (violations.items, keys) |violation, *key| key.* = violation.key;
    if (write_baseline) {
        if (!ok) std.process.exit(1);
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(allocator, baseline_header);
        for (keys) |key| {
            try out.appendSlice(allocator, key);
            try out.append(allocator, '\n');
        }
        try source_files.writeBaseline(.cwd(), io, baseline_path, out.items);
        std.debug.print("wrote {d} baselined layer violations to {s}\n", .{ keys.len, baseline_path });
        return;
    }

    const baseline = try std.Io.Dir.cwd().readFileAlloc(io, baseline_path, allocator, .limited(4 * 1024 * 1024));
    var known: std.StringHashMapUnmanaged(void) = .empty;
    var baseline_lines = std.mem.splitScalar(u8, baseline, '\n');
    while (baseline_lines.next()) |line| try known.put(allocator, std.mem.trimEnd(u8, line, "\r"), {});
    for (violations.items) |violation| {
        if (!known.contains(violation.key)) std.debug.print("{s}\n", .{violation.message});
    }
    if (!try checkBaseline(allocator, keys, baseline)) ok = false;
    if (!ok) {
        std.debug.print(
            "layer check failed. Fix the import, or (for a deliberate policy change) update `layers` in scripts/layer_check.zig.\n",
            .{},
        );
        std.process.exit(1);
    }
    std.debug.print("layer check: {d} files, {d} src imports, {d} baselined violations, {d} layers\n", .{ files.len, import_count, keys.len, layers.len });
}

test {
    _ = source_files;
}

test "the committed layer policy is a valid DAG with the expected boundaries" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const policy = try Policy.init(arena.allocator(), &layers);
    const L = struct {
        fn of(p: Policy, path: []const u8) usize {
            return p.classify(path).?;
        }
    };
    const aarch64 = L.of(policy, "src/compiler/codegen/aarch64/compile.zig");
    const x86_64 = L.of(policy, "src/compiler/codegen/x86_64/compile.zig");
    const runtime_aot = L.of(policy, "src/runtime/aot/runtime.zig");
    const runtime_common = L.of(policy, "src/runtime/common/types.zig");
    const compiler = L.of(policy, "src/compiler/frontend.zig");
    const ir = L.of(policy, "src/compiler/ir/passes.zig");
    const wasi = L.of(policy, "src/wasi/wasi.zig");
    const component = L.of(policy, "src/component/executor.zig");
    try std.testing.expectEqualStrings("cli", policy.name(L.of(policy, "src/compiler/main.zig")));
    try std.testing.expectEqualStrings("compiler-codegen", policy.name(L.of(policy, "src/compiler/codegen_cache.zig")));
    try std.testing.expectEqualStrings("entry", policy.name(L.of(policy, "src/aot_native.zig")));
    try std.testing.expectEqualStrings("cli", policy.name(L.of(policy, "src/main.zig")));
    try std.testing.expectEqualStrings("config", policy.name(L.of(policy, "src/config.zig")));
    try std.testing.expectEqual(@as(?usize, null), policy.classify("src/new_subsystem/module.zig"));

    // Cross-architecture backends are siblings and may not import each other.
    try std.testing.expect(!policy.mayImport(aarch64, x86_64));
    try std.testing.expect(!policy.mayImport(x86_64, aarch64));
    try std.testing.expect(policy.mayImport(aarch64, ir));
    // The runtime never depends on the compiler or the component model.
    try std.testing.expect(!policy.mayImport(runtime_aot, compiler));
    try std.testing.expect(!policy.mayImport(runtime_aot, ir));
    try std.testing.expect(!policy.mayImport(runtime_common, wasi));
    try std.testing.expect(!policy.mayImport(wasi, component));
    try std.testing.expect(!policy.mayImport(ir, runtime_common));
    // Permission is transitive up the stack.
    try std.testing.expect(policy.mayImport(component, runtime_common));
    try std.testing.expect(policy.mayImport(compiler, runtime_aot));
    try std.testing.expect(policy.mayImport(x86_64, runtime_aot));
}

test "policy validation rejects cycles, unknown dependencies and shared patterns" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    try std.testing.expectError(error.InvalidPolicy, Policy.init(allocator, &.{
        .{ .name = "a", .paths = &.{"src/a/"}, .deps = &.{"b"} },
        .{ .name = "b", .paths = &.{"src/b/"}, .deps = &.{"a"} },
    }));
    try std.testing.expectError(error.InvalidPolicy, Policy.init(allocator, &.{
        .{ .name = "a", .paths = &.{"src/a/"}, .deps = &.{"missing"} },
    }));
    try std.testing.expectError(error.InvalidPolicy, Policy.init(allocator, &.{
        .{ .name = "a", .paths = &.{"src/a/"}, .deps = &.{} },
        .{ .name = "b", .paths = &.{"src/a/"}, .deps = &.{} },
    }));
}

test "pattern matching prefers the most specific owner" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const policy = try Policy.init(arena.allocator(), &.{
        .{ .name = "top", .paths = &.{"src/*"}, .deps = &.{"dir"} },
        .{ .name = "dir", .paths = &.{"src/dir/"}, .deps = &.{} },
        .{ .name = "file", .paths = &.{"src/dir/special.zig"}, .deps = &.{} },
    });
    try std.testing.expectEqual(@as(?usize, 0), policy.classify("src/main.zig"));
    try std.testing.expectEqual(@as(?usize, 1), policy.classify("src/dir/a.zig"));
    try std.testing.expectEqual(@as(?usize, 1), policy.classify("src/dir/nested/b.zig"));
    try std.testing.expectEqual(@as(?usize, 2), policy.classify("src/dir/special.zig"));
    try std.testing.expectEqual(@as(?usize, null), policy.classify("src/other/c.zig"));
}

test "extract imports ignores comments and strings and marks test blocks" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const source =
        \\//! `@import("doc_comment.zig")` is documentation only.
        \\const std = @import("std");
        \\const a = @import("a.zig"); // @import("trailing.zig")
        \\const text = "@import(\"string.zig\")";
        \\const multiline =
        \\    \\@import("multiline.zig")
        \\;
        \\const S = struct {
        \\    test "nested" { _ = @import("nested_test.zig"); }
        \\};
        \\test "named" {
        \\    if (true) { _ = @import("test_only.zig"); }
        \\    _ = @import("test_tail.zig");
        \\}
        \\test {
        \\    _ = @import("anonymous_test.zig");
        \\}
        \\fn f() void { _ = @import("b\x2ezig"); }
        \\
    ;
    const imports = try extractImports(arena.allocator(), source);
    const expected = [_]Import{
        .{ .spec = "std", .line = 2, .test_only = false },
        .{ .spec = "a.zig", .line = 3, .test_only = false },
        .{ .spec = "nested_test.zig", .line = 9, .test_only = true },
        .{ .spec = "test_only.zig", .line = 12, .test_only = true },
        .{ .spec = "test_tail.zig", .line = 13, .test_only = true },
        .{ .spec = "anonymous_test.zig", .line = 16, .test_only = true },
        .{ .spec = "b.zig", .line = 18, .test_only = false },
    };
    try std.testing.expectEqual(expected.len, imports.len);
    for (expected, imports) |want, got| {
        try std.testing.expectEqualStrings(want.spec, got.spec);
        try std.testing.expectEqual(want.line, got.line);
        try std.testing.expectEqual(want.test_only, got.test_only);
    }
}

test "resolve normalizes relative paths" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    try std.testing.expectEqualStrings("src/wasi/thread_manager.zig", (try resolvePath(allocator, "src/runtime/common/types.zig", "../../wasi/thread_manager.zig")).?);
    try std.testing.expectEqualStrings("src/runtime/aot/loader.zig", (try resolvePath(allocator, "src/runtime/aot/runtime.zig", "./loader.zig")).?);
    try std.testing.expectEqualStrings("src/config.zig", (try resolvePath(allocator, "src/main.zig", "config.zig")).?);
    try std.testing.expectEqual(@as(?[]const u8, null), try resolvePath(allocator, "src/main.zig", "../../escape.zig"));
}

test "unregistered build aliases cannot silently hide source dependencies" {
    try std.testing.expectError(error.UnregisteredModule, resolveNamedModule("compiler-alias"));
    for ([_][]const u8{ "std", "config", "tls", "temp_root", "native_fixture" }) |name| {
        try std.testing.expectEqual(0, (try resolveNamedModule(name)).len);
    }
    try std.testing.expectEqualStrings("src/root.zig", (try resolveNamedModule("wamr"))[0]);
    const guest = try resolveNamedModule("guest");
    try std.testing.expectEqual(2, guest.len);
    try std.testing.expectEqualStrings("src/jit_native.zig", guest[0]);
    try std.testing.expectEqualStrings("src/jit_compare_native.zig", guest[1]);
}

test "closure search reports the import chain to a forbidden file" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var graph: Graph = .empty;
    const edges = [_][2][]const u8{
        .{ "src/aot_native.zig", "src/api/aot.zig" },
        .{ "src/api/aot.zig", "src/runtime/aot/trap_jmp.zig" },
        .{ "src/runtime/aot/trap_jmp.zig", "src/api/aot.zig" },
        .{ "src/api/jit.zig", "src/compiler/control.zig" },
    };
    for (edges) |edge| {
        const entry = try graph.getOrPut(allocator, edge[0]);
        if (!entry.found_existing) entry.value_ptr.* = .empty;
        try entry.value_ptr.append(allocator, edge[1]);
    }
    try std.testing.expectEqual(@as(?[]const []const u8, null), try findForbiddenPath(allocator, &graph, "src/aot_native.zig", "src/compiler/"));

    try graph.getPtr("src/api/aot.zig").?.append(allocator, "src/api/jit.zig");
    const chain = (try findForbiddenPath(allocator, &graph, "src/aot_native.zig", "src/compiler/")).?;
    const want = [_][]const u8{ "src/aot_native.zig", "src/api/aot.zig", "src/api/jit.zig", "src/compiler/control.zig" };
    try std.testing.expectEqual(want.len, chain.len);
    for (want, chain) |w, c| try std.testing.expectEqualStrings(w, c);
}

test "baseline rejects new violations and stale entries" {
    const baseline = "# header\nsrc/a.zig\tsrc/b.zig\n";
    const one = [_][]const u8{"src/a.zig\tsrc/b.zig"};
    const two = [_][]const u8{ one[0], "src/c.zig\tsrc/d.zig" };
    try std.testing.expect(try checkBaseline(std.testing.allocator, &one, baseline));
    try std.testing.expect(!try checkBaseline(std.testing.allocator, &two, baseline));
    try std.testing.expect(!try checkBaseline(std.testing.allocator, &.{}, baseline));
}
