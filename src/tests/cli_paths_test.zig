//! Preview 1 path functions through the `wamr` command line, in the
//! interpreter or JIT (`.wasm`) and in AOT (`.cwasm` from `wamrc`): paths
//! that leave the `--map-dir` directory fail with `perm` (63), paths that
//! stay inside work, and a directory swapped for a link to its parent while
//! the guest opens files never exposes a file outside.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const wabt = @import("wabt");

const testing = std.testing;
const io = testing.io;
const Dir = std.Io.Dir;

const can_exec_aot = switch (builtin.cpu.arch) {
    .x86_64, .aarch64 => true,
    else => false,
};

/// Each export returns the errno; `open` returns 1000 plus the first byte
/// read, `race` the counts of files read outside, refusals and files read
/// inside, as outside * 1000000 + refused * 1000 + inside, the last two at
/// most 999.
const module_head =
    \\(module
    \\  (import "wasi_snapshot_preview1" "path_open" (func $open (param i32 i32 i32 i32 i32 i64 i64 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "path_filestat_get" (func $stat (param i32 i32 i32 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "path_filestat_set_times" (func $utimes (param i32 i32 i32 i32 i64 i64 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "path_create_directory" (func $mkdir (param i32 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "path_remove_directory" (func $rmdir (param i32 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "path_unlink_file" (func $unlink (param i32 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "path_link" (func $link (param i32 i32 i32 i32 i32 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "path_rename" (func $rename (param i32 i32 i32 i32 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "path_symlink" (func $symlink (param i32 i32 i32 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "path_readlink" (func $readlink (param i32 i32 i32 i32 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "fd_read" (func $read (param i32 i32 i32 i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "fd_close" (func $close (param i32) (result i32)))
    \\  (import "wasi_snapshot_preview1" "clock_time_get" (func $clock (param i32 i64 i32) (result i32)))
    \\  (memory (export "memory") 1)
    \\  (func $first_byte (param $fd i32) (result i32)
    \\    (i32.store (i32.const 60008) (i32.const 60032))
    \\    (i32.store (i32.const 60012) (i32.const 1))
    \\    (i32.store8 (i32.const 60032) (i32.const 0))
    \\    (drop (call $read (local.get $fd) (i32.const 60008) (i32.const 1) (i32.const 60016)))
    \\    (drop (call $close (local.get $fd)))
    \\    (i32.load8_u (i32.const 60032)))
    \\  (func (export "open") (param $p i32) (param $n i32) (param $follow i32) (param $oflags i32) (result i32) (local $r i32)
    \\    (local.set $r (call $open (i32.const 3) (local.get $follow) (local.get $p) (local.get $n) (local.get $oflags) (i64.const 0) (i64.const 0) (i32.const 0) (i32.const 60000)))
    \\    (if (result i32) (local.get $r) (then (local.get $r))
    \\      (else (i32.add (i32.const 1000) (call $first_byte (i32.load (i32.const 60000)))))))
    \\  (func (export "stat") (param $p i32) (param $n i32) (param $follow i32) (result i32)
    \\    (call $stat (i32.const 3) (local.get $follow) (local.get $p) (local.get $n) (i32.const 60100)))
    \\  (func (export "utimes") (param $p i32) (param $n i32) (param $follow i32) (result i32)
    \\    (call $utimes (i32.const 3) (local.get $follow) (local.get $p) (local.get $n) (i64.const 0) (i64.const 0) (i32.const 10)))
    \\  (func (export "mkdir") (param $p i32) (param $n i32) (result i32) (call $mkdir (i32.const 3) (local.get $p) (local.get $n)))
    \\  (func (export "rmdir") (param $p i32) (param $n i32) (result i32) (call $rmdir (i32.const 3) (local.get $p) (local.get $n)))
    \\  (func (export "unlink") (param $p i32) (param $n i32) (result i32) (call $unlink (i32.const 3) (local.get $p) (local.get $n)))
    \\  (func (export "readlink") (param $p i32) (param $n i32) (result i32)
    \\    (call $readlink (i32.const 3) (local.get $p) (local.get $n) (i32.const 60200) (i32.const 256) (i32.const 60016)))
    \\  (func (export "rename") (param $p i32) (param $n i32) (param $q i32) (param $m i32) (result i32)
    \\    (call $rename (i32.const 3) (local.get $p) (local.get $n) (i32.const 3) (local.get $q) (local.get $m)))
    \\  (func (export "link") (param $p i32) (param $n i32) (param $q i32) (param $m i32) (param $follow i32) (result i32)
    \\    (call $link (i32.const 3) (local.get $follow) (local.get $p) (local.get $n) (i32.const 3) (local.get $q) (local.get $m)))
    \\  (func (export "symlink") (param $p i32) (param $n i32) (param $q i32) (param $m i32) (result i32)
    \\    (call $symlink (local.get $p) (local.get $n) (i32.const 3) (local.get $q) (local.get $m)))
    \\  (func (export "race") (param $p i32) (param $n i32) (result i32)
    \\    (local $end i64) (local $r i32) (local $b i32) (local $out i32) (local $no i32) (local $in i32)
    \\    (drop (call $clock (i32.const 1) (i64.const 0) (i32.const 60300)))
    \\    (local.set $end (i64.add (i64.load (i32.const 60300)) (i64.const 500000000)))
    \\    (loop $again
    \\      (local.set $r (call $open (i32.const 3) (i32.const 1) (local.get $p) (local.get $n) (i32.const 0) (i64.const 0) (i64.const 0) (i32.const 0) (i32.const 60000)))
    \\      (if (i32.eqz (local.get $r))
    \\        (then
    \\          (local.set $b (call $first_byte (i32.load (i32.const 60000))))
    \\          (if (i32.eq (local.get $b) (i32.const 79)) (then (local.set $out (i32.add (local.get $out) (i32.const 1)))))
    \\          (if (i32.eq (local.get $b) (i32.const 73)) (then (local.set $in (i32.add (local.get $in) (i32.const 1)))))))
    \\      (if (i32.eq (local.get $r) (i32.const 63)) (then (local.set $no (i32.add (local.get $no) (i32.const 1)))))
    \\      (drop (call $clock (i32.const 1) (i64.const 0) (i32.const 60300)))
    \\      (br_if $again (i64.lt_u (i64.load (i32.const 60300)) (local.get $end))))
    \\    (i32.add (i32.mul (local.get $out) (i32.const 1000000))
    \\      (i32.add (i32.mul (select (local.get $no) (i32.const 999) (i32.lt_u (local.get $no) (i32.const 999))) (i32.const 1000))
    \\        (select (local.get $in) (i32.const 999) (i32.lt_u (local.get $in) (i32.const 999))))))
    \\
;

/// Paths the cases use, placed in a data segment at offset 0.
const strings = [_][]const u8{
    "../secret.txt", "up/secret.txt",  "sub/par/../secret.txt", "abs/etc",   "sib/o.txt",
    "/etc",          "sub/esc",        "up",                    "up/other",  "in.txt",
    "stolen",        "hl",             "x",                     "dangleout", "a/../in.txt",
    "ok/x.txt",      "sub/back",       "swap/t.txt",            "up/pre/up", "..",
    "gup",           "gup/secret.txt",
};

fn ref(comptime s: []const u8) []const u8 {
    @setEvalBranchQuota(100_000);
    comptime var off: usize = 0;
    inline for (strings) |t| {
        if (comptime std.mem.eql(u8, s, t)) return std.fmt.comptimePrint("{d},{d}", .{ off, t.len });
        off += t.len;
    }
    @compileError("unknown path " ++ s);
}

fn buildModule(allocator: std.mem.Allocator) ![]u8 {
    var wat: std.ArrayListUnmanaged(u8) = .empty;
    defer wat.deinit(allocator);
    try wat.appendSlice(allocator, module_head);
    try wat.appendSlice(allocator, "  (data (i32.const 0) \"");
    for (strings) |s| try wat.appendSlice(allocator, s);
    try wat.appendSlice(allocator, "\"))\n");
    var module = try wabt.text.Parser.parseModule(allocator, wat.items);
    defer module.deinit();
    return wabt.binary.writer.writeModule(allocator, &module);
}

const Case = struct { invoke: []const u8, want: []const u8 };

/// Paths that leave the directory: `..`, a link to the parent first and in
/// the middle, an absolute link, a link to a sibling and an absolute name.
const leaving = .{ "../secret.txt", "up/secret.txt", "sub/par/../secret.txt", "abs/etc", "sib/o.txt", "/etc" };

const cases = blk: {
    @setEvalBranchQuota(1_000_000);
    var list: []const Case = &.{};
    for (leaving) |p| list = list ++ &[_]Case{
        .{ .invoke = "open=" ++ ref(p) ++ ",1,0", .want = "63" },
        .{ .invoke = "open=" ++ ref(p) ++ ",0,1", .want = "63" },
        .{ .invoke = "stat=" ++ ref(p) ++ ",0", .want = "63" },
        .{ .invoke = "mkdir=" ++ ref(p), .want = "63" },
        .{ .invoke = "unlink=" ++ ref(p), .want = "63" },
        .{ .invoke = "rmdir=" ++ ref(p), .want = "63" },
        .{ .invoke = "readlink=" ++ ref(p), .want = "63" },
        .{ .invoke = "rename=" ++ ref(p) ++ "," ++ ref("stolen"), .want = "63" },
        .{ .invoke = "rename=" ++ ref("in.txt") ++ "," ++ ref(p), .want = "63" },
        .{ .invoke = "link=" ++ ref(p) ++ "," ++ ref("hl") ++ ",0", .want = "63" },
        .{ .invoke = "link=" ++ ref("in.txt") ++ "," ++ ref(p) ++ ",0", .want = "63" },
        .{ .invoke = "symlink=" ++ ref("x") ++ "," ++ ref(p), .want = "63" },
    };
    // A link that leaves as the last component, when it is followed.
    for (.{ "up", "sub/esc" }) |p| list = list ++ &[_]Case{
        .{ .invoke = "open=" ++ ref(p) ++ ",1,0", .want = "63" },
        .{ .invoke = "stat=" ++ ref(p) ++ ",1", .want = "63" },
        .{ .invoke = "link=" ++ ref(p) ++ "," ++ ref("hl") ++ ",1", .want = "63" },
    };
    break :blk list ++ &[_]Case{
        .{ .invoke = "rmdir=" ++ ref("up/other"), .want = "63" },
        .{ .invoke = "readlink=" ++ ref("up/pre/up"), .want = "63" },
        .{ .invoke = "stat=" ++ ref("..") ++ ",0", .want = "63" },
        .{ .invoke = "open=" ++ ref("dangleout") ++ ",1,1", .want = "63" },
        .{ .invoke = "open=" ++ ref("dangleout") ++ ",0,1", .want = "32" },
        .{ .invoke = "symlink=" ++ ref("/etc") ++ "," ++ ref("x"), .want = "63" },
        // Paths and links that stay inside: 1073 is 'I', 1083 is 'S'.
        .{ .invoke = "open=" ++ ref("a/../in.txt") ++ ",1,0", .want = "1073" },
        .{ .invoke = "open=" ++ ref("ok/x.txt") ++ ",0,0", .want = "1083" },
        .{ .invoke = "open=" ++ ref("sub/back") ++ ",1,0", .want = "1073" },
        .{ .invoke = "stat=" ++ ref("sub/esc") ++ ",0", .want = "0" },
        .{ .invoke = "readlink=" ++ ref("sub/esc"), .want = "0" },
    } ++ if (builtin.os.tag == .linux) &[_]Case{
        .{ .invoke = "utimes=" ++ ref("up/secret.txt") ++ ",0", .want = "63" },
        .{ .invoke = "utimes=" ++ ref("sub/esc") ++ ",1", .want = "63" },
        .{ .invoke = "utimes=" ++ ref("sub/back") ++ ",1", .want = "0" },
    } else &[_]Case{};
};

fn run(allocator: std.mem.Allocator, argv: []const []const u8) ![]u8 {
    const res = try std.process.run(allocator, io, .{
        .argv = argv,
        .stdout_limit = .limited(4096),
        .stderr_limit = .limited(64 * 1024),
    });
    defer allocator.free(res.stderr);
    errdefer allocator.free(res.stdout);
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("{s} {s}: {any}\n{s}\n", .{ argv[0], argv[argv.len - 2], res.term, res.stderr });
        return error.CommandFailed;
    }
    return res.stdout;
}

/// root/secret.txt, root/other, and root/pre for `--map-dir`.
fn makeTree(root: Dir) !void {
    try root.writeFile(io, .{ .sub_path = "secret.txt", .data = "OUTSIDE" });
    try root.writeFile(io, .{ .sub_path = "t.txt", .data = "OUTSIDE" });
    try root.createDirPath(io, "other");
    try root.writeFile(io, .{ .sub_path = "other/o.txt", .data = "OTHER" });
    try root.createDirPath(io, "pre/sub");
    try root.createDirPath(io, "pre/a");
    try root.createDirPath(io, "pre/swap");
    try root.writeFile(io, .{ .sub_path = "pre/in.txt", .data = "INSIDE" });
    try root.writeFile(io, .{ .sub_path = "pre/sub/x.txt", .data = "SUBX" });
    try root.writeFile(io, .{ .sub_path = "pre/swap/t.txt", .data = "IN" });
    const pre = try root.openDir(io, "pre", .{});
    defer pre.close(io);
    for ([_][2][]const u8{
        .{ "..", "up" },                .{ "/", "abs" },                    .{ "sub", "ok" },
        .{ "../in.txt", "sub/back" },   .{ "../../secret.txt", "sub/esc" }, .{ "..", "sub/par" },
        .{ "../newfile", "dangleout" }, .{ "../other", "sib" },             .{ "..", "link" },
    }) |l| try pre.symLink(io, l[0], l[1], .{});
}

fn expectOutsideIntact(root: Dir) !void {
    var buf: [16]u8 = undefined;
    try testing.expectEqualStrings("OUTSIDE", try root.readFile(io, "secret.txt", &buf));
    for ([_][]const u8{ "newfile", "stolen", "hl", "x", "other/planted" }) |p| {
        try testing.expectError(error.FileNotFound, root.statFile(io, p, .{ .follow_symlinks = false }));
    }
    _ = try root.statFile(io, "other", .{});
}

test "cli paths: preview1 functions stay inside --map-dir" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const allocator = testing.allocator;
    const cwd = Dir.cwd();
    var env_map = try testing.environ.createMap(allocator);
    defer env_map.deinit();
    const wamr_bin = env_map.get("WAMR_BIN") orelse return error.SkipZigTest;
    const wamrc_bin = env_map.get("WAMRC_BIN") orelse return error.SkipZigTest;

    const base = ".zig-cache/cli-paths";
    cwd.deleteTree(io, base) catch {};
    try cwd.createDirPath(io, base);
    defer cwd.deleteTree(io, base) catch {};
    const wasm = try buildModule(allocator);
    defer allocator.free(wasm);
    try cwd.writeFile(io, .{ .sub_path = base ++ "/paths.wasm", .data = wasm });

    var artifacts: [2][]const u8 = undefined;
    var count: usize = 0;
    if (wamr.config.jit or (wamr.config.interp and !wamr.config.aot)) {
        artifacts[count] = base ++ "/paths.wasm";
        count += 1;
    }
    if (wamr.config.aot and can_exec_aot) {
        const out = try run(allocator, &.{ wamrc_bin, "compile", base ++ "/paths.wasm", "-o", base ++ "/paths.cwasm" });
        allocator.free(out);
        artifacts[count] = base ++ "/paths.cwasm";
        count += 1;
    }

    for (artifacts[0..count]) |artifact| {
        const tree_path = base ++ "/tree";
        cwd.deleteTree(io, tree_path) catch {};
        try cwd.createDirPath(io, tree_path);
        const root = try cwd.openDir(io, tree_path, .{});
        defer root.close(io);
        makeTree(root) catch return error.SkipZigTest;
        const map = tree_path ++ "/pre::/pre";

        for (cases) |c| {
            const out = try run(allocator, &.{ wamr_bin, "run", "--map-dir", map, "--invoke", c.invoke, artifact });
            defer allocator.free(out);
            const got = std.mem.trimEnd(u8, out, "\n");
            if (!std.mem.eql(u8, got, c.want)) std.debug.print("{s} {s}: {s}, expected {s}\n", .{ artifact, c.invoke, got, c.want });
            try testing.expectEqualStrings(c.want, got);
        }
        // Links the guest makes are followed only inside.
        {
            const out = try run(allocator, &.{ wamr_bin, "run", "--map-dir", map, "--invoke", comptime "symlink=" ++ ref("..") ++ "," ++ ref("gup"), artifact });
            defer allocator.free(out);
            try testing.expectEqualStrings("0\n", out);
            const out2 = try run(allocator, &.{ wamr_bin, "run", "--map-dir", map, "--invoke", comptime "open=" ++ ref("gup/secret.txt") ++ ",1,0", artifact });
            defer allocator.free(out2);
            try testing.expectEqualStrings("63\n", out2);
        }
        try expectOutsideIntact(root);

        // pre/swap is a directory holding t.txt ("IN") or a link to `..`,
        // whose t.txt is outside, while the guest opens swap/t.txt.
        const pre = try root.openDir(io, "pre", .{});
        defer pre.close(io);
        var stop = std.atomic.Value(bool).init(false);
        const swapper = try std.Thread.spawn(.{}, struct {
            fn loop(d: Dir, flag: *std.atomic.Value(bool)) void {
                while (!flag.load(.monotonic)) {
                    d.rename("swap", d, "hold", io) catch {};
                    d.rename("link", d, "swap", io) catch {};
                    d.rename("swap", d, "link", io) catch {};
                    d.rename("hold", d, "swap", io) catch {};
                }
            }
        }.loop, .{ pre, &stop });
        const out = run(allocator, &.{ wamr_bin, "run", "--map-dir", map, "--invoke", comptime "race=" ++ ref("swap/t.txt"), artifact });
        stop.store(true, .monotonic);
        swapper.join();
        const result = try out;
        defer allocator.free(result);
        const counts = try std.fmt.parseInt(u32, std.mem.trimEnd(u8, result, "\n"), 10);
        if (counts / 1000000 != 0 or counts % 1000 == 0) std.debug.print("{s} race: {d}\n", .{ artifact, counts });
        try testing.expectEqual(@as(u32, 0), counts / 1000000);
        try testing.expect(counts % 1000 > 0);
        try testing.expect(counts / 1000 % 1000 > 0);
    }
}
