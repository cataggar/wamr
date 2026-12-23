//! The `--jobs` option of the `wamrc` subcommands that compile.

const std = @import("std");
const parallel = @import("wamr").parallel;

/// `wamrc` is the only caller of the compiler that starts threads by default.
pub fn default() u32 {
    return parallel.defaultJobs();
}

/// If `args[i.*]` is the option, store its value in `jobs` and step over it.
/// Exits on a malformed value.
pub fn parse(args: []const []const u8, i: *usize, jobs: *u32) bool {
    const inline_prefix = "--jobs=";
    const text = if (std.mem.startsWith(u8, args[i.*], inline_prefix))
        args[i.*][inline_prefix.len..]
    else if (std.mem.eql(u8, args[i.*], "--jobs")) next: {
        i.* += 1;
        break :next if (i.* < args.len) args[i.*] else "";
    } else return false;
    jobs.* = parseCount(text) orelse {
        std.debug.print("error: --jobs needs a thread count of at least 1, not '{s}'\n", .{text});
        std.process.exit(1);
    };
    return true;
}

fn parseCount(text: []const u8) ?u32 {
    const count = std.fmt.parseInt(u32, text, 10) catch return null;
    return if (count == 0) null else count;
}

test "parse accepts both spellings and leaves other options alone" {
    const args = [_][]const u8{ "-O0", "--jobs", "3", "--jobs=12", "--jobsX" };
    var jobs: u32 = 1;
    var i: usize = 0;
    try std.testing.expect(!parse(&args, &i, &jobs));
    i = 1;
    try std.testing.expect(parse(&args, &i, &jobs));
    try std.testing.expectEqual(2, i);
    try std.testing.expectEqual(3, jobs);
    i = 3;
    try std.testing.expect(parse(&args, &i, &jobs));
    try std.testing.expectEqual(3, i);
    try std.testing.expectEqual(12, jobs);
    i = 4;
    try std.testing.expect(!parse(&args, &i, &jobs));
    for ([_][]const u8{ "", "0", "-1", "x", "4294967296" }) |bad| try std.testing.expectEqual(null, parseCount(bad));
}
