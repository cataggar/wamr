//! Checks that a command and all of its threads keep the CPU affinity the
//! command was started with.
//!
//! Usage: cpu-affinity <guest-threads> <exe> [args...]
//!
//! The command runs `affinity-probe.wasm`: it writes one byte for each guest
//! thread that runs and exits at the end of its standard input.

const std = @import("std");

pub fn main(init: std.process.Init) !u8 {
    const io = init.io;
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len < 3) {
        std.debug.print("usage: cpu-affinity <guest-threads> <exe> [args...]\n", .{});
        return 2;
    }
    const guest_threads = try std.fmt.parseInt(usize, args[1], 10);
    const own = try allowedCpus(allocator, io, "/proc/self/status");

    var child = try std.process.spawn(io, .{ .argv = args[2..], .stdin = .pipe, .stdout = .pipe });
    errdefer child.kill(io);

    for (0..guest_threads) |running| {
        var byte: [1]u8 = undefined;
        if (try std.posix.read(child.stdout.?.handle, &byte) == 0) {
            std.debug.print("cpu-affinity: {d} of {d} guest threads ran\n", .{ running, guest_threads });
            return 1;
        }
    }

    var changed: usize = 0;
    const tasks = try std.fmt.allocPrint(allocator, "/proc/{d}/task", .{child.id.?});
    var dir = try std.Io.Dir.cwd().openDir(io, tasks, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |task| {
        const status = try std.fmt.allocPrint(allocator, "{s}/{s}/status", .{ tasks, task.name });
        const cpus = try allowedCpus(allocator, io, status);
        if (std.mem.eql(u8, own, cpus)) continue;
        std.debug.print("cpu-affinity: started on CPUs {s}, a thread is bound to {s}\n", .{ own, cpus });
        changed += 1;
    }

    child.stdin.?.close(io);
    child.stdin = null;
    const term = try child.wait(io);
    if (!std.meta.eql(term, .{ .exited = 0 })) {
        std.debug.print("cpu-affinity: the command ended with {any}\n", .{term});
        return 1;
    }
    return @intFromBool(changed != 0);
}

fn allowedCpus(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    // Files in /proc report the size 0, so read until the end.
    const text = try allocator.alloc(u8, 64 * 1024);
    var len: usize = 0;
    while (true) {
        const n = try std.posix.read(file.handle, text[len..]);
        if (n == 0) break;
        len += n;
    }
    var lines = std.mem.tokenizeScalar(u8, text[0..len], '\n');
    while (lines.next()) |line| {
        const label = "Cpus_allowed_list:";
        if (std.mem.startsWith(u8, line, label)) return std.mem.trim(u8, line[label.len..], " \t");
    }
    return error.NoAffinity;
}
