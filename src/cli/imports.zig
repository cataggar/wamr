//! Reports a core module that `wamr run` cannot instantiate.

const std = @import("std");

/// `not_linked` is the import to name if the module was refused because of one.
/// Returns the exit code.
pub fn reportFailure(err: anyerror, not_linked: anytype) u8 {
    switch (err) {
        error.MemoryLimitExceeded => std.debug.print("error: memory limit exceeded\n", .{}),
        error.TableLimitExceeded => std.debug.print("error: table element limit exceeded\n", .{}),
        else => {
            if (err == error.ImportResolutionFailed) if (not_linked) |unresolved| return reportUnresolved(unresolved);
            std.debug.print("Error: failed to instantiate core module: {s}\n", .{@errorName(err)});
        },
    }
    return 1;
}

/// Name an import that nothing was linked to. Returns the exit code.
pub fn reportUnresolved(unresolved: anytype) u8 {
    std.debug.print("Error: failed to instantiate core module: {f}\n", .{unresolved});
    return 1;
}
