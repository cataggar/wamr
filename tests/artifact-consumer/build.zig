const std = @import("std");

pub fn build(b: *std.Build) void {
    const zamr = b.dependency("zamr", .{
        .target = b.standardTargetOptions(.{}),
        .optimize = b.standardOptimizeOption(.{}),
    });

    if (zamr.artifact("zamr").kind != .lib)
        @panic("zamr artifact must resolve to the library");
    if (zamr.artifact("zamr-exe").kind != .exe)
        @panic("zamr-exe artifact must resolve to the executable");
}
