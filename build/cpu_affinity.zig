const std = @import("std");

pub const Options = struct {
    wamr: *std.Build.Step.Compile,
    /// Compiles the probe, when `wamr` runs precompiled code.
    wamrc: ?*std.Build.Step.Compile,
    /// `wamr` accepts the .wasm file itself (interpreter or JIT).
    run_wasm: bool,
    guest_threads: u8,
    timeout_seconds: []const u8,
    /// `run_bounded.zig`, so a hang fails instead of blocking.
    bounded_runner: *std.Build.Step.Compile,
};

/// Check that `wamr run` leaves all of its threads on the CPUs the process was
/// started with.
pub fn addTests(b: *std.Build, steps: []const *std.Build.Step, options: Options) void {
    if (b.graph.host.result.os.tag != .linux) return;
    const probe = b.path("tests/wasi-threads/affinity-probe.wasm");
    const driver = b.addExecutable(.{
        .name = "cpu-affinity",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/wasi-threads/cpu_affinity.zig"),
            .target = b.graph.host,
            .optimize = .safe,
        }),
    });
    var guests: [2]std.Build.LazyPath = undefined;
    var count: usize = 0;
    if (options.run_wasm) {
        guests[count] = probe;
        count += 1;
    }
    if (options.wamrc) |wamrc| {
        const compile = b.addRunArtifact(wamrc);
        compile.addArgs(&.{ "compile", "-o" });
        guests[count] = compile.addOutputFileArg("affinity-probe.cwasm");
        compile.addFileArg(probe);
        count += 1;
    }
    for (guests[0..count]) |guest| {
        const run = b.addRunArtifact(options.bounded_runner);
        run.addArg(options.timeout_seconds);
        run.addArtifactArg(driver);
        run.addArg(b.fmt("{d}", .{options.guest_threads}));
        run.addArtifactArg(options.wamr);
        run.addArg("run");
        run.addFileArg(guest);
        run.expectExitCode(0);
        for (steps) |step| step.dependOn(&run.step);
    }
}
