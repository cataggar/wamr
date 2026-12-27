const std = @import("std");
const threads_feature = @import("src/threads_feature.zig");
pub const component_embed = @import("build/component_embed.zig");

const fuzz_seed_wasms = [_][]const u8{
    "diamond_call_indirect_then_load.wasm",
    "loop_backedge_barrier.wasm",
    "loop_body_call.wasm",
    "triangle_store.wasm",
    "nested_ifs_mixed.wasm",
    "indirect_vs_direct_call.wasm",
    "atomic_barrier.wasm",
    "bulk_memory_barrier.wasm",
    "tail_call_barrier.wasm",
    "multi_memory_forwarding.wasm",
};

pub fn build(b: *std.Build) void {
    const profile = b.option(enum { hosted, @"unikraft-aot", @"unikraft-jit" }, "profile", "Build profile (default: hosted)") orelse .hosted;
    const target = b.standardTargetOptions(.{
        .default_target = if (profile != .hosted)
            .{ .cpu_arch = .x86_64, .os_tag = .freestanding, .abi = .none }
        else
            .{},
    });
    const optimize = b.standardOptimizeOption(.{});
    var wasi_module_options: std.Build.Module.CreateOptions = if (profile != .hosted)
        @import("build/native_aot.zig").moduleOptions(target, optimize)
    else
        .{ .target = target, .optimize = optimize };
    wasi_module_options.root_source_file = b.path("src/wasi/minimal.zig");
    const minimal_wasi_module = b.addModule("minimal-wasi", wasi_module_options);
    wasi_module_options.root_source_file = b.path("src/wasi/native_aot.zig");
    const native_wasi_module = b.addModule("native-wasi", wasi_module_options);
    native_wasi_module.addImport("minimal-wasi", minimal_wasi_module);
    if (profile == .@"unikraft-aot") {
        @import("build/native_aot.zig").build(b, target, optimize, minimal_wasi_module, native_wasi_module);
        return;
    }
    if (profile == .@"unikraft-jit") {
        @import("build/native_jit.zig").build(b, target, optimize);
        return;
    }

    const minimal_wasi_test_module = b.createModule(.{
        .root_source_file = b.path("tests/minimal_wasi.zig"),
        .target = target,
        .optimize = optimize,
    });
    minimal_wasi_test_module.addImport("minimal-wasi", minimal_wasi_module);
    const minimal_wasi_tests = b.addTest(.{ .root_module = minimal_wasi_test_module });
    const minimal_wasi_context_tests = b.addTest(.{ .root_module = minimal_wasi_module });
    const native_wasi_adapter_tests = b.addTest(.{ .root_module = native_wasi_module });
    const minimal_wasi_test_step = b.step("test-minimal-wasi", "Test standalone native WASI bindings");
    minimal_wasi_test_step.dependOn(&b.addRunArtifact(minimal_wasi_tests).step);
    minimal_wasi_test_step.dependOn(&b.addRunArtifact(minimal_wasi_context_tests).step);
    minimal_wasi_test_step.dependOn(&b.addRunArtifact(native_wasi_adapter_tests).step);

    const wasi_expectations_module = b.createModule(.{
        .root_source_file = b.path("src/tests/wasi_expectations.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    });
    const toml_dependency = b.dependency("toml", .{ .target = b.graph.host, .optimize = .safe });
    wasi_expectations_module.addImport("toml", toml_dependency.module("toml"));
    const wasi_expectations_tests = b.addTest(.{ .root_module = wasi_expectations_module });
    b.step("test-wasi-expectations", "Test WASI expectation-file parsing").dependOn(&b.addRunArtifact(wasi_expectations_tests).step);

    const wasi_process_module = b.createModule(.{
        .root_source_file = b.path("src/tests/wasi_fixture_process.zig"),
        .target = b.graph.host,
        .optimize = .safe,
        .link_libc = if (b.graph.host.result.os.tag == .linux) true else null,
    });
    wasi_process_module.addImport("process_control", b.createModule(.{
        .root_source_file = b.path("scripts/process_control.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    }));
    const wasi_process_tests = b.addTest(.{ .root_module = wasi_process_module });
    b.step("test-wasi-process", "Test WASI fixture subprocess streams and deadlines").dependOn(&b.addRunArtifact(wasi_process_tests).step);

    const wasi_execute_module = b.createModule(.{
        .root_source_file = b.path("src/tests/wasi_fixture_execute.zig"),
        .target = b.graph.host,
        .optimize = .safe,
        .link_libc = if (b.graph.host.result.os.tag == .linux or b.graph.host.result.os.tag == .macos) true else null,
    });
    wasi_execute_module.addImport("process_control", b.createModule(.{
        .root_source_file = b.path("scripts/process_control.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    }));
    const wasi_execute_tests = b.addTest(.{ .root_module = wasi_execute_module });
    b.step("test-wasi-execute", "Test WASI fixture operation execution").dependOn(&b.addRunArtifact(wasi_execute_tests).step);

    const wasi_meta_module = b.createModule(.{
        .root_source_file = b.path("src/tests/wasi_runtime_meta.zig"),
        .target = b.graph.host,
        .optimize = .safe,
        .link_libc = if (b.graph.host.result.os.tag == .linux) true else null,
    });
    wasi_meta_module.addImport("process_control", b.createModule(.{
        .root_source_file = b.path("scripts/process_control.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    }));
    const wasi_meta_tests = b.addTest(.{ .root_module = wasi_meta_module });
    b.step("test-wasi-runtime-meta", "Test WASI runtime metadata queries").dependOn(&b.addRunArtifact(wasi_meta_tests).step);

    const wasi_suite_module = b.createModule(.{
        .root_source_file = b.path("src/tests/wasi_fixture_suite_runner.zig"),
        .target = b.graph.host,
        .optimize = .safe,
        .link_libc = if (b.graph.host.result.os.tag == .linux or b.graph.host.result.os.tag == .macos) true else null,
    });
    wasi_suite_module.addImport("toml", toml_dependency.module("toml"));
    wasi_suite_module.addImport("process_control", b.createModule(.{
        .root_source_file = b.path("scripts/process_control.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    }));
    const wasi_suite_tests = b.addTest(.{ .root_module = wasi_suite_module });
    b.step("test-wasi-suite-runner", "Test WASI suite execution").dependOn(&b.addRunArtifact(wasi_suite_tests).step);

    const wasi_runner_module = b.createModule(.{
        .root_source_file = b.path("src/tests/wasi_runner_main.zig"),
        .target = b.graph.host,
        .optimize = .safe,
        .link_libc = if (b.graph.host.result.os.tag == .linux or b.graph.host.result.os.tag == .macos) true else null,
    });
    wasi_runner_module.addImport("toml", toml_dependency.module("toml"));
    wasi_runner_module.addImport("temp_root", b.createModule(.{
        .root_source_file = b.path("scripts/temp_root.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    }));
    wasi_runner_module.addImport("process_control", b.createModule(.{
        .root_source_file = b.path("scripts/process_control.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    }));
    const wasi_runner_exe = b.addExecutable(.{ .name = "wasi-suite-runner", .root_module = wasi_runner_module });
    const wasi_runner_tests = b.addTest(.{ .root_module = wasi_runner_module });
    b.step("test-wasi-runner-cli", "Test native WASI runner options")
        .dependOn(&b.addRunArtifact(wasi_runner_tests).step);
    b.step("build-wasi-suite-runner", "Build the experimental native WASI suite runner")
        .dependOn(&b.addInstallArtifact(wasi_runner_exe, .{}).step);

    if (b.graph.host.result.os.tag == .linux or b.graph.host.result.os.tag == .macos) {
        const simd_bench_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_simd.zig"),
            .target = b.graph.host,
            .optimize = .safe,
            .link_libc = true,
        });
        const simd_bench_exe = b.addExecutable(.{ .name = "bench-simd", .root_module = simd_bench_module });
        b.step("build-bench-simd", "Build the experimental native SIMD benchmark")
            .dependOn(&b.addInstallArtifact(simd_bench_exe, .{}).step);

        const coldstart_bench_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_coldstart.zig"),
            .target = b.graph.host,
            .optimize = .safe,
            .link_libc = true,
        });
        const coldstart_bench_exe = b.addExecutable(.{ .name = "bench-coldstart", .root_module = coldstart_bench_module });
        b.step("build-bench-coldstart", "Build the experimental native cold-start benchmark")
            .dependOn(&b.addInstallArtifact(coldstart_bench_exe, .{}).step);
        b.step("test-bench-coldstart", "Test the native cold-start benchmark")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = coldstart_bench_module })).step);

        const mutation_module = b.createModule(.{
            .root_source_file = b.path("scripts/mutation_run.zig"),
            .target = b.graph.host,
            .optimize = .safe,
            .link_libc = true,
        });
        const mutation_exe = b.addExecutable(.{ .name = "mutation-run", .root_module = mutation_module });
        b.step("build-mutation-run", "Build the experimental native mutation helper")
            .dependOn(&b.addInstallArtifact(mutation_exe, .{}).step);
        b.step("test-mutation-run", "Test the native mutation helper")
            .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mutation_module })).step);

        const wasi_p3_sample_launch_module = b.createModule(.{
            .root_source_file = b.path("scripts/wasi_p3_sample_launch.zig"),
            .target = b.graph.host,
            .optimize = .safe,
            .link_libc = true,
        });
        const wasi_p3_sample_launch_exe = b.addExecutable(.{
            .name = "wasi-p3-sample-launch",
            .root_module = wasi_p3_sample_launch_module,
        });
        const wasi_p3_profile_module = b.createModule(.{
            .root_source_file = b.path("scripts/wasi_p3_profile.zig"),
            .target = b.graph.host,
            .optimize = .safe,
            .link_libc = true,
        });
        const wasi_p3_profile_exe = b.addExecutable(.{
            .name = "wasi-p3-profile",
            .root_module = wasi_p3_profile_module,
        });
        const wasi_p3_profile_aggregate_module = b.createModule(.{
            .root_source_file = b.path("scripts/wasi_p3_profile_aggregate.zig"),
            .target = b.graph.host,
            .optimize = .safe,
        });
        const wasi_p3_profile_aggregate_exe = b.addExecutable(.{
            .name = "wasi-p3-profile-aggregate",
            .root_module = wasi_p3_profile_aggregate_module,
        });
        const build_wasi_p3_profile_step = b.step(
            "build-wasi-p3-profile",
            "Build native WASI P3 profiling and aggregation tools",
        );
        build_wasi_p3_profile_step.dependOn(&b.addInstallArtifact(wasi_runner_exe, .{}).step);
        build_wasi_p3_profile_step.dependOn(&b.addInstallArtifact(wasi_p3_sample_launch_exe, .{}).step);
        build_wasi_p3_profile_step.dependOn(&b.addInstallArtifact(wasi_p3_profile_exe, .{}).step);
        build_wasi_p3_profile_step.dependOn(&b.addInstallArtifact(wasi_p3_profile_aggregate_exe, .{}).step);
        const test_wasi_p3_profile_step = b.step(
            "test-wasi-p3-profile",
            "Test native WASI P3 profiling and aggregation tools",
        );
        test_wasi_p3_profile_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = wasi_p3_sample_launch_module })).step);
        test_wasi_p3_profile_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = wasi_p3_profile_module })).step);
        test_wasi_p3_profile_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = wasi_p3_profile_aggregate_module })).step);
    }

    const fuzz_reduce_module = b.createModule(.{
        .root_source_file = b.path("scripts/fuzz_reduce.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    });
    const fuzz_reduce_exe = b.addExecutable(.{ .name = "fuzz-reduce", .root_module = fuzz_reduce_module });
    const fuzz_reduce_runner = b.addRunArtifact(fuzz_reduce_exe);
    fuzz_reduce_runner.addArg("--repo-root");
    fuzz_reduce_runner.addDirectoryArg(b.path("."));
    fuzz_reduce_runner.addPassthruArgs();
    b.step("fuzz-reduce", "Reduce a fuzz reproducer with a native harness").dependOn(&fuzz_reduce_runner.step);
    b.step("test-fuzz-reduce", "Test fuzz reproducer reduction")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fuzz_reduce_module })).step);

    // Whether the selected target CPU can execute AOT code natively.
    // Test/bench binaries tied to native AOT support are only installed on
    // these arches so cross-compiled release builds for e.g. riscv64 don't
    // try to compile or run the AOT execution path.
    const target_arch = target.result.cpu.arch;
    const is_wasm_wasi_host = target.result.os.tag == .wasi and
        (target_arch == .wasm32 or target_arch == .wasm64);
    const aot_executable_target = switch (target_arch) {
        .x86_64, .aarch64 => true,
        else => false,
    };
    // Subset of `aot_executable_target` where the host-import trampoline
    // pool is supported. Mirrors `supports_pool` in
    // `src/runtime/aot/host_trampolines.zig:341`: Windows can't mmap RWX
    // pages the same way, and macOS aarch64 needs MAP_JIT +
    // `pthread_jit_write_protect_np` plumbing that isn't wired. The
    // canon-lower (aot) dispatcher path — and therefore any
    // component-importing-host-fn end-to-end test — needs this.
    const aot_trampoline_pool_target = aot_executable_target and
        target.result.os.tag != .windows and
        !(target.result.os.tag == .macos and target_arch == .aarch64);
    // codegen-bench emits x86-64 machine code but does not execute it. It can
    // run on the native AOT arches with a portable timer fallback.
    const bench_target = aot_executable_target;

    // ── Build flags ────────────────────────────────────────────────────
    const strip = b.option(bool, "strip", "Strip debug info from binaries") orelse false;
    const stack_protector = b.option(bool, "stack-protector", "Enable stack protector (requires libc)") orelse false;
    const link_libc = b.option(bool, "link-libc", "Link libc") orelse
        (stack_protector or target.result.os.tag == .wasi);
    const compiler_rt = b.option(
        bool,
        "compiler-rt",
        "Bundle compiler-rt into libzamr.a for non-Zig linkers (gcc/clang/rustc)",
    ) orelse false;
    const version_string = b.option([]const u8, "version", "Version string") orelse "dev";
    const ir_property_iterations = b.option(u32, "ir-property-iters", "IR optimizer property-test iterations per shape/pass") orelse 8;
    const benchmark_interp_fuel = b.option(
        u32,
        "benchmark-interp-fuel",
        "Interpreter fuel for long-running benchmark builds",
    ) orelse 100_000_000;

    // ── Feature flags ──────────────────────────────────────────────────
    const options = b.addOptions();
    options.addOption([]const u8, "version", version_string);
    options.addOption([]const u8, "compiler_source_digest", compilerSourceDigest(b));
    options.addOption(u32, "benchmark_interp_fuel", benchmark_interp_fuel);

    const interp = b.option(bool, "interp", "Enable interpreter") orelse true;
    options.addOption(bool, "interp", interp);

    const aot = b.option(bool, "aot", "Enable AOT support") orelse !is_wasm_wasi_host;
    options.addOption(bool, "aot", aot);

    const fast_interp = b.option(bool, "fast_interp", "Enable fast interpreter") orelse true;
    options.addOption(bool, "fast_interp", fast_interp);

    const jit = b.option(bool, "jit", "Enable the in-process JIT (compile+run a .wasm in one step, opt-in — see #852)") orelse false;
    options.addOption(bool, "jit", jit);

    // #862: lazy per-function on-demand compilation spike, layered on
    // top of -Djit=true. Off by default even when -Djit=true is set —
    // this is a narrow, leaf-functions-only prototype, not a general
    // feature (see docs/design/lazy-jit-spike.md).
    const lazy_jit = b.option(bool, "lazy_jit", "Enable the lazy-JIT leaf-function spike on top of -Djit=true (#862)") orelse false;
    options.addOption(bool, "lazy_jit", lazy_jit);

    const fast_jit = b.option(bool, "fast_jit", "Enable fast JIT") orelse false;
    options.addOption(bool, "fast_jit", fast_jit);

    const zamr_compiler = b.option(bool, "zamr_compiler", "Enable AOT compiler") orelse false;
    options.addOption(bool, "zamr_compiler", zamr_compiler);

    const libc_builtin = b.option(bool, "libc_builtin", "Enable built-in libc") orelse true;
    options.addOption(bool, "libc_builtin", libc_builtin);

    const libc_wasi = b.option(bool, "libc_wasi", "Enable WASI libc") orelse true;
    options.addOption(bool, "libc_wasi", libc_wasi);

    const simd = b.option(bool, "simd", "Enable SIMD support") orelse true;
    options.addOption(bool, "simd", simd);

    const ref_types = b.option(bool, "ref_types", "Enable reference types") orelse true;
    options.addOption(bool, "ref_types", ref_types);

    const multi_module = b.option(bool, "multi_module", "Enable multi-module") orelse false;
    options.addOption(bool, "multi_module", multi_module);

    const lib_pthread = b.option(bool, "lib_pthread", "Enable pthread library") orelse false;
    options.addOption(bool, "lib_pthread", lib_pthread);

    const lib_wasi_threads = b.option(bool, "lib_wasi_threads", "Enable Preview-1 WASI threads") orelse false;
    options.addOption(bool, "lib_wasi_threads", lib_wasi_threads);
    const benchmark_cancel_point_toggle = b.option(
        bool,
        "benchmark-cancel-point-toggle",
        "Allow the benchmark-only zamrc flag that suppresses AOT cancel points",
    ) orelse false;
    options.addOption(bool, "benchmark_cancel_point_toggle", benchmark_cancel_point_toggle);
    const benchmark_wasi_thread_manager_toggle = b.option(
        bool,
        "benchmark-wasi-thread-manager-toggle",
        "Allow the benchmark-only runtime flag that disables the WASI thread manager",
    ) orelse false;
    options.addOption(
        bool,
        "benchmark_wasi_thread_manager_toggle",
        benchmark_wasi_thread_manager_toggle,
    );

    const thread_mgr = (b.option(bool, "thread_mgr", "Enable thread manager") orelse false) or lib_wasi_threads;
    options.addOption(bool, "thread_mgr", thread_mgr);

    const debug_interp = b.option(bool, "debug_interp", "Enable interpreter debugging") orelse false;
    options.addOption(bool, "debug_interp", debug_interp);

    const bulk_memory = b.option(bool, "bulk_memory", "Enable bulk memory ops") orelse false;
    options.addOption(bool, "bulk_memory", bulk_memory);

    const shared_memory = (b.option(bool, "shared_memory", "Enable shared memory") orelse false) or lib_wasi_threads;
    options.addOption(bool, "shared_memory", shared_memory);

    const wasm_atomics = shared_memory or lib_wasi_threads;
    options.addOption(bool, "wasm_atomics", wasm_atomics);

    const heap_aux_stack_allocation = (b.option(bool, "heap_aux_stack_allocation", "Allocate auxiliary WASM stacks on the heap") orelse false) or lib_wasi_threads;
    options.addOption(bool, "heap_aux_stack_allocation", heap_aux_stack_allocation);

    const tail_call = b.option(bool, "tail_call", "Enable tail call") orelse false;
    options.addOption(bool, "tail_call", tail_call);

    const gc = b.option(bool, "gc", "Enable garbage collection") orelse false;
    options.addOption(bool, "gc", gc);

    const memory64 = b.option(bool, "memory64", "Enable memory64") orelse false;
    options.addOption(bool, "memory64", memory64);

    const multi_memory = b.option(bool, "multi_memory", "Enable multi-memory") orelse false;
    options.addOption(bool, "multi_memory", multi_memory);

    const exce_handling = b.option(bool, "exce_handling", "Enable exception handling") orelse false;
    options.addOption(bool, "exce_handling", exce_handling);

    const shared_heap = b.option(bool, "shared_heap", "Enable shared heap") orelse false;
    options.addOption(bool, "shared_heap", shared_heap);

    const wasi_nn = b.option(bool, "wasi_nn", "Enable WASI neural network") orelse false;
    options.addOption(bool, "wasi_nn", wasi_nn);

    const component_model = b.option(bool, "component_model", "Enable Component Model") orelse false;
    options.addOption(bool, "component_model", component_model);

    if (is_wasm_wasi_host) {
        if (!interp)
            std.debug.panic("wasm32-wasi host builds require the interpreter", .{});
        if (aot)
            std.debug.panic("wasm32-wasi host builds do not support the native AOT runtime", .{});
        if (jit or fast_jit or zamr_compiler)
            std.debug.panic("wasm32-wasi host builds do not support native code generation", .{});
        if (component_model)
            std.debug.panic("wasm32-wasi host builds do not support Component Model execution", .{});
        if (lib_pthread or lib_wasi_threads or thread_mgr or shared_memory)
            std.debug.panic("wasm32-wasi host builds do not support host threads or shared memory", .{});
    }

    const threads_inputs = threads_feature.Inputs{
        .enabled = lib_wasi_threads,
        .pointer_bits = target.result.ptrBitWidth(),
        .wasm_host = switch (target_arch) {
            .wasm32, .wasm64 => true,
            else => false,
        },
        .single_threaded = target.result.os.tag == .freestanding,
        .interp = interp,
        .aot = aot,
        .aot_architecture_supported = target_arch == .x86_64 or target_arch == .aarch64,
        .jit = jit,
        .fast_jit = fast_jit,
        .libc_wasi = libc_wasi,
        .heap_aux_stack_allocation = heap_aux_stack_allocation,
        .shared_memory = shared_memory,
        .thread_manager = thread_mgr,
        .wasm_atomics = wasm_atomics,
    };
    if (threads_feature.validationError(threads_inputs)) |err| {
        std.debug.panic("invalid WASI threads configuration: {s}", .{threads_feature.validationMessage(err)});
    }

    const network_tests = b.option(
        bool,
        "network_tests",
        "Enable opt-in unit tests that perform real outbound HTTPS requests (#521)",
    ) orelse false;
    options.addOption(bool, "network_tests", network_tests);

    const skip_coldstart = b.option(bool, "skip-coldstart", "Skip cold-start budget tests (issue #395)") orelse false;
    const verify_ir_triage = b.option(bool, "verify-ir-triage", "Run differential tests with the IR verifier enabled and print per-test verifier failures (issue #627)") orelse false;
    const zamr_strict_canon = b.option(bool, "zamr-strict-canon", "Enable strict canonical ABI ptr/len diagnostics") orelse switch (optimize) {
        .fast => false,
        else => true,
    };
    options.addOption(bool, "zamr_strict_canon", zamr_strict_canon);

    const config_module = options.createModule();

    // A WebAssembly host cannot execute the native code produced by Zamr's
    // AOT backends. Build a deliberately reduced, interpreter-only CLI and
    // keep native-only dependencies out of the module graph entirely.
    if (is_wasm_wasi_host) {
        const wasm_host_module = b.createModule(.{
            .root_source_file = b.path("src/main_wasm_host.zig"),
            .target = target,
            .optimize = optimize,
            .strip = if (strip) true else null,
            .stack_protector = if (stack_protector) true else null,
            .link_libc = if (link_libc) true else null,
        });
        wasm_host_module.addImport("config", config_module);

        const wasm_host_exe = b.addExecutable(.{
            .name = "zamr-exe",
            .root_module = wasm_host_module,
        });
        const install_wasm_host = b.addInstallArtifact(wasm_host_exe, .{
            .dest_sub_path = b.fmt("zamr{s}", .{target.result.exeFileExt()}),
        });
        b.getInstallStep().dependOn(&install_wasm_host.step);
        return;
    }

    const stable_resources_test_step = b.step(
        "test-stable-resources",
        "Run conditional synchronization and stable resource tests",
    );
    inline for (.{ false, true }) |threads_enabled| {
        const stable_options = b.addOptions();
        stable_options.addOption(bool, "lib_wasi_threads", threads_enabled);
        const stable_test_module = b.createModule(.{
            .root_source_file = b.path("src/shared/stable_resource.zig"),
            .target = target,
            .optimize = optimize,
        });
        stable_test_module.addImport("config", stable_options.createModule());
        const stable_tests = b.addTest(.{ .root_module = stable_test_module });
        const run_stable_tests = b.addRunArtifact(stable_tests);
        stable_resources_test_step.dependOn(&run_stable_tests.step);
    }

    const adapter_resources_test_step = b.step(
        "test-adapter-resources",
        "Run conditional stable WASI adapter resource tests",
    );
    inline for (.{ false, true }) |threads_enabled| {
        const adapter_resource_options = b.addOptions();
        adapter_resource_options.addOption(bool, "lib_wasi_threads", threads_enabled);
        const adapter_resource_test_module = b.createModule(.{
            .root_source_file = b.path("src/shared/adapter_resource.zig"),
            .target = target,
            .optimize = optimize,
        });
        adapter_resource_test_module.addImport("config", adapter_resource_options.createModule());
        const adapter_resource_tests = b.addTest(.{ .root_module = adapter_resource_test_module });
        const run_adapter_resource_tests = b.addRunArtifact(adapter_resource_tests);
        adapter_resources_test_step.dependOn(&run_adapter_resource_tests.step);
    }

    const execution_context_test_step = b.step(
        "test-execution-context",
        "Run shared-process and per-thread execution-context tests",
    );
    inline for (.{ false, true }) |threads_enabled| {
        const context_options = b.addOptions();
        context_options.addOption(bool, "lib_wasi_threads", threads_enabled);
        const context_test_module = b.createModule(.{
            .root_source_file = b.path("src/runtime/common/execution_context.zig"),
            .target = target,
            .optimize = optimize,
        });
        context_test_module.addImport("config", context_options.createModule());
        const context_tests = b.addTest(.{ .root_module = context_test_module });
        const run_context_tests = b.addRunArtifact(context_tests);
        execution_context_test_step.dependOn(&run_context_tests.step);
    }

    const threads_contract_test_module = b.createModule(.{
        .root_source_file = b.path("src/config.zig"),
        .target = target,
        .optimize = optimize,
    });
    threads_contract_test_module.addImport("config", config_module);
    const threads_contract_tests = b.addTest(.{
        .root_module = threads_contract_test_module,
    });
    const run_threads_contract_tests = b.addRunArtifact(threads_contract_tests);
    const threads_contract_test_step = b.step(
        "test-threads-contract",
        "Run WASI threads feature-contract tests",
    );
    threads_contract_test_step.dependOn(&run_threads_contract_tests.step);

    // ── TLS library (cataggar/tls.zig, zig16 branch) ──────────────────
    // Pure-Zig TLS 1.2/1.3 client + server. Used for `wasi:http@0.3`
    // incoming-handler HTTPS termination (#609): upstream Zig std ships
    // only `std.crypto.tls.Client`, so the server-side handshake comes
    // from this dependency. Exposes the `tls` module via `addModule`.
    const tls_dep = b.dependency("tls", .{
        .target = target,
        .optimize = optimize,
    });
    const tls_module = tls_dep.module("tls");

    const threads_runtime_test_module = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    threads_runtime_test_module.addImport("config", config_module);
    threads_runtime_test_module.addImport("tls", tls_module);
    const threads_runtime_tests = b.addTest(.{
        .root_module = threads_runtime_test_module,
        .filters = &.{
            "instantiate rejects configured WASI threads",
            "host functions resolved for wasi thread-spawn import",
            "enabled wasi thread-spawn validates import ABI and shared memory",
            "disabled feature preserves the negative rejection result",
            "clockTimeGetCore: CPU clocks succeed on Linux",
        },
    });
    const run_threads_runtime_tests = b.addRunArtifact(threads_runtime_tests);
    threads_contract_test_step.dependOn(&run_threads_runtime_tests.step);

    // ── Root module for the library ────────────────────────────────────
    const lib_module = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    lib_module.addImport("config", config_module);
    lib_module.addImport("tls", tls_module);

    // ── Static library ─────────────────────────────────────────────────
    const static_lib_module = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
    });
    static_lib_module.addImport("config", config_module);
    static_lib_module.addImport("tls", tls_module);

    const lib = b.addLibrary(.{
        .name = "zamr",
        .root_module = static_lib_module,
        .linkage = .static,
    });
    if (compiler_rt) lib.bundle_compiler_rt = true;
    lib.installHeader(b.path("include/wasm.h"), "wasm.h");
    lib.installHeader(b.path("include/wasi.h"), "wasi.h");
    lib.installHeader(b.path("include/zamr_ext.h"), "zamr_ext.h");
    lib.installHeader(b.path("include/zamr_aot.h"), "zamr_aot.h");
    b.installArtifact(lib);

    const install_static_lib = b.addInstallArtifact(lib, .{});
    const static_lib_step = b.step(
        "static-lib",
        "Build and install libzamr.a with public C headers (wasm.h, wasi.h, zamr_ext.h, zamr_aot.h)",
    );
    static_lib_step.dependOn(&install_static_lib.step);

    // ── Standard wasm-c-api C11 FFI smoke test ─────────────────────────
    const c_api_lib = if (compiler_rt) lib else blk: {
        const l = b.addLibrary(.{
            .name = "zamr",
            .root_module = static_lib_module,
            .linkage = .static,
        });
        l.bundle_compiler_rt = true;
        break :blk l;
    };
    const c_smoke_module = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    c_smoke_module.addIncludePath(b.path("include"));
    c_smoke_module.addCSourceFile(.{
        .file = b.path("tests/ffi/c/smoke.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DLIBWASM_STATIC" },
    });
    c_smoke_module.linkLibrary(c_api_lib);
    if (target.result.os.tag == .linux) {
        c_smoke_module.linkSystemLibrary("pthread", .{});
        c_smoke_module.linkSystemLibrary("dl", .{});
        c_smoke_module.linkSystemLibrary("m", .{});
    }
    const c_smoke_exe = b.addExecutable(.{
        .name = "wasm-c-api-smoke",
        .root_module = c_smoke_module,
    });
    const run_c_smoke = b.addRunArtifact(c_smoke_exe);
    const test_c_api_step = b.step(
        "test-c-api",
        "Build libzamr.a with compiler-rt and run tests/ffi/c/smoke.c",
    );
    test_c_api_step.dependOn(&run_c_smoke.step);

    // ── zamr executable ────────────────────────────────────────────────
    const exe_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = if (strip) true else null,
        .stack_protector = if (stack_protector) true else null,
        .link_libc = if (link_libc) true else null,
    });
    exe_module.addImport("config", config_module);
    exe_module.addImport("zamr", lib_module);

    const exe = b.addExecutable(.{
        .name = "zamr-exe",
        .root_module = exe_module,
    });
    // Keep dependency artifact names unique without changing the installed CLI name.
    const install_exe = b.addInstallArtifact(exe, .{
        .dest_sub_path = b.fmt("zamr{s}", .{target.result.exeFileExt()}),
    });
    b.getInstallStep().dependOn(&install_exe.step);

    // ── zamrc AOT compiler ────────────────────────────────────────────
    const zamrc_module = b.createModule(.{
        .root_source_file = b.path("src/compiler/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = if (strip) true else null,
        .stack_protector = if (stack_protector) true else null,
        .link_libc = if (link_libc) true else null,
    });
    zamrc_module.addImport("config", config_module);
    zamrc_module.addImport("zamr", lib_module);

    const zamrc = b.addExecutable(.{
        .name = "zamrc",
        .root_module = zamrc_module,
    });
    @import("build/native_jit.zig").addTests(b, zamrc, optimize);
    const install_zamrc = b.addInstallArtifact(zamrc, .{});
    b.getInstallStep().dependOn(&install_zamrc.step);

    // ── Spec test runner ─────────────────────────────────────────────
    // zabt ships both a library and a CLI exe both named "zabt",
    // so `zabt_dep.artifact("zabt")` panics with "artifact name 'zabt' is
    // ambiguous", and the package no longer calls `b.addModule(...)` either.
    // Build the zabt library module ourselves from the dep's `src/root.zig`,
    // wired with a synthetic `build_options.version` (the only build option
    // zabt's root.zig consumes).
    const zabt_dep = b.dependency("zabt", .{
        .target = target,
        .optimize = .safe,
    });

    const zabt_build_options = b.addOptions();
    zabt_build_options.addOption([]const u8, "version", "v1.0.0-beta.1");

    const zabt_module = b.createModule(.{
        .root_source_file = zabt_dep.path("src/root.zig"),
        .target = target,
        .optimize = .safe,
    });
    zabt_module.addImport("build_options", zabt_build_options.createModule());

    const zabt_host_module = b.createModule(.{
        .root_source_file = zabt_dep.path("src/root.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    });
    zabt_host_module.addImport("build_options", zabt_build_options.createModule());
    @import("build/native_aot.zig").addTests(b, zamrc, lib_module, zabt_host_module);
    @import("build/native_benchmark.zig").add(b, zamrc, optimize, zabt_host_module);
    const thread_fixture_generator_module = b.createModule(.{
        .root_source_file = b.path("tests/wasi-threads/generate.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    });
    thread_fixture_generator_module.addImport("zabt", zabt_host_module);
    const thread_fixture_generator = b.addExecutable(.{
        .name = "generate-wasi-thread-fixtures",
        .root_module = thread_fixture_generator_module,
    });
    const update_thread_fixtures = b.addRunArtifact(thread_fixture_generator);
    inline for (.{
        "pthread-contract",
        "imported-memory",
        "shared-descriptors",
        "parent-teardown",
        "affinity-probe",
        "child-trap",
        "child-proc-exit",
        "terminate-futex-waiter",
        "terminate-poll-waiter",
        "terminate-spinning-child",
        "terminate-recursive-child",
        "parent-trap-spinning-child",
        "trap-beats-late-exit",
        "exit-beats-late-trap",
        "missing-thread-start",
        "wrong-thread-start-signature",
        "disabled-rejection",
        "unaligned-atomic-load",
        "unaligned-atomic-store",
        "unaligned-atomic-rmw",
        "unaligned-atomic-cmpxchg",
        "unaligned-atomic-wait32",
        "oob-atomic-wait32",
        "unaligned-atomic-wait64",
        "oob-atomic-wait64",
        "unaligned-atomic-notify",
        "oob-atomic-notify",
        "unaligned-oob-atomic-rmw",
        "concurrent-table-grow",
        "passive-clobber",
        "passive-clobber-v128",
        "mixed-active-passive",
    }) |fixture| {
        update_thread_fixtures.addArg(b.fmt("tests/wasi-threads/{s}.wat", .{fixture}));
        update_thread_fixtures.addArg(b.fmt("tests/wasi-threads/{s}.wasm", .{fixture}));
    }
    const update_thread_fixtures_step = b.step(
        "update-wasi-thread-fixtures",
        "Regenerate checked-in Preview-1 WASI thread fixtures",
    );
    update_thread_fixtures_step.dependOn(&update_thread_fixtures.step);

    // Group-termination fixtures assert that the runtime stops; a regression
    // hangs instead of failing. Every one of them runs under this wrapper so
    // a hang becomes a deterministic 124 rather than a stuck CI job (#616).
    const bounded_runner = b.addExecutable(.{
        .name = "run-bounded",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/wasi-threads/run_bounded.zig"),
            .target = b.graph.host,
            .optimize = .safe,
            .link_libc = if (b.graph.host.result.os.tag.isDarwin()) true else null,
        }),
    });

    const wasi_threads_test_step = b.step(
        "test-wasi-threads",
        "Run Preview-1 WASI thread fixtures",
    );
    const aot_thread_spawn_step = b.step(
        "test-aot-threads",
        "Run Preview-1 AOT thread-spawn tests",
    );
    if (!aot) {
        if (lib_wasi_threads) {
            const contract = b.addRunArtifact(exe);
            contract.addArgs(&.{
                "run",
                "tests/wasi-threads/pthread-contract.wasm",
            });
            contract.expectExitCode(0);
            wasi_threads_test_step.dependOn(&contract.step);

            const imported_memory = b.addRunArtifact(exe);
            imported_memory.addArgs(&.{
                "run",
                "tests/wasi-threads/imported-memory.wasm",
            });
            imported_memory.expectExitCode(0);
            wasi_threads_test_step.dependOn(&imported_memory.step);

            const shared_descriptors = b.addRunArtifact(exe);
            shared_descriptors.addArgs(&.{
                "run",
                "--map-dir=tests/wasi-threads/preopen::fixture",
                "tests/wasi-threads/shared-descriptors.wasm",
            });
            shared_descriptors.expectExitCode(0);
            shared_descriptors.expectStdOutEqual("child-shared-fd\n");
            wasi_threads_test_step.dependOn(&shared_descriptors.step);

            const parent_teardown = b.addRunArtifact(exe);
            parent_teardown.addArgs(&.{
                "run",
                "tests/wasi-threads/parent-teardown.wasm",
            });
            parent_teardown.expectExitCode(0);
            parent_teardown.expectStdOutEqual("child-after-parent\n");
            wasi_threads_test_step.dependOn(&parent_teardown.step);

            const child_trap = b.addRunArtifact(exe);
            child_trap.addArgs(&.{
                "run",
                "tests/wasi-threads/child-trap.wasm",
            });
            child_trap.expectExitCode(1);
            wasi_threads_test_step.dependOn(&child_trap.step);

            const child_proc_exit = b.addRunArtifact(exe);
            child_proc_exit.addArgs(&.{
                "run",
                "tests/wasi-threads/child-proc-exit.wasm",
            });
            child_proc_exit.expectExitCode(7);
            wasi_threads_test_step.dependOn(&child_proc_exit.step);

            // First-wins group termination (#616). Empty stdout is the
            // assertion that blocked siblings were woken rather than left to
            // finish their wait naturally.
            // `quiet_stderr` cases must also produce no diagnostics: the
            // bounded-teardown warning is exactly what a missing interruption
            // point would print, so an empty stderr is the promptness
            // assertion the exit code alone cannot make (#616).
            inline for (.{
                .{ "terminate-futex-waiter", 5, true },
                .{ "terminate-poll-waiter", 5, true },
                .{ "terminate-spinning-child", 7, true },
                .{ "parent-trap-spinning-child", 1, false },
                .{ "trap-beats-late-exit", 1, false },
                .{ "exit-beats-late-trap", 6, true },
            }) |termination_case| {
                const run = b.addRunArtifact(bounded_runner);
                run.addArg(termination_timeout_seconds);
                run.addFileArg(exe.getEmittedBin());
                run.addArgs(&.{
                    "run",
                    b.fmt("tests/wasi-threads/{s}.wasm", .{termination_case[0]}),
                });
                run.expectExitCode(termination_case[1]);
                run.expectStdOutEqual("");
                if (termination_case[2]) run.expectStdErrEqual("");
                wasi_threads_test_step.dependOn(&run.step);
            }

            const terminate_recursive_child = b.addRunArtifact(bounded_runner);
            terminate_recursive_child.addArgs(&.{
                termination_timeout_seconds,
                "--max-elapsed-ms=1500",
            });
            terminate_recursive_child.addFileArg(exe.getEmittedBin());
            terminate_recursive_child.addArgs(&.{
                "run",
                "tests/wasi-threads/terminate-recursive-child.wasm",
            });
            terminate_recursive_child.expectExitCode(7);
            terminate_recursive_child.expectStdOutEqual("");
            terminate_recursive_child.expectStdErrEqual("");
            wasi_threads_test_step.dependOn(&terminate_recursive_child.step);

            inline for (.{
                "unaligned-atomic-load",
                "unaligned-atomic-store",
                "unaligned-atomic-rmw",
                "unaligned-atomic-cmpxchg",
                "unaligned-atomic-wait32",
                "oob-atomic-wait32",
                "unaligned-atomic-wait64",
                "oob-atomic-wait64",
                "unaligned-atomic-notify",
                "oob-atomic-notify",
                "unaligned-oob-atomic-rmw",
            }) |fixture| {
                const run = b.addRunArtifact(exe);
                run.addArgs(&.{
                    "run",
                    b.fmt("tests/wasi-threads/{s}.wasm", .{fixture}),
                });
                run.expectExitCode(1);
                wasi_threads_test_step.dependOn(&run.step);
            }
            const ordering_interp = b.addRunArtifact(exe);
            ordering_interp.addArgs(&.{
                "run",
                "tests/wasi-threads/unaligned-oob-atomic-rmw.wasm",
            });
            ordering_interp.expectExitCode(1);
            ordering_interp.expectStdErrEqual(
                "Error: execution trapped: UnalignedAtomicAccess\n",
            );
            wasi_threads_test_step.dependOn(&ordering_interp.step);
            inline for (.{
                .{
                    "unaligned-atomic-wait32",
                    "Error: execution trapped: UnalignedAtomicAccess\n",
                },
                .{
                    "oob-atomic-wait32",
                    "Error: execution trapped: OutOfBoundsMemoryAccess\n",
                },
            }) |trap_case| {
                const run = b.addRunArtifact(exe);
                run.addArgs(&.{
                    "run",
                    b.fmt("tests/wasi-threads/{s}.wasm", .{trap_case[0]}),
                });
                run.expectExitCode(1);
                run.expectStdErrEqual(trap_case[1]);
                wasi_threads_test_step.dependOn(&run.step);
            }

            const concurrent_table_grow = b.addRunArtifact(exe);
            concurrent_table_grow.addArgs(&.{
                "run",
                "tests/wasi-threads/concurrent-table-grow.wasm",
            });
            concurrent_table_grow.expectExitCode(0);
            wasi_threads_test_step.dependOn(&concurrent_table_grow.step);

            inline for (.{"passive-clobber"}) |fixture| {
                const run = b.addRunArtifact(exe);
                run.addArgs(&.{
                    "run",
                    b.fmt("tests/wasi-threads/{s}.wasm", .{fixture}),
                });
                run.expectExitCode(0);
                wasi_threads_test_step.dependOn(&run.step);
            }

            inline for (.{
                "missing-thread-start",
                "wrong-thread-start-signature",
            }) |fixture| {
                const run = b.addRunArtifact(exe);
                run.addArgs(&.{
                    "run",
                    b.fmt("tests/wasi-threads/{s}.wasm", .{fixture}),
                });
                run.expectExitCode(0);
                wasi_threads_test_step.dependOn(&run.step);
            }
        } else {
            const disabled = b.addRunArtifact(exe);
            disabled.addArgs(&.{
                "run",
                "tests/wasi-threads/disabled-rejection.wasm",
            });
            disabled.expectExitCode(0);
            wasi_threads_test_step.dependOn(&disabled.step);
        }
    }
    if (aot and aot_executable_target) {
        if (lib_wasi_threads) {
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "pthread-contract", 0, null, null);
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "imported-memory", 0, null, null);
            addAotThreadFixture(
                b,
                aot_thread_spawn_step,
                zamrc,
                "shared-descriptors",
                0,
                "child-shared-fd\n",
                "tests/wasi-threads/preopen::fixture",
            );
            addAotThreadFixture(
                b,
                aot_thread_spawn_step,
                zamrc,
                "parent-teardown",
                0,
                "child-after-parent\n",
                null,
            );
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "child-trap", 1, null, null);
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "child-proc-exit", 7, null, null);
            addBoundedAotThreadFixture(b, aot_thread_spawn_step, zamrc, exe, bounded_runner, "terminate-futex-waiter", 5, true, null);
            addBoundedAotThreadFixture(b, aot_thread_spawn_step, zamrc, exe, bounded_runner, "terminate-poll-waiter", 5, true, null);
            addBoundedAotThreadFixture(b, aot_thread_spawn_step, zamrc, exe, bounded_runner, "terminate-spinning-child", 7, true, null);
            addBoundedAotThreadFixture(b, aot_thread_spawn_step, zamrc, exe, bounded_runner, "terminate-recursive-child", 7, true, "1500");
            addBoundedAotThreadFixture(b, aot_thread_spawn_step, zamrc, exe, bounded_runner, "parent-trap-spinning-child", 1, false, null);
            addBoundedAotThreadFixture(b, aot_thread_spawn_step, zamrc, exe, bounded_runner, "trap-beats-late-exit", 1, false, null);
            addBoundedAotThreadFixture(b, aot_thread_spawn_step, zamrc, exe, bounded_runner, "exit-beats-late-trap", 6, true, null);
            // Cooperative threads of a component that do not end in the order in which
            // they entered their core module.
            const cooperative = b.addRunArtifact(zamrc);
            cooperative.addArgs(&.{ "run", "-o" });
            _ = cooperative.addOutputFileArg("thread-context.cwasm");
            cooperative.addFileArg(b.path("tests/regressions/thread-context/run.wasm"));
            @import("build/environment.zig").setPath(cooperative, "ZAMR_BIN", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
            cooperative.step.dependOn(b.getInstallStep());
            cooperative.expectExitCode(0);
            aot_thread_spawn_step.dependOn(&cooperative.step);
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "missing-thread-start", 0, null, null);
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "wrong-thread-start-signature", 0, null, null);
            inline for (.{
                "unaligned-atomic-load",
                "unaligned-atomic-store",
                "unaligned-atomic-rmw",
                "unaligned-atomic-cmpxchg",
                "unaligned-atomic-wait32",
                "oob-atomic-wait32",
                "unaligned-atomic-wait64",
                "oob-atomic-wait64",
                "unaligned-atomic-notify",
                "oob-atomic-notify",
                "unaligned-oob-atomic-rmw",
            }) |fixture| {
                addAotThreadFixture(b, aot_thread_spawn_step, zamrc, fixture, 1, null, null);
            }
            addAotThreadFixtureExpected(
                b,
                aot_thread_spawn_step,
                zamrc,
                "unaligned-oob-atomic-rmw",
                1,
                null,
                "Error: AOT execution failed: UnalignedAtomicAccess\n",
                null,
            );
            addAotThreadFixtureExpected(
                b,
                aot_thread_spawn_step,
                zamrc,
                "unaligned-atomic-wait32",
                1,
                null,
                "Error: AOT execution failed: UnalignedAtomicAccess\n",
                null,
            );
            addAotThreadFixtureExpected(
                b,
                aot_thread_spawn_step,
                zamrc,
                "oob-atomic-wait32",
                1,
                null,
                "Error: AOT execution failed: OutOfBoundsMemoryAccess\n",
                null,
            );
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "concurrent-table-grow", 0, null, null);
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "passive-clobber", 0, null, null);
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "mixed-active-passive", 0, null, null);
            if (target_arch == .aarch64) {
                addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "passive-clobber-v128", 0, null, null);
            }
        } else {
            addAotThreadFixture(b, aot_thread_spawn_step, zamrc, "disabled-rejection", 0, null, null);
        }
        wasi_threads_test_step.dependOn(aot_thread_spawn_step);
    }

    const spec_runner_module = b.createModule(.{
        .root_source_file = b.path("src/tests/run_spec_tests.zig"),
        .target = target,
        .optimize = .safe,
    });
    spec_runner_module.addImport("config", config_module);
    spec_runner_module.addImport("zamr", lib_module);
    spec_runner_module.addImport("zabt", zabt_module);

    const spec_runner_exe = b.addExecutable(.{
        .name = "spec-test-runner",
        .root_module = spec_runner_module,
    });
    if (aot_executable_target) b.installArtifact(spec_runner_exe);

    // Run the spec suite through the AOT pipeline. Non-blocking convenience
    // step; not wired into the default `test` aggregate while codegen gaps
    // and the skiplist stabilize (see src/tests/aot_skiplist.zig).
    const run_spec_aot = b.addRunArtifact(spec_runner_exe);
    run_spec_aot.addArg("--mode=aot");
    run_spec_aot.addArg("tests/spec-json");
    const spec_aot_step = b.step("spec-tests-aot", "Run the spec-json suite through the AOT pipeline");
    spec_aot_step.dependOn(&run_spec_aot.step);

    // Full WebAssembly/spec conformance suite (257 .wast files, ~65k
    // assertions) from the vendored `third_party/testsuite` submodule,
    // gated against `tests/spec-baseline.tsv` so any regression fails CI.
    // Requires: git submodule update --init third_party/testsuite
    const spec_baseline_checker = b.addExecutable(.{
        .name = "spec-baseline-checker",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/check_spec_baseline.zig"),
            .target = b.graph.host,
            .optimize = .safe,
        }),
    });
    const run_spec_baseline = b.addRunArtifact(spec_baseline_checker);
    run_spec_baseline.addArg("--runner");
    run_spec_baseline.addFileArg(spec_runner_exe.getEmittedBin());
    run_spec_baseline.step.dependOn(b.getInstallStep());
    const spec_baseline_step = b.step(
        "spec-testsuite",
        "Run the full WebAssembly/spec suite and check it against tests/spec-baseline.tsv",
    );
    spec_baseline_step.dependOn(&run_spec_baseline.step);
    const update_spec_baseline = b.addRunArtifact(spec_baseline_checker);
    update_spec_baseline.addArg("--runner");
    update_spec_baseline.addFileArg(spec_runner_exe.getEmittedBin());
    update_spec_baseline.addArg("--update");
    update_spec_baseline.step.dependOn(b.getInstallStep());
    b.step("update-spec-baseline", "Regenerate tests/spec-baseline.tsv").dependOn(&update_spec_baseline.step);

    // ── WASI conformance suite ────────────────────────────────────────
    // Drives the vendored `WebAssembly/wasi-testsuite` against the just-built
    // `zamr` CLI through the native suite runner. Skiplist entries must each
    // carry a rationale + follow-up issue number — see
    // `tests/wasi-testsuite-expectations.toml`. Not wired into the default `test`
    // aggregate, but the CI job gates regressions on every PR.
    // Run locally with `zig build wasi-testsuite`.
    // The zamr adapter honours the `ZAMR_TESTSUITE_TIMEOUT` env var
    // (seconds; defaults to 5s when unset). Without that override, slow
    // developer VMs flake on `http-fields` and other fixtures whose runtime
    // drifts past 5s. See #583 A7 for rationale.
    const wasi_runner = b.addRunArtifact(wasi_runner_exe);
    wasi_runner.addArgs(&.{
        "--test-suite",
        "tests/wasi-testsuite/tests/c/testsuite/wasm32-wasip1",
        "tests/wasi-testsuite/tests/rust/testsuite/wasm32-wasip1",
        "tests/wasi-testsuite/tests/assemblyscript/testsuite/wasm32-wasip1",
        "--runtime-adapter",
        "zamr-zig",
        "--expectations",
        "tests/wasi-testsuite-expectations.toml",
    });
    // Point the adapter at the freshly-installed zamr binary so we don't pick
    // up a stale system iwasm.
    @import("build/environment.zig").setPath(wasi_runner, "ZAMR", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
    @import("build/environment.zig").setPath(wasi_runner, "ZAMRC", .{ .relative = .{ .base = .install_bin, .sub_path = "zamrc" } });
    wasi_runner.step.dependOn(b.getInstallStep());
    const wasi_testsuite_step = b.step(
        "wasi-testsuite",
        "Run the WebAssembly/wasi-testsuite conformance suite",
    );
    wasi_testsuite_step.dependOn(&wasi_runner.step);

    // ── WASI Preview 3 conformance gate (#489) ────────────────────────
    // Drives the vendored `wasm32-wasip3` fixtures at
    // `tests/wasi-testsuite/tests/rust/testsuite/wasm32-wasip3/` through
    // the just-built `zamr` CLI via the native suite runner. Acts as a CI
    // gate against regressions in the WASI Preview 3 adapter surface
    // (`src/component/wasi_cli_adapter.zig`, P3 wave A–C: #481–#487).
    // The expectations file is currently empty; every one of the 41
    // fixtures is required to pass. Run locally with `zig build wasi-p3-testsuite`.
    const wasi_p3_runner = b.addRunArtifact(wasi_runner_exe);
    wasi_p3_runner.addArgs(&.{
        "--test-suite",
        "tests/wasi-testsuite/tests/rust/testsuite/wasm32-wasip3",
        "--runtime-adapter",
        "zamr-zig",
        "--expectations",
        "tests/wasi-p3-testsuite-expectations.toml",
    });
    @import("build/environment.zig").setPath(wasi_p3_runner, "ZAMR", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
    @import("build/environment.zig").setPath(wasi_p3_runner, "ZAMRC", .{ .relative = .{ .base = .install_bin, .sub_path = "zamrc" } });
    wasi_p3_runner.step.dependOn(b.getInstallStep());
    const wasi_p3_testsuite_step = b.step(
        "wasi-p3-testsuite",
        "Run the WASI Preview 3 conformance gate (wasm32-wasip3 fixtures)",
    );
    wasi_p3_testsuite_step.dependOn(&wasi_p3_runner.step);

    // This is intentionally a separate no-filter path. Its harness
    // asserts every fixture executed and passed, so a future all-skipped
    // filter cannot make the P3 gate look green.
    const wasi_p3_unfiltered_exe = b.addExecutable(.{
        .name = "wasi-p3-unfiltered",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/wasi_p3_unfiltered.zig"),
            .target = b.graph.host,
            .optimize = .safe,
        }),
    });
    const build_wasi_p3_unfiltered_step = b.step("build-wasi-p3-unfiltered", "Build the unfiltered Preview 3 orchestrator");
    build_wasi_p3_unfiltered_step.dependOn(&b.addInstallArtifact(wasi_p3_unfiltered_exe, .{}).step);
    build_wasi_p3_unfiltered_step.dependOn(&b.addInstallArtifact(wasi_runner_exe, .{}).step);
    const wasi_p3_unfiltered_runner = b.addRunArtifact(wasi_p3_unfiltered_exe);
    wasi_p3_unfiltered_runner.addDirectoryArg(b.path("."));
    wasi_p3_unfiltered_runner.addFileArg(wasi_runner_exe.getEmittedBin());
    @import("build/environment.zig").setPath(wasi_p3_unfiltered_runner, "ZAMR", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
    @import("build/environment.zig").setPath(wasi_p3_unfiltered_runner, "ZAMRC", .{ .relative = .{ .base = .install_bin, .sub_path = "zamrc" } });
    wasi_p3_unfiltered_runner.setEnvironmentVariable("ZAMR_TESTSUITE_TIMEOUT", "30");
    wasi_p3_unfiltered_runner.step.dependOn(b.getInstallStep());
    const wasi_p3_unfiltered_step = b.step(
        "wasi-p3-testsuite-unfiltered",
        "Run all WASI Preview 3 fixtures and assert the unfiltered execution contract",
    );
    wasi_p3_unfiltered_step.dependOn(&wasi_p3_unfiltered_runner.step);

    // ── In-process JIT parity gates (#856) ────────────────────────────
    // Only meaningful on a `-Djit=true` build (see #852): reruns the
    // exact same P1 / P3 conformance corpora and skip-lists as
    // `wasi-testsuite` / `wasi-p3-testsuite` above, but with
    // `ZAMR_JIT_TESTSUITE=1` telling the adapter's `_precompile` to
    // skip `zamrc` entirely and hand the raw `.wasm` straight to
    // `zamr run` / `zamr serve`, which JIT-compiles it in memory. Both
    // gates should report the *exact same* pass/skip counts as their
    // AOT-precompiled siblings — same compiler, same AOT loader/runtime,
    // only the "compile ahead of time to disk" vs "compile in memory on
    // first use" timing differs. A divergence here means the JIT path
    // has a real behavioral bug, not a pre-existing AOT compiler gap
    // (those are already accounted for by the shared skip-lists).
    //
    // Gated on `if (jit)` so these steps don't even exist on a default
    // build — running them there would just hard-error on every
    // fixture (issue #644/#680's AOT-only policy has no JIT fallback).
    if (jit) {
        const wasi_runner_jit = b.addRunArtifact(wasi_runner_exe);
        wasi_runner_jit.addArgs(&.{
            "--test-suite",
            "tests/wasi-testsuite/tests/c/testsuite/wasm32-wasip1",
            "tests/wasi-testsuite/tests/rust/testsuite/wasm32-wasip1",
            "tests/wasi-testsuite/tests/assemblyscript/testsuite/wasm32-wasip1",
            "--runtime-adapter",
            "zamr-zig",
            "--expectations",
            "tests/wasi-testsuite-expectations.toml",
        });
        @import("build/environment.zig").setPath(wasi_runner_jit, "ZAMR", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
        @import("build/environment.zig").setPath(wasi_runner_jit, "ZAMRC", .{ .relative = .{ .base = .install_bin, .sub_path = "zamrc" } });
        wasi_runner_jit.setEnvironmentVariable("ZAMR_JIT_TESTSUITE", "1");
        wasi_runner_jit.step.dependOn(b.getInstallStep());
        const wasi_testsuite_jit_step = b.step(
            "wasi-testsuite-jit",
            "Run the WASI Preview 1 conformance suite through the in-process JIT path (-Djit=true; #856)",
        );
        wasi_testsuite_jit_step.dependOn(&wasi_runner_jit.step);

        const wasi_p3_runner_jit = b.addRunArtifact(wasi_runner_exe);
        wasi_p3_runner_jit.addArgs(&.{
            "--test-suite",
            "tests/wasi-testsuite/tests/rust/testsuite/wasm32-wasip3",
            "--runtime-adapter",
            "zamr-zig",
            "--expectations",
            "tests/wasi-p3-testsuite-expectations.toml",
        });
        @import("build/environment.zig").setPath(wasi_p3_runner_jit, "ZAMR", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
        @import("build/environment.zig").setPath(wasi_p3_runner_jit, "ZAMRC", .{ .relative = .{ .base = .install_bin, .sub_path = "zamrc" } });
        wasi_p3_runner_jit.setEnvironmentVariable("ZAMR_JIT_TESTSUITE", "1");
        // JIT compiles every fixture from scratch on every invocation
        // (no cross-process cache like the `.cwasm` mtime check the
        // AOT path gets), so per-test wall time is higher than the
        // AOT-precompiled gate above. Bump the runner's per-`wait`
        // timeout accordingly (see #583 A7 / README's
        // `ZAMR_TESTSUITE_TIMEOUT` docs) rather than risk flaking on a
        // loaded CI runner.
        wasi_p3_runner_jit.setEnvironmentVariable("ZAMR_TESTSUITE_TIMEOUT", "120");
        wasi_p3_runner_jit.step.dependOn(b.getInstallStep());
        const wasi_p3_testsuite_jit_step = b.step(
            "wasi-p3-testsuite-jit",
            "Run the WASI Preview 3 conformance gate through the in-process JIT path (-Djit=true; #856)",
        );
        wasi_p3_testsuite_jit_step.dependOn(&wasi_p3_runner_jit.step);

        const wasi_p3_unfiltered_runner_jit = b.addRunArtifact(wasi_p3_unfiltered_exe);
        wasi_p3_unfiltered_runner_jit.addDirectoryArg(b.path("."));
        wasi_p3_unfiltered_runner_jit.addFileArg(wasi_runner_exe.getEmittedBin());
        @import("build/environment.zig").setPath(wasi_p3_unfiltered_runner_jit, "ZAMR", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
        @import("build/environment.zig").setPath(wasi_p3_unfiltered_runner_jit, "ZAMRC", .{ .relative = .{ .base = .install_bin, .sub_path = "zamrc" } });
        wasi_p3_unfiltered_runner_jit.setEnvironmentVariable("ZAMR_JIT_TESTSUITE", "1");
        wasi_p3_unfiltered_runner_jit.setEnvironmentVariable("ZAMR_TESTSUITE_TIMEOUT", "120");
        wasi_p3_unfiltered_runner_jit.step.dependOn(b.getInstallStep());
        const wasi_p3_unfiltered_jit_step = b.step(
            "wasi-p3-testsuite-jit-unfiltered",
            "Run all WASI Preview 3 fixtures through JIT and assert no-sidecar execution",
        );
        wasi_p3_unfiltered_jit_step.dependOn(&wasi_p3_unfiltered_runner_jit.step);
    }

    // ── Wasmtime parity gate (#583 C1, original #489 proposal) ────────
    // Runs the *same* `wasm32-wasip3` fixtures through upstream Wasmtime
    // (CI pin: v51.0.2, matching the updated upstream suite — see the
    // `examples-wasmtime` job in `.github/workflows/ci.yml`).
    // The wasm test corpus is identical, so a zamr regression that
    // Wasmtime *also* exhibits flags as a fixture bug rather than a
    // zamr bug (see `scripts/diff_testsuite_reports.zig`).
    //
    // Resolves the Wasmtime binary from the `WASMTIME` env var (set by
    // CI; defaults to `wasmtime` on `PATH`). The `WASMTIME` env var is
    // intentionally not pinned in-tree so a developer can point the
    // step at a locally-built wasmtime for triage. The CI workflow at
    // `.github/workflows/wasi-p3-parity.yml` is the source of truth
    // for the pinned version.
    const wasi_p3_runner_wasmtime = b.addRunArtifact(wasi_runner_exe);
    wasi_p3_runner_wasmtime.addArgs(&.{
        "--test-suite",
        "tests/wasi-testsuite/tests/rust/testsuite/wasm32-wasip3",
        "--runtime-adapter",
        "wasmtime",
        "--expectations",
        "tests/wasi-p3-testsuite-expectations.toml",
    });
    // No `ZAMR` env var needed here; the wasmtime adapter reads
    // `WASMTIME` instead (the test binaries themselves are the same
    // `*.wasm` files that the zamr-side gate exercises).
    const wasi_p3_testsuite_wasmtime_step = b.step(
        "wasi-p3-testsuite-wasmtime",
        "Run the WASI Preview 3 fixtures through Wasmtime (#583 C1 parity gate)",
    );
    wasi_p3_testsuite_wasmtime_step.dependOn(&wasi_p3_runner_wasmtime.step);

    // ── Wasmtime parity diff ──────────────────────────────────────────
    // Convenience step that runs both runtimes through
    // `scripts/wasi_p3_parity.zig` (which writes JSON reports + a
    // classifier summary, then forwards the diff exit code). The
    // orchestrator ensures both runtime reports are
    // produced even if either runner exits non-zero; the diff step
    // then classifies deltas as regressions vs fixture/runtime bugs.
    // Output JSONs live under `zig-out/test-reports/` so CI can upload
    // them as artifacts on failure.
    const parity_exe = b.addExecutable(.{
        .name = "wasi-p3-parity",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/wasi_p3_parity.zig"),
            .target = b.graph.host,
            .optimize = .safe,
        }),
    });
    const parity_orchestrator = b.addRunArtifact(parity_exe);
    parity_orchestrator.addArg("--root");
    parity_orchestrator.addDirectoryArg(b.path("."));
    parity_orchestrator.addArg("--runner");
    parity_orchestrator.addFileArg(wasi_runner_exe.getEmittedBin());
    parity_orchestrator.addArg("--output-dir");
    parity_orchestrator.addDirectoryArg(.{ .relative = .{ .base = .install_prefix, .sub_path = "test-reports" } });
    @import("build/environment.zig").setPath(parity_orchestrator, "ZAMR", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
    @import("build/environment.zig").setPath(parity_orchestrator, "ZAMRC", .{ .relative = .{ .base = .install_bin, .sub_path = "zamrc" } });
    parity_orchestrator.step.dependOn(b.getInstallStep());
    const wasi_p3_parity_step = b.step(
        "wasi-p3-parity",
        "Run zamr + Wasmtime against wasm32-wasip3 fixtures and diff (#583 C1)",
    );
    wasi_p3_parity_step.dependOn(&parity_orchestrator.step);

    // ── Tests ──────────────────────────────────────────────────────────
    const test_module = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_module.addImport("config", config_module);
    test_module.addImport("tls", tls_module);
    test_module.addAnonymousImport("table_fill_reuse", .{
        .root_source_file = b.path("tests/regressions/shared-tables/table-fill-reuse.wasm"),
    });
    test_module.addAnonymousImport("table_fill_reuse_importer", .{
        .root_source_file = b.path("tests/regressions/shared-tables/table-fill-reuse-importer.wasm"),
    });
    test_module.addAnonymousImport("capi_global_owner", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-global-owner.wasm"),
    });
    test_module.addAnonymousImport("capi_global_importer", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-global-importer.wasm"),
    });
    test_module.addAnonymousImport("capi_table_owner", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-table-owner.wasm"),
    });
    test_module.addAnonymousImport("capi_table_importer", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-table-importer.wasm"),
    });
    test_module.addAnonymousImport("capi_late_global_owner", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-late-global-owner.wasm"),
    });
    test_module.addAnonymousImport("capi_late_global_importer", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-late-global-importer.wasm"),
    });
    test_module.addAnonymousImport("capi_late_table_owner", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-late-table-owner.wasm"),
    });
    test_module.addAnonymousImport("capi_late_table_importer", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-late-table-importer.wasm"),
    });
    test_module.addAnonymousImport("capi_null_owner", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-null-owner.wasm"),
    });
    test_module.addAnonymousImport("capi_global_caller", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-global-caller.wasm"),
    });
    test_module.addAnonymousImport("capi_host_global_user", .{
        .root_source_file = b.path("tests/regressions/shared-tables/capi-host-global-user.wasm"),
    });

    const lib_unit_tests = b.addTest(.{
        .root_module = test_module,
    });
    const run_lib_unit_tests = b.addRunArtifact(lib_unit_tests);

    const shared_memory_unit_tests = b.addTest(.{
        .root_module = test_module,
        .filters = &.{
            "SharedMemory:",
            "ParkingLot:",
            "MemoryInstance: shared",
            "emit: memory section round-trip",
            "emit: import section round-trip",
            "reserved address space",
        },
    });
    const run_shared_memory_unit_tests = b.addRunArtifact(shared_memory_unit_tests);
    const shared_memory_test_step = b.step(
        "test-shared-memory",
        "Run stable shared-memory and parking-lot tests",
    );
    shared_memory_test_step.dependOn(&run_shared_memory_unit_tests.step);

    const core_resource_unit_tests = b.addTest(.{
        .root_module = test_module,
        .filters = &.{
            "FdTable",
            "WasiCtx",
            "core resource",
            "cloneForThread",
            "shared table",
        },
    });
    const run_core_resource_unit_tests = b.addRunArtifact(core_resource_unit_tests);
    const core_resource_test_step = b.step(
        "test-core-resources",
        "Run Preview-1 descriptor and shared core-resource tests",
    );
    core_resource_test_step.dependOn(&run_core_resource_unit_tests.step);

    const wasi_path_unit_tests = b.addTest(.{
        .root_module = test_module,
        .filters = &.{ "beneath:", "preview1 paths:", "component paths:", "preview1 files:" },
    });
    const wasi_path_test_step = b.step(
        "test-wasi-paths",
        "Run the tests of WASI path resolution below a directory and of Preview 1 file functions",
    );
    wasi_path_test_step.dependOn(&b.addRunArtifact(wasi_path_unit_tests).step);

    const adapter_resource_unit_tests = b.addTest(.{
        .root_module = test_module,
        .filters = &.{
            "adapter resource safety:",
            "sockets P3 #917:",
            "future-response.drop while worker in flight",
            "cancelAllPending",
        },
    });
    const run_adapter_resource_unit_tests = b.addRunArtifact(adapter_resource_unit_tests);
    adapter_resources_test_step.dependOn(&run_adapter_resource_unit_tests.step);

    const http_streaming_unit_tests = b.addTest(.{
        .root_module = test_module,
        .filters = &.{
            "wasi:http #616 A8 live:",
            "wasi:http #954 review:",
            "wasi:http #962 regression:",
            "wasi:http #967 review",
            "wasi:http #969 review:",
            "wasi:http #970",
        },
    });
    const run_http_streaming_unit_tests = b.addRunArtifact(
        http_streaming_unit_tests,
    );
    const http_streaming_test_step = b.step(
        "test-http-streaming",
        "Run live inbound HTTP response streaming tests",
    );
    http_streaming_test_step.dependOn(&run_http_streaming_unit_tests.step);

    const component_resource_unit_tests = b.addTest(.{
        .root_module = test_module,
        .filters = &.{"component resource safety"},
    });
    const run_component_resource_unit_tests = b.addRunArtifact(
        component_resource_unit_tests,
    );
    const component_resource_test_step = b.step(
        "test-component-resources",
        "Run ComponentInstance resource lifetime and concurrency tests",
    );
    component_resource_test_step.dependOn(&run_component_resource_unit_tests.step);
    const http_ownership_module = b.createModule(.{
        .root_source_file = b.path(
            "src/tests/http_resource_ownership_test.zig",
        ),
        .target = target,
        .optimize = optimize,
    });
    http_ownership_module.addImport("zamr", lib_module);
    http_ownership_module.addAnonymousImport("resource_release_send", .{
        .root_source_file = b.path("tests/regressions/resource-release/send.wasm"),
    });
    const http_ownership_tests = b.addTest(.{
        .root_module = http_ownership_module,
    });
    const run_http_ownership_tests = b.addRunArtifact(
        http_ownership_tests,
    );
    component_resource_test_step.dependOn(
        &run_http_ownership_tests.step,
    );

    const execution_context_runtime_tests = b.addTest(.{
        .root_module = test_module,
        .filters = &.{
            "execution context",
            "process state",
            "WasiProcessState",
            "thread context",
            "VmCtx layout",
        },
    });
    const run_execution_context_runtime_tests = b.addRunArtifact(execution_context_runtime_tests);
    execution_context_test_step.dependOn(&run_execution_context_runtime_tests.step);

    const thread_lifecycle_unit_tests = b.addTest(.{
        .root_module = test_module,
        .filters = &.{
            "#963",
            "ThreadManager:",
            "AuxStackPool:",
            "thread lifecycle:",
            "group termination:",
            "termination:",
            "task cancellation:",
            "task cancellation ticket:",
            "TaskManager: handle cancellation",
            "TaskManager: registered cancellation",
            "TaskManager: cancellation sources",
            "TaskManager: durable cancellation",
            "TaskManager: ticket acquired",
            "TaskManager: invalid and stale",
            "TaskManager: task source allocation",
            "dispatchCanonBuiltin: subtask.cancel",
            "dispatchCanonBuiltin: task.cancel",
            "AOT thread",
            "nested AOT async-lift",
            "callComponentFuncByLocalAsyncLifted enters",
        },
    });
    const run_thread_lifecycle_unit_tests = b.addRunArtifact(thread_lifecycle_unit_tests);
    const thread_lifecycle_test_step = b.step(
        "test-thread-lifecycle",
        "Run WASI thread lifecycle and rollback tests",
    );
    thread_lifecycle_test_step.dependOn(&run_thread_lifecycle_unit_tests.step);

    const windows_poll_unit_tests = b.addTest(.{
        .root_module = test_module,
        .filters = &.{
            "Windows poll_oneoff:",
            "Windows poll review:",
            "Windows poll review 983:",
            "Windows poll rereview:",
            "Windows cancellable read:",
            "poll_oneoff review:",
            "ThreadManager: Windows cancel event",
            "ThreadManager: Windows task cancel",
            "ThreadManager: Windows interrupt",
            "ThreadManager: pre-bind interrupt",
            "group termination: a blocking poll_oneoff",
            "group termination: poll_oneoff still honours",
            "group termination: a blocking Windows stdin",
        },
    });
    const run_windows_poll_unit_tests = b.addRunArtifact(windows_poll_unit_tests);
    const windows_poll_test_step = b.step(
        "test-windows-poll",
        "Run Windows poll_oneoff readiness and interruption tests",
    );
    windows_poll_test_step.dependOn(&run_windows_poll_unit_tests.step);

    const exe_test_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe_test_module.addImport("config", config_module);
    exe_test_module.addImport("zamr", lib_module);

    const exe_unit_tests = b.addTest(.{
        .root_module = exe_test_module,
    });
    const run_exe_unit_tests = b.addRunArtifact(exe_unit_tests);

    const keyvault_harness_test_exe = b.addTest(.{
        .name = "keyvault-harness-tests",
        .filters = &.{"bench_keyvault"},
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_keyvault.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const keyvault_harness_tests = b.addRunArtifact(keyvault_harness_test_exe);
    const test_keyvault_harness_step = b.step(
        "test-keyvault-harness",
        "Run keyvault benchmark harness unit tests",
    );
    test_keyvault_harness_step.dependOn(&keyvault_harness_tests.step);
    const bench_keyvault_exe = b.addExecutable(.{
        .name = "bench-keyvault",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_keyvault.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const build_bench_keyvault = b.addInstallArtifact(bench_keyvault_exe, .{});
    const build_bench_keyvault_step = b.step(
        "build-bench-keyvault",
        "Build native keyvault benchmark harness CLI",
    );
    build_bench_keyvault_step.dependOn(&build_bench_keyvault.step);
    const thread_benchmark_harness_test_exe = b.addTest(.{
        .name = "wasi-thread-benchmark-harness-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_wasi_threads.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const thread_benchmark_harness_tests = b.addRunArtifact(thread_benchmark_harness_test_exe);
    const thread_cohort_test_exe = b.addTest(.{
        .name = "wasi-thread-cohort-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/wasi_thread_cohort.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const thread_cohort_tests = b.addRunArtifact(thread_cohort_test_exe);
    const thread_duration_cross_test_exe = b.addTest(.{
        .name = "wasi-thread-duration-cross-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/wasi_thread_duration_cross.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const thread_duration_cross_tests = b.addRunArtifact(thread_duration_cross_test_exe);
    const test_wasi_thread_bench_step = b.step(
        "test-wasi-thread-bench",
        "Run WASI thread benchmark and duration-cross harness unit tests",
    );
    test_wasi_thread_bench_step.dependOn(&thread_benchmark_harness_tests.step);
    test_wasi_thread_bench_step.dependOn(&thread_cohort_tests.step);
    test_wasi_thread_bench_step.dependOn(&thread_duration_cross_tests.step);
    const automation_policy_test_exe = b.addTest(.{
        .name = "automation-policy-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/automation_policy.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const automation_policy_tests = b.addRunArtifact(automation_policy_test_exe);
    const automation_policy_exe = b.addExecutable(.{
        .name = "automation-policy",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/automation_policy.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const run_automation_policy = b.addRunArtifact(automation_policy_exe);
    const check_automation_policy_step = b.step(
        "check-automation-policy",
        "Verify repository-owned automation policy",
    );
    check_automation_policy_step.dependOn(&automation_policy_tests.step);
    check_automation_policy_step.dependOn(&run_automation_policy.step);
    const check_architecture_step = b.step(
        "check-architecture",
        "Verify src/ module layer imports and the file-size growth ratchet",
    );
    const sha_baseline_debug = b.addTest(.{
        .name = "sha256-baseline-debug",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/shared/sha256.zig"),
            .target = b.resolveTargetQuery(.{
                .cpu_arch = .x86_64,
                .os_tag = .linux,
                .cpu_model = .baseline,
            }),
            .optimize = .Debug,
        }),
    });
    _ = sha_baseline_debug.getEmittedBin();
    check_architecture_step.dependOn(&sha_baseline_debug.step);
    inline for (.{
        .{ "layer-check", "scripts/layer_check.zig", "check-layers", "Verify src/ module layer import policy" },
        .{ "file-size-ratchet", "scripts/file_size_ratchet.zig", "check-file-sizes", "Verify src/ Zig files stay within the file-size growth ratchet" },
    }) |guardrail| {
        const guardrail_module = b.createModule(.{
            .root_source_file = b.path(guardrail[1]),
            .target = b.graph.host,
            .optimize = optimize,
        });
        const guardrail_tests = b.addRunArtifact(b.addTest(.{
            .name = guardrail[0] ++ "-tests",
            .root_module = guardrail_module,
        }));
        const run_guardrail = b.addRunArtifact(b.addExecutable(.{
            .name = guardrail[0],
            .root_module = guardrail_module,
        }));
        run_guardrail.setCwd(b.path("."));
        const guardrail_step = b.step(guardrail[2], guardrail[3]);
        guardrail_step.dependOn(&guardrail_tests.step);
        guardrail_step.dependOn(&run_guardrail.step);
        check_architecture_step.dependOn(guardrail_step);
    }
    const leaf_cancel_cost_harness_test_exe = b.addTest(.{
        .name = "leaf-cancel-cost-harness-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_leaf_cancel_cost.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const leaf_cancel_cost_harness_tests = b.addRunArtifact(leaf_cancel_cost_harness_test_exe);
    const test_leaf_cancel_cost_step = b.step(
        "test-leaf-cancel-cost",
        "Run leaf cancel-poll cost benchmark unit tests",
    );
    test_leaf_cancel_cost_step.dependOn(&leaf_cancel_cost_harness_tests.step);
    const native_benchmark_harness_test_exe = b.addTest(.{
        .name = "native-benchmark-harness-tests",
        .filters = &.{"NativeBenchmarkTests"},
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/native_benchmark.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const native_benchmark_harness_tests = b.addRunArtifact(native_benchmark_harness_test_exe);
    const thread_budget_derivation_test_exe = b.addTest(.{
        .name = "wasi-thread-budget-derivation-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/wasi_thread_duration_cross_cohort.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const thread_budget_derivation_tests = b.addRunArtifact(thread_budget_derivation_test_exe);
    const frame_attribution_test_exe = b.addTest(.{
        .name = "frame-attribution-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/aot_jit_attr.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const frame_attribution_tests = b.addRunArtifact(frame_attribution_test_exe);
    const test_frame_attribution_step = b.step(
        "test-frame-attribution",
        "Run frame attribution unit tests",
    );
    test_frame_attribution_step.dependOn(&frame_attribution_tests.step);
    const aot_jit_attr_exe = b.addExecutable(.{
        .name = "aot-jit-attr",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/aot_jit_attr.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const build_aot_jit_attr = b.addInstallArtifact(aot_jit_attr_exe, .{});
    const build_aot_jit_attr_step = b.step(
        "build-aot-jit-attr",
        "Build native AOT/JIT attribution CLI",
    );
    build_aot_jit_attr_step.dependOn(&build_aot_jit_attr.step);
    const hot_function_comparison_test_exe = b.addTest(.{
        .name = "hot-function-comparison-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/compare_hot_function.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const hot_function_comparison_tests = b.addRunArtifact(hot_function_comparison_test_exe);
    const test_hot_function_comparison_step = b.step(
        "test-hot-function-comparison",
        "Run hot-function comparison unit tests",
    );
    test_hot_function_comparison_step.dependOn(&hot_function_comparison_tests.step);
    const aarch64_provenance_test_exe = b.addTest(.{
        .name = "aarch64-instruction-provenance-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/aarch64_instruction_provenance.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const aarch64_provenance_tests = b.addRunArtifact(aarch64_provenance_test_exe);
    const test_aarch64_provenance_step = b.step(
        "test-aarch64-instruction-provenance",
        "Run AArch64 instruction provenance unit tests",
    );
    test_aarch64_provenance_step.dependOn(&aarch64_provenance_tests.step);
    const bench_coremark_test_exe = b.addTest(.{
        .name = "bench-coremark-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_coremark.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const bench_coremark_tests = b.addRunArtifact(bench_coremark_test_exe);
    const test_bench_coremark_step = b.step(
        "test-bench-coremark",
        "Run CoreMark benchmark harness unit tests",
    );
    test_bench_coremark_step.dependOn(&bench_coremark_tests.step);
    const bench_coremark_exe = b.addExecutable(.{
        .name = "bench-coremark",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_coremark.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const build_bench_coremark = b.addInstallArtifact(bench_coremark_exe, .{});
    const build_bench_coremark_step = b.step(
        "build-bench-coremark",
        "Build native CoreMark benchmark harness CLI",
    );
    build_bench_coremark_step.dependOn(&build_bench_coremark.step);
    const profile_coremark_aarch64_test_exe = b.addTest(.{
        .name = "profile-coremark-aarch64-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/profile_coremark_aarch64.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const profile_coremark_aarch64_tests = b.addRunArtifact(profile_coremark_aarch64_test_exe);
    const test_profile_coremark_aarch64_step = b.step(
        "test-profile-coremark-aarch64",
        "Run CoreMark AArch64 profiler unit tests",
    );
    test_profile_coremark_aarch64_step.dependOn(&profile_coremark_aarch64_tests.step);
    const profile_coremark_aarch64_exe = b.addExecutable(.{
        .name = "profile-coremark-aarch64",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/profile_coremark_aarch64.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const build_profile_coremark_aarch64 = b.addInstallArtifact(profile_coremark_aarch64_exe, .{});
    const build_profile_coremark_aarch64_step = b.step(
        "build-profile-coremark-aarch64",
        "Build native CoreMark AArch64 profiler CLI",
    );
    build_profile_coremark_aarch64_step.dependOn(&build_profile_coremark_aarch64.step);
    const reanalyze_coremark_986_test_exe = b.addTest(.{
        .name = "reanalyze-coremark-986-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/reanalyze_coremark_986.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const reanalyze_coremark_986_tests = b.addRunArtifact(reanalyze_coremark_986_test_exe);
    const test_reanalyze_coremark_986_step = b.step(
        "test-reanalyze-coremark-986",
        "Run CoreMark #986 retained-evidence re-analysis unit tests",
    );
    test_reanalyze_coremark_986_step.dependOn(&reanalyze_coremark_986_tests.step);
    const reanalyze_coremark_986_exe = b.addExecutable(.{
        .name = "reanalyze-coremark-986",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/reanalyze_coremark_986.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const build_reanalyze_coremark_986 = b.addInstallArtifact(reanalyze_coremark_986_exe, .{});
    const build_reanalyze_coremark_986_step = b.step(
        "build-reanalyze-coremark-986",
        "Build native CoreMark #986 retained-evidence re-analyzer CLI",
    );
    build_reanalyze_coremark_986_step.dependOn(&build_reanalyze_coremark_986.step);
    const bench_loop_passes_test_exe = b.addTest(.{
        .name = "bench-loop-passes-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_loop_passes.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const bench_loop_passes_tests = b.addRunArtifact(bench_loop_passes_test_exe);
    const test_bench_loop_passes_step = b.step(
        "test-bench-loop-passes",
        "Run loop-passes benchmark harness unit tests",
    );
    test_bench_loop_passes_step.dependOn(&bench_loop_passes_tests.step);
    const bench_loop_passes_exe = b.addExecutable(.{
        .name = "bench-loop-passes",
        .root_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_loop_passes.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const build_bench_loop_passes = b.addInstallArtifact(bench_loop_passes_exe, .{});
    const build_bench_loop_passes_step = b.step(
        "build-bench-loop-passes",
        "Build native loop-passes benchmark harness CLI",
    );
    build_bench_loop_passes_step.dependOn(&build_bench_loop_passes.step);
    const test_jit_step = b.step(
        "test-jit",
        "Run in-process JIT unit, smoke, and regression tests",
    );
    test_jit_step.dependOn(&run_exe_unit_tests.step);

    const test_lazy_jit_step = b.step(
        "test-lazy-jit",
        "Run lazy-JIT unit, smoke, and regression tests",
    );
    test_lazy_jit_step.dependOn(&run_exe_unit_tests.step);
    const shared_globals_step = b.step(
        "test-shared-globals",
        "Run core modules that share mutable globals",
    );
    const shared_tables_step = b.step(
        "test-shared-tables",
        "Run core modules that share function tables",
    );
    const cross_core_trap_step = b.step(
        "test-cross-core-trap",
        "Test traps behind imports of other core modules",
    );

    const test_cwasm_cache_step = b.step(
        "test-cwasm-cache",
        "Run the content-keyed .cwasm compile cache tests (#1141; CLI checks need -Djit=true)",
    );

    const test_step = b.step("test", "Run unit tests");
    if (target.result.os.tag == .linux) @import("build/cpu_affinity.zig").addTests(b, &.{ test_step, wasi_threads_test_step }, .{
        .zamr = exe,
        .zamrc = if (aot and aot_executable_target) zamrc else null,
        .run_wasm = !aot or jit,
        .guest_threads = if (lib_wasi_threads) 4 else 1,
        .timeout_seconds = termination_timeout_seconds,
        .bounded_runner = bounded_runner,
    });
    test_step.dependOn(minimal_wasi_test_step);
    test_step.dependOn(&run_lib_unit_tests.step);
    test_step.dependOn(&run_http_ownership_tests.step);
    test_step.dependOn(&run_exe_unit_tests.step);
    test_step.dependOn(stable_resources_test_step);
    test_step.dependOn(execution_context_test_step);
    test_step.dependOn(wasi_threads_test_step);
    test_step.dependOn(&keyvault_harness_tests.step);
    test_step.dependOn(&thread_benchmark_harness_tests.step);
    test_step.dependOn(&thread_cohort_tests.step);
    test_step.dependOn(&thread_duration_cross_tests.step);
    test_step.dependOn(&leaf_cancel_cost_harness_tests.step);
    test_step.dependOn(&native_benchmark_harness_tests.step);
    test_step.dependOn(&thread_budget_derivation_tests.step);
    test_wasi_thread_bench_step.dependOn(&thread_budget_derivation_tests.step);
    test_step.dependOn(&frame_attribution_tests.step);
    if (target_arch == .x86_64 and target.result.os.tag == .linux) {
        const frame_attribution_smoke = b.addRunArtifact(aot_jit_attr_exe);
        frame_attribution_smoke.addArg("--zamrc");
        frame_attribution_smoke.addFileArg(zamrc.getEmittedBin());
        test_step.dependOn(&frame_attribution_smoke.step);
    }
    test_step.dependOn(&hot_function_comparison_tests.step);

    const artifact_consumer_test = b.addSystemCommand(&.{ b.graph.zig_exe, "build" });
    artifact_consumer_test.setCwd(b.path("tests/artifact-consumer"));
    test_step.dependOn(&artifact_consumer_test.step);

    // zamrc unit tests (subcommand parsing, deriveOutputPath).
    const zamrc_test_module = b.createModule(.{
        .root_source_file = b.path("src/compiler/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    zamrc_test_module.addImport("config", config_module);
    zamrc_test_module.addImport("zamr", lib_module);
    const zamrc_unit_tests = b.addTest(.{
        .root_module = zamrc_test_module,
    });
    const run_zamrc_unit_tests = b.addRunArtifact(zamrc_unit_tests);
    test_step.dependOn(&run_zamrc_unit_tests.step);

    // CLI smoke assertions: subcommand layout, exit codes, version stdout.
    {
        const zamr_version_line = b.fmt("zamr {s}\n", .{version_string});
        const zamrc_version_line = b.fmt("zamrc {s}\n", .{version_string});

        const zamr_version_run = b.addRunArtifact(exe);
        zamr_version_run.addArg("version");
        zamr_version_run.expectExitCode(0);
        zamr_version_run.expectStdOutEqual(zamr_version_line);
        test_step.dependOn(&zamr_version_run.step);

        const zamr_long_version_run = b.addRunArtifact(exe);
        zamr_long_version_run.addArg("--version");
        zamr_long_version_run.expectExitCode(0);
        zamr_long_version_run.expectStdOutEqual(zamr_version_line);
        test_step.dependOn(&zamr_long_version_run.step);

        const zamrc_version_run = b.addRunArtifact(zamrc);
        zamrc_version_run.addArg("version");
        zamrc_version_run.expectExitCode(0);
        zamrc_version_run.expectStdOutEqual(zamrc_version_line);
        test_step.dependOn(&zamrc_version_run.step);

        const zamr_help_run = b.addRunArtifact(exe);
        zamr_help_run.addArgs(&.{ "help", "run" });
        zamr_help_run.expectExitCode(0);
        test_step.dependOn(&zamr_help_run.step);

        const zamrc_help_compile = b.addRunArtifact(zamrc);
        zamrc_help_compile.addArgs(&.{ "help", "compile" });
        zamrc_help_compile.expectExitCode(0);
        test_step.dependOn(&zamrc_help_compile.step);

        const zamrc_help_run = b.addRunArtifact(zamrc);
        zamrc_help_run.addArgs(&.{ "help", "run" });
        zamrc_help_run.expectExitCode(0);
        test_step.dependOn(&zamrc_help_run.step);
    }

    // `zamrc run` smoke (#665): compile + spawn the just-built `zamr`
    // against the 36-byte noop core wasm. Exercises the full subprocess
    // pipeline (sibling-output → freshness sidecar → zamr discovery via
    // `ZAMR_BIN` → exit-code propagation). Output goes to a build-cache
    // file via `-o` so the source tree stays clean.
    if (aot_executable_target) {
        const zamrc_run_smoke = b.addRunArtifact(zamrc);
        zamrc_run_smoke.addArg("run");
        zamrc_run_smoke.addArg("-o");
        const smoke_out = zamrc_run_smoke.addOutputFileArg("noop.cwasm");
        _ = smoke_out;
        zamrc_run_smoke.addFileArg(b.path("tests/coldstart/noop.wasm"));
        @import("build/environment.zig").setPath(zamrc_run_smoke, "ZAMR_BIN", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
        zamrc_run_smoke.step.dependOn(b.getInstallStep());
        zamrc_run_smoke.expectExitCode(0);
        test_step.dependOn(&zamrc_run_smoke.step);
    }

    // #853: in-process JIT smoke test. Only meaningful for a `-Djit=true`
    // build (see #852) — spawns the just-built `zamr` directly against a
    // plain core wasm module with no `.cwasm` in sight, proving the
    // compile-then-execute happens in one process/one command, matching
    // the `wasmtime run foo.wasm` UX. `tests/coldstart/hello_stdout.wasm`
    // is a tiny hand-authored WASI module (`fd_write("hello from jit\n")`)
    // regenerable via:
    //   wat2wasm hello_stdout.wat -o tests/coldstart/hello_stdout.wasm
    // (source not checked in, mirrors `tests/coldstart/noop.wasm`).
    if (jit and aot_executable_target) {
        const jit_hello_smoke = b.addRunArtifact(exe);
        jit_hello_smoke.addArg("run");
        jit_hello_smoke.addFileArg(b.path("tests/coldstart/hello_stdout.wasm"));
        jit_hello_smoke.expectExitCode(0);
        jit_hello_smoke.expectStdOutEqual("hello from jit\n");
        test_step.dependOn(&jit_hello_smoke.step);
        test_jit_step.dependOn(&jit_hello_smoke.step);
        test_lazy_jit_step.dependOn(&jit_hello_smoke.step);

        // #1141: `zamr run --cache[=DIR]` / `--cache-clear` end to end
        // (miss → store → hit, option-sensitive keys, corrupt-entry
        // recovery, unusable cache dir fallback, clear-only invocation).
        const cwasm_cache_driver = b.addExecutable(.{
            .name = "cwasm-cache-driver",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tests/cwasm-cache/driver.zig"),
                .target = b.graph.host,
                .optimize = .debug,
            }),
        });
        const run_cwasm_cache_cli = b.addRunArtifact(cwasm_cache_driver);
        run_cwasm_cache_cli.addFileArg(exe.getEmittedBin());
        run_cwasm_cache_cli.addFileArg(b.path("tests/coldstart/hello_stdout.wasm"));
        _ = run_cwasm_cache_cli.addOutputDirectoryArg("cwasm-cache-scratch");
        run_cwasm_cache_cli.expectExitCode(0);
        test_step.dependOn(&run_cwasm_cache_cli.step);
        test_jit_step.dependOn(&run_cwasm_cache_cli.step);
        test_cwasm_cache_step.dependOn(&run_cwasm_cache_cli.step);
    }

    // #1141: AOT-only builds never compile in-process, so the cache flags
    // must be rejected rather than silently ignored.
    if (!jit) {
        for ([_][]const []const u8{
            &.{ "run", "--cache", "tests/coldstart/noop.wasm" },
            &.{ "run", "--cache-clear" },
            &.{ "serve", "--cache=cwasm-cache", "component.wasm" },
            &.{ "serve", "--cache-clear" },
        }) |args| {
            const reject = b.addRunArtifact(exe);
            reject.addArgs(args);
            reject.expectExitCode(2);
            reject.expectStdErrMatch("requires a `-Djit=true` build");
            test_step.dependOn(&reject.step);
            test_cwasm_cache_step.dependOn(&reject.step);
        }
    }

    // #854: in-process JIT smoke test for components. Only meaningful
    // for a `-Djit=true` build — spawns the just-built `zamr` directly
    // against `stdio-echo.wasm` (the canonical end-to-end WASI-P2
    // fixture, #156) with no sibling `.cwasm.json` manifest in sight,
    // proving the component in-process JIT path compiles every core
    // module and instantiates in one process/one command. Gated on
    // `aot_trampoline_pool_target` (not just `aot_executable_target`)
    // because `stdio-echo.wasm`'s WASI preview1 imports need the
    // host-import trampoline pool, unsupported on Windows / macOS-aarch64
    // (see the `760-aot-cli-exit` regression gate above for the same
    // rationale).
    if (jit and aot_trampoline_pool_target) {
        const jit_component_smoke = b.addRunArtifact(exe);
        jit_component_smoke.addArg("run");
        jit_component_smoke.addFileArg(b.path("src/component/fixtures/stdio-echo.wasm"));
        jit_component_smoke.setStdIn(.{ .bytes = "hello\n" });
        jit_component_smoke.expectExitCode(0);
        jit_component_smoke.expectStdOutEqual("echo: hello\n");
        test_step.dependOn(&jit_component_smoke.step);
        test_jit_step.dependOn(&jit_component_smoke.step);
        test_lazy_jit_step.dependOn(&jit_component_smoke.step);

        // #889 follow-up: `expectExitCode`/`expectStdOutEqual` above
        // can't see this — Zig's `DebugAllocator` leak diagnostics print
        // to stderr but deliberately "do not affect return code" (see
        // lib/std/start.zig's `callMain`), so a `compileCoreWasmCached`
        // in-memory lazy-JIT leak (like the `lazy_local_indices` /
        // `needs_trampoline` ownership bug this regression-tests) would
        // otherwise pass the checks above silently. `Step.Run`'s check
        // list only supports match/exact assertions, not "must not
        // contain", so capture stderr from a second identical run and
        // fail the build via `grep` if it contains a leak diagnostic —
        // deliberately not asserting exact stderr content, since
        // unrelated compiler debug-log lines also land there and vary
        // with optimizer behavior / log level.
        if (lazy_jit) {
            const jit_component_smoke_leak_check = b.addRunArtifact(exe);
            jit_component_smoke_leak_check.addArg("run");
            jit_component_smoke_leak_check.addFileArg(b.path("src/component/fixtures/stdio-echo.wasm"));
            jit_component_smoke_leak_check.setStdIn(.{ .bytes = "hello\n" });
            jit_component_smoke_leak_check.expectExitCode(0);
            const captured_stderr = jit_component_smoke_leak_check.captureStdErr(.{});
            const check_no_leak = b.addSystemCommand(&.{
                "sh", "-c", "! grep -qiE 'DebugAllocator|leaked' \"$0\"",
            });
            check_no_leak.addFileArg(captured_stderr);
            check_no_leak.setName("check jit_component_smoke has no DebugAllocator leaks");
            test_step.dependOn(&check_no_leak.step);
            test_lazy_jit_step.dependOn(&check_no_leak.step);
        }
    }

    // #918 regression: `zamr serve` must shut down cleanly (exit 0) on
    // SIGINT/SIGTERM rather than dying from the signal (macOS
    // `Popen(-2)`) or wedging in `accept` until force-killed (Linux). A
    // small driver (tests/component-http-shutdown/driver.zig) spawns
    // `zamr serve --addr=127.0.0.1:0 http-service.wasm`, scrapes the
    // kernel-assigned port from stdout, confirms one `GET / -> 200`
    // request, then sends SIGINT and requires a *bounded, clean* exit 0.
    //
    // Gated on `jit` (the `-Djit=true` CI jobs build the in-process JIT
    // needed to compile the ~3 MB P3 component in one process) and
    // `aot_trampoline_pool_target` (its WASI imports need the host-import
    // trampoline pool, unsupported on Windows / macOS-aarch64, same as
    // `jit_component_smoke`). Also Linux-only because the driver drives
    // the child with raw Linux `kill`/socket syscalls.
    if (jit and aot_trampoline_pool_target and target.result.os.tag == .linux) {
        const http_shutdown_driver = b.addExecutable(.{
            .name = "component-http-shutdown-driver",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tests/component-http-shutdown/driver.zig"),
                .target = b.graph.host,
                .optimize = .debug,
            }),
        });
        const run_http_shutdown = b.addRunArtifact(http_shutdown_driver);
        run_http_shutdown.addFileArg(exe.getEmittedBin());
        run_http_shutdown.addFileArg(b.path("tests/wasi-testsuite/tests/rust/testsuite/wasm32-wasip3/http-service.wasm"));
        run_http_shutdown.expectExitCode(0);
        test_step.dependOn(&run_http_shutdown.step);
        test_jit_step.dependOn(&run_http_shutdown.step);
    }

    // #760 regression: AOT `wasi:cli/exit.exit` must terminate the host
    // process with the requested discriminant rather than returning the
    // post-#714 sentinel through the canon-lower(aot) trampoline. Two
    // hand-rolled WAT fixtures (`tests/regressions/760-aot-cli-exit/`)
    // import `wasi:cli/exit@0.2.0` directly (no preview1 → preview2
    // adapter, so unrelated to the cross-instance #662 blocker that
    // gated the adapter-based command examples) and exit with the ok / err
    // discriminants. Before the fix both crashed the host with SIGSEGV
    // (exit 139) after the wit-bindgen adapter's "host exit
    // implementation didn't exit!" assertion fired on the sentinel
    // return; after the fix the host exits 0 / 1 respectively.
    //
    // Gated on `aot_trampoline_pool_target` (not just
    // `aot_executable_target`) because canon-lower for a host import
    // requires the host-import trampoline pool, which isn't supported
    // on Windows / macOS-aarch64 — running there fails with
    // `[aot reject] ... UnsupportedPlatform` regardless of #760.
    if (aot_trampoline_pool_target) {
        const fixtures = [_]struct { name: []const u8, expected_exit: u8 }{
            .{ .name = "exit-ok.wasm", .expected_exit = 0 },
            .{ .name = "exit-with-code-7.wasm", .expected_exit = 1 },
        };
        for (fixtures) |f| {
            const run = b.addRunArtifact(zamrc);
            run.addArg("run");
            run.addArg("-o");
            _ = run.addOutputFileArg(b.fmt("760-{s}.cwasm", .{f.name}));
            run.addFileArg(b.path(b.fmt("tests/regressions/760-aot-cli-exit/{s}", .{f.name})));
            @import("build/environment.zig").setPath(run, "ZAMR_BIN", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
            run.step.dependOn(b.getInstallStep());
            run.expectExitCode(f.expected_exit);
            test_step.dependOn(&run.step);
        }
    }

    // A trap, a failed import or an exit behind another core module must reach the
    // CLI: the message of the innermost cause and the exit code.
    if (aot_executable_target and target.result.os.tag != .windows) {
        const fixtures = [_]struct { name: []const u8, exit_code: u8 = 1, message: ?[]const u8 = null }{
            .{ .name = "run-divide.wasm", .message = "integer divide by zero" },
            .{ .name = "run-unlinked.wasm", .message = "import 'a.f' failed" },
            .{ .name = "run-exit.wasm", .exit_code = 7 },
        };
        for (fixtures) |f| {
            const file = b.path(b.fmt("tests/regressions/cross-core-trap/{s}", .{f.name}));
            const aot_run = b.addRunArtifact(zamrc);
            aot_run.addArgs(&.{ "run", "-o" });
            _ = aot_run.addOutputFileArg(b.fmt("{s}.cwasm", .{f.name}));
            aot_run.addFileArg(file);
            @import("build/environment.zig").setPath(aot_run, "ZAMR_BIN", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
            aot_run.step.dependOn(b.getInstallStep());
            aot_run.expectExitCode(f.exit_code);
            if (f.message) |message| aot_run.expectStdErrMatch(message);
            test_step.dependOn(&aot_run.step);
            cross_core_trap_step.dependOn(&aot_run.step);
            if (jit) {
                const jit_run = b.addRunArtifact(exe);
                jit_run.addArg("run");
                jit_run.addFileArg(file);
                jit_run.expectExitCode(f.exit_code);
                if (f.message) |message| jit_run.expectStdErrMatch(message);
                test_step.dependOn(&jit_run.step);
                test_jit_step.dependOn(&jit_run.step);
                cross_core_trap_step.dependOn(&jit_run.step);
            }
        }
    }

    // Imports of interfaces that have only types need no provider.
    if (aot_trampoline_pool_target) {
        const run = b.addRunArtifact(zamrc);
        run.addArgs(&.{ "run", "-o" });
        _ = run.addOutputFileArg("type-only-import.cwasm");
        run.addFileArg(b.path("tests/regressions/type-only-import/run.wasm"));
        @import("build/environment.zig").setPath(run, "ZAMR_BIN", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
        run.step.dependOn(b.getInstallStep());
        run.expectExitCode(0);
        test_step.dependOn(&run.step);
    }

    // #1008 regression: a bad unsigned /10 reciprocal made wasi-libc's
    // decimal formatter emit invalid bytes for large values.
    const aot_magic_u32_step = b.step(
        "test-aot-magic-u32",
        "Run the unsigned reciprocal decimal-formatting AOT regression (#1008)",
    );
    if (aot_executable_target) {
        const run = b.addRunArtifact(zamrc);
        run.addArg("run");
        run.addArg("-o");
        _ = run.addOutputFileArg("1008-printf-decimal.cwasm");
        run.addFileArg(b.path("tests/regressions/1008-aot-magic-u32/printf-decimal.wasm"));
        @import("build/environment.zig").setPath(run, "ZAMR_BIN", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
        run.step.dependOn(b.getInstallStep());
        run.expectExitCode(0);
        run.expectStdOutEqual(
            "{\"checksum\":13856768990818897060,\"cases\":[[1385676899,138567689,9]," ++
                "[2147483648,214748364,8],[3000000008,300000000,8]]}\n",
        );
        aot_magic_u32_step.dependOn(&run.step);
        test_step.dependOn(&run.step);
    }

    // #794: load-forwarding soundness gate. Compiles the shipped hand-written
    // wasm corpus with the dedicated Check-11 verify mode
    // (`--verify-ir=load-forwarding`) and requires a clean exit. Check 11 is a
    // SOUND OVER-APPROXIMATION: it never misses an unsound forward but can
    // false-positive on legitimate "snapshot" loads (a load value reused across
    // an aliasing store), which are pervasive in LLVM-optimised wasm. The gated
    // corpus is therefore deliberately limited to hand-written fixtures. The
    // strong, false-positive-free regression net for the #743 / #793 bug class
    // is the differential property fuzzer
    // (`src/compiler/ir/property_test.zig`, `loop_forwarded_load` shape), which
    // executes original vs optimised IR and compares observables.
    const verify_ir_soundness_step = b.step(
        "verify-ir-soundness",
        "Compile the hand-written wasm corpus with the load-forwarding soundness check (#794)",
    );
    if (aot_executable_target) {
        const soundness_fixtures = [_][]const u8{
            "tests/spec-json/linking.trap401.wasm",
            "tests/spec-json/linking.trap413.wasm",
            "tests/spec-json/linking.trap554.wasm",
            "tests/spec-json/linking.trap566.wasm",
            "tests/spec-json/linking.trap592.wasm",
            "tests/coldstart/noop.wasm",
        };
        for (soundness_fixtures) |fixture| {
            const run = b.addRunArtifact(zamrc);
            run.addArgs(&.{ "compile", "--verify-ir=load-forwarding", "-o" });
            _ = run.addOutputFileArg("verified.cwasm");
            run.addFileArg(b.path(fixture));
            run.expectExitCode(0);
            verify_ir_soundness_step.dependOn(&run.step);
            test_step.dependOn(&run.step);
        }
    }

    // #757 `zamrc verify` smoke (no wasmtime required):
    //   * `verify help` → exit 0 + non-empty stdout.
    //   * `verify --wasmtime-bin=/dev/null/nope <wasm>` → spawn fails →
    //     exit 2 (setup error). Exercises the binary-resolution +
    //     "spawn failed = setup error" wiring without needing
    //     wasmtime on the test runner's PATH.
    // Reuses the 339-byte `tests/regressions/760-aot-cli-exit/exit-ok.wasm`
    // (a valid component the AOT precompile accepts) so the smoke
    // gets past the precompile step before the wasmtime spawn fails.
    if (aot_trampoline_pool_target) {
        const verify_help = b.addRunArtifact(zamrc);
        verify_help.addArgs(&.{ "verify", "help" });
        verify_help.expectExitCode(0);
        test_step.dependOn(&verify_help.step);

        const verify_no_wasmtime = b.addRunArtifact(zamrc);
        verify_no_wasmtime.addArgs(&.{ "verify", "--wasmtime-bin=/dev/null/nope-zamrc-757" });
        verify_no_wasmtime.addFileArg(b.path("tests/regressions/760-aot-cli-exit/exit-ok.wasm"));
        @import("build/environment.zig").setPath(verify_no_wasmtime, "ZAMR_BIN", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
        verify_no_wasmtime.step.dependOn(b.getInstallStep());
        verify_no_wasmtime.expectExitCode(2);
        test_step.dependOn(&verify_no_wasmtime.step);
    }

    // Compiler IR passes tests (separate module to avoid root/zamr conflict)
    const passes_test_module = compilerIrTestModule(b, target, optimize, config_module, .passes);
    const passes_tests = b.addTest(.{
        .root_module = passes_test_module,
    });
    const run_passes_tests = b.addRunArtifact(passes_tests);
    test_step.dependOn(&run_passes_tests.step);
    const magic_passes_tests = b.addTest(.{
        .root_module = passes_test_module,
        .filters = &.{ "computeMagicU32", "strengthReduceDivRem" },
    });
    const run_magic_passes_tests = b.addRunArtifact(magic_passes_tests);
    aot_magic_u32_step.dependOn(&run_magic_passes_tests.step);

    // Compiler IR analysis tests
    const analysis_test_module = compilerIrTestModule(b, target, optimize, config_module, .analysis);
    const analysis_tests = b.addTest(.{
        .root_module = analysis_test_module,
    });
    const run_analysis_tests = b.addRunArtifact(analysis_tests);
    test_step.dependOn(&run_analysis_tests.step);

    // Compiler local-init analysis tests
    const local_init_test_module = compilerIrTestModule(b, target, optimize, config_module, .local_init);
    const local_init_tests = b.addTest(.{
        .root_module = local_init_test_module,
    });
    const run_local_init_tests = b.addRunArtifact(local_init_tests);
    test_step.dependOn(&run_local_init_tests.step);

    // Compiler register allocator tests
    const regalloc_test_module = compilerIrTestModule(b, target, optimize, config_module, .regalloc);
    const regalloc_tests = b.addTest(.{
        .root_module = regalloc_test_module,
    });
    const run_regalloc_tests = b.addRunArtifact(regalloc_tests);
    test_step.dependOn(&run_regalloc_tests.step);
    const test_regalloc_step = b.step("test-regalloc", "Run compiler register allocator unit tests");
    test_regalloc_step.dependOn(&run_regalloc_tests.step);

    // Compiler loop-aware live-range splitting tests (#383 / #524). The
    // file's tests were previously not wired into any module and so never
    // ran; this module makes `zig build test` cover them.
    const range_split_test_module = compilerIrTestModule(b, target, optimize, config_module, .range_split);
    const range_split_tests = b.addTest(.{
        .root_module = range_split_test_module,
    });
    const run_range_split_tests = b.addRunArtifact(range_split_tests);
    test_step.dependOn(&run_range_split_tests.step);

    // Compiler IR printer tests
    const ir_print_test_module = compilerIrTestModule(b, target, optimize, config_module, .print_test);
    const ir_print_tests = b.addTest(.{
        .root_module = ir_print_test_module,
    });
    const run_ir_print_tests = b.addRunArtifact(ir_print_tests);
    test_step.dependOn(&run_ir_print_tests.step);

    // IR verifier tests (#624).
    const verifier_test_module = compilerIrTestModule(b, target, optimize, config_module, .verifier);
    const verifier_tests = b.addTest(.{
        .root_module = verifier_test_module,
    });
    const run_verifier_tests = b.addRunArtifact(verifier_tests);
    test_step.dependOn(&run_verifier_tests.step);

    // IR interpreter tests (#736).
    const ir_interp_test_module = compilerIrTestModule(b, target, optimize, config_module, .interp);
    const ir_interp_tests = b.addTest(.{
        .root_module = ir_interp_test_module,
    });
    const run_ir_interp_tests = b.addRunArtifact(ir_interp_tests);
    test_step.dependOn(&run_ir_interp_tests.step);

    // IR deterministic generator tests (#736).
    const ir_fuzz_test_module = compilerIrTestModule(b, target, optimize, config_module, .fuzz);
    const ir_fuzz_tests = b.addTest(.{
        .root_module = ir_fuzz_test_module,
    });
    const run_ir_fuzz_tests = b.addRunArtifact(ir_fuzz_tests);
    test_step.dependOn(&run_ir_fuzz_tests.step);

    // IR optimizer property tests (#736).
    const ir_property_test_module = compilerIrTestModule(b, target, optimize, config_module, .property_test);
    const ir_property_options = b.addOptions();
    ir_property_options.addOption(u32, "iterations", ir_property_iterations);
    ir_property_test_module.addImport("ir_property_options", ir_property_options.createModule());
    const ir_property_tests = b.addTest(.{
        .root_module = ir_property_test_module,
    });
    const run_ir_property_tests = b.addRunArtifact(ir_property_tests);
    test_step.dependOn(&run_ir_property_tests.step);

    // Dominator-aware redundant-load forwarder tests (#391).
    const dom_frl_test_module = compilerIrTestModule(b, target, optimize, config_module, .forward_redundant_loads_dominator);
    const dom_frl_tests = b.addTest(.{
        .root_module = dom_frl_test_module,
    });
    const run_dom_frl_tests = b.addRunArtifact(dom_frl_tests);
    test_step.dependOn(&run_dom_frl_tests.step);

    // Interp-vs-AOT differential tests. Own module (with its own `zamr`
    // alias) so `aot_harness.zig` — which `differential.zig` imports — is
    // reached through the `zamr` module and not duplicated into it. The
    // standalone `aot_harness` module below (used by fuzz targets) must
    // own the file exclusively; pulling it in via the main `zamr` lib
    // module would trigger Zig's "file exists in modules X and Y" error.
    const differential_test_module = b.createModule(.{
        .root_source_file = b.path("src/tests/differential.zig"),
        .target = target,
        .optimize = optimize,
    });
    differential_test_module.addImport("zamr", lib_module);
    const differential_options = b.addOptions();
    differential_options.addOption(bool, "verify_ir_triage", verify_ir_triage);
    differential_test_module.addImport("differential_options", differential_options.createModule());
    const differential_tests = b.addTest(.{
        .root_module = differential_test_module,
    });
    const run_differential_tests = b.addRunArtifact(differential_tests);
    test_step.dependOn(&run_differential_tests.step);
    const magic_differential_tests = b.addTest(.{
        .root_module = differential_test_module,
        .filters = &.{"strength-reduced i32 div/rem_u by 10"},
    });
    const run_magic_differential_tests = b.addRunArtifact(magic_differential_tests);
    aot_magic_u32_step.dependOn(&run_magic_differential_tests.step);

    const simd_nan_step = b.step("test-simd-nan", "Run SIMD NaN conformance tests");
    const simd_nan_tests = b.addTest(.{
        .root_module = differential_test_module,
        .filters = &.{ "unary NaN", "SIMD sqrt NaN classification" },
    });
    simd_nan_step.dependOn(&b.addRunArtifact(simd_nan_tests).step);

    const fp_differential_module = b.createModule(.{
        .root_source_file = b.path("src/tests/fp_differential_test.zig"),
        .target = target,
        // As for ssa_codegen_test.zig, Debug builds need LLVM.
        .optimize = .safe,
    });
    fp_differential_module.addImport("zamr", lib_module);
    fp_differential_module.addImport("zabt", zabt_module);
    const fp_differential_tests = b.addTest(.{ .root_module = fp_differential_module });
    const run_fp_differential_tests = b.addRunArtifact(fp_differential_tests);
    test_step.dependOn(&run_fp_differential_tests.step);
    const fp_differential_step = b.step("test-fp-differential", "Compare scalar float AOT code with the interpreter");
    fp_differential_step.dependOn(&run_fp_differential_tests.step);

    const simd_aot_spec_module = b.createModule(.{
        .root_source_file = b.path("src/tests/simd_aot_spec_test.zig"),
        .target = target,
        .optimize = .safe,
    });
    simd_aot_spec_module.addImport("config", config_module);
    simd_aot_spec_module.addImport("zamr", lib_module);
    simd_aot_spec_module.addImport("zabt", zabt_module);
    const simd_aot_spec_tests = b.addTest(.{ .root_module = simd_aot_spec_module });
    const simd_aot_spec_step = b.step("test-simd-aot-spec", "Run all 66 SIMD-128 & Relaxed-SIMD spec wast files in native AOT mode");
    simd_aot_spec_step.dependOn(&b.addRunArtifact(simd_aot_spec_tests).step);
    const simd_aot_unit_tests = b.addTest(.{ .root_module = simd_aot_spec_module, .filters = &.{"native AOT SIMD-128:"} });
    test_step.dependOn(&b.addRunArtifact(simd_aot_unit_tests).step);

    // Traps must not move across effects, nor effects across traps.
    const trap_order_module = b.createModule(.{
        .root_source_file = b.path("src/tests/trap_order_test.zig"),
        .target = target,
        // The self-hosted x86_64 backend cannot assemble v128_call.zig, so
        // Debug builds need LLVM too.
        .optimize = .safe,
    });
    trap_order_module.addImport("config", config_module);
    trap_order_module.addImport("zamr", lib_module);
    trap_order_module.addImport("zabt", zabt_module);
    const trap_order_tests = b.addTest(.{ .root_module = trap_order_module });
    const run_trap_order_tests = b.addRunArtifact(trap_order_tests);
    test_step.dependOn(&run_trap_order_tests.step);
    b.step("test-trap-order", "Run AOT trap-ordering regression tests").dependOn(&run_trap_order_tests.step);

    // #694: regression test for active elem segments referencing
    // funcidx ≥ 256 (was capped by a fixed 256-entry buffer in
    // `mapCodeExecutable`, silently dropping both the native pointer
    // and the sig_id update for any high-funcidx slot).
    const aot_high_funcidx_module = b.createModule(.{
        .root_source_file = b.path("src/tests/aot_high_funcidx_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    aot_high_funcidx_module.addImport("zamr", lib_module);
    const aot_high_funcidx_tests = b.addTest(.{
        .root_module = aot_high_funcidx_module,
    });
    const run_aot_high_funcidx_tests = b.addRunArtifact(aot_high_funcidx_tests);
    test_step.dependOn(&run_aot_high_funcidx_tests.step);

    // #859: thread-safety stress test for the in-process JIT compile
    // entry points — N threads independently compile+load+instantiate+
    // execute+destroy a small AOT module concurrently and each must
    // observe the correct, uncorrupted result for its own distinct input.
    const jit_thread_safety_module = b.createModule(.{
        .root_source_file = b.path("src/tests/jit_thread_safety_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    jit_thread_safety_module.addImport("zamr", lib_module);
    const jit_thread_safety_tests = b.addTest(.{
        .root_module = jit_thread_safety_module,
    });
    const run_jit_thread_safety_tests = b.addRunArtifact(jit_thread_safety_tests);
    test_step.dependOn(&run_jit_thread_safety_tests.step);
    test_jit_step.dependOn(&run_jit_thread_safety_tests.step);

    // #860: fast/baseline compile preset correctness + compile-time
    // comparison against the full pipeline (CoreMark fixture).
    const jit_fast_preset_module = b.createModule(.{
        .root_source_file = b.path("src/tests/jit_fast_preset_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    jit_fast_preset_module.addImport("zamr", lib_module);
    jit_fast_preset_module.addAnonymousImport("coremark_wasm", .{
        .root_source_file = b.path("tests/benchmarks/coremark/coremark_wasi.wasm"),
    });
    const jit_fast_preset_tests = b.addTest(.{
        .root_module = jit_fast_preset_module,
    });
    const run_jit_fast_preset_tests = b.addRunArtifact(jit_fast_preset_tests);
    test_step.dependOn(&run_jit_fast_preset_tests.step);
    test_jit_step.dependOn(&run_jit_fast_preset_tests.step);

    // #1145: CLI sandboxing limits (--fuel, --timeout, --max-memory,
    // --max-table-elements) and --invoke end-to-end runtime + CLI tests.
    const cli_sandbox_module = b.createModule(.{
        .root_source_file = b.path("src/tests/cli_sandbox_invoke_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    cli_sandbox_module.addImport("zamr", lib_module);
    cli_sandbox_module.addImport("zabt", zabt_module);
    const cli_sandbox_tests = b.addTest(.{
        .root_module = cli_sandbox_module,
    });
    const run_cli_sandbox_tests = b.addRunArtifact(cli_sandbox_tests);
    @import("build/environment.zig").setPath(run_cli_sandbox_tests, "ZAMR_BIN", exe.getEmittedBin());
    @import("build/environment.zig").setPath(run_cli_sandbox_tests, "ZAMRC_BIN", zamrc.getEmittedBin());
    const test_cli_sandbox_step = b.step(
        "test-cli-sandbox",
        "Run CLI sandboxing limits and --invoke integration tests (#1145)",
    );
    const cli_sandbox_blocking_module = b.createModule(.{
        .root_source_file = b.path("src/tests/cli_sandbox_blocking_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    cli_sandbox_blocking_module.addImport("zamr", lib_module);
    const cli_sandbox_blocking_tests = b.addTest(.{
        .root_module = cli_sandbox_blocking_module,
    });
    const run_cli_sandbox_blocking_tests = b.addRunArtifact(cli_sandbox_blocking_tests);
    @import("build/environment.zig").setPath(run_cli_sandbox_blocking_tests, "ZAMR_BIN", exe.getEmittedBin());
    @import("build/environment.zig").setPath(run_cli_sandbox_blocking_tests, "ZAMRC_BIN", zamrc.getEmittedBin());
    const cli_pipe_io_module = b.createModule(.{
        .root_source_file = b.path("src/tests/cli_pipe_io_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    cli_pipe_io_module.addImport("zamr", lib_module);
    const run_cli_pipe_io_tests = b.addRunArtifact(b.addTest(.{
        .root_module = cli_pipe_io_module,
    }));
    @import("build/environment.zig").setPath(run_cli_pipe_io_tests, "ZAMR_BIN", exe.getEmittedBin());
    @import("build/environment.zig").setPath(run_cli_pipe_io_tests, "ZAMRC_BIN", zamrc.getEmittedBin());
    test_cli_sandbox_step.dependOn(&run_cli_sandbox_tests.step);
    test_cli_sandbox_step.dependOn(&run_cli_sandbox_blocking_tests.step);
    const cli_paths_module = b.createModule(.{
        .root_source_file = b.path("src/tests/cli_paths_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    cli_paths_module.addImport("zamr", lib_module);
    cli_paths_module.addImport("zabt", zabt_module);
    const run_cli_paths_tests = b.addRunArtifact(b.addTest(.{ .root_module = cli_paths_module }));
    @import("build/environment.zig").setPath(run_cli_paths_tests, "ZAMR_BIN", exe.getEmittedBin());
    @import("build/environment.zig").setPath(run_cli_paths_tests, "ZAMRC_BIN", zamrc.getEmittedBin());
    test_cli_sandbox_step.dependOn(&run_cli_paths_tests.step);
    test_step.dependOn(&run_cli_paths_tests.step);
    test_jit_step.dependOn(&run_cli_paths_tests.step);
    const cli_zamrc_module = b.createModule(.{
        .root_source_file = b.path("src/tests/cli_zamrc_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    cli_zamrc_module.addImport("zamr", lib_module);
    const run_cli_zamrc_tests = b.addRunArtifact(b.addTest(.{ .root_module = cli_zamrc_module }));
    @import("build/environment.zig").setPath(run_cli_zamrc_tests, "ZAMR_BIN", exe.getEmittedBin());
    @import("build/environment.zig").setPath(run_cli_zamrc_tests, "ZAMRC_BIN", zamrc.getEmittedBin());
    test_cli_sandbox_step.dependOn(&run_cli_zamrc_tests.step);
    test_step.dependOn(&run_cli_zamrc_tests.step);
    test_cli_sandbox_step.dependOn(&run_cli_pipe_io_tests.step);
    test_step.dependOn(&run_cli_sandbox_tests.step);
    test_step.dependOn(&run_cli_sandbox_blocking_tests.step);
    test_step.dependOn(&run_cli_pipe_io_tests.step);
    test_jit_step.dependOn(&run_cli_sandbox_tests.step);
    test_jit_step.dependOn(&run_cli_sandbox_blocking_tests.step);
    test_jit_step.dependOn(&run_cli_pipe_io_tests.step);
    wasi_threads_test_step.dependOn(&run_cli_sandbox_blocking_tests.step);

    // Miscompiles of the optimizing backend, reduced from random programs.
    const ssa_codegen_module = b.createModule(.{
        .root_source_file = b.path("src/tests/ssa_codegen_test.zig"),
        .target = target,
        // The self-hosted x86_64 backend cannot assemble v128_call.zig, so
        // Debug builds need LLVM too.
        .optimize = .safe,
    });
    ssa_codegen_module.addImport("zamr", lib_module);
    ssa_codegen_module.addImport("zabt", zabt_module);
    const run_ssa_codegen_tests = b.addRunArtifact(b.addTest(.{ .root_module = ssa_codegen_module }));
    test_step.dependOn(&run_ssa_codegen_tests.step);
    test_jit_step.dependOn(&run_ssa_codegen_tests.step);

    // #1138: single-pass x86-64 baseline JIT (Tier 0) & background SSA
    // tiering (Tier 1) unit, differential, trap, concurrency, and latency tests.
    const baseline_jit_module = b.createModule(.{
        .root_source_file = b.path("src/tests/baseline_jit_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    baseline_jit_module.addImport("zamr", lib_module);
    baseline_jit_module.addAnonymousImport("coremark_wasm", .{
        .root_source_file = b.path("tests/benchmarks/coremark/coremark_wasi.wasm"),
    });
    const baseline_jit_tests = b.addTest(.{
        .root_module = baseline_jit_module,
    });
    const run_baseline_jit_tests = b.addRunArtifact(baseline_jit_tests);
    test_step.dependOn(&run_baseline_jit_tests.step);
    test_jit_step.dependOn(&run_baseline_jit_tests.step);
    test_lazy_jit_step.dependOn(&run_baseline_jit_tests.step);
    const osr_jit_module = b.createModule(.{
        .root_source_file = b.path("src/tests/osr_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    osr_jit_module.addImport("zamr", lib_module);
    osr_jit_module.addImport("zabt", zabt_module);
    const run_osr_jit_tests = b.addRunArtifact(b.addTest(.{ .root_module = osr_jit_module }));
    test_step.dependOn(&run_osr_jit_tests.step);
    test_jit_step.dependOn(&run_osr_jit_tests.step);
    test_lazy_jit_step.dependOn(&run_osr_jit_tests.step);

    const test_baseline_jit_step = b.step("test-baseline-jit", "Run Tier-0 baseline, Tier-1 tiering & OSR JIT tests");
    test_baseline_jit_step.dependOn(&run_baseline_jit_tests.step);
    test_baseline_jit_step.dependOn(&run_osr_jit_tests.step);

    // #862/#890: lazy-JIT design-spike prototype (leaf functions only,
    // x86_64/aarch64). Self-skips via `config.lazy_jit`/arch checks when
    // not built with `-Djit=true -Dlazy_jit=true`.
    const lazy_jit_spike_module = b.createModule(.{
        .root_source_file = b.path("src/tests/lazy_jit_spike_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    lazy_jit_spike_module.addImport("zamr", lib_module);
    lazy_jit_spike_module.addAnonymousImport("lazy_bench_fixture_wasm", .{
        .root_source_file = b.path("src/tests/lazy_bench_fixture.wasm"),
    });
    const lazy_jit_spike_tests = b.addTest(.{
        .root_module = lazy_jit_spike_module,
    });
    const run_lazy_jit_spike_tests = b.addRunArtifact(lazy_jit_spike_tests);
    test_step.dependOn(&run_lazy_jit_spike_tests.step);
    test_lazy_jit_step.dependOn(&run_lazy_jit_spike_tests.step);

    // #625 phase 1: AOT-backed component-core smoke test. Lives in its
    // own test step for the same reason `differential.zig` does:
    // `aot_harness.zig` cannot be pulled into the `zamr` lib module
    // (it's already owned by the test runners that route through it).
    const component_aot_smoke_module = b.createModule(.{
        .root_source_file = b.path("src/tests/component_aot_smoke_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    component_aot_smoke_module.addImport("zamr", lib_module);
    component_aot_smoke_module.addImport("zabt", zabt_module);
    const component_aot_smoke_tests = b.addTest(.{
        .root_module = component_aot_smoke_module,
    });
    const run_component_aot_smoke_tests = b.addRunArtifact(component_aot_smoke_tests);
    test_step.dependOn(&run_component_aot_smoke_tests.step);

    // Phase 2: precompile → manifest → loadManifest → instantiate
    // round-trip test (#625). Uses the same separate-module pattern
    // as the phase 1 smoke test above.
    const component_precompile_module = b.createModule(.{
        .root_source_file = b.path("src/tests/component_precompile_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    component_precompile_module.addImport("zamr", lib_module);
    component_precompile_module.addAnonymousImport("lazy_jit_tables", .{
        .root_source_file = b.path("tests/regressions/lazy-jit-tables/tables.wasm"),
    });
    const component_precompile_tests = b.addTest(.{
        .root_module = component_precompile_module,
    });
    const run_component_precompile_tests = b.addRunArtifact(component_precompile_tests);
    test_step.dependOn(&run_component_precompile_tests.step);
    test_lazy_jit_step.dependOn(&run_component_precompile_tests.step);

    // #676: zamrc compile-component must recurse into nested
    // sub-components (the dominant shape of `zabt component
    // compose -d` / `wasm-tools compose` output). Companion to the
    // single-core round-trip above.
    const component_precompile_nested_module = b.createModule(.{
        .root_source_file = b.path("src/tests/component_precompile_nested_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    component_precompile_nested_module.addImport("zamr", lib_module);
    const component_precompile_nested_tests = b.addTest(.{
        .root_module = component_precompile_nested_module,
    });
    const run_component_precompile_nested_tests = b.addRunArtifact(component_precompile_nested_tests);
    test_step.dependOn(&run_component_precompile_nested_tests.step);
    test_lazy_jit_step.dependOn(&run_component_precompile_nested_tests.step);

    const component_instance_limit_module = b.createModule(.{
        .root_source_file = b.path("src/tests/component_instance_limit_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    component_instance_limit_module.addImport("zamr", lib_module);
    const component_instance_limit_tests = b.addTest(.{
        .root_module = component_instance_limit_module,
    });
    const run_component_instance_limit_tests = b.addRunArtifact(component_instance_limit_tests);
    test_step.dependOn(&run_component_instance_limit_tests.step);
    test_lazy_jit_step.dependOn(&run_component_instance_limit_tests.step);

    // #1141: content-keyed `.cwasm` compile cache (key derivation,
    // integrity checks, atomic publish, clear, cache-aware compiles).
    const cwasm_cache_module = b.createModule(.{
        .root_source_file = b.path("src/tests/cwasm_cache_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    cwasm_cache_module.addImport("zamr", lib_module);
    const cwasm_cache_tests = b.addTest(.{
        .root_module = cwasm_cache_module,
    });
    const run_cwasm_cache_tests = b.addRunArtifact(cwasm_cache_tests);
    test_step.dependOn(&run_cwasm_cache_tests.step);
    test_jit_step.dependOn(&run_cwasm_cache_tests.step);
    test_cwasm_cache_step.dependOn(&run_cwasm_cache_tests.step);

    // Compiler output must not depend on the number of threads.
    const compile_jobs_module = b.createModule(.{
        .root_source_file = b.path("src/tests/compile_jobs_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    compile_jobs_module.addImport("zamr", lib_module);
    const compile_jobs_tests = b.addTest(.{
        .root_module = compile_jobs_module,
    });
    test_step.dependOn(&b.addRunArtifact(compile_jobs_tests).step);

    // Phase 3: canon.lift dispatches onto AOT cores (#625).
    const component_aot_canonlift_module = b.createModule(.{
        .root_source_file = b.path("src/tests/component_aot_canonlift_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    component_aot_canonlift_module.addImport("zamr", lib_module);
    const component_aot_canonlift_tests = b.addTest(.{
        .root_module = component_aot_canonlift_module,
    });
    const run_component_aot_canonlift_tests = b.addRunArtifact(component_aot_canonlift_tests);
    test_step.dependOn(&run_component_aot_canonlift_tests.step);

    // A mutable global that several core modules use.
    const shared_globals_module = b.createModule(.{
        .root_source_file = b.path("src/tests/shared_globals_test.zig"),
        .target = target,
        // The self-hosted x86_64 backend cannot assemble v128_call.zig, so
        // Debug builds need LLVM too.
        .optimize = .safe,
    });
    shared_globals_module.addImport("zamr", lib_module);
    shared_globals_module.addAnonymousImport("shared_globals_cores", .{
        .root_source_file = b.path("tests/regressions/shared-globals/cores.wasm"),
    });
    const run_shared_globals_tests = b.addRunArtifact(b.addTest(.{ .root_module = shared_globals_module }));
    test_step.dependOn(&run_shared_globals_tests.step);
    test_jit_step.dependOn(&run_shared_globals_tests.step);
    test_lazy_jit_step.dependOn(&run_shared_globals_tests.step);
    shared_globals_step.dependOn(&run_shared_globals_tests.step);

    // Function references in tables and globals retain their owning core instance.
    const shared_tables_module = b.createModule(.{
        .root_source_file = b.path("src/tests/shared_tables_test.zig"),
        .target = target,
        .optimize = .safe,
    });
    shared_tables_module.addImport("zamr", lib_module);
    shared_tables_module.addAnonymousImport("shared_tables_cores", .{
        .root_source_file = b.path("tests/regressions/shared-tables/cores.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_failed_start", .{
        .root_source_file = b.path("tests/regressions/shared-tables/failed-start.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_failed_segments", .{
        .root_source_file = b.path("tests/regressions/shared-tables/failed-segments.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_immutable_global", .{
        .root_source_file = b.path("tests/regressions/shared-tables/immutable-global.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_immutable_global_aot", .{
        .root_source_file = b.path("tests/regressions/shared-tables/immutable-global-aot.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_repeated_core", .{
        .root_source_file = b.path("tests/regressions/shared-tables/repeated-core.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_late_table", .{
        .root_source_file = b.path("tests/regressions/shared-tables/late-table.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_late_table_ops", .{
        .root_source_file = b.path("tests/regressions/shared-tables/late-table-ops.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_globals_overrun", .{
        .root_source_file = b.path("tests/regressions/shared-tables/globals-overrun.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_late_global", .{
        .root_source_file = b.path("tests/regressions/shared-tables/late-global.wasm"),
    });
    shared_tables_module.addAnonymousImport("shared_tables_reexported_table", .{
        .root_source_file = b.path("tests/regressions/shared-tables/reexported-table.wasm"),
    });
    const run_shared_tables_tests = b.addRunArtifact(b.addTest(.{ .root_module = shared_tables_module }));
    test_step.dependOn(&run_shared_tables_tests.step);
    test_jit_step.dependOn(&run_shared_tables_tests.step);
    test_lazy_jit_step.dependOn(&run_shared_tables_tests.step);
    shared_tables_step.dependOn(&run_shared_tables_tests.step);

    // What the index spaces of components name.
    const index_spaces_module = b.createModule(.{
        .root_source_file = b.path("src/tests/index_spaces_test.zig"),
        .target = target,
        .optimize = .safe,
    });
    index_spaces_module.addImport("zamr", lib_module);
    for ([_][]const u8{ "outer-alias", "outer-alias-start", "outer-alias-types", "func-exports", "host-func-args" }) |name| {
        index_spaces_module.addAnonymousImport(b.fmt("index_spaces_{s}", .{name}), .{
            .root_source_file = b.path(b.fmt("tests/regressions/index-spaces/{s}.wasm", .{name})),
        });
    }
    const run_index_spaces_tests = b.addRunArtifact(b.addTest(.{ .root_module = index_spaces_module }));
    test_step.dependOn(&run_index_spaces_tests.step);
    test_jit_step.dependOn(&run_index_spaces_tests.step);
    test_lazy_jit_step.dependOn(&run_index_spaces_tests.step);
    b.step("test-index-spaces", "Instantiate and call what the index spaces of components name").dependOn(&run_index_spaces_tests.step);

    // A trap behind an import of another core module or component.
    const cross_core_trap_module = b.createModule(.{
        .root_source_file = b.path("src/tests/cross_core_trap_test.zig"),
        .target = target,
        // The self-hosted x86_64 backend cannot assemble v128_call.zig, so
        // Debug builds need LLVM too.
        .optimize = .safe,
    });
    cross_core_trap_module.addImport("zamr", lib_module);
    for ([_][]const u8{ "cores", "components", "http", "reenter", "start", "async", "exit", "start-exit", "run-exit", "values", "numbers", "resources", "poll", "cancel", "thread", "post-return", "ready-thread", "strings", "memory", "stdio" }) |name| {
        cross_core_trap_module.addAnonymousImport(b.fmt("cross_core_trap_{s}", .{name}), .{
            .root_source_file = b.path(b.fmt("tests/regressions/cross-core-trap/{s}.wasm", .{name})),
        });
    }
    for ([_][]const u8{ "values", "resources", "strings" }) |name| {
        cross_core_trap_module.addAnonymousImport(b.fmt("cross_core_trap_{s}_table", .{name}), .{
            .root_source_file = b.path(b.fmt("tests/regressions/cross-core-trap/{s}.txt", .{name})),
        });
    }
    const run_cross_core_trap_tests = b.addRunArtifact(b.addTest(.{ .root_module = cross_core_trap_module }));
    test_step.dependOn(&run_cross_core_trap_tests.step);
    test_jit_step.dependOn(&run_cross_core_trap_tests.step);
    test_lazy_jit_step.dependOn(&run_cross_core_trap_tests.step);
    cross_core_trap_step.dependOn(&run_cross_core_trap_tests.step);
    // Cancelling a task only interrupts a guest in these builds.
    if (lib_wasi_threads) {
        aot_thread_spawn_step.dependOn(&run_cross_core_trap_tests.step);
        thread_lifecycle_test_step.dependOn(&run_cross_core_trap_tests.step);
    }

    const serve_p3_module = b.createModule(.{
        .root_source_file = b.path("src/tests/serve_p3_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    serve_p3_module.addImport("zamr", lib_module);
    for ([_][]const u8{ "handler", "body", "body-p2", "length" }) |name| {
        serve_p3_module.addAnonymousImport(b.fmt("serve_p3_{s}", .{name}), .{
            .root_source_file = b.path(b.fmt("tests/regressions/serve-p3/{s}.wasm", .{name})),
        });
    }
    const run_serve_p3_tests = b.addRunArtifact(b.addTest(.{ .root_module = serve_p3_module }));
    test_step.dependOn(&run_serve_p3_tests.step);
    const serve_poller_module = b.createModule(.{
        .root_source_file = b.path("src/tests/serve_poller_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    serve_poller_module.addImport("zamr", lib_module);
    const run_serve_poller_tests = b.addRunArtifact(b.addTest(.{ .root_module = serve_poller_module }));
    test_step.dependOn(&run_serve_poller_tests.step);
    const test_serve_p3_step = b.step("test-serve-p3", "Run `zamr serve` tests with WASI P3 and 0.2 handlers, and of its connections");
    test_serve_p3_step.dependOn(&run_serve_p3_tests.step);
    test_serve_p3_step.dependOn(&run_serve_poller_tests.step);

    // WASI v0.3.3 cumulative component conformance suite (map<K, V>,
    // implements/@external-id, wasi:http/filter@0.3.3, wasi:clocks/timezone@0.3.3,
    // and cooperative threading 0x26..0x2d across interpreter and AOT).
    const wasi_0_3_3_module = b.createModule(.{
        .root_source_file = b.path("src/tests/wasi_0_3_3_conformance_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    wasi_0_3_3_module.addImport("zamr", lib_module);
    const wasi_0_3_3_tests = b.addTest(.{
        .root_module = wasi_0_3_3_module,
    });
    const run_wasi_0_3_3_tests = b.addRunArtifact(wasi_0_3_3_tests);
    test_step.dependOn(&run_wasi_0_3_3_tests.step);
    const test_wasi_0_3_3_step = b.step(
        "test-wasi-0-3-3",
        "Run WASI 0.3.3 component conformance tests (map, implements, http/filter, cooperative threading)",
    );
    test_wasi_0_3_3_step.dependOn(&run_wasi_0_3_3_tests.step);

    // #1134: wit-zigar comptime host bindings, embedded AOT cores, std.Io
    // zero-copy WASI 0.3 streams, and stackful async coroutines.
    const component_wit_zigar_module = b.createModule(.{
        .root_source_file = b.path("src/tests/component_wit_zigar_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    component_wit_zigar_module.addImport("zamr", lib_module);
    const component_wit_zigar_tests = b.addTest(.{
        .root_module = component_wit_zigar_module,
    });
    const run_component_wit_zigar_tests = b.addRunArtifact(component_wit_zigar_tests);

    const component_embed_helper_module = b.createModule(.{
        .root_source_file = b.path("build/component_embed.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const component_embed_helper_tests = b.addTest(.{
        .root_module = component_embed_helper_module,
    });
    const run_component_embed_helper_tests = b.addRunArtifact(component_embed_helper_tests);

    const test_wit_zigar_step = b.step(
        "test-wit-zigar",
        "Run #1134 wit-zigar comptime bindings, embedded AOT, zero-copy stream<u8>, and coroutine tests",
    );
    test_wit_zigar_step.dependOn(&run_component_wit_zigar_tests.step);
    test_wit_zigar_step.dependOn(&run_component_embed_helper_tests.step);
    test_step.dependOn(&run_component_wit_zigar_tests.step);
    test_step.dependOn(&run_component_embed_helper_tests.step);

    // Cold-start budget tests (issue #395). In-process timing companion
    // to the subprocess harness in #394. Compile a 36-byte noop wasm
    // through the just-built `zamrc` to produce a `.cwasm` fixture, then
    // run two timing tests asserting Zamr-internal load+invoke stays
    // under fixed budgets. Disable with `-Dskip-coldstart=true`.
    if (aot_executable_target) {
        const zamrc_compile_noop = b.addRunArtifact(zamrc);
        zamrc_compile_noop.addArg("compile");
        zamrc_compile_noop.addFileArg(b.path("tests/coldstart/noop.wasm"));
        zamrc_compile_noop.addArg("-o");
        const noop_cwasm = zamrc_compile_noop.addOutputFileArg("noop.cwasm");

        const coldstart_options = b.addOptions();
        coldstart_options.addOption(bool, "skip", skip_coldstart);

        const coldstart_test_module = b.createModule(.{
            .root_source_file = b.path("src/tests/coldstart_test.zig"),
            .target = target,
            .optimize = .fast,
        });
        coldstart_test_module.addImport("zamr", lib_module);
        coldstart_test_module.addImport("coldstart_options", coldstart_options.createModule());
        coldstart_test_module.addAnonymousImport("noop_wasm", .{
            .root_source_file = b.path("tests/coldstart/noop.wasm"),
        });
        coldstart_test_module.addAnonymousImport("noop_cwasm", .{
            .root_source_file = noop_cwasm,
        });

        const coldstart_tests = b.addTest(.{
            .root_module = coldstart_test_module,
        });
        const run_coldstart_tests = b.addRunArtifact(coldstart_tests);
        test_step.dependOn(&run_coldstart_tests.step);
    }

    // ── WASI sockets (#437) end-to-end ────────────────────────────────
    // Previously compiled a tiny `wasm32-wasi` echo server and drove
    // `zamr run --listen=…` against it. Removed in #644 alongside the
    // AOT-only CLI policy: plain core wasm is no longer accepted by
    // `zamr run`, and `--listen` on core wasm depended on the
    // interpreter `runWasm` path which no longer exists. The
    // socket-preopen plumbing it exercised lives in the library
    // (`WasiCtx.addPreopenSocket`) and is covered by lower-level
    // tests in `src/wasi/`.

    // ── Benchmark ─────────────────────────────────────────────────────
    const bench_module = b.createModule(.{
        .root_source_file = b.path("src/bench_codegen.zig"),
        .target = target,
        .optimize = .fast,
        // Darwin's clock_gettime lives in libSystem; the timer needs libc
        // linked. Linux uses a raw syscall and Windows uses ntdll, so libc
        // is only required here.
        .link_libc = if (target.result.os.tag.isDarwin()) true else null,
    });
    bench_module.addImport("config", config_module);

    const bench_exe = b.addExecutable(.{
        .name = "codegen-bench",
        .root_module = bench_module,
    });

    const run_bench = b.addRunArtifact(bench_exe);
    const bench_step = b.step("bench", "Run codegen benchmarks");
    if (bench_target) {
        const install_bench = b.addInstallArtifact(bench_exe, .{});
        bench_step.dependOn(&install_bench.step);
    }
    bench_step.dependOn(&run_bench.step);

    const bench_codegen_report_module = b.createModule(.{
        .root_source_file = b.path("scripts/bench_codegen_report.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    });
    const bench_codegen_report_exe = b.addExecutable(.{
        .name = "bench-codegen-report",
        .root_module = bench_codegen_report_module,
    });
    b.step("build-bench-codegen-report", "Build codegen benchmark comparison report tool")
        .dependOn(&b.addInstallArtifact(bench_codegen_report_exe, .{}).step);
    const bench_codegen_report_tests = b.addTest(.{
        .name = "bench-codegen-report-tests",
        .root_module = bench_codegen_report_module,
    });
    const run_bench_codegen_report_tests = b.addRunArtifact(bench_codegen_report_tests);
    run_bench_codegen_report_tests.setCwd(b.path("."));
    run_bench_codegen_report_tests.addFileInput(b.path("src/compiler/bench_codegen.zig"));
    run_bench_codegen_report_tests.addFileInput(b.path(".github/workflows/bench.yml"));
    b.step("test-bench-codegen-report", "Test codegen benchmark comparison report tool")
        .dependOn(&run_bench_codegen_report_tests.step);

    // ── Fuzz harnesses ────────────────────────────────────────────────
    // CLI binaries that replay corpus inputs through a specific
    // pipeline (core loader / component loader / interp / aot /
    // interp-vs-aot diff) and leave
    // a reproducer at <crashes>/in-flight.wasm if the process aborts.
    // See src/tests/fuzz/common.zig, tests/fuzz/README.md, and
    // .github/workflows/fuzz.yml.
    const aot_harness_module = b.createModule(.{
        .root_source_file = b.path("src/tests/aot_harness.zig"),
        .target = target,
        .optimize = optimize,
    });
    aot_harness_module.addImport("zamr", lib_module);

    // ── CoreMark AOT runner ────────────────────────────────────────────
    // Loads a CoreMark wasi `.wasm` and executes it through the Zig AOT
    // backend (same pipeline as differential tests). Replaces the old
    // C-based standalone coremark runner for gating the Zig backend on
    // real CoreMark workloads.
    const coremark_module = b.createModule(.{
        .root_source_file = b.path("src/tests/coremark_aot_runner.zig"),
        .target = target,
        .optimize = .fast,
    });
    coremark_module.addImport("zamr", lib_module);

    const coremark_exe = b.addExecutable(.{
        .name = "coremark-aot-runner",
        .root_module = coremark_module,
    });

    const run_coremark_nofp = b.addRunArtifact(coremark_exe);
    run_coremark_nofp.addArg("tests/benchmarks/coremark/coremark_wasi_nofp.wasm");
    const run_coremark_fp = b.addRunArtifact(coremark_exe);
    run_coremark_fp.addArg("tests/benchmarks/coremark/coremark_wasi.wasm");
    const coremark_step = b.step(
        "coremark-aot",
        "Run the CoreMark wasi benchmarks through the Zig AOT backend",
    );
    if (aot_executable_target) {
        const install_coremark = b.addInstallArtifact(coremark_exe, .{});
        coremark_step.dependOn(&install_coremark.step);
    }
    coremark_step.dependOn(&run_coremark_nofp.step);
    coremark_step.dependOn(&run_coremark_fp.step);

    // ── CoreMark profile runner ────────────────────────────────────────
    // SIGPROF-based sampling profiler for the CoreMark AOT, plus
    // disassembly of the top-3 hot functions. Linux + aarch64/x86_64
    // only — see src/tests/profile/sigprof.zig. See
    // tests/benchmarks/coremark/README.md "Profiling" section.
    const coremark_profile_module = b.createModule(.{
        .root_source_file = b.path("src/tests/coremark_profile_runner.zig"),
        .target = target,
        .optimize = .fast,
    });
    coremark_profile_module.addImport("zamr", lib_module);

    const coremark_profile_exe = b.addExecutable(.{
        .name = "coremark-profile-runner",
        .root_module = coremark_profile_module,
    });

    const run_coremark_profile = b.addRunArtifact(coremark_profile_exe);
    run_coremark_profile.addArg("tests/benchmarks/coremark/coremark_wasi_nofp.wasm");
    const coremark_profile_step = b.step(
        "coremark-profile",
        "Sampling-profile the CoreMark AOT and dump top-3 hot-function disassembly",
    );
    if (aot_executable_target) {
        const install_coremark_profile = b.addInstallArtifact(coremark_profile_exe, .{});
        coremark_profile_step.dependOn(&install_coremark_profile.step);
    }
    coremark_profile_step.dependOn(&run_coremark_profile.step);

    // ── SIMD benchmark runner ───────────────────────────────────────────
    // Builds small in-memory SIMD modules and reports interpreter vs AOT
    // status/timing. Optional runner args after `--` can enable external
    // baselines such as Wasmtime.
    const simd_bench_module = b.createModule(.{
        .root_source_file = b.path("src/tests/simd_bench_runner.zig"),
        .target = target,
        .optimize = if (optimize == .debug) .debug else .fast,
    });
    simd_bench_module.addImport("zamr", lib_module);

    const simd_bench_exe = b.addExecutable(.{
        .name = "simd-bench-runner",
        .root_module = simd_bench_module,
    });
    if (aot_executable_target) b.installArtifact(simd_bench_exe);

    const simd_bench_step = b.step(
        "simd-bench",
        "Run SIMD interpreter/AOT benchmark status probes",
    );
    if (aot_executable_target) {
        const run_simd_bench = b.addRunArtifact(simd_bench_exe);
        run_simd_bench.addArg("--iterations");
        run_simd_bench.addArg("10000");
        run_simd_bench.addPassthruArgs();
        simd_bench_step.dependOn(&run_simd_bench.step);
    }

    // ── WASI stream zero-copy microbench (#583 B2) ──────────────────────
    // Drives the executor's `stream.read` rendezvous against a synthetic
    // host_driver to compare scratch-buffer vs zero-copy specialisation
    // wall-clock + allocation cost. See
    // `tests/benchmarks/wasi-streams/microbench.zig`.
    const wasi_streams_bench_module = b.createModule(.{
        .root_source_file = b.path("tests/benchmarks/wasi-streams/microbench.zig"),
        .target = target,
        .optimize = .fast,
    });
    wasi_streams_bench_module.addImport("zamr", lib_module);
    const wasi_streams_bench_exe = b.addExecutable(.{
        .name = "wasi-streams-bench",
        .root_module = wasi_streams_bench_module,
    });
    const wasi_streams_bench_step = b.step(
        "wasi-streams-bench",
        "Run the wasi:streams zero-copy microbench (#583 B2)",
    );
    const install_wasi_streams_bench = b.addInstallArtifact(wasi_streams_bench_exe, .{});
    wasi_streams_bench_step.dependOn(&install_wasi_streams_bench.step);
    const run_wasi_streams_bench = b.addRunArtifact(wasi_streams_bench_exe);
    run_wasi_streams_bench.addPassthruArgs();
    wasi_streams_bench_step.dependOn(&run_wasi_streams_bench.step);

    // ── WASI host-path micro-bench / regression detector (#583 W11-6) ─
    // Drives `executor.dispatchCanonBuiltin` → `AsyncStream` →
    // host_driver across the four hot Preview-3 host paths
    // (http-service keep-alive RTs, UDP receive, fs read/write-via-
    // stream) with synthetic drivers shaped like the production
    // `wasi_cli_adapter` callbacks. Runs `--samples` rounds, reports
    // median + p95 + RSS-peak, and compares medians against
    // `tests/benchmarks/wasi-microbench/budget.json` (default
    // regression threshold +10 %). See
    // `tests/benchmarks/wasi-microbench/microbench.zig`.
    const wasi_microbench_module = b.createModule(.{
        .root_source_file = b.path("tests/benchmarks/wasi-microbench/microbench.zig"),
        .target = target,
        .optimize = .fast,
    });
    wasi_microbench_module.addImport("zamr", lib_module);
    const wasi_microbench_exe = b.addExecutable(.{
        .name = "wasi-microbench",
        .root_module = wasi_microbench_module,
    });
    const wasi_microbench_step = b.step(
        "wasi-microbench",
        "Run the WASI host-path microbench + regression check (#583 W11-6)",
    );
    const install_wasi_microbench = b.addInstallArtifact(wasi_microbench_exe, .{});
    wasi_microbench_step.dependOn(&install_wasi_microbench.step);
    const run_wasi_microbench = b.addRunArtifact(wasi_microbench_exe);
    run_wasi_microbench.addPassthruArgs();
    wasi_microbench_step.dependOn(&run_wasi_microbench.step);

    // ── Pure-Zig compute, cold-start, bulk-memory, and SIMD benchmarks ──
    // Compiles all pure-Zig `wasm32-wasi` guest fixtures under
    // `tests/benchmarks/compute/` directly via `build.zig` (zero external
    // toolchains) and wires `build-bench-compute`, `bench-compute`, and
    // `test-bench-compute`.
    {
        const bench_compute_module = b.createModule(.{
            .root_source_file = b.path("scripts/bench_compute.zig"),
            .target = b.graph.host,
            .optimize = .safe,
            .link_libc = if (b.graph.host.result.os.tag != .windows) true else null,
        });
        const bench_compute_exe = b.addExecutable(.{
            .name = "bench-compute",
            .root_module = bench_compute_module,
        });
        const install_bench_compute = b.addInstallArtifact(bench_compute_exe, .{});

        const build_bench_compute_step = b.step(
            "build-bench-compute",
            "Build pure-Zig wasm32-wasi compute benchmark fixtures and bench-compute runner",
        );
        build_bench_compute_step.dependOn(&install_bench_compute.step);

        const wasm_wasi_generic = b.resolveTargetQuery(.{
            .cpu_arch = .wasm32,
            .os_tag = .wasi,
            .cpu_model = .{ .explicit = &std.Target.wasm.cpu.generic },
        });
        const wasm_wasi_simd = b.resolveTargetQuery(.{
            .cpu_arch = .wasm32,
            .os_tag = .wasi,
            .cpu_model = .{ .explicit = &std.Target.wasm.cpu.generic },
            .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
        });

        const compute_fixtures = [_]struct {
            name: []const u8,
            opt: std.builtin.OptimizeMode,
            simd: bool,
        }{
            .{ .name = "small_fib", .opt = .small, .simd = false },
            .{ .name = "fib_rec", .opt = .fast, .simd = false },
            .{ .name = "sieve", .opt = .fast, .simd = false },
            .{ .name = "matrix", .opt = .fast, .simd = false },
            .{ .name = "heapsort", .opt = .fast, .simd = false },
            .{ .name = "base64", .opt = .fast, .simd = false },
            .{ .name = "chacha20", .opt = .fast, .simd = false },
            .{ .name = "keccak", .opt = .fast, .simd = false },
            .{ .name = "nqueens", .opt = .fast, .simd = false },
            .{ .name = "memmove", .opt = .fast, .simd = false },
            .{ .name = "simd_vec", .opt = .fast, .simd = true },
        };

        const fixtures_bundle = b.addWriteFiles();
        for (compute_fixtures) |fix| {
            const fix_mod = b.createModule(.{
                .root_source_file = b.path(b.fmt("tests/benchmarks/compute/{s}.zig", .{fix.name})),
                .target = if (fix.simd) wasm_wasi_simd else wasm_wasi_generic,
                .optimize = fix.opt,
                .strip = true,
            });
            const fix_exe = b.addExecutable(.{
                .name = fix.name,
                .root_module = fix_mod,
            });
            fix_exe.entry = .disabled;
            fix_exe.rdynamic = true;
            _ = fixtures_bundle.addCopyFile(
                fix_exe.getEmittedBin(),
                b.fmt("{s}.wasm", .{fix.name}),
            );
            const install_fix = b.addInstallFileWithDir(
                fix_exe.getEmittedBin(),
                .{ .custom = "bench-compute" },
                b.fmt("{s}.wasm", .{fix.name}),
            );
            build_bench_compute_step.dependOn(&install_fix.step);
        }

        const bench_compute_tests = b.addTest(.{
            .name = "bench-compute-tests",
            .root_module = bench_compute_module,
        });
        b.step("test-bench-compute", "Run pure-Zig compute benchmark harness unit tests")
            .dependOn(&b.addRunArtifact(bench_compute_tests).step);

        const run_bench_compute = b.addRunArtifact(bench_compute_exe);
        run_bench_compute.step.dependOn(build_bench_compute_step);
        run_bench_compute.addArg("--repo-root");
        run_bench_compute.addDirectoryArg(b.path("."));
        run_bench_compute.addArg("--fixtures-dir");
        run_bench_compute.addDirectoryArg(fixtures_bundle.getDirectory());
        if (jit and optimize == .fast) {
            run_bench_compute.addArg("--skip-build");
            run_bench_compute.addArg("--zamr-path");
            run_bench_compute.addFileArg(exe.getEmittedBin());
            run_bench_compute.addArg("--zamrc-path");
            run_bench_compute.addFileArg(zamrc.getEmittedBin());
        }
        run_bench_compute.addPassthruArgs();
        b.step("bench-compute", "Run the pure-Zig compute, cold-start, bulk-memory, and SIMD benchmark harness")
            .dependOn(&run_bench_compute.step);
    }

    const fuzz_step = b.step("fuzz", "Build fuzz harnesses (loader, component-loader, interp, aot, diff, canon, wasi)");
    inline for (.{
        .{ .name = "loader", .file = "loader.zig", .needs_aot = false },
        .{ .name = "component-loader", .file = "component_loader.zig", .needs_aot = false },
        .{ .name = "interp", .file = "interp.zig", .needs_aot = false },
        .{ .name = "aot", .file = "aot.zig", .needs_aot = true },
        .{ .name = "diff", .file = "diff.zig", .needs_aot = true },
        .{ .name = "canon", .file = "canon.zig", .needs_aot = false },
        .{ .name = "wasi", .file = "wasi.zig", .needs_aot = false },
    }) |tgt| {
        const fuzz_mod = b.createModule(.{
            .root_source_file = b.path("src/tests/fuzz/" ++ tgt.file),
            .target = target,
            .optimize = optimize,
        });
        fuzz_mod.addImport("config", config_module);
        fuzz_mod.addImport("zamr", lib_module);
        if (tgt.needs_aot) {
            fuzz_mod.addImport("aot_harness", aot_harness_module);
        }

        const fuzz_exe = b.addExecutable(.{
            .name = "fuzz-" ++ tgt.name,
            .root_module = fuzz_mod,
        });
        const install_fuzz = b.addInstallArtifact(fuzz_exe, .{});
        fuzz_step.dependOn(&install_fuzz.step);
    }

    inline for (fuzz_seed_wasms) |seed_wasm| {
        const install_seed = b.addInstallFileWithDir(
            b.path("src/tests/fuzz/seeds/" ++ seed_wasm),
            .{ .custom = "fuzz-seeds" },
            seed_wasm,
        );
        fuzz_step.dependOn(&install_seed.step);
    }

    // ── OSS-Fuzz shim libraries ──────────────────────────────────────
    // Static archives that export `LLVMFuzzerTestOneInput` for the
    // high-priority deterministic harnesses (loader, component-loader,
    // canon). `oss-fuzz/build.sh` links each archive with
    // `$LIB_FUZZING_ENGINE` (clang `-fsanitize=fuzzer`) to produce the
    // libFuzzer binary. Repository-local only — no upstream OSS-Fuzz
    // submission is implied. See tests/fuzz/OSS_FUZZ.md.
    const fuzz_oss_step = b.step("fuzz-oss", "Build OSS-Fuzz shim static libraries (loader, component-loader, canon)");
    inline for (.{
        .{ .name = "loader", .file = "oss_loader.zig" },
        .{ .name = "component-loader", .file = "oss_component_loader.zig" },
        .{ .name = "canon", .file = "oss_canon.zig" },
    }) |tgt| {
        const oss_mod = b.createModule(.{
            .root_source_file = b.path("src/tests/fuzz/" ++ tgt.file),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .pic = true,
        });
        oss_mod.addImport("config", config_module);
        oss_mod.addImport("zamr", lib_module);

        const oss_lib = b.addLibrary(.{
            .name = "fuzz-oss-" ++ tgt.name,
            .root_module = oss_mod,
            .linkage = .static,
        });
        // Bundle libc references symbols so static-link with libFuzzer driver works.
        const install_oss = b.addInstallArtifact(oss_lib, .{});
        fuzz_oss_step.dependOn(&install_oss.step);
    }

    // ── Component-model examples ─────────────────────────────────────
    // Reproducible Zig (and one mixed Zig+Rust) WebAssembly component
    // examples under `examples/`. Opt-in: not reachable from the default
    // `zig build` or `zig build test` graphs. See `examples/README.md`
    // for prereqs and runtime status.
    //
    // The mixed Zig+Rust example needs the `wasm32-wasip1` rustup target.
    // Probe for it at configure time and skip that one example when it's
    // absent (or cargo/rustup isn't installed) so a fresh checkout still
    // builds the all-Zig examples. Override the auto-detection with
    // `-Drust-examples=true|false`.
    const rust_examples = b.option(
        bool,
        "rust-examples",
        "Build the mixed Zig+Rust component example (needs cargo + the wasm32-wasip1 rustup target). Defaults to auto-detecting the target.",
    ) orelse rustWasip1TargetAvailable(b);
    const component_runs = addComponentExamples(b, rust_examples);

    // ── WASI Preview 2 conformance gate (#479) ───────────────────────
    // Curated set of Preview-2 component fixtures (sources under
    // `examples/`) run through `./zig-out/bin/zamr` with byte-exact
    // stdout + exit-code assertions. Strict superset of `examples-run`:
    // every component the latter runs is also a member of this gate. The
    // named step gives CI a discoverable entry point, mirroring
    // `wasi-testsuite` for Preview 1.
    //
    // Curation rationale + future-skips: `tests/wasi-p2-testsuite-skip.json`
    // (header `_comment` documents the format). Currently empty — every
    // wired component is expected to pass on every platform we ship.
    //
    // Opt-in: not in `zig build` / `zig build test`. Reach via
    // `zig build wasi-p2-testsuite`.
    const wasi_p2_step = b.step(
        "wasi-p2-testsuite",
        "Run the WASI Preview 2 conformance gate (curated component examples)",
    );
    wasi_p2_step.dependOn(component_runs.zamr);
}

const CompilerIrSuite = enum {
    passes,
    analysis,
    local_init,
    regalloc,
    range_split,
    print_test,
    verifier,
    interp,
    fuzz,
    property_test,
    forward_redundant_loads_dominator,
};

fn compilerIrTestModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    config: *std.Build.Module,
    suite: CompilerIrSuite,
) *std.Build.Module {
    const options = b.addOptions();
    options.addOption(CompilerIrSuite, "suite", suite);
    const module = b.createModule(.{
        .root_source_file = b.path("src/compiler_ir_tests.zig"),
        .target = target,
        .optimize = optimize,
    });
    module.addImport("config", config);
    module.addImport("compiler_ir_suite", options.createModule());
    return module;
}

/// Wires up the Component-Model example pipeline (sources under
/// `examples/`). Three opt-in steps are exposed:
///   * `zig build examples`               — build + validate all four
///   * `zig build examples-run`           — run them through `./zig-out/bin/zamr`
///   * `zig build examples-run-wasmtime`  — run them through
///                                          `wasmtime run -S cli-exit-with-code`
///                                          (cross-runtime parity gate; wasmtime v44+).
/// None are reachable from `zig build` or `zig build test`.
///
/// Returns the two run-step parents so the caller can layer additional
/// named entry points on top (e.g. `wasi-p2-testsuite` in #479, which
/// is a strict superset of `examples-run`).
///
/// Pinned versions:
///   * `wazig-dev/zabt` ≥ v1.0.0-beta.1 on PATH. `component new` embeds the
///     WIT on the fly (`--wit <dir> --world <name>`) and wraps + validates
///     in one call, so no separate `component embed` step is needed.
///     Also provides `component compose`. The wasi-preview1 → component
///     adapter is embedded in `zabt` and auto-attached by
///     `zabt component new`; no external adapter fetch.
///   * `cargo` with `wasm32-wasip1` target for the mixed example
///
/// Configure-time probe for the `wasm32-wasip1` rustup target. Runs
/// `rustup target list --installed` and checks for the target in the
/// output. Returns `false` (skip the Rust example) when rustup isn't on
/// PATH, the command fails, or the target isn't listed — so a checkout
/// without the Rust toolchain still builds the all-Zig examples.
/// Developers with a non-rustup Rust install that has the target can
/// force it on with `-Drust-examples=true`.
fn rustWasip1TargetAvailable(b: *std.Build) bool {
    var code: u8 = undefined;
    const stdout = b.runAllowFail(
        &.{ "rustup", "target", "list", "--installed" },
        &code,
        .ignore,
    ) catch return false;
    defer b.allocator.free(stdout);
    return std.mem.indexOf(u8, stdout, "wasm32-wasip1") != null;
}

/// #1141: hex SHA-256 over every file under `src/` plus `build.zig` and
/// `build.zig.zon` (sorted paths and contents). Baked into the compiler as
/// `config.compiler_source_digest` so the `.cwasm` cache never reuses code
/// emitted by a different zamr build, even when `-Dversion` is unchanged.
fn compilerSourceDigest(b: *std.Build) []const u8 {
    const io = b.graph.io;
    var root = b.root.root_dir.handle.openDir(io, if (b.root.sub_path.len == 0) "." else b.root.sub_path, .{}) catch |err|
        std.debug.panic("compilerSourceDigest: cannot open build root: {t}", .{err});
    defer root.close(io);
    var paths: std.ArrayList([]const u8) = .empty;
    paths.appendSlice(b.allocator, &.{ "build.zig", "build.zig.zon" }) catch @panic("OOM");
    var src = root.openDir(io, "src", .{ .iterate = true }) catch |err|
        std.debug.panic("compilerSourceDigest: cannot open src/: {t}", .{err});
    defer src.close(io);
    var walker = src.walk(b.allocator) catch @panic("OOM");
    defer walker.deinit();
    while (walker.next(io) catch |err| std.debug.panic("compilerSourceDigest: cannot walk src/: {t}", .{err})) |entry| {
        if (entry.kind != .file) continue;
        paths.append(b.allocator, b.pathJoin(&.{ "src", entry.path })) catch @panic("OOM");
    }
    std.mem.sort([]const u8, paths.items, {}, struct {
        fn lessThan(_: void, a: []const u8, c: []const u8) bool {
            return std.mem.lessThan(u8, a, c);
        }
    }.lessThan);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (paths.items) |path| {
        const data = root.readFileAlloc(io, path, b.allocator, .unlimited) catch |err|
            std.debug.panic("compilerSourceDigest: cannot read {s}: {t}", .{ path, err });
        defer b.allocator.free(data);
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, path.len, .little);
        hasher.update(&len);
        hasher.update(path);
        std.mem.writeInt(u64, &len, data.len, .little);
        hasher.update(&len);
        hasher.update(data);
    }
    return b.fmt("{x}", .{&hasher.finalResult()});
}

fn addComponentExamples(b: *std.Build, rust_examples: bool) ComponentRunSteps {
    const wasip2 = b.dependency("wasip2", .{});
    const examples_step = b.step(
        "examples",
        "Build the WebAssembly Component examples in examples/",
    );
    const run_step = b.step(
        "examples-run",
        "Run the runnable component examples through ./zig-out/bin/zamr",
    );
    // Cross-runtime parity step (wazig-dev/zamr#457): the same four
    // fixtures + assertions, but run under `wasmtime run -S
    // cli-exit-with-code` (v44+ required for the `@unstable`
    // `wasi:cli/exit.exit-with-code` feature gate the zabt-bundled
    // adapter lowers `proc_exit` through). Opt-in — failure mode
    // when `wasmtime` is missing from PATH is a clear systemcommand
    // error.
    const run_step_wasmtime = b.step(
        "examples-run-wasmtime",
        "Run the runnable component examples through `wasmtime run -S cli-exit-with-code` for cross-runtime parity validation",
    );
    const runs: ComponentRunSteps = .{ .zamr = run_step, .wasmtime = run_step_wasmtime };

    // ── zig-hello ──────────────────────────────────────────────────
    // Native-`wasi:cli` command: exports `wasi:cli/run@0.2.6#run` and
    // writes a greeting through `wasi:cli/stdout` + `wasi:io/streams`
    // (no preview1 `_start` / adapter). Built `wasm32-freestanding`; the
    // canonical-ABI plumbing lives in the shared `wasi_cli` guest helper.
    const hello_core = compileZigWasm(b, .{
        .source = "examples/zig-hello/src/main.zig",
        .target_triple = "wasm32-freestanding",
        .exports = &.{ "wasi:cli/run@0.2.6#run", "cabi_realloc" },
        .output = "zig-hello.core.wasm",
        .imports = &.{
            .{ .name = "wasi_cli", .path = wasip2.path("src/wasi_cli.zig"), .deps = &.{"wasi_io"} },
            .{ .name = "wasi_io", .path = wasip2.path("src/wasi_io.zig"), .deps = &.{"abi"}, .root_dep = false },
            .{ .name = "abi", .path = wasip2.path("src/abi.zig"), .root_dep = false },
        },
        // `no_lld = true` traps at runtime: Zig 0.16's self-hosted wasm
        // linker mis-sets `__stack_pointer` to -1048576. Keep on LLD.
        // https://github.com/wazig-dev/zamr/issues/843
        .no_llvm = false,
        .no_lld = false,
    });
    const hello = makeComponent(b, .{
        .core = hello_core,
        .wit_dir = "examples/zig-hello/wit",
        .world = "hello",
        .output = "zig-hello.wasm",
    });
    installAndValidate(b, examples_step, hello, "zig-hello.wasm");

    // zamr's `populateWasiCliRun` binds `get-stdout` + the output-stream
    // write; both zamr and wasmtime flush to the host's actual stdout.
    wireComponentRun(b, runs, hello, "hello from zig component\n", 0);

    // ── zig-adder ──────────────────────────────────────────────────
    // Library component (no `run`): exports `docs:adder/add@0.1.0`.
    const adder_core = compileZigWasm(b, .{
        .source = "examples/zig-adder/src/main.zig",
        .target_triple = "wasm32-freestanding",
        .exports = &.{"docs:adder/add@0.1.0#add"},
        .output = "zig-adder.core.wasm",
    });
    // `zabt component compose` (like `wasm-tools compose`) requires
    // kebab-case file basenames (no dots before the .wasm extension).
    const adder = makeComponent(b, .{
        .core = adder_core,
        .wit_dir = "examples/zig-adder/wit",
        .world = "adder",
        .output = "zig-adder.wasm",
    });
    installAndValidate(b, examples_step, adder, "zig-adder.wasm");

    // ── zig-calculator-cmd (Zig command importing zig-adder) ───────
    const calc_core = compileZigWasm(b, .{
        .source = "examples/zig-calculator-cmd/src/main.zig",
        .target_triple = "wasm32-wasi",
        .exports = &.{"_start"},
        .output = "zig-calculator-cmd.core.wasm",
    });
    const calc_cmd = makeComponent(b, .{
        .core = calc_core,
        .wit_dir = "examples/zig-calculator-cmd/wit",
        .world = "app",
        .output = "zig-calculator-cmd.wasm",
    });

    // Compose: link `docs:adder/add@0.1.0` import against the Zig adder.
    const calc_compose = b.addSystemCommand(&.{ "zabt", "component", "compose", "-d" });
    calc_compose.addFileArg(adder);
    calc_compose.addFileArg(calc_cmd);
    calc_compose.addArg("-o");
    const calc_final = calc_compose.addOutputFileArg("zig-calculator-cmd.composed.wasm");
    installAndValidate(b, examples_step, calc_final, "zig-calculator-cmd.wasm");

    // Run the composed Zig calculator command. The zabt-bundled
    // wasi-preview1 adapter lowers `fd_write(1, …)` through
    // `wasi:io/streams.blocking-write-and-flush`, which both runtimes
    // flush to the host's actual stdout. Issue #355 wired the alias
    // chain + sub-component instantiation that this composed command
    // needs to reach its `wasi:cli/run` export.
    wireComponentRun(b, runs, calc_final, "40 + 2 = 42\n100 + 200 = 300\n", 0);

    // ── mixed-zig-rust-calc (Zig adder + Rust command, composed) ───
    // Rust command builds via cargo on `wasm32-wasip1`; we then wrap it
    // into a component and compose against the Zig adder. Skipped when the
    // `wasm32-wasip1` rustup target is unavailable (see the `rust-examples`
    // option / probe in `build`).
    if (rust_examples) {
        const cargo = b.addSystemCommand(&.{
            "cargo",                                           "build",
            "--release",                                       "--target",
            "wasm32-wasip1",                                   "--manifest-path",
            "examples/mixed-zig-rust-calc/command/Cargo.toml",
        });
        cargo.setName("cargo build (mixed-zig-rust-calc command)");
        // Cargo writes its outputs to a deterministic path; we surface the
        // wasm via a follow-up `cp` so downstream addFileArg gets a
        // build-graph-tracked LazyPath.
        const cargo_pickup = b.addSystemCommand(&.{
            "cp",
            "examples/mixed-zig-rust-calc/command/target/wasm32-wasip1/release/mixed_zig_rust_command.wasm",
        });
        cargo_pickup.step.dependOn(&cargo.step);
        const rust_core = cargo_pickup.addOutputFileArg("mixed_zig_rust_command.core.wasm");

        // Kebab-case basename for `zabt component compose`.
        const rust_cmd = makeComponent(b, .{
            .core = rust_core,
            .wit_dir = "examples/mixed-zig-rust-calc/command/wit",
            .world = "app",
            .output = "mixed-rust-command.wasm",
        });

        const mixed_compose = b.addSystemCommand(&.{ "zabt", "component", "compose", "-d" });
        mixed_compose.addFileArg(adder);
        mixed_compose.addFileArg(rust_cmd);
        mixed_compose.addArg("-o");
        const mixed_final = mixed_compose.addOutputFileArg("mixed-zig-rust-calc.composed.wasm");
        installAndValidate(b, examples_step, mixed_final, "mixed-zig-rust-calc.wasm");

        // Run the composed Rust-command + Zig-adder. Same alias-walking
        // path as `zig-calculator-cmd` (issue #355); produces the same
        // two-line output. With the zabt-bundled adapter (#453) zamr +
        // wasmtime both run the composed component end-to-end.
        wireComponentRun(b, runs, mixed_final, "40 + 2 = 42\n100 + 200 = 300\n", 0);
    }

    // ── zig-http (Zig wasi:http/incoming-handler component) ────────
    // Mirrors the bytecodealliance Rust HTTP-in-components tutorial:
    // `GET /` → `200 "Hello, world!\n"`, anything else → `404`.
    // Built `wasm32-freestanding` so no preview1 imports leak into
    // the core wasm — zabt's plain (non-adapter) component_new
    // wraps it directly. `cabi_realloc` is exported alongside
    // `wasi:http/incoming-handler@0.2.6#handle` for the canonical
    // ABI lifts of `option<string>` / `list<u8>` payloads the host
    // materializes into guest memory.
    const http_core = compileZigWasm(b, .{
        .source = "examples/zig-http/src/main.zig",
        .target_triple = "wasm32-freestanding",
        .exports = &.{ "wasi:http/incoming-handler@0.2.6#handle", "cabi_realloc" },
        .output = "zig-http.core.wasm",
        .imports = &.{
            .{ .name = "wasi_http", .path = wasip2.path("src/wasi_http.zig"), .deps = &.{"abi"} },
            .{ .name = "abi", .path = wasip2.path("src/abi.zig"), .root_dep = false },
        },
    });
    const http_component = makeComponent(b, .{
        .core = http_core,
        .wit_dir = "examples/zig-http/wit",
        .world = "http-hello",
        .output = "zig-http.wasm",
    });
    installAndValidate(b, examples_step, http_component, "zig-http.wasm");

    // End-to-end serve smoke: a small driver (tests/component-http-smoke/
    // driver.zig) spawns `zamr serve --addr=127.0.0.1:<port>` against the
    // built component, then hits `/` and `/missing` over TCP and asserts
    // the expected `200 "Hello, world!\n"` / `404` shapes, reading the
    // chunked bodies that `zamr serve` and `wasmtime serve` send.
    //
    // Zamr-only for now — `wireComponentRun` registers both arms on a
    // single stdout/exit-code assertion, which doesn't fit a serve loop.
    // Cross-runtime parity through `wasmtime serve -Scli -Shttp` is a
    // future follow-up.
    const http_client = b.createModule(.{
        .root_source_file = b.path("tests/component-http-smoke/client.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    });
    runs.zamr.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = http_client })).step);
    // Fixed port; CI is single-tenant so collisions are unlikely. Override
    // by editing this literal if it ever conflicts.
    wireServeSmoke(b, runs, "component-http-smoke-driver", "tests/component-http-smoke/driver.zig", http_client, http_component, "18080");

    // ── zig-http-petstore (Zig wasi:http handler, TypeSpec petstore) ──
    // Implements the Microsoft TypeSpec petstore sample API
    // (packages/samples/specs/petstore/petstore.tsp) over
    // `wasi:http/incoming-handler@0.2.6`. A strict superset of zig-http:
    // it also reads the request method + body (`POST /pets`) and sets a
    // `content-type: application/json` response header. Same
    // `wasm32-freestanding` + `cabi_realloc` build shape as zig-http.
    const petstore_core = compileZigWasm(b, .{
        .source = "examples/zig-http-petstore/src/main.zig",
        .target_triple = "wasm32-freestanding",
        .exports = &.{ "wasi:http/incoming-handler@0.2.6#handle", "cabi_realloc" },
        .output = "zig-http-petstore.core.wasm",
        .imports = &.{
            .{ .name = "wasi_http", .path = wasip2.path("src/wasi_http.zig"), .deps = &.{"abi"} },
            .{ .name = "wasi_keyvalue", .path = wasip2.path("src/wasi_keyvalue.zig"), .deps = &.{"abi"} },
            .{ .name = "abi", .path = wasip2.path("src/abi.zig"), .root_dep = false },
        },
    });
    const petstore_component = makeComponent(b, .{
        .core = petstore_core,
        .wit_dir = "examples/zig-http-petstore/wit",
        .world = "petstore",
        .output = "zig-http-petstore.wasm",
    });
    installAndValidate(b, examples_step, petstore_component, "zig-http-petstore.wasm");

    // End-to-end serve smoke: the driver spawns `zamr serve --addr=…`
    // against the built component, then exercises the petstore routes
    // (GET/POST/DELETE on /pets, /pets/{id}, /pets/{id}/toys) over TCP.
    // Fixed port; distinct from the zig-http smoke's 18080.
    wireServeSmoke(b, runs, "component-http-petstore-smoke-driver", "tests/component-http-petstore-smoke/driver.zig", http_client, petstore_component, "18081");

    return runs;
}

const ComponentRunSteps = struct {
    /// Parent build-step for the zamr in-tree run.
    zamr: *std.Build.Step,
    /// Parent build-step for the cross-runtime parity run under
    /// `wasmtime run -S cli-exit-with-code` (assumed on `PATH`;
    /// wasmtime v44+ required for the `cli-exit-with-code`
    /// `@unstable` feature gate).
    wasmtime: *std.Build.Step,
};

/// Wall-clock bound for one group-termination fixture. Generous next to the
/// ~50 ms these take when the interruption points work, tight enough that a
/// regression fails the build promptly.
const termination_timeout_seconds = "30";

/// Same contract as `addAotThreadFixture` (compile with `zamrc`, then run the
/// artifact) but the run goes through the bounded wrapper and always expects
/// empty stdout.
fn addBoundedAotThreadFixture(
    b: *std.Build,
    parent: *std.Build.Step,
    zamrc: *std.Build.Step.Compile,
    zamr_exe: *std.Build.Step.Compile,
    bounded_runner: *std.Build.Step.Compile,
    name: []const u8,
    expected_exit: u8,
    quiet_stderr: bool,
    max_elapsed_ms: ?[]const u8,
) void {
    const compile = b.addRunArtifact(zamrc);
    compile.addArg("compile");
    compile.addArg("-o");
    const cwasm = compile.addOutputFileArg(b.fmt("{s}.cwasm", .{name}));
    compile.addFileArg(b.path(b.fmt("tests/wasi-threads/{s}.wasm", .{name})));

    const run = b.addRunArtifact(bounded_runner);
    run.addArg(termination_timeout_seconds);
    if (max_elapsed_ms) |ms| {
        run.addArg(b.fmt("--max-elapsed-ms={s}", .{ms}));
    }
    // Use the built artifact rather than an install path: the executable
    // suffix and install layout differ per host.
    run.addFileArg(zamr_exe.getEmittedBin());
    run.addArg("run");
    run.addFileArg(cwasm);
    run.expectExitCode(expected_exit);
    run.expectStdOutEqual("");
    if (quiet_stderr) run.expectStdErrEqual("");
    parent.dependOn(&run.step);
}

fn addAotThreadFixture(
    b: *std.Build,
    parent: *std.Build.Step,
    zamrc: *std.Build.Step.Compile,
    name: []const u8,
    expected_exit: u8,
    expected_stdout: ?[]const u8,
    map_dir: ?[]const u8,
) void {
    addAotThreadFixtureExpected(
        b,
        parent,
        zamrc,
        name,
        expected_exit,
        expected_stdout,
        null,
        map_dir,
    );
}

fn addAotThreadFixtureExpected(
    b: *std.Build,
    parent: *std.Build.Step,
    zamrc: *std.Build.Step.Compile,
    name: []const u8,
    expected_exit: u8,
    expected_stdout: ?[]const u8,
    expected_stderr: ?[]const u8,
    map_dir: ?[]const u8,
) void {
    const run = b.addRunArtifact(zamrc);
    run.addArg("run");
    run.addArg("-o");
    _ = run.addOutputFileArg(b.fmt("{s}.cwasm", .{name}));
    run.addFileArg(b.path(b.fmt("tests/wasi-threads/{s}.wasm", .{name})));
    if (map_dir) |mapping| {
        run.addArg("--");
        run.addArg(b.fmt("--map-dir={s}", .{mapping}));
    }
    @import("build/environment.zig").setPath(run, "ZAMR_BIN", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
    run.step.dependOn(b.getInstallStep());
    run.expectExitCode(expected_exit);
    if (expected_stdout) |stdout| run.expectStdOutEqual(stdout);
    if (expected_stderr) |stderr| run.expectStdErrEqual(stderr);
    parent.dependOn(&run.step);
}

/// Register one component fixture against both run parents. The zamr
/// arm spawns the freshly-built `zamrc run` (which compiles the
/// component into sibling `<stem>.cwasm.json` + `<stem>.<N>.cwasm`
/// files if missing or stale and then spawns `zamr run` itself with
/// stdio inherited). The wasmtime arm uses `wasmtime run -S
/// cli-exit-with-code`. Both arms assert the same expected stdout
/// + exit code, so byte-equivalent output across runtimes is the
/// parity invariant the CI cross-validation job enforces
/// (wazig-dev/zamr#457).
fn wireComponentRun(
    b: *std.Build,
    runs: ComponentRunSteps,
    component: std.Build.LazyPath,
    expected_stdout: []const u8,
    expected_exit: u8,
) void {
    {
        const run = b.addSystemCommand(&.{"zamrc"});
        run.argv.clearRetainingCapacity();
        run.addFileArg(.{ .relative = .{ .base = .install_bin, .sub_path = "zamrc" } });
        run.addArg("run");
        run.addFileArg(component);
        @import("build/environment.zig").setPath(run, "ZAMR_BIN", .{ .relative = .{ .base = .install_bin, .sub_path = "zamr" } });
        run.step.dependOn(b.getInstallStep());
        run.expectExitCode(expected_exit);
        run.expectStdOutEqual(expected_stdout);
        runs.zamr.dependOn(&run.step);
    }
    {
        const run = b.addSystemCommand(&.{ "wasmtime", "run", "-S", "cli-exit-with-code" });
        run.addFileArg(component);
        run.expectExitCode(expected_exit);
        run.expectStdOutEqual(expected_stdout);
        runs.wasmtime.dependOn(&run.step);
    }
}

/// Compile `component` with the installed `zamrc`, serve it with the installed `zamr
/// serve`, and check its answers with the driver at `source`. The driver starts `zamr`
/// itself: `zamrc serve` would leave `zamr` running when the driver stops it. Zamr only:
/// `wireComponentRun` asserts on stdout and exit code, which does not fit a serve loop.
fn wireServeSmoke(
    b: *std.Build,
    runs: ComponentRunSteps,
    name: []const u8,
    source: []const u8,
    client: *std.Build.Module,
    component: std.Build.LazyPath,
    port: []const u8,
) void {
    const driver = b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(source),
            .target = b.graph.host,
            .optimize = .debug,
            .imports = &.{.{ .name = "client", .module = client }},
        }),
    });
    const exe = b.graph.host.result.exeFileExt();
    const compile = b.addSystemCommand(&.{"zamrc"});
    compile.argv.clearRetainingCapacity();
    compile.addFileArg(.{ .relative = .{ .base = .install_bin, .sub_path = b.fmt("zamrc{s}", .{exe}) } });
    compile.addArg("compile-component");
    compile.addFileArg(component);
    compile.addArg("-o");
    const manifest = compile.addOutputFileArg(b.fmt("{s}.cwasm.json", .{name}));
    compile.step.dependOn(b.getInstallStep());
    const run = b.addRunArtifact(driver);
    run.addFileArg(.{ .relative = .{ .base = .install_bin, .sub_path = b.fmt("zamr{s}", .{exe}) } });
    run.addFileArg(manifest);
    run.addFileArg(component);
    run.addArg(port);
    run.step.dependOn(b.getInstallStep());
    run.expectExitCode(0);
    runs.zamr.dependOn(&run.step);
}

const ZigWasmCompile = struct {
    source: []const u8,
    /// `wasm32-wasi` for command components, `wasm32-freestanding` for
    /// library components without WASI imports.
    target_triple: []const u8,
    /// Names of symbols passed via `--export=<name>`. The first element
    /// also names the entrypoint when `_start` is the only export.
    exports: []const []const u8,
    output: []const u8,
    /// Extra Zig modules made importable from the root source via
    /// `@import("<name>")`. The wasi:cli / wasi:http / wasi:keyvalue
    /// examples use this to pull in the guest-side helper modules from
    /// the `wazig-dev/zabt` `wasip2` dependency (sourced via
    /// `wasip2.path("src/<module>.zig")`).
    /// Modules may declare their own `deps` (e.g. each `wasi_*` helper
    /// depends on the shared `abi` module), and the dependency graph is
    /// wired via `--dep` / `-M` flags. Every name referenced as a `dep`
    /// must also appear as a module in this list (the shared `abi` module
    /// is listed once and referenced by several helpers, so it resolves
    /// to a single instance — important because it owns the sole
    /// `cabi_realloc` export).
    imports: []const ZigWasmImport = &.{},
    /// Pass `-fno-llvm` (self-hosted wasm codegen instead of LLVM).
    no_llvm: bool = false,
    /// Pass `-fno-lld` (self-hosted wasm linker instead of LLD).
    no_lld: bool = false,
};

const ZigWasmImport = struct {
    /// Import name, e.g. `wasi_http` for `@import("wasi_http")`.
    name: []const u8,
    /// Build-graph path to the module's root source file (e.g.
    /// `wasip2.path("src/wasi_http.zig")` from the `wasip2` dependency).
    path: std.Build.LazyPath,
    /// Names of other modules in the same `imports` list this module
    /// `@import`s (e.g. `&.{"abi"}`). Wired as `--dep` flags preceding
    /// this module's `-M` entry.
    deps: []const []const u8 = &.{},
    /// When true, the root source `@import`s this module directly (so it
    /// gets a `--dep` on the root). Transitive-only modules (like `abi`,
    /// reached via the `wasi_*` helpers) set this false so they are wired
    /// as modules but not injected into the root's import namespace.
    root_dep: bool = true,
};

/// Invokes `zig build-exe -target <…> -O ReleaseSmall -fno-entry --export=<…>`
/// via `b.graph.zig_exe`, capturing the output as a build-graph LazyPath.
/// When `opts.imports` is non-empty the source is passed via `-Mroot=`
/// and each module as `--dep …  -M<name>=<path>` so the import graph
/// (`root` → `wasi_*` → `abi`) is reconstructed for the standalone
/// `build-exe` invocation.
fn compileZigWasm(b: *std.Build, opts: ZigWasmCompile) std.Build.LazyPath {
    const cmd = b.addSystemCommand(&.{
        b.graph.zig_exe, "build-exe",
        "-target",       opts.target_triple,
        "-O",            "ReleaseSmall",
        "-fno-entry",
    });
    if (opts.no_llvm) {
        cmd.addArg("-fno-llvm");
    }
    if (opts.no_lld) {
        cmd.addArg("-fno-lld");
    }
    for (opts.exports) |sym| {
        cmd.addArg(b.fmt("--export={s}", .{sym}));
    }
    if (opts.imports.len == 0) {
        cmd.addFileArg(b.path(opts.source));
    } else {
        // `--dep` flags attach to the next `-M` module. The root module
        // (`-Mroot=`) gets a `--dep` for every module it imports directly;
        // each helper module then gets `--dep` flags for its own deps
        // before its `-M` entry. A `dep` name resolves to the single
        // matching `-M<name>=` module, so a shared module (`abi`) is one
        // instance across all importers.
        for (opts.imports) |imp| {
            if (!imp.root_dep) continue;
            cmd.addArg("--dep");
            cmd.addArg(imp.name);
        }
        cmd.addPrefixedFileArg("-Mroot=", b.path(opts.source));
        for (opts.imports) |imp| {
            for (imp.deps) |dep| {
                cmd.addArg("--dep");
                cmd.addArg(dep);
            }
            cmd.addPrefixedFileArg(b.fmt("-M{s}=", .{imp.name}), imp.path);
        }
    }
    const out = cmd.addPrefixedOutputFileArg("-femit-bin=", opts.output);
    cmd.setName(b.fmt("zig build-exe {s}", .{opts.output}));
    return out;
}

const ReactorComponent = struct {
    core: std.Build.LazyPath,
    /// WIT package directory to embed (`--wit`).
    wit_dir: []const u8,
    /// World to embed (`--world`).
    world: []const u8,
    /// Output basename for the produced component LazyPath.
    output: []const u8,
};

/// One-step `zabt component new --world <world> --wit <dir>` (zabt
/// ≥ v1.0.0-beta.1): embeds the `component-type:<world>` section from the
/// WIT directory, wraps the core into a component, and validates — in a
/// single call, collapsing the former `component embed` + `component new`
/// two-step. Cores with `wasi_snapshot_preview1.*` imports still get the
/// bundled adapter auto-attached.
fn makeComponent(b: *std.Build, opts: ReactorComponent) std.Build.LazyPath {
    const cmd = b.addSystemCommand(&.{ "zabt", "component", "new", "--world", opts.world, "--wit" });
    cmd.addDirectoryArg(b.path(opts.wit_dir));
    cmd.addFileArg(opts.core);
    cmd.addArg("-o");
    return cmd.addOutputFileArg(opts.output);
}

/// Validates the component and installs it under
/// `zig-out/examples/<basename>`.
fn installAndValidate(
    b: *std.Build,
    parent: *std.Build.Step,
    component: std.Build.LazyPath,
    install_basename: []const u8,
) void {
    const validate = b.addSystemCommand(&.{ "zabt", "module", "validate" });
    validate.addFileArg(component);
    validate.setName(b.fmt("zabt module validate {s}", .{install_basename}));

    const install = b.addInstallFileWithDir(
        component,
        .{ .custom = "examples" },
        install_basename,
    );
    install.step.dependOn(&validate.step);
    parent.dependOn(&install.step);
}
