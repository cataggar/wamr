//! AOT module instantiation and execution.
//!
//! Creates a runnable AotInstance from an AotModule by allocating memories,
//! tables, and globals according to the module specifications, and optionally
//! mapping the compiled native code as executable.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../common/types.zig");
const aot_loader = @import("loader.zig");
pub const active_segments = @import("active_segments.zig");
const table_refs = @import("table_refs.zig");
pub const globals_mod = @import("globals.zig");
const global_slots = @import("../common/global_slots.zig");
const GlobalSlot = global_slots.GlobalSlot;
const host_bridge = @import("host_bridge.zig");
const host_trampolines = @import("host_trampolines.zig");
const host_signatures = @import("../common/host_signatures.zig");
const guestText = @import("../common/guest_text.zig").guestText;
const unresolved_imports = @import("unresolved_imports.zig");
const context_thunks = @import("context_thunks.zig");
const function_refs = @import("function_refs.zig");
const platform = @import("../../platform/platform.zig");
const sig_registry = @import("../common/sig_registry.zig");
const type_digest = @import("../common/type_digest.zig");
const trap_jmp = @import("trap_jmp.zig");
pub const v128_call = @import("v128_call.zig");
const config = @import("../../config.zig");
const execution_context = @import("../common/execution_context.zig");
const thread_manager = @import("../../wasi/thread_manager.zig");
const parking_lot = @import("../../platform/parking_lot.zig");
const termination = @import("../common/termination.zig");
const task_cancellation = @import("../common/task_cancellation.zig");
const tiering_mod = @import("tiering.zig");
const table_subscribers = @import("table_subscribers.zig");
const memories_mod = @import("memories.zig");
pub const MemoryInfo = memories_mod.MemoryInfo;
pub const refreshMemorySubscribers = memories_mod.refreshSubscribers;
pub const memGrowHelper = memories_mod.growHelper;
pub const memGrowIndexedHelper = memories_mod.growIndexedHelper;
pub const memFillHelper = memories_mod.fillHelper;
pub const memFillIndexedHelper = memories_mod.fillIndexedHelper;
pub const memCopyHelper = memories_mod.copyHelper;
pub const memCopyIndexedHelper = memories_mod.copyIndexedHelper;

// ─── Windows crash handler (debug only) ─────────────────────────────────────
const windows = std.os.windows;

/// #857: lightweight process-wide registry tracking currently-mapped
/// JIT/AOT executable code so a long-lived process that repeatedly
/// compiles+drops modules (e.g. an embedding host, a dev-server
/// hot-reload loop, or a test harness JIT-compiling many small modules
/// back to back) can introspect total resident code size and,
/// optionally, cap it rather than silently growing unbounded or OOMing.
///
/// This is bookkeeping only — it doesn't retain or reuse compiled code
/// across a `destroy` (that would be an actual *cache* in the reuse
/// sense; see the design spike tracked by issue #862 for lazy/tiered
/// compilation, which is a different feature). `mapCodeExecutable`,
/// lazy first-call compilation, and their matching teardown paths
/// already individually `mmap`/`munmap` correctly — verified by
/// inspection and by the stress test in `runtime_test.zig` — this
/// struct just lets that be observed and bounded in aggregate across
/// every live executable mapping in the process.
pub const JitCodeCache = tiering_mod.JitCodeCache;

// ── Trap-as-error plumbing (Windows x86_64 only) ─────────────────────
//
// Acts like setjmp/longjmp. `callFuncScalar` calls `RtlCaptureContext`
// immediately before invoking generated code; if a trap occurs (OOB
// via `aotTrapOOB`, or any access violation / illegal instruction /
// divide-by-zero / stack overflow caught by `vehHandler`), we set
// the active call state's `trap_occurred` flag and use
// `RtlRestoreContext` to resume execution at the capture site. The check
// then returns `error.WasmTrap` out of `callFuncScalar`.
//
// The VEH body dereferences x86_64-specific `CONTEXT` fields
// (`Rip`, `Rax`, ...) so the whole block is gated on x86_64 too;
// on aarch64-windows the runtime still works, traps just aren't
// catchable as errors (they'll abort the process, same as Linux).
//
// Per-call trap state lives behind the active `ThreadExecutionContext`.
// Windows TLS stores only that context pointer; the aligned CONTEXT itself
// stays in ordinary stack storage.
pub const windows_trap_supported = builtin.os.tag == .windows and builtin.cpu.arch == .x86_64;
/// #798 Lever 1: catch AOT traps as `error.WasmTrap` on POSIX x86_64 and
/// AArch64 (Linux / macOS), the analogue of the Windows x86_64
/// `RtlCaptureContext` path.
/// Uses the hand-rolled `trap_jmp` setjmp/longjmp (no libc on Linux). When
/// false (other targets), AOT traps abort the process as before.
const posix_trap_supported = !windows_trap_supported and trap_jmp.supported;
/// Forensic dump targets parsed from `WAMR_TRAP_OOB_DUMP`; populated by
/// `main.zig` at startup. See `aotTrapOobDumpMem` (#719).
pub var g_trap_oob_dump_env: ?[]const u8 = null;

// ─── #719 watch-addr SIGUSR1-driven address watcher ─────────────────────
//
// When the env var `WAMR_WATCH_ADDR=<hex_off>:<lo>:<hi>[:<min_mem_mb>]`
// is set, a background thread polls `*(u32*)(host_base + wasm_off)`
// and signals the main thread via SIGUSR1 the first time the watched
// value enters the half-open range `[lo, hi)`. The handler decodes
// the interrupted RIP into `local_func[N] + rel_off` so we can pin
// down the wasm function performing the rogue write.
//
// Intended for chasing the deep #719 trap where `tcgc-core` dlmalloc's
// `treebins[0]` (wasm 0x247bb8) gets overwritten with a static-data
// pointer (< 0x800000). Inert when the env var is unset.
const WatchAddrConfig = struct {
    wasm_off: u32,
    lo: u32,
    hi: u32,
    min_mem_bytes: usize,
};
var g_watch_cfg: ?WatchAddrConfig = null;
var g_watch_host_base: std.atomic.Value(usize) = .init(0);
var g_watch_armed: std.atomic.Value(bool) = .init(false);
var g_watch_caught: std.atomic.Value(u32) = .init(0);
var g_watch_main_tid: i32 = 0;
var g_watch_pid: i32 = 0;
var g_watch_prev_action: std.os.linux.Sigaction = undefined;
const WATCH_MAX_CATCHES: u32 = 16;
const linux_watch = std.os.linux;
const watch_supported = builtin.os.tag == .linux and builtin.cpu.arch == .x86_64;

const WatchUcontextX86_64 = extern struct {
    _flags: usize,
    _link: ?*anyopaque,
    _stack: linux_watch.stack_t,
    mcontext: extern struct {
        r8: u64,
        r9: u64,
        r10: u64,
        r11: u64,
        r12: u64,
        r13: u64,
        r14: u64,
        r15: u64,
        rdi: u64,
        rsi: u64,
        rbp: u64,
        rbx: u64,
        rdx: u64,
        rax: u64,
        rcx: u64,
        rsp: u64,
        rip: u64,
    },
};

fn watchSigusr1(_: linux_watch.SIG, _: *const linux_watch.siginfo_t, ctx: ?*anyopaque) callconv(.c) void {
    if (ctx == null) return;
    if (!watch_supported) return;
    const u: *const WatchUcontextX86_64 = @ptrCast(@alignCast(ctx.?));
    const rip = u.mcontext.rip;
    const cfg = g_watch_cfg orelse return;
    const base = g_watch_host_base.load(.acquire);
    var val: u32 = 0;
    if (base != 0) {
        const p: *const u32 = @ptrFromInt(base + cfg.wasm_off);
        val = p.*;
    }
    const hits = g_watch_caught.load(.acquire);
    const loc = decodeModuleCodeAddress(rip);
    if (loc.name) |name| {
        std.debug.print(
            "[watch-caught #{d}] val=0x{x} rip=0x{x} code+0x{x} local_func[{d}] \"{f}\"+0x{x}\n",
            .{ hits, val, rip, loc.code_off, loc.func_idx, guestText(name), loc.rel_off },
        );
    } else {
        std.debug.print(
            "[watch-caught #{d}] val=0x{x} rip=0x{x} code+0x{x} local_func[{d}]+0x{x}\n",
            .{ hits, val, rip, loc.code_off, loc.func_idx, loc.rel_off },
        );
    }
}

fn watchSleepNs(ns: u64) void {
    const sec: i64 = @intCast(ns / std.time.ns_per_s);
    const nsec: i64 = @intCast(ns % std.time.ns_per_s);
    const ts = std.posix.timespec{ .sec = sec, .nsec = nsec };
    _ = std.posix.system.nanosleep(&ts, null);
}

fn watchPoller() void {
    var prev: u32 = 0xFFFFFFFF;
    var first_read = true;
    while (g_watch_armed.load(.monotonic)) {
        const base = g_watch_host_base.load(.acquire);
        if (base == 0) {
            std.Thread.yield() catch {};
            watchSleepNs(1_000_000); // 1ms, wait for memory attach
            continue;
        }
        const cfg = g_watch_cfg orelse return;
        const p: *const u32 = @ptrFromInt(base + cfg.wasm_off);
        const v = p.*;
        if (first_read or v != prev) {
            first_read = false;
            prev = v;
            if (v >= cfg.lo and v < cfg.hi) {
                const cnt = g_watch_caught.fetchAdd(1, .acq_rel);
                if (cnt < WATCH_MAX_CATCHES and watch_supported) {
                    // Signal main thread to capture its RIP.
                    _ = linux_watch.tgkill(g_watch_pid, g_watch_main_tid, linux_watch.SIG.USR1);
                    // Sleep so handler runs before we keep polling.
                    watchSleepNs(2_000_000); // 2ms
                } else if (cnt == WATCH_MAX_CATCHES) {
                    std.debug.print("[watch-addr] hit catch-cap; muting further signals\n", .{});
                }
            }
        }
        // tight poll — yield to let main thread run
        std.atomic.spinLoopHint();
    }
}

/// Parse `WAMR_WATCH_ADDR=<hex_off>:<lo>:<hi>[:<min_mem_mb>]` and start
/// the watcher thread. Address fields accept `0x`-prefixed hex; the
/// optional `<min_mem_mb>` arms only for memories at least that large
/// (decimal). Inert if the platform isn't supported.
pub fn initWatchAddrFromEnv(env_val: []const u8) !void {
    if (!watch_supported) {
        std.debug.print("[watch-addr] unsupported on this platform; ignoring\n", .{});
        return;
    }
    var it = std.mem.splitScalar(u8, env_val, ':');
    const off_s = it.next() orelse return error.BadFormat;
    const lo_s = it.next() orelse return error.BadFormat;
    const hi_s = it.next() orelse return error.BadFormat;
    const mb_s = it.next();
    const off = try parseWatchU32Hex(off_s);
    const lo = try parseWatchU32Hex(lo_s);
    const hi = try parseWatchU32Hex(hi_s);
    const mb: usize = if (mb_s) |s| try parseWatchUsizeDec(s) else 0;

    g_watch_cfg = .{
        .wasm_off = off,
        .lo = lo,
        .hi = hi,
        .min_mem_bytes = mb * 1024 * 1024,
    };
    g_watch_pid = @intCast(linux_watch.getpid());
    g_watch_main_tid = @intCast(linux_watch.gettid());

    const act: linux_watch.Sigaction = .{
        .handler = .{ .sigaction = watchSigusr1 },
        .mask = linux_watch.sigemptyset(),
        .flags = linux_watch.SA.SIGINFO | linux_watch.SA.RESTART,
    };
    // Use the raw linux sigaction syscall (not std.posix.sigaction): the libc
    // wrapper expects c.common_linux_Sigaction, which has a different layout
    // than std.os.linux.Sigaction and rejects this struct when libc is linked
    // (musl). The raw syscall takes std.os.linux.Sigaction directly and works
    // on every linux libc/no-libc target.
    const rc = linux_watch.sigaction(.USR1, &act, &g_watch_prev_action);
    if (linux_watch.errno(rc) != .SUCCESS) return error.SigactionFailed;

    g_watch_armed.store(true, .release);
    _ = try std.Thread.spawn(.{}, watchPoller, .{});

    std.debug.print(
        "[watch-addr] armed wasm_off=0x{x} bad_range=[0x{x}..0x{x}) min_mem={d}MB main_tid={d}\n",
        .{ off, lo, hi, mb, g_watch_main_tid },
    );
}

fn parseWatchU32Hex(s: []const u8) !u32 {
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    const hex = if (std.mem.startsWith(u8, trimmed, "0x") or std.mem.startsWith(u8, trimmed, "0X"))
        trimmed[2..]
    else
        trimmed;
    return std.fmt.parseInt(u32, hex, 16);
}

fn parseWatchUsizeDec(s: []const u8) !usize {
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    return std.fmt.parseInt(usize, trimmed, 10);
}

/// Called from `refreshVmCtxMemory` so the watcher always reads the
/// freshest host base, including across `memory.grow` remappings.
fn watchAddrNoteMemory(host_base: usize, wasm_size: usize) void {
    const cfg = g_watch_cfg orelse return;
    if (wasm_size < cfg.min_mem_bytes) return;
    g_watch_host_base.store(host_base, .release);
}
extern "kernel32" fn RtlCaptureContext(ContextRecord: *windows.CONTEXT) callconv(.winapi) void;
extern "kernel32" fn RtlRestoreContext(ContextRecord: *windows.CONTEXT, ExceptionRecord: ?*anyopaque) callconv(.winapi) noreturn;

// Win32 memory-protect flags and APIs used by resetStackGuardPage.
// Declared locally so we don't depend on std.os.windows exposing them.
const PAGE_READWRITE: u32 = 0x04;
const PAGE_GUARD: u32 = 0x100;
const MEM_COMMIT: u32 = 0x1000;
const MEM_DECOMMIT: u32 = 0x4000;

const MEMORY_BASIC_INFORMATION = extern struct {
    BaseAddress: ?*anyopaque,
    AllocationBase: ?*anyopaque,
    AllocationProtect: u32,
    PartitionId: u16,
    _pad: u16,
    RegionSize: usize,
    State: u32,
    Protect: u32,
    Type: u32,
};

extern "kernel32" fn VirtualProtect(
    lpAddress: ?*anyopaque,
    dwSize: usize,
    flNewProtect: u32,
    lpflOldProtect: *u32,
) callconv(.winapi) windows.BOOL;

extern "kernel32" fn VirtualQuery(
    lpAddress: ?*const anyopaque,
    lpBuffer: *MEMORY_BASIC_INFORMATION,
    dwLength: usize,
) callconv(.winapi) usize;

extern "kernel32" fn VirtualFree(
    lpAddress: ?*anyopaque,
    dwSize: usize,
    dwFreeType: u32,
) callconv(.winapi) windows.BOOL;

extern "kernel32" fn SetThreadStackGuarantee(
    StackSizeInBytes: *u32,
) callconv(.winapi) windows.BOOL;

/// Re-arm the current thread's stack guard page after a caught
/// `STATUS_STACK_OVERFLOW`. The OS removed `PAGE_GUARD` from the page
/// that was hit and committed it as ordinary R/W memory, so a subsequent
/// overflow in the same thread walks past the end of the stack and the
/// process aborts with `STATUS_ACCESS_VIOLATION` — bypassing our VEH.
///
/// Mirrors the behaviour of MSVC CRT's `_resetstkoflw`: find the lowest
/// committed page in the current thread's stack allocation and mark it
/// `PAGE_READWRITE | PAGE_GUARD` so the OS raises another
/// `STATUS_STACK_OVERFLOW` on the next overrun.
///
/// Must be called on a clean stack — i.e. after `RtlRestoreContext` has
/// returned us to the capture site in `callFuncScalar`, well above the
/// former-guard page we're about to touch.
fn resetStackGuardPage() void {
    if (comptime builtin.os.tag != .windows) return;

    // Probe any on-stack address to locate the stack's allocation base.
    var mbi: MEMORY_BASIC_INFORMATION = undefined;
    var probe: usize = 0;
    const probe_ptr: *const anyopaque = @ptrCast(&probe);
    if (VirtualQuery(probe_ptr, &mbi, @sizeOf(MEMORY_BASIC_INFORMATION)) == 0) return;
    const alloc_base = mbi.AllocationBase orelse return;

    // Walk up from the allocation base skipping uncommitted pages to
    // find the first committed page — that's where the guard belongs.
    var cursor: usize = @intFromPtr(alloc_base);
    while (true) {
        if (VirtualQuery(@ptrFromInt(cursor), &mbi, @sizeOf(MEMORY_BASIC_INFORMATION)) == 0) return;
        if (mbi.AllocationBase != alloc_base) return;
        if (mbi.State == MEM_COMMIT) break;
        cursor +%= mbi.RegionSize;
        if (mbi.RegionSize == 0) return;
    }

    const page_size: usize = std.heap.page_size_min;

    // After a stack overflow the OS committed the former guard page and
    // additional pages below it for SetThreadStackGuarantee.  These extra
    // committed pages reduce the reservoir of reserved pages needed by
    // the next overflow's exception dispatch.  Decommit a few pages back
    // to MEM_RESERVE so the OS can reuse them for the next guarantee.
    const reserve_pages = 8; // 32 KB — comfortably covers a 16 KB guarantee
    const pages_in_region = mbi.RegionSize / page_size;
    if (pages_in_region >= 2) {
        const decommit_pages = @min(reserve_pages, pages_in_region - 1);
        const decommit_bytes = decommit_pages * page_size;
        _ = VirtualFree(@ptrFromInt(cursor), decommit_bytes, MEM_DECOMMIT);
        var old_protect: u32 = 0;
        _ = VirtualProtect(
            @ptrFromInt(cursor + decommit_bytes),
            page_size,
            PAGE_READWRITE | PAGE_GUARD,
            &old_protect,
        );
    } else {
        // Single committed page: just re-arm as guard (pre-existing
        // behaviour; may not survive a second overflow).
        var old_protect: u32 = 0;
        _ = VirtualProtect(@ptrFromInt(cursor), page_size, PAGE_READWRITE | PAGE_GUARD, &old_protect);
    }
}

threadlocal var active_guard_base: usize = 0;
threadlocal var active_guard_end: usize = 0;

const PosixSig = if (builtin.os.tag == .linux) std.os.linux.SIG else if (posix_trap_supported) std.posix.SIG else void;
const PosixSiginfo = if (builtin.os.tag == .linux) std.os.linux.siginfo_t else if (posix_trap_supported) std.posix.siginfo_t else void;
const PosixSigaction = if (builtin.os.tag == .linux) std.os.linux.Sigaction else if (posix_trap_supported) std.posix.Sigaction else void;

var posix_trap_handler_state: std.atomic.Value(u8) = .init(0);
var prev_sigsegv_action: PosixSigaction = undefined;
var prev_sigbus_action: PosixSigaction = undefined;

fn posixTrapFaultAddr(info: *const PosixSiginfo) usize {
    if (@hasField(PosixSiginfo, "fields")) {
        return @intFromPtr(info.fields.sigfault.addr);
    } else if (@hasField(PosixSiginfo, "addr")) {
        return @intFromPtr(info.addr);
    }
    return 0;
}

fn posixTrapHandler(sig: PosixSig, info: *const PosixSiginfo, ctx_ptr: ?*anyopaque) callconv(.c) void {
    if (comptime !posix_trap_supported) return;
    if (isTrapCatching()) {
        const state = activeAotCallState();
        const guard_base = if (active_guard_base != 0) active_guard_base else if (state) |s| s.guard_base else 0;
        const guard_end = if (active_guard_end != 0) active_guard_end else if (state) |s| s.guard_end else 0;
        const fault_addr = posixTrapFaultAddr(info);
        if ((guard_base != 0 and fault_addr >= guard_base and fault_addr < guard_end) or
            types.MemoryInstance.isAddressInRegisteredGuardRange(fault_addr))
        {
            noteTrapReason(.out_of_bounds_memory);
            trapLongjmp();
        }
    }

    const prev_act: *const PosixSigaction = if (sig == .SEGV) &prev_sigsegv_action else &prev_sigbus_action;
    const sa_siginfo_flag = if (comptime builtin.os.tag == .linux) std.os.linux.SA.SIGINFO else std.posix.SA.SIGINFO;
    if ((prev_act.flags & sa_siginfo_flag) != 0) {
        if (prev_act.handler.sigaction) |prev_sa| {
            if (prev_sa != &posixTrapHandler) {
                prev_sa(sig, info, ctx_ptr);
                return;
            }
        }
    } else if (prev_act.handler.handler) |prev_h| {
        if (prev_h != PosixSig.DFL and prev_h != PosixSig.IGN) {
            prev_h(sig);
            return;
        }
    }

    if (comptime builtin.os.tag == .linux) {
        const dfl_act: std.os.linux.Sigaction = .{
            .handler = .{ .handler = std.os.linux.SIG.DFL },
            .mask = std.os.linux.sigemptyset(),
            .flags = 0,
        };
        _ = std.os.linux.sigaction(sig, &dfl_act, null);
    } else {
        const dfl_act: std.posix.Sigaction = .{
            .handler = .{ .handler = std.posix.SIG.DFL },
            .mask = std.posix.sigemptyset(),
            .flags = 0,
        };
        std.posix.sigaction(sig, &dfl_act, null);
    }
}

pub fn ensurePosixTrapHandlerInstalled() void {
    if (comptime !posix_trap_supported) return;
    while (true) {
        switch (posix_trap_handler_state.load(.acquire)) {
            2 => return,
            0 => {
                if (posix_trap_handler_state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                    if (comptime builtin.os.tag == .linux) {
                        const act: std.os.linux.Sigaction = .{
                            .handler = .{ .sigaction = posixTrapHandler },
                            .mask = std.os.linux.sigemptyset(),
                            .flags = std.os.linux.SA.SIGINFO | std.os.linux.SA.NODEFER,
                        };
                        _ = std.os.linux.sigaction(.SEGV, &act, &prev_sigsegv_action);
                        _ = std.os.linux.sigaction(.BUS, &act, &prev_sigbus_action);
                    } else {
                        const act: std.posix.Sigaction = .{
                            .handler = .{ .sigaction = posixTrapHandler },
                            .mask = std.posix.sigemptyset(),
                            .flags = std.posix.SA.SIGINFO | std.posix.SA.NODEFER,
                        };
                        std.posix.sigaction(.SEGV, &act, &prev_sigsegv_action);
                        std.posix.sigaction(.BUS, &act, &prev_sigbus_action);
                    }
                    posix_trap_handler_state.store(2, .release);
                    return;
                }
            },
            1 => std.atomic.spinLoopHint(),
            else => unreachable,
        }
    }
}

fn computeGuardRange(inst: *const AotInstance) struct { base: usize, end: usize } {
    if (inst.memories.len > 0) {
        const mem = inst.memories[0];
        if (mem.reserved_size > 0) {
            const base: usize = if (mem.reserved_base) |rb| @intFromPtr(rb) else @intFromPtr(mem.data.ptr);
            return .{ .base = base, .end = base +| mem.reserved_size };
        }
    }
    return .{ .base = 0, .end = 0 };
}

fn trapLongjmp() noreturn {
    const state = activeAotCallState() orelse std.process.exit(2);
    state.trap_occurred.store(true, .seq_cst);
    if (comptime windows_trap_supported) {
        RtlRestoreContext(&state.saved_ctx, null);
    }
    if (comptime posix_trap_supported) {
        // Resume at the `trap_jmp.capture` site in callFuncScalar, which
        // then returns `error.WasmTrap`.
        trap_jmp.restore(&state.posix_trap_buf, 1);
    }
    // No trap-catch support on this target: fall back to exit.
    std.process.exit(2);
}

fn vehHandler(info: *windows.EXCEPTION_POINTERS) callconv(.winapi) c_long {
    const rec = info.ExceptionRecord;
    const ctx = info.ContextRecord;
    const code = rec.ExceptionCode;
    // Wasm-like traps we want to turn into error.WasmTrap when armed:
    //   0xC0000005 STATUS_ACCESS_VIOLATION  (OOB / null deref)
    //   0xC0000094 STATUS_INTEGER_DIVIDE_BY_ZERO
    //   0xC0000095 STATUS_INTEGER_OVERFLOW
    //   0xC000001D STATUS_ILLEGAL_INSTRUCTION (unreachable → ud2)
    //   0xC00000FD STATUS_STACK_OVERFLOW
    const is_wasm_fault = code == 0xC0000005 or
        code == 0xC0000094 or
        code == 0xC0000095 or
        code == 0xC000001D or
        code == 0xC00000FD;
    const state = activeAotCallState();
    const frame = if (state) |active| active.trap_decode else TrapDecodeFrame{};
    const rip: usize = @intCast(ctx.Rip);
    const in_code = frame.code_base != 0 and frame.code_size != 0 and
        rip >= frame.code_base and rip < frame.code_base + frame.code_size;
    // If armed, redirect any wasm-like fault to trapLongjmp. We used to
    // only redirect when RIP was inside the generated code, but a null
    // table entry in call_indirect causes RIP=0 at fault time (the
    // `call r11` has already transferred control), so the fault site is
    // outside the code region. The armed check is sufficient to
    // distinguish wasm traps from unrelated process-wide faults.
    if (is_wasm_fault and state != null and state.?.trap_catching.load(.seq_cst)) {
        _ = in_code;
        if (code == 0xC0000005 and rec.NumberParameters >= 2) {
            const fault_addr = rec.ExceptionInformation[1];
            const guard_base = if (active_guard_base != 0) active_guard_base else state.?.guard_base;
            const guard_end = if (active_guard_end != 0) active_guard_end else state.?.guard_end;
            if ((guard_base != 0 and fault_addr >= guard_base and fault_addr < guard_end) or
                types.MemoryInstance.isAddressInRegisteredGuardRange(fault_addr))
            {
                noteTrapReason(.out_of_bounds_memory);
            }
        }
        state.?.trap_occurred.store(true, .seq_cst);
        state.?.last_trap_code.store(code, .seq_cst);
        if (code == 0xC00000FD) {
            noteTrapReason(.stack_overflow);
            // Stack overflow: restore the full saved context so we
            // resume at the RtlCaptureContext site on a healthy stack.
            // Using trapLongjmp here is fragile because it would run
            // on the nearly-exhausted overflowed stack.
            ctx.* = state.?.saved_ctx;
        } else {
            ctx.Rip = @intFromPtr(&trapLongjmp);
        }
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    if (rec.ExceptionCode == 0xC0000005) { // STATUS_ACCESS_VIOLATION
        const fault: usize = @intCast(rec.ExceptionInformation[1]);
        std.debug.print(
            "\n=== VEH CRASH === RIP=0x{x} (code+0x{x}) fault=0x{x}",
            .{ rip, rip -% frame.code_base, fault },
        );
        if (frame.mem_base != 0 and fault >= frame.mem_base and fault < frame.mem_base +% frame.mem_size) {
            std.debug.print(" (wasm mem[0x{x}])", .{fault - frame.mem_base});
        } else if (frame.mem_base != 0) {
            const delta: isize = @as(isize, @bitCast(fault)) - @as(isize, @bitCast(frame.mem_base));
            std.debug.print(" (mem_base+0x{x} delta={d})", .{ fault -% frame.mem_base, delta });
        }
        std.debug.print("\n", .{});
        std.debug.print("RAX=0x{x} RCX=0x{x} RDX=0x{x} RBX=0x{x}\n", .{ ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx });
        std.debug.print("RSI=0x{x} RDI=0x{x} RBP=0x{x} RSP=0x{x}\n", .{ ctx.Rsi, ctx.Rdi, ctx.Rbp, ctx.Rsp });
        std.debug.print("R8=0x{x} R9=0x{x} R10=0x{x} R11=0x{x}\n", .{ ctx.R8, ctx.R9, ctx.R10, ctx.R11 });
        std.debug.print("R12=0x{x} R13=0x{x} R14=0x{x} R15=0x{x}\n", .{ ctx.R12, ctx.R13, ctx.R14, ctx.R15 });
        if (frame.code_base != 0 and frame.code_size != 0) {
            const rip_off: usize = rip -% frame.code_base;
            if (rip_off < frame.code_size) {
                const start: usize = if (rip_off > 32) rip_off - 32 else 0;
                const end: usize = @min(rip_off + 16, frame.code_size);
                const p: [*]const u8 = @ptrFromInt(frame.code_base + start);
                std.debug.print("code@[0x{x}..0x{x}]:", .{ start, end });
                var i: usize = 0;
                while (i < end - start) : (i += 1) {
                    const marker: u8 = if (start + i == rip_off) '>' else ' ';
                    std.debug.print("{c}{x:0>2}", .{ marker, p[i] });
                }
                std.debug.print("\n", .{});
            }
        }
    }
    return 0; // EXCEPTION_CONTINUE_SEARCH
}

extern "kernel32" fn AddVectoredExceptionHandler(
    First: u32,
    Handler: *const fn (*windows.EXCEPTION_POINTERS) callconv(.winapi) c_long,
) callconv(.winapi) ?*anyopaque;

/// Compact context passed to AOT-compiled functions as a hidden first parameter.
/// Laid out as a flat struct so compiled code can load fields at known offsets.
pub const VmCtx = extern struct {
    /// Base pointer to linear memory (memory 0).
    memory_base: usize = 0,
    /// Size of linear memory in bytes (current, may grow).
    memory_size: usize = 0,
    /// Pointer to flat globals storage. Scalar/reference globals use 8-byte
    /// slots; v128 globals use 16-byte aligned, 16-byte slots.
    globals_ptr: usize = 0,
    /// Pointer to array of host function pointers (one per import).
    host_functions_ptr: usize = 0,
    /// Maximum allocated memory region size in bytes (for grow bounds checking).
    memory_max_size: usize = 0,
    /// Pointer to function pointer table (for call_indirect).
    /// Entry i is the native code address for module function i.
    func_table_ptr: usize = 0,
    /// Number of globals.
    globals_count: u32 = 0,
    /// Number of host functions.
    host_functions_count: u32 = 0,
    /// Current memory size in pages (for memory.size instruction).
    memory_pages: u32 = 0,
    /// Number of entries in the func_table (indexed by call_indirect elem idx).
    /// Used by inline bounds checks emitted for call_indirect to trap on
    /// out-of-range indices rather than dereferencing past the table.
    func_table_len: u32 = 0,
    /// Native function pointer for memory.grow host helper.
    /// Pointer to host function invoked by `memory.grow` in AOT-compiled code.
    /// Signature: fn (vmctx: *VmCtx, delta_pages: i32) callconv(.c) i32
    /// Returns previous page count on success, -1 on failure.
    mem_grow_fn: usize = 0,
    /// Opaque pointer to the owning AotInstance (used by host helpers).
    instance_ptr: usize = 0,
    /// Native function pointer for the out-of-bounds memory trap helper.
    /// Signature: fn (vmctx: *VmCtx) callconv(.c) noreturn
    /// Called from inline bounds checks emitted by AOT load/store codegen
    /// when a wasm memory access would exceed `memory_size`.
    trap_oob_fn: usize = 0,
    /// `fn (*VmCtx) noreturn` — called by AOT code for wasm `unreachable`.
    trap_unreachable_fn: usize = 0,
    /// `fn (*VmCtx) noreturn` — called for integer divide-by-zero.
    trap_idivz_fn: usize = 0,
    /// `fn (*VmCtx) noreturn` — called for signed INT_MIN/-1 overflow.
    trap_iovf_fn: usize = 0,
    /// `fn (*VmCtx) noreturn` — called for invalid float→int conversion
    /// (NaN or out-of-range) in `trunc_f*_*` opcodes.
    trap_ivc_fn: usize = 0,
    /// Pointer to native function pointer array indexed by module funcidx.
    /// Populated in `mapCodeExecutable` and read by AOT code generated for
    /// `ref.func`. Length is `module.import_function_count + module.func_count`.
    funcptrs_ptr: usize = 0,
    /// Native function pointer for the table.grow host helper.
    /// Signature: fn (vmctx: *VmCtx, init_val: i64, delta: i32) callconv(.c) i32
    /// Returns previous table size on success, -1 on failure.
    table_grow_fn: usize = 0,
    /// Pointer to an array of per-table descriptors, one per declared table:
    /// `extern struct { ptr: u64, len: u32, _pad: u32,
    ///                  type_backing_ptr: u64 }` (24 bytes).
    /// Used by table_get/table_set/table_size codegen for multi-table support.
    /// For table 0, `ptr` aliases `func_table_ptr` and `len` aliases
    /// `func_table_len`.
    tables_info_ptr: usize = 0,
    /// Native function pointer for the `table.init` host helper.
    /// Signature:
    ///   fn (vmctx: *VmCtx,
    ///       packed_seg_table: u64,   // seg_idx | (table_idx << 32)
    ///       packed_dst_src: u64,     // dst     | (src << 32)
    ///       len: u32) callconv(.c) void
    /// Traps on OOB (src+len > seg.len, dst+len > table.len) or
    /// already-dropped passive segment.
    table_init_fn: usize = 0,
    /// Native function pointer for the `elem.drop` host helper.
    /// Signature: fn (vmctx: *VmCtx, seg_idx: u32) callconv(.c) void
    /// Marks the passive element segment as dropped (idempotent).
    elem_drop_fn: usize = 0,
    /// Pointer to `[]u32` of length `module.func_types.len`.
    /// `sig_table[type_idx]` is the process-global canonical sig_id
    /// (from `sig_registry.global()`) for that module type. AOT
    /// codegen for `call_indirect (type $t)` loads the expected
    /// sig_id from `sig_table[$t]` and compares it to the slot's
    /// sig_id read from `TableInstance.type_backing`.
    sig_table_ptr: usize = 0,
    /// Pointer to `[]u32` of length
    /// `import_function_count + func_count`.
    /// `func_sig_ids[funcidx]` is the canonical sig_id for that
    /// function's declared type. Used by writer sites that know the
    /// module-level funcidx (e.g. active elem-segment copy,
    /// `table.init` applied from a passive elem segment) to populate
    /// `TableInstance.type_backing` in lockstep with a funcref store.
    func_sig_ids_ptr: usize = 0,
    /// Pointer to `[]PtrSigEntry` sorted ascending by `ptr`. One
    /// entry per resolved funcptr in this instance (imports + locals).
    /// Used by writer sites that receive a raw funcptr (e.g.
    /// `table.set` with a funcref value, cross-table `table.copy`)
    /// and must derive the matching sig_id via binary search.
    ptr_to_sig_ptr: usize = 0,
    /// Number of entries in `ptr_to_sig`.
    ptr_to_sig_len: u32 = 0,
    /// Padding to align table_set_fn to 8 bytes.
    _pad_pts: u32 = 0,
    /// Native function pointer for the `table.set` host helper.
    /// Signature: fn (vmctx: *VmCtx, table_idx: u32, elem_idx: u32,
    ///               value: usize) callconv(.c) void
    /// Updates the native address, signature ID and shared reference together.
    table_set_fn: usize = 0,
    /// Native function pointer for `memory.atomic.wait32`.
    /// Signature: fn (vmctx: *VmCtx, addr: u32, expected: u32, timeout_ns: i64) callconv(.c) i32
    /// Returns 0 (ok/woken), 1 (not-equal), 2 (timed-out).
    futex_wait32_fn: usize = 0,
    /// Native function pointer for `memory.atomic.wait64`.
    /// Signature: fn (vmctx: *VmCtx, addr: u32, exp_lo: u32, exp_hi: u32, timeout_ns: i64) callconv(.c) i32
    futex_wait64_fn: usize = 0,
    /// Native function pointer for `memory.atomic.notify`.
    /// Signature: fn (vmctx: *VmCtx, addr: u32, count: u32) callconv(.c) i32
    /// Returns number of waiters woken.
    futex_notify_fn: usize = 0,
    /// Native function pointer for `memory.fill` host helper.
    /// Signature: fn (vmctx: *VmCtx, dst: u32, val: u32, len: u32) callconv(.c) void
    /// Performs bounds check against `memory_size`; traps via `trap_oob_fn`
    /// if `dst + len > memory_size`. Otherwise writes `val & 0xFF` to
    /// `len` bytes starting at `memory_base + dst`.
    mem_fill_fn: usize = 0,
    /// Native function pointer for `memory.copy` host helper.
    /// Signature: fn (vmctx: *VmCtx, dst: u32, src: u32, len: u32) callconv(.c) void
    /// Performs bounds checks against `memory_size` for both ranges;
    /// traps via `trap_oob_fn` if either `dst + len` or `src + len`
    /// exceeds `memory_size`. Handles overlapping regions (memmove
    /// semantics).
    mem_copy_fn: usize = 0,
    /// Pointer to `[]*TagInstance` for this instance — `inst.tags.ptr`.
    /// AOT codegen for `throw` indexes this to resolve `tag_idx` →
    /// `*TagInstance` at runtime. Length matches `tags_count`.
    /// Issue #672.
    tags_ptr: usize = 0,
    /// Number of entries in `tags_ptr`.
    tags_count: u32 = 0,
    /// Padding to keep the following 8-byte field aligned.
    _pad_tags: u32 = 0,
    /// `fn (*VmCtx, *TagInstance) noreturn` — invoked by AOT-compiled
    /// `throw` when no in-function catch handler claims the exception.
    /// Reads `exception_params` / `exception_param_count`, records the
    /// pending exception, and longjmps via `trapLongjmp` (Windows) or
    /// exits the process (other platforms) — mirroring `trap_unreachable_fn`.
    /// Issue #672.
    aot_throw_uncaught_fn: usize = 0,
    /// Scratch buffer where AOT-compiled `throw` writes the wasm operand
    /// stack values that constitute the exception payload, one per slot.
    /// 16 slots = max exception arity supported by the leaf-function
    /// path. Read by `aotThrowUncaught` to relay them to the embedder.
    /// Per-thread isolation is the embedder's responsibility (one VmCtx
    /// per call-frame chain).
    exception_params: [16]u64 = @as([16]u64, @splat(0)),
    /// Valid-prefix length of `exception_params` for the most recent throw.
    exception_param_count: u32 = 0,
    /// Padding so `wasi_ctx` stays 8-byte aligned.
    _pad_exc: u32 = 0,
    /// Opaque pointer to the `WasiCtx` driving the WASI host imports
    /// for this AOT instance (issue #644 + Approach A). `0` means no
    /// WASI context was attached — AOT WASI adapters in
    /// `src/runtime/aot/host_bridge.zig` then fall back to the
    /// stateless `wasi_core.zig` defaults (zero-args, stdout-only)
    /// instead of the full filesystem / preopen / fd-table surface.
    /// Set during `wamr run <core.wasm>` after `instantiate` so the
    /// AOT path matches the interpreter's WASI semantics.
    wasi_ctx: usize = 0,
    /// Helper used by lazy-JIT entry stubs. Signature:
    /// `fn (vmctx: *VmCtx, local_idx: u32) callconv(.c) usize`.
    /// Returns the native address of the resolved body (compiling on
    /// demand if still pending), or 0 on failure.
    lazy_compile_fn: usize = 0,
    /// Pointer to this execution instance's per-thread context. Appended
    /// after every codegen-addressed field so existing AOT offsets remain
    /// unchanged.
    thread_context: usize = 0,
    /// `fn (*VmCtx) noreturn` — called when an atomic memory instruction's
    /// effective address is not naturally aligned. Appended so every prior
    /// codegen-addressed offset remains stable.
    trap_unaligned_fn: usize = 0,
    /// Group-cancel word polled by AOT-compiled loop headers (#616). The
    /// thread group writes 1 into every member's VmCtx when a terminal
    /// outcome is claimed, so a guest loop that never calls a host function
    /// still reaches an interruption point. Zero means "keep running", and
    /// codegen only emits the poll for modules that import
    /// `wasi.thread-spawn`, so non-threaded artifacts pay nothing.
    cancel_flag: u32 = 0,
    /// Padding so `cancel_point_fn` stays 8-byte aligned.
    _pad_cancel: u32 = 0,
    /// `fn (*VmCtx) callconv(.c) noreturn` — invoked when a loop-header poll
    /// observes `cancel_flag != 0`. Unwinds this thread the same way a trap
    /// does so bounded teardown can reclaim it.
    cancel_point_fn: usize = 0,
    /// `fn (*VmCtx, packed_seg_memory, packed_dst_src, len) void`.
    memory_init_fn: usize = 0,
    /// `fn (*VmCtx, seg_idx) void`.
    data_drop_fn: usize = 0,
    /// Immutable manager-local task-group identity for targeted cancellation.
    /// Published with release ordering by the AOT call scope; broadcasters
    /// compare it with acquire ordering and never dereference group storage.
    cancel_group_token: u32 = 0,
    _pad_cancel_group: u32 = 0,
    /// Cached `tables_info[0].type_backing_ptr` (`[*]const u32` sig-id array
    /// for table 0) so `call_indirect` on table 0 can load the signature ID
    /// directly from `VmCtx` without chasing `tables_info_ptr`.
    func_table_type_backing_ptr: usize = 0,
    tier_counters_ptr: usize = 0,
    tier_trigger_fn: usize = 0,
    tier_counters_len: u32 = 0,
    /// Loop headers a baseline activation passes before its first OSR poll.
    osr_countdown: i32 = 0,
    /// `fn (*VmCtx, loop_offset: u32, local_idx: u32, *osr.Activation) usize`,
    /// called when a baseline countdown expires. Returns the OSR entry to jump
    /// to, or 0 to stay. 0 here means tiering is not attached.
    osr_poll_fn: usize = 0,
    /// Pointer to context-safe native function references indexed by module
    /// funcidx. Local entries switch to this instance's VmCtx before calling.
    funcref_ptrs_ptr: usize = 0,
    /// `fn (*VmCtx, packed_offset_table, value, len) void`.
    table_fill_fn: usize = 0,
    /// Kept for the native stack limit and its trap helper.
    _reserved_stack_limit: [2]usize = @splat(0),
    /// `[*]MemoryInfo`, one descriptor per memory, read by compiled code
    /// that accesses any memory but the first (AOT format 15). Appended so
    /// format-14 code keeps every existing VmCtx offset.
    memories_info_ptr: usize = 0,
    /// The helpers below take the memory index after the VmCtx.
    mem_grow_indexed_fn: usize = 0,
    mem_fill_indexed_fn: usize = 0,
    mem_copy_indexed_fn: usize = 0,
    futex_notify_indexed_fn: usize = 0,
    futex_wait32_indexed_fn: usize = 0,
    futex_wait64_indexed_fn: usize = 0,
};

pub const vmctx_func_table_type_backing_ptr_offset: u32 = @offsetOf(VmCtx, "func_table_type_backing_ptr");
comptime {
    std.debug.assert(vmctx_func_table_type_backing_ptr_offset == 472);
}

test "native embedding ABI matches every hosted VmCtx field" {
    const Native = @import("native_abi.zig").VmCtx;
    try std.testing.expectEqual(@sizeOf(VmCtx), @sizeOf(Native));
    inline for (@typeInfo(Native).@"struct".field_names) |name| {
        try std.testing.expectEqual(@offsetOf(VmCtx, name), @offsetOf(Native, name));
    }
}

pub const PtrSigEntry = function_refs.PtrSigEntry;
/// Host helper invoked from AOT-compiled memory loads/stores when an
/// out-of-bounds access is detected. Mirrors the interpreter's
/// `error.OutOfBoundsMemoryAccess` trap. Exits the process with code 2
/// rather than allowing the native CPU to SIGSEGV on unmapped memory.
///
/// NOTE: This terminates the host process. A future change could thread
/// the trap back through a setjmp/longjmp path so that `callFunc` can
/// return `error.OutOfBoundsMemoryAccess`, matching interp semantics
/// for embedded usage. For the current CLI this is sufficient.
const TrapDecodeFrame = struct {
    code_base: usize = 0,
    code_size: usize = 0,
    func_offsets: []const u32 = &.{},
    func_names: []const types.NameSection.FunctionName = &.{},
    imported_function_count: u32 = 0,
    mem_base: usize = 0,
    mem_size: usize = 0,
    /// Locates code tiered outside the module blob; null when not tiered.
    tiering: ?*TieringState = null,
};

pub const TrapReason = enum(u8) {
    unknown,
    /// The `unreachable` instruction, or a check that shares its helper: a null
    /// or mismatched indirect call, or an out-of-bounds table access.
    unreachable_or_invalid_table_use,
    integer_divide_by_zero,
    integer_overflow,
    invalid_conversion_to_integer,
    stack_overflow,
    /// An import failed without running guest code that trapped.
    host_import_failed,
    out_of_bounds_memory,
    unaligned_atomic,
    expected_shared_memory,
    fuel_exhausted,
    timed_out,
    uncaught_exception,
    /// Not a trap in the guest: it called `wasi:cli/exit`.
    guest_exit,
    unresolved_import,
};

/// Per-native-call AOT bookkeeping. A stack-local instance is bound to the
/// active `ThreadExecutionContext`, so concurrent AOT calls never share trap
/// decode, jump-buffer, or cancellation/trap state.
const AotCallState = struct {
    active_instance: ?*AotInstance = null,
    trap_decode: TrapDecodeFrame = .{},
    posix_trap_buf: if (posix_trap_supported) trap_jmp.JmpBuf else void =
        if (posix_trap_supported) undefined else {},
    saved_ctx: (if (windows_trap_supported) windows.CONTEXT else void) align(16) =
        if (windows_trap_supported) undefined else {},
    trap_catching: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    trap_occurred: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    cancel_unwind: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    last_trap_code: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    trap_reason: std.atomic.Value(u8) =
        std.atomic.Value(u8).init(@backingInt(TrapReason.unknown)),
    guard_base: usize = 0,
    guard_end: usize = 0,
};

pub fn currentActiveInstance() ?*AotInstance {
    const context = execution_context.current() orelse return null;
    const state = context.backendContext(AotCallState) orelse return null;
    return state.active_instance;
}

fn contextTerminating(
    inst: *AotInstance,
    context_ptr: usize,
) bool {
    if (comptime !config.lib_wasi_threads) return false;
    if (context_ptr != 0) {
        const context: *execution_context.ThreadExecutionContext =
            @ptrFromInt(context_ptr);
        if (context.threadGroup(thread_manager.ThreadManager)) |manager|
            return manager.isTerminatingForContext(context);
    }
    if (inst.thread_context.threadGroup(thread_manager.ThreadManager)) |manager|
        return manager.isProcessTerminating();
    return false;
}

const CancellationRaceTestHook = struct {
    vmctx: *VmCtx,
    broadcast_observed: std.atomic.Value(bool) = .init(false),
    resume_broadcast: std.atomic.Value(bool) = .init(false),
    transition_blocked: std.atomic.Value(bool) = .init(false),
};

var cancellation_race_test_hook: ?*CancellationRaceTestHook = null;

fn publishCancellationContextLocked(
    inst: *AotInstance,
    vmctx: *VmCtx,
    context_ptr: usize,
    wasi_ctx: usize,
    token: u32,
) void {
    vmctx.thread_context = context_ptr;
    vmctx.wasi_ctx = wasi_ctx;
    inst.context_publisher = currentNativeThread();
    const ext_cancel = inst.cancel_requested.load(.acquire);
    if (inst.fuel_metered) {
        if (comptime config.lib_wasi_threads) @atomicStore(u32, &vmctx.cancel_group_token, token, .release);
        if (ext_cancel or contextTerminating(inst, context_ptr)) @atomicStore(u32, &vmctx.cancel_flag, 1, .release);
        return;
    }
    if (comptime !config.lib_wasi_threads) {
        @atomicStore(u32, &vmctx.cancel_flag, if (ext_cancel) 1 else 0, .release);
        return;
    }
    @atomicStore(u32, &vmctx.cancel_group_token, 0, .release);
    @atomicStore(u32, &vmctx.cancel_flag, if (ext_cancel) 1 else 0, .release);
    @atomicStore(u32, &vmctx.cancel_group_token, token, .release);
    if (contextTerminating(inst, context_ptr))
        @atomicStore(u32, &vmctx.cancel_flag, 1, .release);
}

const FuelCallScope = struct {
    inst: *AotInstance,
    vmctx: *VmCtx,
    active: bool,

    fn enter(inst: *AotInstance, vmctx: *VmCtx) RuntimeError!FuelCallScope {
        const active = inst.fuel_metered and @atomicLoad(usize, &inst.active_calls, .acquire) == 1;
        if (active) {
            if (inst.cancel_requested.load(.acquire)) return refuseCall(inst, .timed_out);
            if (inst.sandbox_fuel) |fuel| {
                if (fuel == 0) return refuseCall(inst, .fuel_exhausted);
                @atomicStore(u32, &vmctx.cancel_flag, fuel, .release);
            } else {
                // 0 = unmetered in zero-safe hosted fuel polls.
                @atomicStore(u32, &vmctx.cancel_flag, 0, .release);
            }
        }
        return .{ .inst = inst, .vmctx = vmctx, .active = active };
    }

    fn deinit(self: FuelCallScope) void {
        if (self.active and self.inst.sandbox_fuel != null) {
            self.inst.sandbox_fuel = @atomicLoad(u32, &self.vmctx.cancel_flag, .acquire);
        }
    }
};

threadlocal var native_thread_mark: u8 = 0;

/// Tells the live native threads apart.
fn currentNativeThread() usize {
    return @intFromPtr(&native_thread_mark);
}

const VmCtxExecutionScope = struct {
    inst: *AotInstance,
    vmctx: *VmCtx,
    published_thread_context: usize,
    previous_publisher: usize,
    previous_thread_context: usize,
    previous_wasi_ctx: usize,
    previous_cancel_group_token: u32,

    fn enter(
        inst: *AotInstance,
        context: *execution_context.ThreadExecutionContext,
    ) VmCtxExecutionScope {
        const vmctx = &inst.vmctx;
        inst.lockCancellationContext();
        defer inst.unlockCancellationContext();
        const context_ptr = @intFromPtr(context);
        const scope = VmCtxExecutionScope{
            .inst = inst,
            .vmctx = vmctx,
            .published_thread_context = context_ptr,
            .previous_publisher = inst.context_publisher,
            .previous_thread_context = vmctx.thread_context,
            .previous_wasi_ctx = vmctx.wasi_ctx,
            .previous_cancel_group_token = if (config.lib_wasi_threads)
                @atomicLoad(u32, &vmctx.cancel_group_token, .acquire)
            else
                0,
        };
        const wasi_ctx = if (context.process_state) |state|
            @intFromPtr(state.ptr)
        else
            0;
        publishCancellationContextLocked(
            inst,
            vmctx,
            context_ptr,
            wasi_ctx,
            context.cancellationGroupToken(),
        );
        return scope;
    }

    fn deinit(self: VmCtxExecutionScope) void {
        self.inst.lockCancellationContext();
        defer self.inst.unlockCancellationContext();
        // Only restore LIFO previous context if we are still the active
        // published owner; cooperative thread switches publish the waking
        // live thread's context directly and must not be clobbered by a
        // non-LIFO exiting worker restoring another exited worker's stack.
        if (self.vmctx.thread_context != self.published_thread_context) return;
        // The context of another thread may be gone with its stack. If that thread
        // still waits inside of a call, it publishes its context when it continues.
        if (self.previous_publisher != currentNativeThread()) {
            publishDefaultContextLocked(self.inst);
            return;
        }
        publishCancellationContextLocked(
            self.inst,
            self.vmctx,
            self.previous_thread_context,
            self.previous_wasi_ctx,
            self.previous_cancel_group_token,
        );
    }
};

// 0 = uninitialized, 1 = one thread is installing, 2 = ready.
var g_veh_install_state: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);

fn ensureVehInstalled() void {
    if (comptime !windows_trap_supported) return;
    while (true) {
        switch (g_veh_install_state.load(.acquire)) {
            0 => {
                if (g_veh_install_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) != null)
                    continue;
                if (AddVectoredExceptionHandler(1, vehHandler) == null) {
                    g_veh_install_state.store(0, .release);
                } else {
                    g_veh_install_state.store(2, .release);
                }
                return;
            },
            1 => std.atomic.spinLoopHint(),
            2 => return,
            else => unreachable,
        }
    }
}

pub fn activeAotCallState() ?*AotCallState {
    const thread_ctx = execution_context.current() orelse return null;
    return thread_ctx.backendContext(AotCallState);
}

fn isTrapCatching() bool {
    const state = activeAotCallState() orelse return false;
    return state.trap_catching.load(.seq_cst);
}

fn noteTrapReason(reason: TrapReason) void {
    const state = activeAotCallState() orelse return;
    state.trap_reason.store(@backingInt(reason), .release);
}

/// Why the last guest call made by the running import call ended, if it trapped.
/// A nested call returns its trap as an error, so the host frames between two
/// guest frames release what they hold; `trapFromImport` then ends the caller's
/// call for the same reason. Thread-local because a host frame may run the
/// nested call in another execution context.
const NestedTrap = struct { reason: TrapReason, cancelled: bool = false };
threadlocal var nested_trap: ?NestedTrap = null;

/// Import dispatchers call this before the import runs, so that `trapFromImport`
/// only sees traps from guest calls the import itself made.
pub fn enterImportCall() void {
    nested_trap = null;
}

pub fn nestedCallTrapped() bool {
    return nested_trap != null;
}

/// The import of the running guest instance that is bound to `address`.
pub fn activeImport(address: usize) ?aot_loader.AotImportDesc {
    const inst = currentActiveInstance() orelse return null;
    const index = for (inst.host_functions, 0..) |function, i| {
        if (function != null and @intFromPtr(function.?) == address) break i;
    } else return null;
    var functions: usize = 0;
    for (inst.module.imports) |import| {
        if (import.kind != .function) continue;
        if (functions == index) return import;
        functions += 1;
    }
    return null;
}

/// End the guest call that is waiting for an import that failed for `reason`, or
/// for the trap of guest code that the import ran. The unwind skips the frame of
/// the caller, which must have nothing left to release.
pub fn trapFromImport(reason: TrapReason) noreturn {
    const cause = nested_trap orelse NestedTrap{ .reason = reason };
    nested_trap = null;
    noteTrapReason(cause.reason);
    if (cause.cancelled) {
        if (activeAotCallState()) |state| state.cancel_unwind.store(true, .release);
    }
    if (isTrapCatching()) trapLongjmp();
    std.debug.print("wasm trap: import call failed ({s})\n", .{@tagName(cause.reason)});
    std.process.exit(2);
}

/// Settle a guest call after its trap unwound to the guarded entry point.
fn finishTrappedCall(
    inst: *AotInstance,
    context: *execution_context.ThreadExecutionContext,
    state: *AotCallState,
) error{ ThreadCancelled, WasmTrap } {
    state.trap_catching.store(false, .seq_cst);
    const cancelled = state.cancel_unwind.load(.acquire);
    if (!cancelled) context.markTrap();
    if (comptime windows_trap_supported) {
        if (state.last_trap_code.load(.seq_cst) == 0xC00000FD) resetStackGuardPage();
    }
    inst.last_trap_reason.store(state.trap_reason.load(.acquire), .release);
    nested_trap = .{ .reason = lastTrapReason(inst), .cancelled = cancelled };
    return if (cancelled) error.ThreadCancelled else error.WasmTrap;
}

/// Refuse to start a guest call whose budget or deadline is already used up.
fn refuseCall(inst: *AotInstance, reason: TrapReason) error{WasmTrap} {
    inst.last_trap_reason.store(@backingInt(reason), .release);
    nested_trap = .{ .reason = reason };
    return error.WasmTrap;
}

/// Install the calling AOT instance's diagnostic identity. Caller is
/// expected to have already bound an `AotCallState`.
fn installTrapDecodeFrameFor(inst: *const AotInstance) void {
    const state = activeAotCallState() orelse return;
    const frame = &state.trap_decode;
    if (inst.code_base) |cb| {
        frame.code_base = @intFromPtr(cb);
        frame.code_size = inst.code_size;
        frame.func_offsets = inst.module.func_offsets;
    }
    if (comptime !config.unikraft_jit) {
        if (inst.tiering.isActive()) frame.tiering = @constCast(&inst.tiering);
    }
    frame.func_names = inst.module.function_names;
    frame.imported_function_count = inst.module.import_function_count;
}

/// Resolve `local_func[N]` back to the wasm-side symbol when the AOT
/// artifact preserves a `name` custom section. `local_idx` is the
/// `func_offsets` index reported by the trap helper's PC decode; the
/// wasm function index space prefixes imports, so we shift by the active
/// frame's imported-function count before looking up.
fn lookupLocalFuncName(local_idx: isize) ?[]const u8 {
    if (local_idx < 0) return null;
    const frame = &(activeAotCallState() orelse return null).trap_decode;
    if (frame.func_names.len == 0) return null;
    const wasm_idx: u32 = @intCast(
        @as(usize, @intCast(local_idx)) + frame.imported_function_count,
    );
    for (frame.func_names) |entry| {
        if (entry.index == wasm_idx) return entry.name;
    }
    return null;
}

/// Probe entry-point intended to be called from gdb / watchpoint scripts
/// to map an arbitrary native PC to (local_func, rel_off, name) using the
/// currently-installed trap-decode globals. Prints one line on stderr.
pub export fn aotProbeDecodePc(pc: usize) callconv(.c) void {
    const loc = decodeTrapReturnAddress(pc);
    if (loc.name) |name| {
        std.debug.print(
            "[probe] pc=0x{x} code+0x{x} local_func[{d}] \"{f}\"+0x{x}\n",
            .{ pc, loc.code_off, loc.func_idx, guestText(name), loc.rel_off },
        );
    } else {
        std.debug.print(
            "[probe] pc=0x{x} code+0x{x} local_func[{d}]+0x{x}\n",
            .{ pc, loc.code_off, loc.func_idx, loc.rel_off },
        );
    }
}

pub fn aotTrapOOB(vmctx: *VmCtx) callconv(.c) noreturn {
    noteTrapReason(.out_of_bounds_memory);
    const loc = decodeTrapReturnAddress(@returnAddress());
    if (isTrapCatching()) {
        // Caller has armed trap-as-error; unwind instead of exiting.
        trapLongjmp();
    }
    // Flush any buffered stdout from the guest before we tear down the
    // process so user-visible output isn't lost. Best-effort.
    if (loc.name) |name| {
        std.debug.print(
            "wasm trap: out of bounds memory access (code+0x{x}, local_func[{d}] \"{f}\"+0x{x}, mem_size=0x{x})\n",
            .{ loc.code_off, loc.func_idx, guestText(name), loc.rel_off, vmctx.memory_size },
        );
    } else {
        std.debug.print(
            "wasm trap: out of bounds memory access (code+0x{x}, local_func[{d}]+0x{x}, mem_size=0x{x})\n",
            .{ loc.code_off, loc.func_idx, loc.rel_off, vmctx.memory_size },
        );
    }
    aotTrapOobDumpMem(vmctx);
    std.process.exit(2);
}

/// Forensic dump for #719. Enabled by `WAMR_TRAP_OOB_DUMP=<hex>[,<hex>...]`
/// (each value is a wasm linear-memory address). For every address we
/// print the surrounding 64 bytes, and if the 32-bit value there looks
/// like a valid wasm-memory pointer we follow it and print 64 bytes
/// there too. Intentionally side-effect free if the env var is unset.
fn aotTrapOobDumpMem(vmctx: *VmCtx) void {
    const env = g_trap_oob_dump_env orelse return;
    if (vmctx.memory_base == 0 or vmctx.memory_size == 0) return;
    const mem: [*]const u8 = @ptrFromInt(vmctx.memory_base);

    var it = std.mem.splitScalar(u8, env, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t\r\n");
        if (trimmed.len == 0) continue;
        const hex = if (std.mem.startsWith(u8, trimmed, "0x") or std.mem.startsWith(u8, trimmed, "0X"))
            trimmed[2..]
        else
            trimmed;
        const addr = std.fmt.parseInt(u64, hex, 16) catch {
            std.debug.print("[trap-dump] bad hex token: '{s}'\n", .{trimmed});
            continue;
        };
        dumpAddr(mem, vmctx.memory_size, addr, 0);
    }
}

fn dumpAddr(mem: [*]const u8, mem_size: usize, addr: u64, depth: u8) void {
    const start: u64 = if (addr >= 32) addr - 32 else 0;
    const end: u64 = @min(addr + 64, mem_size);
    if (start >= end) {
        std.debug.print("[trap-dump] addr=0x{x} OUT OF RANGE (mem_size=0x{x})\n", .{ addr, mem_size });
        return;
    }
    std.debug.print("[trap-dump] addr=0x{x} window [0x{x}..0x{x}):\n", .{ addr, start, end });
    var off: u64 = start;
    while (off < end) : (off += 16) {
        const row_end = @min(off + 16, end);
        std.debug.print("  0x{x:0>8}:", .{off});
        var i: u64 = off;
        while (i < row_end) : (i += 1) {
            std.debug.print(" {x:0>2}", .{mem[@intCast(i)]});
        }
        var pad: u64 = row_end;
        while (pad < off + 16) : (pad += 1) std.debug.print("   ", .{});
        std.debug.print("  |", .{});
        i = off;
        while (i < row_end) : (i += 1) {
            const c = mem[@intCast(i)];
            std.debug.print("{c}", .{if (c >= 0x20 and c < 0x7f) c else @as(u8, '.')});
        }
        std.debug.print("|\n", .{});
    }

    if (depth >= 2) return;
    // Try interpreting the aligned u32 at `addr` as a wasm-memory pointer
    // and recurse one level so we can chase treebin-slot → chunk-header.
    if (addr + 4 <= mem_size and addr % 4 == 0) {
        const ptr_le = std.mem.readInt(u32, @as(*const [4]u8, @ptrCast(mem + addr)), .little);
        if (ptr_le != 0 and ptr_le < mem_size) {
            std.debug.print("[trap-dump]   *(u32)0x{x} = 0x{x} (in-range; following)\n", .{ addr, ptr_le });
            dumpAddr(mem, mem_size, ptr_le, depth + 1);
        }
    }
}

/// Resolve the trapping wasm function from `@returnAddress()` for the
/// non-OOB trap helpers (`aotTrapUnreachable`, `aotTrapInt*`,
/// `aotTrapInvalidConversion`). Returns `(local_idx, rel_off, name_opt)`
/// where `local_idx == -1` when no `func_offsets` entry contains the PC.
const TrapPcLocation = struct {
    code_off: usize,
    func_idx: isize,
    rel_off: usize,
    name: ?[]const u8,
};

fn decodeTrapReturnAddress(ret_addr: usize) TrapPcLocation {
    if (activeAotCallState()) |state| if (state.trap_decode.tiering) |tiering| {
        if (tiering.locateCode(ret_addr)) |hit| return .{
            .code_off = hit.offset,
            .func_idx = @intCast(hit.local_idx),
            .rel_off = hit.offset,
            .name = lookupLocalFuncName(@intCast(hit.local_idx)),
        };
    };
    return decodeModuleCodeAddress(ret_addr);
}

/// Decode an address in the module's main code blob only. Takes no locks, so
/// it is safe in a signal handler.
fn decodeModuleCodeAddress(ret_addr: usize) TrapPcLocation {
    const frame = if (activeAotCallState()) |state|
        state.trap_decode
    else
        TrapDecodeFrame{};
    const code_off_s: isize = @as(isize, @bitCast(ret_addr)) -
        @as(isize, @bitCast(frame.code_base));
    const code_off: usize = if (code_off_s >= 0) @intCast(code_off_s) else 0;
    // PC falls outside the currently-installed code region (e.g. a trap
    // raised from a different AOT instance whose decode frame was just
    // restored, or a PC corruption). Refuse to scan the function offsets so we
    // don't report a stale last-index match.
    if (frame.code_size == 0 or code_off >= frame.code_size) {
        printTrapDecodeForensic(ret_addr, "ret-addr above code blob or no code installed");
        return .{ .code_off = code_off, .func_idx = -1, .rel_off = 0, .name = null };
    }
    if (code_off_s < 0) {
        // #406: ret-addr below the AOT code blob is anomalous — the trap
        // helper expects to be called from inside AOT code, so `@returnAddress()`
        // should land inside the active call's code blob.
        // Falling below indicates either host-stack corruption (the return
        // slot got overwritten before the trap helper read it) or the code base
        // being stale. Surface the raw values so the next time this fires we
        // have actionable data instead of the misleading degenerate decode
        // (`local_func[0] "__wasm_call_ctors"+0x0`) below.
        printTrapDecodeForensic(ret_addr, "ret-addr below code blob (host stack corruption?)");
    }
    var func_idx: isize = -1;
    var func_start: usize = 0;
    for (frame.func_offsets, 0..) |off, idx| {
        if (off <= code_off) {
            func_idx = @intCast(idx);
            func_start = off;
        } else break;
    }
    const rel_off: usize = if (code_off >= func_start) code_off - func_start else 0;
    return .{
        .code_off = code_off,
        .func_idx = func_idx,
        .rel_off = rel_off,
        .name = lookupLocalFuncName(func_idx),
    };
}

/// #406 forensic: when the trap-PC decoder hits a fallback path
/// (ret_addr outside the AOT code blob), print the raw inputs so the
/// next time a flake fires we get actionable data instead of just the
/// misleading symbolic decode the caller is about to print. Tagged
/// `[#406]` for grep-ability across CI logs.
fn printTrapDecodeForensic(ret_addr: usize, why: []const u8) void {
    const frame = if (activeAotCallState()) |state|
        state.trap_decode
    else
        TrapDecodeFrame{};
    std.debug.print(
        "[#406] trap decoder fallback: {s} — raw ret=0x{x} code_base=0x{x} code_size=0x{x}\n",
        .{ why, ret_addr, frame.code_base, frame.code_size },
    );
}

fn printTrapWithPc(kind: []const u8, loc: TrapPcLocation) void {
    if (loc.name) |name| {
        std.debug.print(
            "wasm trap: {s} (code+0x{x}, local_func[{d}] \"{f}\"+0x{x})\n",
            .{ kind, loc.code_off, loc.func_idx, guestText(name), loc.rel_off },
        );
    } else {
        std.debug.print(
            "wasm trap: {s} (code+0x{x}, local_func[{d}]+0x{x})\n",
            .{ kind, loc.code_off, loc.func_idx, loc.rel_off },
        );
    }
}

/// Host helper invoked from AOT-compiled code for `unreachable`,
/// integer divide-by-zero, INT_MIN/-1 overflow, and invalid float→int
/// conversion. When the caller has armed trap-as-error
/// (the active call state's `trap_catching` is true), longjmps back to
/// `callFuncScalar`, which
/// returns `error.WasmTrap`. Otherwise prints a diagnostic and exits.
pub fn aotTrapUnreachable(vmctx: *VmCtx) callconv(.c) noreturn {
    _ = vmctx;
    noteTrapReason(.unreachable_or_invalid_table_use);
    const loc = decodeTrapReturnAddress(@returnAddress());
    if (isTrapCatching()) trapLongjmp();
    printTrapWithPc("unreachable", loc);
    std.process.exit(2);
}

pub fn aotTrapIntDivZero(vmctx: *VmCtx) callconv(.c) noreturn {
    _ = vmctx;
    noteTrapReason(.integer_divide_by_zero);
    const loc = decodeTrapReturnAddress(@returnAddress());
    if (isTrapCatching()) trapLongjmp();
    printTrapWithPc("integer divide by zero", loc);
    std.process.exit(2);
}

pub fn aotTrapIntOverflow(vmctx: *VmCtx) callconv(.c) noreturn {
    _ = vmctx;
    noteTrapReason(.integer_overflow);
    const loc = decodeTrapReturnAddress(@returnAddress());
    if (isTrapCatching()) trapLongjmp();
    printTrapWithPc("integer overflow", loc);
    std.process.exit(2);
}

pub fn aotTrapInvalidConversion(vmctx: *VmCtx) callconv(.c) noreturn {
    _ = vmctx;
    noteTrapReason(.invalid_conversion_to_integer);
    const loc = decodeTrapReturnAddress(@returnAddress());
    if (isTrapCatching()) trapLongjmp();
    printTrapWithPc("invalid conversion to integer", loc);
    std.process.exit(2);
}

/// Ends the call of a function import that was not linked. A tail call leaves the
/// return address of an outer frame, so no code location is looked up.
fn trapUnresolvedImport(import: *const aot_loader.AotImportDesc) callconv(.c) noreturn {
    std.log.warn("call of import '{f}.{f}' failed: nothing was linked to it", .{
        guestText(import.module_name),
        guestText(import.field_name),
    });
    enterImportCall();
    trapFromImport(.unresolved_import);
}

pub fn aotTrapUnaligned(vmctx: *VmCtx) callconv(.c) noreturn {
    _ = vmctx;
    noteTrapReason(.unaligned_atomic);
    const loc = decodeTrapReturnAddress(@returnAddress());
    if (isTrapCatching()) trapLongjmp();
    printTrapWithPc("unaligned atomic access", loc);
    std.process.exit(2);
}

fn aotTrapOOBFromHost(vmctx: *VmCtx) noreturn {
    noteTrapReason(.out_of_bounds_memory);
    if (isTrapCatching()) trapLongjmp();
    std.debug.print(
        "wasm trap: out of bounds memory access (mem_size=0x{x})\n",
        .{vmctx.memory_size},
    );
    aotTrapOobDumpMem(vmctx);
    std.process.exit(2);
}

fn aotTrapUnalignedFromHost(vmctx: *VmCtx) noreturn {
    _ = vmctx;
    noteTrapReason(.unaligned_atomic);
    if (isTrapCatching()) trapLongjmp();
    std.debug.print("wasm trap: unaligned atomic access\n", .{});
    std.process.exit(2);
}

/// Only threads that share a memory can wait for each other.
fn aotTrapNotSharedFromHost() noreturn {
    noteTrapReason(.expected_shared_memory);
    if (isTrapCatching()) trapLongjmp();
    std.debug.print("wasm trap: expected shared memory\n", .{});
    std.process.exit(2);
}

/// Unwind a trap raised by a native host adapter. Unlike generated-code trap
/// helpers, this deliberately skips return-address decoding because the
/// caller lives in host code rather than the AOT text mapping.
pub fn aotTrapHost(vmctx: *VmCtx, fallback_exit_code: u8) noreturn {
    _ = vmctx;
    if (isTrapCatching()) trapLongjmp();
    std.process.exit(fallback_exit_code);
}

/// On a target where a trap ends the process, the guest's exit must do it too,
/// before the failed import counts as a trap.
pub fn exitUnlessTrapsUnwind(code: u8) void {
    if (currentActiveInstance() != null and !isTrapCatching()) std.process.exit(code);
}

/// Host helper invoked from AOT-compiled `throw` when control flow
/// cannot find a matching catch handler inside the current function
/// (the only case lowered by commit 3 of #672). Reads the payload
/// AOT codegen stored in `vmctx.exception_params` (count =
/// `vmctx.exception_param_count`) and surfaces an uncaught-exception
/// trap. Cross-function unwind + in-function catch dispatch are
/// scheduled for later commits in PR #674; once they land, this helper
/// becomes the leaf fallback only.
pub fn aotThrowUncaught(vmctx: *VmCtx, tag_inst: *types.TagInstance) callconv(.c) noreturn {
    noteTrapReason(.uncaught_exception);
    if (isTrapCatching()) trapLongjmp();
    std.debug.print(
        "wasm trap: uncaught exception (tag=0x{x}, payload_words={d})\n",
        .{ @intFromPtr(tag_inst), vmctx.exception_param_count },
    );
    std.process.exit(2);
}

// ── Futex helpers for atomic.wait / atomic.notify ────────────────────

fn currentThreadContext(
    vmctx: *VmCtx,
) ?*execution_context.ThreadExecutionContext {
    if (execution_context.current()) |context| return context;
    if (vmctx.thread_context == 0) return null;
    return @ptrFromInt(vmctx.thread_context);
}

/// True once the calling thread's group claimed a terminal outcome.
///
/// AOT-compiled code has no interpreter-style poll, so every interruptible
/// host blocking point consults this before and after it parks.
pub fn threadGroupTerminating(vmctx: *VmCtx) bool {
    if (comptime !config.lib_wasi_threads) return false;
    const thread_context_ptr = currentThreadContext(vmctx) orelse return false;
    const manager = thread_context_ptr.threadGroup(thread_manager.ThreadManager) orelse
        return false;
    return manager.isTerminatingForContext(thread_context_ptr);
}

fn threadCancellation(
    vmctx: *VmCtx,
) ?parking_lot.CancellationEpoch.Ticket {
    if (comptime !config.lib_wasi_threads) return null;
    const thread_context_ptr = currentThreadContext(vmctx) orelse return null;
    const manager = thread_context_ptr.threadGroup(thread_manager.ThreadManager) orelse
        return null;
    return manager.cancellationForContext(thread_context_ptr);
}

/// Unwind this AOT thread because the group is terminating. Mirrors the
/// interpreter's `error.ThreadCancelled`: the thread stops running guest
/// code so bounded teardown can reclaim it. Never returns.
pub fn terminateAotThread(vmctx: *VmCtx) noreturn {
    var fallback: u8 = 1;
    if (comptime config.lib_wasi_threads) {
        if (currentThreadContext(vmctx)) |thread_context_ptr| {
            if (thread_context_ptr.backendContext(AotCallState)) |call_state|
                call_state.cancel_unwind.store(true, .release);
            if (thread_context_ptr.threadGroup(thread_manager.ThreadManager)) |manager| {
                if (manager.terminalOutcome()) |result| {
                    if (result.kind == .exit) fallback = @intCast(result.code & 0xff);
                }
            }
        }
    }
    aotTrapHost(vmctx, fallback);
}

/// Host helper for `memory.atomic.wait32`.
/// Blocks the calling thread if `mem[addr] == expected`.
/// Returns: 0 = woken by notify, 1 = not-equal, 2 = timed-out.
fn checkSandboxCancel(vmctx: *VmCtx) void {
    if (vmctx.instance_ptr != 0) {
        const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
        if (inst.cancel_requested.load(.acquire)) aotCancelPoint(vmctx);
    }
}

pub fn aotAtomicWait32(vmctx: *VmCtx, addr: u64, expected: u32, timeout_lo: u32, timeout_hi: u32) callconv(.c) i32 {
    return aotAtomicWait32Indexed(vmctx, 0, addr, expected, timeout_lo, timeout_hi);
}

pub fn aotAtomicWait32Indexed(vmctx: *VmCtx, memory_idx: u32, addr: u64, expected: u32, timeout_lo: u32, timeout_hi: u32) callconv(.c) i32 {
    const timeout_ns: i64 = @bitCast(@as(u64, timeout_hi) << 32 | @as(u64, timeout_lo));
    checkSandboxCancel(vmctx);
    if (threadGroupTerminating(vmctx)) terminateAotThread(vmctx);
    const mem = aotWaitMemory(vmctx, memory_idx, addr, 4);
    const result = mem.wait32Cancellable(
        @intCast(addr),
        expected,
        timeout_ns,
        threadCancellation(vmctx),
    ) catch |err| switch (err) {
        error.NotShared => aotTrapNotSharedFromHost(),
        error.OutOfBounds => aotTrapOOBFromHost(vmctx),
        error.Unaligned => aotTrapUnalignedFromHost(vmctx),
        error.InvalidAddress,
        error.InvalidArgument,
        error.Unsupported,
        error.SystemFailure,
        => {
            std.debug.print(
                "wamr-aot-atomic-wait32 outcome=backend-error detail={s} timeout_ns={d}\n",
                .{ @errorName(err), timeout_ns },
            );
            return 2;
        },
    };
    return switch (result) {
        .notified, .not_equal => @intCast(@backingInt(result)),
        .timed_out => timed_out: {
            if (timeout_ns < 0) {
                std.debug.print(
                    "wamr-aot-atomic-wait32 outcome=unexpected-timeout timeout_ns={d}\n",
                    .{timeout_ns},
                );
            }
            break :timed_out @intCast(@backingInt(result));
        },
        .cancelled, .closed => |outcome| {
            checkSandboxCancel(vmctx);
            if (threadGroupTerminating(vmctx)) terminateAotThread(vmctx);
            std.debug.print(
                "wamr-aot-atomic-wait32 outcome={s} terminating=false timeout_ns={d}\n",
                .{ @tagName(outcome), timeout_ns },
            );
            return 2;
        },
    };
}

/// Host helper for `memory.atomic.wait64`.
pub fn aotAtomicWait64(vmctx: *VmCtx, addr: u64, exp_lo: u32, exp_hi: u32, timeout_lo: u32, timeout_hi: u32) callconv(.c) i32 {
    return aotAtomicWait64Indexed(vmctx, 0, addr, exp_lo, exp_hi, timeout_lo, timeout_hi);
}

pub fn aotAtomicWait64Indexed(vmctx: *VmCtx, memory_idx: u32, addr: u64, exp_lo: u32, exp_hi: u32, timeout_lo: u32, timeout_hi: u32) callconv(.c) i32 {
    const expected: u64 = @as(u64, exp_hi) << 32 | @as(u64, exp_lo);
    const timeout_ns: i64 = @bitCast(@as(u64, timeout_hi) << 32 | @as(u64, timeout_lo));
    checkSandboxCancel(vmctx);
    if (threadGroupTerminating(vmctx)) terminateAotThread(vmctx);
    const mem = aotWaitMemory(vmctx, memory_idx, addr, 8);
    const result = mem.wait64Cancellable(
        @intCast(addr),
        expected,
        timeout_ns,
        threadCancellation(vmctx),
    ) catch |err| switch (err) {
        error.NotShared => aotTrapNotSharedFromHost(),
        error.OutOfBounds => aotTrapOOBFromHost(vmctx),
        error.Unaligned => aotTrapUnalignedFromHost(vmctx),
        error.InvalidAddress,
        error.InvalidArgument,
        error.Unsupported,
        error.SystemFailure,
        => {
            std.debug.print(
                "wamr-aot-atomic-wait64 outcome=backend-error detail={s} timeout_ns={d}\n",
                .{ @errorName(err), timeout_ns },
            );
            return 2;
        },
    };
    return switch (result) {
        .notified, .not_equal => @intCast(@backingInt(result)),
        .timed_out => timed_out: {
            if (timeout_ns < 0) {
                std.debug.print(
                    "wamr-aot-atomic-wait64 outcome=unexpected-timeout timeout_ns={d}\n",
                    .{timeout_ns},
                );
            }
            break :timed_out @intCast(@backingInt(result));
        },
        .cancelled, .closed => |outcome| {
            checkSandboxCancel(vmctx);
            if (threadGroupTerminating(vmctx)) terminateAotThread(vmctx);
            std.debug.print(
                "wamr-aot-atomic-wait64 outcome={s} terminating=false timeout_ns={d}\n",
                .{ @tagName(outcome), timeout_ns },
            );
            return 2;
        },
    };
}

/// Host helper for `memory.atomic.notify`.
/// Wakes up to `count` threads waiting on `mem[addr]`.
/// Returns the number of threads actually woken.
pub fn aotAtomicNotify(vmctx: *VmCtx, addr: u64, count: u32) callconv(.c) i32 {
    return aotAtomicNotifyIndexed(vmctx, 0, addr, count);
}

pub fn aotAtomicNotifyIndexed(vmctx: *VmCtx, memory_idx: u32, addr: u64, count: u32) callconv(.c) i32 {
    const mem = aotWaitMemory(vmctx, memory_idx, addr, 4);
    return @intCast(mem.notify(@intCast(addr), count) catch |err| switch (err) {
        error.NotShared => return 0,
        error.OutOfBounds => aotTrapOOBFromHost(vmctx),
        error.Unaligned => aotTrapUnalignedFromHost(vmctx),
        error.InvalidAddress,
        error.InvalidArgument,
        error.Unsupported,
        error.SystemFailure,
        => return 0,
    });
}

fn aotWaitMemory(vmctx: *VmCtx, memory_idx: u32, addr: u64, width: u32) *types.MemoryInstance {
    std.debug.assert(std.math.isPowerOfTwo(width));
    if (addr & (width - 1) != 0) aotTrapUnalignedFromHost(vmctx);
    if (vmctx.instance_ptr == 0) aotTrapOOBFromHost(vmctx);
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    if (memory_idx >= inst.memories.len) aotTrapOOBFromHost(vmctx);
    const mem = inst.memories[memory_idx];
    if (addr + width > mem.byteLen()) aotTrapOOBFromHost(vmctx);
    return mem;
}

/// AOT table.grow: returns the old size or -1 on failure.
pub fn tableGrowHelper(vmctx: *VmCtx, init_val: i64, delta: i32, table_idx: u32) callconv(.c) i32 {
    if (vmctx.instance_ptr == 0) return -1;
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    if (delta < 0) return -1;
    const delta_u: u32 = @intCast(delta);
    const fill_ptr: usize = @as(usize, @bitCast(@as(i64, init_val)));
    if (table_idx >= inst.tables.len) return -1;

    const shared = inst.tables[table_idx];
    const fill_ref = if (delta_u == 0) null else table_refs.resolve(inst, shared, fill_ptr) orelse return -1;
    shared.lock();
    defer shared.unlock();

    const old_size = shared.native_backing.len;
    if (shared.reference_backing.len != old_size or
        shared.type_backing.len != old_size or
        shared.elements.len != old_size)
        return -1;
    const result: i32 = @bitCast(std.math.cast(u32, old_size) orelse return -1);
    if (delta_u == 0) return result;
    const ref = fill_ref.?;
    const new_size_u64 = @as(u64, old_size) + @as(u64, delta_u);
    const max_cap = shared.effectiveMaxElements();
    if (new_size_u64 > max_cap or new_size_u64 > std.math.maxInt(usize))
        return -1;
    const new_size: usize = @intCast(new_size_u64);

    if (shared.hasThreadStableAotBacking()) {
        // Commit stable native backing first. If the interpreter-only slice
        // cannot grow, reslice the already-committed reservation back to its
        // old logical length; no address or allocation needs to be undone.
        shared.resizeAotBacking(inst.allocator, new_size) catch return -1;
        const new_elements = inst.allocator.realloc(shared.elements, new_size) catch {
            shared.resizeAotBacking(inst.allocator, old_size) catch unreachable;
            return -1;
        };
        shared.elements = new_elements;
    } else {
        // Without shared threads, preserve failure atomicity by preparing a
        // replacement interpreter slice before moving the native caches.
        const new_elements = inst.allocator.alloc(types.TableElement, new_size) catch
            return -1;
        @memcpy(new_elements[0..old_size], shared.elements[0..old_size]);
        shared.resizeAotBacking(inst.allocator, new_size) catch {
            inst.allocator.free(new_elements);
            return -1;
        };
        const old_elements = shared.elements;
        shared.elements = new_elements;
        if (old_elements.len > 0) inst.allocator.free(old_elements);
    }
    for (shared.elements[old_size..]) |*element| element.* = ref.element;
    @memset(shared.native_backing[old_size..], ref.call_address);
    @memset(shared.reference_backing[old_size..], ref.reference_address);
    @memset(shared.type_backing[old_size..], ref.signature);

    shared.table_type.limits.min = @intCast(new_size);

    // Publish the initialized length only after both stable native arrays
    // and the interpreter view are complete. Threaded subscribers use a
    // release store so AArch64 call_indirect's acquire load cannot observe
    // the new length before the initialized tail.
    refreshTableSubscribers(shared);
    return result;
}

/// Host helper invoked from AOT-compiled `table.init` sites.
///
/// Copies `len` function references from element segment `seg_idx` starting
/// at offset `src` into table `table_idx` starting at offset `dst`. Traps
/// (via `trapLongjmp` when armed, otherwise `process.exit(2)`) on:
///   - `seg_idx >= module.elem_segments.len`
///   - segment already dropped AND (`src != 0` or `len != 0`)
///   - `src + len > segment.func_indices.len`
///   - `table_idx >= tables_info.len`
///   - `dst + len > table.len`
///
/// Arguments are packed to fit the 4-register fast path of Win64 and SysV
/// so codegen can avoid stack spills for the typical call site:
///   packed_seg_table = seg_idx | (table_idx << 32)
///   packed_dst_src   = dst     | (src << 32)
pub fn tableInitHelper(
    vmctx: *VmCtx,
    packed_seg_table: u64,
    packed_dst_src: u64,
    len: u32,
) callconv(.c) void {
    if (vmctx.instance_ptr == 0) {
        aotTrapUnreachable(vmctx);
    }
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    const module = inst.module_ref orelse inst.module;

    const seg_idx: u32 = @truncate(packed_seg_table);
    const table_idx: u32 = @truncate(packed_seg_table >> 32);
    const dst: u32 = @truncate(packed_dst_src);
    const src: u32 = @truncate(packed_dst_src >> 32);

    if (seg_idx >= module.elem_segments.len) aotTrapUnreachable(vmctx);
    const dropped = inst.elem_segments_dropped.len > seg_idx and inst.elem_segments_dropped[seg_idx];
    const seg = module.elem_segments[seg_idx];

    // Spec: table.init with a dropped segment traps iff src or len is non-zero.
    const seg_len: u64 = if (dropped) 0 else @as(u64, @intCast(seg.func_indices.len));
    if (@as(u64, src) + @as(u64, len) > seg_len) aotTrapUnreachable(vmctx);

    if (table_idx >= inst.tables_info.len) aotTrapUnreachable(vmctx);
    const ti = &inst.tables_info[table_idx];
    if (@as(u64, dst) + @as(u64, len) > @as(u64, loadTableInfoLen(ti)))
        aotTrapUnreachable(vmctx);

    if (len == 0) return;

    // Copy native function addresses into the table descriptor's backing.
    const backing: [*]usize = @ptrFromInt(@as(usize, @intCast(ti.ptr)));
    const shared_opt: ?*types.TableInstance =
        if (table_idx < inst.tables.len) inst.tables[table_idx] else null;
    const indices = seg.func_indices[src..][0..len];
    // A trap must not leave the table locked or half written.
    if (!function_refs.segmentHasAddresses(inst, shared_opt, indices)) aotTrapUnreachable(vmctx);
    if (shared_opt) |shared| shared.lock();
    for (indices, dst..) |fi, slot| {
        const addresses = function_refs.addresses(inst, shared_opt, fi) orelse {
            if (shared_opt) |shared| shared.unlock();
            aotTrapUnreachable(vmctx);
        };
        backing[slot] = addresses.call;
        const shared = shared_opt orelse continue;
        if (slot < shared.reference_backing.len) shared.reference_backing[slot] = addresses.reference;
        // Mirror canonical sig_id into type_backing so a subsequent
        // call_indirect on this slot sees the correct sig (or 0 for null).
        if (slot < shared.type_backing.len)
            shared.type_backing[slot] = if (fi >= inst.func_sig_ids.len) 0 else inst.func_sig_ids[fi];
        // Mirror into `elements` for importers and the host.
        if (slot < shared.elements.len) shared.elements[slot] = if (fi == std.math.maxInt(u32))
            types.TableElement.nullForType(shared.table_type.elem_type)
        else
            .{ .value = .{ .funcref = fi }, .aot_inst = @ptrCast(inst) };
    }
    if (shared_opt) |shared| shared.unlock();
}

/// Host helper invoked from AOT-compiled `elem.drop` sites. Marks the
/// passive element segment as dropped. Idempotent. Out-of-range indices
/// are treated as a no-op (validation guarantees they don't appear in
/// well-formed modules).
pub fn elemDropHelper(vmctx: *VmCtx, seg_idx: u32) callconv(.c) void {
    if (vmctx.instance_ptr == 0) return;
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    if (seg_idx < inst.elem_segments_dropped.len) {
        inst.elem_segments_dropped[seg_idx] = true;
    }
}

pub fn memoryInitHelper(
    vmctx: *VmCtx,
    packed_seg_memory: u64,
    packed_dst_src: u64,
    len: u32,
) callconv(.c) void {
    if (vmctx.instance_ptr == 0) aotTrapOOBFromHost(vmctx);
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    const module = inst.module_ref orelse inst.module;
    const seg_idx: u32 = @truncate(packed_seg_memory);
    const memory_idx: u32 = @truncate(packed_seg_memory >> 32);
    const dst: u32 = @truncate(packed_dst_src);
    const src: u32 = @truncate(packed_dst_src >> 32);

    if (seg_idx >= module.data_segments.len or memory_idx >= inst.memories.len)
        aotTrapOOBFromHost(vmctx);
    const dropped =
        inst.data_segments_dropped.len > seg_idx and
        inst.data_segments_dropped[seg_idx];
    const seg = module.data_segments[seg_idx];
    const seg_len: u64 = if (dropped) 0 else @intCast(seg.data.len);
    if (@as(u64, src) + len > seg_len) aotTrapOOBFromHost(vmctx);

    const mem = inst.memories[memory_idx];
    if (@as(u64, dst) + len > mem.byteLen()) aotTrapOOBFromHost(vmctx);
    if (len == 0) return;
    const len_usize: usize = len;
    @memcpy(
        mem.data[@as(usize, dst)..][0..len_usize],
        seg.data[@as(usize, src)..][0..len_usize],
    );
}

pub fn dataDropHelper(vmctx: *VmCtx, seg_idx: u32) callconv(.c) void {
    if (vmctx.instance_ptr == 0) return;
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    if (seg_idx < inst.data_segments_dropped.len)
        inst.data_segments_dropped[seg_idx] = true;
}

/// Host helper invoked from AOT-compiled `table.set` sites.
/// Resolve the value before publishing its address, signature and provenance.
pub fn tableSetHelper(vmctx: *VmCtx, table_idx: u32, elem_idx: u32, value: usize) callconv(.c) void {
    if (vmctx.instance_ptr == 0) {
        aotTrapUnreachable(vmctx);
    }
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    if (table_idx >= inst.tables_info.len) aotTrapUnreachable(vmctx);
    const ti = &inst.tables_info[table_idx];
    if (elem_idx >= loadTableInfoLen(ti)) aotTrapUnreachable(vmctx);
    const shared = if (table_idx < inst.tables.len) inst.tables[table_idx] else aotTrapUnreachable(vmctx);
    const resolved = table_refs.resolve(inst, shared, value) orelse aotTrapUnreachable(vmctx);
    shared.lock();
    defer shared.unlock();

    const backing: [*]usize = @ptrFromInt(@as(usize, @intCast(ti.ptr)));
    backing[elem_idx] = resolved.call_address;
    if (elem_idx < shared.reference_backing.len)
        shared.reference_backing[elem_idx] = resolved.reference_address;
    if (ti.type_backing_ptr != 0) {
        const type_backing: [*]u32 = @ptrFromInt(@as(usize, @intCast(ti.type_backing_ptr)));
        type_backing[elem_idx] = resolved.signature;
    }
    if (elem_idx < shared.elements.len) shared.elements[elem_idx] = resolved.element;
}

pub fn tableFillHelper(
    vmctx: *VmCtx,
    packed_offset_table: u64,
    value: usize,
    len: u32,
) callconv(.c) void {
    if (vmctx.instance_ptr == 0) aotTrapUnreachable(vmctx);
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    const offset: u32 = @truncate(packed_offset_table);
    const table_idx: u32 = @truncate(packed_offset_table >> 32);
    if (table_idx >= inst.tables.len) aotTrapUnreachable(vmctx);
    const table = inst.tables[table_idx];
    if (@as(u64, offset) + len > table.elementCount()) aotTrapUnreachable(vmctx);
    const resolved = table_refs.resolve(inst, table, value) orelse
        aotTrapUnreachable(vmctx);
    table.lock();
    defer table.unlock();
    for (offset..offset + len) |i| {
        table.elements[i] = resolved.element;
        table.native_backing[i] = resolved.call_address;
        table.reference_backing[i] = resolved.reference_address;
        table.type_backing[i] = resolved.signature;
    }
}

/// The native machine architecture, resolved at comptime.
const native_arch: enum { x86_64, aarch64, unsupported } = switch (builtin.cpu.arch) {
    .x86_64 => .x86_64,
    .aarch64 => .aarch64,
    else => .unsupported,
};

/// Whether the current target can execute AOT code.
const can_execute_native = native_arch != .unsupported;

/// A single lazily-compiled function's tracked executable mapping, so
/// `AotInstance.destroy()` can `munmap` + unregister it (each lazy
/// function gets its own small mapping, separate from the instance's
/// main `code_base` blob — see the design doc's "Deferred to
/// follow-up" section on batching these).
pub const LazyCompiledFunc = tiering_mod.LazyCompiledFunc;
pub const LazyJitState = tiering_mod.LazyJitStateType(RuntimeError);
pub const TierState = tiering_mod.TierState;
pub const TierSlot = tiering_mod.TierSlot;
pub const TieringState = tiering_mod.TieringState;
pub const TierCompileError = tiering_mod.TierCompileError;
pub const OsrActivation = tiering_mod.osr.Activation;

/// Atomically publish a newly compiled (Tier-0 or Tier-1) local function
/// address into `inst.funcptrs` and any matching table backing entries.
pub fn publishTieredAddr(ctx_opaque: *anyopaque, local_idx: u32, new_addr: usize) void {
    const inst: *AotInstance = @ptrCast(@alignCast(ctx_opaque));
    const func_idx = inst.module.import_function_count + local_idx;
    if (func_idx < inst.funcptrs.len) {
        @atomicStore(usize, &inst.funcptrs[func_idx], new_addr, .release);
    }
    for (inst.tables) |tbl| {
        tbl.lock();
        defer tbl.unlock();
        if (tbl.hasOtherVmCtx(&inst.vmctx) and !tbl.hasThreadStableAotBacking()) continue;
        const n = @min(tbl.native_backing.len, tbl.elements.len);
        for (0..n) |k| {
            const elem = tbl.elements[k];
            if (elem.aot_inst == @as(?*anyopaque, @ptrCast(inst)) and
                elem.value == .funcref and elem.value.funcref == func_idx)
            {
                @atomicStore(usize, &tbl.native_backing[k], new_addr, .release);
                if (tbl.hasThreadStableAotBacking() and k < tbl.reference_backing.len)
                    @atomicStore(usize, &tbl.reference_backing[k], new_addr, .release);
            }
        }
    }
}

pub fn tierTriggerHelper(vmctx: *VmCtx, local_idx: u32) callconv(.c) void {
    if (comptime config.unikraft_jit) return;
    if (vmctx.instance_ptr == 0) return;
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    inst.tiering.enqueueTier1(local_idx);
}

/// Baseline loop headers call this when their countdown expires.
pub fn osrPollHelper(
    vmctx: *VmCtx,
    loop_offset: u32,
    local_idx: u32,
    activation: *OsrActivation,
) callconv(.c) usize {
    if (comptime config.unikraft_jit) return 0;
    const caller = @returnAddress();
    if (vmctx.instance_ptr != 0) {
        const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
        const ts = &inst.tiering;
        // A funcref can reach another instance, whose code then runs with this
        // VmCtx. Its function and loop indices mean nothing here, so never hand
        // such an activation one of this instance's variants.
        if (local_idx < ts.slots.len and local_idx < ts.hot_counters.len) {
            const in_module_code = if (inst.code_base) |base| caller -% @intFromPtr(base) < inst.code_size else false;
            if (in_module_code or ts.ownsLazyBaseline(local_idx, caller)) {
                return tiering_mod.osr.poll(ts, local_idx, loop_offset, activation, @frameAddress());
            }
        }
    }
    activation.countdown = tiering_mod.osr.never;
    return 0;
}

fn resolveDynamicLocalAddr(inst: *AotInstance, func_idx: u32) RuntimeError!?[*]const u8 {
    const import_count = inst.module.import_function_count;
    if (func_idx < import_count) return null;
    const local_idx: usize = @intCast(func_idx - import_count);
    if (comptime !config.unikraft_jit) {
        if (inst.tiering.isActive()) {
            if (try inst.tiering.resolveLocalAddr(local_idx)) |addr| return addr;
        }
    }
    if (comptime config.lazy_jit) {
        if (try inst.lazy_jit.resolveLocalAddr(local_idx)) |addr| {
            if (func_idx < inst.funcptrs.len) @atomicStore(usize, &inst.funcptrs[func_idx], @intFromPtr(addr), .release);
            return addr;
        }
    }
    return null;
}

pub fn lazyCompileHelper(vmctx: *VmCtx, local_idx: u32) callconv(.c) usize {
    if (vmctx.instance_ptr == 0) return 0;
    const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
    if (local_idx >= inst.module.func_count) return 0;
    const func_idx = inst.module.import_function_count + local_idx;
    const addr = (resolveDynamicLocalAddr(inst, func_idx) catch return 0) orelse return 0;
    return @intFromPtr(addr);
}

// ─── Instance ───────────────────────────────────────────────────────────────

pub const AotInstance = struct {
    module: *const aot_loader.AotModule,
    memories: []*types.MemoryInstance,
    /// #862 lazy-JIT design-spike hook (see `LazyJitState`'s doc
    /// comment). `void` (zero size, zero cost) in every build except
    /// `-Dlazy_jit=true`.
    lazy_jit: if (config.lazy_jit) LazyJitState else void = if (config.lazy_jit) .{} else {},
    tiering: if (!config.unikraft_jit) TieringState else void = if (!config.unikraft_jit) .{} else {},
    /// True when the matching `memories[i]` entry was allocated by this
    /// instance. Borrowed imported-memory overrides leave this false, but are
    /// still retain()'d on borrow and release()'d on destroy.
    memories_owned: []bool = &.{},
    tables: []*types.TableInstance,
    /// True when the matching `tables[i]` entry was allocated by this
    /// instance. Borrowed imported-table overrides leave this false, but are
    /// still retain()'d on borrow and release()'d on destroy.
    tables_owned: []bool = &.{},
    globals: []*types.GlobalInstance,
    /// True when the matching `globals[i]` entry was allocated by this
    /// instance. Borrowed imported-global overrides leave this false, but are
    /// still retain()'d on borrow and release()'d on destroy.
    globals_owned: []bool = &.{},
    /// Tag instances (#672). `tags[0..import_tag_count]` are imported (and may
    /// be borrowed from a sibling instance via `imported_tag_overrides`);
    /// `tags[import_tag_count..]` are locally declared and own-allocated
    /// from `module.tag_types`. `tags_owned[i]` distinguishes the two for
    /// cleanup purposes (borrowed entries are NOT freed on destroy).
    tags: []*types.TagInstance = &.{},
    tags_owned: []bool = &.{},
    /// The slot of each wasm-flat global in `globals_storage`.
    global_offsets: []GlobalSlot = &.{},
    /// What `vmctx.globals_ptr` points to. See `globals.zig`.
    globals_storage: []u128 = &.{},
    /// What `globals_storage` is a part of.
    globals_memory: ?*types.GlobalStorage = null,
    /// Whether a mutable global with a reference is imported or exported.
    shares_references: bool = false,
    references_lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    /// Count of active (including cooperatively parked) AOT invocations on this instance.
    active_calls: usize = 0,
    thread_family_root: ?*const AotInstance = null,
    allocator: std.mem.Allocator,
    /// Stable vmctx storage used by AOT calls and MemoryInstance subscriber lists.
    /// Page-aligned (4096 B) so hot-loop VmCtx loads (`[rbx + 8]`, `[rbx + 432]`)
    /// always reside at low 4 KiB page offsets (`0x000..0x1e0`) and never 4K-alias
    /// in the x86-64 Load-Store Queue with top-of-page Wasm shadow-stack frames.
    vmctx: VmCtx align(4096) = .{},
    /// Reason recorded by the most recent catchable trap in this instance.
    /// The public call still returns `error.WasmTrap`; embedders and the CLI
    /// may inspect this for diagnostic parity with the interpreter.
    last_trap_reason: std.atomic.Value(u8) =
        std.atomic.Value(u8).init(@backingInt(TrapReason.unknown)),
    fuel_metered: bool = false,
    sandbox_fuel: ?u32 = null,
    cancel_requested: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Base address of the mapped executable code (null if not yet mapped).
    code_base: ?[*]const u8 = null,
    /// Size of the mapped executable region (for cleanup).
    code_size: usize = 0,
    /// Refcounted immutable text mapping shared by repeated instances and
    /// thread clones. Mutable execution state remains per instance.
    code_mapping: ?*tiering_mod.SharedCodeMapping = null,
    /// Resolved AOT host function pointers (one per import).
    host_functions: []const ?*const anyopaque = &.{},
    /// Stand-ins in `host_functions` for imports that were not linked.
    unresolved_imports: unresolved_imports.Stubs = .{},
    /// Native function pointer table for call_indirect (one per module function).
    func_table: []usize = &.{},
    /// Native function pointer array indexed by module funcidx (imports + locals).
    /// Used by `ref.func` which must yield a function's native address even when
    /// the function was never placed in a wasm table by an element segment.
    funcptrs: []usize = &.{},
    /// Context-safe function references used by ref.func, table.get and globals.
    funcref_ptrs: []usize = &.{},
    owns_funcref_ptrs: bool = false,
    /// Compact owner-context thunks for locally-defined functions.
    context_thunk_pool: ?context_thunks.Pool = null,
    context_thunk_mutex: platform.Mutex = .init,
    /// Per-table native descriptor array (one 16-byte slot per declared table):
    /// `extern struct { ptr: u64, len: u32, _pad: u32 }`.
    /// Slot 0 aliases `func_table`; slots 1+ back additional wasm tables so
    /// multi-table programs can do table.get/set/size/grow per-table without
    /// cross-table corruption.
    tables_info: []TableInfo = &.{},
    /// Per-memory native descriptors. Slot 0 mirrors the legacy VmCtx fields.
    memories_info: []MemoryInfo = &.{},
    /// Backing storage for each per-table `usize` array (excluding table 0,
    /// which shares `func_table`). Entry `i-1` holds the backing slice for
    /// wasm table index `i`.
    extra_tables_storage: [][]usize = &.{},
    /// Per element-segment drop flag. `elem_segments_dropped[i]` is true when
    /// segment `i` has been consumed (either implicitly for active segments
    /// at instantiation, or by a successful `elem.drop`/`table.init` for
    /// passive segments). A dropped segment behaves as length-0 — `table.init`
    /// with `src>0` or `len>0` traps.
    elem_segments_dropped: []bool = &.{},
    /// Per data-segment drop flag. Active segments start dropped; passive
    /// segments become dropped after `data.drop`.
    data_segments_dropped: []bool = &.{},
    /// The underlying module — kept on the instance so host helpers invoked
    /// from AOT code (e.g. `tableInitHelper`) can recover the passive
    /// segment data via `vmctx.instance_ptr`.
    module_ref: ?*const aot_loader.AotModule = null,
    /// Module type_idx → canonical sig_id (interned in the process-global
    /// SigRegistry at instantiate-time). Empty for modules with no types.
    sig_table: []u32 = &.{},
    /// Module funcidx (imports + locals) → canonical sig_id. Derived from
    /// `sig_table` and `module.local_func_type_indices` / import descriptors.
    func_sig_ids: []u32 = &.{},
    /// Sorted-by-ptr map from resolved native funcptr → sig_id. Populated in
    /// `mapCodeExecutable` once `funcptrs` hold real addresses.
    ptr_to_sig: []PtrSigEntry = &.{},
    /// One execution-local context per AOT instance/thread. Only its retained
    /// process-state reference is shared with sibling instances.
    thread_context: execution_context.ThreadExecutionContext = .{},
    /// The native thread that published `vmctx.thread_context`.
    context_publisher: usize = 0,
    /// Serializes cancellation identity changes with targeted flag
    /// publication. Kept outside VmCtx so compiled-code offsets stay stable.
    cancellation_context_mutex: if (config.lib_wasi_threads)
        platform.Mutex
    else
        void = if (config.lib_wasi_threads) .init else {},

    fn lockCancellationContext(self: *AotInstance) void {
        if (comptime !config.lib_wasi_threads) return;
        if (comptime builtin.is_test) {
            if (cancellation_race_test_hook) |hook| {
                if (hook.vmctx == &self.vmctx) {
                    if (self.cancellation_context_mutex.tryLock()) return;
                    hook.transition_blocked.store(true, .release);
                }
            }
        }
        self.cancellation_context_mutex.lock();
    }

    fn unlockCancellationContext(self: *AotInstance) void {
        if (comptime !config.lib_wasi_threads) return;
        self.cancellation_context_mutex.unlock();
    }

    pub fn setFuel(self: *AotInstance, fuel: ?u32) void {
        self.sandbox_fuel = fuel;
    }

    pub fn requestCancel(self: *AotInstance) void {
        self.lockCancellationContext();
        defer self.unlockCancellationContext();
        self.cancel_requested.store(true, .release);
        @atomicStore(u32, &self.vmctx.cancel_flag, 1, .release);
        for (self.memories) |mem| _ = mem.cancelWaiters() catch {};
    }

    pub fn clearCancel(self: *AotInstance) void {
        self.lockCancellationContext();
        defer self.unlockCancellationContext();
        self.cancel_requested.store(false, .release);
        if (!self.fuel_metered or self.sandbox_fuel == null) @atomicStore(u32, &self.vmctx.cancel_flag, 0, .release);
        for (self.memories) |mem| mem.resetWaiterCancel();
    }

    pub fn attachProcessState(
        self: *AotInstance,
        process_state: execution_context.ProcessStateRef,
    ) void {
        self.thread_context.replaceProcessState(process_state);
        refreshVmCtxForInstance(self);
        installDefaultVmCtxExecutionContext(self);
    }

    /// Narrow hook for the future AOT thread-clone path: inherit only the
    /// process reference, leaving task/cancel/trap/TLS metadata fresh.
    pub fn inheritProcessStateFrom(
        self: *AotInstance,
        parent: *const AotInstance,
    ) void {
        self.thread_context.replaceProcessState(parent.thread_context.process_state);
        refreshVmCtxForInstance(self);
        installDefaultVmCtxExecutionContext(self);
    }

    pub fn setThreadManager(
        self: *AotInstance,
        manager: ?*thread_manager.ThreadManager,
    ) void {
        self.thread_context.setThreadGroup(if (manager) |value|
            @ptrCast(value)
        else
            null);
        refreshVmCtxForInstance(self);
        installDefaultVmCtxExecutionContext(self);
    }
};

pub const TableInfo = extern struct {
    ptr: u64 = 0,
    /// Published with release ordering after a successful growth.
    /// Thread-shared AArch64 code uses LDAR (x86_64 loads are
    /// acquire-ordered by TSO) before dereferencing either backing pointer.
    len: u32 = 0,
    _pad: u32 = 0,
    /// Pointer to the parallel `u32` sig_id array (TableInstance.type_backing).
    /// `sig_id[i]` is the canonical sig_id of the function currently in slot
    /// `i`, or 0 for null/uninitialized. AOT `call_indirect` codegen reads
    /// this to compare against the expected sig_id from `VmCtx.sig_table_ptr`.
    /// 0 means "no type_backing set" (empty table); never dereferenced because
    /// bounds check (`len`) rejects all indices first.
    type_backing_ptr: u64 = 0,
    /// Pointer to context-safe references returned by table.get.
    reference_backing_ptr: u64 = 0,
};

inline fn loadTableInfoLen(info: *const TableInfo) u32 {
    return @atomicLoad(u32, &info.len, .acquire);
}

inline fn publishTableInfoLen(info: *TableInfo, len: u32) void {
    @atomicStore(u32, &info.len, len, .release);
}

inline fn publishFuncTableLen(vmctx: *VmCtx, len: u32) void {
    @atomicStore(u32, &vmctx.func_table_len, len, .release);
}

// ─── Errors ─────────────────────────────────────────────────────────────────

pub const RuntimeError = error{
    OutOfMemory,
    CodeMappingFailed,
    FunctionNotFound,
    ExecutionFailed,
    TableAllocationFailed,
    MemoryLimitExceeded,
    TableLimitExceeded,
    DataSegmentOutOfBounds,
    ElemSegmentOutOfBounds,
    InvalidElementFunction,
    InvalidGlobalInitializer,
    WasmTrap,
    ThreadCancelled,
    /// AOT execution is unavailable on this build's target architecture
    /// (currently only x86_64 and aarch64 are supported). The symbol is
    /// still linked so importers of `src/root.zig` build cleanly on
    /// riscv64 / etc., but invoking it at runtime fails fast.
    UnsupportedArchitecture,
    /// The selected AOT mode cannot provide an independent thread instance
    /// (currently lazy-JIT clones).
    WasiThreadsAotNotImplemented,
    /// #857: mapping this instance's code would push total resident
    /// JIT/AOT executable code past `JitCodeCache.budget_bytes`. Only
    /// possible when a nonzero budget is configured (default is
    /// unlimited); see `JitCodeCache` below.
    CodeBudgetExceeded,
    /// What is supplied for an import does not have the type the module declares.
    IncompatibleImport,
};

// ─── Public API ─────────────────────────────────────────────────────────────

/// Instantiate an AOT module, producing a runnable AotInstance.
pub const ResourceLimits = struct {
    max_memory_pages: ?u32 = null,
    max_table_elements: ?u32 = null,
};

pub fn instantiate(module: *const aot_loader.AotModule, allocator: std.mem.Allocator) RuntimeError!*AotInstance {
    return instantiateWithLimits(module, allocator, .{});
}

pub fn instantiateWithLimits(module: *const aot_loader.AotModule, allocator: std.mem.Allocator, limits: ResourceLimits) RuntimeError!*AotInstance {
    return instantiateWithOverridesAndLimits(module, allocator, &.{}, &.{}, &.{}, &.{}, &.{}, limits);
}

/// Instantiate an AOT module, optionally borrowing `TableInstance`s,
/// `MemoryInstance`s, `GlobalInstance`s, and `TagInstance`s for each imported
/// slot. `imported_table_overrides[i]` maps to `module.importedTables()[i]`,
/// `imported_memory_overrides[i]` to `module.importedMemories()[i]`,
/// `imported_global_overrides[i]` to `module.importedGlobals()[i]`,
/// `imported_tag_overrides[i]` to `module.importedTags()[i]`;
/// null leaves that slot locally allocated (with a zero-valued default).
///
/// `imported_function_overrides[i]` maps to the *i-th function import*
/// in `module.imports` declaration order. A non-null entry replaces the
/// host-bridge / spectest resolution (used by #662 Phase C to wire
/// cross-instance core-to-core fn imports + trap-on-call stubs through
/// `host_trampolines`).
pub fn instantiateWithOverrides(
    module: *const aot_loader.AotModule,
    allocator: std.mem.Allocator,
    imported_table_overrides: []const ?*types.TableInstance,
    imported_memory_overrides: []const ?*types.MemoryInstance,
    imported_global_overrides: []const ?*types.GlobalInstance,
    imported_function_overrides: []const ?*const anyopaque,
    imported_tag_overrides: []const ?*types.TagInstance,
) RuntimeError!*AotInstance {
    return instantiateWithOverridesAndLimits(module, allocator, imported_table_overrides, imported_memory_overrides, imported_global_overrides, imported_function_overrides, imported_tag_overrides, .{});
}

pub fn instantiateWithOverridesAndLimits(
    module: *const aot_loader.AotModule,
    allocator: std.mem.Allocator,
    imported_table_overrides: []const ?*types.TableInstance,
    imported_memory_overrides: []const ?*types.MemoryInstance,
    imported_global_overrides: []const ?*types.GlobalInstance,
    imported_function_overrides: []const ?*const anyopaque,
    imported_tag_overrides: []const ?*types.TagInstance,
    limits: ResourceLimits,
) RuntimeError!*AotInstance {
    if (comptime config.lib_wasi_threads and !config.wasi_threads.implementation.aot_thread_spawning) {
        for (module.imports) |imp| {
            if (imp.kind == .function and config.threads_feature.isThreadSpawnImport(imp.module_name, imp.field_name))
                return error.WasiThreadsAotNotImplemented;
        }
    }

    std.debug.assert(imported_table_overrides.len == 0 or imported_table_overrides.len == module.importedTables().len);
    std.debug.assert(imported_memory_overrides.len == 0 or imported_memory_overrides.len == module.importedMemories().len);
    std.debug.assert(imported_global_overrides.len == 0 or imported_global_overrides.len == module.importedGlobals().len);
    std.debug.assert(imported_function_overrides.len == 0 or imported_function_overrides.len == module.import_function_count);
    std.debug.assert(imported_tag_overrides.len == 0 or imported_tag_overrides.len == module.importedTags().len);

    var inst = allocator.create(AotInstance) catch return error.OutOfMemory;
    errdefer allocator.destroy(inst);

    inst.* = .{
        .module = module,
        .memories = &.{},
        .memories_owned = &.{},
        .tables = &.{},
        .tables_owned = &.{},
        .globals = &.{},
        .globals_owned = &.{},
        .tags = &.{},
        .tags_owned = &.{},
        .allocator = allocator,
        .module_ref = module,
        .fuel_metered = module.isFuelMetered(),
    };

    // Per-segment drop flag. Active segments are marked dropped immediately
    // since `mapCodeExecutable` applies them before any code runs — the spec
    // treats their post-instantiation state as "as if elem.drop had already
    // executed", meaning a subsequent table.init with a non-zero src/len must
    // trap.
    if (module.elem_segments.len > 0) {
        const dropped = allocator.alloc(bool, module.elem_segments.len) catch return error.OutOfMemory;
        for (module.elem_segments, 0..) |seg, i| {
            dropped[i] = seg.offset != .passive;
        }
        inst.elem_segments_dropped = dropped;
    }
    errdefer if (inst.elem_segments_dropped.len > 0) allocator.free(inst.elem_segments_dropped);

    if (module.data_segments.len > 0) {
        const dropped = allocator.alloc(bool, module.data_segments.len) catch
            return error.OutOfMemory;
        for (module.data_segments, 0..) |seg, i|
            dropped[i] = seg.offset != .passive;
        inst.data_segments_dropped = dropped;
    }
    errdefer if (inst.data_segments_dropped.len > 0)
        allocator.free(inst.data_segments_dropped);

    const global_layout = try computeGlobalLayout(module, allocator);
    inst.global_offsets = global_layout.slots;
    errdefer if (inst.global_offsets.len > 0) allocator.free(inst.global_offsets);
    const globals_memory = try types.GlobalStorage.create(allocator, global_layout.size);
    errdefer globals_memory.release(allocator);
    inst.globals_memory = globals_memory;
    inst.globals_storage = globals_memory.words;
    const global_alloc = try allocateGlobals(module, imported_global_overrides, inst.global_offsets, globals_memory, allocator);
    inst.globals = global_alloc.globals;
    inst.globals_owned = global_alloc.owned;
    errdefer freeGlobals(inst.globals, inst.globals_owned, allocator);

    const mem_alloc = try allocateMemories(module, allocator, imported_memory_overrides, limits.max_memory_pages);
    inst.memories = mem_alloc.memories;
    inst.memories_owned = mem_alloc.owned;
    errdefer freeMemories(inst.memories, inst.memories_owned, allocator);
    try memories_mod.requireGuardPages(inst.memories);
    if (inst.memories.len > 0) {
        inst.memories_info = allocator.alloc(MemoryInfo, inst.memories.len) catch return error.OutOfMemory;
        @memset(inst.memories_info, .{});
    }
    errdefer if (inst.memories_info.len > 0) allocator.free(inst.memories_info);

    const table_alloc = try allocateTables(module, allocator, imported_table_overrides, limits.max_table_elements);
    inst.tables = table_alloc.tables;
    inst.tables_owned = table_alloc.owned;
    errdefer freeTables(inst.tables, inst.tables_owned, allocator);

    // If no tables but we have element segments, create a default table
    if (inst.tables.len == 0 and module.elem_segments.len > 0) {
        // Compute required table size from element segments
        var max_size: u32 = 0;
        for (module.elem_segments) |seg| {
            if (seg.offset == .passive) continue;
            const start = std.math.cast(u32, seg.offset.resolve(inst.globals) orelse return error.ElemSegmentOutOfBounds) orelse return error.ElemSegmentOutOfBounds;
            const end = std.math.add(u32, start, @intCast(seg.func_indices.len)) catch return error.ElemSegmentOutOfBounds;
            if (end > max_size) max_size = end;
        }
        if (max_size > 0) {
            if (limits.max_table_elements) |cap| {
                if (max_size > cap) return error.TableLimitExceeded;
            }
            const fallback = blk: {
                const tables = allocator.alloc(*types.TableInstance, 1) catch return error.OutOfMemory;
                errdefer allocator.free(tables);
                const owned = allocator.alloc(bool, 1) catch return error.OutOfMemory;
                errdefer allocator.free(owned);
                const elements = allocator.alloc(types.TableElement, max_size) catch return error.OutOfMemory;
                errdefer allocator.free(elements);
                for (elements) |*e| e.* = types.TableElement.nullForType(.funcref);
                const tbl = allocator.create(types.TableInstance) catch return error.OutOfMemory;
                errdefer allocator.destroy(tbl);
                tbl.* = .{
                    .table_type = .{ .elem_type = .funcref, .limits = .{ .min = max_size, .max = max_size } },
                    .elements = elements,
                    .host_max_elements = limits.max_table_elements,
                };
                tables[0] = tbl;
                owned[0] = true;
                break :blk TablesAllocation{ .tables = tables, .owned = owned };
            };
            inst.tables = fallback.tables;
            inst.tables_owned = fallback.owned;
        }
    }

    globals_mod.publish(inst);

    // #672 commit 1: allocate tag instances. Imported entries borrow when
    // an override is supplied (cross-instance tag identity, future #670);
    // otherwise we synthesize a fresh local instance derived from the
    // declared param arity so the instance is self-consistent even when
    // no exporter has been wired yet.
    const tag_alloc = try allocateTags(module, imported_tag_overrides, allocator);
    inst.tags = tag_alloc.tags;
    inst.tags_owned = tag_alloc.owned;
    errdefer freeTags(inst.tags, inst.tags_owned, allocator);

    // Resolve AOT host functions for imports
    const host_functions = try resolveHostFunctionsWithOverrides(module, allocator, imported_function_overrides);
    errdefer allocator.free(host_functions);
    if (comptime can_execute_native)
        inst.unresolved_imports = try .link(module.imports, host_functions, &trapUnresolvedImport, allocator);
    errdefer inst.unresolved_imports.release();
    inst.host_functions = host_functions;

    // Intern each declared module type into the process-global registry and
    // build a module-local sig_table (type_idx → canonical u32 sig_id). Only
    // `.func`-kind entries intern a real signature; struct/array placeholders
    // (serialised as empty params/results in the AOT format) map to 0 which
    // is also the "null sig_id" sentinel — safe because AOT codegen only
    // queries sig_table for `call_indirect` whose operand is a func type.
    if (module.func_types.len > 0) {
        const reg = sig_registry.global();
        const sig_table = allocator.alloc(u32, module.func_types.len) catch return error.OutOfMemory;
        errdefer allocator.free(sig_table);
        for (module.func_types, 0..) |aot_ft, i| {
            if (aot_ft.params.len == 0 and aot_ft.results.len == 0) {
                // Either an empty `() -> ()` func type *or* a non-func
                // placeholder (struct/array). Intern the empty func type —
                // placeholders will share id 1 but are never queried.
            }
            const ft = types.FuncType{ .params = aot_ft.params, .results = aot_ft.results, .digest = aot_ft.digest };
            sig_table[i] = reg.intern(&ft) catch return error.OutOfMemory;
        }
        inst.sig_table = sig_table;
    }

    // Build func_sig_ids indexed by module funcidx (imports + locals). Uses
    // `sig_table` above for the canonical ids. Import entries that are not
    // `.function`-kind (memory/global/table imports) are skipped over in the
    // imports loop — only function imports consume a funcidx slot.
    const total_funcs = std.math.add(u32, module.import_function_count, module.func_count) catch return error.InvalidElementFunction;
    if (total_funcs > 0) {
        const fsi = allocator.alloc(u32, total_funcs) catch return error.OutOfMemory;
        errdefer allocator.free(fsi);
        @memset(fsi, 0);
        var slot: u32 = 0;
        for (module.imports) |imp| {
            if (imp.kind != .function) continue;
            if (slot >= module.import_function_count) break;
            if (imp.func_type_idx < inst.sig_table.len) {
                fsi[slot] = inst.sig_table[imp.func_type_idx];
            }
            slot += 1;
        }
        for (0..module.func_count) |li| {
            const tidx: u32 = if (li < module.local_func_type_indices.len)
                module.local_func_type_indices[li]
            else
                0;
            if (tidx < inst.sig_table.len) {
                fsi[module.import_function_count + li] = inst.sig_table[tidx];
            }
        }
        inst.func_sig_ids = fsi;
    }

    refreshVmCtxForInstance(inst);
    installDefaultVmCtxExecutionContext(inst);
    subscribeVmCtxToMemories(inst) catch return error.OutOfMemory;
    return inst;
}

pub fn cloneForThread(
    parent: *const AotInstance,
    allocator: std.mem.Allocator,
) RuntimeError!*AotInstance {
    if (comptime !config.lib_wasi_threads)
        return error.WasiThreadsAotNotImplemented;
    if (comptime config.lazy_jit) return error.WasiThreadsAotNotImplemented;
    if (parent.sandbox_fuel != null) return error.WasiThreadsAotNotImplemented;
    if (parent.code_base != null and parent.code_mapping == null)
        return error.CodeMappingFailed;

    // A table is moved into its bounded, address-stable reservation only when
    // a native child is actually requested. The parent is paused in the spawn
    // host call here, and any pre-existing subscribers are refreshed before
    // the child can execute. The old heap arrays remain retired until final
    // table release, so a concurrent cross-module caller cannot dereference
    // freed storage during this one-time migration.
    for (parent.tables) |table| {
        if (table_subscribers.hasUnrelated(table, parent)) return error.WasiThreadsAotNotImplemented;
        table.lock();
        const was_stable = table.hasThreadStableAotBacking();
        table.ensureThreadStableAotBacking(parent.allocator) catch {
            table.unlock();
            return error.OutOfMemory;
        };
        makeThreadFamilyReferences(parent, table);
        if (!was_stable) refreshTableSubscribers(table);
        table.unlock();
    }

    const child = allocator.create(AotInstance) catch return error.OutOfMemory;
    errdefer allocator.destroy(child);

    const memories: []*types.MemoryInstance = if (parent.memories.len > 0)
        allocator.alloc(*types.MemoryInstance, parent.memories.len) catch
            return error.OutOfMemory
    else
        &.{};
    var memories_retained: usize = 0;
    errdefer {
        for (memories[0..memories_retained]) |memory| memory.release(allocator);
        if (memories.len > 0) allocator.free(memories);
    }
    for (parent.memories, 0..) |memory, i| {
        memory.retain();
        memories[i] = memory;
        memories_retained += 1;
    }
    const memories_owned: []bool = if (memories.len > 0)
        allocator.alloc(bool, memories.len) catch return error.OutOfMemory
    else
        &.{};
    errdefer if (memories_owned.len > 0) allocator.free(memories_owned);
    @memset(memories_owned, false);

    const tables: []*types.TableInstance = if (parent.tables.len > 0)
        allocator.alloc(*types.TableInstance, parent.tables.len) catch
            return error.OutOfMemory
    else
        &.{};
    var tables_retained: usize = 0;
    errdefer {
        for (tables[0..tables_retained]) |table| table.release(allocator);
        if (tables.len > 0) allocator.free(tables);
    }
    for (parent.tables, 0..) |table, i| {
        table.retain();
        tables[i] = table;
        tables_retained += 1;
    }
    const tables_owned: []bool = if (tables.len > 0)
        allocator.alloc(bool, tables.len) catch return error.OutOfMemory
    else
        &.{};
    errdefer if (tables_owned.len > 0) allocator.free(tables_owned);
    @memset(tables_owned, false);

    const global_offsets = allocator.dupe(GlobalSlot, parent.global_offsets) catch return error.OutOfMemory;
    errdefer if (global_offsets.len > 0) allocator.free(global_offsets);
    const globals_memory = try types.GlobalStorage.create(allocator, parent.globals_storage.len * 16);
    errdefer globals_memory.release(allocator);
    const globals: []*types.GlobalInstance = if (parent.globals.len > 0)
        allocator.alloc(*types.GlobalInstance, parent.globals.len) catch
            return error.OutOfMemory
    else
        &.{};
    var globals_created: usize = 0;
    errdefer {
        for (globals[0..globals_created]) |global| global.release(allocator);
        if (globals.len > 0) allocator.free(globals);
    }
    for (parent.globals, 0..) |global, i| {
        if (types.earlierImport(parent.globals, parent.module.importedGlobals().len, i)) |first| {
            globals[first].retain();
            globals[i] = globals[first];
            globals_created += 1;
            continue;
        }
        const clone = try globals_mod.create(global_offsets[i], globals_memory, allocator);
        clone.* = .{
            .global_type = global.global_type,
            .value = global.value,
            .owned = global.owned,
            .source_module = global.source_module,
            .source_aot = global.source_aot,
            .storage = if (global_offsets[i].kind == .exported) globals_memory else null,
        };
        globals[i] = clone;
        globals_created += 1;
    }
    const globals_owned: []bool = if (globals.len > 0)
        allocator.alloc(bool, globals.len) catch return error.OutOfMemory
    else
        &.{};
    errdefer if (globals_owned.len > 0) allocator.free(globals_owned);
    @memset(globals_owned, true);

    const tags: []*types.TagInstance = if (parent.tags.len > 0)
        allocator.alloc(*types.TagInstance, parent.tags.len) catch
            return error.OutOfMemory
    else
        &.{};
    errdefer if (tags.len > 0) allocator.free(tags);
    if (tags.len > 0) @memcpy(tags, parent.tags);
    const tags_owned: []bool = if (tags.len > 0)
        allocator.alloc(bool, tags.len) catch return error.OutOfMemory
    else
        &.{};
    errdefer if (tags_owned.len > 0) allocator.free(tags_owned);
    @memset(tags_owned, false);

    const host_functions: []const ?*const anyopaque = if (parent.host_functions.len > 0)
        allocator.dupe(?*const anyopaque, parent.host_functions) catch
            return error.OutOfMemory
    else
        &.{};
    errdefer if (host_functions.len > 0) allocator.free(host_functions);
    const stubs = parent.unresolved_imports.retain();
    errdefer stubs.release();
    const funcptrs: []usize = if (parent.funcptrs.len > 0)
        allocator.dupe(usize, parent.funcptrs) catch return error.OutOfMemory
    else
        &.{};
    errdefer if (funcptrs.len > 0) allocator.free(funcptrs);
    const elem_segments_dropped: []bool = if (parent.elem_segments_dropped.len > 0)
        allocator.dupe(bool, parent.elem_segments_dropped) catch
            return error.OutOfMemory
    else
        &.{};
    errdefer if (elem_segments_dropped.len > 0)
        allocator.free(elem_segments_dropped);
    const data_segments_dropped: []bool = if (parent.data_segments_dropped.len > 0)
        allocator.dupe(bool, parent.data_segments_dropped) catch
            return error.OutOfMemory
    else
        &.{};
    errdefer if (data_segments_dropped.len > 0)
        allocator.free(data_segments_dropped);
    const sig_table: []u32 = if (parent.sig_table.len > 0)
        allocator.dupe(u32, parent.sig_table) catch return error.OutOfMemory
    else
        &.{};
    errdefer if (sig_table.len > 0) allocator.free(sig_table);
    const func_sig_ids: []u32 = if (parent.func_sig_ids.len > 0)
        allocator.dupe(u32, parent.func_sig_ids) catch return error.OutOfMemory
    else
        &.{};
    errdefer if (func_sig_ids.len > 0) allocator.free(func_sig_ids);
    const ptr_to_sig: []PtrSigEntry = &.{};
    const memories_info: []MemoryInfo = if (parent.memories_info.len > 0)
        allocator.alloc(MemoryInfo, parent.memories_info.len) catch
            return error.OutOfMemory
    else
        &.{};
    errdefer if (memories_info.len > 0) allocator.free(memories_info);
    @memset(memories_info, .{});
    const tables_info: []TableInfo = if (parent.tables_info.len > 0)
        allocator.alloc(TableInfo, parent.tables_info.len) catch
            return error.OutOfMemory
    else
        &.{};
    errdefer if (tables_info.len > 0) allocator.free(tables_info);
    @memset(tables_info, .{});
    const extra_tables_storage: [][]usize = if (parent.extra_tables_storage.len > 0)
        allocator.alloc([]usize, parent.extra_tables_storage.len) catch
            return error.OutOfMemory
    else
        &.{};
    errdefer if (extra_tables_storage.len > 0)
        allocator.free(extra_tables_storage);
    for (extra_tables_storage) |*storage| storage.* = &.{};

    const code_mapping = parent.code_mapping;
    if (code_mapping) |mapping| mapping.retain();
    errdefer if (code_mapping) |mapping| mapping.release();

    var child_thread_context =
        execution_context.ThreadExecutionContext.init(parent.thread_context.process_state);
    errdefer child_thread_context.deinit();

    child.* = .{
        .module = parent.module,
        .memories = memories,
        .memories_owned = memories_owned,
        .tables = tables,
        .tables_owned = tables_owned,
        .globals = globals,
        .globals_owned = globals_owned,
        .tags = tags,
        .tags_owned = tags_owned,
        .global_offsets = global_offsets,
        .globals_storage = globals_memory.words,
        .globals_memory = globals_memory,
        .thread_family_root = parent.thread_family_root orelse parent,
        .allocator = allocator,
        .code_base = parent.code_base,
        .code_size = parent.code_size,
        .code_mapping = code_mapping,
        .host_functions = host_functions,
        .unresolved_imports = stubs,
        .func_table = &.{},
        .funcptrs = funcptrs,
        .funcref_ptrs = &.{},
        .memories_info = memories_info,
        .tables_info = tables_info,
        .extra_tables_storage = extra_tables_storage,
        .elem_segments_dropped = elem_segments_dropped,
        .data_segments_dropped = data_segments_dropped,
        .module_ref = parent.module_ref,
        .sig_table = sig_table,
        .func_sig_ids = func_sig_ids,
        .ptr_to_sig = ptr_to_sig,
        .thread_context = child_thread_context,
        .fuel_metered = parent.fuel_metered,
        .sandbox_fuel = parent.sandbox_fuel,
        .cancel_requested = std.atomic.Value(bool).init(parent.cancel_requested.load(.acquire)),
    };
    child.funcref_ptrs = child.funcptrs;
    errdefer {
        if (child.context_thunk_pool) |*pool| pool.deinit();
        if (child.owns_funcref_ptrs) allocator.free(child.funcref_ptrs);
    }
    if (parent.context_thunk_pool == null) try buildPtrToSig(child);
    errdefer if (child.ptr_to_sig.len > 0) allocator.free(child.ptr_to_sig);
    globals_mod.cloneInto(parent, child);
    if (parent.context_thunk_pool != null) {
        try ensureContextThunks(child);
        // The private slots hold the thunks of the parent.
        globals_mod.publish(child);
    }
    refreshVmCtxForInstance(child);
    installDefaultVmCtxExecutionContext(child);
    subscribeVmCtxToMemories(child) catch return error.OutOfMemory;
    errdefer unsubscribeVmCtxFromMemories(child);
    table_subscribers.subscribe(child, ensureContextThunks) catch return error.OutOfMemory;
    refreshVmCtxTablesForInstance(child);
    return child;
}

/// Destroy an AOT instance, freeing all allocated resources.
pub fn destroy(inst: *AotInstance) void {
    const allocator = inst.allocator;
    if (comptime !config.unikraft_jit) {
        inst.tiering.deinit(allocator);
    }
    if (inst.code_mapping) |mapping| {
        mapping.release();
    } else if (inst.code_base) |base| {
        platform.munmap(@ptrCast(@constCast(base)), inst.code_size);
        JitCodeCache.unregister(inst.code_size);
    }
    if (comptime config.lazy_jit) {
        inst.lazy_jit.free(allocator);
    }
    table_subscribers.unsubscribe(inst);
    unsubscribeVmCtxFromMemories(inst);
    freeMemories(inst.memories, inst.memories_owned, allocator);
    freeTables(inst.tables, inst.tables_owned, allocator);
    freeGlobals(inst.globals, inst.globals_owned, allocator);
    freeTags(inst.tags, inst.tags_owned, allocator);
    if (inst.globals_memory) |memory| memory.release(allocator);
    if (inst.global_offsets.len > 0) allocator.free(inst.global_offsets);
    if (inst.host_functions.len > 0) allocator.free(inst.host_functions);
    inst.unresolved_imports.release();
    // inst.func_table aliases tables[0].native_backing (freed by TableInstance.release).
    if (inst.context_thunk_pool) |*pool| pool.deinit();
    if (inst.owns_funcref_ptrs) allocator.free(inst.funcref_ptrs);
    if (inst.funcptrs.len > 0) allocator.free(inst.funcptrs);
    if (inst.elem_segments_dropped.len > 0) allocator.free(inst.elem_segments_dropped);
    if (inst.data_segments_dropped.len > 0) allocator.free(inst.data_segments_dropped);
    if (inst.sig_table.len > 0) allocator.free(inst.sig_table);
    if (inst.func_sig_ids.len > 0) allocator.free(inst.func_sig_ids);
    if (inst.ptr_to_sig.len > 0) allocator.free(inst.ptr_to_sig);
    if (inst.memories_info.len > 0) allocator.free(inst.memories_info);
    if (inst.tables_info.len > 0) allocator.free(inst.tables_info);
    if (inst.extra_tables_storage.len > 0) allocator.free(inst.extra_tables_storage);
    inst.thread_context.deinit();
    allocator.destroy(inst);
}

pub fn refreshVmCtxMemory(vmctx: *VmCtx, mem: *types.MemoryInstance) void {
    vmctx.memory_base = @intFromPtr(mem.data.ptr);
    vmctx.memory_size = mem.byteLen();
    vmctx.memory_max_size = if (mem.shared_control) |control| control.reserved_bytes else mem.data.len;
    vmctx.memory_pages = mem.pageCount();
    // #719 forensic aid: when the trap-OOB dump env var is set, also log
    // the host base addr for every memory we attach so a gdb hardware
    // watchpoint can be placed on `mem_base + wasm_offset` cheaply.
    if (g_trap_oob_dump_env != null) {
        std.debug.print(
            "[mem-base] host_base=0x{x} wasm_size=0x{x} max=0x{x}\n",
            .{ vmctx.memory_base, vmctx.memory_size, vmctx.memory_max_size },
        );
    }
    // Keep the WAMR_WATCH_ADDR poller pointed at the current mapping;
    // memory.grow can move us via mremap so this must run every refresh.
    watchAddrNoteMemory(vmctx.memory_base, vmctx.memory_size);
}

fn refreshVmCtxForInstance(inst: *AotInstance) void {
    const vmctx = &inst.vmctx;
    if (inst.memories.len > 0) {
        refreshVmCtxMemory(vmctx, inst.memories[0]);
    } else {
        vmctx.memory_base = 0;
        vmctx.memory_size = 0;
        vmctx.memory_max_size = 0;
        vmctx.memory_pages = 0;
    }
    memories_mod.refreshInfos(inst);

    vmctx.globals_ptr = @intFromPtr(inst.globals_storage.ptr);
    vmctx.globals_count = @intCast(inst.globals.len);
    if (inst.host_functions.len > 0) {
        vmctx.host_functions_ptr = @intFromPtr(inst.host_functions.ptr);
        vmctx.host_functions_count = @intCast(inst.host_functions.len);
    } else {
        vmctx.host_functions_ptr = 0;
        vmctx.host_functions_count = 0;
    }
    if (inst.func_table.len > 0) {
        vmctx.func_table_ptr = @intFromPtr(inst.func_table.ptr);
        publishFuncTableLen(vmctx, @intCast(inst.func_table.len));
    } else {
        vmctx.func_table_ptr = 0;
        publishFuncTableLen(vmctx, 0);
    }
    vmctx.funcptrs_ptr = if (inst.funcptrs.len > 0) @intFromPtr(inst.funcptrs.ptr) else 0;
    vmctx.funcref_ptrs_ptr = if (inst.funcref_ptrs.len > 0) @intFromPtr(inst.funcref_ptrs.ptr) else 0;
    vmctx.instance_ptr = @intFromPtr(inst);
    vmctx.mem_grow_fn = @intFromPtr(&memGrowHelper);
    vmctx.mem_fill_fn = @intFromPtr(&memFillHelper);
    vmctx.mem_copy_fn = @intFromPtr(&memCopyHelper);
    vmctx.mem_grow_indexed_fn = @intFromPtr(&memGrowIndexedHelper);
    vmctx.mem_fill_indexed_fn = @intFromPtr(&memFillIndexedHelper);
    vmctx.mem_copy_indexed_fn = @intFromPtr(&memCopyIndexedHelper);
    vmctx.futex_notify_indexed_fn = @intFromPtr(&aotAtomicNotifyIndexed);
    vmctx.futex_wait32_indexed_fn = @intFromPtr(&aotAtomicWait32Indexed);
    vmctx.futex_wait64_indexed_fn = @intFromPtr(&aotAtomicWait64Indexed);
    vmctx.trap_oob_fn = @intFromPtr(&aotTrapOOB);
    vmctx.trap_unreachable_fn = @intFromPtr(&aotTrapUnreachable);
    vmctx.trap_idivz_fn = @intFromPtr(&aotTrapIntDivZero);
    vmctx.trap_iovf_fn = @intFromPtr(&aotTrapIntOverflow);
    vmctx.trap_ivc_fn = @intFromPtr(&aotTrapInvalidConversion);
    vmctx.trap_unaligned_fn = @intFromPtr(&aotTrapUnaligned);
    vmctx.aot_throw_uncaught_fn = @intFromPtr(&aotThrowUncaught);
    if (inst.tags.len > 0) {
        vmctx.tags_ptr = @intFromPtr(inst.tags.ptr);
        vmctx.tags_count = @intCast(inst.tags.len);
    } else {
        vmctx.tags_ptr = 0;
        vmctx.tags_count = 0;
    }
    vmctx.table_grow_fn = @intFromPtr(&tableGrowHelper);
    vmctx.tables_info_ptr = if (inst.tables_info.len > 0) @intFromPtr(inst.tables_info.ptr) else 0;
    vmctx.func_table_type_backing_ptr = if (inst.tables_info.len > 0)
        inst.tables_info[0].type_backing_ptr
    else if (inst.tables.len > 0 and inst.tables[0].type_backing.len > 0)
        @intFromPtr(inst.tables[0].type_backing.ptr)
    else
        0;
    vmctx.table_init_fn = @intFromPtr(&tableInitHelper);
    vmctx.elem_drop_fn = @intFromPtr(&elemDropHelper);
    vmctx.table_set_fn = @intFromPtr(&tableSetHelper);
    vmctx.table_fill_fn = @intFromPtr(&tableFillHelper);
    vmctx.futex_wait32_fn = @intFromPtr(&aotAtomicWait32);
    vmctx.futex_wait64_fn = @intFromPtr(&aotAtomicWait64);
    vmctx.futex_notify_fn = @intFromPtr(&aotAtomicNotify);
    vmctx.sig_table_ptr = if (inst.sig_table.len > 0) @intFromPtr(inst.sig_table.ptr) else 0;
    vmctx.func_sig_ids_ptr = if (inst.func_sig_ids.len > 0) @intFromPtr(inst.func_sig_ids.ptr) else 0;
    if (inst.ptr_to_sig.len > 0) {
        vmctx.ptr_to_sig_ptr = @intFromPtr(inst.ptr_to_sig.ptr);
        vmctx.ptr_to_sig_len = @intCast(inst.ptr_to_sig.len);
    } else {
        vmctx.ptr_to_sig_ptr = 0;
        vmctx.ptr_to_sig_len = 0;
    }
    vmctx.lazy_compile_fn = if (comptime !config.unikraft_jit)
        (if (config.lazy_jit or inst.tiering.isActive()) @intFromPtr(&lazyCompileHelper) else 0)
    else
        0;
    if (comptime !config.unikraft_jit) {
        if (inst.tiering.hot_counters.len > 0) {
            vmctx.tier_counters_ptr = @intFromPtr(inst.tiering.hot_counters.ptr);
            vmctx.tier_trigger_fn = @intFromPtr(&tierTriggerHelper);
            vmctx.tier_counters_len = @intCast(inst.tiering.hot_counters.len);
            vmctx.osr_countdown = inst.tiering.tier1_threshold;
            vmctx.osr_poll_fn = @intFromPtr(&osrPollHelper);
        } else {
            vmctx.tier_counters_ptr = 0;
            vmctx.tier_trigger_fn = 0;
            vmctx.tier_counters_len = 0;
            vmctx.osr_countdown = tiering_mod.osr.never;
            vmctx.osr_poll_fn = 0;
        }
    }
    vmctx.cancel_point_fn = @intFromPtr(&aotCancelPoint);
    vmctx.memory_init_fn = @intFromPtr(&memoryInitHelper);
    vmctx.data_drop_fn = @intFromPtr(&dataDropHelper);
}

fn installDefaultVmCtxExecutionContext(inst: *AotInstance) void {
    inst.lockCancellationContext();
    defer inst.unlockCancellationContext();
    publishDefaultContextLocked(inst);
}

fn publishDefaultContextLocked(inst: *AotInstance) void {
    const context_ptr = @intFromPtr(&inst.thread_context);
    const wasi_ctx = if (inst.thread_context.process_state) |state|
        @intFromPtr(state.ptr)
    else
        0;
    publishCancellationContextLocked(
        inst,
        &inst.vmctx,
        context_ptr,
        wasi_ctx,
        inst.thread_context.cancellationGroupToken(),
    );
}

/// Host helper invoked by an AOT entry/loop cancel poll. Never returns:
/// the thread unwinds through the trap path exactly like the interpreter's
/// cross-thread interrupt does.
pub fn aotCancelPoint(vmctx: *VmCtx) callconv(.c) noreturn {
    if (vmctx.instance_ptr != 0) {
        const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
        if (inst.cancel_requested.load(.acquire)) {
            noteTrapReason(.timed_out);
            aotTrapHost(vmctx, 1);
        }
        if (inst.fuel_metered and inst.sandbox_fuel != null) {
            inst.sandbox_fuel = 0;
            noteTrapReason(.fuel_exhausted);
            aotTrapHost(vmctx, 1);
        }
    }
    terminateAotThread(vmctx);
}

/// Publish the group cancel word into every VmCtx subscribed to the group's
/// shared memory. Registered on the `ThreadManager` by `prepareWasiThreads`,
/// so `ThreadManager.interrupt` reaches AOT children that are executing guest
/// code without calling any host function.
fn broadcastCancelToSharedMemory(
    raw: *anyopaque,
    target_token: u32,
) void {
    if (comptime !config.lib_wasi_threads) return;
    const mem: *types.MemoryInstance = @ptrCast(@alignCast(raw));
    mem.subscriber_mutex.lock();
    defer mem.subscriber_mutex.unlock();
    for (mem.vmctx_subscribers.items) |subscriber_opaque| {
        const subscriber: *VmCtx = @ptrCast(@alignCast(subscriber_opaque));
        if (subscriber.instance_ptr == 0) continue;
        const inst: *AotInstance = @ptrFromInt(subscriber.instance_ptr);
        inst.lockCancellationContext();
        defer inst.unlockCancellationContext();
        if (target_token != 0 and
            @atomicLoad(u32, &subscriber.cancel_group_token, .acquire) != target_token)
            continue;
        if (comptime builtin.is_test) {
            if (cancellation_race_test_hook) |hook| {
                if (hook.vmctx == subscriber) {
                    hook.broadcast_observed.store(true, .release);
                    while (!hook.resume_broadcast.load(.acquire))
                        std.atomic.spinLoopHint();
                }
            }
        }
        @atomicStore(u32, &subscriber.cancel_flag, 1, .release);
    }
}

test "AOT thread task cancellation targets only matching VmCtx subscribers" {
    if (!config.lib_wasi_threads or @import("builtin").single_threaded)
        return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const mem = try types.MemoryInstance.createShared(.{
        .limits = .{ .min = 1, .max = 4 },
        .is_shared = true,
    }, allocator);
    defer mem.release(allocator);

    var terminal = termination.State{};
    var manager = thread_manager.ThreadManager.init(allocator);
    defer manager.deinit();
    try manager.bindTermination(&terminal);
    try manager.prepareSharedMemory(mem, null);
    manager.bindCancelBroadcast(.{
        .ctx = @ptrCast(mem),
        .broadcast = broadcastCancelToSharedMemory,
    });

    var first_context = execution_context.ThreadExecutionContext{};
    first_context.setThreadGroup(@ptrCast(&manager));
    const first_source = try task_cancellation.Source.create(allocator);
    defer first_source.release();
    var first_scope = try manager.bindTaskGroup(
        &first_context,
        first_source,
    );
    defer first_scope.deinit();
    var second_context = execution_context.ThreadExecutionContext{};
    second_context.setThreadGroup(@ptrCast(&manager));
    const second_source = try task_cancellation.Source.create(allocator);
    defer second_source.release();
    var second_scope = try manager.bindTaskGroup(
        &second_context,
        second_source,
    );
    defer second_scope.deinit();

    var first_inst = AotInstance{
        .module = &aot_loader.AotModule{},
        .memories = &.{},
        .tables = &.{},
        .globals = &.{},
        .allocator = allocator,
    };
    const first_vmctx = &first_inst.vmctx;
    first_vmctx.instance_ptr = @intFromPtr(&first_inst);
    first_vmctx.thread_context = @intFromPtr(&first_context);
    @atomicStore(
        u32,
        &first_vmctx.cancel_group_token,
        first_context.cancellationGroupToken(),
        .release,
    );
    var second_inst = AotInstance{
        .module = &aot_loader.AotModule{},
        .memories = &.{},
        .tables = &.{},
        .globals = &.{},
        .allocator = allocator,
    };
    const second_vmctx = &second_inst.vmctx;
    second_vmctx.instance_ptr = @intFromPtr(&second_inst);
    second_vmctx.thread_context = @intFromPtr(&second_context);
    @atomicStore(
        u32,
        &second_vmctx.cancel_group_token,
        second_context.cancellationGroupToken(),
        .release,
    );
    try mem.subscribeVmCtx(@ptrCast(first_vmctx), &memories_mod.refreshSubscribers, allocator);
    defer mem.unsubscribeVmCtx(@ptrCast(first_vmctx));
    try mem.subscribeVmCtx(@ptrCast(second_vmctx), &memories_mod.refreshSubscribers, allocator);
    defer mem.unsubscribeVmCtx(@ptrCast(second_vmctx));

    first_source.cancel();
    try std.testing.expectEqual(
        @as(u32, 1),
        @atomicLoad(u32, &first_vmctx.cancel_flag, .acquire),
    );
    try std.testing.expectEqual(
        @as(u32, 0),
        @atomicLoad(u32, &second_vmctx.cancel_flag, .acquire),
    );
    try std.testing.expect(!manager.isTaskCancelledForContext(&second_context));
    try std.testing.expect(terminal.outcome() == null);
}

test "AOT futex helpers use the calling thread context" {
    if (!config.lib_wasi_threads or @import("builtin").single_threaded)
        return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var terminal = termination.State{};
    var manager = thread_manager.ThreadManager.init(allocator);
    defer manager.deinit();
    try manager.bindTermination(&terminal);

    var first_context = execution_context.ThreadExecutionContext{};
    first_context.setThreadGroup(@ptrCast(&manager));
    const first_source = try task_cancellation.Source.create(allocator);
    defer first_source.release();
    var first_group = try manager.bindTaskGroup(&first_context, first_source);
    defer first_group.deinit();

    var second_context = execution_context.ThreadExecutionContext{};
    second_context.setThreadGroup(@ptrCast(&manager));
    const second_source = try task_cancellation.Source.create(allocator);
    defer second_source.release();
    var second_group = try manager.bindTaskGroup(&second_context, second_source);
    defer second_group.deinit();

    var vmctx = VmCtx{};
    vmctx.thread_context = @intFromPtr(&first_context);
    first_source.cancel();
    try std.testing.expect(threadGroupTerminating(&vmctx));

    var active = second_context.enter();
    defer active.deinit();
    try std.testing.expect(!threadGroupTerminating(&vmctx));
    const ticket = threadCancellation(&vmctx) orelse
        return error.TestExpectedEqual;
    try std.testing.expect(!ticket.isCancelled());
    second_source.cancel();
    try std.testing.expect(threadGroupTerminating(&vmctx));
    try std.testing.expect(ticket.isCancelled());
}

test "AOT thread cancellation scope restores outer identity and recomputes state" {
    if (!config.lib_wasi_threads or @import("builtin").single_threaded)
        return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const module = aot_loader.AotModule{};
    const inst = try instantiate(&module, allocator);
    defer destroy(inst);

    var terminal = termination.State{};
    var manager = thread_manager.ThreadManager.init(allocator);
    defer manager.deinit();
    try manager.bindTermination(&terminal);
    inst.setThreadManager(&manager);

    const Probe = struct {
        fn broadcast(raw: *anyopaque, target_token: u32) void {
            const vmctx: *VmCtx = @ptrCast(@alignCast(raw));
            if (target_token == 0 or
                @atomicLoad(u32, &vmctx.cancel_group_token, .acquire) == target_token)
                @atomicStore(u32, &vmctx.cancel_flag, 1, .release);
        }
    };
    manager.bindCancelBroadcast(.{
        .ctx = @ptrCast(&inst.vmctx),
        .broadcast = Probe.broadcast,
    });

    const Case = struct {
        source: *task_cancellation.Source = undefined,
        context: execution_context.ThreadExecutionContext = .{},
        scope: thread_manager.ThreadManager.TaskGroupScope = undefined,

        fn init(
            self: *@This(),
            tm: *thread_manager.ThreadManager,
            allocator_: std.mem.Allocator,
        ) !void {
            self.source = try task_cancellation.Source.create(allocator_);
            errdefer self.source.release();
            self.context.setThreadGroup(@ptrCast(tm));
            self.scope = try tm.bindTaskGroup(&self.context, self.source);
        }

        fn deinit(self: *@This()) void {
            self.scope.deinit();
            self.source.release();
        }
    };

    var cancelled_outer = Case{};
    try cancelled_outer.init(&manager, allocator);
    defer cancelled_outer.deinit();
    var normal_inner = Case{};
    try normal_inner.init(&manager, allocator);
    defer normal_inner.deinit();
    cancelled_outer.source.cancel();
    const outer_scope = VmCtxExecutionScope.enter(inst, &cancelled_outer.context);
    try std.testing.expectEqual(
        cancelled_outer.context.cancellationGroupToken(),
        @atomicLoad(u32, &inst.vmctx.cancel_group_token, .acquire),
    );
    try std.testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    // Both callFunc and callFuncScalar refresh static VmCtx fields before
    // installing their nested execution scope. That refresh must not erase
    // the active outer identity/flag.
    refreshVmCtxForInstance(inst);
    try std.testing.expectEqual(
        cancelled_outer.context.cancellationGroupToken(),
        @atomicLoad(u32, &inst.vmctx.cancel_group_token, .acquire),
    );
    try std.testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    const inner_scope = VmCtxExecutionScope.enter(inst, &normal_inner.context);
    try std.testing.expectEqual(@as(u32, 0), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    inner_scope.deinit();
    try std.testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    outer_scope.deinit();

    var outer_cancelled_during_inner = Case{};
    try outer_cancelled_during_inner.init(&manager, allocator);
    defer outer_cancelled_during_inner.deinit();
    var second_inner = Case{};
    try second_inner.init(&manager, allocator);
    defer second_inner.deinit();
    const outer_during_scope = VmCtxExecutionScope.enter(
        inst,
        &outer_cancelled_during_inner.context,
    );
    const second_inner_scope = VmCtxExecutionScope.enter(inst, &second_inner.context);
    outer_cancelled_during_inner.source.cancel();
    try std.testing.expectEqual(@as(u32, 0), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    second_inner_scope.deinit();
    try std.testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    outer_during_scope.deinit();

    var normal_outer = Case{};
    try normal_outer.init(&manager, allocator);
    defer normal_outer.deinit();
    var cancelled_inner = Case{};
    try cancelled_inner.init(&manager, allocator);
    defer cancelled_inner.deinit();
    const normal_outer_scope = VmCtxExecutionScope.enter(inst, &normal_outer.context);
    const cancelled_inner_scope = VmCtxExecutionScope.enter(inst, &cancelled_inner.context);
    cancelled_inner.source.cancel();
    try std.testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    cancelled_inner_scope.deinit();
    try std.testing.expectEqual(@as(u32, 0), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    normal_outer_scope.deinit();

    var process_outer = Case{};
    try process_outer.init(&manager, allocator);
    defer process_outer.deinit();
    var process_inner = Case{};
    try process_inner.init(&manager, allocator);
    defer process_inner.deinit();
    const process_outer_scope = VmCtxExecutionScope.enter(inst, &process_outer.context);
    const process_inner_scope = VmCtxExecutionScope.enter(inst, &process_inner.context);
    manager.signalExit(7);
    try std.testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    process_inner_scope.deinit();
    try std.testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));
    try std.testing.expectEqual(@as(?u32, 7), terminal.exitCode());
    process_outer_scope.deinit();
}

test "AOT thread: a call does not bring back the execution context of a finished thread" {
    if (builtin.single_threaded) return error.SkipZigTest;
    const module = aot_loader.AotModule{};
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    const Caller = struct {
        fn run(instance: *AotInstance, step: *std.atomic.Value(u32)) void {
            var context: execution_context.ThreadExecutionContext = .{};
            const scope = VmCtxExecutionScope.enter(instance, &context);
            step.store(1, .release);
            while (step.load(.acquire) != 2) std.atomic.spinLoopHint();
            scope.deinit();
        }
    };
    var step: std.atomic.Value(u32) = .init(0);
    const thread = try std.Thread.spawn(.{}, Caller.run, .{ inst, &step });
    while (step.load(.acquire) != 1) std.atomic.spinLoopHint();

    var outer: execution_context.ThreadExecutionContext = .{};
    var inner: execution_context.ThreadExecutionContext = .{};
    const outer_scope = VmCtxExecutionScope.enter(inst, &outer);
    const inner_scope = VmCtxExecutionScope.enter(inst, &inner);
    step.store(2, .release);
    thread.join(); // and with it the context
    inner_scope.deinit();
    try std.testing.expectEqual(@intFromPtr(&outer), inst.vmctx.thread_context);
    outer_scope.deinit();
    try std.testing.expectEqual(@intFromPtr(&inst.thread_context), inst.vmctx.thread_context);
}

test "AOT thread targeted cancellation publication serializes with scope transition" {
    if (!config.lib_wasi_threads or builtin.single_threaded)
        return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const module = aot_loader.AotModule{};
    const inst = try instantiate(&module, allocator);
    defer destroy(inst);
    const mem = try types.MemoryInstance.createShared(.{
        .limits = .{ .min = 1, .max = 2 },
        .is_shared = true,
    }, allocator);
    defer mem.release(allocator);
    try mem.subscribeVmCtx(@ptrCast(&inst.vmctx), &memories_mod.refreshSubscribers, allocator);
    defer mem.unsubscribeVmCtx(@ptrCast(&inst.vmctx));

    var terminal = termination.State{};
    var manager = thread_manager.ThreadManager.init(allocator);
    defer manager.deinit();
    try manager.bindTermination(&terminal);
    manager.bindCancelBroadcast(.{
        .ctx = @ptrCast(mem),
        .broadcast = broadcastCancelToSharedMemory,
    });
    inst.setThreadManager(&manager);

    const first_source = try task_cancellation.Source.create(allocator);
    defer first_source.release();
    var first_context = execution_context.ThreadExecutionContext{};
    first_context.setThreadGroup(@ptrCast(&manager));
    var first_group = try manager.bindTaskGroup(&first_context, first_source);
    defer first_group.deinit();
    const second_source = try task_cancellation.Source.create(allocator);
    defer second_source.release();
    var second_context = execution_context.ThreadExecutionContext{};
    second_context.setThreadGroup(@ptrCast(&manager));
    var second_group = try manager.bindTaskGroup(&second_context, second_source);
    defer second_group.deinit();

    var hook = CancellationRaceTestHook{ .vmctx = &inst.vmctx };
    cancellation_race_test_hook = &hook;
    defer cancellation_race_test_hook = null;

    var first_entered = std.atomic.Value(bool).init(false);
    var enter_second = std.atomic.Value(bool).init(false);
    var second_entered = std.atomic.Value(bool).init(false);
    var leave_second = std.atomic.Value(bool).init(false);
    const Switcher = struct {
        inst_: *AotInstance,
        first_: *execution_context.ThreadExecutionContext,
        second_: *execution_context.ThreadExecutionContext,
        first_entered_: *std.atomic.Value(bool),
        enter_second_: *std.atomic.Value(bool),
        second_entered_: *std.atomic.Value(bool),
        leave_second_: *std.atomic.Value(bool),

        fn run(self: *@This()) void {
            const first_scope_ = VmCtxExecutionScope.enter(self.inst_, self.first_);
            self.first_entered_.store(true, .release);
            while (!self.enter_second_.load(.acquire))
                std.atomic.spinLoopHint();
            const second_scope_ = VmCtxExecutionScope.enter(self.inst_, self.second_);
            self.second_entered_.store(true, .release);
            while (!self.leave_second_.load(.acquire))
                std.atomic.spinLoopHint();
            second_scope_.deinit();
            first_scope_.deinit();
        }
    };
    var switcher = Switcher{
        .inst_ = inst,
        .first_ = &first_context,
        .second_ = &second_context,
        .first_entered_ = &first_entered,
        .enter_second_ = &enter_second,
        .second_entered_ = &second_entered,
        .leave_second_ = &leave_second,
    };
    const switch_thread = try std.Thread.spawn(.{}, Switcher.run, .{&switcher});
    const Wait = struct {
        fn forTrue(value: *std.atomic.Value(bool)) bool {
            const deadline_us =
                platform.timeGetBootUs() +| 5 * std.time.us_per_s;
            while (!value.load(.acquire)) {
                if (platform.timeGetBootUs() >= deadline_us) return false;
                std.atomic.spinLoopHint();
            }
            return true;
        }
    };
    const first_scope_ready = Wait.forTrue(&first_entered);

    const Canceller = struct {
        source: *task_cancellation.Source,

        fn run(self: *@This()) void {
            self.source.cancel();
        }
    };
    var canceller = Canceller{ .source = first_source };
    const cancel_thread = try std.Thread.spawn(.{}, Canceller.run, .{&canceller});
    const broadcast_observed = Wait.forTrue(&hook.broadcast_observed);

    enter_second.store(true, .release);
    const transition_blocked = Wait.forTrue(&hook.transition_blocked);
    const transitioned_while_broadcast_paused = second_entered.load(.acquire);

    hook.resume_broadcast.store(true, .release);
    cancel_thread.join();
    const second_scope_ready = Wait.forTrue(&second_entered);
    const active_token =
        @atomicLoad(u32, &inst.vmctx.cancel_group_token, .acquire);
    const active_flag = @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire);
    const second_cancelled = second_source.isCancelled();
    const process_outcome = terminal.outcome();

    leave_second.store(true, .release);
    switch_thread.join();

    try std.testing.expect(first_scope_ready);
    try std.testing.expect(broadcast_observed);
    try std.testing.expect(transition_blocked);
    try std.testing.expect(second_scope_ready);
    try std.testing.expect(!transitioned_while_broadcast_paused);
    try std.testing.expectEqual(
        second_context.cancellationGroupToken(),
        active_token,
    );
    try std.testing.expectEqual(@as(u32, 0), active_flag);
    try std.testing.expect(!second_cancelled);
    try std.testing.expect(process_outcome == null);
}

test "AOT thread targeted cancellation is race-safe across task scope transitions" {
    if (!config.lib_wasi_threads or @import("builtin").single_threaded)
        return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const module = aot_loader.AotModule{};
    const inst = try instantiate(&module, allocator);
    defer destroy(inst);
    const mem = try types.MemoryInstance.createShared(.{
        .limits = .{ .min = 1, .max = 2 },
        .is_shared = true,
    }, allocator);
    defer mem.release(allocator);
    try mem.subscribeVmCtx(@ptrCast(&inst.vmctx), &memories_mod.refreshSubscribers, allocator);
    defer mem.unsubscribeVmCtx(@ptrCast(&inst.vmctx));

    var terminal = termination.State{};
    var manager = thread_manager.ThreadManager.init(allocator);
    defer manager.deinit();
    try manager.bindTermination(&terminal);
    manager.bindCancelBroadcast(.{
        .ctx = @ptrCast(mem),
        .broadcast = broadcastCancelToSharedMemory,
    });
    inst.setThreadManager(&manager);

    const first_source = try task_cancellation.Source.create(allocator);
    defer first_source.release();
    var first_context = execution_context.ThreadExecutionContext{};
    first_context.setThreadGroup(@ptrCast(&manager));
    var first_group = try manager.bindTaskGroup(&first_context, first_source);
    defer first_group.deinit();
    const second_source = try task_cancellation.Source.create(allocator);
    defer second_source.release();
    var second_context = execution_context.ThreadExecutionContext{};
    second_context.setThreadGroup(@ptrCast(&manager));
    var second_group = try manager.bindTaskGroup(&second_context, second_source);
    defer second_group.deinit();

    var started = std.atomic.Value(bool).init(false);
    var cancel_complete = std.atomic.Value(bool).init(false);
    var stop = std.atomic.Value(bool).init(false);
    var post_cancel = std.atomic.Value(usize).init(0);
    var missed = std.atomic.Value(usize).init(0);
    var wrong = std.atomic.Value(usize).init(0);
    const Racer = struct {
        inst: *AotInstance,
        first: *execution_context.ThreadExecutionContext,
        second: *execution_context.ThreadExecutionContext,
        started_: *std.atomic.Value(bool),
        cancel_complete_: *std.atomic.Value(bool),
        stop_: *std.atomic.Value(bool),
        post_cancel_: *std.atomic.Value(usize),
        missed_: *std.atomic.Value(usize),
        wrong_: *std.atomic.Value(usize),

        fn run(self: *@This()) void {
            self.started_.store(true, .release);
            while (!self.stop_.load(.acquire)) {
                const first_scope_ = VmCtxExecutionScope.enter(self.inst, self.first);
                if (self.cancel_complete_.load(.acquire) and
                    @atomicLoad(u32, &self.inst.vmctx.cancel_flag, .acquire) == 0)
                    _ = self.missed_.fetchAdd(1, .acq_rel);
                first_scope_.deinit();

                const second_scope_ = VmCtxExecutionScope.enter(self.inst, self.second);
                if (@atomicLoad(u32, &self.inst.vmctx.cancel_flag, .acquire) != 0)
                    _ = self.wrong_.fetchAdd(1, .acq_rel);
                second_scope_.deinit();
                if (self.cancel_complete_.load(.acquire))
                    _ = self.post_cancel_.fetchAdd(1, .acq_rel);
            }
        }
    };
    var racer = Racer{
        .inst = inst,
        .first = &first_context,
        .second = &second_context,
        .started_ = &started,
        .cancel_complete_ = &cancel_complete,
        .stop_ = &stop,
        .post_cancel_ = &post_cancel,
        .missed_ = &missed,
        .wrong_ = &wrong,
    };
    const thread = try std.Thread.spawn(.{}, Racer.run, .{&racer});
    while (!started.load(.acquire)) std.atomic.spinLoopHint();
    first_source.cancel();
    cancel_complete.store(true, .release);
    const deadline_us = platform.timeGetBootUs() +| 5 * std.time.us_per_s;
    while (post_cancel.load(.acquire) < 10_000) {
        if (platform.timeGetBootUs() >= deadline_us) break;
        std.atomic.spinLoopHint();
    }
    stop.store(true, .release);
    thread.join();

    try std.testing.expect(post_cancel.load(.acquire) >= 10_000);
    try std.testing.expectEqual(@as(usize, 0), missed.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), wrong.load(.acquire));
    try std.testing.expect(!second_source.isCancelled());
    try std.testing.expect(terminal.outcome() == null);
}

test "AOT thread process exit is not suppressed by task cancellation" {
    if (!config.lib_wasi_threads) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var terminal = termination.State{};
    var manager = thread_manager.ThreadManager.init(allocator);
    defer manager.deinit();
    try manager.bindTermination(&terminal);
    const source = try task_cancellation.Source.create(allocator);
    defer source.release();
    var context = execution_context.ThreadExecutionContext{};
    context.setThreadGroup(@ptrCast(&manager));
    var group = try manager.bindTaskGroup(&context, source);
    defer group.deinit();
    source.cancel();
    try std.testing.expect(manager.isTaskCancelledForContext(&context));

    var vmctx = VmCtx{};
    vmctx.thread_context = @intFromPtr(&context);
    const winner = signalThreadGroupExit(&vmctx, 23).?;
    try std.testing.expectEqual(termination.Kind.exit, winner.kind);
    try std.testing.expectEqual(@as(u32, 23), winner.code);
    try std.testing.expectEqual(@as(?u32, 23), terminal.exitCode());
    try std.testing.expect(manager.isProcessTerminating());
}

test "AOT thread genuine trap after task cancellation remains process-terminal" {
    if (!config.lib_wasi_threads) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var terminal = termination.State{};
    var manager = thread_manager.ThreadManager.init(allocator);
    defer manager.deinit();
    try manager.bindTermination(&terminal);
    const source = try task_cancellation.Source.create(allocator);
    defer source.release();
    var context = execution_context.ThreadExecutionContext{};
    context.setThreadGroup(@ptrCast(&manager));
    var group = try manager.bindTaskGroup(&context, source);
    defer group.deinit();
    source.cancel();

    var vmctx = VmCtx{};
    vmctx.thread_context = @intFromPtr(&context);
    signalThreadGroupTrap(&vmctx);
    try std.testing.expectEqual(termination.Kind.trap, terminal.outcome().?.kind);
}

fn subscribeVmCtxToMemories(inst: *AotInstance) !void {
    // Subscribe owned and borrowed slots: if an importer grows a borrowed
    // memory, the exporter's active vmctx must be refreshed too.
    const vmctx_opaque: *anyopaque = @ptrCast(&inst.vmctx);
    var subscribed: usize = 0;
    errdefer {
        for (inst.memories[0..subscribed]) |mem| mem.unsubscribeVmCtx(vmctx_opaque);
    }
    for (inst.memories) |mem| {
        try mem.subscribeVmCtx(vmctx_opaque, &memories_mod.refreshSubscribers, inst.allocator);
        subscribed += 1;
        memories_mod.refreshNewSubscriber(&inst.vmctx, mem);
    }
}

fn unsubscribeVmCtxFromMemories(inst: *AotInstance) void {
    const vmctx_opaque: *anyopaque = @ptrCast(&inst.vmctx);
    for (inst.memories) |mem| mem.unsubscribeVmCtx(vmctx_opaque);
}

fn refreshVmCtxTable(
    inst: *AotInstance,
    table_idx: usize,
    table: *types.TableInstance,
) void {
    const backing = table.native_backing;
    const type_backing_ptr = if (table.type_backing.len > 0)
        @intFromPtr(table.type_backing.ptr)
    else
        0;
    const reference_backing_ptr = if (table.reference_backing.len > 0)
        @intFromPtr(table.reference_backing.ptr)
    else
        0;
    if (table_idx == 0) {
        inst.func_table = backing;
        inst.vmctx.func_table_ptr = if (backing.len > 0)
            @intFromPtr(backing.ptr)
        else
            0;
        inst.vmctx.func_table_type_backing_ptr = type_backing_ptr;
    } else if (table_idx - 1 < inst.extra_tables_storage.len) {
        inst.extra_tables_storage[table_idx - 1] = backing;
    }
    if (table_idx < inst.tables_info.len) {
        const info = &inst.tables_info[table_idx];
        info.ptr = if (backing.len > 0) @intFromPtr(backing.ptr) else 0;
        info.type_backing_ptr = type_backing_ptr;
        info.reference_backing_ptr = reference_backing_ptr;
        publishTableInfoLen(info, @intCast(backing.len));
    }
    if (table_idx == 0)
        publishFuncTableLen(&inst.vmctx, @intCast(backing.len));
}

fn refreshVmCtxTablesForInstance(inst: *AotInstance) void {
    for (inst.tables, 0..) |table, table_idx| {
        table.lock();
        refreshVmCtxTable(inst, table_idx, table);
        table.unlock();
    }
}

fn refreshTableSubscribers(table: *types.TableInstance) void {
    table.subscriber_mutex.lock();
    defer table.subscriber_mutex.unlock();
    for (table.vmctx_subscribers.items) |subscriber_opaque| {
        const vmctx: *VmCtx = @ptrCast(@alignCast(subscriber_opaque));
        if (vmctx.instance_ptr == 0) continue;
        const inst: *AotInstance = @ptrFromInt(vmctx.instance_ptr);
        for (inst.tables, 0..) |candidate, table_idx| {
            if (candidate == table) refreshVmCtxTable(inst, table_idx, table);
        }
    }
}

/// Look up an exported function by name, returning its function index.
pub fn findExportFunc(inst: *const AotInstance, name: []const u8) ?u32 {
    for (inst.module.exports) |exp| {
        if (exp.kind == .function and std.mem.eql(u8, exp.name, name)) return exp.index;
    }
    return null;
}

pub fn lastTrapReason(inst: *const AotInstance) TrapReason {
    return @fromBackingInt(@intCast(inst.last_trap_reason.load(.acquire)));
}

/// The reason in words, for messages.
pub fn trapReasonText(reason: TrapReason) []const u8 {
    return switch (reason) {
        inline else => |tag| comptime blk: {
            var words = @tagName(tag)[0..].*;
            std.mem.replaceScalar(u8, &words, '_', ' ');
            const text = words;
            break :blk &text;
        },
    };
}

pub fn findExportFuncType(inst: *const AotInstance, func_idx: u32) ?*const aot_loader.AotFuncType {
    return functionTypeForIndex(inst.module, func_idx);
}

fn functionTypeForIndex(
    module: *const aot_loader.AotModule,
    func_idx: u32,
) ?*const aot_loader.AotFuncType {
    if (func_idx < module.import_function_count) {
        var imported_idx: u32 = 0;
        for (module.imports) |*imp| {
            if (imp.kind != .function) continue;
            if (imported_idx == func_idx) {
                if (imp.func_type_idx >= module.func_types.len) return null;
                return &module.func_types[imp.func_type_idx];
            }
            imported_idx += 1;
        }
        return null;
    }
    const local_idx = func_idx - module.import_function_count;
    if (local_idx >= module.local_func_type_indices.len) return null;
    const type_idx = module.local_func_type_indices[local_idx];
    if (type_idx >= module.func_types.len) return null;
    return &module.func_types[type_idx];
}

fn isWasiThreadStartType(func_type: *const aot_loader.AotFuncType) bool {
    return func_type.params.len == 2 and
        func_type.params[0] == .i32 and
        func_type.params[1] == .i32 and
        func_type.results.len == 0;
}

const AotThreadContext = struct {
    instance: *AotInstance,
    func_idx: u32,
    allocator: std.mem.Allocator,
};

fn createAotThreadContext(
    parent_opaque: *anyopaque,
    allocator: std.mem.Allocator,
) thread_manager.SpawnError!*anyopaque {
    const parent: *AotInstance = @ptrCast(@alignCast(parent_opaque));
    const func_idx = findExportFunc(parent, "wasi_thread_start") orelse
        return error.MissingThreadStart;
    const func_type = functionTypeForIndex(parent.module, func_idx) orelse
        return error.InvalidThreadStartSignature;
    if (!isWasiThreadStartType(func_type))
        return error.InvalidThreadStartSignature;

    const child = cloneForThread(parent, parent.allocator) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.ChildInitializationFailed,
    };
    errdefer destroy(child);
    const source_context = execution_context.current() orelse
        &parent.thread_context;
    child.thread_context.replaceProcessState(source_context.process_state);
    const context = allocator.create(AotThreadContext) catch
        return error.OutOfMemory;
    context.* = .{
        .instance = child,
        .func_idx = func_idx,
        .allocator = allocator,
    };
    return @ptrCast(context);
}

fn configureAotThreadContext(
    child_opaque: *anyopaque,
    manager: *thread_manager.ThreadManager,
    cancellation_group: ?*thread_manager.TaskCancelGroup,
    tid: i32,
    start_arg: u32,
    auxiliary_stack: ?execution_context.AuxiliaryStack,
) thread_manager.SpawnError!void {
    const child: *AotThreadContext = @ptrCast(@alignCast(child_opaque));
    if (auxiliary_stack) |stack| {
        if (child.instance.module.findExport("__stack_pointer", .global)) |exp| {
            if (exp.index < child.instance.globals.len) {
                child.instance.globals[exp.index].value = .{
                    .i32 = @bitCast(stack.top),
                };
            }
        }
    }
    child.instance.setThreadManager(manager);
    child.instance.thread_context.setCancellationGroup(
        if (cancellation_group) |group| @ptrCast(group) else null,
        if (cancellation_group) |group| group.token else 0,
    );
    child.instance.thread_context.configureWasiThread(
        tid,
        start_arg,
        auxiliary_stack,
    );
    refreshVmCtxForInstance(child.instance);
    installDefaultVmCtxExecutionContext(child.instance);
}

fn runAotThreadContext(child_opaque: *anyopaque) thread_manager.ThreadOutcome {
    const child: *AotThreadContext = @ptrCast(@alignCast(child_opaque));
    const params = [_]types.ValType{ .i32, .i32 };
    const args = [_]types.Value{
        .{ .i32 = child.instance.thread_context.tid },
        .{ .i32 = @bitCast(child.instance.thread_context.start_arg) },
    };
    var results: [0]ScalarResult = .{};
    _ = callFuncScalar(
        child.instance,
        child.func_idx,
        &params,
        &.{},
        &args,
        &results,
    ) catch |err| {
        if (err == error.ThreadCancelled) return .cancelled;
        return .trapped;
    };
    return .completed;
}

fn destroyAotThreadContext(child_opaque: *anyopaque) void {
    const child: *AotThreadContext = @ptrCast(@alignCast(child_opaque));
    const allocator = child.allocator;
    destroy(child.instance);
    allocator.destroy(child);
}

const aot_thread_ops = thread_manager.ThreadBackendOps{
    .create = createAotThreadContext,
    .configure = configureAotThreadContext,
    .run = runAotThreadContext,
    .destroy = destroyAotThreadContext,
    .uses_auxiliary_stack = true,
};

pub fn usesWasiThreads(module: *const aot_loader.AotModule) bool {
    for (module.imports) |imp| {
        if (imp.kind == .function and
            config.threads_feature.isThreadSpawnImport(
                imp.module_name,
                imp.field_name,
            ))
            return true;
    }
    return false;
}

pub fn prepareWasiThreads(
    inst: *AotInstance,
    manager: *thread_manager.ThreadManager,
) thread_manager.PrepareError!void {
    if (inst.memories.len == 0) return error.SharedMemoryRequired;
    const heap_global: ?*types.GlobalInstance =
        if (inst.module.findExport("__heap_base", .global)) |exp| blk: {
            if (exp.index >= inst.globals.len) return error.InvalidHeapBase;
            break :blk inst.globals[exp.index];
        } else null;
    try manager.prepareSharedMemory(inst.memories[0], heap_global);
    if (inst.module.findExport("__heap_base", .global)) |exp| globals_mod.set(inst, exp.index, inst.globals[exp.index].value);
    manager.bindCancelBroadcast(.{
        .ctx = @ptrCast(inst.memories[0]),
        .broadcast = broadcastCancelToSharedMemory,
    });
    inst.setThreadManager(manager);
}

/// Spawn `wasi_thread_start(tid, start_arg)` on a manager-owned native
/// thread. The host import maps every lifecycle error to the Preview-1
/// negative-TID failure result.
pub fn spawnWasiThread(parent: *AotInstance, start_arg: i32) thread_manager.SpawnError!i32 {
    if (comptime !config.lib_wasi_threads or !can_execute_native)
        return error.ThreadFeatureDisabled;
    const source_context = execution_context.current() orelse
        &parent.thread_context;
    const manager = source_context.threadGroup(thread_manager.ThreadManager) orelse
        return error.ThreadFeatureDisabled;
    return manager.spawnWithBackend(
        @ptrCast(parent),
        start_arg,
        &aot_thread_ops,
    );
}

pub fn signalThreadGroupTrap(vmctx: *VmCtx) void {
    if (vmctx.thread_context == 0) return;
    const thread_context_ptr: *execution_context.ThreadExecutionContext =
        @ptrFromInt(vmctx.thread_context);
    thread_context_ptr.markTrap();
    if (thread_context_ptr.threadGroup(thread_manager.ThreadManager)) |manager|
        manager.signalTrap();
}

/// Publish an explicit Preview-1 process exit. Unlike cancellation-induced
/// trap unwind, proc_exit is process-terminal and can never be suppressed by
/// the current component task's cancellation state.
pub fn signalThreadGroupExit(
    vmctx: *VmCtx,
    code: u32,
) ?termination.Outcome {
    if (vmctx.thread_context == 0) return null;
    const thread_context_ptr: *execution_context.ThreadExecutionContext =
        @ptrFromInt(vmctx.thread_context);
    if (thread_context_ptr.threadGroup(thread_manager.ThreadManager)) |manager| {
        manager.signalExit(code);
        return manager.terminalOutcome();
    }
    return null;
}

/// Look up an exported memory by name, returning the underlying
/// `*MemoryInstance` from the AOT instance's `memories` array.
/// Used by `ComponentInstance.resolveTopLevelMemory` to follow an
/// `alias core export "name"` decl through an AOT sibling core
/// instance for canon-lower(aot) retptr stores. Issue #707.
pub fn findExportMemory(inst: *const AotInstance, name: []const u8) ?*types.MemoryInstance {
    const exp = inst.module.findExport(name, .memory) orelse return null;
    if (exp.index >= inst.memories.len) return null;
    return inst.memories[exp.index];
}

/// Get the native code pointer for a function by module-level index.
/// Import functions (func_idx < import_function_count) have no native code
/// and return null.  Local functions are looked up in func_offsets after
/// subtracting the import count.
pub fn getFuncAddr(inst: *const AotInstance, func_idx: u32) ?[*]const u8 {
    const module = inst.module;
    const import_count = module.import_function_count;

    // Import functions don't have native code
    if (func_idx < import_count) return null;

    const local_idx = func_idx - import_count;
    if (local_idx >= module.func_count) return null;
    const offset = module.func_offsets[local_idx];
    // Prefer the executable mapping.
    if (inst.code_base) |base| {
        if (offset >= inst.code_size) return null;
        return base + offset;
    }
    // Fall back to raw text section (read-only, not executable).
    const text = module.text_section orelse return null;
    if (offset >= text.len) return null;
    return text.ptr + offset;
}

pub fn ensureContextThunks(inst: *AotInstance) RuntimeError!void {
    if (comptime config.lazy_jit) try function_refs.compileDeferredEscaping(inst, resolveDynamicLocalAddr);
    function_refs.ensureContextThunks(
        inst,
        buildPtrToSig,
        refreshVmCtxForInstance,
    ) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.CodeBudgetExceeded => error.CodeBudgetExceeded,
        else => error.CodeMappingFailed,
    };
}

fn buildPtrToSig(inst: *AotInstance) RuntimeError!void {
    function_refs.buildPtrToSig(inst) catch return error.OutOfMemory;
}

pub fn overrideImportedFuncrefs(
    inst: *AotInstance,
    overrides: []const ?usize,
) RuntimeError!void {
    try function_refs.overrideImported(
        inst,
        overrides,
        buildPtrToSig,
        function_refs.normalizeTable,
        refreshVmCtxForInstance,
    );
}

// ─── Native execution ───────────────────────────────────────────────────────

/// Map arbitrary machine-code bytes into executable memory and register
/// the resulting region with `JitCodeCache`, so budget enforcement and
/// resident-byte accounting cover both eager module text blobs and
/// deferred lazy-JIT function bodies.
pub fn mapTrackedExecutableCode(code: []const u8) RuntimeError!LazyCompiledFunc {
    return tiering_mod.mapTrackedExecutableCode(code);
}

/// Map the module's native code into executable memory and write its active segments.
/// After this call, `getFuncAddr` returns pointers suitable for execution.
///
/// If a segment is out of bounds, what the ones before it wrote stays. See `writeActiveSegments`.
pub fn mapCodeExecutable(inst: *AotInstance) RuntimeError!void {
    try mapCode(inst);
    try writeActiveSegments(inst);
}

pub fn attachCodeMapping(inst: *AotInstance, mapping: *tiering_mod.SharedCodeMapping) RuntimeError!void {
    if (inst.code_base != null or inst.code_mapping != null) return error.CodeMappingFailed;
    mapping.retain();
    inst.code_mapping = mapping;
    inst.code_base = mapping.code.addr;
    inst.code_size = mapping.code.size;
}

/// The part of `mapCodeExecutable` before the active segments. The contents of imported memories and
/// tables stay as they are, so the module can still be instantiated in another way if this fails.
pub fn mapCode(inst: *AotInstance) RuntimeError!void {
    const module = inst.module;
    const total_funcs = module.import_function_count + module.func_count;
    try active_segments.checkFunctions(module);
    const text_opt = module.text_section;
    const has_text = text_opt != null and text_opt.?.len > 0;

    if (inst.code_base == null and has_text) {
        const text = text_opt.?;
        const mapped = if (comptime config.lib_wasi_threads) shared: {
            const mapping = try tiering_mod.SharedCodeMapping.create(inst.allocator, text);
            inst.code_mapping = mapping;
            break :shared mapping.code;
        } else try mapTrackedExecutableCode(text);
        inst.code_base = mapped.addr;
        inst.code_size = mapped.size;
    }

    const import_count = module.import_function_count;

    // #694: must be sized to `total_funcs`, NOT a fixed 256-entry stack
    // buffer. With a fixed cap, any module whose import_count +
    // func_count exceeds the cap silently dropped both the funcptr
    // and the type_backing update for high-funcidx active elem
    // segments, causing call_indirect through those slots to fail the
    // sig-id type check and trap on `unreachable`.
    const func_addrs: []usize = if (total_funcs > 0)
        inst.allocator.alloc(usize, total_funcs) catch return error.OutOfMemory
    else
        &.{};
    defer if (func_addrs.len > 0) inst.allocator.free(func_addrs);
    @memset(func_addrs, 0);
    const n_addrs = func_addrs.len;
    // Import functions → host function pointers
    for (0..@min(import_count, @min(inst.host_functions.len, n_addrs))) |i| {
        func_addrs[i] = if (inst.host_functions[i]) |ptr| @intFromPtr(ptr) else 0;
    }
    // Local functions → either their eager code address (or #887 stub, both
    // stored via `code_base` + offset) or, for still-pending trampoline-
    // mechanism lazy locals, the stable trampoline stub published by
    // `setupLazyJit()`.
    const local_slots = n_addrs - @min(import_count, n_addrs);
    for (0..@min(module.func_count, local_slots)) |i| {
        if (comptime config.lazy_jit) {
            if (i < inst.lazy_jit.trampolines.len and inst.lazy_jit.trampolines[i] != 0) {
                func_addrs[import_count + i] = inst.lazy_jit.trampolines[i];
                continue;
            }
        }
        if (inst.code_base) |code_base| {
            // A function without code at the end gets its address when it is compiled.
            const offset = module.func_offsets[i];
            if (offset < inst.code_size) func_addrs[import_count + i] = @intFromPtr(code_base) + offset;
        }
    }

    // Persist the funcidx → native address map on the instance for ref.func.
    if (n_addrs > 0) {
        const persistent = inst.allocator.alloc(usize, n_addrs) catch return error.OutOfMemory;
        @memcpy(persistent, func_addrs[0..n_addrs]);
        inst.funcptrs = persistent;
        inst.funcref_ptrs = persistent;
    }

    // Build sorted ptr→sig_id map. Writer sites that receive a raw funcptr
    // (e.g. table.set with a funcref value produced by ref.func or by
    // reading another table) look up the matching sig_id here with binary
    // search. Zero-valued funcptrs (e.g. unresolved host imports, padding)
    // are intentionally skipped — a stored zero already means "null".
    if (n_addrs > 0) try buildPtrToSig(inst);
    try table_subscribers.subscribe(inst, ensureContextThunks);
    if (function_refs.needsContextThunks(inst)) try ensureContextThunks(inst);

    // Build shared native table backings for call_indirect and active segments.
    if (inst.tables.len > 0) {
        const tbl = inst.tables[0];
        tbl.lock();
        defer tbl.unlock();
        const tbl_size = tbl.elements.len;
        tbl.resizeAotBacking(inst.allocator, tbl_size) catch
            return error.OutOfMemory;
        const native_table = tbl.native_backing;

        try writeInitialValue(inst, 0);
        try function_refs.normalizeTable(inst, tbl);
        inst.func_table = native_table;
    }

    // Slot 0 aliases `inst.func_table`; others alias their native backing.
    if (inst.tables.len > 0) {
        const info = inst.allocator.alloc(TableInfo, inst.tables.len) catch return error.OutOfMemory;
        errdefer inst.allocator.free(info);
        @memset(info, .{});
        const extra = inst.allocator.alloc([]usize, if (inst.tables.len > 1) inst.tables.len - 1 else 0) catch return error.OutOfMemory;
        errdefer if (extra.len > 0) inst.allocator.free(extra);
        for (extra) |*e| e.* = &.{};

        // Slot 0: alias inst.func_table.
        inst.tables[0].lock();
        info[0] = .{
            .ptr = if (inst.func_table.len > 0)
                @intFromPtr(inst.func_table.ptr)
            else
                0,
            .len = @intCast(inst.func_table.len),
            .type_backing_ptr = if (inst.tables.len > 0 and inst.tables[0].type_backing.len > 0)
                @intFromPtr(inst.tables[0].type_backing.ptr)
            else
                0,
            .reference_backing_ptr = if (inst.tables[0].reference_backing.len > 0)
                @intFromPtr(inst.tables[0].reference_backing.ptr)
            else
                0,
        };
        inst.tables[0].unlock();

        for (inst.tables[1..], 1..) |tbl_i, idx| {
            {
                tbl_i.lock();
                defer tbl_i.unlock();
                const sz = tbl_i.elements.len;
                tbl_i.resizeAotBacking(inst.allocator, sz) catch
                    return error.OutOfMemory;
                const backing = tbl_i.native_backing;
                try writeInitialValue(inst, idx);
                try function_refs.normalizeTable(inst, tbl_i);
                extra[idx - 1] = backing;
                info[idx] = .{
                    .ptr = if (backing.len > 0) @intFromPtr(backing.ptr) else 0,
                    .len = @intCast(sz),
                    .type_backing_ptr = if (tbl_i.type_backing.len > 0) @intFromPtr(tbl_i.type_backing.ptr) else 0,
                    .reference_backing_ptr = if (tbl_i.reference_backing.len > 0) @intFromPtr(tbl_i.reference_backing.ptr) else 0,
                };
            }
        }

        inst.tables_info = info;
        inst.extra_tables_storage = extra;
        inst.vmctx.func_table_type_backing_ptr = if (info.len > 0) info[0].type_backing_ptr else 0;
    }
}

/// Other instances can call the functions of this one from here on, even if a segment is out of
/// bounds. The instance must live as long as its imported tables then.
pub fn writeActiveSegments(inst: *AotInstance) RuntimeError!void {
    try writeActiveElements(inst);
    try active_segments.writeData(inst.module, inst.memories, inst.globals);
}

/// The first part of `writeActiveSegments`.
pub fn writeActiveElements(inst: *AotInstance) RuntimeError!void {
    // Globals can have the address of a function. Attaching a JIT can still change it before this.
    globals_mod.publish(inst);
    for (inst.module.elem_segments) |seg| {
        if (seg.offset == .passive) continue;
        if (seg.table_idx >= inst.tables.len) return error.ElemSegmentOutOfBounds;
        const table = inst.tables[seg.table_idx];
        table.lock();
        defer table.unlock();
        const start = try active_segments.elementStart(seg, table, inst.globals);
        for (seg.func_indices, start..) |func_idx, i| try initializeElement(inst, table, i, func_idx);
    }
}

/// The initial value of a table that the module defines.
fn writeInitialValue(inst: *AotInstance, index: usize) RuntimeError!void {
    const module = inst.module;
    const table = inst.tables[index];
    const imported = module.importedTables().len;
    if (index < imported or index - imported >= module.tables.len) return;
    const initial = module.tables[index - imported].init_expr orelse return;
    for (0..table.elements.len) |i| try initializeElement(inst, table, i, initial.ref_func);
}

fn makeThreadFamilyReferences(inst: *const AotInstance, table: *types.TableInstance) void {
    const n = @min(
        table.elements.len,
        @min(table.native_backing.len, table.reference_backing.len),
    );
    for (table.elements[0..n], 0..) |element, i| {
        if (element.aot_inst != @as(?*anyopaque, @ptrCast(@constCast(inst)))) continue;
        const idx = switch (element.value) {
            .funcref, .nonfuncref => |value| value orelse continue,
            else => continue,
        };
        if (idx >= inst.funcptrs.len) continue;
        const address = @atomicLoad(usize, &inst.funcptrs[idx], .acquire);
        table.native_backing[i] = address;
        table.reference_backing[i] = address;
    }
}

fn initializeElement(inst: *AotInstance, table: *types.TableInstance, i: usize, func_idx: u32) RuntimeError!void {
    const is_null = func_idx == std.math.maxInt(u32);
    try table.writeInitialization(i, if (is_null)
        types.TableElement.nullForType(table.table_type.elem_type)
    else
        .{ .value = .{ .funcref = func_idx }, .aot_inst = @ptrCast(inst) });
    const addresses = if (is_null)
        function_refs.Addresses{}
    else
        function_refs.addresses(inst, table, func_idx) orelse return error.IncompatibleImport;
    table.native_backing[i] = addresses.call;
    table.reference_backing[i] = addresses.reference;
    if (i >= table.type_backing.len) return;
    if (is_null)
        table.type_backing[i] = 0
    else if (func_idx < inst.func_sig_ids.len)
        table.type_backing[i] = inst.func_sig_ids[func_idx];
}

/// Call an AOT-compiled function by index.
/// The code must have been mapped via `mapCodeExecutable` first.
///
/// Uses comptime to select the correct function pointer type based on `Result`.
pub fn callFunc(inst: *AotInstance, func_idx: u32, comptime Result: type) RuntimeError!Result {
    if (comptime !can_execute_native) return error.UnsupportedArchitecture;
    const call_thread_context = execution_context.current() orelse &inst.thread_context;
    var execution_scope = call_thread_context.enter();
    defer execution_scope.deinit();

    // Lazy-JIT: resolve through the per-slot atomic state machine first (see
    // `callFuncScalar`'s matching logic and `LazyJitState.resolveLocalAddr`'s
    // doc comment) before falling back to the instance's already-published
    // callable-pointer table.
    const lazy_resolved_addr = try resolveDynamicLocalAddr(inst, func_idx);

    const addr = lazy_resolved_addr orelse (function_refs.callableAddress(inst, func_idx) orelse {
        if (inst.code_base == null) return error.CodeMappingFailed;
        return error.FunctionNotFound;
    });

    const vmctx_storage_addr = @intFromPtr(&inst.vmctx);
    globals_mod.beginCall(inst);
    defer globals_mod.endCall(inst);

    refreshVmCtxForInstance(inst);
    const vmctx: *VmCtx = @ptrFromInt(vmctx_storage_addr);
    const fuel_scope = try FuelCallScope.enter(inst, vmctx);
    defer fuel_scope.deinit();
    const vmctx_scope = VmCtxExecutionScope.enter(inst, call_thread_context);
    defer vmctx_scope.deinit();

    // AOT-compiled functions receive a VmCtx pointer as hidden first parameter.
    const FnPtr = *const fn (*VmCtx) callconv(.c) Result;
    const func_ptr: FnPtr = @ptrCast(@alignCast(addr));
    inst.last_trap_reason.store(@backingInt(TrapReason.unknown), .release);
    var aot_call_state = AotCallState{ .active_instance = inst };
    var backend_scope = call_thread_context.bindBackendContext(@ptrCast(&aot_call_state));
    defer backend_scope.deinit();
    const prev_guard_base = active_guard_base;
    const prev_guard_end = active_guard_end;
    const guard_range = computeGuardRange(inst);
    active_guard_base = guard_range.base;
    active_guard_end = guard_range.end;
    aot_call_state.guard_base = guard_range.base;
    aot_call_state.guard_end = guard_range.end;
    defer {
        active_guard_base = prev_guard_base;
        active_guard_end = prev_guard_end;
    }
    installTrapDecodeFrameFor(inst);
    if (comptime windows_trap_supported) {
        aot_call_state.trap_decode.mem_base = vmctx.memory_base;
        aot_call_state.trap_decode.mem_size = vmctx.memory_size;
        ensureVehInstalled();
        aot_call_state.trap_occurred.store(false, .seq_cst);
        aot_call_state.last_trap_code.store(0, .seq_cst);
        var guarantee: u32 = 16 * 1024;
        _ = SetThreadStackGuarantee(&guarantee);
        aot_call_state.trap_catching.store(true, .seq_cst);
        RtlCaptureContext(&aot_call_state.saved_ctx);
        if (aot_call_state.trap_occurred.load(.seq_cst)) return finishTrappedCall(inst, call_thread_context, &aot_call_state);
    }
    if (comptime posix_trap_supported) {
        ensurePosixTrapHandlerInstalled();
        aot_call_state.trap_occurred.store(false, .seq_cst);
        aot_call_state.trap_catching.store(true, .seq_cst);
        if (trap_jmp.capture(&aot_call_state.posix_trap_buf) != 0) return finishTrappedCall(inst, call_thread_context, &aot_call_state);
    }
    const result = func_ptr(vmctx);
    nested_trap = null;
    if (comptime windows_trap_supported) {
        aot_call_state.trap_catching.store(false, .seq_cst);
    }
    if (comptime posix_trap_supported) {
        aot_call_state.trap_catching.store(false, .seq_cst);
    }

    return result;
}

// ─── Typed scalar call ──────────────────────────────────────────────────────

/// Scalar result value from a typed AOT call.
pub const ScalarResult = union(enum) {
    void,
    i32: i32,
    i64: i64,
    f32: f32,
    f64: f64,
    funcref: struct {
        raw: u64,
        index: ?u64,
    },
    externref: ?u64,
};

/// Errors callFuncScalar may return beyond the standard RuntimeError set.
pub const ScalarCallError = error{
    UnsupportedSignature,
    InvalidArgType,
    ArgCountMismatch,
} || RuntimeError;

/// ABI note: AOT-compiled functions expect all wasm scalar params (i32/i64/
/// f32/f64) to be passed in integer registers as raw bit patterns (see
/// `param_regs` in src/compiler/codegen/x86_64/compile.zig). This does NOT
/// match the System V / Win64 C ABI for floats, so we call through a
/// function pointer typed with integer args of matching width. The return
/// value always lands in RAX, so the "result" register is also treated as
/// a u64 bit pattern and reinterpreted by the caller.
///
/// Register and stack args follow the platform C ABI after the leading
/// `VmCtx*`; this typed bridge supports up to 16 scalar wasm params on both
/// platforms. Anything wider → `error.UnsupportedSignature`.
const CallFn0 = *const fn (*VmCtx) callconv(.c) u64;
const CallFn1 = *const fn (*VmCtx, u64) callconv(.c) u64;
const CallFn2 = *const fn (*VmCtx, u64, u64) callconv(.c) u64;
const CallFn3 = *const fn (*VmCtx, u64, u64, u64) callconv(.c) u64;
const CallFn4 = *const fn (*VmCtx, u64, u64, u64, u64) callconv(.c) u64;
const CallFn5 = *const fn (*VmCtx, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn6 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn7 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn8 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn9 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn10 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn11 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn12 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn13 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn14 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn15 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const CallFn16 = *const fn (*VmCtx, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
const MaxScalarArgs: usize = 16;
/// Max number of results a multi-value return may produce via the
/// `callFuncScalar` path. Bounded by the HRP stack buffer size below.
pub const MaxScalarResults: usize = 16;

fn isScalarValType(t: types.ValType) bool {
    return switch (t) {
        .i32, .i64, .f32, .f64, .funcref, .externref => true,
        else => false,
    };
}

fn invokeScalarCallable(addr: [*]const u8, vmctx: *VmCtx, raw_args: []const u64) u64 {
    return switch (raw_args.len) {
        0 => blk: {
            const f: CallFn0 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx);
        },
        1 => blk: {
            const f: CallFn1 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0]);
        },
        2 => blk: {
            const f: CallFn2 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1]);
        },
        3 => blk: {
            const f: CallFn3 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2]);
        },
        4 => blk: {
            const f: CallFn4 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3]);
        },
        5 => blk: {
            const f: CallFn5 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4]);
        },
        6 => blk: {
            const f: CallFn6 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5]);
        },
        7 => blk: {
            const f: CallFn7 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6]);
        },
        8 => blk: {
            const f: CallFn8 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6], raw_args[7]);
        },
        9 => blk: {
            const f: CallFn9 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6], raw_args[7], raw_args[8]);
        },
        10 => blk: {
            const f: CallFn10 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6], raw_args[7], raw_args[8], raw_args[9]);
        },
        11 => blk: {
            const f: CallFn11 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6], raw_args[7], raw_args[8], raw_args[9], raw_args[10]);
        },
        12 => blk: {
            const f: CallFn12 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6], raw_args[7], raw_args[8], raw_args[9], raw_args[10], raw_args[11]);
        },
        13 => blk: {
            const f: CallFn13 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6], raw_args[7], raw_args[8], raw_args[9], raw_args[10], raw_args[11], raw_args[12]);
        },
        14 => blk: {
            const f: CallFn14 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6], raw_args[7], raw_args[8], raw_args[9], raw_args[10], raw_args[11], raw_args[12], raw_args[13]);
        },
        15 => blk: {
            const f: CallFn15 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6], raw_args[7], raw_args[8], raw_args[9], raw_args[10], raw_args[11], raw_args[12], raw_args[13], raw_args[14]);
        },
        16 => blk: {
            const f: CallFn16 = @ptrCast(@alignCast(addr));
            break :blk f(vmctx, raw_args[0], raw_args[1], raw_args[2], raw_args[3], raw_args[4], raw_args[5], raw_args[6], raw_args[7], raw_args[8], raw_args[9], raw_args[10], raw_args[11], raw_args[12], raw_args[13], raw_args[14], raw_args[15]);
        },
        else => unreachable,
    };
}

fn dispatchAotLazyLocal(
    inst: *AotInstance,
    lowered_sig: host_trampolines.LoweredSig,
    local_func_idx: u32,
    caller_vmctx_raw: u64,
    raw_args: []const u64,
) !u64 {
    if (comptime !config.lazy_jit) return error.LazyJitDisabled;
    if (caller_vmctx_raw == 0) return error.InvalidVmCtx;
    if (lowered_sig.has_retptr) return error.UnsupportedSignature;
    if (lowered_sig.param_types.len != raw_args.len) return error.UnsupportedSignature;
    if (lowered_sig.param_types.len > 9) return error.UnsupportedSignature;
    if (lowered_sig.result_types.len > 1) return error.UnsupportedSignature;
    for (lowered_sig.param_types) |pt| {
        if (!isScalarValType(pt)) return error.UnsupportedSignature;
    }
    for (lowered_sig.result_types) |rt| {
        if (!isScalarValType(rt)) return error.UnsupportedSignature;
    }
    if (local_func_idx >= inst.lazy_jit.slot_states.len) return error.FunctionNotFound;
    const addr = try inst.lazy_jit.resolveLocalAddr(local_func_idx) orelse return error.CodeMappingFailed;
    const caller_vmctx: *VmCtx = @ptrFromInt(@as(usize, @intCast(caller_vmctx_raw)));
    const raw_result = invokeScalarCallable(addr, caller_vmctx, raw_args);
    return if (lowered_sig.result_types.len == 0) 0 else raw_result;
}

pub export fn wamrAotDispatchLazyLocalAot(
    ctx_opaque: *anyopaque,
    lowered_sig: *const host_trampolines.LoweredSig,
    local_func_idx: u32,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) callconv(.c) host_trampolines.DispatchResult {
    const inst: *AotInstance = @ptrCast(@alignCast(ctx_opaque));
    const raw_args = [_]u64{ a1, a2, a3, a4, a5, a6, a7, a8, a9 };
    const result = dispatchAotLazyLocal(
        inst,
        lowered_sig.*,
        local_func_idx,
        a0,
        raw_args[0..lowered_sig.param_types.len],
    ) catch |err| {
        return .{ .status = 1, .value = 0, .err_name = @errorName(err).ptr };
    };
    return .{ .status = 0, .value = result };
}

pub fn republishThreadContext(
    inst: *AotInstance,
    context: *execution_context.ThreadExecutionContext,
) void {
    const vmctx = &inst.vmctx;
    inst.lockCancellationContext();
    defer inst.unlockCancellationContext();
    const context_ptr = @intFromPtr(context);
    const wasi_ctx = if (context.process_state) |state|
        @intFromPtr(state.ptr)
    else
        0;
    publishCancellationContextLocked(
        inst,
        vmctx,
        context_ptr,
        wasi_ctx,
        context.cancellationGroupToken(),
    );
}

/// Pack a global's typed value into a raw 64-bit scalar/reference slot for the
/// flat globals storage. The tag determines the bit-cast; using `.value.i64`
/// would be UB when the active tag is `.f32` / `.f64`.
pub fn globalValueToI64(inst: *const AotInstance, v: types.Value) i64 {
    const r: i64 = switch (v) {
        .i32 => |x| @as(i64, @as(u32, @bitCast(x))),
        .i64 => |x| x,
        .f32 => |x| @as(i64, @as(u32, @bitCast(x))),
        .f64 => |x| @as(i64, @bitCast(x)),
        .funcref, .nonfuncref => |maybe| blk: {
            const idx = maybe orelse break :blk 0;
            if (idx >= inst.funcref_ptrs.len) break :blk 0;
            break :blk @as(i64, @bitCast(@as(u64, inst.funcref_ptrs[idx])));
        },
        // externref values are opaque host-supplied integer tags. The
        // wasm-spec test suite uses `(ref.extern 0)` as a non-null handle,
        // which collides with our convention that 0 == null. Encode as
        // `N + 1` so the value 0 becomes raw 1 and remains non-null when
        // passed through `ref.is_null`. The reverse decoding lives in
        // `globalValueFromI64` and the `ScalarResult` packing in
        // `callFuncScalar`.
        .externref, .nonexternref => |maybe| if (maybe) |n| @as(i64, @as(u32, n)) + 1 else 0,
        else => 0,
    };
    return r;
}

/// Unpack a raw 64-bit slot from globals_buf back into a typed Value,
/// preserving the active tag.
pub fn globalValueFromI64(inst: *const AotInstance, old: types.Value, raw: i64) types.Value {
    return switch (old) {
        .i32 => .{ .i32 = @bitCast(@as(u32, @truncate(@as(u64, @bitCast(raw))))) },
        .i64 => .{ .i64 = raw },
        .f32 => .{ .f32 = @bitCast(@as(u32, @truncate(@as(u64, @bitCast(raw))))) },
        .f64 => .{ .f64 = @bitCast(raw) },
        .funcref => blk: {
            const ptr: u64 = @bitCast(raw);
            const idx = funcPtrToIndex(inst, ptr);
            break :blk .{ .funcref = if (idx) |x| @as(u32, @truncate(x)) else null };
        },
        .nonfuncref => blk: {
            const ptr: u64 = @bitCast(raw);
            const idx = funcPtrToIndex(inst, ptr);
            break :blk .{ .nonfuncref = if (idx) |x| @as(u32, @truncate(x)) else null };
        },
        .externref => .{ .externref = if (raw == 0) null else @as(u32, @truncate(@as(u64, @bitCast(raw)) - 1)) },
        .nonexternref => .{ .nonexternref = if (raw == 0) null else @as(u32, @truncate(@as(u64, @bitCast(raw)) - 1)) },
        else => old,
    };
}

pub fn valueToRawBits(inst: *const AotInstance, pt: types.ValType, v: types.Value) ScalarCallError!u64 {
    return switch (pt) {
        .i32 => blk: {
            if (v != .i32) return error.InvalidArgType;
            break :blk @as(u64, @as(u32, @bitCast(v.i32)));
        },
        .i64 => blk: {
            if (v != .i64) return error.InvalidArgType;
            break :blk @as(u64, @bitCast(v.i64));
        },
        .f32 => blk: {
            if (v != .f32) return error.InvalidArgType;
            break :blk @as(u64, @as(u32, @bitCast(v.f32)));
        },
        .f64 => blk: {
            if (v != .f64) return error.InvalidArgType;
            break :blk @as(u64, @bitCast(v.f64));
        },
        // funcref in AOT is the native code pointer, not the wasm func
        // index. Translate the test-harness `.funcref = <idx>` form to
        // `@atomicLoad(usize, &inst.funcptrs[idx], .acquire)` so the callee can `call r11` it directly.
        .funcref => switch (v) {
            .funcref => |maybe| blk: {
                const idx = maybe orelse break :blk 0;
                if (idx >= inst.funcref_ptrs.len) return error.InvalidArgType;
                break :blk @as(u64, inst.funcref_ptrs[idx]);
            },
            .nonfuncref => |maybe| blk: {
                const idx = maybe orelse break :blk 0;
                if (idx >= inst.funcref_ptrs.len) return error.InvalidArgType;
                break :blk @as(u64, inst.funcref_ptrs[idx]);
            },
            else => error.InvalidArgType,
        },
        // externref is opaque in AOT; tests pass small integer tags (see
        // `globalValueToI64` for the +1 tagging that disambiguates 0 from
        // null) and expect the same value back unchanged.
        .externref => switch (v) {
            .externref => |maybe| if (maybe) |n| @as(u64, n) + 1 else 0,
            .nonexternref => |maybe| if (maybe) |n| @as(u64, n) + 1 else 0,
            else => error.InvalidArgType,
        },
        else => error.UnsupportedSignature,
    };
}

/// Reverse-lookup a funcref native pointer back to the wasm function index
/// so test-harness comparisons against `.funcref = N` work transparently.
/// Returns null if `ptr` is 0 (null funcref); returns the u64 ptr unchanged
/// when no matching function exists (will compare unequal to any index).
pub fn funcPtrToIndex(inst: *const AotInstance, ptr: u64) ?u64 {
    if (ptr == 0) return null;
    return if (resolveFuncref(inst, ptr)) |resolved| resolved.func_idx else ptr;
}

pub fn findFuncIndex(inst: *const AotInstance, ptr: u64) ?u32 {
    return function_refs.findIndex(inst, ptr);
}

pub const OwnedFuncref = function_refs.Owned(AotInstance);

pub fn resolveFuncref(inst: *const AotInstance, ptr: u64) ?OwnedFuncref {
    const resolved = function_refs.resolve(inst, ptr) orelse return null;
    return .{
        .inst = @ptrCast(@alignCast(resolved.owner)),
        .func_idx = resolved.func_idx,
    };
}

/// Call an AOT-compiled function by index with runtime-typed scalar args.
///
/// Supports up to 12 params and up to `MaxScalarResults` results of type
/// i32/i64/f32/f64/funcref/externref. Multi-value returns use the hidden
/// return pointer (HRP) ABI emitted by the x86_64 codegen: first result in
/// RAX, remaining stored via a caller-supplied buffer passed as an implicit
/// trailing arg after the wasm user params.
///
/// `results_out` must have capacity >= `result_types.len`. Returns a slice
/// into `results_out` with the decoded results. Wider or non-scalar
/// signatures return `error.UnsupportedSignature` and should be skipped by
/// the caller.
pub fn callFuncScalar(
    inst: *AotInstance,
    func_idx: u32,
    param_types: []const types.ValType,
    result_types: []const types.ValType,
    args: []const types.Value,
    results_out: []ScalarResult,
) ScalarCallError![]const ScalarResult {
    if (comptime !can_execute_native) return error.UnsupportedArchitecture;

    if (param_types.len != args.len) return error.ArgCountMismatch;
    if (param_types.len > MaxScalarArgs) return error.UnsupportedSignature;
    for (param_types) |pt| {
        if (!isScalarValType(pt)) return error.UnsupportedSignature;
    }
    for (result_types) |rt| {
        if (!isScalarValType(rt)) return error.UnsupportedSignature;
    }
    if (result_types.len > MaxScalarResults) return error.UnsupportedSignature;
    if (results_out.len < result_types.len) return error.UnsupportedSignature;
    if (functionTypeForIndex(inst.module, func_idx)) |declared|
        if (!declared.canBeCalledWith(param_types, result_types)) return error.UnsupportedSignature;

    // Multi-value returns require an extra HRP slot appended after user args.
    const needs_hrp = result_types.len > 1;
    const effective_args: usize = args.len + @as(usize, if (needs_hrp) 1 else 0);
    if (effective_args > MaxScalarArgs) return error.UnsupportedSignature;

    var raw: [MaxScalarArgs]u64 = @as([MaxScalarArgs]u64, @splat(0));
    for (args, param_types, 0..) |v, pt, i| {
        raw[i] = try valueToRawBits(inst, pt, v);
    }
    var hrp_buf: [MaxScalarResults - 1]u64 = @splat(0);
    if (needs_hrp) raw[args.len] = @intFromPtr(&hrp_buf);

    const ScalarCtx = struct {
        raw_args: []const u64,
        result: u64 = 0,
        fn invoke(addr: [*]const u8, vmctx: *VmCtx, ctx_ptr: *anyopaque) callconv(.c) void {
            const sc: *@This() = @ptrCast(@alignCast(ctx_ptr));
            sc.result = invokeScalarCallable(addr, vmctx, sc.raw_args);
        }
    };
    var sctx = ScalarCtx{ .raw_args = raw[0..effective_args] };
    const inst_after = try runGuardedAotCall(inst, func_idx, @ptrCast(&sctx), &ScalarCtx.invoke);
    if (result_types.len == 0) return results_out[0..0];

    results_out[0] = decodeScalarResult(inst_after, result_types[0], sctx.result);
    for (1..result_types.len) |i| {
        results_out[i] = decodeScalarResult(inst_after, result_types[i], hrp_buf[i - 1]);
    }
    return results_out[0..result_types.len];
}

/// Execute `invoke_fn(addr, vmctx, ctx)` under the full AOT execution guard:
/// lazy-JIT resolution, globals slab sync, guard-page range, Windows VEH, and POSIX trap_jmp.
/// The callback crosses a runtime ABI boundary and must use the platform C ABI;
/// Win64's nonvolatile register contract is stricter than Zig's internal ABI.
pub fn runGuardedAotCall(
    inst: *AotInstance,
    func_idx: u32,
    ctx: *anyopaque,
    invoke_fn: *const fn ([*]const u8, *VmCtx, *anyopaque) callconv(.c) void,
) RuntimeError!*AotInstance {
    if (comptime !can_execute_native) return error.UnsupportedArchitecture;
    const call_thread_context = execution_context.current() orelse &inst.thread_context;
    var execution_scope = call_thread_context.enter();
    defer execution_scope.deinit();

    // Resolve deferred local functions through main's per-slot lazy-JIT state
    // machine before falling back to an already-published callable address.
    const lazy_resolved_addr = try resolveDynamicLocalAddr(inst, func_idx);
    const addr = lazy_resolved_addr orelse (function_refs.callableAddress(inst, func_idx) orelse {
        if (inst.code_base == null) return error.CodeMappingFailed;
        return error.FunctionNotFound;
    });

    const vmctx_storage_addr = @intFromPtr(&inst.vmctx);
    globals_mod.beginCall(inst);
    defer globals_mod.endCall(inst);

    refreshVmCtxForInstance(inst);
    const vmctx: *VmCtx = @ptrFromInt(vmctx_storage_addr);
    const fuel_scope = try FuelCallScope.enter(inst, vmctx);
    defer fuel_scope.deinit();
    const vmctx_scope = VmCtxExecutionScope.enter(inst, call_thread_context);
    defer vmctx_scope.deinit();

    inst.last_trap_reason.store(@backingInt(TrapReason.unknown), .release);
    var aot_call_state = AotCallState{ .active_instance = inst };
    var backend_scope = call_thread_context.bindBackendContext(@ptrCast(&aot_call_state));
    defer backend_scope.deinit();
    const prev_guard_base = active_guard_base;
    const prev_guard_end = active_guard_end;
    const guard_range = computeGuardRange(inst);
    active_guard_base = guard_range.base;
    active_guard_end = guard_range.end;
    aot_call_state.guard_base = guard_range.base;
    aot_call_state.guard_end = guard_range.end;
    defer {
        active_guard_base = prev_guard_base;
        active_guard_end = prev_guard_end;
    }
    installTrapDecodeFrameFor(inst);
    if (comptime windows_trap_supported) {
        aot_call_state.trap_decode.mem_base = vmctx.memory_base;
        aot_call_state.trap_decode.mem_size = vmctx.memory_size;
        ensureVehInstalled();
        aot_call_state.trap_occurred.store(false, .seq_cst);
        aot_call_state.last_trap_code.store(0, .seq_cst);
        var guarantee: u32 = 16 * 1024;
        _ = SetThreadStackGuarantee(&guarantee);
        aot_call_state.trap_catching.store(true, .seq_cst);
        RtlCaptureContext(&aot_call_state.saved_ctx);
        if (aot_call_state.trap_occurred.load(.seq_cst)) return finishTrappedCall(inst, call_thread_context, &aot_call_state);
    }
    if (comptime posix_trap_supported) {
        ensurePosixTrapHandlerInstalled();
        aot_call_state.trap_occurred.store(false, .seq_cst);
        aot_call_state.trap_catching.store(true, .seq_cst);
        if (trap_jmp.capture(&aot_call_state.posix_trap_buf) != 0) return finishTrappedCall(inst, call_thread_context, &aot_call_state);
    }

    invoke_fn(addr, vmctx, ctx);
    nested_trap = null;

    if (comptime windows_trap_supported) aot_call_state.trap_catching.store(false, .seq_cst);
    if (comptime posix_trap_supported) aot_call_state.trap_catching.store(false, .seq_cst);
    const vmctx_after: *VmCtx = @ptrFromInt(vmctx_storage_addr);
    return @ptrFromInt(vmctx_after.instance_ptr);
}

/// Decode a raw 64-bit result slot into a typed ScalarResult.
fn decodeScalarResult(inst: *AotInstance, rt: types.ValType, raw_result: u64) ScalarResult {
    return switch (rt) {
        .i32 => ScalarResult{ .i32 = @bitCast(@as(u32, @truncate(raw_result))) },
        .i64 => ScalarResult{ .i64 = @bitCast(raw_result) },
        .f32 => ScalarResult{ .f32 = @bitCast(@as(u32, @truncate(raw_result))) },
        .f64 => ScalarResult{ .f64 = @bitCast(raw_result) },
        .funcref => ScalarResult{ .funcref = .{
            .raw = raw_result,
            .index = funcPtrToIndex(inst, raw_result),
        } },
        .externref => ScalarResult{ .externref = if (raw_result == 0) null else raw_result - 1 },
        else => unreachable,
    };
}

// ─── Host function resolution ───────────────────────────────────────────────

/// Resolve AOT host function adapters for each import in the module.
/// Returns a slice of optional function pointers indexed by import index.
fn resolveHostFunctions(
    module: *const aot_loader.AotModule,
    allocator: std.mem.Allocator,
) RuntimeError![]const ?*const anyopaque {
    return resolveHostFunctionsImpl(module, allocator, null, &.{});
}

fn resolveHostFunctionsWithOverrides(
    module: *const aot_loader.AotModule,
    allocator: std.mem.Allocator,
    overrides: []const ?*const anyopaque,
) RuntimeError![]?*const anyopaque {
    return resolveHostFunctionsImpl(module, allocator, null, overrides);
}

/// Resolve host functions with optional custom HostImports (comptime-typed).
pub fn resolveHostFunctionsWithHosts(
    module: *const aot_loader.AotModule,
    allocator: std.mem.Allocator,
    comptime HostImportsT: ?type,
) RuntimeError![]const ?*const anyopaque {
    return resolveHostFunctionsImpl(module, allocator, HostImportsT, &.{});
}

/// Whether a function can be imported with the type `declared`.
pub fn functionHasType(inst: *const AotInstance, func_idx: u32, declared: aot_loader.AotFuncType) bool {
    const actual = functionTypeForIndex(inst.module, func_idx) orelse return false;
    return actual.eql(&declared);
}

fn resolveHostFunctionsImpl(
    module: *const aot_loader.AotModule,
    allocator: std.mem.Allocator,
    comptime HostImportsT: ?type,
    overrides: []const ?*const anyopaque,
) RuntimeError![]?*const anyopaque {
    if (module.import_function_count == 0) return &.{};

    const host_fns = allocator.alloc(?*const anyopaque, module.import_function_count) catch
        return error.OutOfMemory;
    errdefer allocator.free(host_fns);
    @memset(host_fns, null);

    var func_idx: u32 = 0;
    for (module.imports) |imp| {
        if (imp.kind == .function) {
            if (func_idx < module.import_function_count) {
                // Layer 0: caller-supplied per-import override (#662 Phase C
                // cross-instance fn imports + trap-on-call stubs).
                if (func_idx < overrides.len) {
                    if (overrides[func_idx]) |entry| host_fns[func_idx] = entry;
                }
                // Layer 1: custom HostImports (comptime-resolved)
                if (host_fns[func_idx] == null) {
                    if (HostImportsT) |HI| {
                        if (HI.resolve(imp.module_name, imp.field_name)) |entry| {
                            if (importedFuncType(module, imp)) |ty| {
                                if (entry.signature.eql(ty)) host_fns[func_idx] = entry.aot_fn;
                            }
                        }
                    }
                }
                // Layer 2: WASI / spectest (only if not already resolved)
                if (host_fns[func_idx] == null)
                    host_fns[func_idx] = resolveHostImport(module, imp) catch null;
            }
            func_idx += 1;
        }
    }

    return host_fns;
}

fn resolveHostImport(module: *const aot_loader.AotModule, import: aot_loader.AotImportDesc) host_signatures.ImportError!*const anyopaque {
    const func_type = importedFuncType(module, import) orelse return error.IncompatibleImportType;
    return host_bridge.resolveImport(import.module_name, import.field_name, func_type);
}

fn importedFuncType(module: *const aot_loader.AotModule, import: aot_loader.AotImportDesc) ?aot_loader.AotFuncType {
    return if (import.func_type_idx < module.func_types.len) module.func_types[import.func_type_idx] else null;
}

/// The first import of `inst` that nothing was linked to. Calling such a function
/// traps; for a memory, table, global or tag the instance has made one of its own.
/// A caller that has no more imports to add should refuse to run the module.
pub fn firstUnresolvedImport(inst: *const AotInstance) ?host_signatures.UnresolvedImport {
    var next: std.EnumArray(types.ExternalKind, usize) = .initFill(0);
    for (inst.module.imports) |import| {
        const slot = next.get(import.kind);
        next.set(import.kind, slot + 1);
        const unresolved = switch (import.kind) {
            .function => slot < inst.host_functions.len and inst.unresolved_imports.contains(inst.host_functions[slot]),
            .table => inst.tables_owned[slot],
            // WASI threads import their shared memory, and the host creates it.
            .memory => inst.memories_owned[slot] and !inst.module.imported_memories[slot].is_shared,
            .global => inst.globals_owned[slot],
            .tag => inst.tags_owned[slot],
        };
        if (!unresolved) continue;
        if (import.kind == .function) _ = resolveHostImport(inst.module, import) catch |err| return .of(import, err);
        return .of(import, error.UnknownImport);
    }
    return null;
}

// ─── Allocation helpers ─────────────────────────────────────────────────────

const MemoriesAllocation = struct {
    memories: []*types.MemoryInstance,
    owned: []bool,
};

/// Allocate the memory slots for an instance. Imported memory slots are
/// kept at the **front** of `memories` (so `memories[0]` still aliases the
/// active linear memory the way `VmCtx.memory_base` wiring expects).
/// Slots with a non-null entry in `imported_memory_overrides` are borrowed
/// from the exporting sibling (retain()'d until destroy); everything else
/// (and unoverriden imports) is locally allocated.
fn allocateMemories(
    module: *const aot_loader.AotModule,
    allocator: std.mem.Allocator,
    imported_memory_overrides: []const ?*types.MemoryInstance,
    max_memory_pages: ?u32,
) RuntimeError!MemoriesAllocation {
    const imported = module.importedMemories();
    const total_count = imported.len + module.memories.len;
    if (total_count == 0) return .{ .memories = &.{}, .owned = &.{} };

    const memories = allocator.alloc(*types.MemoryInstance, total_count) catch return error.OutOfMemory;
    errdefer allocator.free(memories);
    const owned = allocator.alloc(bool, total_count) catch return error.OutOfMemory;
    errdefer allocator.free(owned);
    @memset(owned, false);

    var initialized: usize = 0;
    errdefer {
        for (0..initialized) |i| memories[i].release(allocator);
    }

    for (imported, 0..) |desc, i| {
        if (i < imported_memory_overrides.len) {
            if (imported_memory_overrides[i]) |override| {
                if (max_memory_pages) |cap| {
                    if (override.pageCount() > cap) return error.MemoryLimitExceeded;
                }
                if (!type_digest.memoryMatches(override, desc.memoryType())) return error.IncompatibleImport;
                @constCast(override).retain();
                memories[i] = override;
                initialized += 1;
                continue;
            }
        }
        const mem_type = types.MemoryType{
            .limits = .{
                .min = desc.min,
                .max = if (desc.max) |max| @as(u64, max) else null,
            },
            .is_memory64 = desc.is64,
            .is_shared = desc.is_shared,
        };
        memories[i] = try allocateOneMemory(mem_type, allocator, max_memory_pages);
        owned[i] = true;
        initialized += 1;
    }

    for (module.memories, 0..) |mem_type, local_i| {
        const i = imported.len + local_i;
        memories[i] = try allocateOneMemory(mem_type, allocator, max_memory_pages);
        owned[i] = true;
        initialized += 1;
    }

    return .{ .memories = memories, .owned = owned };
}

fn allocateOneMemory(mem_type: types.MemoryType, allocator: std.mem.Allocator, max_memory_pages: ?u32) RuntimeError!*types.MemoryInstance {
    if (mem_type.is_shared) {
        var effective_type = mem_type;
        if (max_memory_pages) |cap| {
            if (effective_type.limits.min > cap) return error.MemoryLimitExceeded;
            if (effective_type.limits.max) |m| effective_type.limits.max = @min(m, @as(u64, cap));
        }
        return types.MemoryInstance.createShared(effective_type, allocator) catch
            return error.OutOfMemory;
    }

    const type_cap = @import("../common/memory_limits.zig").maxPages(mem_type);
    const page_cap = @min(max_memory_pages orelse type_cap, type_cap);
    if (mem_type.limits.min > page_cap) return error.MemoryLimitExceeded;
    const initial_pages: u32 = @intCast(mem_type.limits.min);
    const max_pages: u32 = @intCast(@min(mem_type.limits.max orelse page_cap, page_cap));

    // Prefer stable-address backing on platforms that support it (#752).
    // Reserving `max_pages * 64 KiB` of virtual address space up front
    // means `memory.grow` only `mprotect`s additional pages — the
    // `data.ptr` never moves. This keeps any external aliases into
    // this memory valid across grows, including SpiderMonkey/
    // StarlingMonkey "external string" char pointers that
    // componentize-js wraps around canon-lifted strings. Falls back to
    // the allocator-realloc path if reservation isn't supported on the
    // host (Windows for now) or the reservation fails.
    if (types.MemoryInstance.createReserved(mem_type, initial_pages, max_pages, allocator)) |mem| {
        return mem;
    }

    // Fallback: legacy allocator-backed memory. Pre-size to a reasonable
    // chunk so the first few `memory.grow` calls hit the no-op path
    // (still copies via `allocator.realloc` once the cap is exceeded).
    // `data.len` intentionally tracks the *allocated* capacity, not
    // `current_pages * page_size` — `MemoryInstance.grow` keys its
    // "do we need to realloc?" check on `data.len`.
    const alloc_pages = @min(max_pages, @max(initial_pages, 256));
    const size = @as(usize, alloc_pages) * types.MemoryInstance.page_size;
    const data = allocator.alloc(u8, size) catch return error.OutOfMemory;
    @memset(data, 0);
    const mem = allocator.create(types.MemoryInstance) catch {
        allocator.free(data);
        return error.OutOfMemory;
    };
    mem.* = .{
        .memory_type = mem_type,
        .data = data,
        .current_pages = initial_pages,
        .max_pages = max_pages,
    };
    return mem;
}

const TablesAllocation = struct {
    tables: []*types.TableInstance,
    owned: []bool,
};

fn allocateTables(
    module: *const aot_loader.AotModule,
    allocator: std.mem.Allocator,
    imported_table_overrides: []const ?*types.TableInstance,
    max_table_elements: ?u32,
) RuntimeError!TablesAllocation {
    const imported = module.importedTables();
    const total_count = imported.len + module.tables.len;
    if (total_count == 0) return .{ .tables = &.{}, .owned = &.{} };

    const tables = allocator.alloc(*types.TableInstance, total_count) catch return error.OutOfMemory;
    errdefer allocator.free(tables);
    const owned = allocator.alloc(bool, total_count) catch return error.OutOfMemory;
    errdefer allocator.free(owned);
    @memset(owned, false);

    var initialized: usize = 0;
    errdefer {
        for (0..initialized) |i| tables[i].release(allocator);
    }

    for (imported, 0..) |desc, i| {
        if (i < imported_table_overrides.len) {
            if (imported_table_overrides[i]) |override| {
                if (max_table_elements) |cap| {
                    if (override.elements.len > cap) return error.TableLimitExceeded;
                }
                if (!type_digest.tableMatches(override, desc.tableType(), module.referenceDigest(.table, i))) return error.IncompatibleImport;
                @constCast(override).retain();
                tables[i] = override;
                initialized += 1;
                continue;
            }
        }

        const table_type = types.TableType{
            .elem_type = desc.elem_type,
            .limits = .{
                .min = desc.min,
                .max = if (desc.max) |max| @as(u64, max) else null,
            },
        };
        if (max_table_elements) |cap| {
            if (table_type.limits.min > cap) return error.TableLimitExceeded;
        }
        const elements = allocator.alloc(types.TableElement, table_type.limits.min) catch return error.TableAllocationFailed;
        for (elements) |*e| e.* = types.TableElement.nullForType(table_type.elem_type);
        const tbl = allocator.create(types.TableInstance) catch {
            allocator.free(elements);
            return error.TableAllocationFailed;
        };
        tbl.* = .{ .table_type = table_type, .reference = module.referenceDigest(.table, i), .elements = elements, .host_max_elements = max_table_elements };
        tables[i] = tbl;
        owned[i] = true;
        initialized += 1;
    }

    for (module.tables, 0..) |table_type, local_i| {
        const i = imported.len + local_i;
        if (max_table_elements) |cap| {
            if (table_type.limits.min > cap) return error.TableLimitExceeded;
        }
        const elements = allocator.alloc(types.TableElement, table_type.limits.min) catch return error.TableAllocationFailed;
        for (elements) |*e| e.* = types.TableElement.nullForType(table_type.elem_type);
        const tbl = allocator.create(types.TableInstance) catch {
            allocator.free(elements);
            return error.TableAllocationFailed;
        };
        tbl.* = .{ .table_type = table_type, .reference = module.referenceDigest(.table, i), .elements = elements, .host_max_elements = max_table_elements };
        tables[i] = tbl;
        owned[i] = true;
        initialized += 1;
    }

    return .{ .tables = tables, .owned = owned };
}

fn computeGlobalLayout(module: *const aot_loader.AotModule, allocator: std.mem.Allocator) error{OutOfMemory}!global_slots.Layout {
    const Globals = struct {
        imported: []const aot_loader.ImportedGlobalDesc,
        defined: []const aot_loader.AotGlobalInit,

        pub fn at(self: @This(), i: usize) global_slots.Global {
            if (i < self.imported.len) return .{ .type = self.imported[i].val_type, .mutable = self.imported[i].mutable, .imported = true };
            const init = self.defined[i - self.imported.len];
            return .{ .type = @fromBackingInt(@intCast(init.val_type)), .mutable = init.mutability != 0, .imported = false };
        }
    };
    const globals = Globals{ .imported = module.importedGlobals(), .defined = module.global_inits };
    return global_slots.layout(globals, globals.imported.len + globals.defined.len, module.exports, allocator);
}

/// Allocate the wasm-flat `[]*GlobalInstance` slice for an AOT instance.
///
/// Imported globals come first (matching codegen's wasm-flat indexing
/// established in `frontend.zig`); for each imported slot we either
/// borrow the override's `GlobalInstance` (retained) or, when no override
/// is provided, allocate a fresh zero-valued local stand-in. Locally
/// defined globals follow, materialised from `module.global_inits`.
///
/// The returned `GlobalsAllocation.owned[i]` is true exactly when this
/// instance allocated `globals[i]` itself (and therefore must release it
/// in `destroy`). Borrowed import slots leave `owned[i] = false` so the
/// exporting sibling retains lifetime ownership.
const GlobalsAllocation = struct {
    globals: []*types.GlobalInstance,
    owned: []bool,
};

fn allocateGlobals(
    module: *const aot_loader.AotModule,
    imported_global_overrides: []const ?*types.GlobalInstance,
    slots: []const GlobalSlot,
    storage: *types.GlobalStorage,
    allocator: std.mem.Allocator,
) RuntimeError!GlobalsAllocation {
    const imports = module.importedGlobals();
    const total = imports.len + module.global_inits.len;
    if (total == 0) return .{ .globals = &.{}, .owned = &.{} };

    const globals = allocator.alloc(*types.GlobalInstance, total) catch return error.OutOfMemory;
    errdefer allocator.free(globals);
    const owned = allocator.alloc(bool, total) catch return error.OutOfMemory;
    errdefer allocator.free(owned);

    var initialized: usize = 0;
    errdefer {
        for (globals[0..initialized]) |global| global.release(allocator);
    }

    for (imports, 0..) |imp, i| {
        if (imported_global_overrides.len > i and imported_global_overrides[i] != null) {
            const shared = imported_global_overrides[i].?;
            const declared: types.GlobalType = .{ .val_type = imp.val_type, .mutability = if (imp.mutable) .mutable else .immutable };
            if (!type_digest.globalMatches(shared, declared, module.referenceDigest(.global, i))) return error.IncompatibleImport;
            shared.retain();
            // The exporter's own GlobalInstance, which has the value for all. (#660)
            globals[i] = shared;
            owned[i] = false;
        } else {
            const g = allocator.create(types.GlobalInstance) catch return error.OutOfMemory;
            g.* = .{
                .global_type = .{
                    .val_type = imp.val_type,
                    .mutability = if (imp.mutable) .mutable else .immutable,
                },
                .reference = module.referenceDigest(.global, i),
                .value = defaultGlobalZero(imp.val_type),
                .owned = true,
            };
            globals[i] = g;
            owned[i] = true;
        }
        initialized += 1;
    }

    for (module.global_inits, 0..) |ginit, i| {
        const slot = imports.len + i;
        const vt: types.ValType = @fromBackingInt(@intCast(ginit.val_type));
        // Tag the stored Value per the declared val_type so later
        // packing/unpacking through globals_buf preserves ref types
        // (funcref idx ↔ native ptr conversion happens in
        // globalValueToI64 / globalValueFromI64).
        const val: types.Value = if (ginit.source) |source| linked: {
            const value = source.evaluate(globals[0..slot]) orelse return error.InvalidGlobalInitializer;
            break :linked convertGlobalValue(value, vt) orelse return error.InvalidGlobalInitializer;
        } else switch (vt) {
            .i32 => .{ .i32 = @as(i32, @truncate(ginit.init_i64)) },
            .i64 => .{ .i64 = ginit.init_i64 },
            .f32 => .{ .f32 = @bitCast(@as(u32, @truncate(@as(u64, @bitCast(ginit.init_i64))))) },
            .f64 => .{ .f64 = @bitCast(ginit.init_i64) },
            .v128 => .{ .v128 = ginit.init_v128 },
            .funcref => .{ .funcref = if (ginit.init_i64 == 0) null else @as(u32, @truncate(@as(u64, @bitCast(ginit.init_i64)) - 1)) },
            .nonfuncref => .{ .nonfuncref = if (ginit.init_i64 == 0) null else @as(u32, @truncate(@as(u64, @bitCast(ginit.init_i64)) - 1)) },
            .externref => .{ .externref = if (ginit.init_i64 == 0) null else @as(u32, @truncate(@as(u64, @bitCast(ginit.init_i64)) - 1)) },
            .nonexternref => .{ .nonexternref = if (ginit.init_i64 == 0) null else @as(u32, @truncate(@as(u64, @bitCast(ginit.init_i64)) - 1)) },
            else => .{ .i64 = ginit.init_i64 },
        };
        const supertypes = try module.supertypes(allocator, slot);
        errdefer allocator.free(supertypes);
        const g = try globals_mod.create(slots[slot], storage, allocator);
        g.* = .{
            .global_type = .{
                .val_type = vt,
                .mutability = if (ginit.mutability != 0) .mutable else .immutable,
            },
            .reference = module.referenceDigest(.global, slot),
            .supertypes = supertypes,
            .value = val,
            .storage = if (slots[slot].kind == .exported) storage else null,
        };
        globals[slot] = g;
        owned[slot] = true;
        initialized += 1;
    }

    return .{ .globals = globals, .owned = owned };
}

/// The value of a global of one type as the initial value of one of another type.
fn convertGlobalValue(value: types.Value, vt: types.ValType) ?types.Value {
    if (std.meta.activeTag(value) == vt) return value;
    const handle = switch (value) {
        .externref, .nonexternref => |handle| handle,
        else => return null,
    };
    return switch (vt) {
        .externref => .{ .externref = handle },
        .nonexternref => if (handle != null) .{ .nonexternref = handle } else null,
        else => null,
    };
}

fn defaultGlobalZero(vt: types.ValType) types.Value {
    return switch (vt) {
        .i32 => .{ .i32 = 0 },
        .i64 => .{ .i64 = 0 },
        .f32 => .{ .f32 = 0 },
        .f64 => .{ .f64 = 0 },
        .v128 => .{ .v128 = 0 },
        .funcref => .{ .funcref = null },
        .nonfuncref => .{ .nonfuncref = null },
        .externref => .{ .externref = null },
        .nonexternref => .{ .nonexternref = null },
        else => .{ .i64 = 0 },
    };
}

fn freeMemories(memories: []*types.MemoryInstance, owned: []bool, allocator: std.mem.Allocator) void {
    std.debug.assert(owned.len == 0 or owned.len == memories.len);
    for (memories) |m| {
        m.release(allocator);
    }
    if (memories.len > 0) allocator.free(memories);
    if (owned.len > 0) allocator.free(owned);
}

fn freeTables(tables: []*types.TableInstance, owned: []bool, allocator: std.mem.Allocator) void {
    std.debug.assert(owned.len == 0 or owned.len == tables.len);
    for (tables) |t| {
        t.release(allocator);
    }
    if (tables.len > 0) allocator.free(tables);
    if (owned.len > 0) allocator.free(owned);
}

fn freeGlobals(globals: []*types.GlobalInstance, owned: []bool, allocator: std.mem.Allocator) void {
    std.debug.assert(owned.len == 0 or owned.len == globals.len);
    for (globals) |global| global.release(allocator);
    if (globals.len > 0) allocator.free(globals);
    if (owned.len > 0) allocator.free(owned);
}

// ─── Tags (#672) ────────────────────────────────────────────────────────────

const TagsAllocation = struct {
    tags: []*types.TagInstance,
    owned: []bool,
};

/// Allocate (or borrow) `TagInstance`s for every imported + declared tag.
/// `imported_tag_overrides[i]` (if non-null) borrows a sibling instance's
/// tag for `module.importedTags()[i]`; otherwise a fresh `TagInstance` is
/// synthesized so the slot is well-formed even with no exporter wired.
/// Local (declared) tag arity is read from `module.func_types[type_idx]`.
fn allocateTags(
    module: *const aot_loader.AotModule,
    imported_tag_overrides: []const ?*types.TagInstance,
    allocator: std.mem.Allocator,
) RuntimeError!TagsAllocation {
    const import_tags = module.importedTags();
    const total = import_tags.len + module.tag_types.len;
    if (total == 0) return .{ .tags = &.{}, .owned = &.{} };

    const tags = allocator.alloc(*types.TagInstance, total) catch return error.OutOfMemory;
    errdefer allocator.free(tags);
    const owned = allocator.alloc(bool, total) catch return error.OutOfMemory;
    errdefer allocator.free(owned);

    // Synthesize a placeholder for failure paths so freeTags can iterate
    // before any real allocation has happened.
    var created: usize = 0;
    errdefer for (tags[0..created], owned[0..created]) |t, o| {
        if (o) allocator.destroy(t);
    };

    for (import_tags, 0..) |imp_desc, i| {
        if (i < imported_tag_overrides.len) {
            if (imported_tag_overrides[i]) |borrowed| {
                if (!type_digest.eql(borrowed.parameters, module.tagParameters(imp_desc.type_idx))) return error.IncompatibleImport;
                tags[i] = borrowed;
                owned[i] = false;
                created += 1;
                continue;
            }
        }
        // No override → synthesize a local placeholder with the declared
        // import's arity. Cross-instance identity is resolved later
        // (commit 6, closes #670).
        const arity = arityForTypeIdx(module, imp_desc.type_idx);
        const t = allocator.create(types.TagInstance) catch return error.OutOfMemory;
        t.* = .{ .param_arity = arity, .parameters = module.tagParameters(imp_desc.type_idx) };
        tags[i] = t;
        owned[i] = true;
        created += 1;
    }

    for (module.tag_types, 0..) |type_idx, j| {
        const slot = import_tags.len + j;
        const t = allocator.create(types.TagInstance) catch return error.OutOfMemory;
        t.* = .{ .param_arity = arityForTypeIdx(module, type_idx), .parameters = module.tagParameters(type_idx) };
        tags[slot] = t;
        owned[slot] = true;
        created += 1;
    }

    return .{ .tags = tags, .owned = owned };
}

fn arityForTypeIdx(module: *const aot_loader.AotModule, type_idx: u32) u32 {
    if (type_idx >= module.func_types.len) return 0;
    return @intCast(module.func_types[type_idx].params.len);
}

fn freeTags(tags: []*types.TagInstance, owned: []bool, allocator: std.mem.Allocator) void {
    std.debug.assert(owned.len == 0 or owned.len == tags.len);
    for (tags, 0..) |t, i| {
        if (owned.len == 0 or owned[i]) allocator.destroy(t);
    }
    if (tags.len > 0) allocator.free(tags);
    if (owned.len > 0) allocator.free(owned);
}

// ─── Tests ──────────────────────────────────────────────────────────────────

test "core resource AOT global rollback releases borrowed override" {
    const allocator = std.testing.allocator;
    const shared = try allocator.create(types.GlobalInstance);
    shared.* = .{
        .global_type = .{ .val_type = .i32, .mutability = .mutable },
        .value = .{ .i32 = 9 },
    };
    defer shared.release(allocator);

    const imports = [_]aot_loader.ImportedGlobalDesc{.{
        .module_name = "env",
        .name = "g",
        .val_type = .i32,
        .mutable = true,
    }};
    const locals = [_]aot_loader.AotGlobalInit{.{
        .val_type = @backingInt(types.ValType.i32),
        .mutability = 1,
        .init_i64 = 1,
    }};
    var module = aot_loader.AotModule{
        .imported_globals = &imports,
        .global_inits = &locals,
    };
    const overrides = [_]?*types.GlobalInstance{shared};
    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 2 });
    const storage = try types.GlobalStorage.create(allocator, 16);
    defer storage.release(allocator);

    try std.testing.expectError(
        error.OutOfMemory,
        allocateGlobals(&module, &overrides, &.{ .private(0), .private(8) }, storage, failing.allocator()),
    );
    try std.testing.expectEqual(@as(usize, 1), shared.referenceCount());
}

test "instantiate resolves configured AOT thread-spawn imports" {
    if (comptime !config.lib_wasi_threads) return error.SkipZigTest;

    const imports = [_]aot_loader.AotImportDesc{.{
        .module_name = "wasi",
        .field_name = "thread-spawn",
        .kind = .function,
    }};
    const module = aot_loader.AotModule{
        .imports = &imports,
        .import_function_count = 1,
        .func_types = &.{.{ .params = &.{.i32}, .results = &.{.i32} }},
    };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);
    try std.testing.expectEqual(null, firstUnresolvedImport(inst));
}

test "instantiate: empty module" {
    const module = aot_loader.AotModule{};
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectEqual(@as(usize, 0), inst.memories.len);
    try std.testing.expectEqual(@as(usize, 0), inst.tables.len);
    try std.testing.expectEqual(@as(usize, 0), inst.globals.len);
    try std.testing.expectEqual(@as(?[*]const u8, null), inst.code_base);
}

test "globals storage packs v128 globals on 16-byte aligned offsets" {
    const inits = [_]aot_loader.AotGlobalInit{
        .{ .val_type = @backingInt(types.ValType.i32), .mutability = 0, .init_i64 = 5 },
        .{ .val_type = @backingInt(types.ValType.v128), .mutability = 1, .init_v128 = 0x0011_2233_4455_6677_8899_AABB_CCDD_EEFF },
        .{ .val_type = @backingInt(types.ValType.i64), .mutability = 0, .init_i64 = 9 },
    };
    const module = aot_loader.AotModule{ .global_inits = &inits };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    for (inst.global_offsets, [_]u32{ 0, 16, 32 }) |slot, offset| try std.testing.expectEqual(GlobalSlot.private(offset), slot);
    try std.testing.expectEqual(@as(usize, 3), inst.globals_storage.len);
    const storage = std.mem.sliceAsBytes(inst.globals_storage);

    try std.testing.expectEqual(@as(i64, 5), std.mem.readInt(i64, storage[0..8], .little));
    try std.testing.expectEqual(inits[1].init_v128, std.mem.readInt(u128, storage[16..][0..16], .little));
    try std.testing.expectEqual(@as(i64, 9), std.mem.readInt(i64, storage[32..][0..8], .little));

    const updated: u128 = 0xFFEEDDCC_BBAA9988_77665544_33221100;
    std.mem.writeInt(u128, storage[16..][0..16], updated, .little);
    try std.testing.expectEqual(updated, globals_mod.get(inst, 1).v128);
}

test "findExportFunc: returns null for missing export" {
    const module = aot_loader.AotModule{};
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectEqual(@as(?u32, null), findExportFunc(inst, "nonexistent"));
}

test "#672: instantiate allocates TagInstance for declared tags" {
    // A module declaring two tags with different param-arity should
    // surface `inst.tags` parallel to `module.tag_types`, with each
    // entry's `param_arity` taken from `module.func_types[type_idx]`.
    const params0 = [_]types.ValType{ .i32, .i32 };
    const params1 = [_]types.ValType{.i64};
    const ftypes = [_]aot_loader.AotFuncType{
        .{ .params = &params0, .results = &.{} },
        .{ .params = &params1, .results = &.{} },
    };
    const tags = [_]u32{ 0, 1 };
    const module = aot_loader.AotModule{
        .func_types = &ftypes,
        .tag_types = &tags,
    };

    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectEqual(@as(usize, 2), inst.tags.len);
    try std.testing.expectEqual(@as(usize, 2), inst.tags_owned.len);
    try std.testing.expect(inst.tags_owned[0]);
    try std.testing.expect(inst.tags_owned[1]);
    try std.testing.expectEqual(@as(u32, 2), inst.tags[0].param_arity);
    try std.testing.expectEqual(@as(u32, 1), inst.tags[1].param_arity);
}

test "#672: instantiate borrows imported tag overrides" {
    // An imported tag whose `imported_tag_overrides[i]` is non-null
    // should borrow that `*TagInstance` rather than synthesizing a fresh
    // one; the borrowed entry must NOT be freed on destroy.
    const params = [_]types.ValType{.i32};
    const ftypes = [_]aot_loader.AotFuncType{
        .{ .params = &params, .results = &.{} },
    };
    const imported = [_]aot_loader.ImportedTagDesc{
        .{ .module_name = "env", .name = "exn", .type_idx = 0 },
    };
    const module = aot_loader.AotModule{
        .func_types = &ftypes,
        .imported_tags = &imported,
    };

    // Stand-in exporter tag — allocated by the test, not by the runtime.
    const exporter_tag = try std.testing.allocator.create(types.TagInstance);
    defer std.testing.allocator.destroy(exporter_tag);
    exporter_tag.* = .{ .param_arity = 1, .parameters = module.tagParameters(0) };

    const overrides = [_]?*types.TagInstance{exporter_tag};
    const inst = try instantiateWithOverrides(
        &module,
        std.testing.allocator,
        &.{},
        &.{},
        &.{},
        &.{},
        &overrides,
    );
    defer destroy(inst);

    try std.testing.expectEqual(@as(usize, 1), inst.tags.len);
    try std.testing.expectEqual(exporter_tag, inst.tags[0]);
    try std.testing.expect(!inst.tags_owned[0]);
}

test "findExportFunc: finds exported function" {
    const exports = [_]types.ExportDesc{
        .{ .name = "memory", .kind = .memory, .index = 0 },
        .{ .name = "_start", .kind = .function, .index = 3 },
    };
    const module = aot_loader.AotModule{ .exports = &exports };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectEqual(@as(?u32, 3), findExportFunc(inst, "_start"));
    try std.testing.expectEqual(@as(?u32, null), findExportFunc(inst, "missing"));
}

test "destroy: cleans up without leaks" {
    const module = aot_loader.AotModule{};
    const inst = try instantiate(&module, std.testing.allocator);
    destroy(inst);
    // If the testing allocator doesn't report leaks, we're good.
}

test "instantiate: module with memory" {
    const mem_types = [_]types.MemoryType{
        .{ .limits = .{ .min = 1, .max = 4 } },
    };
    const module = aot_loader.AotModule{ .memories = &mem_types };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectEqual(@as(usize, 1), inst.memories.len);
    try std.testing.expectEqual(@as(u32, 1), inst.memories[0].current_pages);
    try std.testing.expectEqual(@as(u32, 4), inst.memories[0].max_pages);
    // `data.len` tracks the currently-committed window. With the
    // stable-address (mmap-reserved) backing introduced for #752,
    // that is `current_pages * page_size`; with the legacy
    // allocator-realloc fallback it is the pre-allocated capacity
    // (`alloc_pages * page_size`, ≥ `current_pages * page_size`).
    // Either way, the slice must cover at least the logical
    // current-pages range.
    try std.testing.expect(
        inst.memories[0].data.len >= @as(usize, 1) * types.MemoryInstance.page_size,
    );
    try std.testing.expect(
        inst.memories[0].data.len <= @as(usize, 4) * types.MemoryInstance.page_size,
    );
}

test "memory.grow propagates to cross-instance AOT memory subscribers" {
    const mem_types = [_]types.MemoryType{
        .{ .limits = .{ .min = 1, .max = 4 } },
    };
    const exporter_module = aot_loader.AotModule{ .memories = &mem_types };
    const exporter = try instantiate(&exporter_module, std.testing.allocator);
    defer destroy(exporter);

    const imported_mems = [_]aot_loader.ImportedMemoryDesc{
        .{ .module_name = "exporter", .name = "memory", .min = 1, .max = 4 },
    };
    const importer_module = aot_loader.AotModule{ .imported_memories = &imported_mems };
    const memory_overrides = [_]?*types.MemoryInstance{exporter.memories[0]};
    const importer = try instantiateWithOverrides(&importer_module, std.testing.allocator, &.{}, &memory_overrides, &.{}, &.{}, &.{});
    defer destroy(importer);

    try std.testing.expectEqual(exporter.memories[0], importer.memories[0]);
    try std.testing.expectEqual(@as(usize, 2), exporter.memories[0].vmctx_subscribers.items.len);

    try std.testing.expectEqual(@as(i32, 1), memGrowHelper(&exporter.vmctx, 1));
    try std.testing.expectEqual(@as(u32, 2), exporter.vmctx.memory_pages);
    try std.testing.expectEqual(@as(u32, 2), importer.vmctx.memory_pages);
    try std.testing.expectEqual(@as(usize, 2 * types.MemoryInstance.page_size), importer.vmctx.memory_size);

    const grown_offset = types.MemoryInstance.page_size;
    const importer_mem: [*]u8 = @ptrFromInt(importer.vmctx.memory_base);
    try std.testing.expectEqual(@as(u8, 0), importer_mem[grown_offset]);
    importer_mem[grown_offset] = 0x5A;

    const exporter_mem: [*]u8 = @ptrFromInt(exporter.vmctx.memory_base);
    try std.testing.expectEqual(@as(u8, 0x5A), exporter_mem[grown_offset]);

    try std.testing.expectEqual(@as(i32, 2), memGrowHelper(&importer.vmctx, 1));
    try std.testing.expectEqual(@as(u32, 3), exporter.vmctx.memory_pages);
    try std.testing.expectEqual(@as(u32, 3), importer.vmctx.memory_pages);
}

test "instantiate: module with table" {
    const tbl_types = [_]types.TableType{
        .{ .elem_type = .funcref, .limits = .{ .min = 10, .max = 100 } },
    };
    const module = aot_loader.AotModule{ .tables = &tbl_types };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectEqual(@as(usize, 1), inst.tables.len);
    try std.testing.expectEqual(@as(usize, 10), inst.tables[0].elements.len);
    // All elements should be null-initialized
    for (inst.tables[0].elements) |elem| {
        try std.testing.expect(elem.isNull());
    }
}

test "#660 item 4: borrowed memory overrides are retained until importer destroy" {
    const mem_types = [_]types.MemoryType{
        .{ .limits = .{ .min = 1, .max = 4 } },
    };
    const data = [_]u8{0xa5};
    const data_segments = [_]aot_loader.AotDataSegment{
        .{
            .memory_idx = 0,
            .offset = .{ .constant = 7 },
            .data = &data,
        },
    };
    const exporter_module = aot_loader.AotModule{
        .memories = &mem_types,
        .data_segments = &data_segments,
    };
    const imported = [_]aot_loader.ImportedMemoryDesc{
        .{ .module_name = "env", .name = "mem", .min = 1, .max = 4 },
    };
    const importer_data = [_]u8{0x5a};
    const importer_segments = [_]aot_loader.AotDataSegment{
        .{
            .memory_idx = 0,
            .offset = .{ .constant = 8 },
            .data = &importer_data,
        },
    };
    const importer_module = aot_loader.AotModule{
        .imported_memories = &imported,
        .data_segments = &importer_segments,
    };

    const exporter_inst = try instantiate(&exporter_module, std.testing.allocator);
    defer destroy(exporter_inst);
    try mapCodeExecutable(exporter_inst);
    try std.testing.expectEqual(@as(usize, 1), exporter_inst.memories[0].referenceCount());
    try std.testing.expectEqual(@as(u8, 0xa5), exporter_inst.memories[0].data[7]);

    const overrides = [_]?*types.MemoryInstance{exporter_inst.memories[0]};
    const importer_inst = try instantiateWithOverrides(&importer_module, std.testing.allocator, &.{}, &overrides, &.{}, &.{}, &.{});
    try std.testing.expectEqual(exporter_inst.memories[0], importer_inst.memories[0]);
    try std.testing.expect(!importer_inst.memories_owned[0]);
    try std.testing.expectEqual(@as(usize, 2), exporter_inst.memories[0].referenceCount());
    try mapCodeExecutable(importer_inst);
    try std.testing.expectEqual(@as(u8, 0x5a), exporter_inst.memories[0].data[8]);

    destroy(importer_inst);
    try std.testing.expectEqual(@as(usize, 1), exporter_inst.memories[0].referenceCount());

    const vmctx = VmCtx{
        .memory_base = @intFromPtr(exporter_inst.memories[0].data.ptr),
        .memory_size = @as(usize, exporter_inst.memories[0].current_pages) * types.MemoryInstance.page_size,
    };
    const memory: [*]u8 = @ptrFromInt(vmctx.memory_base);
    try std.testing.expectEqual(@as(u8, 0xa5), memory[7]);
}

test "#660 item 4: borrowed table overrides are retained until importer destroy" {
    const tbl_types = [_]types.TableType{
        .{ .elem_type = .funcref, .limits = .{ .min = 2, .max = 2 } },
    };
    const exporter_module = aot_loader.AotModule{ .tables = &tbl_types };
    const imported = [_]aot_loader.ImportedTableDesc{
        .{ .module_name = "env", .name = "tbl", .elem_type = .funcref, .min = 2, .max = 2 },
    };
    const importer_module = aot_loader.AotModule{ .imported_tables = &imported };

    const exporter_inst = try instantiate(&exporter_module, std.testing.allocator);
    defer destroy(exporter_inst);
    exporter_inst.tables[0].elements[1] = .{ .value = .{ .funcref = 42 } };
    try std.testing.expectEqual(@as(usize, 1), exporter_inst.tables[0].referenceCount());

    const overrides = [_]?*types.TableInstance{exporter_inst.tables[0]};
    const importer_inst = try instantiateWithOverrides(&importer_module, std.testing.allocator, &overrides, &.{}, &.{}, &.{}, &.{});
    try std.testing.expectEqual(exporter_inst.tables[0], importer_inst.tables[0]);
    try std.testing.expect(!importer_inst.tables_owned[0]);
    try std.testing.expectEqual(@as(usize, 2), exporter_inst.tables[0].referenceCount());

    destroy(importer_inst);
    try std.testing.expectEqual(@as(usize, 1), exporter_inst.tables[0].referenceCount());
    try std.testing.expectEqual(@as(?u32, 42), exporter_inst.tables[0].elements[1].value.funcref);
}

test "passive data memory.init copies bytes and data.drop records state" {
    const memories = [_]types.MemoryType{
        .{ .limits = .{ .min = 1, .max = 1 } },
    };
    const payload = [_]u8{ 0xa5, 0x5a };
    const segments = [_]aot_loader.AotDataSegment{
        .{
            .memory_idx = 0,
            .offset = .passive,
            .data = &payload,
        },
    };
    const module = aot_loader.AotModule{
        .memories = &memories,
        .data_segments = &segments,
    };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectEqual(@as(u8, 0), inst.memories[0].data[8]);
    memoryInitHelper(&inst.vmctx, 0, 8, @intCast(payload.len));
    try std.testing.expectEqualSlices(u8, &payload, inst.memories[0].data[8..10]);
    dataDropHelper(&inst.vmctx, 0);
    try std.testing.expect(inst.data_segments_dropped[0]);
    memoryInitHelper(&inst.vmctx, 0, 0, 0);
}

test "active data global.get offset preserves source segment indices" {
    const allocator = std.testing.allocator;
    const memories = [_]types.MemoryType{
        .{ .limits = .{ .min = 1, .max = 1 } },
    };
    const imports = [_]aot_loader.ImportedGlobalDesc{
        .{
            .module_name = "env",
            .name = "base",
            .val_type = .i32,
            .mutable = false,
        },
    };
    const active = [_]u8{0xa5};
    const passive = [_]u8{0x5a};
    const segments = [_]aot_loader.AotDataSegment{
        .{
            .memory_idx = 0,
            .offset = .{ .global = .{ .global = 0 } },
            .data = &active,
        },
        .{
            .memory_idx = 0,
            .offset = .passive,
            .data = &passive,
        },
    };
    const module = aot_loader.AotModule{
        .memories = &memories,
        .imported_globals = &imports,
        .data_segments = &segments,
    };
    const imported = try allocator.create(types.GlobalInstance);
    imported.* = .{
        .global_type = .{ .val_type = .i32, .mutability = .immutable },
        .value = .{ .i32 = 7 },
    };
    defer imported.release(allocator);
    const overrides = [_]?*types.GlobalInstance{imported};

    const inst = try instantiateWithOverrides(
        &module,
        allocator,
        &.{},
        &.{},
        &overrides,
        &.{},
        &.{},
    );
    defer destroy(inst);
    try mapCodeExecutable(inst);
    try std.testing.expectEqual(@as(u8, 0xa5), inst.memories[0].data[7]);
    try std.testing.expect(inst.data_segments_dropped[0]);
    try std.testing.expect(!inst.data_segments_dropped[1]);
}

test "active data global.get out of bounds fails instantiation" {
    const allocator = std.testing.allocator;
    const memories = [_]types.MemoryType{
        .{ .limits = .{ .min = 1, .max = 1 } },
    };
    const imports = [_]aot_loader.ImportedGlobalDesc{
        .{
            .module_name = "env",
            .name = "base",
            .val_type = .i32,
            .mutable = false,
        },
    };
    const payload = [_]u8{0xa5};
    const segments = [_]aot_loader.AotDataSegment{
        .{
            .memory_idx = 0,
            .offset = .{ .global = .{ .global = 0 } },
            .data = &payload,
        },
    };
    const module = aot_loader.AotModule{
        .memories = &memories,
        .imported_globals = &imports,
        .data_segments = &segments,
    };
    const imported = try allocator.create(types.GlobalInstance);
    imported.* = .{
        .global_type = .{ .val_type = .i32, .mutability = .immutable },
        .value = .{ .i32 = types.MemoryInstance.page_size },
    };
    defer imported.release(allocator);
    const overrides = [_]?*types.GlobalInstance{imported};

    const inst = try instantiateWithOverrides(&module, allocator, &.{}, &.{}, &overrides, &.{}, &.{});
    defer destroy(inst);
    try std.testing.expectError(error.DataSegmentOutOfBounds, mapCodeExecutable(inst));
}

test "getFuncAddr: returns null without text section" {
    const module = aot_loader.AotModule{};
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectEqual(@as(?[*]const u8, null), getFuncAddr(inst, 0));
}

test "getFuncAddr: returns correct address" {
    const text = [_]u8{ 0xCC, 0x90, 0xC3, 0x55, 0x48, 0x89, 0xE5, 0xC3 };
    const offsets = [_]u32{ 0, 3 };
    const module = aot_loader.AotModule{
        .text_section = &text,
        .func_offsets = &offsets,
        .func_count = 2,
    };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    const addr0 = getFuncAddr(inst, 0);
    try std.testing.expect(addr0 != null);
    try std.testing.expectEqual(@as(u8, 0xCC), addr0.?[0]);

    const addr1 = getFuncAddr(inst, 1);
    try std.testing.expect(addr1 != null);
    try std.testing.expectEqual(@as(u8, 0x55), addr1.?[0]);

    // Out of range
    try std.testing.expectEqual(@as(?[*]const u8, null), getFuncAddr(inst, 99));
}

test "VmCtx layout: fields at expected offsets" {
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(VmCtx, "memory_base"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(VmCtx, "memory_size"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(VmCtx, "globals_ptr"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(VmCtx, "host_functions_ptr"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(VmCtx, "memory_max_size"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(VmCtx, "func_table_ptr"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(VmCtx, "globals_count"));
    try std.testing.expectEqual(@as(usize, 52), @offsetOf(VmCtx, "host_functions_count"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(VmCtx, "memory_pages"));
    try std.testing.expectEqual(@as(usize, 60), @offsetOf(VmCtx, "func_table_len"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(VmCtx, "mem_grow_fn"));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(VmCtx, "instance_ptr"));
    try std.testing.expectEqual(@as(usize, 80), @offsetOf(VmCtx, "trap_oob_fn"));
    try std.testing.expectEqual(@as(usize, 88), @offsetOf(VmCtx, "trap_unreachable_fn"));
    try std.testing.expectEqual(@as(usize, 120), @offsetOf(VmCtx, "funcptrs_ptr"));
    try std.testing.expectEqual(@as(usize, 128), @offsetOf(VmCtx, "table_grow_fn"));
    try std.testing.expectEqual(@as(usize, 136), @offsetOf(VmCtx, "tables_info_ptr"));
    try std.testing.expectEqual(@as(usize, 144), @offsetOf(VmCtx, "table_init_fn"));
    try std.testing.expectEqual(@as(usize, 152), @offsetOf(VmCtx, "elem_drop_fn"));
    try std.testing.expectEqual(@as(usize, 160), @offsetOf(VmCtx, "sig_table_ptr"));
    try std.testing.expectEqual(@as(usize, 168), @offsetOf(VmCtx, "func_sig_ids_ptr"));
    try std.testing.expectEqual(@as(usize, 176), @offsetOf(VmCtx, "ptr_to_sig_ptr"));
    try std.testing.expectEqual(@as(usize, 184), @offsetOf(VmCtx, "ptr_to_sig_len"));
    try std.testing.expectEqual(@as(usize, 192), @offsetOf(VmCtx, "table_set_fn"));
    try std.testing.expectEqual(@as(usize, 200), @offsetOf(VmCtx, "futex_wait32_fn"));
    try std.testing.expectEqual(@as(usize, 208), @offsetOf(VmCtx, "futex_wait64_fn"));
    try std.testing.expectEqual(@as(usize, 216), @offsetOf(VmCtx, "futex_notify_fn"));
    try std.testing.expectEqual(@as(usize, 224), @offsetOf(VmCtx, "mem_fill_fn"));
    try std.testing.expectEqual(@as(usize, 232), @offsetOf(VmCtx, "mem_copy_fn"));
    try std.testing.expectEqual(@as(usize, 240), @offsetOf(VmCtx, "tags_ptr"));
    try std.testing.expectEqual(@as(usize, 248), @offsetOf(VmCtx, "tags_count"));
    try std.testing.expectEqual(@as(usize, 256), @offsetOf(VmCtx, "aot_throw_uncaught_fn"));
    try std.testing.expectEqual(@as(usize, 264), @offsetOf(VmCtx, "exception_params"));
    try std.testing.expectEqual(@as(usize, 392), @offsetOf(VmCtx, "exception_param_count"));
    try std.testing.expectEqual(@as(usize, 400), @offsetOf(VmCtx, "wasi_ctx"));
    try std.testing.expectEqual(@as(usize, 408), @offsetOf(VmCtx, "lazy_compile_fn"));
    try std.testing.expectEqual(@as(usize, 416), @offsetOf(VmCtx, "thread_context"));
    try std.testing.expectEqual(@as(usize, 424), @offsetOf(VmCtx, "trap_unaligned_fn"));
    try std.testing.expectEqual(@as(usize, 432), @offsetOf(VmCtx, "cancel_flag"));
    try std.testing.expectEqual(@as(usize, 440), @offsetOf(VmCtx, "cancel_point_fn"));
    try std.testing.expectEqual(@as(usize, 448), @offsetOf(VmCtx, "memory_init_fn"));
    try std.testing.expectEqual(@as(usize, 456), @offsetOf(VmCtx, "data_drop_fn"));
    try std.testing.expectEqual(@as(usize, 464), @offsetOf(VmCtx, "cancel_group_token"));
    try std.testing.expectEqual(@as(usize, 472), @offsetOf(VmCtx, "func_table_type_backing_ptr"));
    try std.testing.expectEqual(@as(usize, 480), @offsetOf(VmCtx, "tier_counters_ptr"));
    try std.testing.expectEqual(@as(usize, 488), @offsetOf(VmCtx, "tier_trigger_fn"));
    try std.testing.expectEqual(@as(usize, 496), @offsetOf(VmCtx, "tier_counters_len"));
    try std.testing.expectEqual(@as(usize, 500), @offsetOf(VmCtx, "osr_countdown"));
    try std.testing.expectEqual(@as(usize, 504), @offsetOf(VmCtx, "osr_poll_fn"));
    try std.testing.expectEqual(@as(usize, 512), @offsetOf(VmCtx, "funcref_ptrs_ptr"));
    try std.testing.expectEqual(@as(usize, 520), @offsetOf(VmCtx, "table_fill_fn"));
    try std.testing.expectEqual(@as(usize, 544), @offsetOf(VmCtx, "memories_info_ptr"));
    try std.testing.expectEqual(@as(usize, 552), @offsetOf(VmCtx, "mem_grow_indexed_fn"));
    try std.testing.expectEqual(@as(usize, 560), @offsetOf(VmCtx, "mem_fill_indexed_fn"));
    try std.testing.expectEqual(@as(usize, 568), @offsetOf(VmCtx, "mem_copy_indexed_fn"));
    try std.testing.expectEqual(@as(usize, 576), @offsetOf(VmCtx, "futex_notify_indexed_fn"));
    try std.testing.expectEqual(@as(usize, 584), @offsetOf(VmCtx, "futex_wait32_indexed_fn"));
    try std.testing.expectEqual(@as(usize, 592), @offsetOf(VmCtx, "futex_wait64_indexed_fn"));
    try std.testing.expectEqual(@as(usize, 600), @sizeOf(VmCtx));
}

test "VmCtx layout: AotInstance.vmctx is 4096-byte page-aligned" {
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(AotInstance, "vmctx") % 4096);
    try std.testing.expect(@alignOf(AotInstance) >= 4096);
    const module = aot_loader.AotModule{};
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(&inst.vmctx) % 4096);
}

noinline fn triggerGuardPageFaultForTest(ptr: *allowzero const volatile u8) u8 {
    return ptr.*;
}

test "POSIX hardware guard-page fault traps with out_of_bounds_memory" {
    if (comptime !posix_trap_supported) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const mem_type: types.MemoryType = .{ .limits = .{ .min = 1, .max = 4 } };
    const mem = types.MemoryInstance.createReserved(mem_type, 1, 4, allocator) orelse
        return error.SkipZigTest;
    defer mem.release(allocator);

    var thread_ctx = execution_context.ThreadExecutionContext{};
    var exec_scope = thread_ctx.enter();
    defer exec_scope.deinit();

    var aot_call_state = AotCallState{};
    var backend_scope = thread_ctx.bindBackendContext(@ptrCast(&aot_call_state));
    defer backend_scope.deinit();

    const base = @intFromPtr(mem.reserved_base.?);
    const prev_guard_base = active_guard_base;
    const prev_guard_end = active_guard_end;
    active_guard_base = base;
    active_guard_end = base + mem.reserved_size;
    aot_call_state.guard_base = active_guard_base;
    aot_call_state.guard_end = active_guard_end;
    defer {
        active_guard_base = prev_guard_base;
        active_guard_end = prev_guard_end;
    }

    ensurePosixTrapHandlerInstalled();
    aot_call_state.trap_occurred.store(false, .seq_cst);
    aot_call_state.trap_catching.store(true, .seq_cst);
    defer aot_call_state.trap_catching.store(false, .seq_cst);

    if (trap_jmp.capture(&aot_call_state.posix_trap_buf) == 0) {
        const guard_ptr: *allowzero const volatile u8 =
            @ptrFromInt(base + types.MemoryInstance.page_size);
        std.mem.doNotOptimizeAway(triggerGuardPageFaultForTest(guard_ptr));
        return error.TestExpectedTrap;
    }

    try std.testing.expect(aot_call_state.trap_occurred.load(.seq_cst));
    try std.testing.expectEqual(
        TrapReason.out_of_bounds_memory,
        @as(TrapReason, @fromBackingInt(@intCast(aot_call_state.trap_reason.load(.acquire)))),
    );
}

test "AOT thread context inherits retained process state without thread-local flags" {
    const Tracker = struct {
        refs: usize = 1,

        fn retain(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.refs += 1;
        }

        fn release(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.refs -= 1;
        }
    };
    const ops = execution_context.ProcessStateOps{
        .retain = Tracker.retain,
        .release = Tracker.release,
    };
    var tracker = Tracker{};
    const root_ref = execution_context.ProcessStateRef.init(@ptrCast(&tracker), &ops);
    var module = aot_loader.AotModule{};

    const parent = try instantiate(&module, std.testing.allocator);
    parent.attachProcessState(root_ref);
    parent.thread_context.configureWasiThread(1, 0x1111, null);
    parent.thread_context.setTlsBase(0x2000);
    parent.thread_context.requestCancellation();
    parent.thread_context.markTrap();

    const child = try instantiate(&module, std.testing.allocator);
    child.inheritProcessStateFrom(parent);
    child.thread_context.configureWasiThread(2, 0x2222, null);
    child.thread_context.setTlsBase(0x3000);

    try std.testing.expectEqual(@as(usize, 3), tracker.refs);
    try std.testing.expectEqual(parent.vmctx.wasi_ctx, child.vmctx.wasi_ctx);
    try std.testing.expectEqual(
        @intFromPtr(&parent.thread_context),
        parent.vmctx.thread_context,
    );
    try std.testing.expectEqual(
        @intFromPtr(&child.thread_context),
        child.vmctx.thread_context,
    );
    try std.testing.expect(parent.thread_context.isCancellationRequested());
    try std.testing.expect(!child.thread_context.isCancellationRequested());
    try std.testing.expect(parent.thread_context.hasTrapped());
    try std.testing.expect(!child.thread_context.hasTrapped());

    destroy(parent);
    root_ref.release();
    try std.testing.expectEqual(@as(usize, 1), tracker.refs);
    try std.testing.expectEqual(
        @as(*Tracker, @ptrCast(@alignCast(child.thread_context.process_state.?.ptr))),
        &tracker,
    );
    destroy(child);
    try std.testing.expectEqual(@as(usize, 0), tracker.refs);
}

test "AOT thread clone bounds maxless table reservation while sharing resources" {
    if (comptime !config.lib_wasi_threads or !can_execute_native)
        return error.SkipZigTest;

    const Tracker = struct {
        refs: usize = 1,

        fn retain(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.refs += 1;
        }

        fn release(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            std.debug.assert(self.refs > 0);
            self.refs -= 1;
        }
    };
    const process_ops = execution_context.ProcessStateOps{
        .retain = Tracker.retain,
        .release = Tracker.release,
    };
    const text = switch (builtin.cpu.arch) {
        .x86_64 => &[_]u8{0xC3},
        .aarch64 => &[_]u8{ 0xC0, 0x03, 0x5F, 0xD6 },
        else => unreachable,
    };
    const offsets = [_]u32{0};
    const type_indices = [_]u32{0};
    const func_types = [_]aot_loader.AotFuncType{.{
        .params = &.{},
        .results = &.{},
    }};
    const memories = [_]types.MemoryType{.{
        .limits = .{ .min = 1, .max = 2 },
        .is_shared = true,
    }};
    const tables = [_]types.TableType{.{
        .elem_type = .funcref,
        .limits = .{ .min = 1 },
    }};
    const globals = [_]aot_loader.AotGlobalInit{.{
        .val_type = @backingInt(types.ValType.i32),
        .mutability = 1,
        .init_i64 = 17,
    }};
    const tag_types = [_]u32{0};
    const module = aot_loader.AotModule{
        .text_section = text,
        .func_offsets = &offsets,
        .local_func_type_indices = &type_indices,
        .func_count = 1,
        .func_types = &func_types,
        .memories = &memories,
        .tables = &tables,
        .global_inits = &globals,
        .tag_types = &tag_types,
    };

    var tracker = Tracker{};
    const root_ref =
        execution_context.ProcessStateRef.init(@ptrCast(&tracker), &process_ops);
    const parent = try instantiate(&module, std.testing.allocator);
    try mapCodeExecutable(parent);
    try std.testing.expect(!parent.tables[0].hasThreadStableAotBacking());
    try std.testing.expectEqual(@as(usize, 0), parent.tables[0].aotBackingReservedBytes());
    parent.attachProcessState(root_ref);
    parent.thread_context.configureWasiThread(1, 0x1111, null);
    parent.thread_context.requestCancellation();

    const unrelated = try instantiate(&module, std.testing.allocator);
    defer destroy(unrelated);
    try parent.tables[0].subscribeVmCtx(@ptrCast(&unrelated.vmctx), std.testing.allocator);
    try std.testing.expectError(
        error.WasiThreadsAotNotImplemented,
        cloneForThread(parent, std.testing.allocator),
    );
    parent.tables[0].unsubscribeVmCtx(@ptrCast(&unrelated.vmctx));
    try std.testing.expect(!parent.tables[0].hasThreadStableAotBacking());

    // Compiled code changed the global in its slot.
    std.mem.writeInt(i32, std.mem.sliceAsBytes(parent.globals_storage)[0..4], 99, .little);
    const child = try cloneForThread(parent, std.testing.allocator);
    child.thread_context.configureWasiThread(2, 0x2222, null);
    try std.testing.expect(parent.tables[0].hasThreadStableAotBacking());
    try std.testing.expect(parent.tables[0].aotBackingReservedBytes() > 0);
    // Code, reference and signature arrays share the same bounded capacity.
    try std.testing.expect(parent.tables[0].aotBackingReservedBytes() <= 24 * 1024 * 1024);

    try std.testing.expectEqual(parent.memories[0], child.memories[0]);
    try std.testing.expectEqual(parent.tables[0], child.tables[0]);
    try std.testing.expectEqual(parent.tags[0], child.tags[0]);
    try std.testing.expectEqual(@as(usize, 2), parent.memories[0].referenceCount());
    try std.testing.expectEqual(@as(usize, 2), parent.tables[0].referenceCount());
    try std.testing.expect(parent.globals[0] != child.globals[0]);
    try std.testing.expectEqual(@as(i32, 17), parent.globals[0].value.i32);
    try std.testing.expectEqual(@as(i32, 99), child.globals[0].value.i32);
    try std.testing.expect(&parent.vmctx != &child.vmctx);
    try std.testing.expectEqual(parent.vmctx.memory_base, child.vmctx.memory_base);
    try std.testing.expectEqual(parent.code_base, child.code_base);
    try std.testing.expectEqual(parent.funcptrs[0], child.funcptrs[0]);
    try std.testing.expectEqual(@as(usize, 2), parent.code_mapping.?.referenceCount());
    try std.testing.expectEqual(
        @as(usize, 2),
        parent.tables[0].vmctx_subscribers.items.len,
    );
    try std.testing.expectEqual(@as(usize, 3), tracker.refs);
    try std.testing.expect(parent.thread_context.isCancellationRequested());
    try std.testing.expect(!child.thread_context.isCancellationRequested());

    const native_backing_before = parent.vmctx.func_table_ptr;
    const type_backing_before = parent.tables_info[0].type_backing_ptr;
    try std.testing.expectEqual(@as(i32, 1), tableGrowHelper(&parent.vmctx, 0, 1, 0));
    try std.testing.expectEqual(
        @as(u32, 2),
        @atomicLoad(u32, &parent.vmctx.func_table_len, .acquire),
    );
    try std.testing.expectEqual(
        @as(u32, 2),
        @atomicLoad(u32, &child.vmctx.func_table_len, .acquire),
    );
    try std.testing.expectEqual(native_backing_before, parent.vmctx.func_table_ptr);
    try std.testing.expectEqual(type_backing_before, parent.tables_info[0].type_backing_ptr);
    try std.testing.expectEqual(parent.vmctx.func_table_ptr, child.vmctx.func_table_ptr);

    var no_results: [0]ScalarResult = .{};
    _ = try callFuncScalar(child, 0, &.{}, &.{}, &.{}, &no_results);
    destroy(child);
    try std.testing.expectEqual(@as(usize, 1), parent.memories[0].referenceCount());
    try std.testing.expectEqual(@as(usize, 1), parent.tables[0].referenceCount());
    try std.testing.expectEqual(
        @as(usize, 1),
        parent.tables[0].vmctx_subscribers.items.len,
    );
    try std.testing.expectEqual(@as(usize, 1), parent.code_mapping.?.referenceCount());
    try std.testing.expectEqual(@as(usize, 2), tracker.refs);
    destroy(parent);
    root_ref.release();
    try std.testing.expectEqual(@as(usize, 0), tracker.refs);
}

const AotCloneRollbackTracker = struct {
    refs: usize = 1,

    fn retain(raw: *anyopaque) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.refs += 1;
    }

    fn release(raw: *anyopaque) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        std.debug.assert(self.refs > 0);
        self.refs -= 1;
    }
};

fn exerciseAotCloneAllocation(
    failing_allocator: std.mem.Allocator,
    parent: *AotInstance,
) !void {
    const child = cloneForThread(parent, failing_allocator) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return err,
    };
    destroy(child);
}

test "AOT thread clone rolls back every partial retain and allocation" {
    if (comptime !config.lib_wasi_threads or !can_execute_native)
        return error.SkipZigTest;

    const text = switch (builtin.cpu.arch) {
        .x86_64 => &[_]u8{0xC3},
        .aarch64 => &[_]u8{ 0xC0, 0x03, 0x5F, 0xD6 },
        else => unreachable,
    };
    const offsets = [_]u32{0};
    const type_indices = [_]u32{0};
    const func_types = [_]aot_loader.AotFuncType{.{
        .params = &.{},
        .results = &.{},
    }};
    const memories = [_]types.MemoryType{.{
        .limits = .{ .min = 1, .max = 2 },
        .is_shared = true,
    }};
    const tables = [_]types.TableType{.{
        .elem_type = .funcref,
        .limits = .{ .min = 1, .max = 2 },
    }};
    const globals = [_]aot_loader.AotGlobalInit{.{
        .val_type = @backingInt(types.ValType.i32),
        .mutability = 1,
        .init_i64 = 7,
    }};
    const module = aot_loader.AotModule{
        .imports = &.{.{ .module_name = "env", .field_name = "missing", .kind = .function }},
        .import_function_count = 1,
        .text_section = text,
        .func_offsets = &offsets,
        .local_func_type_indices = &type_indices,
        .func_count = 1,
        .func_types = &func_types,
        .memories = &memories,
        .tables = &tables,
        .global_inits = &globals,
    };
    const process_ops = execution_context.ProcessStateOps{
        .retain = AotCloneRollbackTracker.retain,
        .release = AotCloneRollbackTracker.release,
    };
    var tracker = AotCloneRollbackTracker{};
    const root_ref =
        execution_context.ProcessStateRef.init(@ptrCast(&tracker), &process_ops);
    const parent = try instantiate(&module, std.testing.allocator);
    defer destroy(parent);
    try mapCodeExecutable(parent);
    parent.attachProcessState(root_ref);

    try std.testing.checkAllAllocationFailures(
        std.testing.allocator,
        exerciseAotCloneAllocation,
        .{parent},
    );
    try std.testing.expectEqual(@as(usize, 1), parent.memories[0].referenceCount());
    try std.testing.expectEqual(@as(usize, 1), parent.tables[0].referenceCount());
    try std.testing.expectEqual(@as(usize, 1), parent.code_mapping.?.referenceCount());
    try std.testing.expectEqual(@as(usize, 1), parent.unresolved_imports.mapping.?.referenceCount());
    try std.testing.expectEqual(@as(usize, 2), tracker.refs);
    root_ref.release();
}

test "AOT execution context: no-WASI instance keeps process pointer null" {
    var module = aot_loader.AotModule{};
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expect(inst.thread_context.process_state == null);
    try std.testing.expectEqual(@as(usize, 0), inst.vmctx.wasi_ctx);
    try std.testing.expectEqual(
        @intFromPtr(&inst.thread_context),
        inst.vmctx.thread_context,
    );
}

test "AOT execution context keeps trap decode bookkeeping per native thread" {
    if (builtin.single_threaded) return error.SkipZigTest;

    const Worker = struct {
        fn run(
            thread_ctx: *execution_context.ThreadExecutionContext,
            marker: usize,
            ready: *std.atomic.Value(u32),
            go: *std.atomic.Value(bool),
            observed: *usize,
        ) void {
            var active_scope = thread_ctx.enter();
            defer active_scope.deinit();
            var call_state = AotCallState{};
            call_state.trap_decode.code_base = marker;
            var backend_scope = thread_ctx.bindBackendContext(@ptrCast(&call_state));
            defer backend_scope.deinit();
            _ = ready.fetchAdd(1, .acq_rel);
            while (!go.load(.acquire)) std.atomic.spinLoopHint();
            observed.* = activeAotCallState().?.trap_decode.code_base;
        }
    };

    var first_ctx = execution_context.ThreadExecutionContext{};
    var second_ctx = execution_context.ThreadExecutionContext{};
    var ready = std.atomic.Value(u32).init(0);
    var go = std.atomic.Value(bool).init(false);
    var first_observed: usize = 0;
    var second_observed: usize = 0;
    const first = try std.Thread.spawn(
        .{},
        Worker.run,
        .{ &first_ctx, 0x1111, &ready, &go, &first_observed },
    );
    const second = try std.Thread.spawn(
        .{},
        Worker.run,
        .{ &second_ctx, 0x2222, &ready, &go, &second_observed },
    );
    while (ready.load(.acquire) != 2) std.atomic.spinLoopHint();
    go.store(true, .release);
    first.join();
    second.join();

    try std.testing.expectEqual(@as(usize, 0x1111), first_observed);
    try std.testing.expectEqual(@as(usize, 0x2222), second_observed);
    try std.testing.expect(execution_context.current() == null);
}

test "getFuncAddr: import indices return null" {
    const text = [_]u8{ 0xCC, 0x90, 0xC3, 0x55, 0x48, 0x89, 0xE5, 0xC3 };
    const offsets = [_]u32{ 0, 3 };
    const module = aot_loader.AotModule{
        .text_section = &text,
        .func_offsets = &offsets,
        .func_count = 2,
        .import_function_count = 2,
    };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    // Import indices (0, 1) should return null (no native code)
    try std.testing.expectEqual(@as(?[*]const u8, null), getFuncAddr(inst, 0));
    try std.testing.expectEqual(@as(?[*]const u8, null), getFuncAddr(inst, 1));

    // Local indices (2, 3) map to func_offsets[0], func_offsets[1]
    const addr2 = getFuncAddr(inst, 2);
    try std.testing.expect(addr2 != null);
    try std.testing.expectEqual(@as(u8, 0xCC), addr2.?[0]);

    const addr3 = getFuncAddr(inst, 3);
    try std.testing.expect(addr3 != null);
    try std.testing.expectEqual(@as(u8, 0x55), addr3.?[0]);
}

test "resolveHostFunctions: resolves WASI imports" {
    const imports = [_]aot_loader.AotImportDesc{
        .{ .module_name = "wasi_snapshot_preview1", .field_name = "fd_write", .kind = .function, .func_type_idx = 0 },
        .{ .module_name = "wasi_snapshot_preview1", .field_name = "clock_time_get", .kind = .function, .func_type_idx = 1 },
        .{ .module_name = "env", .field_name = "some_func", .kind = .function, .func_type_idx = 2 },
    };
    const module = aot_loader.AotModule{
        .import_function_count = 3,
        .imports = &imports,
        .func_types = &.{
            .{ .params = &.{ .i32, .i32, .i32, .i32 }, .results = &.{.i32} },
            .{ .params = &.{ .i32, .i64, .i32 }, .results = &.{.i32} },
            .{ .params = &.{}, .results = &.{} },
        },
    };
    const result = try resolveHostFunctions(&module, std.testing.allocator);
    defer std.testing.allocator.free(result);

    try std.testing.expectEqual(@as(usize, 3), result.len);
    try std.testing.expect(result[0] != null); // fd_write resolved
    try std.testing.expect(result[1] != null); // clock_time_get resolved
    try std.testing.expect(result[2] == null); // env.some_func not resolved
}

test "instantiate: module with WASI imports resolves host functions" {
    const imports = [_]aot_loader.AotImportDesc{
        .{ .module_name = "wasi_snapshot_preview1", .field_name = "fd_write", .kind = .function, .func_type_idx = 0 },
    };
    const module = aot_loader.AotModule{
        .import_function_count = 1,
        .imports = &imports,
        .func_types = &.{.{ .params = &.{ .i32, .i32, .i32, .i32 }, .results = &.{.i32} }},
    };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectEqual(@as(usize, 1), inst.host_functions.len);
    try std.testing.expect(inst.host_functions[0] != null);
    try std.testing.expectEqual(null, firstUnresolvedImport(inst));
}

// ─── #857: JitCodeCache registry tests ─────────────────────────────────────

/// Minimal valid native function body for the host arch: a handful of
/// `nop`s followed by `ret`/`RET`, immediately returning. Enough to
/// exercise `mapCodeExecutable`'s full mmap → memcpy → icache-flush →
/// mprotect → call round trip without needing real codegen output —
/// this suite is testing the `JitCodeCache` registry's bookkeeping,
/// not codegen. Padded to a few bytes (rather than a single `ret`) so
/// the budget-rejection test below has room to pick a budget that's
/// unambiguously nonzero yet still smaller than this body's size —
/// with a 1-byte body and a 0-baseline, no such value exists, since
/// `0` doubles as the registry's "unlimited" sentinel.
const minimal_ret_body: []const u8 = switch (native_arch) {
    .x86_64 => &[_]u8{ 0x90, 0x90, 0x90, 0x90, 0xC3 }, // nop*4; ret
    .aarch64 => &[_]u8{ 0x1F, 0x20, 0x03, 0xD5, 0xC0, 0x03, 0x5F, 0xD6 }, // nop; ret
    .unsupported => &[_]u8{},
};

test "JitCodeCache: tracked eager code mapping round-trip leaves no residual mapping" {
    if (comptime !can_execute_native) return error.SkipZigTest;

    const before = JitCodeCache.residentBytes();
    const offsets = [_]u32{0};
    const module = aot_loader.AotModule{
        .text_section = minimal_ret_body,
        .func_offsets = &offsets,
        .func_count = 1,
    };
    const inst = try instantiate(&module, std.testing.allocator);
    try mapCodeExecutable(inst);

    try std.testing.expectEqual(before + minimal_ret_body.len, JitCodeCache.residentBytes());

    var results_buf: [0]ScalarResult = .{};
    _ = try callFuncScalar(inst, 0, &.{}, &.{}, &.{}, &results_buf);

    destroy(inst);
    try std.testing.expectEqual(before, JitCodeCache.residentBytes());
}

test "more than 5000 live AOT instances can own context thunks" {
    if (comptime !can_execute_native) return error.SkipZigTest;

    const offsets = [_]u32{0};
    const targets = [_]u32{0};
    const module = aot_loader.AotModule{
        .text_section = minimal_ret_body,
        .func_offsets = &offsets,
        .func_count = 1,
        .funcref_targets = &targets,
    };
    const count = 5001;
    const instances = try std.testing.allocator.alloc(*AotInstance, count);
    defer std.testing.allocator.free(instances);
    var initialized: usize = 0;
    defer for (instances[0..initialized]) |inst| destroy(inst);

    while (initialized < instances.len) : (initialized += 1) {
        const inst = try instantiate(&module, std.testing.allocator);
        errdefer destroy(inst);
        try mapCodeExecutable(inst);
        try ensureContextThunks(inst);
        instances[initialized] = inst;
    }

    for ([_]usize{ 0, count / 2, count - 1 }) |index| {
        const inst = instances[index];
        const reference = inst.funcref_ptrs[0];
        try std.testing.expect(reference != inst.funcptrs[0]);
        const resolved = context_thunks.resolve(reference).?;
        try std.testing.expectEqual(@as(*anyopaque, @ptrCast(inst)), resolved.owner);
        try std.testing.expectEqual(@as(u32, 0), resolved.func_idx);
    }
}

test "JitCodeCache: repeated eager mapping cycles never accumulate residual mappings" {
    if (comptime !can_execute_native) return error.SkipZigTest;

    const before_count = JitCodeCache.mappingCount();
    const before_bytes = JitCodeCache.residentBytes();

    // #857 acceptance: "JIT-compiles + runs + drops N small modules in
    // a loop in one process ... mapped code doesn't grow unbounded."
    var i: usize = 0;
    while (i < 50) : (i += 1) {
        const offsets = [_]u32{0};
        const module = aot_loader.AotModule{
            .text_section = minimal_ret_body,
            .func_offsets = &offsets,
            .func_count = 1,
        };
        const inst = try instantiate(&module, std.testing.allocator);
        try mapCodeExecutable(inst);

        // Never more than one live mapping from this loop at a time —
        // this is the "doesn't grow unbounded" assertion.
        try std.testing.expectEqual(before_count + 1, JitCodeCache.mappingCount());
        try std.testing.expectEqual(before_bytes + minimal_ret_body.len, JitCodeCache.residentBytes());

        var results_buf: [0]ScalarResult = .{};
        _ = try callFuncScalar(inst, 0, &.{}, &.{}, &.{}, &results_buf);

        destroy(inst);
        // Back to baseline after every single drop — no accumulation.
        try std.testing.expectEqual(before_count, JitCodeCache.mappingCount());
        try std.testing.expectEqual(before_bytes, JitCodeCache.residentBytes());
    }
}

test "JitCodeCache: tracked eager mapping rejects a configured budget overrun" {
    if (comptime !can_execute_native) return error.SkipZigTest;

    // Budget smaller than the minimal function body guarantees rejection
    // regardless of the current residual baseline from other tests.
    // Must stay nonzero (0 doubles as the registry's "unlimited"
    // sentinel) — `minimal_ret_body` is padded specifically so this
    // value (baseline + 1) is always both nonzero and still short of
    // baseline + the body's full size.
    JitCodeCache.budget_bytes = JitCodeCache.residentBytes() + 1;
    defer JitCodeCache.budget_bytes = 0; // restore "unlimited" for later tests

    const offsets = [_]u32{0};
    const module = aot_loader.AotModule{
        .text_section = minimal_ret_body,
        .func_offsets = &offsets,
        .func_count = 1,
    };
    const inst = try instantiate(&module, std.testing.allocator);
    defer destroy(inst);

    try std.testing.expectError(error.CodeBudgetExceeded, mapCodeExecutable(inst));
    // Rejected before any mmap happened — no residual mapping, and the
    // instance's code_base stays unset so `destroy` above is a clean no-op
    // on the code-mapping front.
    try std.testing.expectEqual(@as(?[*]const u8, null), inst.code_base);
}

test "memCopyHelper: overlapping, non-overlapping, zero-len boundary, and u32 wraparound traps" {
    const TestTrap = struct {
        threadlocal var jmp_buf: if (posix_trap_supported) trap_jmp.JmpBuf else void = undefined;
        fn trapFn(_: *VmCtx) callconv(.c) noreturn {
            if (comptime posix_trap_supported) {
                trap_jmp.restore(&jmp_buf, 1);
            }
            @trap();
        }
        fn expectTrap(vmctx: *VmCtx, dst: u32, src: u32, len: u32) !void {
            if (comptime !posix_trap_supported) return;
            if (trap_jmp.capture(&jmp_buf) == 0) {
                memCopyHelper(vmctx, dst, src, len);
                return error.TestExpectedTrap;
            }
        }
    };

    var mem: [16384]u8 = undefined;
    var vmctx: VmCtx = .{
        .memory_base = @intFromPtr(&mem),
        .memory_size = mem.len,
        .trap_oob_fn = @intFromPtr(&TestTrap.trapFn),
    };

    const seedPattern = struct {
        fn fill(buf: []u8) void {
            for (buf, 0..) |*slot, i| {
                slot.* = @truncate((i *% 37 +% 11) & 0xFF);
            }
        }
    }.fill;

    // 1. Forward overlapping copy (dst < src < dst + len): small (32 B) and multi-KB (8192 B).
    for ([_]struct { dst: u32, src: u32, len: u32 }{
        .{ .dst = 100, .src = 105, .len = 32 },
        .{ .dst = 64, .src = 81, .len = 8192 },
    }) |tc| {
        seedPattern(&mem);
        var expected: [16384]u8 = mem;
        for (0..tc.len) |i| {
            expected[tc.dst + i] = mem[tc.src + i];
        }
        memCopyHelper(&vmctx, tc.dst, tc.src, tc.len);
        try std.testing.expectEqualSlices(u8, &expected, &mem);
    }

    // 2. Backward overlapping copy (src < dst < src + len): small (32 B) and multi-KB (8192 B).
    for ([_]struct { dst: u32, src: u32, len: u32 }{
        .{ .dst = 105, .src = 100, .len = 32 },
        .{ .dst = 81, .src = 64, .len = 8192 },
    }) |tc| {
        seedPattern(&mem);
        var expected: [16384]u8 = mem;
        var i: usize = tc.len;
        while (i > 0) {
            i -= 1;
            expected[tc.dst + i] = mem[tc.src + i];
        }
        memCopyHelper(&vmctx, tc.dst, tc.src, tc.len);
        try std.testing.expectEqualSlices(u8, &expected, &mem);
    }

    // 3. Non-overlapping copy: small (13 B), medium (256 B), large (6144 B).
    for ([_]struct { dst: u32, src: u32, len: u32 }{
        .{ .dst = 200, .src = 10, .len = 13 },
        .{ .dst = 1024, .src = 2048, .len = 256 },
        .{ .dst = 9000, .src = 512, .len = 6144 },
    }) |tc| {
        seedPattern(&mem);
        var expected: [16384]u8 = mem;
        @memcpy(expected[tc.dst..][0..tc.len], mem[tc.src..][0..tc.len]);
        memCopyHelper(&vmctx, tc.dst, tc.src, tc.len);
        try std.testing.expectEqualSlices(u8, &expected, &mem);
    }

    // 4. Self-copy (dst == src) in-bounds is a no-op; zero-len at exact memory_size succeeds.
    seedPattern(&mem);
    const snapshot: [16384]u8 = mem;
    memCopyHelper(&vmctx, 128, 128, 4096);
    memCopyHelper(&vmctx, mem.len, mem.len, 0);
    memCopyHelper(&vmctx, mem.len, 0, 0);
    memCopyHelper(&vmctx, 0, mem.len, 0);
    try std.testing.expectEqualSlices(u8, &snapshot, &mem);

    // Zero-size memory with null base and len == 0 must succeed without dereferencing base.
    var empty_vmctx: VmCtx = .{
        .memory_base = 0,
        .memory_size = 0,
        .trap_oob_fn = @intFromPtr(&TestTrap.trapFn),
    };
    memCopyHelper(&empty_vmctx, 0, 0, 0);

    // 5. Spec trap semantics: len == 0 past memory_size, OOB self-copy, and u32 wraparound.
    try TestTrap.expectTrap(&vmctx, mem.len + 1, 0, 0);
    try TestTrap.expectTrap(&vmctx, 0, mem.len + 1, 0);
    try TestTrap.expectTrap(&vmctx, mem.len + 1, mem.len + 1, 0);
    try TestTrap.expectTrap(&vmctx, mem.len - 4, mem.len - 4, 8);
    try TestTrap.expectTrap(&vmctx, 0xFFFF_FFF0, 0, 0x20);
    try TestTrap.expectTrap(&vmctx, 0, 0xFFFF_FFF0, 0x20);
    try TestTrap.expectTrap(&vmctx, 0xFFFF_FFFF, 0, 0xFFFF_FFFF);
    try TestTrap.expectTrap(&empty_vmctx, 1, 0, 0);
}

test "memFillHelper: dynamic large fill, zero-len boundary, and u32 wraparound traps" {
    const TestTrap = struct {
        threadlocal var jmp_buf: if (posix_trap_supported) trap_jmp.JmpBuf else void = undefined;
        fn trapFn(_: *VmCtx) callconv(.c) noreturn {
            if (comptime posix_trap_supported) {
                trap_jmp.restore(&jmp_buf, 1);
            }
            @trap();
        }
        fn expectTrap(vmctx: *VmCtx, dst: u32, val: u32, len: u32) !void {
            if (comptime !posix_trap_supported) return;
            if (trap_jmp.capture(&jmp_buf) == 0) {
                memFillHelper(vmctx, dst, val, len);
                return error.TestExpectedTrap;
            }
        }
    };

    var mem: [16384]u8 = @splat(0x33);
    var vmctx: VmCtx = .{
        .memory_base = @intFromPtr(&mem),
        .memory_size = mem.len,
        .trap_oob_fn = @intFromPtr(&TestTrap.trapFn),
    };

    // Dynamic large fill with high bits set in val (must truncate to low byte 0xAB).
    memFillHelper(&vmctx, 512, 0x1234_56AB, 8192);
    for (mem[0..512]) |b| try std.testing.expectEqual(@as(u8, 0x33), b);
    for (mem[512 .. 512 + 8192]) |b| try std.testing.expectEqual(@as(u8, 0xAB), b);
    for (mem[512 + 8192 ..]) |b| try std.testing.expectEqual(@as(u8, 0x33), b);

    // len == 0 at exact memory_size succeeds; empty memory at 0 succeeds.
    memFillHelper(&vmctx, mem.len, 0xFF, 0);
    var empty_vmctx: VmCtx = .{
        .memory_base = 0,
        .memory_size = 0,
        .trap_oob_fn = @intFromPtr(&TestTrap.trapFn),
    };
    memFillHelper(&empty_vmctx, 0, 0xFF, 0);

    // len == 0 past memory_size and u32 wraparound must trap.
    try TestTrap.expectTrap(&vmctx, mem.len + 1, 0xFF, 0);
    try TestTrap.expectTrap(&vmctx, 0xFFFF_FFF0, 0xFF, 0x20);
    try TestTrap.expectTrap(&vmctx, 0xFFFF_FFFF, 0xFF, 0xFFFF_FFFF);
    try TestTrap.expectTrap(&empty_vmctx, 1, 0xFF, 0);
}
