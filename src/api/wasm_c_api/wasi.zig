//! WASI Preview 1 C API (`include/wasi.h`):
//! `wasi_config_t` and `wasi_instance_t` configuration, stdio redirection,
//! preopened directories, import binding, and exit status reporting.

const std = @import("std");
const builtin = @import("builtin");
const config = @import("../../config.zig");
const core_types = @import("../../runtime/common/types.zig");
const wasi_mod = @import("../../wasi/wasi.zig");
const wasi_host = @import("../../wasi/host_functions.zig");
const aot_host_bridge = @import("../../runtime/aot/host_bridge.zig");
const c = @import("c_types.zig");
const refs = @import("refs.zig");
const ty = @import("types.zig");
const engine = @import("engine.zig");
const func_mod = @import("func.zig");

const alloc = c.allocator;

// ---------------------------------------------------------------------------
// WASI module / function resolution tables
// ---------------------------------------------------------------------------

pub fn isWasiModuleName(name: []const u8) bool {
    return std.mem.eql(u8, name, "wasi_snapshot_preview1") or
        std.mem.eql(u8, name, "wasi_unstable") or
        std.mem.eql(u8, name, "wasi");
}

/// Resolve a WASI Preview 1 function name to its interpreter `HostFn`.
pub fn resolveInterpWasiFn(name: []const u8) ?core_types.HostFn {
    const map = .{
        .{ "proc_exit", &wasi_host.wasiProcExit },
        .{ "thread-spawn", &wasi_host.wasiThreadSpawn },
        .{ "fd_write", &wasi_host.wasiFdWrite },
        .{ "fd_read", &wasi_host.wasiFdRead },
        .{ "fd_pread", &wasi_host.wasiFdPread },
        .{ "fd_pwrite", &wasi_host.wasiFdPwrite },
        .{ "fd_readdir", &wasi_host.wasiFdReaddir },
        .{ "fd_seek", &wasi_host.wasiFdSeek },
        .{ "fd_close", &wasi_host.wasiFdClose },
        .{ "fd_renumber", &wasi_host.wasiFdRenumber },
        .{ "fd_fdstat_get", &wasi_host.wasiFdFdstatGet },
        .{ "fd_fdstat_set_flags", &wasi_host.wasiFdFdstatSetFlags },
        .{ "fd_fdstat_set_rights", &wasi_host.wasiFdFdstatSetRights },
        .{ "fd_filestat_get", &wasi_host.wasiFdFilestatGet },
        .{ "fd_filestat_set_size", &wasi_host.wasiFdFilestatSetSize },
        .{ "fd_filestat_set_times", &wasi_host.wasiFdFilestatSetTimes },
        .{ "fd_advise", &wasi_host.wasiFdAdvise },
        .{ "fd_allocate", &wasi_host.wasiFdAllocate },
        .{ "fd_datasync", &wasi_host.wasiFdDatasync },
        .{ "fd_sync", &wasi_host.wasiFdSync },
        .{ "fd_tell", &wasi_host.wasiFdTell },
        .{ "fd_prestat_get", &wasi_host.wasiFdPrestatGet },
        .{ "fd_prestat_dir_name", &wasi_host.wasiFdPrestatDirName },
        .{ "clock_time_get", &wasi_host.wasiClockTimeGet },
        .{ "clock_res_get", &wasi_host.wasiClockResGet },
        .{ "environ_sizes_get", &wasi_host.wasiEnvironSizesGet },
        .{ "environ_get", &wasi_host.wasiEnvironGet },
        .{ "args_sizes_get", &wasi_host.wasiArgsSizesGet },
        .{ "args_get", &wasi_host.wasiArgsGet },
        .{ "random_get", &wasi_host.wasiRandomGet },
        .{ "path_open", &wasi_host.wasiPathOpen },
        .{ "path_filestat_get", &wasi_host.wasiPathFilestatGet },
        .{ "path_filestat_set_times", &wasi_host.wasiPathFilestatSetTimes },
        .{ "path_create_directory", &wasi_host.wasiPathCreateDirectory },
        .{ "path_remove_directory", &wasi_host.wasiPathRemoveDirectory },
        .{ "path_unlink_file", &wasi_host.wasiPathUnlinkFile },
        .{ "path_link", &wasi_host.wasiPathLink },
        .{ "path_rename", &wasi_host.wasiPathRename },
        .{ "path_symlink", &wasi_host.wasiPathSymlink },
        .{ "path_readlink", &wasi_host.wasiPathReadlink },
        .{ "poll_oneoff", &wasi_host.wasiPollOneoff },
        .{ "sock_shutdown", &wasi_host.wasiSockShutdown },
        .{ "sock_accept", &wasi_host.wasiSockAccept },
        .{ "sock_recv", &wasi_host.wasiSockRecv },
        .{ "sock_send", &wasi_host.wasiSockSend },
        .{ "sched_yield", &wasi_host.wasiSchedYield },
        .{ "proc_raise", &wasi_host.wasiProcRaise },
    };
    inline for (map) |entry| {
        if (std.mem.eql(u8, name, entry[0])) return entry[1];
    }
    return null;
}

/// Resolve a WASI Preview 1 function name to its AOT host bridge pointer.
pub fn resolveAotWasiFn(name: []const u8) ?*const anyopaque {
    if (comptime !config.aot) return null;
    return aot_host_bridge.resolveAotHostFunction(name);
}

pub fn isKnownWasiFunction(name: []const u8) bool {
    if (resolveInterpWasiFn(name) != null) return true;
    if (comptime config.aot) {
        if (aot_host_bridge.resolveAotHostFunction(name) != null) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// WasiConfigObj
// ---------------------------------------------------------------------------

pub const StdioMode = union(enum) {
    none,
    inherit,
    file: []u8,
    bytes: []u8,

    fn deinit(self: *StdioMode) void {
        switch (self.*) {
            .file => |p| if (p.len > 0) alloc().free(p),
            .bytes => |b| if (b.len > 0) alloc().free(b),
            .none, .inherit => {},
        }
        self.* = .none;
    }

    fn clone(self: StdioMode) !StdioMode {
        return switch (self) {
            .none => .none,
            .inherit => .inherit,
            .file => |p| .{ .file = if (p.len > 0) try alloc().dupe(u8, p) else &.{} },
            .bytes => |b| .{ .bytes = if (b.len > 0) try alloc().dupe(u8, b) else &.{} },
        };
    }
};

pub const PreopenEntry = struct {
    host_path: []u8,
    guest_path: []u8,

    fn deinit(self: *PreopenEntry) void {
        if (self.host_path.len > 0) alloc().free(self.host_path);
        if (self.guest_path.len > 0) alloc().free(self.guest_path);
    }
};

pub const WasiConfigObj = struct {
    argv: std.ArrayListUnmanaged([]u8) = .empty,
    inherit_argv: bool = false,
    env_vars: std.ArrayListUnmanaged([]u8) = .empty,
    inherit_env: bool = false,
    stdin_mode: StdioMode = .none,
    stdout_mode: StdioMode = .none,
    stderr_mode: StdioMode = .none,
    preopens: std.ArrayListUnmanaged(PreopenEntry) = .empty,

    pub fn create() ?*WasiConfigObj {
        const obj = alloc().create(WasiConfigObj) catch return null;
        obj.* = .{};
        return obj;
    }

    pub fn destroy(self: *WasiConfigObj) void {
        self.clearArgv();
        self.argv.deinit(alloc());
        self.clearEnv();
        self.env_vars.deinit(alloc());
        self.stdin_mode.deinit();
        self.stdout_mode.deinit();
        self.stderr_mode.deinit();
        for (self.preopens.items) |*p| p.deinit();
        self.preopens.deinit(alloc());
        alloc().destroy(self);
    }

    pub fn clone(self: *const WasiConfigObj) !*WasiConfigObj {
        const out = create() orelse return error.OutOfMemory;
        errdefer out.destroy();
        out.inherit_argv = self.inherit_argv;
        out.inherit_env = self.inherit_env;
        for (self.argv.items) |arg| {
            const dup = try alloc().dupe(u8, arg);
            errdefer alloc().free(dup);
            try out.argv.append(alloc(), dup);
        }
        for (self.env_vars.items) |ev| {
            const dup = try alloc().dupe(u8, ev);
            errdefer alloc().free(dup);
            try out.env_vars.append(alloc(), dup);
        }
        out.stdin_mode = try self.stdin_mode.clone();
        out.stdout_mode = try self.stdout_mode.clone();
        out.stderr_mode = try self.stderr_mode.clone();
        for (self.preopens.items) |p| {
            const hp = try alloc().dupe(u8, p.host_path);
            errdefer alloc().free(hp);
            const gp = try alloc().dupe(u8, p.guest_path);
            errdefer alloc().free(gp);
            try out.preopens.append(alloc(), .{ .host_path = hp, .guest_path = gp });
        }
        return out;
    }

    fn clearArgv(self: *WasiConfigObj) void {
        for (self.argv.items) |s| if (s.len > 0) alloc().free(s);
        self.argv.clearRetainingCapacity();
    }

    fn clearEnv(self: *WasiConfigObj) void {
        for (self.env_vars.items) |s| if (s.len > 0) alloc().free(s);
        self.env_vars.clearRetainingCapacity();
    }

    pub fn fromC(ptr: ?*c.WasiConfig) ?*WasiConfigObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    /// Materialize a live `WasiProcessState` from this configuration.
    pub fn buildProcessState(self: *const WasiConfigObj) !*wasi_mod.WasiProcessState {
        const io = std.Io.Threaded.global_single_threaded.io();
        const state = try wasi_mod.WasiProcessState.init(alloc(), io);
        errdefer state.deinit();

        // Args
        if (self.inherit_argv) {
            const inherited = readInheritedNulList(io, "/proc/self/cmdline") catch &.{};
            defer freeOwnedList(inherited);
            if (inherited.len > 0) {
                try state.setArgs(inherited);
            }
        } else if (self.argv.items.len > 0) {
            const slices = try alloc().alloc([]const u8, self.argv.items.len);
            defer alloc().free(slices);
            for (self.argv.items, 0..) |s, i| slices[i] = s;
            try state.setArgs(slices);
        }

        // Environment
        if (self.inherit_env) {
            const inherited = readInheritedEnv(io) catch &.{};
            defer freeOwnedList(inherited);
            if (inherited.len > 0) {
                try state.setEnv(inherited);
            }
        } else if (self.env_vars.items.len > 0) {
            const slices = try alloc().alloc([]const u8, self.env_vars.items.len);
            defer alloc().free(slices);
            for (self.env_vars.items, 0..) |s, i| slices[i] = s;
            try state.setEnv(slices);
        }

        // stdin (fd 0): deny-by-default unless inherit_stdin / set_stdin_* is called.
        switch (self.stdin_mode) {
            .inherit => {},
            .none => {
                if (openNullFile(io, .read_only)) |nf| {
                    state.fd_table.insert(0, .{
                        .kind = .regular_file,
                        .host_fd = nf.handle,
                        .rights_base = wasi_mod.RIGHTS_FD_READ | wasi_mod.RIGHTS_FD_FILESTAT_GET | wasi_mod.RIGHTS_POLL_FD_READWRITE,
                        .rights_inheriting = 0,
                    }) catch nf.close(io);
                } else _ = state.fd_table.remove(0);
            },
            .file => |path| {
                const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
                errdefer file.close(io);
                try state.fd_table.insert(0, .{
                    .kind = .regular_file,
                    .host_fd = file.handle,
                    .rights_base = wasi_mod.RIGHTS_FD_READ |
                        wasi_mod.RIGHTS_FD_SEEK |
                        wasi_mod.RIGHTS_FD_TELL |
                        wasi_mod.RIGHTS_FD_FILESTAT_GET |
                        wasi_mod.RIGHTS_FD_FDSTAT_SET_FLAGS |
                        wasi_mod.RIGHTS_POLL_FD_READWRITE,
                    .rights_inheriting = 0,
                });
            },
            .bytes => |data| {
                const fd = try createMemoryStdinFd(io, data);
                errdefer {
                    const f = std.Io.File{ .handle = fd, .flags = .{ .nonblocking = false } };
                    f.close(io);
                }
                try state.fd_table.insert(0, .{
                    .kind = .regular_file,
                    .host_fd = fd,
                    .rights_base = wasi_mod.RIGHTS_FD_READ |
                        wasi_mod.RIGHTS_FD_SEEK |
                        wasi_mod.RIGHTS_FD_TELL |
                        wasi_mod.RIGHTS_FD_FILESTAT_GET |
                        wasi_mod.RIGHTS_POLL_FD_READWRITE,
                    .rights_inheriting = 0,
                });
            },
        }

        // stdout (fd 1): deny-by-default unless inherit_stdout / set_stdout_file is called.
        switch (self.stdout_mode) {
            .inherit => {},
            .none, .bytes => {
                if (openNullFile(io, .write_only)) |nf| {
                    state.fd_table.insert(1, .{
                        .kind = .regular_file,
                        .host_fd = nf.handle,
                        .rights_base = wasi_mod.RIGHTS_FD_WRITE | wasi_mod.RIGHTS_FD_FILESTAT_GET | wasi_mod.RIGHTS_POLL_FD_READWRITE,
                        .rights_inheriting = 0,
                    }) catch nf.close(io);
                } else _ = state.fd_table.remove(1);
            },
            .file => |path| {
                const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
                errdefer file.close(io);
                try state.fd_table.insert(1, .{
                    .kind = .regular_file,
                    .host_fd = file.handle,
                    .rights_base = wasi_mod.FILE_BASE_RIGHTS,
                    .rights_inheriting = 0,
                });
            },
        }

        // stderr (fd 2): deny-by-default unless inherit_stderr / set_stderr_file is called.
        switch (self.stderr_mode) {
            .inherit => {},
            .none, .bytes => {
                if (openNullFile(io, .write_only)) |nf| {
                    state.fd_table.insert(2, .{
                        .kind = .regular_file,
                        .host_fd = nf.handle,
                        .rights_base = wasi_mod.RIGHTS_FD_WRITE | wasi_mod.RIGHTS_FD_FILESTAT_GET | wasi_mod.RIGHTS_POLL_FD_READWRITE,
                        .rights_inheriting = 0,
                    }) catch nf.close(io);
                } else _ = state.fd_table.remove(2);
            },
            .file => |path| {
                const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
                errdefer file.close(io);
                try state.fd_table.insert(2, .{
                    .kind = .regular_file,
                    .host_fd = file.handle,
                    .rights_base = wasi_mod.FILE_BASE_RIGHTS,
                    .rights_inheriting = 0,
                });
            },
        }

        // Preopened directories
        for (self.preopens.items) |p| {
            _ = try state.openMappedDir(p.host_path, p.guest_path);
        }

        return state;
    }
};

fn openNullFile(io: std.Io, comptime mode: enum { read_only, write_only }) ?std.Io.File {
    const null_path = if (comptime builtin.os.tag == .windows) "NUL" else "/dev/null";
    return switch (mode) {
        .read_only => std.Io.Dir.cwd().openFile(io, null_path, .{ .mode = .read_only }) catch null,
        .write_only => std.Io.Dir.cwd().openFile(io, null_path, .{ .mode = .write_only }) catch null,
    };
}

fn freeOwnedList(items: []const []const u8) void {
    for (items) |s| if (s.len > 0) alloc().free(s);
    if (items.len > 0) alloc().free(items);
}

fn readInheritedNulList(io: std.Io, proc_path: []const u8) ![]const []const u8 {
    if (comptime builtin.os.tag != .linux) return &.{};
    const raw = std.Io.Dir.cwd().readFileAlloc(io, proc_path, alloc(), .limited(1024 * 1024)) catch return &.{};
    defer alloc().free(raw);
    var list: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer {
        for (list.items) |s| if (s.len > 0) alloc().free(s);
        list.deinit(alloc());
    }
    var it = std.mem.splitScalar(u8, raw, 0);
    while (it.next()) |entry| {
        if (entry.len == 0) continue;
        try list.append(alloc(), try alloc().dupe(u8, entry));
    }
    return try list.toOwnedSlice(alloc());
}

fn readInheritedEnv(io: std.Io) ![]const []const u8 {
    if (comptime builtin.os.tag == .linux) {
        return readInheritedNulList(io, "/proc/self/environ");
    }
    if (comptime builtin.link_libc and builtin.os.tag != .windows) {
        const environ_ptr = std.c.environ;
        var list: std.ArrayListUnmanaged([]const u8) = .empty;
        errdefer {
            for (list.items) |s| if (s.len > 0) alloc().free(s);
            list.deinit(alloc());
        }
        var i: usize = 0;
        while (environ_ptr[i]) |entry_z| : (i += 1) {
            const slice = std.mem.span(entry_z);
            try list.append(alloc(), try alloc().dupe(u8, slice));
        }
        return try list.toOwnedSlice(alloc());
    }
    return &.{};
}

fn createMemoryStdinFd(io: std.Io, data: []const u8) !std.posix.fd_t {
    if (comptime builtin.os.tag == .linux) {
        const rc = std.os.linux.memfd_create("wamr_wasi_stdin", 0);
        if (std.os.linux.errno(rc) != .SUCCESS) return error.SystemResources;
        const fd: std.posix.fd_t = @intCast(rc);
        errdefer {
            const f = std.Io.File{ .handle = fd, .flags = .{ .nonblocking = false } };
            f.close(io);
        }
        if (data.len > 0) {
            const file = std.Io.File{ .handle = fd, .flags = .{ .nonblocking = false } };
            try file.writeStreamingAll(io, data);
            _ = std.os.linux.lseek(fd, 0, std.os.linux.SEEK.SET);
        }
        return fd;
    }
    if (comptime builtin.os.tag != .windows) {
        var fds: [2]std.posix.fd_t = undefined;
        if (std.posix.errno(std.posix.system.pipe(&fds)) != .SUCCESS) return error.SystemResources;
        const read_fd = fds[0];
        const write_fd = fds[1];
        const rf = std.Io.File{ .handle = read_fd, .flags = .{ .nonblocking = false } };
        errdefer rf.close(io);
        const wf = std.Io.File{ .handle = write_fd, .flags = .{ .nonblocking = false } };
        defer wf.close(io);
        if (data.len > 0) try wf.writeStreamingAll(io, data);
        return read_fd;
    }
    if (comptime builtin.os.tag == .windows) {
        const win = std.os.windows;
        const WinPipe = struct {
            extern "kernel32" fn CreatePipe(hReadPipe: *win.HANDLE, hWritePipe: *win.HANDLE, lpPipeAttributes: ?*anyopaque, nSize: u32) callconv(.winapi) win.BOOL;
        };
        var read_h: win.HANDLE = undefined;
        var write_h: win.HANDLE = undefined;
        const size = std.math.cast(u32, @max(data.len, 4096)) orelse return error.SystemResources;
        if (!WinPipe.CreatePipe(&read_h, &write_h, null, size).toBool()) {
            return error.SystemResources;
        }
        const rf = std.Io.File{ .handle = read_h, .flags = .{ .nonblocking = false } };
        errdefer rf.close(io);
        const wf = std.Io.File{ .handle = write_h, .flags = .{ .nonblocking = false } };
        defer wf.close(io);
        if (data.len > 0) try wf.writeStreamingAll(io, data);
        return read_h;
    }
    return error.Unsupported;
}

// ---------------------------------------------------------------------------
// WasiInstanceObj
// ---------------------------------------------------------------------------

pub const WasiInstanceObj = struct {
    ref_count: std.atomic.Value(usize),
    store: *engine.StoreObj,
    module_name: []u8,
    process_state: *wasi_mod.WasiProcessState,

    pub fn create(
        store: *engine.StoreObj,
        mod_name: []const u8,
        state: *wasi_mod.WasiProcessState,
    ) ?*WasiInstanceObj {
        const owned_name = alloc().dupe(u8, mod_name) catch return null;
        const obj = alloc().create(WasiInstanceObj) catch {
            alloc().free(owned_name);
            return null;
        };
        obj.* = .{
            .ref_count = std.atomic.Value(usize).init(1),
            .store = store,
            .module_name = owned_name,
            .process_state = state,
        };
        return obj;
    }

    pub fn retain(self: *WasiInstanceObj) void {
        _ = self.ref_count.fetchAdd(1, .monotonic);
    }

    pub fn release(self: *WasiInstanceObj) void {
        if (self.ref_count.fetchSub(1, .acq_rel) == 1) {
            self.process_state.deinit();
            if (self.module_name.len > 0) alloc().free(self.module_name);
            alloc().destroy(self);
        }
    }

    pub fn fromC(ptr: ?*c.WasiInstance) ?*WasiInstanceObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasiInstance) ?*const WasiInstanceObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn matchesModule(self: *const WasiInstanceObj, mod_name: []const u8) bool {
        if (std.mem.eql(u8, self.module_name, mod_name)) return true;
        if (isWasiModuleName(self.module_name) and isWasiModuleName(mod_name)) return true;
        return false;
    }
};

// ---------------------------------------------------------------------------
// Exported C API: wasi_config_*
// ---------------------------------------------------------------------------

pub export fn wasi_config_new() callconv(.c) ?*c.WasiConfig {
    return @ptrCast(WasiConfigObj.create() orelse return null);
}

pub export fn wasi_config_delete(cfg: ?*c.WasiConfig) callconv(.c) void {
    const obj = WasiConfigObj.fromC(cfg) orelse return;
    obj.destroy();
}

pub export fn wasi_config_set_argv(
    cfg: ?*c.WasiConfig,
    argc: usize,
    argv: ?[*]const ?[*:0]const u8,
) callconv(.c) bool {
    const obj = WasiConfigObj.fromC(cfg) orelse return false;
    obj.inherit_argv = false;
    obj.clearArgv();
    if (argc == 0) return true;
    const arr = argv orelse return false;
    for (0..argc) |i| {
        const s_z = arr[i] orelse return false;
        const dup = alloc().dupe(u8, std.mem.span(s_z)) catch return false;
        obj.argv.append(alloc(), dup) catch {
            alloc().free(dup);
            return false;
        };
    }
    return true;
}

pub export fn wasi_config_inherit_argv(cfg: ?*c.WasiConfig) callconv(.c) void {
    const obj = WasiConfigObj.fromC(cfg) orelse return;
    obj.clearArgv();
    obj.inherit_argv = true;
}

pub export fn wasi_config_set_env(
    cfg: ?*c.WasiConfig,
    envc: usize,
    names: ?[*]const ?[*:0]const u8,
    values: ?[*]const ?[*:0]const u8,
) callconv(.c) bool {
    const obj = WasiConfigObj.fromC(cfg) orelse return false;
    obj.inherit_env = false;
    obj.clearEnv();
    if (envc == 0) return true;
    const ns = names orelse return false;
    const vs = values orelse return false;
    for (0..envc) |i| {
        const n_z = ns[i] orelse return false;
        const v_z = vs[i] orelse return false;
        const n = std.mem.span(n_z);
        const v = std.mem.span(v_z);
        const entry = std.fmt.allocPrint(alloc(), "{s}={s}", .{ n, v }) catch return false;
        obj.env_vars.append(alloc(), entry) catch {
            alloc().free(entry);
            return false;
        };
    }
    return true;
}

pub export fn wasi_config_inherit_env(cfg: ?*c.WasiConfig) callconv(.c) void {
    const obj = WasiConfigObj.fromC(cfg) orelse return;
    obj.clearEnv();
    obj.inherit_env = true;
}

pub export fn wasi_config_set_stdin_file(cfg: ?*c.WasiConfig, path: ?[*:0]const u8) callconv(.c) bool {
    const obj = WasiConfigObj.fromC(cfg) orelse return false;
    const p_z = path orelse return false;
    const dup = alloc().dupe(u8, std.mem.span(p_z)) catch return false;
    obj.stdin_mode.deinit();
    obj.stdin_mode = .{ .file = dup };
    return true;
}

pub export fn wasi_config_set_stdin_bytes(cfg: ?*c.WasiConfig, binary: ?*c.WasmByteVec) callconv(.c) void {
    const obj = WasiConfigObj.fromC(cfg) orelse return;
    const vec = binary orelse return;
    obj.stdin_mode.deinit();
    if (vec.size > 0 and vec.data != null) {
        const moved = vec.data.?[0..vec.size];
        vec.* = .{ .size = 0, .data = null };
        obj.stdin_mode = .{ .bytes = moved };
    } else {
        vec.* = .{ .size = 0, .data = null };
        obj.stdin_mode = .{ .bytes = &.{} };
    }
}

pub export fn wasi_config_inherit_stdin(cfg: ?*c.WasiConfig) callconv(.c) void {
    const obj = WasiConfigObj.fromC(cfg) orelse return;
    obj.stdin_mode.deinit();
    obj.stdin_mode = .inherit;
}

pub export fn wasi_config_set_stdout_file(cfg: ?*c.WasiConfig, path: ?[*:0]const u8) callconv(.c) bool {
    const obj = WasiConfigObj.fromC(cfg) orelse return false;
    const p_z = path orelse return false;
    const dup = alloc().dupe(u8, std.mem.span(p_z)) catch return false;
    obj.stdout_mode.deinit();
    obj.stdout_mode = .{ .file = dup };
    return true;
}

pub export fn wasi_config_inherit_stdout(cfg: ?*c.WasiConfig) callconv(.c) void {
    const obj = WasiConfigObj.fromC(cfg) orelse return;
    obj.stdout_mode.deinit();
    obj.stdout_mode = .inherit;
}

pub export fn wasi_config_set_stderr_file(cfg: ?*c.WasiConfig, path: ?[*:0]const u8) callconv(.c) bool {
    const obj = WasiConfigObj.fromC(cfg) orelse return false;
    const p_z = path orelse return false;
    const dup = alloc().dupe(u8, std.mem.span(p_z)) catch return false;
    obj.stderr_mode.deinit();
    obj.stderr_mode = .{ .file = dup };
    return true;
}

pub export fn wasi_config_inherit_stderr(cfg: ?*c.WasiConfig) callconv(.c) void {
    const obj = WasiConfigObj.fromC(cfg) orelse return;
    obj.stderr_mode.deinit();
    obj.stderr_mode = .inherit;
}

pub export fn wasi_config_preopen_dir(
    cfg: ?*c.WasiConfig,
    host_path: ?[*:0]const u8,
    guest_path: ?[*:0]const u8,
) callconv(.c) bool {
    const obj = WasiConfigObj.fromC(cfg) orelse return false;
    const hp_z = host_path orelse return false;
    const gp_z = guest_path orelse return false;
    const hp = alloc().dupe(u8, std.mem.span(hp_z)) catch return false;
    const gp = alloc().dupe(u8, std.mem.span(gp_z)) catch {
        alloc().free(hp);
        return false;
    };
    obj.preopens.append(alloc(), .{ .host_path = hp, .guest_path = gp }) catch {
        alloc().free(hp);
        alloc().free(gp);
        return false;
    };
    return true;
}

// ---------------------------------------------------------------------------
// Exported C API: wasi_instance_*
// ---------------------------------------------------------------------------

pub export fn wasi_instance_new(
    store_ptr: ?*c.WasmStore,
    name_ptr: ?[*:0]const u8,
    cfg_ptr: ?*c.WasiConfig,
    trap_out: ?*?*c.WasmTrap,
) callconv(.c) ?*c.WasiInstance {
    if (trap_out) |t| t.* = null;
    // Always take ownership of `config`, even on error.
    const cfg_obj = WasiConfigObj.fromC(cfg_ptr);
    defer if (cfg_obj) |co| co.destroy();

    const store = engine.StoreObj.fromC(store_ptr) orelse {
        if (trap_out) |t| t.* = if (refs.TrapObj.create("null store")) |tr| tr.asC() else null;
        return null;
    };
    const cfg = cfg_obj orelse {
        if (trap_out) |t| t.* = if (refs.TrapObj.create("null wasi config")) |tr| tr.asC() else null;
        return null;
    };
    const mod_name: []const u8 = if (name_ptr) |n| std.mem.span(n) else "wasi_snapshot_preview1";

    const state = cfg.buildProcessState() catch |err| {
        if (trap_out) |t| {
            var buf: [160]u8 = undefined;
            const msg = std.fmt.bufPrint(&buf, "wasi config failed: {s}", .{@errorName(err)}) catch "wasi config failed";
            t.* = if (refs.TrapObj.create(msg)) |tr| tr.asC() else null;
        }
        return null;
    };

    const inst = WasiInstanceObj.create(store, mod_name, state) orelse {
        state.deinit();
        if (trap_out) |t| t.* = if (refs.TrapObj.create("out of memory")) |tr| tr.asC() else null;
        return null;
    };
    return @ptrCast(inst);
}

pub export fn wasi_instance_delete(inst: ?*c.WasiInstance) callconv(.c) void {
    const obj = WasiInstanceObj.fromC(inst) orelse return;
    obj.release();
}

pub export fn wasi_instance_bind_import(
    inst_ptr: ?*const c.WasiInstance,
    import_type_ptr: ?*const c.WasmImporttype,
) callconv(.c) ?*c.WasmExtern {
    const inst = WasiInstanceObj.fromCConst(inst_ptr) orelse return null;
    const imp: *const ty.ImportTypeObj = @ptrCast(@alignCast(import_type_ptr orelse return null));
    if (imp.extern_type.kind != .func) return null;
    if (!inst.matchesModule(imp.module_name.slice())) return null;
    const field = imp.name.slice();
    if (!isKnownWasiFunction(field)) return null;
    const ft_copy = imp.extern_type.copy() orelse return null;
    const fn_obj = func_mod.FuncObj.createWasi(inst.store, ft_copy, @constCast(inst), field) orelse {
        ft_copy.destroy();
        return null;
    };
    return @ptrCast(fn_obj);
}

pub export fn wasi_instance_exit_code(
    inst_ptr: ?*const c.WasiInstance,
    out: ?*u32,
) callconv(.c) bool {
    const inst = WasiInstanceObj.fromCConst(inst_ptr) orelse return false;
    const code = inst.process_state.getExitCode() orelse return false;
    if (out) |dst| dst.* = code;
    return true;
}
