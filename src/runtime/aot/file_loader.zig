//! Loads an on-disk `.cwasm` without retaining the file bytes.
//!
//! Metadata sections are handed to the ordinary byte-slice loader. The text
//! section is read directly into its final anonymous code mapping and changed
//! from writable to executable only after every section and the stable file
//! size have been validated. Manifest piece digests use the same open handle.

const std = @import("std");
const builtin = @import("builtin");
const aot_loader = @import("loader.zig");
const aot_runtime = @import("runtime.zig");
const platform = @import("../../platform/platform.zig");
const shared_code = @import("shared_code.zig");
const types = @import("../common/types.zig");

const Sha256 = @import("../../shared/sha256.zig").Sha256;
const piece_digest = @import("../../shared/piece_digest.zig");
const piece_workers = @import("../../shared/piece_workers.zig");
const max_file_bytes = 256 * 1024 * 1024;
const file_workers = 4;

pub const Error = aot_loader.LoadError || shared_code.Error || error{
    FileNotFound,
    FileTooLarge,
    FileChanged,
    ReadFailed,
    HashMismatch,
};

pub const TestHook = struct {
    context: *anyopaque,
    after_section_header: ?*const fn (context: *anyopaque, section_id: u32) void = null,
    after_piece: ?*const fn (context: *anyopaque, piece_index: usize) void = null,
};

pub const Options = struct {
    expected_digest: ?[Sha256.digest_length]u8 = null,
    test_hook: ?TestHook = null,
    worker_limit: usize = file_workers,
};

pub const LoadedModule = struct {
    module: aot_loader.AotModule,
    code: ?*shared_code.Mapping,
    digest: ?[Sha256.digest_length]u8,
    metadata: std.ArrayList(u8),
    allocator: std.mem.Allocator,

    pub fn deinit(self: *LoadedModule) void {
        if (self.code) |code| code.release();
        aot_loader.unload(&self.module, self.allocator);
        self.metadata.deinit(self.allocator);
        self.* = undefined;
    }
};

pub const Source = union(enum) {
    bytes: []const u8,
    loaded: *const LoadedModule,

    pub fn resolve(self: Source, allocator: std.mem.Allocator) Error!Resolved {
        return switch (self) {
            .loaded => |loaded| .{
                .module = &loaded.module,
                .allocator = allocator,
            },
            .bytes => |bytes| blk: {
                const module = allocator.create(aot_loader.AotModule) catch return error.OutOfMemory;
                errdefer allocator.destroy(module);
                module.* = try aot_loader.load(bytes, allocator);
                break :blk .{
                    .module = module,
                    .owned = module,
                    .allocator = allocator,
                };
            },
        };
    }

    pub fn attachCode(self: Source, inst: *aot_runtime.AotInstance) aot_runtime.RuntimeError!void {
        switch (self) {
            .loaded => |loaded| if (loaded.code) |code| try aot_runtime.attachCodeMapping(inst, code),
            .bytes => {},
        }
    }
};

pub const Resolved = struct {
    module: *const aot_loader.AotModule,
    owned: ?*aot_loader.AotModule = null,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Resolved) void {
        if (self.owned) |module| {
            aot_loader.unload(module, self.allocator);
            self.allocator.destroy(module);
        }
        self.* = undefined;
    }
};

pub fn loadPathIfAot(
    io: std.Io,
    dir: std.Io.Dir,
    path: []const u8,
    allocator: std.mem.Allocator,
) Error!?LoadedModule {
    const file = dir.openFile(io, path, .{}) catch return error.FileNotFound;
    defer file.close(io);
    return loadOpenFileIfAot(io, file, allocator);
}

pub fn loadOpenFileIfAot(
    io: std.Io,
    file: std.Io.File,
    allocator: std.mem.Allocator,
) Error!?LoadedModule {
    const initial_stat = file.stat(io) catch return error.ReadFailed;
    return loadOpenFileIfAotWithStat(io, file, initial_stat, allocator);
}

pub fn loadOpenFileIfAotWithStat(
    io: std.Io,
    file: std.Io.File,
    initial_stat: std.Io.File.Stat,
    allocator: std.mem.Allocator,
) Error!?LoadedModule {
    if (initial_stat.size < 4) return null;
    var front: [64]u8 = undefined;
    const front_len: usize = @intCast(@min(initial_stat.size, front.len));
    const got = file.readPositionalAll(io, front[0..front_len], 0) catch return error.ReadFailed;
    if (got != front_len) return error.FileChanged;
    if (std.mem.readInt(u32, front[0..4], .little) != types.aot_magic)
        return null;
    return try loadOpenFile(
        io,
        file,
        initial_stat,
        allocator,
        .{},
        if (front_len == front.len) &front else null,
    );
}

pub fn loadFromDir(
    io: std.Io,
    dir: std.Io.Dir,
    path: []const u8,
    allocator: std.mem.Allocator,
    options: Options,
) Error!LoadedModule {
    const file = dir.openFile(io, path, .{}) catch return error.FileNotFound;
    if (options.expected_digest) |expected_digest| {
        const initial_stat = file.stat(io) catch {
            file.close(io);
            return error.ReadFailed;
        };
        var prepared = [1]BatchPrepared{try .init(
            io,
            file,
            initial_stat,
            expected_digest,
            allocator,
            options.test_hook,
        )};
        defer prepared[0].deinit();
        var loaded: [1]LoadedModule = undefined;
        try loadPreparedGroup(&prepared, allocator, options.worker_limit, &loaded, null);
        return loaded[0];
    }
    defer file.close(io);
    const initial_stat = file.stat(io) catch return error.ReadFailed;
    return loadOpenFile(io, file, initial_stat, allocator, options, null);
}

pub const BatchEntry = struct {
    path: []const u8,
    expected_digest: [Sha256.digest_length]u8,
};

pub const BatchExtraFile = struct {
    const Failure = enum(u8) {
        none,
        file_changed,
        read_failed,
    };

    io: std.Io,
    file: std.Io.File,
    initial_stat: std.Io.File.Stat,
    bytes: []u8,
    expected_digest: [Sha256.digest_length]u8,
    after_read_context: ?*anyopaque = null,
    after_read: ?*const fn (context: *anyopaque, bytes: []const u8) void = null,
    digest: [Sha256.digest_length]u8 = undefined,
    digests: piece_digest.PieceDigests,
    remaining: std.atomic.Value(usize),
    own_failure: std.atomic.Value(u8) = std.atomic.Value(u8).init(@backingInt(Failure.none)),

    pub fn init(
        io: std.Io,
        file: std.Io.File,
        initial_stat: std.Io.File.Stat,
        bytes: []u8,
        expected_digest: [Sha256.digest_length]u8,
        allocator: std.mem.Allocator,
    ) Error!BatchExtraFile {
        if (initial_stat.size != bytes.len) return error.FileChanged;
        var digests = try piece_digest.PieceDigests.init(allocator, initial_stat.size);
        errdefer digests.deinit();
        return .{
            .io = io,
            .file = file,
            .initial_stat = initial_stat,
            .bytes = bytes,
            .expected_digest = expected_digest,
            .digests = digests,
            .remaining = std.atomic.Value(usize).init(digests.values.len),
        };
    }

    pub fn deinit(self: *BatchExtraFile) void {
        self.digests.deinit();
        self.* = undefined;
    }

    pub fn failure(self: *const BatchExtraFile) ?Error {
        return switch (@as(Failure, @fromBackingInt(self.own_failure.load(.acquire)))) {
            .none => null,
            .file_changed => error.FileChanged,
            .read_failed => error.ReadFailed,
        };
    }

    fn fail(self: *BatchExtraFile, err: Error) Error {
        const recorded: Failure = switch (err) {
            error.FileChanged => .file_changed,
            else => .read_failed,
        };
        _ = self.own_failure.cmpxchgStrong(
            @backingInt(Failure.none),
            @backingInt(recorded),
            .release,
            .monotonic,
        );
        return err;
    }

    fn readPiece(self: *BatchExtraFile, piece_index: usize) Error!void {
        const offset = @as(u64, @intCast(piece_index)) * piece_digest.piece_size;
        const len: usize = @intCast(@min(piece_digest.piece_size, self.initial_stat.size - offset));
        const bytes = self.bytes[@intCast(offset)..][0..len];
        const got = self.file.readPositionalAll(self.io, bytes, offset) catch
            return self.fail(error.ReadFailed);
        if (got != len) return self.fail(error.FileChanged);
        Sha256.hash(bytes, &self.digests.values[piece_index], .{});
        if (self.remaining.fetchSub(1, .acq_rel) != 1) return;

        // A change while reading explains a wrong digest, so it is looked for first.
        const final_stat = self.file.stat(self.io) catch
            return self.fail(error.ReadFailed);
        if (final_stat.size != self.initial_stat.size or
            final_stat.mtime.nanoseconds != self.initial_stat.mtime.nanoseconds)
            return self.fail(error.FileChanged);
        self.digest = self.digests.finish();
        if (!std.mem.eql(u8, &self.digest, &self.expected_digest))
            return error.HashMismatch;
        if (self.after_read) |after_read|
            after_read(self.after_read_context.?, self.bytes);
    }
};

fn readExact(io: std.Io, file: std.Io.File, dest: []u8, offset: u64) Error!void {
    const got = file.readPositionalAll(io, dest, offset) catch return error.ReadFailed;
    if (got != dest.len) return error.FileChanged;
}

fn readCodeExact(io: std.Io, file: std.Io.File, dest: []u8, offset: u64) Error!void {
    if (comptime !platform.macos_jit) return readExact(io, file, dest, offset);
    // MAP_JIT write protection is thread-local, so every worker opens its own
    // window. piece_workers joins them before Writer.seal ends the one of the
    // calling thread, flushes the whole code and makes it executable.
    platform.jitWriteProtect(false);
    // Darwin's kernel rejects pread copyout directly into MAP_JIT pages even
    // while this thread has JIT writes enabled. Keep only one bounded chunk
    // outside the final mapping, then copy it while the MAP_JIT write window is
    // open. The complete text is never duplicated.
    var buffer: [64 * 1024]u8 = undefined;
    var done: usize = 0;
    while (done < dest.len) {
        const n = @min(buffer.len, dest.len - done);
        try readExact(io, file, buffer[0..n], offset + @as(u64, @intCast(done)));
        @memcpy(dest[done..][0..n], buffer[0..n]);
        done += n;
    }
}

fn readRange(
    io: std.Io,
    file: std.Io.File,
    dest: []u8,
    offset: u64,
    worker_limit: usize,
) Error!void {
    if (comptime platform.macos_jit) {
        const Context = struct {
            io: std.Io,
            file: std.Io.File,
            dest: []u8,
            offset: u64,

            fn read(self: *@This(), index: usize) Error!void {
                const start = index * piece_digest.piece_size;
                const len = @min(piece_digest.piece_size, self.dest.len - start);
                try readCodeExact(
                    self.io,
                    self.file,
                    self.dest[start..][0..len],
                    self.offset + @as(u64, @intCast(start)),
                );
            }
        };
        var context: Context = .{ .io = io, .file = file, .dest = dest, .offset = offset };
        const count = piece_digest.pieceCount(dest.len) catch return error.OutOfMemory;
        piece_workers.run(&context, count, worker_limit, Context.read) catch |err| return switch (err) {
            error.FileChanged => error.FileChanged,
            error.ReadFailed => error.ReadFailed,
            else => error.ReadFailed,
        };
        return;
    }
    _ = piece_digest.readFileInto(
        std.heap.page_allocator,
        io,
        file,
        dest,
        offset,
        worker_limit,
        false,
    ) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.FileChanged => error.FileChanged,
        error.ReadFailed => error.ReadFailed,
    };
}

const CanonicalRead = struct {
    io: std.Io,
    file: std.Io.File,
    file_len: u64,
    text_len: u64,
    metadata: []u8,
    code: []u8,
    hook: ?TestHook,

    fn loadPiece(
        self: *@This(),
        index: usize,
        offset: u64,
        len: usize,
        digest: ?*[Sha256.digest_length]u8,
    ) Error!void {
        const text_offset: u64 = 64;
        const suffix_offset = text_offset + self.text_len;
        const end = offset + len;
        var cursor = offset;
        var hasher = Sha256.init(.{});
        const Part = struct { end: u64, bytes: []u8 };
        while (cursor < end) {
            const part: Part = if (cursor < text_offset) part: {
                const next = @min(end, text_offset);
                break :part .{ .end = next, .bytes = self.metadata[@intCast(cursor)..@intCast(next)] };
            } else if (cursor < suffix_offset) part: {
                const next = @min(end, suffix_offset);
                const start: usize = @intCast(cursor - text_offset);
                const dest = self.code[start..][0..@intCast(next - cursor)];
                try readCodeExact(self.io, self.file, dest, cursor);
                break :part .{ .end = next, .bytes = dest };
            } else part: {
                const start: usize = 64 + @as(usize, @intCast(cursor - suffix_offset));
                const dest = self.metadata[start..][0..@intCast(end - cursor)];
                try readExact(self.io, self.file, dest, cursor);
                break :part .{ .end = end, .bytes = dest };
            };

            if (digest != null) hasher.update(part.bytes);
            cursor = part.end;
        }
        if (digest) |out| hasher.final(out);
        if (self.hook) |hook| {
            if (hook.after_piece) |after_piece| after_piece(hook.context, index);
        }
    }

    fn read(self: *@This(), index: usize) Error!void {
        const offset = @as(u64, @intCast(index)) * piece_digest.piece_size;
        const len: usize = @intCast(@min(piece_digest.piece_size, self.file_len - offset));
        try self.loadPiece(index, offset, len, null);
    }

    fn hash(
        self: *@This(),
        index: usize,
        offset: u64,
        len: usize,
        digest: *[Sha256.digest_length]u8,
    ) Error!void {
        try self.loadPiece(index, offset, len, digest);
    }
};

const BatchPrepared = struct {
    io: std.Io,
    file: std.Io.File,
    initial_stat: std.Io.File.Stat,
    file_len: u64,
    text_len: u64,
    metadata: std.ArrayList(u8),
    text_builder: ?shared_code.Builder,
    digests: piece_digest.PieceDigests,
    expected_digest: [Sha256.digest_length]u8,
    allocator: std.mem.Allocator,
    hook: ?TestHook,

    fn init(
        io: std.Io,
        file: std.Io.File,
        initial_stat: std.Io.File.Stat,
        expected_digest: [Sha256.digest_length]u8,
        allocator: std.mem.Allocator,
        hook: ?TestHook,
    ) Error!BatchPrepared {
        errdefer file.close(io);
        const file_len = initial_stat.size;
        if (file_len > max_file_bytes) return error.FileTooLarge;
        if (file_len < 64) return error.InvalidSection;
        var front: [64]u8 = undefined;
        try readExact(io, file, &front, 0);
        if (std.mem.readInt(u32, front[0..4], .little) != types.aot_magic) return error.InvalidMagic;
        if (!types.isSupportedAotVersion(std.mem.readInt(u32, front[4..8], .little))) return error.InvalidVersion;
        const canonical =
            std.mem.readInt(u32, front[8..12], .little) == @backingInt(aot_loader.AotSectionType.target_info) and
            std.mem.readInt(u32, front[12..16], .little) == 40 and
            std.mem.readInt(u32, front[56..60], .little) == @backingInt(aot_loader.AotSectionType.text);
        if (!canonical) return error.InvalidSection;
        const text_len: u64 = std.mem.readInt(u32, front[60..64], .little);
        if (text_len > file_len - 64) return error.UnexpectedEnd;
        if (hook) |test_hook| {
            if (test_hook.after_section_header) |after_section_header| {
                after_section_header(test_hook.context, @backingInt(aot_loader.AotSectionType.target_info));
                after_section_header(test_hook.context, @backingInt(aot_loader.AotSectionType.text));
            }
        }
        const suffix_len: usize = @intCast(file_len - 64 - text_len);
        var metadata: std.ArrayList(u8) = .empty;
        errdefer metadata.deinit(allocator);
        metadata.resize(allocator, 64 + suffix_len) catch return error.OutOfMemory;
        @memcpy(metadata.items[0..64], &front);
        var text_builder: ?shared_code.Builder = null;
        errdefer if (text_builder) |*builder| builder.deinit();
        if (text_len > 0) text_builder = try shared_code.Builder.init(@intCast(text_len));
        var digests = try piece_digest.PieceDigests.init(allocator, file_len);
        errdefer digests.deinit();
        return .{
            .io = io,
            .file = file,
            .initial_stat = initial_stat,
            .file_len = file_len,
            .text_len = text_len,
            .metadata = metadata,
            .text_builder = text_builder,
            .digests = digests,
            .expected_digest = expected_digest,
            .allocator = allocator,
            .hook = hook,
        };
    }

    fn deinit(self: *BatchPrepared) void {
        self.file.close(self.io);
        if (self.text_builder) |*builder| builder.deinit();
        self.metadata.deinit(self.allocator);
        self.digests.deinit();
        self.* = undefined;
    }

    fn readPiece(self: *BatchPrepared, piece_index: usize) Error!void {
        var context: CanonicalRead = .{
            .io = self.io,
            .file = self.file,
            .file_len = self.file_len,
            .text_len = self.text_len,
            .metadata = self.metadata.items,
            .code = if (self.text_builder) |*builder| builder.bytes() else self.metadata.items[0..0],
            .hook = self.hook,
        };
        const offset = @as(u64, @intCast(piece_index)) * piece_digest.piece_size;
        const len: usize = @intCast(@min(piece_digest.piece_size, self.file_len - offset));
        try context.loadPiece(piece_index, offset, len, &self.digests.values[piece_index]);
    }

    fn finish(self: *BatchPrepared) Error!LoadedModule {
        const actual = self.digests.finish();
        if (!std.mem.eql(u8, &actual, &self.expected_digest)) return error.HashMismatch;
        const final_stat = self.file.stat(self.io) catch return error.ReadFailed;
        if (final_stat.size != self.file_len or
            final_stat.mtime.nanoseconds != self.initial_stat.mtime.nanoseconds)
            return error.FileChanged;
        std.mem.writeInt(u32, self.metadata.items[60..64], 0, .little);
        var module = try aot_loader.loadWithOptions(self.metadata.items, self.allocator, .{
            .borrow_data_segment_bytes = true,
            .code_len = if (self.text_builder) |*builder| builder.bytes().len else 0,
        });
        errdefer aot_loader.unload(&module, self.allocator);
        module.text_section = null;
        const code = if (self.text_builder) |*builder| built: {
            const mapping = try builder.finish(self.allocator);
            self.text_builder = null;
            break :built mapping;
        } else null;
        const owned_metadata = self.metadata;
        self.metadata = .empty;
        return .{
            .module = module,
            .code = code,
            .digest = actual,
            .metadata = owned_metadata,
            .allocator = self.allocator,
        };
    }
};

fn loadPreparedGroup(
    prepared: []BatchPrepared,
    allocator: std.mem.Allocator,
    worker_limit: usize,
    loaded: []LoadedModule,
    extra: ?*BatchExtraFile,
) Error!void {
    std.debug.assert(prepared.len == loaded.len);
    const Job = struct { module: usize, piece: usize };
    var jobs: std.ArrayList(Job) = .empty;
    defer jobs.deinit(allocator);
    var total_pieces: usize = if (extra) |file| file.digests.values.len else 0;
    for (prepared) |*item| total_pieces += item.digests.values.len;
    try jobs.ensureTotalCapacity(allocator, total_pieces);
    for (prepared, 0..) |*item, module_index| {
        for (0..item.digests.values.len) |piece_index|
            jobs.appendAssumeCapacity(.{ .module = module_index, .piece = piece_index });
    }
    const Context = struct {
        prepared: []BatchPrepared,
        jobs: []const Job,
        extra: ?*BatchExtraFile,

        fn run(self: *@This(), index: usize) Error!void {
            if (self.extra) |file| {
                if (index < file.digests.values.len) return file.readPiece(index);
                const job = self.jobs[index - file.digests.values.len];
                return self.prepared[job.module].readPiece(job.piece);
            }
            const job = self.jobs[index];
            try self.prepared[job.module].readPiece(job.piece);
        }
    };
    var context: Context = .{ .prepared = prepared, .jobs = jobs.items, .extra = extra };
    piece_workers.run(&context, total_pieces, worker_limit, Context.run) catch |err|
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.FileChanged => error.FileChanged,
            error.ReadFailed => error.ReadFailed,
            else => error.ReadFailed,
        };

    var finished: usize = 0;
    errdefer {
        for (loaded[0..finished]) |*module| module.deinit();
    }
    for (prepared, loaded) |*item, *module| {
        module.* = try item.finish();
        finished += 1;
    }
}

pub fn loadManyFromDir(
    io: std.Io,
    dir: std.Io.Dir,
    entries: []const BatchEntry,
    allocator: std.mem.Allocator,
    worker_limit: usize,
) Error![]LoadedModule {
    return loadManyFromDirWithExtra(io, dir, entries, allocator, worker_limit, null);
}

pub fn loadManyFromDirWithExtra(
    io: std.Io,
    dir: std.Io.Dir,
    entries: []const BatchEntry,
    allocator: std.mem.Allocator,
    worker_limit: usize,
    extra: ?*BatchExtraFile,
) Error![]LoadedModule {
    const loaded = allocator.alloc(LoadedModule, entries.len) catch return error.OutOfMemory;
    var loaded_count: usize = 0;
    errdefer {
        for (loaded[0..loaded_count]) |*module| module.deinit();
        allocator.free(loaded);
    }

    const max_open_files: usize = 64;
    var group_start: usize = 0;
    var first_group = true;
    while (group_start < entries.len or (first_group and extra != null)) {
        const wanted_end = @min(group_start + max_open_files, entries.len);
        var group_end = group_start;
        {
            var prepared: std.ArrayList(BatchPrepared) = .empty;
            defer {
                for (prepared.items) |*item| item.deinit();
                prepared.deinit(allocator);
            }
            try prepared.ensureTotalCapacity(allocator, wanted_end - group_start);
            open_files: for (entries[group_start..wanted_end]) |entry| {
                const file = dir.openFile(io, entry.path, .{}) catch |err| switch (err) {
                    error.ProcessFdQuotaExceeded, error.SystemFdQuotaExceeded => {
                        if (prepared.items.len == 0) return error.FileNotFound;
                        break :open_files;
                    },
                    else => return error.FileNotFound,
                };
                const initial_stat = file.stat(io) catch {
                    file.close(io);
                    return error.ReadFailed;
                };
                prepared.appendAssumeCapacity(try BatchPrepared.init(
                    io,
                    file,
                    initial_stat,
                    entry.expected_digest,
                    allocator,
                    null,
                ));
                group_end += 1;
            }
            try loadPreparedGroup(
                prepared.items,
                allocator,
                worker_limit,
                loaded[group_start..group_end],
                if (first_group) extra else null,
            );
        }
        first_group = false;
        loaded_count = group_end;
        group_start = group_end;
    }
    return loaded;
}

fn appendSlice(list: *std.ArrayList(u8), allocator: std.mem.Allocator, bytes: []const u8) Error!void {
    list.appendSlice(allocator, bytes) catch return error.OutOfMemory;
}

fn loadOpenFile(
    io: std.Io,
    file: std.Io.File,
    initial_stat: std.Io.File.Stat,
    allocator: std.mem.Allocator,
    options: Options,
    prefetched_front: ?*const [64]u8,
) Error!LoadedModule {
    const file_len = initial_stat.size;
    if (file_len > max_file_bytes) return error.FileTooLarge;
    if (file_len < 8) return error.UnexpectedEnd;

    var metadata: std.ArrayList(u8) = .empty;
    defer metadata.deinit(allocator);
    var digest: ?[Sha256.digest_length]u8 = null;
    var text_builder: ?shared_code.Builder = null;
    defer if (text_builder) |*builder| builder.deinit();

    // The emitter's canonical layout starts with the fixed 40-byte target
    // section and then text. Read that 64-byte prefix once, text once, and the
    // metadata suffix once. The ordinary parser below still validates every
    // suffix section and is the fallback for any other valid order.
    var offset: u64 = 0;
    if (file_len >= 64) {
        const front: [64]u8 = if (prefetched_front) |bytes| bytes.* else blk: {
            var bytes: [64]u8 = undefined;
            try readExact(io, file, &bytes, 0);
            break :blk bytes;
        };
        if (std.mem.readInt(u32, front[0..4], .little) != types.aot_magic) return error.InvalidMagic;
        if (!types.isSupportedAotVersion(std.mem.readInt(u32, front[4..8], .little))) return error.InvalidVersion;
        const canonical =
            std.mem.readInt(u32, front[8..12], .little) == @backingInt(aot_loader.AotSectionType.target_info) and
            std.mem.readInt(u32, front[12..16], .little) == 40 and
            std.mem.readInt(u32, front[56..60], .little) == @backingInt(aot_loader.AotSectionType.text);
        if (canonical) {
            const text_len: u64 = std.mem.readInt(u32, front[60..64], .little);
            if (text_len > file_len - 64) return error.UnexpectedEnd;
            if (options.test_hook) |hook| {
                if (hook.after_section_header) |after_section_header| {
                    after_section_header(hook.context, @backingInt(aot_loader.AotSectionType.target_info));
                    after_section_header(hook.context, @backingInt(aot_loader.AotSectionType.text));
                }
            }
            const suffix_offset = 64 + text_len;
            const suffix_len: usize = @intCast(file_len - suffix_offset);
            metadata.resize(allocator, 64 + suffix_len) catch return error.OutOfMemory;
            @memcpy(metadata.items[0..64], &front);
            if (text_len > 0) {
                text_builder = try shared_code.Builder.init(@intCast(text_len));
            }
            var read_context: CanonicalRead = .{
                .io = io,
                .file = file,
                .file_len = file_len,
                .text_len = text_len,
                .metadata = metadata.items,
                .code = if (text_builder) |*builder| builder.bytes() else metadata.items[0..0],
                .hook = options.test_hook,
            };
            if (options.expected_digest) |expected| {
                const actual = piece_digest.hashWith(
                    allocator,
                    file_len,
                    options.worker_limit,
                    &read_context,
                    CanonicalRead.hash,
                ) catch |err| return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    error.FileChanged => error.FileChanged,
                    error.ReadFailed => error.ReadFailed,
                    else => error.ReadFailed,
                };
                if (!std.mem.eql(u8, &actual, &expected)) return error.HashMismatch;
                digest = actual;
            } else {
                const count = piece_digest.pieceCount(file_len) catch return error.OutOfMemory;
                piece_workers.run(
                    &read_context,
                    count,
                    options.worker_limit,
                    CanonicalRead.read,
                ) catch |err| return switch (err) {
                    error.FileChanged => error.FileChanged,
                    error.ReadFailed => error.ReadFailed,
                    else => error.ReadFailed,
                };
            }
            std.mem.writeInt(u32, metadata.items[60..64], 0, .little);
            offset = file_len;
        }
    }

    if (offset == 0) {
        if (options.expected_digest != null) return error.InvalidSection;
        var header: [8]u8 = undefined;
        try readExact(io, file, &header, 0);
        if (std.mem.readInt(u32, header[0..4], .little) != types.aot_magic) return error.InvalidMagic;
        if (!types.isSupportedAotVersion(std.mem.readInt(u32, header[4..8], .little))) return error.InvalidVersion;
        try appendSlice(&metadata, allocator, &header);
        offset = header.len;
    }

    while (offset < file_len) {
        if (file_len - offset < 8) return error.UnexpectedEnd;
        var section_header: [8]u8 = undefined;
        try readExact(io, file, &section_header, offset);
        const section_id = std.mem.readInt(u32, section_header[0..4], .little);
        const section_len: u64 = std.mem.readInt(u32, section_header[4..8], .little);
        offset += section_header.len;
        if (section_len > file_len - offset) return error.UnexpectedEnd;
        if (options.test_hook) |hook| {
            if (hook.after_section_header) |after_section_header|
                after_section_header(hook.context, section_id);
        }

        if (section_id == @backingInt(aot_loader.AotSectionType.text)) {
            if (text_builder != null) return error.InvalidSection;
            var metadata_header = section_header;
            std.mem.writeInt(u32, metadata_header[4..8], 0, .little);
            try appendSlice(&metadata, allocator, &metadata_header);
            if (section_len > 0) {
                text_builder = try shared_code.Builder.init(@intCast(section_len));
                try readRange(io, file, text_builder.?.bytes(), offset, options.worker_limit);
            }
        } else {
            try appendSlice(&metadata, allocator, &section_header);
            const old_len = metadata.items.len;
            const payload_len: usize = @intCast(section_len);
            metadata.resize(allocator, old_len + payload_len) catch return error.OutOfMemory;
            try readExact(io, file, metadata.items[old_len..], offset);
        }
        offset += section_len;
    }

    const final_stat = file.stat(io) catch return error.ReadFailed;
    if (final_stat.size != file_len or
        final_stat.mtime.nanoseconds != initial_stat.mtime.nanoseconds)
        return error.FileChanged;
    var module = try aot_loader.loadWithOptions(metadata.items, allocator, .{
        .borrow_data_segment_bytes = true,
        .code_len = if (text_builder) |*builder| builder.bytes().len else 0,
    });
    errdefer aot_loader.unload(&module, allocator);
    module.text_section = null;
    const code = if (text_builder) |*builder| built: {
        const mapping = try builder.finish(allocator);
        text_builder = null;
        break :built mapping;
    } else null;
    const owned_metadata = metadata;
    metadata = .empty;
    return .{
        .module = module,
        .code = code,
        .digest = digest,
        .metadata = owned_metadata,
        .allocator = allocator,
    };
}

test "component batch extra remembers a final file change" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const source = "component bytes";
    try tmp.dir.writeFile(io, .{ .sub_path = "component.wasm", .data = source });
    const file = try tmp.dir.openFile(io, "component.wasm", .{});
    const initial_stat = try file.stat(io);
    // The digest does not match either; the change is the better explanation.
    const expected = try piece_digest.hashBytes(allocator, "component older");
    const bytes = try allocator.alloc(u8, source.len);
    defer allocator.free(bytes);
    var extra = try BatchExtraFile.init(
        io,
        file,
        initial_stat,
        bytes,
        expected,
        allocator,
    );
    defer {
        file.close(io);
        extra.deinit();
    }

    const changed_ns = initial_stat.mtime.nanoseconds + 2 * std.time.ns_per_s;
    const changed = std.posix.timespec{
        .sec = @intCast(@divFloor(changed_ns, std.time.ns_per_s)),
        .nsec = @intCast(@mod(changed_ns, std.time.ns_per_s)),
    };
    const times = [2]std.posix.timespec{ changed, changed };
    if (std.posix.errno(std.posix.system.futimens(file.handle, &times)) != .SUCCESS)
        return error.SkipZigTest;

    try std.testing.expectError(error.FileChanged, extra.readPiece(0));
    try std.testing.expect(extra.failure().? == error.FileChanged);
}

test "on-disk loader rejects a section beyond the fixed file size" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var bytes: [16]u8 = @splat(0);
    std.mem.writeInt(u32, bytes[0..4], types.aot_magic, .little);
    std.mem.writeInt(u32, bytes[4..8], types.aot_version, .little);
    std.mem.writeInt(u32, bytes[8..12], @backingInt(aot_loader.AotSectionType.text), .little);
    std.mem.writeInt(u32, bytes[12..16], 1, .little);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "short.cwasm", .data = &bytes });
    try std.testing.expectError(
        error.UnexpectedEnd,
        loadFromDir(std.testing.io, tmp.dir, "short.cwasm", std.testing.allocator, .{}),
    );
}

fn appendU32(out: *std.ArrayList(u8), allocator: std.mem.Allocator, value: u32) !void {
    try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, value)));
}

fn appendSection(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    section: aot_loader.AotSectionType,
    bytes: []const u8,
) !void {
    try appendU32(out, allocator, @backingInt(section));
    try appendU32(out, allocator, @intCast(bytes.len));
    try out.appendSlice(allocator, bytes);
}

fn testAotWithTextLen(allocator: std.mem.Allocator, result: u8, text_len: usize) ![]u8 {
    var code_storage: [8]u8 = undefined;
    const code: []const u8 = switch (builtin.cpu.arch) {
        .x86_64 => &.{ 0xB8, result, 0, 0, 0, 0xC3 },
        .aarch64 => blk: {
            const instruction: u32 = 0x5280_0000 | @as(u32, result) << 5;
            std.mem.writeInt(u32, code_storage[0..4], instruction, .little);
            std.mem.writeInt(u32, code_storage[4..8], 0xD65F_03C0, .little);
            break :blk &code_storage;
        },
        else => return error.SkipZigTest,
    };
    if (text_len < code.len) return error.TestUnexpectedResult;
    const text = try allocator.alloc(u8, text_len);
    defer allocator.free(text);
    @memset(text, 0);
    @memcpy(text[0..code.len], code);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try appendU32(&out, allocator, types.aot_magic);
    try appendU32(&out, allocator, types.aot_version);

    var target_info: [40]u8 = @splat(0);
    std.mem.writeInt(u16, target_info[0..2], 1, .little);
    std.mem.writeInt(u16, target_info[4..6], 2, .little);
    switch (builtin.cpu.arch) {
        .x86_64 => {
            std.mem.writeInt(u16, target_info[6..8], 0x3e, .little);
            @memcpy(target_info[16..32], "x86_64\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
        },
        .aarch64 => {
            std.mem.writeInt(u16, target_info[6..8], 0xb7, .little);
            @memcpy(target_info[16..32], "aarch64\x00\x00\x00\x00\x00\x00\x00\x00\x00");
        },
        else => unreachable,
    }
    try appendSection(&out, allocator, .target_info, &target_info);
    try appendSection(&out, allocator, .text, text);

    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(allocator);
    try appendU32(&data, allocator, 2);
    try data.append(allocator, 0);
    try appendU32(&data, allocator, 0);
    try data.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u64, 0)));
    try appendU32(&data, allocator, 3);
    try data.appendSlice(allocator, "xyz");
    try data.append(allocator, 2);
    try appendU32(&data, allocator, 0);
    try appendU32(&data, allocator, 3);
    try data.appendSlice(allocator, "abc");
    try appendSection(&out, allocator, .data, data.items);

    var elem: std.ArrayList(u8) = .empty;
    defer elem.deinit(allocator);
    try appendU32(&elem, allocator, 2);
    try elem.append(allocator, 0);
    try appendU32(&elem, allocator, 0);
    try elem.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u64, 0)));
    try appendU32(&elem, allocator, 1);
    try appendU32(&elem, allocator, 0);
    try elem.append(allocator, 2);
    try appendU32(&elem, allocator, 0);
    try appendU32(&elem, allocator, 1);
    try appendU32(&elem, allocator, 0);
    try appendSection(&out, allocator, .elem, elem.items);

    var names: std.ArrayList(u8) = .empty;
    defer names.deinit(allocator);
    try appendU32(&names, allocator, 1);
    try appendU32(&names, allocator, 0);
    try appendU32(&names, allocator, 6);
    try names.appendSlice(allocator, "answer");
    try appendSection(&out, allocator, .name, names.items);

    var functions: [12]u8 = undefined;
    std.mem.writeInt(u32, functions[0..4], 1, .little);
    std.mem.writeInt(u32, functions[4..8], 0, .little);
    std.mem.writeInt(u32, functions[8..12], 0, .little);
    try appendSection(&out, allocator, .function, &functions);
    return out.toOwnedSlice(allocator);
}

fn testAot(allocator: std.mem.Allocator, result: u8) ![]u8 {
    const text_len = switch (builtin.cpu.arch) {
        .x86_64 => 6,
        .aarch64 => 8,
        else => return error.SkipZigTest,
    };
    return testAotWithTextLen(allocator, result, text_len);
}

fn callTestCode(code: *const shared_code.Mapping) i32 {
    const f: *const fn () callconv(.c) i32 = @ptrCast(@alignCast(code.code.addr));
    return f();
}

test "on-disk loader retains metadata but not source text" {
    const allocator = std.testing.allocator;
    const bytes = try testAot(allocator, 42);
    defer allocator.free(bytes);
    const digest = try piece_digest.hashBytes(allocator, bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "module.cwasm", .data = bytes });
    var loaded = try loadFromDir(std.testing.io, tmp.dir, "module.cwasm", allocator, .{
        .expected_digest = digest,
    });
    defer loaded.deinit();
    try std.testing.expectEqual(@as(?[]const u8, null), loaded.module.text_section);
    try std.testing.expectEqualStrings("xyz", loaded.module.data_segments[0].data);
    try std.testing.expectEqualStrings("abc", loaded.module.data_segments[1].data);
    try std.testing.expectEqual(@as(u32, 0), loaded.module.elem_segments[0].func_indices[0]);
    try std.testing.expectEqual(@as(u32, 0), loaded.module.elem_segments[1].func_indices[0]);
    try std.testing.expectEqualStrings("answer", loaded.module.function_names[0].name);
    try std.testing.expectEqual(@as(i32, 42), callTestCode(loaded.code.?));
}

test "on-disk loader detects truncate and growth before text" {
    const allocator = std.testing.allocator;
    const bytes = try testAot(allocator, 42);
    defer allocator.free(bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const Mutation = struct {
        file: std.Io.File,
        new_len: u64,
        fired: bool = false,

        fn run(raw: *anyopaque, section_id: u32) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.fired or section_id != @backingInt(aot_loader.AotSectionType.text)) return;
            self.fired = true;
            self.file.setLength(std.testing.io, self.new_len) catch @panic("test mutation failed");
        }
    };
    for ([_]u64{ @intCast(bytes.len - 1), @intCast(bytes.len + 1) }) |new_len| {
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "changing.cwasm", .data = bytes });
        const writer = try tmp.dir.openFile(std.testing.io, "changing.cwasm", .{ .mode = .read_write });
        defer writer.close(std.testing.io);
        var mutation: Mutation = .{ .file = writer, .new_len = new_len };
        try std.testing.expectError(
            error.FileChanged,
            loadFromDir(std.testing.io, tmp.dir, "changing.cwasm", allocator, .{
                .test_hook = .{ .context = &mutation, .after_section_header = Mutation.run },
            }),
        );
        try std.testing.expect(mutation.fired);
    }
}

test "replacing the path cannot change loaded code" {
    const allocator = std.testing.allocator;
    const original = try testAot(allocator, 42);
    defer allocator.free(original);
    const replacement = try testAot(allocator, 7);
    defer allocator.free(replacement);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "module.cwasm", .data = original });
    var loaded = try loadFromDir(std.testing.io, tmp.dir, "module.cwasm", allocator, .{});
    defer loaded.deinit();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "replacement.cwasm", .data = replacement });
    try tmp.dir.deleteFile(std.testing.io, "module.cwasm");
    try tmp.dir.rename("replacement.cwasm", tmp.dir, "module.cwasm", std.testing.io);
    try std.testing.expectEqual(@as(i32, 42), callTestCode(loaded.code.?));
}

test "on-disk loader hashes the bytes in executable memory" {
    const allocator = std.testing.allocator;
    const bytes = try testAot(allocator, 42);
    defer allocator.free(bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "module.cwasm", .data = bytes });
    try std.testing.expectError(
        error.HashMismatch,
        loadFromDir(std.testing.io, tmp.dir, "module.cwasm", allocator, .{
            .expected_digest = @splat(0),
        }),
    );
}

test "on-disk digest cannot authenticate bytes changed between pieces" {
    const allocator = std.testing.allocator;
    const bytes = try testAotWithTextLen(allocator, 42, piece_digest.piece_size * 2);
    defer allocator.free(bytes);
    const digest = try piece_digest.hashBytes(allocator, bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "changing.cwasm", .data = bytes });
    const writer = try tmp.dir.openFile(std.testing.io, "changing.cwasm", .{ .mode = .read_write });
    defer writer.close(std.testing.io);

    const Mutation = struct {
        file: std.Io.File,
        fired: bool = false,

        fn run(raw: *anyopaque, piece_index: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.fired or piece_index != 0) return;
            self.fired = true;
            self.file.writePositionalAll(
                std.testing.io,
                &.{0xff},
                piece_digest.piece_size + 64,
            ) catch @panic("test mutation failed");
        }
    };
    var mutation: Mutation = .{ .file = writer };
    try std.testing.expectError(
        error.HashMismatch,
        loadFromDir(std.testing.io, tmp.dir, "changing.cwasm", allocator, .{
            .expected_digest = digest,
            .test_hook = .{ .context = &mutation, .after_piece = Mutation.run },
            .worker_limit = 1,
        }),
    );
    try std.testing.expect(mutation.fired);
}

test "large authenticated and unauthenticated mappings execute" {
    const allocator = std.testing.allocator;
    const bytes = try testAotWithTextLen(allocator, 42, piece_digest.piece_size * 4);
    defer allocator.free(bytes);
    const digest = try piece_digest.hashBytes(allocator, bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "large.cwasm", .data = bytes });

    for ([_]?[Sha256.digest_length]u8{ digest, null }) |expected_digest| {
        var loaded = try loadFromDir(std.testing.io, tmp.dir, "large.cwasm", allocator, .{
            .expected_digest = expected_digest,
        });
        defer loaded.deinit();
        try std.testing.expectEqual(@as(i32, 42), callTestCode(loaded.code.?));
    }
}

test "on-disk loader refuses a function that starts after the code" {
    const allocator = std.testing.allocator;
    const bytes = try testAot(allocator, 42);
    defer allocator.free(bytes);
    // The function section comes last: its only entry is the offset, then the type.
    std.mem.writeInt(u32, bytes[bytes.len - 8 ..][0..4], 0x10_0000, .little);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "damaged.cwasm", .data = bytes });
    try std.testing.expectError(
        error.InvalidFunctionOffset,
        loadFromDir(std.testing.io, tmp.dir, "damaged.cwasm", allocator, .{}),
    );
    try std.testing.expectError(error.InvalidFunctionOffset, aot_loader.load(bytes, allocator));
}

test "batch loader authenticates and executes multiple cores" {
    const allocator = std.testing.allocator;
    const first = try testAotWithTextLen(allocator, 17, piece_digest.piece_size * 2);
    defer allocator.free(first);
    const second = try testAotWithTextLen(allocator, 42, piece_digest.piece_size * 2);
    defer allocator.free(second);
    // A core that uses a memory other than the first has the higher version.
    std.mem.writeInt(u32, second[4..8], types.aot_indexed_memory_version, .little);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "first.cwasm", .data = first });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "second.cwasm", .data = second });
    const entries = [_]BatchEntry{
        .{ .path = "first.cwasm", .expected_digest = try piece_digest.hashBytes(allocator, first) },
        .{ .path = "second.cwasm", .expected_digest = try piece_digest.hashBytes(allocator, second) },
    };
    const loaded = try loadManyFromDir(
        std.testing.io,
        tmp.dir,
        &entries,
        allocator,
        4,
    );
    defer {
        for (loaded) |*module| module.deinit();
        allocator.free(loaded);
    }
    try std.testing.expectEqual(@as(i32, 17), callTestCode(loaded[0].code.?));
    try std.testing.expectEqual(@as(i32, 42), callTestCode(loaded[1].code.?));
}

test "batch loader bounds open files across many cores" {
    const allocator = std.testing.allocator;
    const bytes = try testAot(allocator, 42);
    defer allocator.free(bytes);
    const digest = try piece_digest.hashBytes(allocator, bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const count = 300;
    const entries = try allocator.alloc(BatchEntry, count);
    defer allocator.free(entries);
    var names: [count][24]u8 = undefined;
    for (entries, 0..) |*entry, index| {
        const name = try std.fmt.bufPrint(&names[index], "core-{d}.cwasm", .{index});
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = name, .data = bytes });
        entry.* = .{ .path = name, .expected_digest = digest };
    }

    const loaded = try loadManyFromDir(std.testing.io, tmp.dir, entries, allocator, 4);
    defer {
        for (loaded) |*module| module.deinit();
        allocator.free(loaded);
    }
    try std.testing.expectEqual(@as(usize, count), loaded.len);
}

test "batch loader releases earlier mappings on later errors" {
    const allocator = std.testing.allocator;
    const first = try testAot(allocator, 17);
    defer allocator.free(first);
    const second = try testAotWithTextLen(allocator, 42, piece_digest.piece_size * 2);
    defer allocator.free(second);
    const first_digest = try piece_digest.hashBytes(allocator, first);
    const second_digest = try piece_digest.hashBytes(allocator, second);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "first.cwasm", .data = first });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "second.cwasm", .data = second });
    const before = aot_runtime.JitCodeCache.residentBytes();

    const wrong = [_]BatchEntry{
        .{ .path = "first.cwasm", .expected_digest = first_digest },
        .{ .path = "second.cwasm", .expected_digest = @splat(0) },
    };
    try std.testing.expectError(
        error.HashMismatch,
        loadManyFromDir(std.testing.io, tmp.dir, &wrong, allocator, 1),
    );
    try std.testing.expectEqual(before, aot_runtime.JitCodeCache.residentBytes());

    const missing = [_]BatchEntry{
        .{ .path = "first.cwasm", .expected_digest = first_digest },
        .{ .path = "missing.cwasm", .expected_digest = second_digest },
    };
    try std.testing.expectError(
        error.FileNotFound,
        loadManyFromDir(std.testing.io, tmp.dir, &missing, allocator, 1),
    );
    try std.testing.expectEqual(before, aot_runtime.JitCodeCache.residentBytes());

    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "second.cwasm",
        .data = second[0 .. second.len - 1],
    });
    const truncated = [_]BatchEntry{
        .{ .path = "first.cwasm", .expected_digest = first_digest },
        .{ .path = "second.cwasm", .expected_digest = second_digest },
    };
    try std.testing.expectError(
        error.HashMismatch,
        loadManyFromDir(std.testing.io, tmp.dir, &truncated, allocator, 1),
    );
    try std.testing.expectEqual(before, aot_runtime.JitCodeCache.residentBytes());
}

test "batch loader rejects a noncanonical later core for fallback" {
    const allocator = std.testing.allocator;
    const canonical = try testAot(allocator, 42);
    defer allocator.free(canonical);
    const text_len = std.mem.readInt(u32, canonical[60..64], .little);
    const text_end = 64 + text_len;
    var noncanonical: std.ArrayList(u8) = .empty;
    defer noncanonical.deinit(allocator);
    try noncanonical.appendSlice(allocator, canonical[0..56]);
    try noncanonical.appendSlice(allocator, canonical[text_end..]);
    try noncanonical.appendSlice(allocator, canonical[56..text_end]);
    const canonical_digest = try piece_digest.hashBytes(allocator, canonical);
    const noncanonical_digest = try piece_digest.hashBytes(allocator, noncanonical.items);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "first.cwasm", .data = canonical });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "second.cwasm", .data = noncanonical.items });
    const entries = [_]BatchEntry{
        .{ .path = "first.cwasm", .expected_digest = canonical_digest },
        .{ .path = "second.cwasm", .expected_digest = noncanonical_digest },
    };
    try std.testing.expectError(
        error.InvalidSection,
        loadManyFromDir(std.testing.io, tmp.dir, &entries, allocator, 1),
    );
    var parsed = try aot_loader.load(noncanonical.items, allocator);
    defer aot_loader.unload(&parsed, allocator);
    try std.testing.expectEqual(@as(usize, 1), parsed.func_offsets.len);
}
