//! Loads an on-disk `.cwasm` without retaining the file bytes.
//!
//! Metadata sections are handed to the ordinary byte-slice loader. The text
//! section is read exactly once, directly into its final anonymous code
//! mapping, hashed there, and changed from writable to executable only after
//! every section and the stable file size have been validated.

const std = @import("std");
const aot_loader = @import("loader.zig");
const aot_runtime = @import("runtime.zig");
const platform = @import("../../platform/platform.zig");
const shared_code = @import("shared_code.zig");
const types = @import("../common/types.zig");

const Sha256 = @import("../../shared/sha256.zig").Sha256;
const max_file_bytes = 256 * 1024 * 1024;

pub const Error = aot_loader.LoadError || shared_code.Error || error{
    FileNotFound,
    FileTooLarge,
    FileChanged,
    ReadFailed,
    HashMismatch,
};

pub const TestHook = struct {
    context: *anyopaque,
    after_section_header: *const fn (context: *anyopaque, section_id: u32) void,
};

pub const Options = struct {
    expected_digest: ?[Sha256.digest_length]u8 = null,
    test_hook: ?TestHook = null,
};

pub const LoadedModule = struct {
    module: aot_loader.AotModule,
    code: ?*shared_code.Mapping,
    digest: ?[Sha256.digest_length]u8,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *LoadedModule) void {
        if (self.code) |code| code.release();
        aot_loader.unload(&self.module, self.allocator);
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
    defer file.close(io);
    const initial_stat = file.stat(io) catch return error.ReadFailed;
    return loadOpenFile(io, file, initial_stat, allocator, options, null);
}

fn readExact(io: std.Io, file: std.Io.File, dest: []u8, offset: u64) Error!void {
    const got = file.readPositionalAll(io, dest, offset) catch return error.ReadFailed;
    if (got != dest.len) return error.FileChanged;
}

fn readCodeExact(io: std.Io, file: std.Io.File, dest: []u8, offset: u64) Error!void {
    if (comptime !platform.macos_jit) return readExact(io, file, dest, offset);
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
    // Manifests provide a trusted digest, so hash the exact text bytes that
    // will execute. A standalone core has no digest to compare; stable file
    // metadata before/after the positional reads detects in-place changes.
    var hasher: ?Sha256 = if (options.expected_digest != null) Sha256.init(.{}) else null;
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
        if (std.mem.readInt(u32, front[4..8], .little) != types.aot_version) return error.InvalidVersion;
        const canonical =
            std.mem.readInt(u32, front[8..12], .little) == @backingInt(aot_loader.AotSectionType.target_info) and
            std.mem.readInt(u32, front[12..16], .little) == 40 and
            std.mem.readInt(u32, front[56..60], .little) == @backingInt(aot_loader.AotSectionType.text);
        if (canonical) {
            const text_len: u64 = std.mem.readInt(u32, front[60..64], .little);
            if (text_len > file_len - 64) return error.UnexpectedEnd;
            if (options.test_hook) |hook| {
                hook.after_section_header(hook.context, @backingInt(aot_loader.AotSectionType.target_info));
                hook.after_section_header(hook.context, @backingInt(aot_loader.AotSectionType.text));
            }
            const suffix_offset = 64 + text_len;
            const suffix_len: usize = @intCast(file_len - suffix_offset);
            metadata.resize(allocator, 64 + suffix_len) catch return error.OutOfMemory;
            @memcpy(metadata.items[0..64], &front);
            std.mem.writeInt(u32, metadata.items[60..64], 0, .little);
            if (hasher) |*h| h.update(&front);
            if (text_len > 0) {
                text_builder = try shared_code.Builder.init(@intCast(text_len));
                try readCodeExact(io, file, text_builder.?.bytes(), 64);
                if (hasher) |*h| h.update(text_builder.?.bytes());
            }
            try readExact(io, file, metadata.items[64..], suffix_offset);
            if (hasher) |*h| h.update(metadata.items[64..]);
            offset = file_len;
        }
    }

    if (offset == 0) {
        var header: [8]u8 = undefined;
        try readExact(io, file, &header, 0);
        if (std.mem.readInt(u32, header[0..4], .little) != types.aot_magic) return error.InvalidMagic;
        if (std.mem.readInt(u32, header[4..8], .little) != types.aot_version) return error.InvalidVersion;
        try appendSlice(&metadata, allocator, &header);
        if (hasher) |*h| h.update(&header);
        offset = header.len;
    }

    while (offset < file_len) {
        if (file_len - offset < 8) return error.UnexpectedEnd;
        var section_header: [8]u8 = undefined;
        try readExact(io, file, &section_header, offset);
        if (hasher) |*h| h.update(&section_header);
        const section_id = std.mem.readInt(u32, section_header[0..4], .little);
        const section_len: u64 = std.mem.readInt(u32, section_header[4..8], .little);
        offset += section_header.len;
        if (section_len > file_len - offset) return error.UnexpectedEnd;
        if (options.test_hook) |hook| hook.after_section_header(hook.context, section_id);

        if (section_id == @backingInt(aot_loader.AotSectionType.text)) {
            if (text_builder != null) return error.InvalidSection;
            var metadata_header = section_header;
            std.mem.writeInt(u32, metadata_header[4..8], 0, .little);
            try appendSlice(&metadata, allocator, &metadata_header);
            if (section_len > 0) {
                text_builder = try shared_code.Builder.init(@intCast(section_len));
                try readCodeExact(io, file, text_builder.?.bytes(), offset);
                if (hasher) |*h| h.update(text_builder.?.bytes());
            }
        } else {
            try appendSlice(&metadata, allocator, &section_header);
            const old_len = metadata.items.len;
            const payload_len: usize = @intCast(section_len);
            metadata.resize(allocator, old_len + payload_len) catch return error.OutOfMemory;
            try readExact(io, file, metadata.items[old_len..], offset);
            if (hasher) |*h| h.update(metadata.items[old_len..]);
        }
        offset += section_len;
    }

    const final_stat = file.stat(io) catch return error.ReadFailed;
    if (final_stat.size != file_len or
        final_stat.mtime.nanoseconds != initial_stat.mtime.nanoseconds)
        return error.FileChanged;
    const digest: ?[Sha256.digest_length]u8 = if (hasher) |*h| blk: {
        var actual: [Sha256.digest_length]u8 = undefined;
        h.final(&actual);
        if (!std.mem.eql(u8, &actual, &options.expected_digest.?)) return error.HashMismatch;
        break :blk actual;
    } else null;

    var module = try aot_loader.load(metadata.items, allocator);
    errdefer aot_loader.unload(&module, allocator);
    module.text_section = null;
    const code = if (text_builder) |*builder| try builder.finish(allocator) else null;
    text_builder = null;
    return .{
        .module = module,
        .code = code,
        .digest = digest,
        .allocator = allocator,
    };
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

fn testAot(allocator: std.mem.Allocator, result: u8) ![]u8 {
    const builtin = @import("builtin");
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
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try appendU32(&out, allocator, types.aot_magic);
    try appendU32(&out, allocator, types.aot_version);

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

    try appendSection(&out, allocator, .text, code);
    var functions: [12]u8 = undefined;
    std.mem.writeInt(u32, functions[0..4], 1, .little);
    std.mem.writeInt(u32, functions[4..8], 0, .little);
    std.mem.writeInt(u32, functions[8..12], 0, .little);
    try appendSection(&out, allocator, .function, &functions);
    return out.toOwnedSlice(allocator);
}

fn callTestCode(code: *const shared_code.Mapping) i32 {
    const f: *const fn () callconv(.c) i32 = @ptrCast(@alignCast(code.code.addr));
    return f();
}

test "on-disk loader retains metadata but not source text" {
    const allocator = std.testing.allocator;
    const bytes = try testAot(allocator, 42);
    defer allocator.free(bytes);
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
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
