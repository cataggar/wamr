//! AOT Binary File Emitter
//!
//! Produces WAMR AOT binary files from compiled native code and metadata.
//! The output format matches what `runtime/aot/loader.zig` expects:
//!
//!   [4 bytes] magic (0x746f6100)
//!   [4 bytes] version (8)
//!   [sections...] each: [4 bytes type] [4 bytes size] [payload]

const std = @import("std");
const types = @import("../runtime/common/types.zig");
const link_values = @import("../runtime/common/link_values.zig");
const SegmentOffset = link_values.SegmentOffset;
const type_digest = @import("../runtime/common/type_digest.zig");
pub const native_abi = @import("../runtime/aot/native_abi.zig");

/// AOT binary magic number ("\0aot" little-endian).
pub const aot_magic: u32 = 0x746f6100;

/// AOT format version.
pub const aot_version: u32 = 14;
pub const aot_indexed_memory_version: u32 = 15;

/// Export kinds (matches WebAssembly spec §2.5 and runtime ExternalKind).
pub const ExternalKind = enum(u8) {
    function = 0x00,
    table = 0x01,
    memory = 0x02,
    global = 0x03,
    tag = 0x04,
};

pub const AotEmitOptions = struct {
    version: u32 = aot_version,
    arch: [16]u8 = std.mem.zeroes([16]u8),
    bin_type: u16 = 1,
    abi_type: u16 = 0,
    e_type: u16 = 0,
    e_machine: u16 = 0,
    e_flags: u32 = 0,
    runtime_contract: u32 = 0,
    target_features: u64 = 0,
};

pub fn nativeTargetInfoOptions() AotEmitOptions {
    var options = targetInfoOptions(.x86_64_sysv);
    options.e_flags = native_abi.profile_flag;
    options.runtime_contract = native_abi.contract_version;
    options.target_features = native_abi.cpu_features;
    return options;
}

pub fn nativeFuelTargetInfoOptions() AotEmitOptions {
    var options = nativeTargetInfoOptions();
    options.e_flags = native_abi.fuel_profile_flag;
    return options;
}

pub const TargetInfoKind = enum {
    x86_64_sysv,
    x86_64_win64,
    aarch64_aapcs64,
};

/// Populate target-info using the same ELF/COFF class and machine identifiers
/// as upstream WAMR object inspection. `abi_type` remains the object OS-ABI
/// field; the native calling ABI is derived from the validated
/// format/machine tuple instead of inventing host-specific values.
pub fn targetInfoOptions(kind: TargetInfoKind) AotEmitOptions {
    var options: AotEmitOptions = .{
        .bin_type = switch (kind) {
            .x86_64_win64 => 6, // COFF64
            else => 2, // ELF64 little-endian
        },
        .e_type = 1, // relocatable native text
        .e_machine = switch (kind) {
            .x86_64_sysv => 0x3e,
            .x86_64_win64 => 0x8664,
            .aarch64_aapcs64 => 0xb7,
        },
    };
    const name = switch (kind) {
        .x86_64_sysv, .x86_64_win64 => "x86_64",
        .aarch64_aapcs64 => "aarch64",
    };
    @memcpy(options.arch[0..name.len], name);
    return options;
}

pub const ExportEntry = struct {
    name: []const u8,
    kind: ExternalKind,
    index: u32,
};

pub const DataSegmentEntry = struct {
    memory_idx: u32,
    offset: SegmentOffset,
    data: []const u8,
};

pub const ImportEntry = struct {
    module_name: []const u8,
    field_name: []const u8,
    kind: ExternalKind,
    func_type_idx: u32 = 0,
    table_elem_type: types.ValType = .funcref,
    table_min: u32 = 0,
    table_max: ?u32 = null,
    table_is64: bool = false,
    memory_min: u32 = 0,
    memory_max: ?u32 = null,
    memory_is64: bool = false,
    memory_shared: bool = false,
    global_val_type: types.ValType = .i32,
    global_mutable: bool = false,
    /// Function-type index describing the tag's parameter signature
    /// (when `kind == .tag`). Matches the wasm tag-import payload after
    /// dropping the always-zero attribute byte.
    tag_type_idx: u32 = 0,
};

pub const MemoryEntry = struct {
    min_pages: u32,
    max_pages: ?u32,
    is_shared: bool = false,
    is_memory64: bool = false,
};

pub const TableEntry = struct {
    elem_type: types.ValType,
    min: u32,
    max: ?u32,
    is_table64: bool = false,
    /// The function that every element refers to at first; none if they are null.
    initial_function: ?u32 = null,
};

pub const GlobalEntry = struct {
    val_type: u8,
    mutability: u8,
    init_i64: i64 = 0,
    init_v128: u128 = 0,
    /// Where the value comes from if it depends on an imported global.
    source: ?link_values.GlobalExpression = null,
};

pub const ElemEntry = struct {
    table_idx: u32,
    /// Active segments are applied at instantiation and appear as already dropped to `table.init`.
    offset: SegmentOffset,
    func_indices: []const u32,
};

/// Minimal `func`-kind FuncType descriptor for the AOT type section.
/// `params` / `results` hold raw `ValType` byte tags.
pub const FuncTypeEntry = struct {
    params: []const u8,
    results: []const u8,
};

/// Locally-declared tag (exception handling) entry. `type_idx` references
/// the function-type describing the exception parameters; the tag attribute
/// byte (always 0x00 in the MVP) is dropped on-wire.
pub const TagEntry = struct {
    type_idx: u32,
};

/// Function-name entry round-tripped from the wasm `name` custom section
/// (subsection 1). `index` is the wasm function index space (imports
/// first, then locals), matching the parser in
/// `runtime/common/name_section.zig`. Used by the AOT trap helpers to
/// resolve `local_func[N]` back to a readable symbol when an AOT-compiled
/// guest traps. Names are slices into caller-owned buffers; the emitter
/// copies them into the output.
pub const FunctionNameEntry = struct {
    index: u32,
    name: []const u8,
};

/// Emit an AOT binary to an owned byte buffer.
pub fn emit(
    allocator: std.mem.Allocator,
    native_code: []const u8,
    func_offsets: []const u32,
    exports: []const ExportEntry,
    options: AotEmitOptions,
    data_segments: ?[]const DataSegmentEntry,
    imports: ?[]const ImportEntry,
    memories: ?[]const MemoryEntry,
    globals: ?[]const GlobalEntry,
    elems: ?[]const ElemEntry,
    start_function: ?u32,
    func_types: ?[]const FuncTypeEntry,
    local_func_type_indices: ?[]const u32,
    tags: ?[]const TagEntry,
    tables: ?[]const TableEntry,
    function_names: ?[]const FunctionNameEntry,
) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    // Header: magic + version
    try buf.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, aot_magic)));
    try buf.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, options.version)));

    // Section 0: target_info (40 bytes)
    try emitSection(allocator, &buf, 0, &buildTargetInfo(options));

    // Section 2: text (native code)
    try emitSection(allocator, &buf, 2, native_code);

    // Section 13: type descriptors (emitted before section 3 so the loader
    // can resolve type indices referenced by the function section).
    if (func_types) |ft_list| {
        if (ft_list.len > 0) {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(allocator);
            try appendU32Le(&tmp, allocator, @intCast(ft_list.len));
            for (ft_list) |ft| {
                try appendU32Le(&tmp, allocator, @intCast(ft.params.len));
                try tmp.appendSlice(allocator, ft.params);
                try appendU32Le(&tmp, allocator, @intCast(ft.results.len));
                try tmp.appendSlice(allocator, ft.results);
            }
            try emitSection(allocator, &buf, 13, tmp.items);
        }
    }

    // Section 3: function offsets interleaved with type indices (v7).
    {
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(allocator);
        try appendU32Le(&tmp, allocator, @intCast(func_offsets.len));
        for (func_offsets, 0..) |offset, i| {
            try appendU32Le(&tmp, allocator, offset);
            const tidx: u32 = if (local_func_type_indices) |tidxs|
                (if (i < tidxs.len) tidxs[i] else 0)
            else
                0;
            try appendU32Le(&tmp, allocator, tidx);
        }
        try emitSection(allocator, &buf, 3, tmp.items);
    }

    // Section 4: exports  (must match loader: name_len, name, kind, index)
    {
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(allocator);
        try appendU32Le(&tmp, allocator, @intCast(exports.len));
        for (exports) |exp| {
            try appendU32Le(&tmp, allocator, @intCast(exp.name.len));
            try tmp.appendSlice(allocator, exp.name);
            try tmp.append(allocator, @backingInt(exp.kind));
            try appendU32Le(&tmp, allocator, exp.index);
        }
        try emitSection(allocator, &buf, 4, tmp.items);
    }

    // Section 5: data segments
    if (data_segments) |segments| {
        if (segments.len > 0) {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(allocator);
            try appendU32Le(&tmp, allocator, @intCast(segments.len));
            for (segments) |seg| {
                try tmp.append(allocator, @backingInt(std.meta.activeTag(seg.offset)));
                try appendU32Le(&tmp, allocator, seg.memory_idx);
                try appendSegmentOffset(&tmp, allocator, seg.offset);
                try appendU32Le(&tmp, allocator, @intCast(seg.data.len));
                try tmp.appendSlice(allocator, seg.data);
            }
            try emitSection(allocator, &buf, 5, tmp.items);
        }
    }

    // Section 8: imports.
    //   function: module_name, field_name, kind, func_type_idx
    //   table   : module_name, field_name, kind, elem_type, min, has_max, max?
    if (imports) |import_list| {
        if (import_list.len > 0) {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(allocator);
            try appendU32Le(&tmp, allocator, @intCast(import_list.len));
            for (import_list) |imp| {
                try appendU32Le(&tmp, allocator, @intCast(imp.module_name.len));
                try tmp.appendSlice(allocator, imp.module_name);
                try appendU32Le(&tmp, allocator, @intCast(imp.field_name.len));
                try tmp.appendSlice(allocator, imp.field_name);
                try tmp.append(allocator, @backingInt(imp.kind));
                switch (imp.kind) {
                    .function => try appendU32Le(&tmp, allocator, imp.func_type_idx),
                    .table => {
                        try tmp.append(allocator, @backingInt(imp.table_elem_type));
                        try appendU32Le(&tmp, allocator, imp.table_min);
                        try tmp.append(allocator, @as(u8, @intFromBool(imp.table_max != null)) | @as(u8, if (imp.table_is64) 4 else 0));
                        if (imp.table_max) |max| try appendU32Le(&tmp, allocator, max);
                    },
                    .memory => {
                        try appendU32Le(&tmp, allocator, imp.memory_min);
                        if (imp.memory_max) |max| {
                            try tmp.append(allocator, 1);
                            try appendU32Le(&tmp, allocator, max);
                        } else {
                            try tmp.append(allocator, 0);
                        }
                        try tmp.append(allocator, if (imp.memory_is64) 1 else 0);
                        try tmp.append(allocator, if (imp.memory_shared) 1 else 0);
                    },
                    .global => {
                        try tmp.append(allocator, @backingInt(imp.global_val_type));
                        try tmp.append(allocator, if (imp.global_mutable) 1 else 0);
                    },
                    .tag => {
                        // Wire shape: just the type-idx u32. The MVP-EH
                        // attribute byte (always 0x00) is omitted to match
                        // `loader.zig:parseImportSection`'s reader.
                        try appendU32Le(&tmp, allocator, imp.tag_type_idx);
                    },
                }
            }
            try emitSection(allocator, &buf, 8, tmp.items);
        }
    }

    // Section 9: memories (min_pages, has_max, max_pages, shared per entry)
    if (memories) |mem_list| {
        if (mem_list.len > 0) {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(allocator);
            try appendU32Le(&tmp, allocator, @intCast(mem_list.len));
            for (mem_list) |mem| {
                try appendU32Le(&tmp, allocator, mem.min_pages);
                if (mem.max_pages) |max| {
                    try tmp.append(allocator, 1);
                    try appendU32Le(&tmp, allocator, max);
                } else {
                    try tmp.append(allocator, 0);
                }
                try tmp.append(allocator, @as(u8, @intFromBool(mem.is_shared)) | @as(u8, @intFromBool(mem.is_memory64)) << 1);
            }
            try emitSection(allocator, &buf, 9, tmp.items);
        }
    }

    // Section 10: globals of the module itself (val_type, flags, init payload per entry).
    // Scalar/reference globals carry 8 bytes; v128 globals carry 16 bytes.
    if (globals) |global_list| {
        if (global_list.len > 0) {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(allocator);
            try appendU32Le(&tmp, allocator, @intCast(global_list.len));
            for (global_list) |g| {
                try tmp.append(allocator, g.val_type);
                try tmp.append(allocator, g.mutability | @as(u8, if (g.source != null) 2 else 0));
                if (g.source) |source| {
                    try appendGlobalExpression(&tmp, allocator, source);
                } else if (g.val_type == 0x7B) {
                    try tmp.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u128, g.init_v128)));
                } else {
                    try tmp.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(i64, g.init_i64)));
                }
            }
            try emitSection(allocator, &buf, 10, tmp.items);
        }
    }

    // Section 11: element segments
    if (elems) |elem_list| {
        if (elem_list.len > 0) {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(allocator);
            try appendU32Le(&tmp, allocator, @intCast(elem_list.len));
            for (elem_list) |e| {
                try tmp.append(allocator, @backingInt(std.meta.activeTag(e.offset)));
                try appendU32Le(&tmp, allocator, e.table_idx);
                try appendSegmentOffset(&tmp, allocator, e.offset);
                try appendU32Le(&tmp, allocator, @intCast(e.func_indices.len));
                for (e.func_indices) |fi| {
                    try appendU32Le(&tmp, allocator, fi);
                }
            }
            try emitSection(allocator, &buf, 11, tmp.items);
        }
    }

    // Section 12: start function (single u32 funcidx)
    if (start_function) |start_idx| {
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(allocator);
        try appendU32Le(&tmp, allocator, start_idx);
        try emitSection(allocator, &buf, 12, tmp.items);
    }

    // Section 14: locally-declared tags (#672). Each entry is a u32 type-idx.
    if (tags) |tag_list| {
        if (tag_list.len > 0) {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(allocator);
            try appendU32Le(&tmp, allocator, @intCast(tag_list.len));
            for (tag_list) |t| {
                try appendU32Le(&tmp, allocator, t.type_idx);
            }
            try emitSection(allocator, &buf, 14, tmp.items);
        }
    }

    // Section 15: locally-defined tables (#681). Wire format mirrors the
    // imported-table tail in section 8, with an initial value:
    //   elem_type (u8), min (u32 LE), flags (u8: 1 max, 2 initial function,
    //   4 table64), max (u32 LE if flagged), initial function (u32 LE if flagged).
    // `elem_tidx` is intentionally not round-tripped — imported tables don't
    // carry it either, and the AOT runtime ignores it when allocating tables.
    if (tables) |tbl_list| {
        if (tbl_list.len > 0) {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(allocator);
            try appendU32Le(&tmp, allocator, @intCast(tbl_list.len));
            for (tbl_list) |t| {
                try tmp.append(allocator, @backingInt(t.elem_type));
                try appendU32Le(&tmp, allocator, t.min);
                try tmp.append(allocator, @as(u8, @intFromBool(t.max != null)) | @as(u8, if (t.initial_function != null) 2 else 0) | @as(u8, if (t.is_table64) 4 else 0));
                if (t.max) |max| try appendU32Le(&tmp, allocator, max);
                if (t.initial_function) |index| try appendU32Le(&tmp, allocator, index);
            }
            try emitSection(allocator, &buf, 15, tmp.items);
        }
    }

    // Section 7: function names (#694). Round-trips the wasm `name`
    // custom section's function-names subsection so the AOT trap
    // helpers can render `local_func[N]` as a symbolic identifier.
    // Wire format (purely diagnostic — loader treats absence as no-op):
    //   count: u32 LE
    //   for each: index: u32 LE, name_len: u32 LE, name bytes
    // `index` is the wasm function index space (imports first, then
    // locals), matching `name_section.parseFunctionNames`.
    if (function_names) |names| {
        if (names.len > 0) {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(allocator);
            try appendU32Le(&tmp, allocator, @intCast(names.len));
            for (names) |n| {
                try appendU32Le(&tmp, allocator, n.index);
                try appendU32Le(&tmp, allocator, @intCast(n.name.len));
                try tmp.appendSlice(allocator, n.name);
            }
            try emitSection(allocator, &buf, 7, tmp.items);
        }
    }

    return buf.toOwnedSlice(allocator);
}

// ─── Helpers ────────────────────────────────────────────────────────────────

/// Adds the digests of types and references to the compiled module `image`, if
/// the value types in it do not say everything. Takes `image`.
pub fn withTypeDigests(
    allocator: std.mem.Allocator,
    image: []u8,
    module: *const types.WasmModule,
    include_funcref_targets: bool,
) error{OutOfMemory}![]u8 {
    var result: std.ArrayList(u8) = .fromOwnedSlice(image);
    errdefer result.deinit(allocator);
    if (module.type_digests.len > 0) {
        var payload: std.ArrayList(u8) = .empty;
        defer payload.deinit(allocator);
        try appendU32Le(&payload, allocator, @intCast(module.types.len));
        for (0..module.types.len) |i| try payload.appendSlice(allocator, &type_digest.ofSignature(module, @intCast(i)));

        const Writer = struct {
            fn reference(list: *std.ArrayList(u8), gpa: std.mem.Allocator, owner: *const types.WasmModule, kind: types.ExternalKind, index: u32, type_index: u32) !void {
                const digest = type_digest.ofReference(owner, type_index);
                if (!type_digest.eql(digest, type_digest.none)) try entry(list, gpa, kind, index, digest);
            }

            fn global(list: *std.ArrayList(u8), gpa: std.mem.Allocator, owner: *const types.WasmModule, index: u32, global_type: types.GlobalType) !void {
                try reference(list, gpa, owner, .global, index, global_type.type_idx);
                if (global_type.mutability == .mutable) return;
                const supertypes = try type_digest.ofSupertypes(gpa, owner, global_type.type_idx);
                defer gpa.free(supertypes);
                for (supertypes) |digest| try entry(list, gpa, .global, index, digest);
            }

            fn entry(list: *std.ArrayList(u8), gpa: std.mem.Allocator, kind: types.ExternalKind, index: u32, digest: type_digest.Digest) !void {
                try list.append(gpa, @backingInt(kind));
                try appendU32Le(list, gpa, index);
                try list.appendSlice(gpa, &digest);
            }
        };
        var tables: u32 = 0;
        for (module.imports) |imp| {
            const table = imp.table_type orelse continue;
            try Writer.reference(&payload, allocator, module, .table, tables, table.elem_tidx);
            tables += 1;
        }
        for (module.tables, tables..) |table, i| try Writer.reference(&payload, allocator, module, .table, @intCast(i), table.elem_tidx);
        var globals: u32 = 0;
        for (module.imports) |imp| {
            const global = imp.global_type orelse continue;
            try Writer.reference(&payload, allocator, module, .global, globals, global.type_idx);
            globals += 1;
        }
        for (module.globals, globals..) |global, i| try Writer.global(&payload, allocator, module, @intCast(i), global.global_type);
        try emitSection(allocator, &result, 16, payload.items);
    }

    if (!include_funcref_targets) return result.toOwnedSlice(allocator);

    var targets: std.DynamicBitSetUnmanaged = try .initEmpty(allocator, module.import_function_count + module.functions.len);
    defer targets.deinit(allocator);
    for (module.elements) |segment| {
        if (!segment.is_declarative) continue;
        for (segment.func_indices) |maybe_index| {
            const index = maybe_index orelse continue;
            if (index < targets.bit_length) targets.set(index);
        }
    }
    if (targets.count() > 0) {
        var payload: std.ArrayList(u8) = .empty;
        defer payload.deinit(allocator);
        try appendU32Le(&payload, allocator, @intCast(targets.count()));
        var iterator = targets.iterator(.{});
        while (iterator.next()) |index| try appendU32Le(&payload, allocator, @intCast(index));
        try emitSection(allocator, &result, 17, payload.items);
    }
    return result.toOwnedSlice(allocator);
}

fn emitSection(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), section_type: u32, payload: []const u8) !void {
    try appendU32Le(buf, allocator, section_type);
    try appendU32Le(buf, allocator, @intCast(payload.len));
    try buf.appendSlice(allocator, payload);
}

fn appendU32Le(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, val: u32) !void {
    try buf.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, val)));
}

fn appendU64Le(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, val: u64) !void {
    try buf.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u64, val)));
}

/// Everything but the kind, which goes to the start of a segment.
fn appendSegmentOffset(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, offset: SegmentOffset) !void {
    switch (offset) {
        .constant => |value| try appendU64Le(buf, allocator, value),
        .global => |expression| try appendGlobalExpression(buf, allocator, expression),
        .passive => {},
    }
}

fn appendGlobalExpression(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, expression: link_values.GlobalExpression) !void {
    try appendU32Le(buf, allocator, expression.global);
    try appendU64Le(buf, allocator, expression.factor);
    try appendU64Le(buf, allocator, expression.addend);
}

/// Build the 40-byte TargetInfo payload matching the loader struct layout:
///   bin_type(u16) abi_type(u16) e_type(u16) e_machine(u16)
///   e_flags(u32) reserved(u32) arch([16]u8) features(u64)
fn buildTargetInfo(options: AotEmitOptions) [40]u8 {
    var info = std.mem.zeroes([40]u8);
    std.mem.writeInt(u16, info[0..2], options.bin_type, .little);
    std.mem.writeInt(u16, info[2..4], options.abi_type, .little);
    std.mem.writeInt(u16, info[4..6], options.e_type, .little);
    std.mem.writeInt(u16, info[6..8], options.e_machine, .little);
    std.mem.writeInt(u32, info[8..12], options.e_flags, .little);
    std.mem.writeInt(u32, info[12..16], options.runtime_contract, .little);
    @memcpy(info[16..32], &options.arch);
    std.mem.writeInt(u64, info[32..40], options.target_features, .little);
    return info;
}

// ─── Tests ──────────────────────────────────────────────────────────────────

test "emit: minimal (no functions, no exports) has correct magic and version" {
    const allocator = std.testing.allocator;
    const data = try emit(allocator, &.{}, &.{}, &.{}, .{}, null, null, null, null, null, null, null, null, null, null, null);
    defer allocator.free(data);

    // At least header (8) + target_info section (8+40) + text section (8+0) + func section (8+4) + export section (8+4)
    try std.testing.expect(data.len >= 8);
    const magic = std.mem.readInt(u32, data[0..4], .little);
    const version = std.mem.readInt(u32, data[4..8], .little);
    try std.testing.expectEqual(aot_magic, magic);
    try std.testing.expectEqual(aot_version, version);
    try std.testing.expectEqual(types.aot_version, version);
    try std.testing.expectEqual(@import("../config.zig").aot_current_version, version);
}

test "emit: target-info binds format machine and architecture" {
    const aarch64 = buildTargetInfo(targetInfoOptions(.aarch64_aapcs64));
    try std.testing.expectEqual(@as(u16, 2), std.mem.readInt(u16, aarch64[0..2], .little));
    try std.testing.expectEqual(@as(u16, 1), std.mem.readInt(u16, aarch64[4..6], .little));
    try std.testing.expectEqual(@as(u16, 0xb7), std.mem.readInt(u16, aarch64[6..8], .little));
    try std.testing.expectEqualStrings("aarch64", std.mem.sliceTo(aarch64[16..32], 0));

    const win64 = buildTargetInfo(targetInfoOptions(.x86_64_win64));
    try std.testing.expectEqual(@as(u16, 6), std.mem.readInt(u16, win64[0..2], .little));
    try std.testing.expectEqual(@as(u16, 0x8664), std.mem.readInt(u16, win64[6..8], .little));
}

test "emit: one function offset produces valid function section" {
    const allocator = std.testing.allocator;
    const code = [_]u8{ 0xCC, 0xC3 }; // int3; ret
    const offsets = [_]u32{0};
    const data = try emit(allocator, &code, &offsets, &.{}, .{}, null, null, null, null, null, null, null, null, null, null, null);
    defer allocator.free(data);

    // Walk sections to find section type 3 (function)
    var pos: usize = 8; // skip header
    var found_func_section = false;
    while (pos + 8 <= data.len) {
        const sec_type = std.mem.readInt(u32, data[pos..][0..4], .little);
        const sec_size = std.mem.readInt(u32, data[pos + 4 ..][0..4], .little);
        pos += 8;
        if (sec_type == 3) {
            // function section: count(4) + offsets
            try std.testing.expect(sec_size >= 4);
            const count = std.mem.readInt(u32, data[pos..][0..4], .little);
            try std.testing.expectEqual(@as(u32, 1), count);
            const off = std.mem.readInt(u32, data[pos + 4 ..][0..4], .little);
            try std.testing.expectEqual(@as(u32, 0), off);
            found_func_section = true;
        }

        pos += sec_size;
    }
    try std.testing.expect(found_func_section);
}

test "emit: export section encodes name, kind, and index" {
    const allocator = std.testing.allocator;
    const exports = [_]ExportEntry{.{
        .name = "main",
        .kind = .function,
        .index = 7,
    }};
    const data = try emit(allocator, &.{}, &.{}, &exports, .{}, null, null, null, null, null, null, null, null, null, null, null);
    defer allocator.free(data);

    // Walk sections to find section type 4 (export)
    var pos: usize = 8;
    var found_export_section = false;
    while (pos + 8 <= data.len) {
        const sec_type = std.mem.readInt(u32, data[pos..][0..4], .little);
        const sec_size = std.mem.readInt(u32, data[pos + 4 ..][0..4], .little);
        pos += 8;
        if (sec_type == 4) {
            var p = pos;
            const count = std.mem.readInt(u32, data[p..][0..4], .little);
            p += 4;
            try std.testing.expectEqual(@as(u32, 1), count);
            const name_len = std.mem.readInt(u32, data[p..][0..4], .little);
            p += 4;
            try std.testing.expectEqual(@as(u32, 4), name_len);
            try std.testing.expect(std.mem.eql(u8, data[p..][0..4], "main"));
            p += 4;
            try std.testing.expectEqual(@as(u8, 0x00), data[p]); // function
            p += 1;
            const index = std.mem.readInt(u32, data[p..][0..4], .little);
            try std.testing.expectEqual(@as(u32, 7), index);
            found_export_section = true;
        }
        pos += sec_size;
    }
    try std.testing.expect(found_export_section);
}

test "roundtrip: emit then load with AOT loader" {
    const allocator = std.testing.allocator;
    const aot_loader = @import("../runtime/aot/loader.zig");

    const code = [_]u8{ 0xCC, 0x90, 0xC3 };
    const offsets = [_]u32{ 0, 2 };
    const exports = [_]ExportEntry{
        .{ .name = "add", .kind = .function, .index = 0 },
        .{ .name = "mem", .kind = .memory, .index = 0 },
    };
    const data = try emit(
        allocator,
        &code,
        &offsets,
        &exports,
        targetInfoOptions(.x86_64_sysv),
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
    );
    defer allocator.free(data);

    // Parse back with the AOT loader
    const module = try aot_loader.load(data, allocator);
    defer aot_loader.unload(&module, allocator);

    // Verify target info
    try std.testing.expect(module.target_info != null);
    const ti = module.target_info.?;
    try std.testing.expectEqual(@as(u16, 2), ti.bin_type);
    try std.testing.expectEqual(@as(u16, 1), ti.e_type);
    try std.testing.expectEqual(@as(u16, 0x3E), ti.e_machine);
    try std.testing.expect(std.mem.startsWith(u8, &ti.arch, "x86_64"));

    // Verify text section
    try std.testing.expect(module.text_section != null);
    try std.testing.expectEqual(@as(usize, 3), module.text_section.?.len);
    try std.testing.expectEqual(@as(u8, 0xCC), module.text_section.?[0]);

    // Verify function offsets
    try std.testing.expectEqual(@as(u32, 2), module.func_count);
    try std.testing.expectEqual(@as(u32, 0), module.func_offsets[0]);
    try std.testing.expectEqual(@as(u32, 2), module.func_offsets[1]);

    // Verify exports
    try std.testing.expectEqual(@as(usize, 2), module.exports.len);
    try std.testing.expect(std.mem.eql(u8, module.exports[0].name, "add"));
    try std.testing.expectEqual(@as(u8, 0x00), @backingInt(module.exports[0].kind)); // function
    try std.testing.expectEqual(@as(u32, 0), module.exports[0].index);
    try std.testing.expect(std.mem.eql(u8, module.exports[1].name, "mem"));
    try std.testing.expectEqual(@as(u8, 0x02), @backingInt(module.exports[1].kind)); // memory
}

test "emit: import section round-trip" {
    const allocator = std.testing.allocator;
    const aot_loader = @import("../runtime/aot/loader.zig");

    const import_entries = [_]ImportEntry{
        .{ .module_name = "wasi_snapshot_preview1", .field_name = "fd_write", .kind = .function, .func_type_idx = 0 },
        .{ .module_name = "env", .field_name = "tbl", .kind = .table, .table_elem_type = .funcref, .table_min = 8, .table_max = 8, .table_is64 = true },
        .{ .module_name = "wasi_snapshot_preview1", .field_name = "clock_time_get", .kind = .function, .func_type_idx = 1 },
        .{ .module_name = "env", .field_name = "shared_mem", .kind = .memory, .memory_min = 1, .memory_max = 8, .memory_shared = true },
    };
    const func_types = [_]FuncTypeEntry{ .{ .params = &.{}, .results = &.{} }, .{ .params = &.{}, .results = &.{} } };
    const data = try emit(allocator, &.{}, &.{}, &.{}, .{}, null, &import_entries, null, null, null, null, &func_types, null, null, null, null);
    defer allocator.free(data);

    const module = try aot_loader.load(data, allocator);
    defer aot_loader.unload(&module, allocator);

    try std.testing.expectEqual(@as(u32, 2), module.import_function_count);
    try std.testing.expectEqual(@as(usize, 4), module.imports.len);
    try std.testing.expect(std.mem.eql(u8, module.imports[0].module_name, "wasi_snapshot_preview1"));
    try std.testing.expect(std.mem.eql(u8, module.imports[0].field_name, "fd_write"));
    try std.testing.expectEqual(types.ExternalKind.table, module.imports[1].kind);
    try std.testing.expect(std.mem.eql(u8, module.imports[2].field_name, "clock_time_get"));
    try std.testing.expectEqual(@as(usize, 1), module.imported_tables.len);
    try std.testing.expect(std.mem.eql(u8, module.imported_tables[0].module_name, "env"));
    try std.testing.expect(std.mem.eql(u8, module.imported_tables[0].name, "tbl"));
    try std.testing.expectEqual(types.ValType.funcref, module.imported_tables[0].elem_type);
    try std.testing.expect(module.imported_tables[0].is64);
    try std.testing.expectEqual(@as(u32, 8), module.imported_tables[0].min);
    try std.testing.expectEqual(@as(?u32, 8), module.imported_tables[0].max);
    try std.testing.expectEqual(@as(usize, 1), module.imported_memories.len);
    try std.testing.expect(module.imported_memories[0].is_shared);
    try std.testing.expectEqual(@as(?u32, 8), module.imported_memories[0].max);
}

test "emit: memory section round-trip" {
    const allocator = std.testing.allocator;
    const aot_loader = @import("../runtime/aot/loader.zig");

    const mem_entries = [_]MemoryEntry{
        .{ .min_pages = 2, .max_pages = null },
        .{ .min_pages = 1, .max_pages = 256, .is_shared = true },
        .{ .min_pages = 1, .max_pages = null, .is_memory64 = true },
    };
    const data = try emit(allocator, &.{}, &.{}, &.{}, .{}, null, null, &mem_entries, null, null, null, null, null, null, null, null);
    defer allocator.free(data);

    const module = try aot_loader.load(data, allocator);
    defer aot_loader.unload(&module, allocator);

    try std.testing.expectEqual(@as(usize, 3), module.memories.len);
    try std.testing.expectEqual(@as(u64, 2), module.memories[0].limits.min);
    try std.testing.expect(module.memories[0].limits.max == null);
    try std.testing.expectEqual(@as(u64, 1), module.memories[1].limits.min);
    try std.testing.expectEqual(@as(u64, 256), module.memories[1].limits.max.?);
    try std.testing.expect(module.memories[1].is_shared);
    try std.testing.expect(!module.memories[1].is_memory64);
    try std.testing.expect(module.memories[2].is_memory64);
    try std.testing.expect(!module.memories[2].is_shared);
}

test "emit: locally-defined table section round-trip (#681)" {
    const allocator = std.testing.allocator;
    const aot_loader = @import("../runtime/aot/loader.zig");

    const tbl_entries = [_]TableEntry{
        .{ .elem_type = .funcref, .min = 1, .max = null },
        .{ .elem_type = .funcref, .min = 2, .max = 10 },
        .{ .elem_type = .funcref, .min = 3, .max = null, .is_table64 = true, .initial_function = 9 },
    };
    const data = try emit(allocator, &.{}, &.{}, &.{}, .{}, null, null, null, null, null, null, null, null, null, &tbl_entries, null);
    defer allocator.free(data);

    const module = try aot_loader.load(data, allocator);
    defer aot_loader.unload(&module, allocator);

    try std.testing.expectEqual(@as(usize, 3), module.tables.len);
    try std.testing.expectEqual(types.ValType.funcref, module.tables[0].elem_type);
    try std.testing.expectEqual(@as(u64, 1), module.tables[0].limits.min);
    try std.testing.expect(module.tables[0].limits.max == null);
    try std.testing.expectEqual(types.ValType.funcref, module.tables[1].elem_type);
    try std.testing.expectEqual(@as(u64, 2), module.tables[1].limits.min);
    try std.testing.expectEqual(@as(u64, 10), module.tables[1].limits.max.?);
    try std.testing.expect(!module.tables[1].is_table64);
    try std.testing.expect(module.tables[2].is_table64);
    try std.testing.expectEqual(9, module.tables[2].init_expr.?.ref_func);
}

test "emit: v128 global init payload round-trip" {
    const allocator = std.testing.allocator;
    const aot_loader = @import("../runtime/aot/loader.zig");

    const init_bits: u128 = 0x0011_2233_4455_6677_8899_AABB_CCDD_EEFF;
    const globals = [_]GlobalEntry{
        .{ .val_type = 0x7F, .mutability = 0, .init_i64 = 0x1234 },
        .{ .val_type = 0x7B, .mutability = 1, .init_v128 = init_bits },
    };
    const data = try emit(allocator, &.{}, &.{}, &.{}, .{}, null, null, null, &globals, null, null, null, null, null, null, null);
    defer allocator.free(data);

    const module = try aot_loader.load(data, allocator);
    defer aot_loader.unload(&module, allocator);

    try std.testing.expectEqual(@as(usize, 2), module.global_inits.len);
    try std.testing.expectEqual(@as(u8, 0x7F), module.global_inits[0].val_type);
    try std.testing.expectEqual(@as(i64, 0x1234), module.global_inits[0].init_i64);
    try std.testing.expectEqual(@as(u8, 0x7B), module.global_inits[1].val_type);
    try std.testing.expectEqual(@as(u8, 1), module.global_inits[1].mutability);
    try std.testing.expectEqual(init_bits, module.global_inits[1].init_v128);
}

test "emit: type section and function type indices round-trip" {
    const allocator = std.testing.allocator;
    const aot_loader = @import("../runtime/aot/loader.zig");

    // Two func types:
    //   type 0: () -> ()
    //   type 1: (i32, i32) -> i32
    const params1 = [_]u8{ 0x7F, 0x7F };
    const results1 = [_]u8{0x7F};
    const ft_entries = [_]FuncTypeEntry{
        .{ .params = &.{}, .results = &.{} },
        .{ .params = &params1, .results = &results1 },
    };

    // Three local functions: bytes [0xC3, 0xC3, 0xC3] at offsets 0,1,2.
    const code = [_]u8{ 0xC3, 0xC3, 0xC3 };
    const offsets = [_]u32{ 0, 1, 2 };
    const tidxs = [_]u32{ 1, 0, 1 };

    const data = try emit(
        allocator,
        &code,
        &offsets,
        &.{},
        .{},
        null,
        null,
        null,
        null,
        null,
        null,
        &ft_entries,
        &tidxs,
        null,
        null,
        null,
    );
    defer allocator.free(data);

    const module = try aot_loader.load(data, allocator);
    defer aot_loader.unload(&module, allocator);

    try std.testing.expectEqual(@as(usize, 2), module.func_types.len);
    try std.testing.expectEqual(@as(usize, 0), module.func_types[0].params.len);
    try std.testing.expectEqual(@as(usize, 0), module.func_types[0].results.len);
    try std.testing.expectEqual(@as(usize, 2), module.func_types[1].params.len);
    try std.testing.expectEqual(types.ValType.i32, module.func_types[1].params[0]);
    try std.testing.expectEqual(types.ValType.i32, module.func_types[1].params[1]);
    try std.testing.expectEqual(@as(usize, 1), module.func_types[1].results.len);
    try std.testing.expectEqual(types.ValType.i32, module.func_types[1].results[0]);

    try std.testing.expectEqual(@as(u32, 3), module.func_count);
    try std.testing.expectEqual(@as(usize, 3), module.local_func_type_indices.len);
    try std.testing.expectEqual(@as(u32, 1), module.local_func_type_indices[0]);
    try std.testing.expectEqual(@as(u32, 0), module.local_func_type_indices[1]);
    try std.testing.expectEqual(@as(u32, 1), module.local_func_type_indices[2]);
}

test "#672: tag imports and declared tags round-trip" {
    const allocator = std.testing.allocator;
    const aot_loader = @import("../runtime/aot/loader.zig");

    // Import a tag from "env" referring to func_type 0 (one i32 param),
    // and declare two local tags referring to func_types 0 and 1.
    const import_entries = [_]ImportEntry{
        .{ .module_name = "env", .field_name = "exn", .kind = .tag, .tag_type_idx = 0 },
    };
    const tag_entries = [_]TagEntry{
        .{ .type_idx = 0 },
        .{ .type_idx = 1 },
    };
    const func_types = [_]FuncTypeEntry{
        .{ .params = &.{@backingInt(types.ValType.i32)}, .results = &.{} },
        .{ .params = &.{}, .results = &.{} },
    };

    const data = try emit(
        allocator,
        &.{},
        &.{},
        &.{},
        .{},
        null,
        &import_entries,
        null,
        null,
        null,
        null,
        &func_types,
        null,
        &tag_entries,
        null,
        null,
    );
    defer allocator.free(data);

    const module = try aot_loader.load(data, allocator);
    defer aot_loader.unload(&module, allocator);

    try std.testing.expectEqual(@as(usize, 1), module.imports.len);
    try std.testing.expectEqual(types.ExternalKind.tag, module.imports[0].kind);

    try std.testing.expectEqual(@as(usize, 1), module.imported_tags.len);
    try std.testing.expect(std.mem.eql(u8, module.imported_tags[0].module_name, "env"));
    try std.testing.expect(std.mem.eql(u8, module.imported_tags[0].name, "exn"));
    try std.testing.expectEqual(@as(u32, 0), module.imported_tags[0].type_idx);

    try std.testing.expectEqual(@as(usize, 2), module.tag_types.len);
    try std.testing.expectEqual(@as(u32, 0), module.tag_types[0]);
    try std.testing.expectEqual(@as(u32, 1), module.tag_types[1]);
}
