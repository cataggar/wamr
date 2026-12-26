//! AOT binary format loader.
//!
//! Parses an AOT (Ahead-Of-Time) compiled binary into an AotModule structure.
//! The AOT binary format is WAMR-specific and contains pre-compiled native
//! code along with metadata sections for linking and instantiation.
//!
//! Binary layout:
//!   [4 bytes] magic (0x746f6100 = "\0aot" little-endian)
//!   [4 bytes] version (6)
//!   [sections...] each: [4 bytes type] [4 bytes size] [payload]

const std = @import("std");
const types = @import("../common/types.zig");
const link_values = @import("../common/link_values.zig");
const SegmentOffset = link_values.SegmentOffset;
const type_digest = @import("../common/type_digest.zig");
const native_abi = @import("native_abi.zig");

// ─── AOT section types ──────────────────────────────────────────────────────

pub const AotSectionType = enum(u32) {
    target_info = 0,
    init_data = 1,
    text = 2,
    function = 3,
    @"export" = 4,
    data = 5,
    relocation = 6,
    name = 7,
    import = 8,
    memory = 9,
    global = 10,
    elem = 11,
    start = 12,
    type = 13,
    tag = 14,
    table = 15,
    type_digest = 16,
    funcref_targets = 17,
    _,
};

// ─── Target info ────────────────────────────────────────────────────────────

pub const TargetInfo = struct {
    // Upstream WAMR object-class value (2=ELF64LE, 6=COFF64);
    // legacy Zig-emitted containers used 1=AOT.
    bin_type: u16,
    abi_type: u16,
    e_type: u16,
    e_machine: u16,
    e_flags: u32,
    reserved: u32,
    arch: [16]u8,
    features: u64,
};

// ─── AOT module ─────────────────────────────────────────────────────────────

/// A data segment parsed from the AOT data section.
pub const AotDataSegment = struct {
    memory_idx: u32,
    offset: SegmentOffset,
    data: []const u8,
};

/// An import descriptor parsed from the AOT import section.
pub const AotImportDesc = struct {
    module_name: []const u8,
    field_name: []const u8,
    kind: types.ExternalKind,
    /// Only meaningful for `.function` imports.
    func_type_idx: u32 = 0,
};

pub const ImportedTableDesc = struct {
    module_name: []const u8,
    name: []const u8,
    elem_type: types.ValType,
    min: u32,
    max: ?u32,
    is64: bool = false,

    pub fn tableType(self: ImportedTableDesc) types.TableType {
        return .{ .elem_type = self.elem_type, .limits = .{ .min = self.min, .max = if (self.max) |max| max else null }, .is_table64 = self.is64 };
    }
};

pub const ImportedMemoryDesc = struct {
    module_name: []const u8,
    name: []const u8,
    min: u32,
    max: ?u32,
    is64: bool = false,
    is_shared: bool = false,

    pub fn memoryType(self: ImportedMemoryDesc) types.MemoryType {
        return .{
            .limits = .{ .min = self.min, .max = if (self.max) |max| max else null },
            .is_memory64 = self.is64,
            .is_shared = self.is_shared,
        };
    }
};

pub const ImportedGlobalDesc = struct {
    module_name: []const u8,
    name: []const u8,
    val_type: types.ValType,
    mutable: bool,
};

/// A tag (exception handling) import. `type_idx` references the function-type
/// describing the exception parameters (tag attribute is always `0x00` for
/// the MVP).
pub const ImportedTagDesc = struct {
    module_name: []const u8,
    name: []const u8,
    type_idx: u32,
};

/// A global initial value parsed from the AOT globals section.
pub const AotGlobalInit = struct {
    val_type: u8,
    mutability: u8,
    init_i64: i64 = 0,
    init_v128: u128 = 0,
    /// Where the value comes from if it depends on an imported global.
    source: ?link_values.GlobalExpression = null,
};

/// An element segment parsed from the AOT element section.
pub const AotElemSegment = struct {
    table_idx: u32,
    /// Passive segments are only referenced by `table.init` / `elem.drop`.
    offset: SegmentOffset,
    func_indices: []const u32,
};

/// A function type parsed from the AOT type section.
///
/// Minimal shape for Workstream C: only MVP `func` kind is serialized (no
/// GC subtyping or struct/array variants). Fields are allocator-owned.
pub const AotFuncType = struct {
    params: []const types.ValType,
    results: []const types.ValType,
    /// What these do not say, see `type_digest.ofSignature`.
    digest: type_digest.Digest = type_digest.none,

    pub fn hasReferences(self: *const AotFuncType) bool {
        const func_type: types.FuncType = .{ .params = self.params, .results = self.results };
        return func_type.hasReferences();
    }

    pub fn eql(self: *const AotFuncType, other: *const AotFuncType) bool {
        return std.mem.eql(types.ValType, self.params, other.params) and
            std.mem.eql(types.ValType, self.results, other.results) and type_digest.eql(self.digest, other.digest);
    }

    /// Whether a caller that gives values of `params` and takes `results` passes
    /// numbers for numbers and references for references. One result can be left
    /// where it is returned.
    pub fn canBeCalledWith(self: *const AotFuncType, params: []const types.ValType, results: []const types.ValType) bool {
        return sameKinds(params, self.params) and (sameKinds(results, self.results) or (results.len == 0 and self.results.len == 1));
    }

    fn sameKinds(given: []const types.ValType, declared: []const types.ValType) bool {
        if (given.len != declared.len) return false;
        if (std.mem.eql(types.ValType, given, declared)) return true;
        for (given, declared) |a, b| if (a.isRef() != b.isRef() or a.isExternRef() != b.isExternRef()) return false;
        return true;
    }
};

/// What the elements of a table or the value of a global refer to, where the
/// `ValType` does not say all of it. For an immutable global the types follow that
/// this one is declared below, in entries of the same index.
pub const AotReference = struct {
    kind: types.ExternalKind,
    /// The index of the table or global, imports first.
    index: u32,
    digest: type_digest.Digest,

    fn order(context: AotReference, item: AotReference) std.math.Order {
        const by_kind = std.math.order(@backingInt(context.kind), @backingInt(item.kind));
        return if (by_kind == .eq) std.math.order(context.index, item.index) else by_kind;
    }
};

pub const AotModule = struct {
    /// Owns everything that `load` allocated.
    arena: std.heap.ArenaAllocator.State = .init,
    target_info: ?TargetInfo = null,
    text_section: ?[]const u8 = null,
    func_offsets: []const u32 = &.{},
    /// Parallel to `func_offsets`: index into `func_types` for each local
    /// function (or 0 if the module didn't supply type info).
    local_func_type_indices: []const u32 = &.{},
    func_count: u32 = 0,
    func_types: []const AotFuncType = &.{},
    exports: []const types.ExportDesc = &.{},
    import_function_count: u32 = 0,
    imports: []const AotImportDesc = &.{},
    imported_tables: []const ImportedTableDesc = &.{},
    imported_memories: []const ImportedMemoryDesc = &.{},
    imported_globals: []const ImportedGlobalDesc = &.{},
    imported_tags: []const ImportedTagDesc = &.{},
    /// Type indices for locally-declared tags (parallel to the wasm tag
    /// section). Each entry references `func_types[i]` describing the
    /// exception parameters. Matches the interpreter's
    /// `WasmModule.tag_types`.
    tag_types: []const u32 = &.{},
    memories: []const types.MemoryType = &.{},
    tables: []const types.TableType = &.{},
    /// In the order of kind and index.
    references: []const AotReference = &.{},
    data_segments: []const AotDataSegment = &.{},
    global_inits: []const AotGlobalInit = &.{},
    elem_segments: []const AotElemSegment = &.{},
    /// Functions whose addresses can be produced by `ref.func`. Declarative
    /// element segments carry this declaration in wasm but are otherwise
    /// dropped before instantiation, so the compiler records the targets
    /// separately for context-safe reference construction.
    funcref_targets: []const u32 = &.{},
    start_function: ?u32 = null,
    /// Round-tripped wasm function-name custom section (subsection 1).
    /// Optional, purely diagnostic — empty when the source wasm had no
    /// names. The AOT trap helpers use this to render `local_func[N]`
    /// with the wasm-side symbol. Indices follow the wasm convention
    /// (imports first, then locals). Owned by the loader allocator.
    function_names: []const types.NameSection.FunctionName = &.{},

    /// Find an export by name and kind.
    pub fn findExport(self: *const AotModule, name: []const u8, kind: types.ExternalKind) ?types.ExportDesc {
        for (self.exports) |exp| {
            if (exp.kind == kind and std.mem.eql(u8, exp.name, name)) return exp;
        }
        return null;
    }

    /// The digest of the reference in a table or global, `none` if it has none.
    pub fn referenceDigest(self: *const AotModule, kind: types.ExternalKind, index: usize) type_digest.Digest {
        const found = self.referencesOf(kind, index);
        return if (found.len > 0) found[0].digest else type_digest.none;
    }

    fn referencesOf(self: *const AotModule, kind: types.ExternalKind, index: usize) []const AotReference {
        const wanted: AotReference = .{ .kind = kind, .index = @intCast(index), .digest = undefined };
        const start, const end = std.sort.equalRange(AotReference, self.references, wanted, AotReference.order);
        return self.references[start..end];
    }

    /// For `GlobalInstance.supertypes`. The caller owns the list.
    pub fn supertypes(self: *const AotModule, allocator: std.mem.Allocator, global: usize) error{OutOfMemory}![]const type_digest.Digest {
        const found = self.referencesOf(.global, global);
        if (found.len < 2) return &.{};
        const digests = try allocator.alloc(type_digest.Digest, found.len - 1);
        for (digests, found[1..]) |*digest, reference| digest.* = reference.digest;
        return digests;
    }

    /// Functions of the host take and return numbers.
    pub fn hasReferencesInType(self: *const AotModule, type_idx: u32) bool {
        return type_idx >= self.func_types.len or self.func_types[type_idx].hasReferences();
    }

    /// The digest of what an exception with a tag of this type carries.
    pub fn tagParameters(self: *const AotModule, type_idx: u32) type_digest.Digest {
        if (type_idx >= self.func_types.len) return type_digest.none;
        return type_digest.ofParameters(self.func_types[type_idx].params, self.func_types[type_idx].digest);
    }

    pub fn importedTables(self: *const AotModule) []const ImportedTableDesc {
        return self.imported_tables;
    }

    pub fn importedMemories(self: *const AotModule) []const ImportedMemoryDesc {
        return self.imported_memories;
    }

    pub fn importedGlobals(self: *const AotModule) []const ImportedGlobalDesc {
        return self.imported_globals;
    }

    pub fn importedTags(self: *const AotModule) []const ImportedTagDesc {
        return self.imported_tags;
    }

    /// True if this AOT image was compiled with fuel metering at function entries
    /// and loop back-edges (either hosted CLI fuel or Unikraft fuel profile).
    pub fn isFuelMetered(self: *const AotModule) bool {
        const info = self.target_info orelse return false;
        if (info.e_flags == native_abi.fuel_profile_flag) return true;
        if (info.e_flags == native_abi.profile_flag) return false;
        return (info.e_flags & native_abi.hosted_flag_fuel_metered) != 0;
    }

    /// True if this image uses the Unikraft native fuel profile (requires explicit fuel).
    pub fn isNativeFuelProfile(self: *const AotModule) bool {
        const info = self.target_info orelse return false;
        return info.e_flags == native_abi.fuel_profile_flag;
    }

    /// True if this AOT image carries cooperative entry/loop cancel or fuel polls.
    pub fn hasCancelPoints(self: *const AotModule) bool {
        const info = self.target_info orelse return false;
        if (info.e_flags == native_abi.fuel_profile_flag) return true;
        if (info.e_flags == native_abi.profile_flag) return false;
        return (info.e_flags & (native_abi.hosted_flag_cancel_points | native_abi.hosted_flag_fuel_metered)) != 0;
    }
};

// ─── Errors ─────────────────────────────────────────────────────────────────

pub const LoadError = error{
    InvalidMagic,
    InvalidVersion,
    InvalidSection,
    UnexpectedEnd,
    UnsupportedTarget,
    /// A function starts outside the code of the file.
    InvalidFunctionOffset,
    /// A function, import or tag refers to a type that the file does not have.
    InvalidTypeIndex,
    /// A function reference in a global or among the `ref.func` targets names a function that the file does not have.
    InvalidFunctionIndex,
    OutOfMemory,
};

// ─── Binary reader ──────────────────────────────────────────────────────────

const BinaryReader = struct {
    data: []const u8,
    pos: usize = 0,

    fn remaining(self: *const BinaryReader) usize {
        return self.data.len - self.pos;
    }

    fn readByte(self: *BinaryReader) LoadError!u8 {
        if (self.pos >= self.data.len) return error.UnexpectedEnd;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    fn readBytes(self: *BinaryReader, n: usize) LoadError![]const u8 {
        if (n > self.remaining()) return error.UnexpectedEnd;
        const slice = self.data[self.pos .. self.pos + n];
        self.pos += n;
        return slice;
    }

    fn readEnum(self: *BinaryReader, comptime T: type) LoadError!T {
        return std.enums.fromInt(T, try self.readByte()) orelse error.InvalidSection;
    }

    /// Room for `count` entries that take at least `entry_size` bytes each.
    fn allocate(self: *const BinaryReader, comptime T: type, allocator: std.mem.Allocator, count: u32, entry_size: usize) LoadError![]T {
        if (count > self.remaining() / entry_size) return error.UnexpectedEnd;
        return allocator.alloc(T, count) catch return error.OutOfMemory;
    }

    fn readCopy(self: *BinaryReader, allocator: std.mem.Allocator) LoadError![]const u8 {
        return allocator.dupe(u8, try self.readBytes(try self.readU32Le())) catch return error.OutOfMemory;
    }

    fn readValTypes(self: *BinaryReader, allocator: std.mem.Allocator) LoadError![]const types.ValType {
        const val_types = try self.allocate(types.ValType, allocator, try self.readU32Le(), 1);
        for (val_types) |*val_type| val_type.* = try self.readEnum(types.ValType);
        return val_types;
    }

    fn readU32Le(self: *BinaryReader) LoadError!u32 {
        const bytes = try self.readBytes(4);
        return std.mem.readInt(u32, bytes[0..4], .little);
    }

    fn readU16Le(self: *BinaryReader) LoadError!u16 {
        const bytes = try self.readBytes(2);
        return std.mem.readInt(u16, bytes[0..2], .little);
    }

    fn readU64Le(self: *BinaryReader) LoadError!u64 {
        const bytes = try self.readBytes(8);
        return std.mem.readInt(u64, bytes[0..8], .little);
    }
};

// ─── Public API ─────────────────────────────────────────────────────────────

/// Load an AOT binary from raw bytes into an AotModule.
pub fn load(data: []const u8, allocator: std.mem.Allocator) LoadError!AotModule {
    return loadWithOptions(data, allocator, .{});
}

pub const LoadOptions = struct {
    borrow_data_segment_bytes: bool = false,
    /// The length of the code when it was read elsewhere and the text section
    /// of `data` is empty, as `file_loader` does; null if the code is in `data`.
    code_len: ?usize = null,
};

pub fn loadWithOptions(
    data: []const u8,
    allocator: std.mem.Allocator,
    options: LoadOptions,
) LoadError!AotModule {
    var reader = BinaryReader{ .data = data };

    // Validate magic number
    const magic = try reader.readU32Le();
    if (magic != types.aot_magic) return error.InvalidMagic;

    // Validate version
    const version = try reader.readU32Le();
    if (!types.isSupportedAotVersion(version)) return error.InvalidVersion;

    var module = AotModule{};
    var arena: std.heap.ArenaAllocator = .init(allocator);
    errdefer arena.deinit();
    var seen: u32 = 0;

    // Parse sections
    while (reader.remaining() > 0) {
        const section_id = try reader.readU32Le();
        if (std.math.cast(u5, section_id)) |bit| {
            if (seen & @as(u32, 1) << bit != 0) return error.InvalidSection;
            seen |= @as(u32, 1) << bit;
        }
        var section: BinaryReader = .{ .data = try reader.readBytes(try reader.readU32Le()) };

        switch (@as(AotSectionType, @fromBackingInt(section_id))) {
            .target_info => module.target_info = try parseTargetInfo(&section),
            .text => module.text_section = section.data,
            .function => try parseFunctionSection(&section, &module, arena.allocator()),
            .@"export" => try parseExportSection(&section, &module, arena.allocator()),
            .data => try parseDataSection(&section, &module, arena.allocator(), options.borrow_data_segment_bytes),
            .import => try parseImportSection(&section, &module, arena.allocator()),
            .memory => try parseMemorySection(&section, &module, arena.allocator()),
            .global => try parseGlobalSection(&section, &module, arena.allocator()),
            .elem => try parseElemSection(&section, &module, arena.allocator()),
            .start => module.start_function = try section.readU32Le(),
            .type => try parseTypeSection(&section, &module, arena.allocator()),
            .tag => try parseTagSection(&section, &module, arena.allocator()),
            .table => try parseTableSection(&section, &module, arena.allocator()),
            .name => try parseNameSection(&section, &module, arena.allocator()),
            .type_digest => try parseTypeDigestSection(&section, &module, arena.allocator()),
            .funcref_targets => try parseFuncrefTargetsSection(&section, &module, arena.allocator()),
            else => {}, // Skip unknown/unhandled sections
        }
    }
    try checkReferences(&module, options.code_len orelse if (module.text_section) |text| text.len else 0);

    module.arena = arena.state;
    return module;
}

/// The runtime takes function offsets, type indices and function references from the file as they
/// are, once per module, after all sections, which may come in any order. A function without code,
/// which lazy compilation leaves, may start at the end of the code. A module without types is an
/// older form in which every type index is 0 and none is used.
fn checkReferences(module: *const AotModule, code_len: usize) LoadError!void {
    for (module.func_offsets) |offset| if (offset > code_len) return error.InvalidFunctionOffset;
    const type_count = @max(module.func_types.len, 1);
    for (module.local_func_type_indices) |index| if (index >= type_count) return error.InvalidTypeIndex;
    for (module.imports) |import| if (import.kind == .function and import.func_type_idx >= type_count) return error.InvalidTypeIndex;
    for (module.imported_tags) |tag| if (tag.type_idx >= module.func_types.len) return error.InvalidTypeIndex;
    for (module.tag_types) |index| if (index >= module.func_types.len) return error.InvalidTypeIndex;
    const function_count = @as(u64, module.import_function_count) + module.func_count;
    for (module.funcref_targets) |index| if (index >= function_count) return error.InvalidFunctionIndex;
    // A function reference in a global is stored as its index plus 1, and 0 is null.
    for (module.global_inits) |global| {
        const val_type: types.ValType = @fromBackingInt(global.val_type);
        if (global.source != null or !val_type.isFuncRef() or global.init_i64 == 0) continue;
        if (@as(u64, @bitCast(global.init_i64)) - 1 >= function_count) return error.InvalidFunctionIndex;
    }
}

/// Free everything that `load` allocated.
pub fn unload(module: *const AotModule, allocator: std.mem.Allocator) void {
    var arena = module.arena.promote(allocator);
    arena.deinit();
}

// ─── Section parsers ────────────────────────────────────────────────────────

fn parseTargetInfo(reader: *BinaryReader) LoadError!TargetInfo {
    var info: TargetInfo = undefined;
    info.bin_type = try reader.readU16Le();
    info.abi_type = try reader.readU16Le();
    info.e_type = try reader.readU16Le();
    info.e_machine = try reader.readU16Le();
    info.e_flags = try reader.readU32Le();
    info.reserved = try reader.readU32Le();
    const arch_bytes = try reader.readBytes(16);
    @memcpy(&info.arch, arch_bytes);
    info.features = try reader.readU64Le();
    return info;
}

fn parseFunctionSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    // v7 layout: interleaved (offset:u32, type_idx:u32) pairs.
    const count = try reader.readU32Le();
    const offsets = try reader.allocate(u32, allocator, count, 8);
    const tidxs = try reader.allocate(u32, allocator, count, 8);
    for (offsets, tidxs) |*offset, *type_idx| {
        offset.* = try reader.readU32Le();
        type_idx.* = try reader.readU32Le();
    }
    module.func_offsets = offsets;
    module.local_func_type_indices = tidxs;
    module.func_count = count;
}

fn parseTypeSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const entries = try reader.allocate(AotFuncType, allocator, try reader.readU32Le(), 8);
    for (entries) |*entry| {
        const params = try reader.readValTypes(allocator);
        entry.* = .{ .params = params, .results = try reader.readValTypes(allocator) };
    }
    module.func_types = entries;
}

/// A digest for each type, all zero where the value types say everything, then
/// the references of tables and globals that need one.
fn parseTypeDigestSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const section_size = reader.remaining();
    const digest_length = type_digest.none.len;
    const size = section_size -| 4;
    const type_bytes = @as(usize, module.func_types.len) * digest_length;
    const entry_length = 5 + digest_length;
    if (module.references.len > 0 or section_size < 4 or size < type_bytes or (size - type_bytes) % entry_length != 0) return error.InvalidSection;
    if (try reader.readU32Le() != module.func_types.len) return error.InvalidSection;
    for (@constCast(module.func_types)) |*func_type| func_type.digest = (try reader.readBytes(digest_length))[0..digest_length].*;
    const references = allocator.alloc(AotReference, (size - type_bytes) / entry_length) catch return error.OutOfMemory;
    for (references, 0..) |*reference, i| {
        const kind = std.enums.fromInt(types.ExternalKind, try reader.readByte()) orelse return error.InvalidSection;
        reference.* = .{ .kind = kind, .index = try reader.readU32Le(), .digest = (try reader.readBytes(digest_length))[0..digest_length].* };
        const count = switch (kind) {
            .table => module.imported_tables.len + module.tables.len,
            .global => module.imported_globals.len + module.global_inits.len,
            else => return error.InvalidSection,
        };
        if (reference.index >= count or !type_digest.isReference(reference.digest)) return error.InvalidSection;
        if (i > 0) switch (references[i - 1].order(reference.*)) {
            .lt => {},
            .eq => if (kind != .global) return error.InvalidSection,
            .gt => return error.InvalidSection,
        };
    }

    module.references = references;
}

fn parseFuncrefTargetsSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const targets = try reader.allocate(u32, allocator, try reader.readU32Le(), 4);
    for (targets) |*target| target.* = try reader.readU32Le();
    module.funcref_targets = targets;
}

/// Parse the AOT tag section (#672): a u32 count followed by `count` u32
/// type indices, one per locally-declared tag. Matches the on-wire shape of
/// the wasm tag section after the per-tag attribute byte (always 0x00 in
/// MVP exception handling) is dropped during emit.
fn parseTagSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const tag_types = try reader.allocate(u32, allocator, try reader.readU32Le(), 4);
    for (tag_types) |*type_idx| type_idx.* = try reader.readU32Le();
    module.tag_types = tag_types;
}

/// Parse the AOT function-names section (#694). Wire format mirrors the
/// emitter in `compiler/emit_aot.zig`:
///   count: u32 LE
///   for each: index: u32 LE, name_len: u32 LE, name bytes
/// Indices are in the wasm function index space (imports first, then
/// locals). Each name is allocator-duped so it outlives the source AOT
/// buffer. Purely diagnostic — used by the AOT trap helpers to render
/// `local_func[N]` symbolically.
fn parseNameSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const entries = try reader.allocate(types.NameSection.FunctionName, allocator, try reader.readU32Le(), 8);
    for (entries) |*entry| {
        const index = try reader.readU32Le();
        entry.* = .{ .index = index, .name = try reader.readCopy(allocator) };
    }
    module.function_names = entries;
}

fn parseExportSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const exports = try reader.allocate(types.ExportDesc, allocator, try reader.readU32Le(), 9);
    for (exports) |*entry| {
        const name = try reader.readCopy(allocator);
        const kind = try reader.readEnum(types.ExternalKind);
        entry.* = .{ .name = name, .kind = kind, .index = try reader.readU32Le() };
    }
    module.exports = exports;
}

fn parseDataSection(
    reader: *BinaryReader,
    module: *AotModule,
    allocator: std.mem.Allocator,
    borrow_bytes: bool,
) LoadError!void {
    const segments = try reader.allocate(AotDataSegment, allocator, try reader.readU32Le(), 9);
    for (segments) |*segment| {
        const kind = try reader.readByte();
        const memory_idx = try reader.readU32Le();
        const offset = try readSegmentOffset(reader, kind);
        const bytes = try reader.readBytes(try reader.readU32Le());
        segment.* = .{
            .memory_idx = memory_idx,
            .offset = offset,
            .data = if (borrow_bytes)
                bytes
            else
                allocator.dupe(u8, bytes) catch return error.OutOfMemory,
        };
    }
    module.data_segments = segments;
}

/// `kind` comes from the start of the segment.
fn readSegmentOffset(reader: *BinaryReader, kind: u8) LoadError!SegmentOffset {
    return switch (std.enums.fromInt(std.meta.Tag(SegmentOffset), kind) orelse return error.InvalidSection) {
        .constant => .{ .constant = try reader.readU64Le() },
        .global => .{ .global = try readGlobalExpression(reader) },
        .passive => .passive,
    };
}

fn readGlobalExpression(reader: *BinaryReader) LoadError!link_values.GlobalExpression {
    return .{ .global = try reader.readU32Le(), .factor = try reader.readU64Le(), .addend = try reader.readU64Le() };
}

fn parseImportSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const import_descs = try reader.allocate(AotImportDesc, allocator, try reader.readU32Le(), 11);

    var func_count: u32 = 0;
    var table_descs: std.ArrayList(ImportedTableDesc) = .empty;
    var memory_descs: std.ArrayList(ImportedMemoryDesc) = .empty;
    var global_descs: std.ArrayList(ImportedGlobalDesc) = .empty;
    var tag_descs: std.ArrayList(ImportedTagDesc) = .empty;

    for (import_descs) |*desc| {
        const mod_name = try reader.readCopy(allocator);
        const field_name = try reader.readCopy(allocator);
        const kind = try reader.readEnum(types.ExternalKind);
        var func_type_idx: u32 = 0;

        switch (kind) {
            .function => {
                func_type_idx = try reader.readU32Le();
                func_count += 1;
            },
            .table => {
                const elem_type = try reader.readEnum(types.ValType);
                const min = try reader.readU32Le();
                const flags = try reader.readByte();
                if (flags & ~@as(u8, 5) != 0) return error.InvalidSection;
                const max: ?u32 = if (flags & 1 != 0) try reader.readU32Le() else null;
                table_descs.append(allocator, .{
                    .module_name = mod_name,
                    .name = field_name,
                    .elem_type = elem_type,
                    .min = min,
                    .max = max,
                    .is64 = flags & 4 != 0,
                }) catch return error.OutOfMemory;
            },
            .memory => {
                const min = try reader.readU32Le();
                const has_max = try reader.readByte();
                const max: ?u32 = if (has_max != 0) try reader.readU32Le() else null;
                const is64 = (try reader.readByte()) != 0;
                const is_shared = (try reader.readByte()) != 0;
                memory_descs.append(allocator, .{
                    .module_name = mod_name,
                    .name = field_name,
                    .min = min,
                    .max = max,
                    .is64 = is64,
                    .is_shared = is_shared,
                }) catch return error.OutOfMemory;
            },
            .global => {
                const val_type = try reader.readEnum(types.ValType);
                const mutable = (try reader.readByte()) != 0;
                global_descs.append(allocator, .{
                    .module_name = mod_name,
                    .name = field_name,
                    .val_type = val_type,
                    .mutable = mutable,
                }) catch return error.OutOfMemory;
            },
            .tag => {
                // #672 commit 1: surface tag imports through to instantiation.
                // Wire format is a single u32 type-idx (matches the legacy
                // discard at the same offset).
                const type_idx = try reader.readU32Le();
                tag_descs.append(allocator, .{
                    .module_name = mod_name,
                    .name = field_name,
                    .type_idx = type_idx,
                }) catch return error.OutOfMemory;
            },
        }

        desc.* = .{
            .module_name = mod_name,
            .field_name = field_name,
            .kind = kind,
            .func_type_idx = func_type_idx,
        };
    }

    module.imports = import_descs;
    module.import_function_count = func_count;
    module.imported_tables = table_descs.items;
    module.imported_memories = memory_descs.items;
    module.imported_globals = global_descs.items;
    module.imported_tags = tag_descs.items;
}

fn parseTableSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const tbl_types = try reader.allocate(types.TableType, allocator, try reader.readU32Le(), 6);
    for (tbl_types) |*table| {
        const elem_type = try reader.readEnum(types.ValType);
        const min = try reader.readU32Le();
        const flags = try reader.readByte();
        if (flags > 7) return error.InvalidSection;
        const max: ?u64 = if (flags & 1 != 0) @as(u64, try reader.readU32Le()) else null;
        table.* = .{
            .elem_type = elem_type,
            .limits = .{ .min = min, .max = max },
            .is_table64 = flags & 4 != 0,
            .init_expr = if (flags & 2 != 0) .{ .ref_func = try reader.readU32Le() } else null,
        };
    }
    module.tables = tbl_types;
}

fn parseMemorySection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const mem_types = try reader.allocate(types.MemoryType, allocator, try reader.readU32Le(), 6);
    for (mem_types) |*memory| {
        const min_pages = try reader.readU32Le();
        const has_max = try reader.readByte();
        const max_pages: ?u64 = if (has_max != 0) @as(u64, try reader.readU32Le()) else null;
        const flags = try reader.readByte();
        if (flags > 3) return error.InvalidSection;
        memory.* = .{
            .limits = .{ .min = min_pages, .max = max_pages },
            .is_shared = flags & 1 != 0,
            .is_memory64 = flags & 2 != 0,
        };
    }
    module.memories = mem_types;
}

fn parseGlobalSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const inits = try reader.allocate(AotGlobalInit, allocator, try reader.readU32Le(), 10);
    for (inits) |*global| {
        const val_type = try reader.readEnum(types.ValType);
        const flags = try reader.readByte();
        if (flags > 3) return error.InvalidSection;
        var init_i64: i64 = 0;
        var init_v128: u128 = 0;
        var source: ?link_values.GlobalExpression = null;
        if (flags & 2 != 0) {
            source = try readGlobalExpression(reader);
        } else if (val_type == .v128) {
            const init_bytes = try reader.readBytes(16);
            init_v128 = std.mem.readInt(u128, init_bytes[0..16], .little);
        } else {
            const init_bytes = try reader.readBytes(8);
            init_i64 = std.mem.readInt(i64, init_bytes[0..8], .little);
        }
        global.* = .{
            .val_type = @backingInt(val_type),
            .mutability = flags & 1,
            .init_i64 = init_i64,
            .init_v128 = init_v128,
            .source = source,
        };
    }
    module.global_inits = inits;
}

fn parseElemSection(reader: *BinaryReader, module: *AotModule, allocator: std.mem.Allocator) LoadError!void {
    const segments = try reader.allocate(AotElemSegment, allocator, try reader.readU32Le(), 9);
    for (segments) |*segment| {
        const kind = try reader.readByte();
        const table_idx = try reader.readU32Le();
        const offset = try readSegmentOffset(reader, kind);
        const indices = try reader.allocate(u32, allocator, try reader.readU32Le(), 4);
        for (indices) |*index| index.* = try reader.readU32Le();
        segment.* = .{ .table_idx = table_idx, .offset = offset, .func_indices = indices };
    }
    module.elem_segments = segments;
}

// ─── Tests ──────────────────────────────────────────────────────────────────

fn writeU32Le(buf: []u8, offset: usize, val: u32) void {
    @memcpy(buf[offset..][0..4], &std.mem.toBytes(std.mem.nativeToLittle(u32, val)));
}

fn writeU16Le(buf: []u8, offset: usize, val: u16) void {
    @memcpy(buf[offset..][0..2], &std.mem.toBytes(std.mem.nativeToLittle(u16, val)));
}

fn writeU64Le(buf: []u8, offset: usize, val: u64) void {
    @memcpy(buf[offset..][0..8], &std.mem.toBytes(std.mem.nativeToLittle(u64, val)));
}

/// Build a minimal AOT binary: header + target_info section (56 bytes total).
fn buildMinimalAot() [56]u8 {
    var buf = @as([56]u8, @splat(0));
    // Header: magic(4) + version(4) = 8 bytes
    writeU32Le(&buf, 0, types.aot_magic);
    writeU32Le(&buf, 4, types.aot_version);
    // Target info section header: type(4) + size(4) = 8 bytes
    writeU32Le(&buf, 8, 0); // section type = target_info
    writeU32Le(&buf, 12, 40); // section payload size
    // TargetInfo: bin_type(2) + abi_type(2) + e_type(2) + e_machine(2) +
    //   e_flags(4) + reserved(4) + arch(16) + features(8) = 40 bytes
    writeU16Le(&buf, 16, 1); // bin_type=AOT
    writeU16Le(&buf, 18, 0); // abi_type
    writeU16Le(&buf, 20, 2); // e_type
    writeU16Le(&buf, 22, 0x3E); // e_machine (x86_64)
    writeU32Le(&buf, 24, 0); // e_flags
    writeU32Le(&buf, 28, 0); // reserved
    @memcpy(buf[32..48], "x86_64\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    writeU64Le(&buf, 48, 0); // features
    return buf;
}

test "load: invalid magic returns error" {
    var bad_magic = [_]u8{ 0x00, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00 };
    const result = load(&bad_magic, std.testing.allocator);
    try std.testing.expectError(error.InvalidMagic, result);
}

test "load: invalid version returns error" {
    var bad_version: [8]u8 = undefined;
    std.mem.writeInt(u32, bad_version[0..4], types.aot_magic, .little);
    std.mem.writeInt(u32, bad_version[4..8], 99, .little); // wrong version
    const result = load(&bad_version, std.testing.allocator);
    try std.testing.expectError(error.InvalidVersion, result);
}

test "load: valid minimal AOT binary parses target info" {
    const data = buildMinimalAot();

    const module = try load(&data, std.testing.allocator);
    defer unload(&module, std.testing.allocator);

    try std.testing.expect(module.target_info != null);
    const ti = module.target_info.?;
    try std.testing.expectEqual(@as(u16, 1), ti.bin_type);
    try std.testing.expectEqual(@as(u16, 0x3E), ti.e_machine);
    try std.testing.expect(std.mem.startsWith(u8, &ti.arch, "x86_64"));
}

test "load: truncated input returns UnexpectedEnd" {
    // Only magic, no version
    var short: [4]u8 = undefined;
    std.mem.writeInt(u32, short[0..4], types.aot_magic, .little);
    const result = load(&short, std.testing.allocator);
    try std.testing.expectError(error.UnexpectedEnd, result);
}

test "unload: frees without leaks on empty module" {
    const module = AotModule{};
    unload(&module, std.testing.allocator);
}

/// Header, a text section of `code_len` bytes and a function section with `entries` of offset and type.
fn buildFunctionAot(allocator: std.mem.Allocator, code_len: u32, entries: []const [2]u32) ![]u8 {
    const len = 8 + 8 + @as(usize, code_len) + 8 + 4 + 8 * entries.len;
    const data = try allocator.alloc(u8, len);
    @memset(data, 0xc3);
    writeU32Le(data, 0, types.aot_magic);
    writeU32Le(data, 4, types.aot_version);
    writeU32Le(data, 8, @backingInt(AotSectionType.text));
    writeU32Le(data, 12, code_len);
    var at: usize = 16 + code_len;
    writeU32Le(data, at, @backingInt(AotSectionType.function));
    writeU32Le(data, at + 4, @intCast(4 + 8 * entries.len));
    writeU32Le(data, at + 8, @intCast(entries.len));
    at += 12;
    for (entries) |entry| {
        writeU32Le(data, at, entry[0]);
        writeU32Le(data, at + 4, entry[1]);
        at += 8;
    }
    return data;
}

test "load: function section with offsets" {
    const allocator = std.testing.allocator;
    const data = try buildFunctionAot(allocator, 192, &.{ .{ 0, 0 }, .{ 64, 0 }, .{ 128, 0 } });
    defer allocator.free(data);
    const module = try load(data, allocator);
    defer unload(&module, allocator);

    try std.testing.expectEqual(@as(u32, 3), module.func_count);
    try std.testing.expectEqual(@as(u32, 0), module.func_offsets[0]);
    try std.testing.expectEqual(@as(u32, 64), module.func_offsets[1]);
    try std.testing.expectEqual(@as(u32, 128), module.func_offsets[2]);
}

test "load: refuses a function outside the code or with a missing type" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { code_len: u32, entries: []const [2]u32, err: LoadError }{
        .{ .code_len = 64, .entries = &.{ .{ 0, 0 }, .{ 65, 0 } }, .err = error.InvalidFunctionOffset },
        .{ .code_len = 0, .entries = &.{.{ 1, 0 }}, .err = error.InvalidFunctionOffset },
        .{ .code_len = 64, .entries = &.{.{ 0xffff_fff0, 0 }}, .err = error.InvalidFunctionOffset },
        .{ .code_len = 64, .entries = &.{.{ 0, 1 }}, .err = error.InvalidTypeIndex },
    };
    for (cases) |case| {
        const data = try buildFunctionAot(allocator, case.code_len, case.entries);
        defer allocator.free(data);
        try std.testing.expectError(case.err, load(data, allocator));
    }
    // The text that `file_loader` read elsewhere counts instead of the empty section,
    // and a function without code may start at its end.
    const data = try buildFunctionAot(allocator, 0, &.{ .{ 0, 0 }, .{ 32, 0 } });
    defer allocator.free(data);
    try std.testing.expectError(error.InvalidFunctionOffset, loadWithOptions(data, allocator, .{ .code_len = 31 }));
    const module = try loadWithOptions(data, allocator, .{ .code_len = 32 });
    unload(&module, allocator);
}

fn appendAotSection(data: *std.ArrayList(u8), allocator: std.mem.Allocator, id: AotSectionType, body: []const u8) !void {
    var header: [8]u8 = undefined;
    writeU32Le(&header, 0, @backingInt(id));
    writeU32Le(&header, 4, @intCast(body.len));
    try data.appendSlice(allocator, &header);
    try data.appendSlice(allocator, body);
}

test "load: refuses a function reference to a function that the file does not have" {
    const allocator = std.testing.allocator;
    const function = try buildFunctionAot(allocator, 64, &.{.{ 0, 0 }});
    defer allocator.free(function);
    // A `funcref` global stores the function index plus 1. The `ref.func` targets come before
    // the function section, so they can only be checked once all sections are read.
    const cases = [_]struct { init: u64, target: u32, ok: bool }{
        .{ .init = 1, .target = 0, .ok = true },
        .{ .init = 2, .target = 0, .ok = false },
        .{ .init = 0x1_0000_0001, .target = 0, .ok = false },
        .{ .init = 1, .target = 1, .ok = false },
    };
    for (cases) |case| {
        var data: std.ArrayList(u8) = .empty;
        defer data.deinit(allocator);
        try data.appendSlice(allocator, function[0..8]);
        var targets: [8]u8 = undefined;
        writeU32Le(&targets, 0, 1);
        writeU32Le(&targets, 4, case.target);
        try appendAotSection(&data, allocator, .funcref_targets, &targets);
        try data.appendSlice(allocator, function[8..]);
        var global: [14]u8 = undefined;
        writeU32Le(&global, 0, 1);
        global[4] = @backingInt(types.ValType.funcref);
        global[5] = 0;
        std.mem.writeInt(u64, global[6..14], case.init, .little);
        try appendAotSection(&data, allocator, .global, &global);
        if (case.ok) {
            const module = try load(data.items, allocator);
            unload(&module, allocator);
        } else try std.testing.expectError(error.InvalidFunctionIndex, load(data.items, allocator));
    }
}

test "load: export section round-trip" {
    // Header(8) + section header(8) + count(4) + name_len(4) + "main"(4) + kind(1) + index(4) = 33
    var data = @as([33]u8, @splat(0));
    writeU32Le(&data, 0, types.aot_magic);
    writeU32Le(&data, 4, types.aot_version);
    writeU32Le(&data, 8, 4); // section type = export
    writeU32Le(&data, 12, 17); // section size: count(4) + name_len(4) + "main"(4) + kind(1) + index(4) = 17
    writeU32Le(&data, 16, 1); // count
    writeU32Le(&data, 20, 4); // name_len
    @memcpy(data[24..28], "main");
    data[28] = 0x00; // kind = function
    writeU32Le(&data, 29, 42); // index

    const allocator = std.testing.allocator;
    const module = try load(&data, allocator);
    defer unload(&module, allocator);

    try std.testing.expectEqual(@as(usize, 1), module.exports.len);
    try std.testing.expect(std.mem.eql(u8, module.exports[0].name, "main"));
    try std.testing.expectEqual(types.ExternalKind.function, module.exports[0].kind);
    try std.testing.expectEqual(@as(u32, 42), module.exports[0].index);
}

test "AotModule: findExport" {
    const exports = [_]types.ExportDesc{
        .{ .name = "memory", .kind = .memory, .index = 0 },
        .{ .name = "run", .kind = .function, .index = 5 },
    };
    const module = AotModule{ .exports = &exports };

    const found = module.findExport("run", .function);
    try std.testing.expect(found != null);
    try std.testing.expectEqual(@as(u32, 5), found.?.index);

    // Wrong kind
    try std.testing.expectEqual(@as(?types.ExportDesc, null), module.findExport("run", .table));
    // Missing name
    try std.testing.expectEqual(@as(?types.ExportDesc, null), module.findExport("missing", .function));
}

test "load: passive data segment preserves index and bytes" {
    var data = @as([30]u8, @splat(0));
    writeU32Le(&data, 0, types.aot_magic);
    writeU32Le(&data, 4, types.aot_version);
    writeU32Le(&data, 8, 5); // data section
    writeU32Le(&data, 12, 14);
    writeU32Le(&data, 16, 1);
    data[20] = @backingInt(std.meta.Tag(SegmentOffset).passive);
    writeU32Le(&data, 21, 0);
    writeU32Le(&data, 25, 1);
    data[29] = 0xa5;

    const allocator = std.testing.allocator;
    const module = try load(&data, allocator);
    defer unload(&module, allocator);

    try std.testing.expectEqual(@as(usize, 1), module.data_segments.len);
    const segment = module.data_segments[0];
    try std.testing.expectEqual(SegmentOffset.passive, segment.offset);
    try std.testing.expectEqual(@as(u32, 0), segment.memory_idx);
    try std.testing.expectEqualSlices(u8, &.{0xa5}, segment.data);
}
