//! WebAssembly bytecode interpreter.
//!
//! Executes Wasm functions using a switch-based dispatch loop.
//! Supports MVP i32/i64/f32/f64 arithmetic, comparisons, conversions,
//! locals, globals, memory load/store, and parametric instructions.

const std = @import("std");
const types = @import("../common/types.zig");
const ExecEnv = @import("../common/exec_env.zig").ExecEnv;
const CallFrame = @import("../common/exec_env.zig").CallFrame;
const exec_env_mod = @import("../common/exec_env.zig");
const StackValue = exec_env_mod.StackValue;
const function_refs = @import("function_refs.zig");
const HostTrapInfo = @import("../common/exec_env.zig").HostTrapInfo;
const host_signatures = @import("../common/host_signatures.zig");

// NaN canonicalization per Wasm spec
inline fn canonF32(val: f32) f32 {
    return if (std.math.isNan(val)) @as(f32, @bitCast(@as(u32, 0x7FC00000))) else val;
}
inline fn canonF64(val: f64) f64 {
    return if (std.math.isNan(val)) @as(f64, @bitCast(@as(u64, 0x7FF8000000000000))) else val;
}

// Wasm-spec-compliant min/max that handle NaN propagation and signed zeros.
// Wasm requires: min(-0, +0) = -0, max(-0, +0) = +0.
inline fn wasmMinF32(a: f32, b: f32) f32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return canonF32(std.math.nan(f32));
    if (a == b) return @bitCast(@as(u32, @bitCast(a)) | @as(u32, @bitCast(b)));
    return @min(a, b);
}
inline fn wasmMaxF32(a: f32, b: f32) f32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return canonF32(std.math.nan(f32));
    if (a == b) return @bitCast(@as(u32, @bitCast(a)) & @as(u32, @bitCast(b)));
    return @max(a, b);
}
inline fn wasmMinF64(a: f64, b: f64) f64 {
    if (std.math.isNan(a) or std.math.isNan(b)) return canonF64(std.math.nan(f64));
    if (a == b) return @bitCast(@as(u64, @bitCast(a)) | @as(u64, @bitCast(b)));
    return @min(a, b);
}
inline fn wasmMaxF64(a: f64, b: f64) f64 {
    if (std.math.isNan(a) or std.math.isNan(b)) return canonF64(std.math.nan(f64));
    if (a == b) return @bitCast(@as(u64, @bitCast(a)) & @as(u64, @bitCast(b)));
    return @max(a, b);
}

// Wasm nearest: round to nearest integer, ties to even.
// Zig's @round uses ties-away-from-zero, so we use the add-subtract trick
// which relies on hardware FP default rounding mode (ties-to-even).
inline fn wasmNearestF32(x: f32) f32 {
    if (std.math.isNan(x)) return canonF32(x);
    const mag = @abs(x);
    if (mag == 0.0 or mag >= 0x1.0p23) return x;
    const magic: f32 = 0x1.0p23;
    const result = (mag + magic) - magic;
    return std.math.copysign(result, x);
}
inline fn wasmNearestF64(x: f64) f64 {
    if (std.math.isNan(x)) return canonF64(x);
    const mag = @abs(x);
    if (mag == 0.0 or mag >= 0x1.0p52) return x;
    const magic: f64 = 0x1.0p52;
    const result = (mag + magic) - magic;
    return std.math.copysign(result, x);
}

const Opcode = @import("opcode.zig").Opcode;
const immediates = @import("immediates.zig");
const type_digest = @import("../common/type_digest.zig");
const simd = @import("simd.zig");
const leb128 = @import("../../shared/utils/leb128.zig");
const platform = @import("../../platform/platform.zig");
const config = @import("../../config.zig");

pub const TrapError = error{
    OutOfFuel,
    Unreachable,
    IntegerOverflow,
    IntegerDivisionByZero,
    InvalidConversionToInteger,
    StackOverflow,
    StackUnderflow,
    CallStackOverflow,
    CallStackUnderflow,
    OutOfBoundsMemoryAccess,
    OutOfBoundsTableAccess,
    UninitializedElement,
    IndirectCallTypeMismatch,
    UnknownFunction,
    UnknownOpcode,
    UnalignedAtomicAccess,
    ExpectedSharedMemory,
    ThreadCancelled,
    UncaughtException,
};

pub const default_fuel: u32 = config.benchmark_interp_fuel;

pub const ExecuteOptions = struct {
    fuel: ?u64 = default_fuel,
    /// Optional cooperative cancellation flag checked periodically during
    /// dispatch (active even when `lib_wasi_threads` is disabled).
    cancel_flag: ?*const std.atomic.Value(u32) = null,
    /// Optional output receiving remaining fuel after execution (for sharing
    /// one fuel budget across `(start)` and entrypoint/export calls).
    remaining_fuel_out: ?*u64 = null,
};

const FuelBudget = struct {
    remaining: ?u64,
    cancel_flag: ?*const std.atomic.Value(u32) = null,
    ticks: u32 = 0,

    fn consume(self: *FuelBudget) TrapError!void {
        self.ticks +%= 1;
        const rem = self.remaining orelse return;
        if (rem == 0) return error.OutOfFuel;
        self.remaining = rem - 1;
    }
};

/// Sentinel type_idx for GC objects that wrap externref values via any.convert_extern.
/// Used by refTestMatch to distinguish externref-wrapped anyref from real i31/struct/array.
const EXTERNREF_SENTINEL_TYPE: u32 = 0xFFFF_FFFE;
/// Sentinel type_idx for GC objects that hold an i31 value for extern.convert_any.
const I31_SENTINEL_TYPE: u32 = 0xFFFF_FFFD;
/// Set in an externref that is the index of a GC object, not a reference of the host.
const internal_externref: u32 = 0x8000_0000;
/// How many elements an array can have.
pub const max_array_elements = 65536;

/// Result from dispatchLoop indicating how the function exited.
const DispatchResult = enum(u32) {
    /// Normal return (.end at function level or .return).
    normal = 0,
    /// Tail call — the target func_idx is stored separately.
    tail_call = 1,
};

// ── LEB128 helpers for bytecode ──────────────────────────────────────────

const Memarg = struct { mem_idx: u32, offset: u64 };

/// Read a memarg from bytecode: alignment (with multi-memory bit 6) + offset.
/// Returns the memory index and offset.
inline fn readMemarg(code: []const u8, ip: *usize) Memarg {
    const align_flags = readU32(code, ip);
    const mem_idx: u32 = if (align_flags & 0x40 != 0) readU32(code, ip) else 0;
    const offset = leb128.readUnsignedLossy(u64, code, ip);
    return .{ .mem_idx = mem_idx, .offset = offset };
}

/// Pop address from the stack, handling memory64 (i64 address) vs i32.
inline fn popMemAddr(env: *ExecEnv, mem_idx: u32) TrapError!u64 {
    const mem = env.module_inst.getMemory(mem_idx) orelse return error.OutOfBoundsMemoryAccess;
    if (mem.memory_type.is_memory64) {
        return @bitCast(try env.popI64());
    } else {
        return @as(u64, @as(u32, @bitCast(try env.popI32())));
    }
}

const ResolvedMem = struct {
    mem: *types.MemoryInstance,
    /// Stops at the end of the address space, which is always out of bounds.
    addr: u64,
    /// The address modulo 2^64, for the alignment.
    wrapped: u64 = 0,
};

inline fn resolveMem(
    env: *ExecEnv,
    mem_idx: u32,
    offset: u64,
    mem0: *?*types.MemoryInstance,
    mem0_is_64: *bool,
) TrapError!ResolvedMem {
    if (mem_idx == 0) {
        const mem = mem0.* orelse blk: {
            const m = env.module_inst.getMemory(0) orelse return error.OutOfBoundsMemoryAccess;
            mem0.* = m;
            mem0_is_64.* = m.memory_type.is_memory64;
            break :blk m;
        };
        const base_addr: u64 = if (mem0_is_64.*)
            @bitCast(try env.popI64())
        else
            @as(u64, @as(u32, @bitCast(try env.popI32())));
        return .{ .mem = mem, .addr = base_addr +| offset, .wrapped = base_addr +% offset };
    }
    const mem = env.module_inst.getMemory(mem_idx) orelse return error.OutOfBoundsMemoryAccess;
    const base_addr: u64 = if (mem.memory_type.is_memory64)
        @bitCast(try env.popI64())
    else
        @as(u64, @as(u32, @bitCast(try env.popI32())));
    return .{ .mem = mem, .addr = base_addr +| offset, .wrapped = base_addr +% offset };
}

/// Pop a table index, handling table64 (i64 index). Returns u32 or OutOfBoundsTableAccess.
inline fn popTableIdx(env: *ExecEnv, table: *types.TableInstance) TrapError!u32 {
    if (table.table_type.is_table64) {
        const idx64: u64 = @bitCast(try env.popI64());
        if (idx64 > std.math.maxInt(u32)) return error.OutOfBoundsTableAccess;
        return @intCast(idx64);
    } else {
        return @bitCast(try env.popI32());
    }
}

inline fn readU32(code: []const u8, ip: *usize) u32 {
    return leb128.readUnsignedLossy(u32, code, ip);
}

fn readHeapType(code: []const u8, ip: *usize) immediates.Type {
    return immediates.heapType(code, ip) catch unreachable; // the loader has read it before
}

inline fn readI32(code: []const u8, ip: *usize) i32 {
    return leb128.readSignedLossy(i32, code, ip);
}

inline fn readI64(code: []const u8, ip: *usize) i64 {
    return leb128.readSignedLossy(i64, code, ip);
}

fn unwindBranchStackSlow(env: *ExecEnv, label: Label) TrapError!void {
    @branchHint(.cold);
    if (env.sp < label.arity) return error.StackUnderflow;
    if (label.stack_height + label.arity > env.operand_stack.len) return error.StackOverflow;
    const src_start = env.sp - label.arity;
    if (label.stack_height != src_start) {
        try env.copyStackRange(label.stack_height, src_start, label.arity);
    }
    env.sp = label.stack_height + label.arity;
}

inline fn unwindBranchStack(env: *ExecEnv, label: Label) TrapError!void {
    if (label.arity == 0) {
        env.sp = label.stack_height;
        return;
    }
    return unwindBranchStackSlow(env, label);
}

/// Check if a ref value that is not null matches a target type for ref.test/ref.cast.
fn refTestMatch(ref: types.Value, target: immediates.Type, module_inst: *types.ModuleInstance) i32 {
    const heap_type = target.tidx;
    if (heap_type == immediates.bottom_func or heap_type == immediates.bottom_extern) return 0;
    // Abstract heap types
    if (!target.isIndexed()) switch (target.vt) {
        .i31ref => {
            return switch (ref) {
                .i31ref => |r| if (r != null) @as(i32, 1) else 0,
                .anyref, .eqref => |r| blk: {
                    if (r == null) break :blk @as(i32, 0);
                    // Check if this is a GC object (struct/array) — if so, not i31
                    if (getGcObject(module_inst, r.?) != null) break :blk 0;
                    break :blk 1; // Not a GC object → must be i31
                },
                .nullref => 0,
                else => 0,
            };
        },
        .eqref => {
            return switch (ref) {
                .i31ref, .eqref, .structref, .arrayref => |r| if (r != null) @as(i32, 1) else 0,
                .anyref => |r| blk: {
                    if (r == null) break :blk @as(i32, 0);
                    // Check if this is a GC object; externref-wrapped anyref is NOT eq-compatible
                    const obj = getGcObject(module_inst, r.?) orelse break :blk 0;
                    if (obj.type_idx == EXTERNREF_SENTINEL_TYPE) break :blk 0;
                    break :blk 1;
                },
                .nullref => 0,
                else => 0,
            };
        },
        .anyref => {
            return switch (ref) {
                .i31ref, .eqref, .anyref, .structref, .arrayref => |r| if (r != null) @as(i32, 1) else 0,
                .nullref => 0,
                else => 0,
            };
        },
        .externref, .nonexternref => {
            return switch (ref) {
                .externref, .nonexternref => |r| if (r != null) @as(i32, 1) else 0,
                else => 0,
            };
        },
        .funcref, .nonfuncref => {
            return switch (ref) {
                .funcref, .nonfuncref => |r| if (r != null) @as(i32, 1) else 0,
                else => 0,
            };
        },
        .exnref => return @intFromBool(ref == .exnref),
        .structref => {
            return switch (ref) {
                .structref => |r| if (r != null) @as(i32, 1) else 0,
                .anyref, .eqref => |r| blk: {
                    if (r == null) break :blk @as(i32, 0);
                    const obj = getGcObject(module_inst, r.?) orelse break :blk 0;
                    if (obj.type_idx == EXTERNREF_SENTINEL_TYPE) break :blk 0;
                    break :blk if (obj.type_idx < module_inst.module.types.len and module_inst.module.types[obj.type_idx].kind == .struct_) @as(i32, 1) else 0;
                },
                else => 0,
            };
        },
        .arrayref => {
            return switch (ref) {
                .arrayref => |r| if (r != null) @as(i32, 1) else 0,
                .anyref, .eqref => |r| blk: {
                    if (r == null) break :blk @as(i32, 0);
                    const obj = getGcObject(module_inst, r.?) orelse break :blk 0;
                    if (obj.type_idx == EXTERNREF_SENTINEL_TYPE) break :blk 0;
                    break :blk if (obj.type_idx < module_inst.module.types.len and module_inst.module.types[obj.type_idx].kind == .array) @as(i32, 1) else 0;
                },
                else => 0,
            };
        },
        else => return 0,
    };
    // Concrete type index: check if ref's type is a subtype of heap_type
    switch (ref) {
        .funcref, .nonfuncref => |r| {
            const func_idx = r orelse return 0;
            const module = module_inst.module;
            const actual_type_idx = module.getRawFuncTypeIdx(func_idx) orelse return 0;
            return if (typeIsSubtype(actual_type_idx, heap_type, module)) @as(i32, 1) else 0;
        },
        .structref, .arrayref => |r| {
            const obj_idx = r orelse return 0;
            const obj = getGcObject(module_inst, obj_idx) orelse return 0;
            return if (typeIsSubtype(obj.type_idx, heap_type, module_inst.module)) @as(i32, 1) else 0;
        },
        .anyref, .eqref => |r| {
            const obj_idx = r orelse return 0;
            // Could be an i31 value or a GC object
            if (getGcObject(module_inst, obj_idx)) |obj| {
                return if (typeIsSubtype(obj.type_idx, heap_type, module_inst.module)) @as(i32, 1) else 0;
            }
            return 0;
        },
        else => return 0,
    }
}

/// Check if type_idx is a subtype of target_idx within the same module,
/// using canonical type IDs and the supertype chain.
fn typeIsSubtype(type_idx: u32, target_idx: u32, module: *const types.WasmModule) bool {
    // Same index is always a match
    if (type_idx == target_idx) return true;
    // Check canonical equivalence
    if (type_idx < module.canonical_type_map.len and target_idx < module.canonical_type_map.len) {
        if (module.canonical_type_map[type_idx] == module.canonical_type_map[target_idx]) return true;
    }
    // Walk supertype chain
    var current = type_idx;
    var depth: u32 = 0;
    while (depth < 100) : (depth += 1) {
        if (current >= module.types.len) break;
        const parent = module.types[current].supertype_idx;
        if (parent == 0xFFFFFFFF) break;
        if (parent == target_idx) return true;
        if (parent < module.canonical_type_map.len and target_idx < module.canonical_type_map.len) {
            if (module.canonical_type_map[parent] == module.canonical_type_map[target_idx]) return true;
        }
        current = parent;
    }
    return false;
}

// ── GC Heap helpers ─────────────────────────────────────────────────────

fn getGcObject(inst: *types.ModuleInstance, idx: u32) ?*types.GcObject {
    if (idx < inst.gc_objects.items.len) return &inst.gc_objects.items[idx];
    return null;
}

pub fn allocGcObject(inst: *types.ModuleInstance, type_idx: u32, fields: []const types.Value) TrapError!u32 {
    return allocGcObjectOwned(inst, type_idx, fields, &.{});
}

fn allocGcObjectEmpty(inst: *types.ModuleInstance, type_idx: u32, field_count: usize) TrapError!u32 {
    if (field_count > max_array_elements) return error.StackOverflow;
    const fields = inst.allocator.alloc(types.Value, field_count) catch return error.StackOverflow;
    errdefer inst.allocator.free(fields);
    const idx: u32 = @intCast(inst.gc_objects.items.len);
    inst.gc_objects.append(inst.allocator, .{
        .type_idx = type_idx,
        .fields = fields,
    }) catch return error.StackOverflow;
    return idx;
}

fn allocGcObjectOwned(
    inst: *types.ModuleInstance,
    type_idx: u32,
    fields: []const types.Value,
    owners: []const ?*types.ModuleInstance,
) TrapError!u32 {
    if (fields.len > max_array_elements) return error.StackOverflow;
    const idx: u32 = @intCast(inst.gc_objects.items.len);
    const fields_copy = inst.allocator.alloc(types.Value, fields.len) catch return error.StackOverflow;
    errdefer inst.allocator.free(fields_copy);
    @memcpy(fields_copy, fields);
    var has_owner = false;
    for (owners) |owner| {
        if (owner != null) {
            has_owner = true;
            break;
        }
    }
    const owner_copy: []?*types.ModuleInstance = if (owners.len == fields.len and has_owner)
        inst.allocator.dupe(?*types.ModuleInstance, owners) catch return error.StackOverflow
    else
        &.{};
    errdefer if (owner_copy.len > 0) inst.allocator.free(owner_copy);
    inst.gc_objects.append(inst.allocator, .{
        .type_idx = type_idx,
        .fields = fields_copy,
        .function_owners = owner_copy,
    }) catch return error.StackOverflow;
    return idx;
}

fn storedFunctionOwner(
    object: *const types.GcObject,
    index: usize,
    value: types.Value,
    fallback: *types.ModuleInstance,
) ?*types.ModuleInstance {
    return switch (value) {
        .funcref, .nonfuncref => |function| if (function != null)
            (if (object.function_owners.len > index) object.function_owners[index] orelse fallback else fallback)
        else
            null,
        else => null,
    };
}

inline fn setGcField(env: *ExecEnv, object: *types.GcObject, index: usize, stacked: StackValue) TrapError!void {
    object.fields[index] = stacked.value;
    if (object.function_owners.len == 0 and stacked.function_owner == null) return;
    try setGcFieldOwner(env, object, index, stacked.function_owner);
}

noinline fn setGcFieldOwner(env: *ExecEnv, object: *types.GcObject, index: usize, owner: ?*types.ModuleInstance) TrapError!void {
    if (object.function_owners.len == 0) {
        object.function_owners = env.module_inst.allocator.alloc(
            ?*types.ModuleInstance,
            object.fields.len,
        ) catch return error.StackOverflow;
        @memset(object.function_owners, null);
    }
    object.function_owners[index] = owner;
}

/// Move the top `fields.len` stack values into `fields` when no stacked value has an owner.
fn popPlainFields(env: *ExecEnv, fields: []types.Value) TrapError!bool {
    if (env.function_owners.len != 0) return false;
    if (env.sp < fields.len) return error.StackUnderflow;
    env.sp -= @intCast(fields.len);
    @memcpy(fields, env.operand_stack[env.sp..][0..fields.len]);
    return true;
}

fn pushGcField(env: *ExecEnv, object: *const types.GcObject, index: usize) TrapError!void {
    const value = object.fields[index];
    if (storedFunctionOwner(object, index, value, env.module_inst)) |owner|
        try env.pushFunction(value, owner)
    else
        try env.push(value);
}

pub fn defaultValue(vt: types.ValType) types.Value {
    return switch (vt) {
        .i32 => .{ .i32 = 0 },
        .i64 => .{ .i64 = 0 },
        .f32 => .{ .f32 = 0.0 },
        .f64 => .{ .f64 = 0.0 },
        .v128 => .{ .v128 = 0 },
        .funcref => .{ .funcref = null },
        .externref => .{ .externref = null },
        .anyref => .{ .anyref = null },
        .eqref => .{ .eqref = null },
        .i31ref => .{ .i31ref = null },
        .structref => .{ .structref = null },
        .arrayref => .{ .arrayref = null },
        .nullref => .{ .nullref = null },
        .exnref => .{ .exnref = null },
        .nonfuncref => .{ .nonfuncref = null },
        .nonexternref => .{ .nonexternref = null },
    };
}

/// any.convert_extern: a reference of the host gets an object around it.
pub fn externToAny(inst: *types.ModuleInstance, ref: types.Value) TrapError!types.Value {
    const handle = switch (ref) {
        .externref, .nonexternref => |r| r orelse return .{ .anyref = null },
        else => return .{ .anyref = null },
    };
    if (handle & internal_externref != 0) {
        const index = handle & ~internal_externref;
        if (getGcObject(inst, index)) |object| {
            if (object.type_idx == I31_SENTINEL_TYPE) return object.fields[0];
            if (object.type_idx < inst.module.types.len)
                return if (inst.module.types[object.type_idx].kind == .array) .{ .arrayref = index } else .{ .structref = index };
        }
    }
    return .{ .anyref = try allocGcObject(inst, EXTERNREF_SENTINEL_TYPE, &.{.{ .externref = handle }}) };
}

/// extern.convert_any, the inverse of `externToAny`.
pub fn anyToExtern(inst: *types.ModuleInstance, ref: types.Value) TrapError!types.Value {
    const index = switch (ref) {
        .i31ref => |r| if (r == null) return .{ .externref = null } else try allocGcObject(inst, I31_SENTINEL_TYPE, &.{ref}),
        .anyref, .eqref, .structref, .arrayref => |r| r orelse return .{ .externref = null },
        // From the host, which does not wrap its references.
        .externref, .nonexternref => return ref,
        else => return .{ .externref = null },
    };
    const object = getGcObject(inst, index) orelse return error.Unreachable;
    if (object.type_idx == EXTERNREF_SENTINEL_TYPE) return object.fields[0];
    return .{ .externref = index | internal_externref };
}

/// The elements of an array in the bytes of a data segment.
const DataElement = struct {
    value_type: types.ValType,
    size: u32,

    fn of(array: *const types.FuncType) DataElement {
        const value_type = array.field_types[0];
        const packed_size: u32 = array.field_muts[0] >> 4; // 1 for i8, 2 for i16
        return .{ .value_type = value_type, .size = if (packed_size != 0) packed_size else switch (value_type) {
            .i64, .f64 => 8,
            .v128 => 16,
            else => 4,
        } };
    }

    fn read(self: DataElement, bytes: []const u8) types.Value {
        return switch (self.value_type) {
            .i64 => .{ .i64 = std.mem.readInt(i64, bytes[0..8], .little) },
            .f32 => .{ .f32 = @bitCast(std.mem.readInt(u32, bytes[0..4], .little)) },
            .f64 => .{ .f64 = @bitCast(std.mem.readInt(u64, bytes[0..8], .little)) },
            .v128 => .{ .v128 = std.mem.readInt(u128, bytes[0..16], .little) },
            else => .{ .i32 = switch (self.size) {
                1 => bytes[0],
                2 => std.mem.readInt(u16, bytes[0..2], .little),
                else => std.mem.readInt(i32, bytes[0..4], .little),
            } },
        };
    }
};

noinline fn gcStructNew(env: *ExecEnv, type_idx: u32, is_default: bool) TrapError!void {
    const module = env.module_inst.module;
    if (type_idx >= module.types.len) return error.Unreachable;
    const ft = module.types[type_idx];
    const field_count = ft.field_types.len;
    if (field_count > 256) return error.StackOverflow;
    const obj_idx = try allocGcObjectEmpty(env.module_inst, type_idx, field_count);
    const object = getGcObject(env.module_inst, obj_idx).?;
    if (is_default) {
        for (ft.field_types, 0..) |fvt, i| object.fields[i] = defaultValue(fvt);
    } else if (!try popPlainFields(env, object.fields)) {
        // Pop fields in reverse (last field is TOS)
        var i = field_count;
        while (i > 0) {
            i -= 1;
            try setGcField(env, object, i, try env.popStack());
        }
    }
    try env.push(.{ .structref = obj_idx });
}

fn gcStructGet(env: *ExecEnv, type_idx: u32, field_idx: u32, sub_op: u32) TrapError!void {
    const ref = try env.pop();
    const obj_idx = switch (ref) {
        .structref, .anyref, .eqref, .nullref => |r| r orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const obj = getGcObject(env.module_inst, obj_idx) orelse return error.Unreachable;
    if (field_idx >= obj.fields.len) return error.Unreachable;
    const val = obj.fields[field_idx];

    // For packed types (i8/i16), struct.get_s/get_u apply sign/zero extension
    if (sub_op == 0x03 or sub_op == 0x04) {
        const module = env.module_inst.module;
        if (type_idx < module.types.len) {
            const ft = module.types[type_idx];
            if (field_idx < ft.field_muts.len) {
                const packed_type = ft.field_muts[field_idx] >> 4; // 1=i8, 2=i16
                const raw: u32 = @bitCast(val.i32);
                if (packed_type == 1) { // i8
                    if (sub_op == 0x03) { // struct.get_s
                        const byte: i8 = @bitCast(@as(u8, @truncate(raw)));
                        try env.pushI32(@as(i32, byte));
                    } else { // struct.get_u
                        try env.pushI32(@as(i32, @as(u8, @truncate(raw))));
                    }
                    return;
                } else if (packed_type == 2) { // i16
                    if (sub_op == 0x03) { // struct.get_s
                        const short: i16 = @bitCast(@as(u16, @truncate(raw)));
                        try env.pushI32(@as(i32, short));
                    } else { // struct.get_u
                        try env.pushI32(@as(i32, @as(u16, @truncate(raw))));
                    }
                    return;
                }
            }
        }
    }

    try pushGcField(env, obj, field_idx);
}

fn gcStructSet(env: *ExecEnv, type_idx: u32, field_idx: u32) TrapError!void {
    const stacked = try env.popStack();
    const val = stacked.value;
    const ref = try env.pop();
    const obj_idx = switch (ref) {
        .structref, .anyref, .eqref => |r| r orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const obj = getGcObject(env.module_inst, obj_idx) orelse return error.Unreachable;
    if (field_idx >= obj.fields.len) return error.Unreachable;
    // Truncate for packed fields
    const module = env.module_inst.module;
    if (type_idx < module.types.len) {
        const ft = module.types[type_idx];
        if (field_idx < ft.field_muts.len) {
            const packed_type = ft.field_muts[field_idx] >> 4;
            if (packed_type == 1) { // i8
                obj.fields[field_idx] = .{ .i32 = @as(i32, @as(u8, @truncate(@as(u32, @bitCast(val.i32))))) };
                return;
            } else if (packed_type == 2) { // i16
                obj.fields[field_idx] = .{ .i32 = @as(i32, @as(u16, @truncate(@as(u32, @bitCast(val.i32))))) };
                return;
            }
        }
    }
    try setGcField(env, obj, field_idx, stacked);
}

noinline fn gcArrayNew(env: *ExecEnv, type_idx: u32) TrapError!void {
    const len = @as(u32, @bitCast(try env.popI32()));
    const init = try env.popStack();
    const obj_idx = try allocGcObjectEmpty(env.module_inst, type_idx, len);
    const object = getGcObject(env.module_inst, obj_idx).?;
    @memset(object.fields, init.value);
    if (init.function_owner) |owner| {
        object.function_owners = env.module_inst.allocator.alloc(
            ?*types.ModuleInstance,
            len,
        ) catch return error.StackOverflow;
        @memset(object.function_owners, owner);
    }
    try env.push(.{ .arrayref = obj_idx });
}

noinline fn gcArrayNewDefault(env: *ExecEnv, type_idx: u32) TrapError!void {
    const len = @as(u32, @bitCast(try env.popI32()));
    const module = env.module_inst.module;
    const elem_type = if (type_idx < module.types.len and module.types[type_idx].field_types.len > 0) module.types[type_idx].field_types[0] else types.ValType.i32;
    const def = defaultValue(elem_type);
    const obj_idx = try allocGcObjectEmpty(env.module_inst, type_idx, len);
    @memset(getGcObject(env.module_inst, obj_idx).?.fields, def);
    try env.push(.{ .arrayref = obj_idx });
}

noinline fn gcArrayNewFixed(env: *ExecEnv, type_idx: u32, count: u32) TrapError!void {
    const obj_idx = try allocGcObjectEmpty(env.module_inst, type_idx, count);
    const object = getGcObject(env.module_inst, obj_idx).?;
    var i: u32 = if (try popPlainFields(env, object.fields)) 0 else count;
    while (i > 0) {
        i -= 1;
        try setGcField(env, object, i, try env.popStack());
    }
    try env.push(.{ .arrayref = obj_idx });
}

fn gcArrayNewData(env: *ExecEnv, type_idx: u32, data_idx: u32) TrapError!void {
    const len = @as(u32, @bitCast(try env.popI32()));
    const offset = @as(u32, @bitCast(try env.popI32()));
    const element: DataElement = .of(&env.module_inst.module.types[type_idx]);
    const bytes = try dataElements(env.module_inst, data_idx, offset, len, element.size);
    var fields_buf: [max_array_elements]types.Value = undefined;
    if (len > fields_buf.len) return error.StackOverflow;
    for (fields_buf[0..len], 0..) |*field, i| field.* = element.read(bytes[i * element.size ..]);
    const obj_idx = try allocGcObject(env.module_inst, type_idx, fields_buf[0..len]);
    try env.push(.{ .arrayref = obj_idx });
}

/// The bytes of `len` elements in a data segment, which is empty after data.drop.
fn dataElements(inst: *types.ModuleInstance, data_idx: u32, offset: u32, len: u32, size: u32) TrapError![]const u8 {
    if (data_idx >= inst.module.data_segments.len) return error.Unreachable;
    const data: []const u8 = if (inst.isDataSegmentDropped(data_idx)) &.{} else inst.module.data_segments[data_idx].data;
    const byte_len = @as(u64, len) * size;
    if (@as(u64, offset) + byte_len > data.len) return error.OutOfBoundsMemoryAccess;
    return data[offset..][0..@intCast(byte_len)];
}

/// The values of an element segment, none after elem.drop.
fn elementValues(inst: *const types.ModuleInstance, elem_idx: u32) TrapError![]const types.Value {
    if (elem_idx >= inst.module.elements.len) return error.OutOfBoundsTableAccess;
    return if (elem_idx < inst.cached_elem_values.len) inst.cached_elem_values[elem_idx] orelse &.{} else &.{};
}

fn gcArrayNewElem(env: *ExecEnv, type_idx: u32, elem_seg_idx: u32) TrapError!void {
    const len = @as(u32, @bitCast(try env.popI32()));
    const offset = @as(u32, @bitCast(try env.popI32()));
    const values = try elementValues(env.module_inst, elem_seg_idx);
    if (@as(u64, offset) + len > values.len) return error.OutOfBoundsTableAccess;
    try env.push(.{ .arrayref = try allocGcObject(env.module_inst, type_idx, values[offset..][0..len]) });
}

fn gcArrayGet(env: *ExecEnv, type_idx: u32, sub_op: u32) TrapError!void {
    const idx = @as(u32, @bitCast(try env.popI32()));
    const ref = try env.pop();
    const obj_idx = switch (ref) {
        .arrayref, .anyref, .eqref, .structref => |r| r orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const obj = getGcObject(env.module_inst, obj_idx) orelse return error.Unreachable;
    if (idx >= obj.fields.len) return error.OutOfBoundsMemoryAccess;
    const val = obj.fields[idx];
    if ((sub_op == 0x0C or sub_op == 0x0D) and val == .i32) {
        // array.get_s or array.get_u — check packed type from array type definition
        const module = env.module_inst.module;
        var packed_type: u8 = 1; // default i8
        if (type_idx < module.types.len) {
            const ft = module.types[type_idx];
            if (ft.field_muts.len > 0) {
                packed_type = ft.field_muts[0] >> 4;
            }
        }
        const raw: u32 = @bitCast(val.i32);
        if (packed_type == 2) { // i16
            if (sub_op == 0x0C) { // array.get_s
                const short: i16 = @bitCast(@as(u16, @truncate(raw)));
                try env.pushI32(@as(i32, short));
            } else { // array.get_u
                try env.pushI32(@as(i32, @as(u16, @truncate(raw))));
            }
        } else { // i8 (default)
            if (sub_op == 0x0C) { // array.get_s
                const byte: i8 = @bitCast(@as(u8, @truncate(raw)));
                try env.pushI32(@as(i32, byte));
            } else { // array.get_u
                try env.pushI32(@as(i32, @as(u8, @truncate(raw))));
            }
        }
        return;
    }
    try pushGcField(env, obj, idx);
}

fn gcArraySet(env: *ExecEnv, type_idx: u32) TrapError!void {
    _ = type_idx;
    const stacked = try env.popStack();
    const idx = @as(u32, @bitCast(try env.popI32()));
    const ref = try env.pop();
    const obj_idx = switch (ref) {
        .arrayref, .anyref, .eqref => |r| r orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const obj = getGcObject(env.module_inst, obj_idx) orelse return error.Unreachable;
    if (idx >= obj.fields.len) return error.OutOfBoundsMemoryAccess;
    try setGcField(env, obj, idx, stacked);
}

fn gcArrayFill(env: *ExecEnv) TrapError!void {
    const len = @as(u32, @bitCast(try env.popI32()));
    const stacked = try env.popStack();
    const offset = @as(u32, @bitCast(try env.popI32()));
    const ref = try env.pop();
    const obj_idx = switch (ref) {
        .arrayref, .anyref, .eqref => |r| r orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const obj = getGcObject(env.module_inst, obj_idx) orelse return error.Unreachable;
    if (@as(u64, offset) + len > obj.fields.len) return error.OutOfBoundsMemoryAccess;
    for (0..len) |i| try setGcField(env, obj, offset + i, stacked);
}

fn gcArrayCopy(env: *ExecEnv) TrapError!void {
    const len = @as(u32, @bitCast(try env.popI32()));
    const src_off = @as(u32, @bitCast(try env.popI32()));
    const src_ref = try env.pop();
    const dst_off = @as(u32, @bitCast(try env.popI32()));
    const dst_ref = try env.pop();
    const src_idx = switch (src_ref) {
        .arrayref, .anyref, .eqref => |r| r orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const dst_idx = switch (dst_ref) {
        .arrayref, .anyref, .eqref => |r| r orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const src_obj = getGcObject(env.module_inst, src_idx) orelse return error.Unreachable;
    const dst_obj = getGcObject(env.module_inst, dst_idx) orelse return error.Unreachable;
    if (@as(u64, src_off) + len > src_obj.fields.len or @as(u64, dst_off) + len > dst_obj.fields.len) return error.OutOfBoundsMemoryAccess;
    // Use memmove semantics for overlapping copies
    if (dst_off <= src_off) {
        for (0..len) |i| try setGcField(env, dst_obj, dst_off + i, .{
            .value = src_obj.fields[src_off + i],
            .function_owner = storedFunctionOwner(src_obj, src_off + i, src_obj.fields[src_off + i], env.module_inst),
        });
    } else {
        var i = len;
        while (i > 0) {
            i -= 1;
            try setGcField(env, dst_obj, dst_off + i, .{
                .value = src_obj.fields[src_off + i],
                .function_owner = storedFunctionOwner(src_obj, src_off + i, src_obj.fields[src_off + i], env.module_inst),
            });
        }
    }
}

fn handleBrOnCast(env: *ExecEnv, sub_op: u32, code: []const u8, ip: *usize, labels: []Label, label_sp: *u32) TrapError!void {
    const castflags = readU32(code, ip); // bit 0 = source nullable, bit 1 = target nullable
    const depth = readU32(code, ip);
    _ = readHeapType(code, ip);
    const target = readHeapType(code, ip);
    const ref = try env.peek();
    const is_null = switch (ref) {
        .funcref, .nonfuncref, .i31ref, .anyref, .eqref, .structref, .arrayref, .nullref => |r| r == null,
        .externref, .nonexternref => |r| r == null,
        .exnref => |r| r == null,
        else => true,
    };
    const target_nullable = (castflags & 0x02) != 0;
    const matches = if (is_null) target_nullable else refTestMatch(ref, target, env.module_inst) != 0;
    const should_branch = if (sub_op == 0x18) matches else !matches;
    if (should_branch) {
        if (depth >= label_sp.*) return error.StackUnderflow;
        const label = labels[label_sp.* - 1 - depth];
        try unwindBranchStack(env, label);
        label_sp.* -= depth + 1;
        if (label.kind == .loop) {
            labels[label_sp.*] = label;
            label_sp.* += 1;
        }
        ip.* = label.target_ip;
    }
}

fn gcArrayInitData(env: *ExecEnv, type_idx: u32, data_idx: u32) TrapError!void {
    const len = @as(u32, @bitCast(try env.popI32()));
    const src_off = @as(u32, @bitCast(try env.popI32()));
    const dst_off = @as(u32, @bitCast(try env.popI32()));
    const ref = try env.pop();
    const obj_idx = switch (ref) {
        .arrayref, .anyref, .eqref => |r| r orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const obj = getGcObject(env.module_inst, obj_idx) orelse return error.Unreachable;
    if (@as(u64, dst_off) + len > obj.fields.len) return error.OutOfBoundsMemoryAccess;
    const element: DataElement = .of(&env.module_inst.module.types[type_idx]);
    const bytes = try dataElements(env.module_inst, data_idx, src_off, len, element.size);
    for (obj.fields[dst_off..][0..len], 0..) |*field, i| field.* = element.read(bytes[i * element.size ..]);
}

fn gcArrayInitElem(env: *ExecEnv, elem_seg_idx: u32) TrapError!void {
    const len = @as(u32, @bitCast(try env.popI32()));
    const src_off = @as(u32, @bitCast(try env.popI32()));
    const dst_off = @as(u32, @bitCast(try env.popI32()));
    const ref = try env.pop();
    const obj_idx = switch (ref) {
        .arrayref, .anyref, .eqref => |r| r orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const obj = getGcObject(env.module_inst, obj_idx) orelse return error.Unreachable;
    const values = try elementValues(env.module_inst, elem_seg_idx);
    if (@as(u64, src_off) + len > values.len) return error.OutOfBoundsTableAccess;
    if (@as(u64, dst_off) + len > obj.fields.len) return error.OutOfBoundsTableAccess;
    @memcpy(obj.fields[dst_off..][0..len], values[src_off..][0..len]);
}

// ── Public API ───────────────────────────────────────────────────────────

/// Prepare a tail call: move new args to the current frame's stack base
/// and pop the frame, leaving the stack ready for the next function.
/// Returns the target func_idx for the caller to loop on.
fn prepareTailCall(env: *ExecEnv, func_idx: u32) TrapError!void {
    @setRuntimeSafety(true);
    const module = env.module_inst.module;
    const func_type = module.getFuncType(func_idx) orelse return error.UnknownFunction;
    const new_param_count: u32 = @intCast(func_type.params.len);

    const old_frame = env.currentFrame() orelse return error.CallStackUnderflow;
    const old_stack_base = old_frame.stack_base;

    // Bounds check before stack manipulation (use u64 to avoid u32 overflow)
    if (env.sp < new_param_count) return error.StackUnderflow;
    if (@as(u64, old_stack_base) + @as(u64, new_param_count) > env.operand_stack.len) return error.StackOverflow;

    // Move the new function's params from the top of the stack down
    // to the current frame's stack_base, then reset sp.
    const src_start = env.sp - new_param_count;
    for (0..new_param_count) |i| {
        try env.copyStackValue(
            old_stack_base + @as(u32, @intCast(i)),
            src_start + @as(u32, @intCast(i)),
        );
    }
    env.sp = old_stack_base + new_param_count;

    _ = try env.popFrame();
}

/// Execute a function by index within the module instance.
pub fn executeFunction(env: *ExecEnv, func_idx: u32) TrapError!void {
    return executeFunctionWithOptions(env, func_idx, .{});
}

/// Execute a function with caller-supplied limits.
pub fn executeFunctionWithOptions(env: *ExecEnv, func_idx: u32, options: ExecuteOptions) TrapError!void {
    var context_scope = env.thread_context.enter();
    defer context_scope.deinit();
    const prev_cancel = env.cancel_flag;
    env.cancel_flag = options.cancel_flag;
    defer env.cancel_flag = prev_cancel;
    if (options.cancel_flag) |flag| {
        if (flag.load(.acquire) != 0) return error.ThreadCancelled;
    }
    var fuel = FuelBudget{ .remaining = options.fuel, .cancel_flag = options.cancel_flag };
    defer if (options.remaining_fuel_out) |out| {
        if (fuel.remaining) |remaining| out.* = remaining;
    };
    return executeFunctionWithFuel(env, func_idx, &fuel) catch |err| {
        env.thread_context.markTrap();
        return err;
    };
}

/// Record diagnostic info for a host-fn dispatch trap. First-write-wins on
/// `err_name` / `stage` so a deeper canon-lower trampoline that already
/// captured the originating `WasiCliAdapter` error keeps it; we only fill
/// the `core_func_idx` / import-name slots if the inner site left them
/// unset. See `HostTrapInfo`.
fn recordHostTrap(env: *ExecEnv, core_func_idx: u32, err: anyerror) void {
    const module = env.module_inst.module;
    const import = lookupCoreFuncImport(module, core_func_idx);
    if (env.host_trap) |*ht| {
        if (ht.core_func_idx == std.math.maxInt(u32)) ht.core_func_idx = core_func_idx;
        if (import) |imp| {
            if (ht.import_module_name.len == 0) ht.import_module_name = imp.module_name;
            if (ht.import_field_name.len == 0) ht.import_field_name = imp.field_name;
        }
        return;
    }
    env.host_trap = .{
        .core_func_idx = core_func_idx,
        .err_name = @errorName(err),
        .stage = .host_dispatch,
        .import_module_name = if (import) |imp| imp.module_name else "",
        .import_field_name = if (import) |imp| imp.field_name else "",
    };
}

/// Walk a core module's imports and return the `ImportDesc` whose
/// function-import index equals `core_func_idx`. Returns null if
/// `core_func_idx` does not name an imported function in `module`.
fn lookupCoreFuncImport(
    module: *const types.WasmModule,
    core_func_idx: u32,
) ?types.ImportDesc {
    var import_func_idx: u32 = 0;
    for (module.imports) |imp| {
        if (imp.kind == .function) {
            if (import_func_idx == core_func_idx) return imp;
            import_func_idx += 1;
        }
    }
    return null;
}

/// A `spectest` function, which the interpreter runs as a no-op.
pub fn isSpectestPrint(import: types.ImportDesc, func_type: types.FuncType) bool {
    if (!host_signatures.isSpectestModule(import.module_name)) return false;
    host_signatures.check(import.module_name, import.field_name, func_type) catch return false;
    return true;
}

fn executeFunctionWithFuel(env: *ExecEnv, func_idx: u32, fuel: *FuelBudget) TrapError!void {
    const entry_module_inst = env.module_inst;
    var restore_module_inst: ?*types.ModuleInstance = null;
    var current_func_idx = func_idx;

    while (true) {
        const module = env.module_inst.module;
        if (current_func_idx < module.import_function_count) {
            // Prefer context-carrying host entries when present.
            if (current_func_idx < env.module_inst.host_func_entries.len) {
                if (env.module_inst.host_func_entries[current_func_idx]) |entry| {
                    entry.func(@ptrCast(env), entry.ctx) catch |err| {
                        recordHostTrap(env, current_func_idx, err);
                        return error.Unreachable;
                    };
                    return;
                }
            }
            // Fall back to legacy context-less host functions.
            if (current_func_idx < env.module_inst.host_functions.len) {
                if (env.module_inst.host_functions[current_func_idx]) |host_fn| {
                    host_fn(@ptrCast(env)) catch |err| {
                        recordHostTrap(env, current_func_idx, err);
                        return error.Unreachable;
                    };
                    return;
                }
            }
            // Dispatch to the imported module's actual function
            if (current_func_idx < env.module_inst.import_functions.len) {
                if (env.module_inst.import_functions[current_func_idx]) |imported| {
                    const saved_module_inst = env.module_inst;
                    env.module_inst = imported.module_inst;
                    defer env.module_inst = saved_module_inst;
                    try executeFunctionWithFuel(env, imported.func_idx, fuel);
                    return;
                }
            }
            // The spec suite only expects that calls of its functions return.
            const import = lookupCoreFuncImport(module, current_func_idx) orelse return error.UnknownFunction;
            const func_type = module.getFuncType(current_func_idx) orelse return error.UnknownFunction;
            if (!isSpectestPrint(import, func_type)) {
                recordHostTrap(env, current_func_idx, error.UnresolvedImport);
                return error.Unreachable;
            }
            for (func_type.params) |_| _ = try env.pop();
            return;
        }
        const local_idx = std.math.sub(u32, current_func_idx, module.import_function_count) catch return error.UnknownFunction;

        if (local_idx >= module.functions.len) return error.UnknownFunction;
        const func = &module.functions[local_idx];
        if (func.type_idx >= module.types.len) return error.UnknownFunction;
        const func_type = module.types[func.type_idx];
        const param_count: u32 = @intCast(func_type.params.len);

        var total_locals: u32 = param_count;
        for (func.locals) |local| total_locals += local.count;

        if (env.sp < param_count) return error.StackUnderflow;
        const stack_base = env.sp - param_count;
        try env.pushFrame(.{
            .func_idx = current_func_idx,
            .ip = 0,
            .stack_base = stack_base,
            .local_count = total_locals,
            .return_arity = @intCast(func_type.results.len),
            .prev_sp = env.sp,
        });

        // Initialize non-param locals to zero with correct types.
        for (func.locals) |local| {
            var j: u32 = 0;
            while (j < local.count) : (j += 1) {
                try env.push(switch (local.val_type) {
                    .i32 => .{ .i32 = 0 },
                    .i64 => .{ .i64 = 0 },
                    .f32 => .{ .f32 = 0.0 },
                    .f64 => .{ .f64 = 0.0 },
                    .funcref => .{ .funcref = null },
                    .externref => .{ .externref = null },
                    .exnref => .{ .exnref = null },
                    .nonfuncref => .{ .nonfuncref = null },
                    .nonexternref => .{ .nonexternref = null },
                    .anyref => .{ .anyref = null },
                    .eqref => .{ .eqref = null },
                    .i31ref => .{ .i31ref = null },
                    .structref => .{ .structref = null },
                    .arrayref => .{ .arrayref = null },
                    .nullref => .{ .nullref = null },
                    .v128 => .{ .v128 = 0 },
                });
            }
        }

        var tail_call_target: u32 = 0;
        const result = dispatchLoopWithFuel(env, func.code, &tail_call_target, fuel) catch |err| {
            if (err == error.UncaughtException) {
                // Pop the callee's frame and restore the caller's stack
                const frame = env.popFrame() catch return err;
                env.sp = frame.stack_base;
            }
            if (restore_module_inst) |saved| env.module_inst = saved;
            return err;
        };

        switch (result) {
            .normal => {
                // Normal return: pop the frame and move the results down over it.
                const return_count: u32 = @intCast(func_type.results.len);
                const frame = try env.popFrame();
                if (env.sp < frame.stack_base + return_count) return error.StackUnderflow;
                try env.copyStackRange(frame.stack_base, env.sp - return_count, return_count);
                env.sp = frame.stack_base + return_count;
                if (restore_module_inst) |saved| env.module_inst = saved;
                return;
            },
            .tail_call => {
                // prepareTailCall already moved args and popped the frame.
                if (restore_module_inst == null and env.module_inst != entry_module_inst)
                    restore_module_inst = entry_module_inst;
                current_func_idx = tail_call_target;
                continue;
            },
        }
    }
}

// ── Block-target helpers ─────────────────────────────────────────────────

/// Result of a successful catch handler search.
const CatchResult = struct {
    stack_height: u32,
    label_sp: u32,
    ip: usize,
    is_ref: bool, // true for catch_ref / catch_all_ref
};

/// Search the label stack for a try_table with a matching catch handler.
fn searchCatchHandler(
    env: *ExecEnv,
    labels_slice: []const Label,
    code: []const u8,
    thrown_tag: *types.TagInstance,
    tags: []const *types.TagInstance,
) ?CatchResult {
    _ = env;
    var search_idx: u32 = @intCast(labels_slice.len);
    while (search_idx > 0) {
        search_idx -= 1;
        const lbl = labels_slice[search_idx];
        if (lbl.kind != .try_table) continue;
        var scan_ip: usize = lbl.catch_ip;
        const n_clauses = readU32Static(code, &scan_ip);
        var cj: u32 = 0;
        while (cj < n_clauses) : (cj += 1) {
            const ck = readU32Static(code, &scan_ip);
            var clause_tag_idx: ?u32 = null;
            if (ck == 0 or ck == 1) clause_tag_idx = readU32Static(code, &scan_ip);
            const label_depth = readU32Static(code, &scan_ip);
            const matched = switch (ck) {
                0, 1 => blk: { // catch / catch_ref
                    if (clause_tag_idx) |cti| {
                        if (cti < tags.len)
                            break :blk tags[cti] == thrown_tag;
                    }
                    break :blk false;
                },
                2, 3 => true, // catch_all / catch_all_ref
                else => false,
            };
            if (matched) {
                // Label 0 is that of the block around the try_table.
                const target_label_idx = search_idx - 1 - label_depth;
                const target_label = labels_slice[target_label_idx];
                const result_label_sp = if (target_label.kind == .loop) target_label_idx + 1 else target_label_idx;
                return CatchResult{
                    .stack_height = target_label.stack_height,
                    .label_sp = result_label_sp,
                    .ip = target_label.target_ip,
                    .is_ref = (ck == 1 or ck == 3),
                };
            }
        }
    }
    return null;
}

/// Handle an uncaught exception from a callee. Searches the current function's
/// label stack for a matching try_table handler using the pending exception in env.
/// Returns true if a handler was found and control flow was redirected.
fn handleUncaughtException(
    env: *ExecEnv,
    labels_slice: []const Label,
    code: []const u8,
    label_sp: *u32,
    ip_out: *usize,
) TrapError!bool {
    const thrown_tag = env.pending_exception_tag orelse return false;
    const param_count = env.pending_exception_param_count;
    const tags = env.module_inst.tags;

    const catch_result = searchCatchHandler(env, labels_slice, code, thrown_tag, tags);
    if (catch_result) |cr| {
        env.sp = cr.stack_height;
        // Push exception params onto the stack
        var pi: u32 = 0;
        while (pi < param_count) : (pi += 1) {
            try env.pushPendingExceptionParam(pi);
        }
        // For catch_ref / catch_all_ref, also push exnref
        if (cr.is_ref) {
            const ref_idx = env.exception_ref_count;
            if (ref_idx < env.exception_refs.len) {
                env.exception_refs[ref_idx] = .{
                    .tag = thrown_tag,
                    .param_count = param_count,
                };
                var qi: u32 = 0;
                while (qi < param_count) : (qi += 1) {
                    env.exception_refs[ref_idx].params[qi] = env.pending_exception_params[qi];
                    env.exception_refs[ref_idx].function_owners[qi] =
                        env.pending_exception_function_owners[qi];
                }
                env.exception_ref_count = ref_idx + 1;
            }
            try env.push(.{ .exnref = ref_idx });
        }
        label_sp.* = cr.label_sp;
        ip_out.* = cr.ip;
        env.pending_exception_tag = null;
        return true;
    }
    return false;
}

/// Read a u32 from `code` at `pos` (static helper for pre-scan).
fn readU32Static(code: []const u8, pos: *usize) u32 {
    return leb128.readUnsignedLossy(u32, code, pos);
}

/// Parse a block type from bytecode, advancing ip past it.
/// Returns result arity and param arity (for multi-value type indices).
const BlockTypeInfo = struct { result_arity: u32, param_arity: u32 };
const BlockTypeDecode = struct { info: BlockTypeInfo, next_ip: usize };

fn readBlockTypeInfoSlow(code: []const u8, start_ip: usize, module_types: []const types.FuncType) BlockTypeDecode {
    @branchHint(.cold);
    var ip = start_ip;
    const first = code[ip];
    // Typed reference block types: 0x63 (ref null) / 0x64 (ref) + heap type
    if (first == 0x63 or first == 0x64) {
        ip += 1; // consume ref prefix
        if (ip < code.len) {
            const ht = code[ip];
            if (ht == 0x70 or ht == 0x6F or ht == 0x73 or ht == 0x72) {
                ip += 1; // abstract heap type (1 byte)
            } else {
                // Concrete type index (LEB128)
                while (ip < code.len) {
                    const b = code[ip];
                    ip += 1;
                    if (b & 0x80 == 0) break;
                }
            }
        }
        return .{ .info = .{ .result_arity = 1, .param_arity = 0 }, .next_ip = ip };
    }
    // Type index (unsigned LEB128)
    const type_idx = readU32(code, &ip);
    if (type_idx < module_types.len) {
        const ft = module_types[type_idx];
        return .{
            .info = .{
                .result_arity = @intCast(ft.results.len),
                .param_arity = @intCast(ft.params.len),
            },
            .next_ip = ip,
        };
    }
    return .{ .info = .{ .result_arity = 0, .param_arity = 0 }, .next_ip = ip };
}

inline fn readBlockTypeInfo(code: []const u8, ip: *usize, module_types: []const types.FuncType) BlockTypeInfo {
    const p = ip.*;
    const first = code[p];
    // Inline types: bytes 0x40-0x7F (except 0x63/0x64) are single-byte negative s33 values.
    if (first >= 0x40 and first & 0x80 == 0 and first != 0x63 and first != 0x64) {
        ip.* = p + 1;
        return .{
            .result_arity = if (first == 0x40) @as(u32, 0) else @as(u32, 1),
            .param_arity = 0,
        };
    }
    const decoded = readBlockTypeInfoSlow(code, p, module_types);
    ip.* = decoded.next_ip;
    return decoded.info;
}

// ── Label for structured control flow ────────────────────────────────────

const Label = @import("../common/exec_env.zig").Label;

/// Maximum number of `block`/`loop`/`if`/`try` labels active in a
/// single function call. See `exec_env.max_labels_per_frame`.
const MAX_LABELS = @import("../common/exec_env.zig").max_labels_per_frame;

/// Overflow-safe check that `[offset, offset + len)` lies within `limit`.
///
/// memory64 hands wasm full 64-bit addresses, and `memarg` offsets are
/// folded in with saturating addition (`+|`), so the obvious
/// `offset + len > limit` can itself wrap past the end and wrongly report
/// "in bounds". The dispatch loop runs under `@setRuntimeSafety(false)`,
/// so such a wrap is silent rather than a panic, and the caller then
/// slices with the wrapped value — an out-of-bounds read/write.
inline fn memInBounds(offset: u64, len: u64, limit: usize) bool {
    return len <= limit and offset <= @as(u64, limit) - len;
}

// ── Helpers ──────────────────────────────────────────────────────────────

/// Checks that a function of `source` has the type with index `type_idx` in
/// `module`, or one declared below it.
fn checkCallee(source: *const types.WasmModule, func_idx: u32, module: *const types.WasmModule, type_idx: u32) TrapError!void {
    const actual = source.getRawFuncTypeIdx(func_idx) orelse return error.UnknownFunction;
    const matches = if (source == module)
        typeIsSubtype(actual, type_idx, module)
    else
        type_digest.functionMatches(source, actual, module, type_idx);
    if (!matches) return error.IndirectCallTypeMismatch;
}

// ── Dispatch loop ────────────────────────────────────────────────────────

fn dispatchLoop(env: *ExecEnv, code: []const u8, tail_call_target: *u32) TrapError!DispatchResult {
    var fuel = FuelBudget{ .remaining = default_fuel };
    return dispatchLoopWithFuel(env, code, tail_call_target, &fuel);
}

fn dispatchLoopWithFuel(env: *ExecEnv, code: []const u8, tail_call_target: *u32, fuel: *FuelBudget) TrapError!DispatchResult {
    // The wasm validator at load time bounds-checks every code offset
    // and validates the operand stack height for every opcode, so the
    // Zig-level safety checks inside the hot dispatch loop (operand
    // stack indexing, label-stack indexing, `code[ip]` bounds, enum
    // discriminant validation) duplicate work the spec already
    // guarantees. Disabling them here is worth ~3-4× on
    // interpreter-bound workloads in ReleaseSafe — the wasi-p3
    // http-fields fixture (≥10k host calls, 1024-codepoint sweep)
    // drops from ~4.2 s to ~1.2 s, which is what lets it fit inside
    // the upstream wasi-testsuite 5-second per-`wait` timeout (#552).
    // Trap-shaped errors that the loop *does* check explicitly (stack
    // overflow, fuel exhaustion, OOM at host imports, host-trap
    // recording) still flow through `TrapError`.
    @setRuntimeSafety(false);
    @setEvalBranchQuota(10000);
    var ip: usize = 0;

    // Labels live in the shared stack owned by ExecEnv, not in a native
    // local. A `[MAX_LABELS]Label` local costs ~32 KB of native stack per
    // nested wasm call, which overflowed the real stack at ~250 frames —
    // long before `max_call_depth` (1024) could trap — turning
    // `assert_exhaustion` cases into SIGSEGV instead of a trap.
    const label_base = env.label_top;
    if (label_base >= env.label_stack.len) return error.CallStackOverflow;
    const labels = env.label_stack[label_base..];
    const label_cap: u32 = @intCast(@min(labels.len, MAX_LABELS));
    var label_sp: u32 = 0;
    defer env.label_top = label_base;

    // Push implicit function-body label so br/br_if/br_table can target the function.
    const current_frame = env.currentFrame();
    const has_frame = current_frame != null;
    const frame_stack_base: u32 = if (current_frame) |frame| frame.stack_base else 0;
    const frame_local_count: u32 = if (current_frame) |frame| frame.local_count else 0;
    const return_arity: u32 = if (current_frame) |frame| frame.return_arity else 0;
    var mem0: ?*types.MemoryInstance = null;
    var mem0_is_64: bool = false;
    labels[0] = .{
        .kind = .block,
        .target_ip = code.len,
        .stack_height = env.sp,
        .arity = return_arity,
    };
    label_sp = 1;

    while (ip < code.len) {
        try fuel.consume();
        // Check for cooperative timeout/cancellation or cross-thread trap (every 4096 ops)
        if (fuel.ticks % 4096 == 0) {
            if (fuel.cancel_flag) |flag| {
                if (flag.load(.acquire) != 0) return error.ThreadCancelled;
            }
            if (env.threadManager()) |tm| {
                if (tm.isTaskCancelledForContext(&env.thread_context))
                    return error.ThreadCancelled;
                if (tm.isProcessTerminating()) return error.Unreachable;
            }
        }
        const byte = code[ip];
        ip += 1;
        const op: Opcode = @fromBackingInt(@intCast(byte));

        switch (op) {
            // ── Control ──
            .@"unreachable" => return error.Unreachable,
            .nop => {},

            .block => {
                const module_types = env.module_inst.module.types;
                const bt_info = readBlockTypeInfo(code, &ip, module_types);
                const end_ip = immediates.blockExtent(code, ip).end;
                if (label_sp >= label_cap) return error.StackOverflow;
                labels[label_sp] = .{
                    .kind = .block,
                    .target_ip = end_ip,
                    .stack_height = env.sp - bt_info.param_arity,
                    .arity = bt_info.result_arity,
                };
                label_sp += 1;
            },

            .loop => {
                const module_types = env.module_inst.module.types;
                const bt_info = readBlockTypeInfo(code, &ip, module_types);
                if (label_sp >= label_cap) return error.StackOverflow;
                labels[label_sp] = .{
                    .kind = .loop,
                    .target_ip = ip, // right after the block-type byte(s)
                    .stack_height = env.sp - bt_info.param_arity,
                    .arity = bt_info.param_arity, // br to loop carries params
                };
                label_sp += 1;
            },

            .@"if" => {
                const module_types = env.module_inst.module.types;
                const bt_info = readBlockTypeInfo(code, &ip, module_types);
                const cond = try env.popI32();
                const extent = immediates.blockExtent(code, ip);
                const end_ip = extent.end;
                if (cond != 0) {
                    // true branch: push label and execute body
                    if (label_sp >= label_cap) return error.StackOverflow;
                    labels[label_sp] = .{
                        .kind = .@"if",
                        .target_ip = end_ip,
                        .stack_height = env.sp - bt_info.param_arity,
                        .arity = bt_info.result_arity,
                    };
                    label_sp += 1;
                } else {
                    // false branch: skip to else or end
                    if (extent.else_body) |else_ip| {
                        if (label_sp >= label_cap) return error.StackOverflow;
                        labels[label_sp] = .{
                            .kind = .@"if",
                            .target_ip = end_ip,
                            .stack_height = env.sp - bt_info.param_arity,
                            .arity = bt_info.result_arity,
                        };
                        label_sp += 1;
                        ip = else_ip;
                    } else {
                        // no else clause — skip to end
                        ip = end_ip;
                    }
                }
            },

            .try_table => {
                const module_types = env.module_inst.module.types;
                const bt_info = readBlockTypeInfo(code, &ip, module_types);
                // Record position of catch clause list for later matching
                const catch_ip_start: u32 = @intCast(ip);
                const clause_count = readU32(code, &ip);
                // Skip past the catch clauses
                var ci: u32 = 0;
                while (ci < clause_count) : (ci += 1) {
                    const ck = readU32(code, &ip);
                    if (ck == 0 or ck == 1) _ = readU32(code, &ip); // tag index
                    _ = readU32(code, &ip); // label index
                }
                const end_ip = immediates.blockExtent(code, ip).end;
                if (label_sp >= label_cap) return error.StackOverflow;
                labels[label_sp] = .{
                    .kind = .try_table,
                    .target_ip = end_ip,
                    .stack_height = env.sp - bt_info.param_arity,
                    .arity = bt_info.result_arity,
                    .catch_ip = catch_ip_start,
                    .catch_count = @intCast(clause_count),
                };
                label_sp += 1;
            },

            .throw => {
                const tag_idx = readU32(code, &ip);
                const catch_state = try executeThrow(env, code, labels[0..label_sp], tag_idx);
                label_sp = catch_state.label_sp;
                ip = catch_state.ip;
            },

            .throw_ref => {
                const catch_state = try executeThrowRef(env, code, labels[0..label_sp]);
                label_sp = catch_state.label_sp;
                ip = catch_state.ip;
            },

            .@"try", .@"catch", .rethrow, .delegate, .catch_all => {
                // Legacy exception opcodes — skip immediates but don't execute
                return error.Unreachable;
            },

            .@"else" => {
                // Reached else from the true branch — skip to after end
                if (label_sp <= 1) return error.StackUnderflow;
                const label = labels[label_sp - 1];
                // Pop the label (since we jump past the end opcode, it won't pop it)
                label_sp -= 1;
                ip = label.target_ip;
            },

            .end => {
                if (label_sp <= 1) return .normal; // function-level end
                label_sp -= 1;
            },

            .@"return" => return .normal,

            .br => {
                const depth = readU32(code, &ip);
                if (depth >= label_sp) return error.StackUnderflow;
                const label = labels[label_sp - 1 - depth];
                try unwindBranchStack(env, label);
                // Pop labels up to and including the target
                label_sp -= depth + 1;
                if (label.kind == .loop) {
                    // Re-push the loop label and jump to loop header
                    labels[label_sp] = label;
                    label_sp += 1;
                }
                ip = label.target_ip;
            },

            .br_if => {
                const depth = readU32(code, &ip);
                const cond = try env.popI32();
                if (cond != 0) {
                    if (depth >= label_sp) return error.StackUnderflow;
                    const label = labels[label_sp - 1 - depth];
                    try unwindBranchStack(env, label);
                    label_sp -= depth + 1;
                    if (label.kind == .loop) {
                        labels[label_sp] = label;
                        label_sp += 1;
                    }
                    ip = label.target_ip;
                }
            },

            .br_table => {
                const count = readU32(code, &ip);
                const save_ip = ip;
                const idx: u32 = @bitCast(try env.popI32());
                // Read all labels (count + 1 for default)
                var target_depth: u32 = 0;
                ip = save_ip;
                if (idx < count) {
                    // Skip to the idx-th label
                    var skip: u32 = 0;
                    while (skip < idx) : (skip += 1) _ = readU32(code, &ip);
                    target_depth = readU32(code, &ip);
                    // Skip remaining labels + default
                    var remain: u32 = idx + 1;
                    while (remain <= count) : (remain += 1) _ = readU32(code, &ip);
                } else {
                    // Use default label (last one)
                    var skip: u32 = 0;
                    while (skip <= count) : (skip += 1) {
                        target_depth = readU32(code, &ip);
                    }
                }
                // Now branch to target_depth
                if (target_depth >= label_sp) return error.StackUnderflow;
                const label = labels[label_sp - 1 - target_depth];
                try unwindBranchStack(env, label);
                label_sp -= target_depth + 1;
                if (label.kind == .loop) {
                    labels[label_sp] = label;
                    label_sp += 1;
                }
                ip = label.target_ip;
            },

            .call => {
                const func_idx = readU32(code, &ip);
                const frame = env.currentFrameMut() orelse return error.CallStackUnderflow;
                frame.ip = @intCast(ip);
                env.label_top = label_base + label_sp;
                executeFunctionWithFuel(env, func_idx, fuel) catch |err| {
                    if (err == error.UncaughtException) {
                        if (try handleUncaughtException(env, labels[0..label_sp], code, &label_sp, &ip)) continue;
                    }
                    return err;
                };
            },

            .call_indirect => {
                const type_idx = readU32(code, &ip);
                const table_idx = readU32(code, &ip);
                const table = if (table_idx < env.module_inst.tables.len) env.module_inst.tables[table_idx] else return error.OutOfBoundsTableAccess;
                const elem_idx: u32 = try popTableIdx(env, table);

                const elem = table.getElement(elem_idx) orelse return error.OutOfBoundsTableAccess;
                const funcref = elem.asFuncRef() orelse {
                    if (elem.isNull()) return error.UninitializedElement;
                    return error.IndirectCallTypeMismatch;
                };

                const module = env.module_inst.module;
                const source_inst = if (env.module_inst.sharesThreadFamily(funcref.module_inst))
                    env.module_inst
                else
                    funcref.module_inst;

                try checkCallee(funcref.module_inst.module, funcref.func_idx, module, type_idx);

                const frame = env.currentFrameMut() orelse return error.CallStackUnderflow;
                frame.ip = @intCast(ip);

                // Dispatch to the funcref's source module
                if (source_inst != env.module_inst) {
                    const saved = env.module_inst;
                    env.module_inst = source_inst;
                    env.label_top = label_base + label_sp;
                    executeFunctionWithFuel(env, funcref.func_idx, fuel) catch |err| {
                        env.module_inst = saved;
                        if (err == error.UncaughtException) {
                            if (try handleUncaughtException(env, labels[0..label_sp], code, &label_sp, &ip)) continue;
                        }
                        return err;
                    };
                    env.module_inst = saved;
                } else {
                    env.label_top = label_base + label_sp;
                    executeFunctionWithFuel(env, funcref.func_idx, fuel) catch |err| {
                        if (err == error.UncaughtException) {
                            if (try handleUncaughtException(env, labels[0..label_sp], code, &label_sp, &ip)) continue;
                        }
                        return err;
                    };
                }
            },

            .return_call => {
                const func_idx = readU32(code, &ip);
                try prepareTailCall(env, func_idx);
                tail_call_target.* = func_idx;
                return .tail_call;
            },

            .return_call_indirect => {
                const type_idx = readU32(code, &ip);
                const table_idx = readU32(code, &ip);
                const table = if (table_idx < env.module_inst.tables.len) env.module_inst.tables[table_idx] else return error.OutOfBoundsTableAccess;
                const elem_idx: u32 = try popTableIdx(env, table);

                const elem = table.getElement(elem_idx) orelse return error.OutOfBoundsTableAccess;
                const funcref = elem.asFuncRef() orelse {
                    if (elem.isNull()) return error.UninitializedElement;
                    return error.IndirectCallTypeMismatch;
                };

                const module = env.module_inst.module;
                const source_inst = if (env.module_inst.sharesThreadFamily(funcref.module_inst))
                    env.module_inst
                else
                    funcref.module_inst;
                try checkCallee(funcref.module_inst.module, funcref.func_idx, module, type_idx);

                if (source_inst != env.module_inst) {
                    env.module_inst = source_inst;
                }
                try prepareTailCall(env, funcref.func_idx);
                tail_call_target.* = funcref.func_idx;
                return .tail_call;
            },

            // ── Constants ──
            .i32_const => try env.pushI32(readI32(code, &ip)),
            .i64_const => try env.pushI64(readI64(code, &ip)),
            .f32_const => {
                if (ip + 4 > code.len) return error.OutOfBoundsMemoryAccess;
                const v: f32 = @bitCast(std.mem.readInt(u32, code[ip..][0..4], .little));
                ip += 4;
                try env.pushF32(v);
            },
            .f64_const => {
                if (ip + 8 > code.len) return error.OutOfBoundsMemoryAccess;
                const v: f64 = @bitCast(std.mem.readInt(u64, code[ip..][0..8], .little));
                ip += 8;
                try env.pushF64(v);
            },

            // ── Locals ──
            .local_get => {
                const idx = readU32(code, &ip);
                if (!has_frame) return error.CallStackUnderflow;
                if (idx >= frame_local_count) return error.StackUnderflow;
                if (env.sp >= env.operand_stack.len) return error.StackOverflow;
                try env.copyStackValue(env.sp, frame_stack_base + idx);
                env.sp += 1;
            },
            .local_set => {
                const idx = readU32(code, &ip);
                if (!has_frame) return error.CallStackUnderflow;
                if (idx >= frame_local_count) return error.StackUnderflow;
                if (env.sp == 0) return error.StackUnderflow;
                env.sp -= 1;
                try env.copyStackValue(frame_stack_base + idx, env.sp);
            },
            .local_tee => {
                const idx = readU32(code, &ip);
                if (!has_frame) return error.CallStackUnderflow;
                if (idx >= frame_local_count) return error.StackUnderflow;
                if (env.sp == 0) return error.StackUnderflow;
                try env.copyStackValue(frame_stack_base + idx, env.sp - 1);
            },

            // ── Globals ──
            .global_get => {
                const idx = readU32(code, &ip);
                if (idx >= env.module_inst.globals.len) return error.OutOfBoundsMemoryAccess;
                const global = env.module_inst.globals[idx];
                if (global.global_type.val_type.isFuncRef())
                    try env.pushFunction(global.value, global.source_module)
                else
                    try env.push(global.value);
            },
            .global_set => {
                const idx = readU32(code, &ip);
                if (idx >= env.module_inst.globals.len) return error.OutOfBoundsMemoryAccess;
                const global = env.module_inst.globals[idx];
                const stacked: StackValue = if (global.global_type.val_type.isFuncRef())
                    try env.popStack()
                else
                    .{ .value = try env.pop() };
                global.value = stacked.value;
                global.source_module = switch (stacked.value) {
                    .funcref, .nonfuncref => |value| if (value != null)
                        stacked.function_owner orelse env.module_inst
                    else
                        null,
                    else => null,
                };
            },

            // ── Parametric ──
            .drop => {
                if (env.sp == 0) return error.StackUnderflow;
                env.sp -= 1;
            },
            .select => {
                const c = try env.popI32();
                if (env.sp < 2) return error.StackUnderflow;
                if (c == 0) {
                    try env.copyStackValue(env.sp - 2, env.sp - 1);
                }
                env.sp -= 1;
            },
            .select_t => {
                _ = immediates.after(code, &ip, byte) catch return error.UnknownOpcode;
                const c = try env.popI32();
                if (env.sp < 2) return error.StackUnderflow;
                if (c == 0) {
                    try env.copyStackValue(env.sp - 2, env.sp - 1);
                }
                env.sp -= 1;
            },

            // ── i32 comparison ──
            .i32_eqz => try env.pushI32(@intFromBool(try env.popI32() == 0)),
            .i32_eq => {
                const b = try env.popI32();
                try env.pushI32(@intFromBool(try env.popI32() == b));
            },
            .i32_ne => {
                const b = try env.popI32();
                try env.pushI32(@intFromBool(try env.popI32() != b));
            },
            .i32_lt_s => {
                const b = try env.popI32();
                try env.pushI32(@intFromBool(try env.popI32() < b));
            },
            .i32_lt_u => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@intFromBool(a < b));
            },
            .i32_gt_s => {
                const b = try env.popI32();
                try env.pushI32(@intFromBool(try env.popI32() > b));
            },
            .i32_gt_u => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@intFromBool(a > b));
            },
            .i32_le_s => {
                const b = try env.popI32();
                try env.pushI32(@intFromBool(try env.popI32() <= b));
            },
            .i32_le_u => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@intFromBool(a <= b));
            },
            .i32_ge_s => {
                const b = try env.popI32();
                try env.pushI32(@intFromBool(try env.popI32() >= b));
            },
            .i32_ge_u => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@intFromBool(a >= b));
            },

            // ── i32 unary ──
            .i32_clz => {
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@bitCast(@as(u32, @clz(a))));
            },
            .i32_ctz => {
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@bitCast(@as(u32, @ctz(a))));
            },
            .i32_popcnt => {
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@bitCast(@as(u32, @popCount(a))));
            },

            // ── i32 arithmetic ──
            .i32_add => {
                const b = try env.popI32();
                try env.pushI32((try env.popI32()) +% b);
            },
            .i32_sub => {
                const b = try env.popI32();
                try env.pushI32((try env.popI32()) -% b);
            },
            .i32_mul => {
                const b = try env.popI32();
                try env.pushI32((try env.popI32()) *% b);
            },
            .i32_div_s => {
                const b = try env.popI32();
                const a = try env.popI32();
                if (b == 0) return error.IntegerDivisionByZero;
                if (a == std.math.minInt(i32) and b == -1) return error.IntegerOverflow;
                try env.pushI32(@divTrunc(a, b));
            },
            .i32_div_u => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                if (b == 0) return error.IntegerDivisionByZero;
                try env.pushI32(@bitCast(a / b));
            },
            .i32_rem_s => {
                const b = try env.popI32();
                const a = try env.popI32();
                if (b == 0) return error.IntegerDivisionByZero;
                try env.pushI32(if (a == std.math.minInt(i32) and b == -1) 0 else @rem(a, b));
            },
            .i32_rem_u => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                if (b == 0) return error.IntegerDivisionByZero;
                try env.pushI32(@bitCast(a % b));
            },
            .i32_and => {
                const b = try env.popI32();
                try env.pushI32((try env.popI32()) & b);
            },
            .i32_or => {
                const b = try env.popI32();
                try env.pushI32((try env.popI32()) | b);
            },
            .i32_xor => {
                const b = try env.popI32();
                try env.pushI32((try env.popI32()) ^ b);
            },
            .i32_shl => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@bitCast(a << @intCast(b % 32)));
            },
            .i32_shr_s => {
                const b: u32 = @bitCast(try env.popI32());
                const a = try env.popI32();
                try env.pushI32(a >> @intCast(b % 32));
            },
            .i32_shr_u => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@bitCast(a >> @intCast(b % 32)));
            },
            .i32_rotl => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@bitCast(std.math.rotl(u32, a, b % 32)));
            },
            .i32_rotr => {
                const b: u32 = @bitCast(try env.popI32());
                const a: u32 = @bitCast(try env.popI32());
                try env.pushI32(@bitCast(std.math.rotr(u32, a, b % 32)));
            },

            // ── Memory ──

            // i32 loads
            .i32_load => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 4, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                try env.pushI32(std.mem.readInt(i32, rm.mem.data[a..][0..4], .little));
            },
            .i32_load8_s => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 1, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const signed_byte: i8 = @bitCast(rm.mem.data[@intCast(rm.addr)]);
                try env.pushI32(@as(i32, signed_byte));
            },
            .i32_load8_u => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 1, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                try env.pushI32(@as(i32, @intCast(rm.mem.data[@intCast(rm.addr)])));
            },
            .i32_load16_s => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 2, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                const val: i16 = std.mem.readInt(i16, rm.mem.data[a..][0..2], .little);
                try env.pushI32(@as(i32, val));
            },
            .i32_load16_u => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 2, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                const val: u16 = std.mem.readInt(u16, rm.mem.data[a..][0..2], .little);
                try env.pushI32(@as(i32, @intCast(val)));
            },

            // i32 stores
            .i32_store => {
                const ma = readMemarg(code, &ip);
                const val = try env.popI32();
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 4, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                std.mem.writeInt(i32, rm.mem.data[a..][0..4], val, .little);
            },
            .i32_store8 => {
                const ma = readMemarg(code, &ip);
                const val = try env.popI32();
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 1, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                rm.mem.data[@intCast(rm.addr)] = @truncate(@as(u32, @bitCast(val)));
            },
            .i32_store16 => {
                const ma = readMemarg(code, &ip);
                const val = try env.popI32();
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 2, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                std.mem.writeInt(u16, rm.mem.data[a..][0..2], @truncate(@as(u32, @bitCast(val))), .little);
            },

            // i64 loads
            .i64_load => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 8, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                try env.pushI64(std.mem.readInt(i64, rm.mem.data[a..][0..8], .little));
            },
            .i64_load8_s => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 1, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const signed_byte: i8 = @bitCast(rm.mem.data[@intCast(rm.addr)]);
                try env.pushI64(@as(i64, signed_byte));
            },
            .i64_load8_u => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 1, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                try env.pushI64(@as(i64, @intCast(rm.mem.data[@intCast(rm.addr)])));
            },
            .i64_load16_s => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 2, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                const val: i16 = std.mem.readInt(i16, rm.mem.data[a..][0..2], .little);
                try env.pushI64(@as(i64, val));
            },
            .i64_load16_u => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 2, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                const val: u16 = std.mem.readInt(u16, rm.mem.data[a..][0..2], .little);
                try env.pushI64(@as(i64, @intCast(val)));
            },
            .i64_load32_s => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 4, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                const val: i32 = std.mem.readInt(i32, rm.mem.data[a..][0..4], .little);
                try env.pushI64(@as(i64, val));
            },
            .i64_load32_u => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 4, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                const val: u32 = std.mem.readInt(u32, rm.mem.data[a..][0..4], .little);
                try env.pushI64(@as(i64, @intCast(val)));
            },

            // i64 stores
            .i64_store => {
                const ma = readMemarg(code, &ip);
                const val = try env.popI64();
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 8, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                std.mem.writeInt(i64, rm.mem.data[a..][0..8], val, .little);
            },
            .i64_store8 => {
                const ma = readMemarg(code, &ip);
                const val = try env.popI64();
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 1, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                rm.mem.data[@intCast(rm.addr)] = @truncate(@as(u64, @bitCast(val)));
            },
            .i64_store16 => {
                const ma = readMemarg(code, &ip);
                const val = try env.popI64();
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 2, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                std.mem.writeInt(u16, rm.mem.data[a..][0..2], @truncate(@as(u64, @bitCast(val))), .little);
            },
            .i64_store32 => {
                const ma = readMemarg(code, &ip);
                const val = try env.popI64();
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 4, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                std.mem.writeInt(u32, rm.mem.data[a..][0..4], @truncate(@as(u64, @bitCast(val))), .little);
            },

            // f32 load/store
            .f32_load => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 4, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                try env.pushF32(@bitCast(std.mem.readInt(u32, rm.mem.data[a..][0..4], .little)));
            },
            .f32_store => {
                const ma = readMemarg(code, &ip);
                const val = try env.popF32();
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 4, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                std.mem.writeInt(u32, rm.mem.data[a..][0..4], @bitCast(val), .little);
            },

            // f64 load/store
            .f64_load => {
                const ma = readMemarg(code, &ip);
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 8, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                try env.pushF64(@bitCast(std.mem.readInt(u64, rm.mem.data[a..][0..8], .little)));
            },
            .f64_store => {
                const ma = readMemarg(code, &ip);
                const val = try env.popF64();
                const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                if (!memInBounds(rm.addr, 8, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                const a: usize = @intCast(rm.addr);
                std.mem.writeInt(u64, rm.mem.data[a..][0..8], @bitCast(val), .little);
            },

            // memory.size / memory.grow
            .memory_size => {
                const mem_idx = readU32(code, &ip);
                const mem = env.module_inst.getMemory(mem_idx) orelse return error.OutOfBoundsMemoryAccess;
                if (mem.memory_type.is_memory64) {
                    try env.pushI64(@intCast(mem.pageCount()));
                } else {
                    try env.pushI32(@intCast(mem.pageCount()));
                }
            },
            .memory_grow => {
                const mem_idx = readU32(code, &ip);
                const mem = env.module_inst.getMemory(mem_idx) orelse {
                    try env.pushI32(-1);
                    continue;
                };
                if (mem.memory_type.is_memory64) {
                    const delta64: u64 = @bitCast(try env.popI64());
                    if (delta64 > std.math.maxInt(u32)) {
                        try env.pushI64(-1);
                        continue;
                    }
                    const delta: u32 = @intCast(delta64);
                    const old_pages = mem.grow(delta, env.module_inst.allocator) catch {
                        try env.pushI64(-1);
                        continue;
                    };
                    try env.pushI64(@as(i64, @intCast(old_pages)));
                } else {
                    const delta: u32 = @bitCast(try env.popI32());
                    const old_pages = mem.grow(delta, env.module_inst.allocator) catch {
                        try env.pushI32(-1);
                        continue;
                    };
                    try env.pushI32(@bitCast(old_pages));
                }
            },

            // ── i64 comparison ──
            .i64_eqz => try env.pushI32(@intFromBool(try env.popI64() == 0)),
            .i64_eq => {
                const b = try env.popI64();
                try env.pushI32(@intFromBool(try env.popI64() == b));
            },
            .i64_ne => {
                const b = try env.popI64();
                try env.pushI32(@intFromBool(try env.popI64() != b));
            },
            .i64_lt_s => {
                const b = try env.popI64();
                try env.pushI32(@intFromBool(try env.popI64() < b));
            },
            .i64_lt_u => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI32(@intFromBool(a < b));
            },
            .i64_gt_s => {
                const b = try env.popI64();
                try env.pushI32(@intFromBool(try env.popI64() > b));
            },
            .i64_gt_u => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI32(@intFromBool(a > b));
            },
            .i64_le_s => {
                const b = try env.popI64();
                try env.pushI32(@intFromBool(try env.popI64() <= b));
            },
            .i64_le_u => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI32(@intFromBool(a <= b));
            },
            .i64_ge_s => {
                const b = try env.popI64();
                try env.pushI32(@intFromBool(try env.popI64() >= b));
            },
            .i64_ge_u => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI32(@intFromBool(a >= b));
            },

            // ── i64 unary ──
            .i64_clz => {
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI64(@bitCast(@as(u64, @clz(a))));
            },
            .i64_ctz => {
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI64(@bitCast(@as(u64, @ctz(a))));
            },
            .i64_popcnt => {
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI64(@bitCast(@as(u64, @popCount(a))));
            },

            // ── i64 arithmetic ──
            .i64_add => {
                const b = try env.popI64();
                try env.pushI64((try env.popI64()) +% b);
            },
            .i64_sub => {
                const b = try env.popI64();
                try env.pushI64((try env.popI64()) -% b);
            },
            .i64_mul => {
                const b = try env.popI64();
                try env.pushI64((try env.popI64()) *% b);
            },
            .i64_div_s => {
                const b = try env.popI64();
                const a = try env.popI64();
                if (b == 0) return error.IntegerDivisionByZero;
                if (a == std.math.minInt(i64) and b == -1) return error.IntegerOverflow;
                try env.pushI64(@divTrunc(a, b));
            },
            .i64_div_u => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                if (b == 0) return error.IntegerDivisionByZero;
                try env.pushI64(@bitCast(a / b));
            },
            .i64_rem_s => {
                const b = try env.popI64();
                const a = try env.popI64();
                if (b == 0) return error.IntegerDivisionByZero;
                try env.pushI64(if (a == std.math.minInt(i64) and b == -1) 0 else @rem(a, b));
            },
            .i64_rem_u => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                if (b == 0) return error.IntegerDivisionByZero;
                try env.pushI64(@bitCast(a % b));
            },
            .i64_and => {
                const b = try env.popI64();
                try env.pushI64((try env.popI64()) & b);
            },
            .i64_or => {
                const b = try env.popI64();
                try env.pushI64((try env.popI64()) | b);
            },
            .i64_xor => {
                const b = try env.popI64();
                try env.pushI64((try env.popI64()) ^ b);
            },
            .i64_shl => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI64(@bitCast(a << @intCast(b % 64)));
            },
            .i64_shr_s => {
                const b: u64 = @bitCast(try env.popI64());
                const a = try env.popI64();
                try env.pushI64(a >> @intCast(b % 64));
            },
            .i64_shr_u => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI64(@bitCast(a >> @intCast(b % 64)));
            },
            .i64_rotl => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI64(@bitCast(std.math.rotl(u64, a, b % 64)));
            },
            .i64_rotr => {
                const b: u64 = @bitCast(try env.popI64());
                const a: u64 = @bitCast(try env.popI64());
                try env.pushI64(@bitCast(std.math.rotr(u64, a, b % 64)));
            },

            // ── f32 comparison ──
            .f32_eq => {
                const b = try env.popF32();
                const a = try env.popF32();
                try env.pushI32(@intFromBool(a == b));
            },
            .f32_ne => {
                const b = try env.popF32();
                const a = try env.popF32();
                try env.pushI32(@intFromBool(a != b));
            },
            .f32_lt => {
                const b = try env.popF32();
                const a = try env.popF32();
                try env.pushI32(@intFromBool(a < b));
            },
            .f32_gt => {
                const b = try env.popF32();
                const a = try env.popF32();
                try env.pushI32(@intFromBool(a > b));
            },
            .f32_le => {
                const b = try env.popF32();
                const a = try env.popF32();
                try env.pushI32(@intFromBool(a <= b));
            },
            .f32_ge => {
                const b = try env.popF32();
                const a = try env.popF32();
                try env.pushI32(@intFromBool(a >= b));
            },

            // ── f32 unary ──
            .f32_abs => try env.pushF32(@abs(try env.popF32())),
            .f32_neg => try env.pushF32(-(try env.popF32())),
            .f32_ceil => try env.pushF32(canonF32(@ceil(try env.popF32()))),
            .f32_floor => try env.pushF32(canonF32(@floor(try env.popF32()))),
            .f32_trunc => try env.pushF32(canonF32(@trunc(try env.popF32()))),
            .f32_nearest => try env.pushF32(wasmNearestF32(try env.popF32())),
            .f32_sqrt => try env.pushF32(canonF32(@sqrt(try env.popF32()))),

            // ── f32 arithmetic ──
            .f32_add => {
                const b = try env.popF32();
                try env.pushF32(canonF32(try env.popF32() + b));
            },
            .f32_sub => {
                const b = try env.popF32();
                try env.pushF32(canonF32(try env.popF32() - b));
            },
            .f32_mul => {
                const b = try env.popF32();
                try env.pushF32(canonF32(try env.popF32() * b));
            },
            .f32_div => {
                const b = try env.popF32();
                try env.pushF32(canonF32(try env.popF32() / b));
            },
            .f32_min => {
                const b = try env.popF32();
                const a = try env.popF32();
                try env.pushF32(wasmMinF32(a, b));
            },
            .f32_max => {
                const b = try env.popF32();
                const a = try env.popF32();
                try env.pushF32(wasmMaxF32(a, b));
            },
            .f32_copysign => {
                const b = try env.popF32();
                const a = try env.popF32();
                try env.pushF32(std.math.copysign(a, b));
            },

            // ── f64 comparison ──
            .f64_eq => {
                const b = try env.popF64();
                const a = try env.popF64();
                try env.pushI32(@intFromBool(a == b));
            },
            .f64_ne => {
                const b = try env.popF64();
                const a = try env.popF64();
                try env.pushI32(@intFromBool(a != b));
            },
            .f64_lt => {
                const b = try env.popF64();
                const a = try env.popF64();
                try env.pushI32(@intFromBool(a < b));
            },
            .f64_gt => {
                const b = try env.popF64();
                const a = try env.popF64();
                try env.pushI32(@intFromBool(a > b));
            },
            .f64_le => {
                const b = try env.popF64();
                const a = try env.popF64();
                try env.pushI32(@intFromBool(a <= b));
            },
            .f64_ge => {
                const b = try env.popF64();
                const a = try env.popF64();
                try env.pushI32(@intFromBool(a >= b));
            },

            // ── f64 unary ──
            .f64_abs => try env.pushF64(@abs(try env.popF64())),
            .f64_neg => try env.pushF64(-(try env.popF64())),
            .f64_ceil => try env.pushF64(canonF64(@ceil(try env.popF64()))),
            .f64_floor => try env.pushF64(canonF64(@floor(try env.popF64()))),
            .f64_trunc => try env.pushF64(canonF64(@trunc(try env.popF64()))),
            .f64_nearest => try env.pushF64(wasmNearestF64(try env.popF64())),
            .f64_sqrt => try env.pushF64(canonF64(@sqrt(try env.popF64()))),

            // ── f64 arithmetic ──
            .f64_add => {
                const b = try env.popF64();
                try env.pushF64(canonF64(try env.popF64() + b));
            },
            .f64_sub => {
                const b = try env.popF64();
                try env.pushF64(canonF64(try env.popF64() - b));
            },
            .f64_mul => {
                const b = try env.popF64();
                try env.pushF64(canonF64(try env.popF64() * b));
            },
            .f64_div => {
                const b = try env.popF64();
                try env.pushF64(canonF64(try env.popF64() / b));
            },
            .f64_min => {
                const b = try env.popF64();
                const a = try env.popF64();
                try env.pushF64(wasmMinF64(a, b));
            },
            .f64_max => {
                const b = try env.popF64();
                const a = try env.popF64();
                try env.pushF64(wasmMaxF64(a, b));
            },
            .f64_copysign => {
                const b = try env.popF64();
                const a = try env.popF64();
                try env.pushF64(std.math.copysign(a, b));
            },

            // ── Conversions ──
            .i32_wrap_i64 => try env.pushI32(@truncate(try env.popI64())),
            .i64_extend_i32_s => try env.pushI64(@as(i64, try env.popI32())),
            .i64_extend_i32_u => try env.pushI64(@as(i64, @as(u32, @bitCast(try env.popI32())))),
            .f32_convert_i32_s => try env.pushF32(@floatFromInt(try env.popI32())),
            .f32_convert_i32_u => try env.pushF32(@floatFromInt(@as(u32, @bitCast(try env.popI32())))),
            .f64_convert_i32_s => try env.pushF64(@floatFromInt(try env.popI32())),
            .f64_convert_i32_u => try env.pushF64(@floatFromInt(@as(u32, @bitCast(try env.popI32())))),
            .f32_convert_i64_s => try env.pushF32(@floatFromInt(try env.popI64())),
            .f32_convert_i64_u => try env.pushF32(@floatFromInt(@as(u64, @bitCast(try env.popI64())))),
            .f64_convert_i64_s => try env.pushF64(@floatFromInt(try env.popI64())),
            .f64_convert_i64_u => try env.pushF64(@floatFromInt(@as(u64, @bitCast(try env.popI64())))),
            .f32_demote_f64 => try env.pushF32(@floatCast(try env.popF64())),
            .f64_promote_f32 => try env.pushF64(@as(f64, try env.popF32())),
            .i32_trunc_f32_s => {
                const v = try env.popF32();
                if (std.math.isNan(v) or std.math.isInf(v)) return error.InvalidConversionToInteger;
                if (v >= 2147483648.0 or v < -2147483648.0) return error.IntegerOverflow;
                try env.pushI32(@intFromFloat(v));
            },
            .i32_trunc_f32_u => {
                const v = try env.popF32();
                if (std.math.isNan(v) or std.math.isInf(v)) return error.InvalidConversionToInteger;
                if (v >= 4294967296.0 or v <= -1.0) return error.IntegerOverflow;
                try env.pushI32(@bitCast(@as(u32, @intFromFloat(v))));
            },
            .i32_trunc_f64_s => {
                const v = try env.popF64();
                if (std.math.isNan(v) or std.math.isInf(v)) return error.InvalidConversionToInteger;
                if (v >= 2147483648.0 or v <= -2147483649.0) return error.IntegerOverflow;
                try env.pushI32(@intFromFloat(v));
            },
            .i32_trunc_f64_u => {
                const v = try env.popF64();
                if (std.math.isNan(v) or std.math.isInf(v)) return error.InvalidConversionToInteger;
                if (v >= 4294967296.0 or v <= -1.0) return error.IntegerOverflow;
                try env.pushI32(@bitCast(@as(u32, @intFromFloat(v))));
            },
            .i64_trunc_f32_s => {
                const v = try env.popF32();
                if (std.math.isNan(v) or std.math.isInf(v)) return error.InvalidConversionToInteger;
                if (v >= 9223372036854775808.0 or v < -9223372036854775808.0) return error.IntegerOverflow;
                try env.pushI64(@intFromFloat(v));
            },
            .i64_trunc_f32_u => {
                const v = try env.popF32();
                if (std.math.isNan(v) or std.math.isInf(v)) return error.InvalidConversionToInteger;
                if (v >= 18446744073709551616.0 or v <= -1.0) return error.IntegerOverflow;
                try env.pushI64(@bitCast(@as(u64, @intFromFloat(v))));
            },
            .i64_trunc_f64_s => {
                const v = try env.popF64();
                if (std.math.isNan(v) or std.math.isInf(v)) return error.InvalidConversionToInteger;
                if (v >= 9223372036854775808.0 or v < -9223372036854775808.0) return error.IntegerOverflow;
                try env.pushI64(@intFromFloat(v));
            },
            .i64_trunc_f64_u => {
                const v = try env.popF64();
                if (std.math.isNan(v) or std.math.isInf(v)) return error.InvalidConversionToInteger;
                if (v >= 18446744073709551616.0 or v <= -1.0) return error.IntegerOverflow;
                try env.pushI64(@bitCast(@as(u64, @intFromFloat(v))));
            },

            // ── Reinterpretations ──
            .i32_reinterpret_f32 => {
                const v = try env.popF32();
                try env.pushI32(@bitCast(v));
            },
            .i64_reinterpret_f64 => {
                const v = try env.popF64();
                try env.pushI64(@bitCast(v));
            },
            .f32_reinterpret_i32 => {
                const v = try env.popI32();
                try env.pushF32(@bitCast(v));
            },
            .f64_reinterpret_i64 => {
                const v = try env.popI64();
                try env.pushF64(@bitCast(v));
            },

            // ── Sign-extension operators ──
            .i32_extend8_s => {
                const val = try env.popI32();
                try env.pushI32(@as(i32, @as(i8, @truncate(val))));
            },
            .i32_extend16_s => {
                const val = try env.popI32();
                try env.pushI32(@as(i32, @as(i16, @truncate(val))));
            },
            .i64_extend8_s => {
                const val = try env.popI64();
                try env.pushI64(@as(i64, @as(i8, @truncate(val))));
            },
            .i64_extend16_s => {
                const val = try env.popI64();
                try env.pushI64(@as(i64, @as(i16, @truncate(val))));
            },
            .i64_extend32_s => {
                const val = try env.popI64();
                try env.pushI64(@as(i64, @as(i32, @truncate(val))));
            },

            // ── Reference types ──
            .ref_null => {
                try env.push(defaultValue(readHeapType(code, &ip).vt));
            },
            .ref_is_null => {
                const val = try env.pop();
                const is_null: bool = switch (val) {
                    .funcref, .nonfuncref, .anyref, .eqref, .i31ref, .structref, .arrayref, .nullref => |r| r == null,
                    .externref, .nonexternref => |r| r == null,
                    .exnref => |r| r == null,
                    else => false,
                };
                try env.pushI32(@intFromBool(is_null));
            },
            .ref_func => {
                const func_idx = readU32(code, &ip);
                try env.pushFunction(.{ .nonfuncref = func_idx }, env.module_inst);
            },

            // ── Typed function reference ops ──
            .ref_as_non_null => {
                const val = try env.peek();
                const is_null = switch (val) {
                    .funcref, .nonfuncref => |r| r == null,
                    .externref, .nonexternref => |r| r == null,
                    .anyref, .eqref, .i31ref, .structref, .arrayref, .nullref => |r| r == null,
                    .exnref => |r| r == null,
                    else => true,
                };
                if (is_null) return error.Unreachable;
            },
            .br_on_null => {
                const depth = readU32(code, &ip);
                const val = try env.peek();
                const is_null = switch (val) {
                    .funcref, .nonfuncref => |r| r == null,
                    .externref, .nonexternref => |r| r == null,
                    .anyref, .eqref, .i31ref, .structref, .arrayref, .nullref => |r| r == null,
                    .exnref => |r| r == null,
                    else => false,
                };
                if (is_null) {
                    _ = try env.pop(); // consume the null ref
                    // Branch (same as br)
                    if (depth >= label_sp) return error.StackUnderflow;
                    const label = labels[label_sp - 1 - depth];
                    try unwindBranchStack(env, label);
                    label_sp -= depth + 1;
                    if (label.kind == .loop) {
                        labels[label_sp] = label;
                        label_sp += 1;
                    }
                    ip = label.target_ip;
                }
                // If not null, continue with the non-null ref on the stack
            },
            .ref_eq => {
                const b = try env.pop();
                const a = try env.pop();
                // Extract the ?u32 from any ref type
                const ra: ?u32 = switch (a) {
                    .funcref, .nonfuncref, .i31ref, .anyref, .eqref, .structref, .arrayref, .nullref => |r| r,
                    .externref, .nonexternref, .exnref => |r| r,
                    else => null,
                };
                const rb: ?u32 = switch (b) {
                    .funcref, .nonfuncref, .i31ref, .anyref, .eqref, .structref, .arrayref, .nullref => |r| r,
                    .externref, .nonexternref, .exnref => |r| r,
                    else => null,
                };
                // Both null, or the same i31 value, or the index of the same object
                const eq = ra == rb and (ra == null or (a == .i31ref) == (b == .i31ref));
                try env.pushI32(@intFromBool(eq));
            },
            .br_on_non_null => {
                const depth = readU32(code, &ip);
                const val = try env.peek();
                const is_null = switch (val) {
                    .funcref, .nonfuncref => |r| r == null,
                    .externref, .nonexternref => |r| r == null,
                    .anyref, .eqref, .i31ref, .structref, .arrayref, .nullref => |r| r == null,
                    .exnref => |r| r == null,
                    else => true,
                };
                if (!is_null) {
                    // Branch with the non-null ref on top
                    if (depth >= label_sp) return error.StackUnderflow;
                    const label = labels[label_sp - 1 - depth];
                    try unwindBranchStack(env, label);
                    label_sp -= depth + 1;
                    if (label.kind == .loop) {
                        labels[label_sp] = label;
                        label_sp += 1;
                    }
                    ip = label.target_ip;
                } else {
                    _ = try env.pop(); // consume the null ref, don't branch
                }
            },
            .call_ref => {
                const type_idx = readU32(code, &ip);
                const target = try function_refs.resolve(env.module_inst, try env.popStack());
                try checkCallee(target.owner.module, target.func_idx, env.module_inst.module, type_idx);
                env.label_top = label_base + label_sp;
                const saved = env.module_inst;
                env.module_inst = target.source;
                executeFunctionWithFuel(env, target.func_idx, fuel) catch |err| {
                    env.module_inst = saved;
                    if (err == error.UncaughtException) {
                        if (try handleUncaughtException(env, labels[0..label_sp], code, &label_sp, &ip)) continue;
                    }
                    return err;
                };
                env.module_inst = saved;
            },
            .return_call_ref => {
                const type_idx = readU32(code, &ip);
                const target = try function_refs.resolve(env.module_inst, try env.popStack());
                try checkCallee(target.owner.module, target.func_idx, env.module_inst.module, type_idx);
                env.module_inst = target.source;
                try prepareTailCall(env, target.func_idx);
                tail_call_target.* = target.func_idx;
                return .tail_call;
            },

            // ── Table ops ──
            .table_get => {
                const table_idx = readU32(code, &ip);
                const table = if (table_idx < env.module_inst.tables.len) env.module_inst.tables[table_idx] else return error.OutOfBoundsTableAccess;
                const elem_idx: u32 = try popTableIdx(env, table);
                const elem = table.getElement(elem_idx) orelse return error.OutOfBoundsTableAccess;
                try env.pushFunction(elem.value, elem.module_inst);
            },
            .table_set => {
                const table_idx = readU32(code, &ip);
                const table = if (table_idx < env.module_inst.tables.len) env.module_inst.tables[table_idx] else return error.OutOfBoundsTableAccess;
                const ref = try env.popStack();
                const elem_idx: u32 = try popTableIdx(env, table);
                if (!table.setElement(elem_idx, types.TableElement.fromValue(ref.value, ref.function_owner orelse env.module_inst)))
                    return error.OutOfBoundsTableAccess;
            },

            // ── Misc prefix (0xFC) ──
            .misc_prefix => {
                const sub_op = readU32(code, &ip);
                switch (sub_op) {
                    0 => { // i32.trunc_sat_f32_s
                        const v = try env.popF32();
                        if (std.math.isNan(v)) {
                            try env.pushI32(0);
                        } else if (v >= 2147483648.0) {
                            try env.pushI32(std.math.maxInt(i32));
                        } else if (v < -2147483648.0) {
                            try env.pushI32(std.math.minInt(i32));
                        } else {
                            try env.pushI32(@intFromFloat(v));
                        }
                    },
                    1 => { // i32.trunc_sat_f32_u
                        const v = try env.popF32();
                        if (std.math.isNan(v) or v < 0.0) {
                            try env.pushI32(0);
                        } else if (v >= 4294967296.0) {
                            try env.pushI32(@as(i32, @bitCast(@as(u32, std.math.maxInt(u32)))));
                        } else {
                            try env.pushI32(@bitCast(@as(u32, @intFromFloat(v))));
                        }
                    },
                    2 => { // i32.trunc_sat_f64_s
                        const v = try env.popF64();
                        if (std.math.isNan(v)) {
                            try env.pushI32(0);
                        } else if (v >= 2147483648.0) {
                            try env.pushI32(std.math.maxInt(i32));
                        } else if (v < -2147483648.0) {
                            try env.pushI32(std.math.minInt(i32));
                        } else {
                            try env.pushI32(@intFromFloat(v));
                        }
                    },
                    3 => { // i32.trunc_sat_f64_u
                        const v = try env.popF64();
                        if (std.math.isNan(v) or v < 0.0) {
                            try env.pushI32(0);
                        } else if (v >= 4294967296.0) {
                            try env.pushI32(@as(i32, @bitCast(@as(u32, std.math.maxInt(u32)))));
                        } else {
                            try env.pushI32(@bitCast(@as(u32, @intFromFloat(v))));
                        }
                    },
                    4 => { // i64.trunc_sat_f32_s
                        const v = try env.popF32();
                        if (std.math.isNan(v)) {
                            try env.pushI64(0);
                        } else if (v >= 9223372036854775808.0) {
                            try env.pushI64(std.math.maxInt(i64));
                        } else if (v < -9223372036854775808.0) {
                            try env.pushI64(std.math.minInt(i64));
                        } else {
                            try env.pushI64(@intFromFloat(v));
                        }
                    },
                    5 => { // i64.trunc_sat_f32_u
                        const v = try env.popF32();
                        if (std.math.isNan(v) or v < 0.0) {
                            try env.pushI64(0);
                        } else if (v >= 18446744073709551616.0) {
                            try env.pushI64(@as(i64, @bitCast(@as(u64, std.math.maxInt(u64)))));
                        } else {
                            try env.pushI64(@bitCast(@as(u64, @intFromFloat(v))));
                        }
                    },
                    6 => { // i64.trunc_sat_f64_s
                        const v = try env.popF64();
                        if (std.math.isNan(v)) {
                            try env.pushI64(0);
                        } else if (v >= 9223372036854775808.0) {
                            try env.pushI64(std.math.maxInt(i64));
                        } else if (v < -9223372036854775808.0) {
                            try env.pushI64(std.math.minInt(i64));
                        } else {
                            try env.pushI64(@intFromFloat(v));
                        }
                    },
                    7 => { // i64.trunc_sat_f64_u
                        const v = try env.popF64();
                        if (std.math.isNan(v) or v < 0.0) {
                            try env.pushI64(0);
                        } else if (v >= 18446744073709551616.0) {
                            try env.pushI64(@as(i64, @bitCast(@as(u64, std.math.maxInt(u64)))));
                        } else {
                            try env.pushI64(@bitCast(@as(u64, @intFromFloat(v))));
                        }
                    },
                    0x13, 0x14 => { // i64.add128, i64.sub128
                        const rhs = try popI128(env);
                        const lhs = try popI128(env);
                        try pushI128(env, if (sub_op == 0x13) lhs +% rhs else lhs -% rhs);
                    },
                    0x15 => { // i64.mul_wide_s
                        const rhs: i128 = try env.popI64();
                        const lhs: i128 = try env.popI64();
                        try pushI128(env, @bitCast(lhs * rhs));
                    },
                    0x16 => { // i64.mul_wide_u
                        const rhs: u128 = @as(u64, @bitCast(try env.popI64()));
                        const lhs: u128 = @as(u64, @bitCast(try env.popI64()));
                        try pushI128(env, lhs * rhs);
                    },
                    else => {
                        ip = try executeMiscBulkTable(env, code, ip, sub_op);
                    },
                }
            },

            .gc_prefix => {
                const gc_state = try executeGcPrefix(env, code, ip, labels, label_sp);
                ip = gc_state.ip;
                label_sp = gc_state.label_sp;
            },

            .simd_prefix => {
                const save_ip = ip;
                var tmp_ip = ip;
                simd.executeSIMD(env, code, &tmp_ip) catch |err| switch (err) {
                    error.UnknownOpcode => {
                        ip = save_ip;
                        return error.UnknownOpcode;
                    },
                    error.OutOfBoundsMemoryAccess => return error.OutOfBoundsMemoryAccess,
                    error.Unreachable => return error.Unreachable,
                    error.StackOverflow => return error.StackOverflow,
                    error.StackUnderflow => return error.StackUnderflow,
                };
                ip = tmp_ip;
            },

            .atomic_prefix => {
                const sub_op = readU32(code, &ip);
                switch (sub_op) {
                    0x1E => { // i32.atomic.rmw.add
                        const ma = readMemarg(code, &ip);
                        const val: u32 = @bitCast(try env.popI32());
                        const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                        if (rm.wrapped & 3 != 0) return error.UnalignedAtomicAccess;
                        if (!memInBounds(rm.addr, 4, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                        const ptr: *u32 = @ptrCast(@alignCast(rm.mem.data.ptr + @as(usize, @intCast(rm.addr))));
                        const old = doAtomicRmw(u32, ptr, .Add, val);
                        if (ip < code.len and code[ip] == 0x1A) {
                            ip += 1;
                        } else {
                            try env.pushI32(@bitCast(old));
                        }
                    },
                    0x1F => { // i64.atomic.rmw.add
                        const ma = readMemarg(code, &ip);
                        const val: u64 = @bitCast(try env.popI64());
                        const rm = try resolveMem(env, ma.mem_idx, ma.offset, &mem0, &mem0_is_64);
                        if (rm.wrapped & 7 != 0) return error.UnalignedAtomicAccess;
                        if (!memInBounds(rm.addr, 8, rm.mem.byteLen())) return error.OutOfBoundsMemoryAccess;
                        const ptr: *u64 = @ptrCast(@alignCast(rm.mem.data.ptr + @as(usize, @intCast(rm.addr))));
                        const old = doAtomicRmw(u64, ptr, .Add, val);
                        if (ip < code.len and code[ip] == 0x1A) {
                            ip += 1;
                        } else {
                            try env.pushI64(@bitCast(old));
                        }
                    },
                    else => {
                        ip = try executeAtomicPrefix(env, code, ip, sub_op);
                    },
                }
            },

            else => return error.UnknownOpcode,
        }
    }
    return .normal;
}

const CatchTargetState = struct {
    ip: usize,
    label_sp: u32,
};

fn executeThrow(env: *ExecEnv, code: []const u8, active_labels: []const Label, tag_idx: u32) TrapError!CatchTargetState {
    @branchHint(.cold);
    @setRuntimeSafety(false);
    const tags = env.module_inst.tags;
    if (tag_idx >= tags.len) return error.Unreachable;
    const thrown_tag = tags[tag_idx];
    const param_count = thrown_tag.param_arity;
    var exc_params: [types.max_exception_params]types.Value = undefined;
    var exc_owners: [types.max_exception_params]?*types.ModuleInstance = undefined;
    const track_owners = env.function_owners.len > 0;
    if (track_owners) {
        var pi = param_count;
        while (pi > 0) {
            pi -= 1;
            const stacked = try env.popStack();
            exc_params[pi] = stacked.value;
            exc_owners[pi] = stacked.function_owner;
        }
    } else {
        var pi = param_count;
        while (pi > 0) {
            pi -= 1;
            exc_params[pi] = try env.pop();
        }
    }

    if (searchCatchHandler(env, active_labels, code, thrown_tag, tags)) |cr| {
        env.sp = cr.stack_height;
        var pi: u32 = 0;
        if (track_owners) {
            while (pi < param_count) : (pi += 1) {
                if (exc_owners[pi]) |owner|
                    try env.pushFunction(exc_params[pi], owner)
                else
                    try env.push(exc_params[pi]);
            }
        } else {
            while (pi < param_count) : (pi += 1)
                try env.push(exc_params[pi]);
        }
        if (cr.is_ref) {
            const ref_idx = env.exception_ref_count;
            if (ref_idx < env.exception_refs.len) {
                env.exception_refs[ref_idx].tag = thrown_tag;
                env.exception_refs[ref_idx].param_count = param_count;
                @memcpy(
                    env.exception_refs[ref_idx].params[0..param_count],
                    exc_params[0..param_count],
                );
                if (track_owners)
                    @memcpy(
                        env.exception_refs[ref_idx].function_owners[0..param_count],
                        exc_owners[0..param_count],
                    )
                else
                    @memset(env.exception_refs[ref_idx].function_owners[0..param_count], null);
                env.exception_ref_count = ref_idx + 1;
            }
            try env.push(.{ .exnref = ref_idx });
        }
        return .{ .ip = cr.ip, .label_sp = cr.label_sp };
    }

    env.pending_exception_tag = thrown_tag;
    env.pending_exception_param_count = param_count;
    var pi: u32 = 0;
    while (pi < param_count) : (pi += 1) {
        env.pending_exception_params[pi] = exc_params[pi];
        env.pending_exception_function_owners[pi] =
            if (track_owners) exc_owners[pi] else null;
    }
    return error.UncaughtException;
}

fn executeThrowRef(env: *ExecEnv, code: []const u8, active_labels: []const Label) TrapError!CatchTargetState {
    @branchHint(.cold);
    @setRuntimeSafety(false);
    const exnref_val = try env.pop();
    const ref_idx = exnref_val.exnref orelse return error.Unreachable;
    if (ref_idx >= env.exception_ref_count) return error.Unreachable;
    const exc_ref = env.exception_refs[ref_idx];
    const thrown_tag = exc_ref.tag orelse return error.Unreachable;
    const param_count = thrown_tag.param_arity;
    const tags = env.module_inst.tags;

    var exc_params: [types.max_exception_params]types.Value = undefined;
    var exc_owners: [types.max_exception_params]?*types.ModuleInstance = undefined;
    var pi: u32 = 0;
    while (pi < param_count) : (pi += 1) {
        exc_params[pi] = exc_ref.params[pi];
        exc_owners[pi] = exc_ref.function_owners[pi];
    }

    const catch_result = searchCatchHandler(env, active_labels, code, thrown_tag, tags);
    if (catch_result) |cr| {
        env.sp = cr.stack_height;
        pi = 0;
        while (pi < param_count) : (pi += 1) {
            if (exc_owners[pi]) |owner|
                try env.pushFunction(exc_params[pi], owner)
            else
                try env.push(exc_params[pi]);
        }
        if (cr.is_ref) {
            try env.push(.{ .exnref = ref_idx });
        }
        return .{ .ip = cr.ip, .label_sp = cr.label_sp };
    } else {
        env.pending_exception_tag = thrown_tag;
        env.pending_exception_param_count = param_count;
        pi = 0;
        while (pi < param_count) : (pi += 1) {
            env.pending_exception_params[pi] = exc_params[pi];
            env.pending_exception_function_owners[pi] = exc_owners[pi];
        }
        return error.UncaughtException;
    }
}

/// A 128-bit operand of wide arithmetic: two i64 values, the high half on top.
fn popI128(env: *ExecEnv) TrapError!u128 {
    const hi: u64 = @bitCast(try env.popI64());
    const lo: u64 = @bitCast(try env.popI64());
    return @as(u128, hi) << 64 | lo;
}

fn pushI128(env: *ExecEnv, value: u128) TrapError!void {
    try env.pushI64(@bitCast(@as(u64, @truncate(value))));
    try env.pushI64(@bitCast(@as(u64, @truncate(value >> 64))));
}

fn executeMiscBulkTable(env: *ExecEnv, code: []const u8, start_ip: usize, sub_op: u32) TrapError!usize {
    @branchHint(.cold);
    @setRuntimeSafety(false);
    @setEvalBranchQuota(10000);
    var ip = start_ip;
    switch (sub_op) {
        8 => { // memory.init
            const data_idx = readU32(code, &ip);
            const mem_idx = readU32(code, &ip);
            const mem = env.module_inst.getMemory(mem_idx) orelse return error.OutOfBoundsMemoryAccess;
            const n: u32 = @bitCast(try env.popI32());
            const src: u32 = @bitCast(try env.popI32());
            const dst = try popMemAddr(env, mem_idx);
            const bytes = try dataElements(env.module_inst, data_idx, src, n, 1);
            if (!memInBounds(dst, n, mem.byteLen())) return error.OutOfBoundsMemoryAccess;
            @memcpy(mem.data[@intCast(dst)..][0..bytes.len], bytes);
        },
        9 => { // data.drop
            const data_idx = readU32(code, &ip);
            env.module_inst.dropDataSegment(data_idx);
        },
        10 => { // memory.copy
            const dst_mem_idx = readU32(code, &ip);
            const src_mem_idx = readU32(code, &ip);
            const dst_mem = env.module_inst.getMemory(dst_mem_idx) orelse return error.OutOfBoundsMemoryAccess;
            const src_mem = env.module_inst.getMemory(src_mem_idx) orelse return error.OutOfBoundsMemoryAccess;
            // The count has the smaller of the two address types.
            const n = try popMemAddr(env, if (src_mem.memory_type.is_memory64) dst_mem_idx else src_mem_idx);
            const src = try popMemAddr(env, src_mem_idx);
            const dst = try popMemAddr(env, dst_mem_idx);
            if (!memInBounds(dst, n, dst_mem.byteLen()) or !memInBounds(src, n, src_mem.byteLen())) {
                return error.OutOfBoundsMemoryAccess;
            }
            const d: usize = @intCast(dst);
            const s: usize = @intCast(src);
            const len: usize = @intCast(n);
            if (len == 0) return ip;
            if (dst_mem == src_mem) {
                if (d == s) return ip;
                @memmove(dst_mem.data[d .. d + len], src_mem.data[s .. s + len]);
            } else {
                @memcpy(dst_mem.data[d .. d + len], src_mem.data[s .. s + len]);
            }
        },
        11 => { // memory.fill
            const fill_mem_idx = readU32(code, &ip);
            const mem = env.module_inst.getMemory(fill_mem_idx) orelse return error.OutOfBoundsMemoryAccess;
            const is_64 = mem.memory_type.is_memory64;
            const n: u64 = if (is_64) @bitCast(try env.popI64()) else @as(u64, @as(u32, @bitCast(try env.popI32())));
            const val: u8 = @truncate(@as(u32, @bitCast(try env.popI32())));
            const dst: u64 = if (is_64) @bitCast(try env.popI64()) else @as(u64, @as(u32, @bitCast(try env.popI32())));
            if (!memInBounds(dst, n, mem.byteLen())) return error.OutOfBoundsMemoryAccess;
            const d: usize = @intCast(dst);
            const len: usize = @intCast(n);
            if (len == 0) return ip;
            @memset(mem.data[d .. d + len], val);
        },
        12 => { // table.init
            const elem_idx = readU32(code, &ip);
            const table_idx = readU32(code, &ip);
            const table = if (table_idx < env.module_inst.tables.len) env.module_inst.tables[table_idx] else return error.OutOfBoundsTableAccess;
            const n: u32 = @bitCast(try env.popI32());
            const s: u32 = @bitCast(try env.popI32());
            const d: u32 = try popTableIdx(env, table);
            env.module_inst.lockState();
            defer env.module_inst.unlockState();
            const values = try elementValues(env.module_inst, elem_idx);
            table.lock();
            defer table.unlock();
            if (@as(u64, s) + n > values.len or @as(u64, d) + n > table.elements.len) return error.OutOfBoundsTableAccess;
            for (table.elements[d..][0..n], values[s..][0..n]) |*element, value| element.* = types.TableElement.fromValue(value, env.module_inst);
        },
        13 => { // elem.drop
            const idx = readU32(code, &ip);
            env.module_inst.dropElementSegment(idx);
        },
        14 => { // table.copy
            const dst_table_idx = readU32(code, &ip);
            const src_table_idx = readU32(code, &ip);
            const dst_table = if (dst_table_idx < env.module_inst.tables.len) env.module_inst.tables[dst_table_idx] else return error.OutOfBoundsTableAccess;
            const src_table = if (src_table_idx < env.module_inst.tables.len) env.module_inst.tables[src_table_idx] else return error.OutOfBoundsTableAccess;
            const is_64 = dst_table.table_type.is_table64 and src_table.table_type.is_table64;
            const n: u32 = if (is_64) blk: {
                const v: u64 = @bitCast(try env.popI64());
                break :blk if (v > std.math.maxInt(u32)) return error.OutOfBoundsTableAccess else @as(u32, @intCast(v));
            } else @bitCast(try env.popI32());
            const s: u32 = try popTableIdx(env, src_table);
            const d: u32 = try popTableIdx(env, dst_table);
            if (src_table == dst_table) {
                src_table.lock();
                defer src_table.unlock();
                if (@as(u64, s) + n > src_table.elements.len or @as(u64, d) + n > src_table.elements.len)
                    return error.OutOfBoundsTableAccess;
                const dest = src_table.elements[d..][0..n];
                @memmove(dest, src_table.elements[s..][0..n]);
                if (src_table.initialization != null) {
                    for (dest) |*e| e.initialization_token = null;
                }
            } else {
                if (@as(u64, s) + n > src_table.elementCount() or
                    @as(u64, d) + n > dst_table.elementCount())
                    return error.OutOfBoundsTableAccess;
                for (0..n) |i_| {
                    const offset: u32 = @intCast(i_);
                    const value = src_table.getElement(s + offset) orelse
                        return error.OutOfBoundsTableAccess;
                    if (!dst_table.setElement(d + offset, value))
                        return error.OutOfBoundsTableAccess;
                }
            }
        },
        15 => { // table.grow
            const table_idx = readU32(code, &ip);
            const table = if (table_idx < env.module_inst.tables.len) env.module_inst.tables[table_idx] else {
                if (table_idx < env.module_inst.tables.len and env.module_inst.tables[table_idx].table_type.is_table64) try env.pushI64(-1) else try env.pushI32(-1);
                return ip;
            };
            const delta: u64 = if (table.table_type.is_table64) @bitCast(try env.popI64()) else @as(u32, @bitCast(try env.popI32()));
            const init_ref = try env.popStack();
            table.lock();
            defer table.unlock();
            const old_size: u32 = @intCast(table.elements.len);
            const new_size = old_size +| delta;
            if (new_size > std.math.maxInt(u32)) {
                if (table.table_type.is_table64) try env.pushI64(-1) else try env.pushI32(-1);
                return ip;
            }
            if (new_size > table.effectiveMaxElements()) {
                if (table.table_type.is_table64) try env.pushI64(-1) else try env.pushI32(-1);
                return ip;
            }
            const new_elems = env.module_inst.allocator.realloc(table.elements, @intCast(new_size)) catch {
                if (table.table_type.is_table64) try env.pushI64(-1) else try env.pushI32(-1);
                return ip;
            };
            const init_elem = types.TableElement.fromValue(init_ref.value, init_ref.function_owner orelse env.module_inst);
            for (new_elems[old_size..]) |*e| e.* = init_elem;
            table.elements = new_elems;
            if (table.table_type.is_table64) try env.pushI64(@as(i64, @intCast(old_size))) else try env.pushI32(@bitCast(old_size));
        },
        16 => { // table.size
            const table_idx = readU32(code, &ip);
            const table = if (table_idx < env.module_inst.tables.len) env.module_inst.tables[table_idx] else return error.OutOfBoundsTableAccess;
            const size = table.elementCount();
            if (table.table_type.is_table64) try env.pushI64(@intCast(size)) else try env.pushI32(@intCast(size));
        },
        17 => { // table.fill
            const table_idx = readU32(code, &ip);
            const table = if (table_idx < env.module_inst.tables.len) env.module_inst.tables[table_idx] else return error.OutOfBoundsTableAccess;
            const n: u32 = try popTableIdx(env, table);
            const val = try env.popStack();
            const offset: u32 = try popTableIdx(env, table);
            table.lock();
            defer table.unlock();
            if (@as(u64, offset) + n > table.elements.len) return error.OutOfBoundsTableAccess;
            const fill_elem = types.TableElement.fromValue(val.value, val.function_owner orelse env.module_inst);
            for (table.elements[offset..][0..n]) |*e| e.* = fill_elem;
        },
        else => return error.UnknownOpcode,
    }
    return ip;
}

fn executeGcPrefix(env: *ExecEnv, code: []const u8, start_ip: usize, labels: []Label, start_label_sp: u32) TrapError!CatchTargetState {
    @branchHint(.cold);
    @setRuntimeSafety(false);
    @setEvalBranchQuota(10000);
    var ip = start_ip;
    var label_sp = start_label_sp;
    const sub_op = readU32(code, &ip);
    switch (sub_op) {
        0x1C => { // ref.i31: [i32] -> [i31ref]
            const val = try env.popI32();
            const i31_val: u32 = @as(u32, @bitCast(val)) & 0x7FFF_FFFF;
            try env.push(.{ .i31ref = i31_val });
        },
        0x1D => { // i31.get_s: [i31ref] -> [i32]
            const ref = try env.pop();
            const raw = switch (ref) {
                .funcref, .nonfuncref, .i31ref, .anyref, .eqref => |r| r orelse return error.Unreachable,
                else => return error.Unreachable,
            };
            const signed: i32 = if (raw & 0x4000_0000 != 0)
                @bitCast(raw | 0x8000_0000)
            else
                @bitCast(raw & 0x7FFF_FFFF);
            try env.pushI32(signed);
        },
        0x1E => { // i31.get_u: [i31ref] -> [i32]
            const ref = try env.pop();
            const raw = switch (ref) {
                .funcref, .nonfuncref, .i31ref, .anyref, .eqref => |r| r orelse return error.Unreachable,
                else => return error.Unreachable,
            };
            try env.pushI32(@bitCast(raw & 0x7FFF_FFFF));
        },
        0x1A => try env.push(try externToAny(env.module_inst, try env.pop())), // any.convert_extern
        0x1B => try env.push(try anyToExtern(env.module_inst, try env.pop())), // extern.convert_any
        0x14, 0x15 => { // ref.test, ref.test_nullable: [ref] -> [i32]
            const target = readHeapType(code, &ip);
            const ref = try env.pop();
            const is_null = switch (ref) {
                .funcref, .nonfuncref, .i31ref, .anyref, .eqref, .structref, .arrayref, .nullref => |r| r == null,
                .externref, .nonexternref => |r| r == null,
                .exnref => |r| r == null,
                else => true,
            };
            if (is_null) {
                try env.pushI32(if (sub_op == 0x15) @as(i32, 1) else @as(i32, 0));
            } else {
                try env.pushI32(refTestMatch(ref, target, env.module_inst));
            }
        },
        0x16, 0x17 => { // ref.cast, ref.cast_nullable
            const target = readHeapType(code, &ip);
            const ref = try env.pop();
            const is_null = switch (ref) {
                .funcref, .nonfuncref, .i31ref, .anyref, .eqref, .structref, .arrayref, .nullref => |r| r == null,
                .externref, .nonexternref => |r| r == null,
                else => true,
            };
            if (is_null) {
                if (sub_op == 0x16) return error.Unreachable;
            } else {
                if (refTestMatch(ref, target, env.module_inst) == 0) return error.Unreachable;
            }
            try env.push(ref);
        },
        0x00 => try gcStructNew(env, readU32(code, &ip), false),
        0x01 => try gcStructNew(env, readU32(code, &ip), true),
        0x02, 0x03, 0x04 => {
            const ti = readU32(code, &ip);
            const fi = readU32(code, &ip);
            try gcStructGet(env, ti, fi, sub_op);
        },
        0x05 => {
            const ti = readU32(code, &ip);
            const fi = readU32(code, &ip);
            try gcStructSet(env, ti, fi);
        },
        0x06 => try gcArrayNew(env, readU32(code, &ip)),
        0x07 => try gcArrayNewDefault(env, readU32(code, &ip)),
        0x08 => {
            const ti = readU32(code, &ip);
            const n = readU32(code, &ip);
            try gcArrayNewFixed(env, ti, n);
        },
        0x09 => {
            const ti = readU32(code, &ip);
            const di = readU32(code, &ip);
            try gcArrayNewData(env, ti, di);
        },
        0x0A => {
            const ti = readU32(code, &ip);
            const ei = readU32(code, &ip);
            try gcArrayNewElem(env, ti, ei);
        },
        0x0B, 0x0C, 0x0D => try gcArrayGet(env, readU32(code, &ip), sub_op),
        0x0E => try gcArraySet(env, readU32(code, &ip)),
        0x0F => {
            const ref = try env.pop();
            const oi = switch (ref) {
                .arrayref, .anyref, .eqref, .structref => |r| r orelse return error.Unreachable,
                else => return error.Unreachable,
            };
            const obj = getGcObject(env.module_inst, oi) orelse return error.Unreachable;
            try env.pushI32(@intCast(obj.fields.len));
        },
        0x10 => {
            _ = readU32(code, &ip);
            try gcArrayFill(env);
        },
        0x11 => {
            _ = readU32(code, &ip);
            _ = readU32(code, &ip);
            try gcArrayCopy(env);
        },
        0x12 => {
            const ti = readU32(code, &ip);
            const di = readU32(code, &ip);
            try gcArrayInitData(env, ti, di);
        },
        0x13 => {
            _ = readU32(code, &ip); // type
            try gcArrayInitElem(env, readU32(code, &ip));
        },
        0x18, 0x19 => {
            try handleBrOnCast(env, sub_op, code, &ip, labels, &label_sp);
        },
        else => return error.UnknownOpcode,
    }
    return .{ .ip = ip, .label_sp = label_sp };
}

fn executeAtomicPrefix(env: *ExecEnv, code: []const u8, start_ip: usize, sub_op: u32) TrapError!usize {
    @setRuntimeSafety(false);
    @setEvalBranchQuota(10000);
    var ip = start_ip;
    switch (sub_op) {
        0x03 => { // atomic.fence
            _ = readU32(code, &ip);
            platform.memoryFenceSeqCst();
        },
        // atomic loads
        0x10 => try atomicLoad(env, code, &ip, u32, u32, 4),
        0x11 => try atomicLoad64(env, code, &ip, u64, 8),
        0x12 => try atomicLoad(env, code, &ip, u8, u32, 1),
        0x13 => try atomicLoad(env, code, &ip, u16, u32, 2),
        0x14 => try atomicLoad64(env, code, &ip, u8, 1),
        0x15 => try atomicLoad64(env, code, &ip, u16, 2),
        0x16 => try atomicLoad64(env, code, &ip, u32, 4),
        // atomic stores
        0x17 => try atomicStore(env, code, &ip, u32, 4),
        0x18 => try atomicStore64(env, code, &ip, u64, 8),
        0x19 => try atomicStore(env, code, &ip, u8, 1),
        0x1A => try atomicStore(env, code, &ip, u16, 2),
        0x1B => try atomicStore64(env, code, &ip, u8, 1),
        0x1C => try atomicStore64(env, code, &ip, u16, 2),
        0x1D => try atomicStore64(env, code, &ip, u32, 4),
        // RMW add
        0x1E => try atomicRmw(env, code, &ip, u32, 4, .Add),
        0x1F => try atomicRmw64(env, code, &ip, u64, 8, .Add),
        0x20 => try atomicRmw(env, code, &ip, u8, 1, .Add),
        0x21 => try atomicRmw(env, code, &ip, u16, 2, .Add),
        0x22 => try atomicRmw64(env, code, &ip, u8, 1, .Add),
        0x23 => try atomicRmw64(env, code, &ip, u16, 2, .Add),
        0x24 => try atomicRmw64(env, code, &ip, u32, 4, .Add),
        // RMW sub
        0x25 => try atomicRmw(env, code, &ip, u32, 4, .Sub),
        0x26 => try atomicRmw64(env, code, &ip, u64, 8, .Sub),
        0x27 => try atomicRmw(env, code, &ip, u8, 1, .Sub),
        0x28 => try atomicRmw(env, code, &ip, u16, 2, .Sub),
        0x29 => try atomicRmw64(env, code, &ip, u8, 1, .Sub),
        0x2A => try atomicRmw64(env, code, &ip, u16, 2, .Sub),
        0x2B => try atomicRmw64(env, code, &ip, u32, 4, .Sub),
        // RMW and
        0x2C => try atomicRmw(env, code, &ip, u32, 4, .And),
        0x2D => try atomicRmw64(env, code, &ip, u64, 8, .And),
        0x2E => try atomicRmw(env, code, &ip, u8, 1, .And),
        0x2F => try atomicRmw(env, code, &ip, u16, 2, .And),
        0x30 => try atomicRmw64(env, code, &ip, u8, 1, .And),
        0x31 => try atomicRmw64(env, code, &ip, u16, 2, .And),
        0x32 => try atomicRmw64(env, code, &ip, u32, 4, .And),
        // RMW or
        0x33 => try atomicRmw(env, code, &ip, u32, 4, .Or),
        0x34 => try atomicRmw64(env, code, &ip, u64, 8, .Or),
        0x35 => try atomicRmw(env, code, &ip, u8, 1, .Or),
        0x36 => try atomicRmw(env, code, &ip, u16, 2, .Or),
        0x37 => try atomicRmw64(env, code, &ip, u8, 1, .Or),
        0x38 => try atomicRmw64(env, code, &ip, u16, 2, .Or),
        0x39 => try atomicRmw64(env, code, &ip, u32, 4, .Or),
        // RMW xor
        0x3A => try atomicRmw(env, code, &ip, u32, 4, .Xor),
        0x3B => try atomicRmw64(env, code, &ip, u64, 8, .Xor),
        0x3C => try atomicRmw(env, code, &ip, u8, 1, .Xor),
        0x3D => try atomicRmw(env, code, &ip, u16, 2, .Xor),
        0x3E => try atomicRmw64(env, code, &ip, u8, 1, .Xor),
        0x3F => try atomicRmw64(env, code, &ip, u16, 2, .Xor),
        0x40 => try atomicRmw64(env, code, &ip, u32, 4, .Xor),
        // RMW xchg
        0x41 => try atomicRmw(env, code, &ip, u32, 4, .Xchg),
        0x42 => try atomicRmw64(env, code, &ip, u64, 8, .Xchg),
        0x43 => try atomicRmw(env, code, &ip, u8, 1, .Xchg),
        0x44 => try atomicRmw(env, code, &ip, u16, 2, .Xchg),
        0x45 => try atomicRmw64(env, code, &ip, u8, 1, .Xchg),
        0x46 => try atomicRmw64(env, code, &ip, u16, 2, .Xchg),
        0x47 => try atomicRmw64(env, code, &ip, u32, 4, .Xchg),
        // RMW cmpxchg
        0x48 => try atomicCmpxchg(env, code, &ip, u32, 4),
        0x49 => try atomicCmpxchg64(env, code, &ip, u64, 8),
        0x4A => try atomicCmpxchg(env, code, &ip, u8, 1),
        0x4B => try atomicCmpxchg(env, code, &ip, u16, 2),
        0x4C => try atomicCmpxchg64(env, code, &ip, u8, 1),
        0x4D => try atomicCmpxchg64(env, code, &ip, u16, 2),
        0x4E => try atomicCmpxchg64(env, code, &ip, u32, 4),
        // wait/notify
        0x00 => { // memory.atomic.notify
            const ma = readMemarg(code, &ip);
            const count: u32 = @bitCast(try env.popI32());
            const at = try popAtomicAddr(env, ma, 4);
            const mem = at.mem;
            const woken = mem.notify(@intCast(at.addr), count) catch |err| switch (err) {
                error.NotShared => 0,
                error.OutOfBounds => return error.OutOfBoundsMemoryAccess,
                error.Unaligned => return error.UnalignedAtomicAccess,
                error.InvalidAddress,
                error.InvalidArgument,
                error.Unsupported,
                error.SystemFailure,
                => return error.OutOfBoundsMemoryAccess,
            };
            try env.pushI32(@bitCast(woken));
        },
        0x01 => { // memory.atomic.wait32
            const ma = readMemarg(code, &ip);
            const timeout = try env.popI64();
            const expected = try env.popI32();
            const at = try popAtomicAddr(env, ma, 4);
            const mem = at.mem;
            if (env.cancel_flag) |flag| {
                if (flag.load(.acquire) != 0) return error.ThreadCancelled;
            }
            if (env.threadManager()) |tm| {
                if (tm.isTerminating()) return error.ThreadCancelled;
            }
            const result = mem.wait32Cancellable(
                @intCast(at.addr),
                @bitCast(expected),
                timeout,
                if (env.threadManager()) |tm|
                    tm.cancellationForContext(&env.thread_context)
                else
                    null,
            ) catch |err| switch (err) {
                error.NotShared => return error.ExpectedSharedMemory,
                error.OutOfBounds => return error.OutOfBoundsMemoryAccess,
                error.Unaligned => return error.UnalignedAtomicAccess,
                error.InvalidAddress,
                error.InvalidArgument,
                error.Unsupported,
                error.SystemFailure,
                => return error.OutOfBoundsMemoryAccess,
            };
            switch (result) {
                .notified, .not_equal, .timed_out => try env.pushI32(@intCast(@backingInt(result))),
                .cancelled, .closed => return error.ThreadCancelled,
            }
        },
        0x02 => { // memory.atomic.wait64
            const ma = readMemarg(code, &ip);
            const timeout = try env.popI64();
            const expected = try env.popI64();
            const at = try popAtomicAddr(env, ma, 8);
            const mem = at.mem;
            if (env.cancel_flag) |flag| {
                if (flag.load(.acquire) != 0) return error.ThreadCancelled;
            }
            if (env.threadManager()) |tm| {
                if (tm.isTerminating()) return error.ThreadCancelled;
            }
            const result = mem.wait64Cancellable(
                @intCast(at.addr),
                @bitCast(expected),
                timeout,
                if (env.threadManager()) |tm|
                    tm.cancellationForContext(&env.thread_context)
                else
                    null,
            ) catch |err| switch (err) {
                error.NotShared => return error.ExpectedSharedMemory,
                error.OutOfBounds => return error.OutOfBoundsMemoryAccess,
                error.Unaligned => return error.UnalignedAtomicAccess,
                error.InvalidAddress,
                error.InvalidArgument,
                error.Unsupported,
                error.SystemFailure,
                => return error.OutOfBoundsMemoryAccess,
            };
            switch (result) {
                .notified, .not_equal, .timed_out => try env.pushI32(@intCast(@backingInt(result))),
                .cancelled, .closed => return error.ThreadCancelled,
            }
        },
        else => return error.UnknownOpcode,
    }
    return ip;
}

// ── Atomic operation helpers ─────────────────────────────────────────────

const builtin = @import("builtin");

// On 32-bit targets (e.g. wasm32), 64-bit atomic operations are not
// supported by the hardware. Fall back to non-atomic access since the
// interpreter is single-threaded within a wasm instance.
const has_64bit_atomics = @bitSizeOf(usize) >= 64;

inline fn doAtomicLoad(comptime T: type, ptr: *const T) T {
    if (@bitSizeOf(T) <= 32 or has_64bit_atomics)
        return @atomicLoad(T, ptr, .seq_cst)
    else
        return ptr.*;
}

inline fn doAtomicStore(comptime T: type, ptr: *T, val: T) void {
    if (@bitSizeOf(T) <= 32 or has_64bit_atomics)
        @atomicStore(T, ptr, val, .seq_cst)
    else
        ptr.* = val;
}

inline fn doAtomicRmw(comptime T: type, ptr: *T, comptime op: std.builtin.AtomicRmwOp, val: T) T {
    if (@bitSizeOf(T) <= 32 or has_64bit_atomics) {
        return @atomicRmw(T, ptr, op, val, .seq_cst);
    } else {
        const old = ptr.*;
        ptr.* = switch (op) {
            .Add => old +% val,
            .Sub => old -% val,
            .And => old & val,
            .Or => old | val,
            .Xor => old ^ val,
            .Xchg => val,
            else => old,
        };
        return old;
    }
}

inline fn doAtomicCmpxchg(comptime T: type, ptr: *T, expected: T, replacement: T) ?T {
    if (@bitSizeOf(T) <= 32 or has_64bit_atomics) {
        return @cmpxchgStrong(T, ptr, expected, replacement, .seq_cst, .seq_cst);
    } else {
        const old = ptr.*;
        if (old == expected) {
            ptr.* = replacement;
            return null;
        }
        return old;
    }
}

/// Pop the address of an atomic access. A misaligned one traps as such even if
/// it is out of bounds.
inline fn popAtomicAddr(env: *ExecEnv, ma: Memarg, comptime size: u32) TrapError!ResolvedMem {
    const base = try popMemAddr(env, ma.mem_idx);
    if ((base +% ma.offset) % size != 0) return error.UnalignedAtomicAccess;
    const addr = base +| ma.offset;
    const mem = env.module_inst.getMemory(ma.mem_idx) orelse return error.OutOfBoundsMemoryAccess;
    if (!memInBounds(addr, size, mem.byteLen())) return error.OutOfBoundsMemoryAccess;
    return .{ .mem = mem, .addr = addr };
}

inline fn getAtomicAddr(env: *ExecEnv, code: []const u8, ip: *usize, comptime size: u32) !struct { ptr: [*]u8, addr: usize } {
    const at = try popAtomicAddr(env, readMemarg(code, ip), size);
    return .{ .ptr = at.mem.data.ptr + @as(usize, @intCast(at.addr)), .addr = @intCast(at.addr) };
}

inline fn atomicLoad(env: *ExecEnv, code: []const u8, ip: *usize, comptime T: type, comptime R: type, comptime size: u32) !void {
    const a = try getAtomicAddr(env, code, ip, size);
    const ptr: *const T = @ptrCast(@alignCast(a.ptr));
    const val = doAtomicLoad(T, ptr);
    try env.pushI32(@bitCast(@as(R, val)));
}

inline fn atomicLoad64(env: *ExecEnv, code: []const u8, ip: *usize, comptime T: type, comptime size: u32) !void {
    const a = try getAtomicAddr(env, code, ip, size);
    const ptr: *const T = @ptrCast(@alignCast(a.ptr));
    const val = doAtomicLoad(T, ptr);
    try env.pushI64(@bitCast(@as(u64, val)));
}

inline fn atomicStore(env: *ExecEnv, code: []const u8, ip: *usize, comptime T: type, comptime size: u32) !void {
    const ma = readMemarg(code, ip);
    const val: T = @truncate(@as(u32, @bitCast(try env.popI32())));
    const at = try popAtomicAddr(env, ma, size);
    const ptr: *T = @ptrCast(@alignCast(at.mem.data.ptr + @as(usize, @intCast(at.addr))));
    doAtomicStore(T, ptr, val);
}

inline fn atomicStore64(env: *ExecEnv, code: []const u8, ip: *usize, comptime T: type, comptime size: u32) !void {
    const ma = readMemarg(code, ip);
    const val: T = @truncate(@as(u64, @bitCast(try env.popI64())));
    const at = try popAtomicAddr(env, ma, size);
    const ptr: *T = @ptrCast(@alignCast(at.mem.data.ptr + @as(usize, @intCast(at.addr))));
    doAtomicStore(T, ptr, val);
}

inline fn atomicRmw(env: *ExecEnv, code: []const u8, ip: *usize, comptime T: type, comptime size: u32, comptime op: std.builtin.AtomicRmwOp) !void {
    const ma = readMemarg(code, ip);
    const val: T = @truncate(@as(u32, @bitCast(try env.popI32())));
    const at = try popAtomicAddr(env, ma, size);
    const ptr: *T = @ptrCast(@alignCast(at.mem.data.ptr + @as(usize, @intCast(at.addr))));
    const old = doAtomicRmw(T, ptr, op, val);
    try env.pushI32(@bitCast(@as(u32, old)));
}

inline fn atomicRmw64(env: *ExecEnv, code: []const u8, ip: *usize, comptime T: type, comptime size: u32, comptime op: std.builtin.AtomicRmwOp) !void {
    const ma = readMemarg(code, ip);
    const val: T = @truncate(@as(u64, @bitCast(try env.popI64())));
    const at = try popAtomicAddr(env, ma, size);
    const ptr: *T = @ptrCast(@alignCast(at.mem.data.ptr + @as(usize, @intCast(at.addr))));
    const old = doAtomicRmw(T, ptr, op, val);
    try env.pushI64(@bitCast(@as(u64, old)));
}

inline fn atomicCmpxchg(env: *ExecEnv, code: []const u8, ip: *usize, comptime T: type, comptime size: u32) !void {
    const ma = readMemarg(code, ip);
    const replacement: T = @truncate(@as(u32, @bitCast(try env.popI32())));
    const expected: T = @truncate(@as(u32, @bitCast(try env.popI32())));
    const at = try popAtomicAddr(env, ma, size);
    const ptr: *T = @ptrCast(@alignCast(at.mem.data.ptr + @as(usize, @intCast(at.addr))));
    const result = doAtomicCmpxchg(T, ptr, expected, replacement);
    const old: u32 = if (result) |v| v else expected;
    try env.pushI32(@bitCast(old));
}

inline fn atomicCmpxchg64(env: *ExecEnv, code: []const u8, ip: *usize, comptime T: type, comptime size: u32) !void {
    const ma = readMemarg(code, ip);
    const replacement: T = @truncate(@as(u64, @bitCast(try env.popI64())));
    const expected: T = @truncate(@as(u64, @bitCast(try env.popI64())));
    const at = try popAtomicAddr(env, ma, size);
    const ptr: *T = @ptrCast(@alignCast(at.mem.data.ptr + @as(usize, @intCast(at.addr))));
    const result = doAtomicCmpxchg(T, ptr, expected, replacement);
    const old: u64 = if (result) |v| v else expected;
    try env.pushI64(@bitCast(old));
}

// ── Tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

/// Helper: run bytecode directly via dispatchLoop, returning stack top.
fn runCode(code: []const u8) !i32 {
    const alloc = testing.allocator;
    // Minimal module/instance for testing
    var dummy_module = types.WasmModule{};
    var memories = [_]*types.MemoryInstance{};
    var globals = [_]*types.GlobalInstance{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &memories,
        .tables = &.{},
        .globals = &globals,
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);

    // Push a dummy frame so locals/currentFrame works
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });

    var dummy_target: u32 = 0;
    _ = try dispatchLoop(&env, code, &dummy_target);
    return env.popI32();
}

fn runCodeExpectTrap(code: []const u8, expected: TrapError) !void {
    const result = runCode(code);
    try testing.expectError(expected, result);
}

test "interp: memInBounds rejects wrapping ranges" {
    // Ordinary in-bounds and out-of-bounds cases.
    try testing.expect(memInBounds(0, 4, 8));
    try testing.expect(memInBounds(4, 4, 8));
    try testing.expect(!memInBounds(5, 4, 8));
    try testing.expect(!memInBounds(0, 9, 8));
    try testing.expect(memInBounds(8, 0, 8));

    // The regression this helper exists for: memory64 gives wasm full
    // 64-bit offsets and memarg offsets are folded in with wrapping
    // addition, so `offset + len` can wrap to a small value and pass a
    // naive `offset + len > limit` check. The dispatch loop runs with
    // runtime safety disabled, so the wrap is silent and the subsequent
    // slice reads/writes out of bounds.
    const near_max: u64 = std.math.maxInt(u64) - 3;
    // near_max + 12 wraps to exactly 8, so the naive `offset + len > limit`
    // check reads `8 > 8` — false — and wrongly admits the access.
    try testing.expectEqual(@as(u64, 8), near_max +% @as(u64, 12));
    try testing.expect(!memInBounds(near_max, 12, 8));
    try testing.expect(!memInBounds(std.math.maxInt(u64), 1, 65536));
}

test "interp: dispatch fuel exhaustion reports OutOfFuel" {
    const alloc = testing.allocator;
    var inst = types.ModuleInstance{
        .module = &.{},
        .memories = &.{},
        .tables = &.{},
        .globals = &.{},
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &inst,
        .operand_stack = try alloc.alloc(types.Value, 16),
        .call_stack = try alloc.alloc(CallFrame, 16),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);

    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });
    var dummy_target: u32 = 0;
    var fuel = FuelBudget{ .remaining = 1 };
    try testing.expectError(error.OutOfFuel, dispatchLoopWithFuel(&env, &.{ 0x41, 42, 0x0B }, &dummy_target, &fuel));
}

test "interp: i32.const" {
    // i32.const 42; end
    const result = try runCode(&.{ 0x41, 42, 0x0B });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: i32.const negative" {
    // i32.const -1 (LEB128: 0x7F); end
    const result = try runCode(&.{ 0x41, 0x7F, 0x0B });
    try testing.expectEqual(@as(i32, -1), result);
}

test "interp: i32.add" {
    // i32.const 3; i32.const 4; i32.add; end
    const result = try runCode(&.{ 0x41, 3, 0x41, 4, 0x6A, 0x0B });
    try testing.expectEqual(@as(i32, 7), result);
}

test "interp: i32.sub" {
    const result = try runCode(&.{ 0x41, 10, 0x41, 3, 0x6B, 0x0B });
    try testing.expectEqual(@as(i32, 7), result);
}

test "interp: i32.mul" {
    const result = try runCode(&.{ 0x41, 6, 0x41, 7, 0x6C, 0x0B });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: i32.div_s" {
    const result = try runCode(&.{ 0x41, 10, 0x41, 3, 0x6D, 0x0B });
    try testing.expectEqual(@as(i32, 3), result);
}

test "interp: i32.div_u by zero traps" {
    try runCodeExpectTrap(&.{ 0x41, 1, 0x41, 0, 0x6E, 0x0B }, error.IntegerDivisionByZero);
}

test "interp: i32.eqz true" {
    const result = try runCode(&.{ 0x41, 0, 0x45, 0x0B });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: i32.eqz false" {
    const result = try runCode(&.{ 0x41, 5, 0x45, 0x0B });
    try testing.expectEqual(@as(i32, 0), result);
}

test "interp: unreachable traps" {
    try runCodeExpectTrap(&.{0x00}, error.Unreachable);
}

test "interp: drop" {
    // i32.const 50; i32.const 42; drop; end  → 50
    // Note: 50 = 0x32, bit6 clear so no sign-extend issue
    const result = try runCode(&.{ 0x41, 50, 0x41, 42, 0x1A, 0x0B });
    try testing.expectEqual(@as(i32, 50), result);
}

test "interp: select true" {
    // i32.const 10; i32.const 20; i32.const 1; select; end  → 10
    const result = try runCode(&.{ 0x41, 10, 0x41, 20, 0x41, 1, 0x1B, 0x0B });
    try testing.expectEqual(@as(i32, 10), result);
}

test "interp: select false" {
    // i32.const 10; i32.const 20; i32.const 0; select; end  → 20
    const result = try runCode(&.{ 0x41, 10, 0x41, 20, 0x41, 0, 0x1B, 0x0B });
    try testing.expectEqual(@as(i32, 20), result);
}

test "interp: i32.and/or/xor" {
    // 0xFF & 0x0F = 0x0F  (255 as signed LEB128 = 0xFF, 0x01)
    const and_result = try runCode(&.{ 0x41, 0xFF, 0x01, 0x41, 0x0F, 0x71, 0x0B });
    try testing.expectEqual(@as(i32, 0x0F), and_result);
}

test "interp: nop" {
    const result = try runCode(&.{ 0x41, 42, 0x01, 0x0B });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: i32.div_s traps on overflow" {
    // INT32_MIN / -1 overflows.
    // INT32_MIN as signed LEB128: 0x80, 0x80, 0x80, 0x80, 0x78
    // -1 as signed LEB128: 0x7F
    try runCodeExpectTrap(&.{
        0x41, 0x80, 0x80, 0x80, 0x80, 0x78, // i32.const -2147483648
        0x41, 0x7F, // i32.const -1
        0x6D, // i32.div_s
    }, error.IntegerOverflow);
}

test "interp: local.get and local.set" {
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &.{},
        .tables = &.{},
        .globals = &.{},
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);

    // Reserve 2 locals on the stack and push a frame.
    try env.pushI32(0); // local 0
    try env.pushI32(0); // local 1
    try env.pushFrame(.{
        .func_idx = 0,
        .ip = 0,
        .stack_base = 0,
        .local_count = 2,
        .return_arity = 0,
        .prev_sp = 2,
    });

    // i32.const 42; local.set 1; local.get 1; end
    var dummy_target: u32 = 0;
    _ = try dispatchLoop(&env, &.{
        0x41, 42, // i32.const 42
        0x21, 1, // local.set 1
        0x20, 1, // local.get 1
        0x0B, // end
    }, &dummy_target);

    _ = try env.popFrame();
    try testing.expectEqual(@as(i32, 42), try env.popI32());
}

test "interp: i32.rem_s" {
    // 10 % 3 = 1
    const result = try runCode(&.{ 0x41, 10, 0x41, 3, 0x6F, 0x0B });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: i32.rem_u traps on zero" {
    try runCodeExpectTrap(&.{ 0x41, 10, 0x41, 0, 0x70, 0x0B }, error.IntegerDivisionByZero);
}

test "interp: i32.shl" {
    // 1 << 4 = 16
    const result = try runCode(&.{ 0x41, 1, 0x41, 4, 0x74, 0x0B });
    try testing.expectEqual(@as(i32, 16), result);
}

test "interp: unknown opcode traps" {
    // 0xE7 is a truly unknown opcode (not assigned in the spec)
    try runCodeExpectTrap(&.{0xE7}, error.UnknownOpcode);
}

test "LEB128: readI32 decodes -129 correctly" {
    // -129 as signed LEB128 = 0xFF, 0x7E
    var ip: usize = 0;
    const code = [_]u8{ 0xFF, 0x7E };
    try testing.expectEqual(@as(i32, -129), readI32(&code, &ip));
    try testing.expectEqual(@as(usize, 2), ip);
}

test "LEB128: readI32 decodes INT32_MIN correctly" {
    // -2147483648 as signed LEB128 = 0x80, 0x80, 0x80, 0x80, 0x78
    var ip: usize = 0;
    const code = [_]u8{ 0x80, 0x80, 0x80, 0x80, 0x78 };
    try testing.expectEqual(@as(i32, -2147483648), readI32(&code, &ip));
}

test "LEB128: readU32 single byte" {
    var ip: usize = 0;
    const code = [_]u8{42};
    try testing.expectEqual(@as(u32, 42), readU32(&code, &ip));
    try testing.expectEqual(@as(usize, 1), ip);
}

test "LEB128: readU32 multi-byte 128" {
    var ip: usize = 0;
    const code = [_]u8{ 0x80, 0x01 };
    try testing.expectEqual(@as(u32, 128), readU32(&code, &ip));
}

test "LEB128: readI64 single byte" {
    var ip: usize = 0;
    const code = [_]u8{0x01};
    try testing.expectEqual(@as(i64, 1), readI64(&code, &ip));
}

test "LEB128: readI64 negative" {
    var ip: usize = 0;
    // -1 as signed LEB128 i64 = 0x7F
    const code = [_]u8{0x7F};
    try testing.expectEqual(@as(i64, -1), readI64(&code, &ip));
}

// ── Control flow tests ──────────────────────────────────────────────────

test "interp: simple block" {
    // (block (result i32) (i32.const 42) end) end
    const result = try runCode(&.{
        0x02, 0x7F, // block (result i32)
        0x41, 42, //   i32.const 42
        0x0B, //   end (block)
        0x0B, //   end (function)
    });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: block with br skips remaining code" {
    // (block (result i32) (i32.const 42) (br 0) (i32.const 99) end) end
    const result = try runCode(&.{
        0x02, 0x7F, // block (result i32)
        0x41, 42, //   i32.const 42
        0x0C, 0x00, // br 0
        0x41, 99, //   i32.const 99 (unreachable)
        0x0B, //   end (block)
        0x0B, //   end (function)
    });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: loop with br_if counts down" {
    // A loop that counts from 10 down to 0:
    //   (local i32)
    //   local.set 0 = 10
    //   (block (loop
    //     local.get 0
    //     i32.eqz
    //     br_if 1        ;; if counter == 0, break to outer block
    //     local.get 0
    //     i32.const 1
    //     i32.sub
    //     local.set 0
    //     br 0            ;; continue loop
    //   ))
    //   local.get 0
    //   end
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &.{},
        .tables = &.{},
        .globals = &.{},
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);

    // One local (counter), initialized to 0 on the stack
    try env.pushI32(0);
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 1, .return_arity = 1, .prev_sp = 1 });

    const code = [_]u8{
        0x41, 10, //   i32.const 10
        0x21, 0, //   local.set 0
        0x02, 0x40, // block (void)
        0x03, 0x40, //   loop (void)
        0x20, 0, //     local.get 0
        0x45, //     i32.eqz
        0x0D, 0x01, //   br_if 1  (break to outer block)
        0x20, 0, //     local.get 0
        0x41, 1, //     i32.const 1
        0x6B, //     i32.sub
        0x21, 0, //     local.set 0
        0x0C, 0x00, //   br 0  (continue loop)
        0x0B, //   end (loop)
        0x0B, //   end (block)
        0x20, 0, //   local.get 0
        0x0B, //   end (function)
    };

    {
        var dummy_target: u32 = 0;
        _ = try dispatchLoop(&env, &code, &dummy_target);
    }
    _ = try env.popFrame();
    const result = try env.popI32();
    try testing.expectEqual(@as(i32, 0), result);
}

test "interp: if true branch" {
    // (if (result i32) (i32.const 1) (then (i32.const 10)) (else (i32.const 20))) end
    const result = try runCode(&.{
        0x41, 1, //   i32.const 1 (condition)
        0x04, 0x7F, // if (result i32)
        0x41, 10, //   i32.const 10
        0x05, //   else
        0x41, 20, //   i32.const 20
        0x0B, //   end (if)
        0x0B, //   end (function)
    });
    try testing.expectEqual(@as(i32, 10), result);
}

test "interp: if false branch" {
    // Same as above but condition is 0 → else branch
    const result = try runCode(&.{
        0x41, 0, //   i32.const 0 (condition)
        0x04, 0x7F, // if (result i32)
        0x41, 10, //   i32.const 10
        0x05, //   else
        0x41, 20, //   i32.const 20
        0x0B, //   end (if)
        0x0B, //   end (function)
    });
    try testing.expectEqual(@as(i32, 20), result);
}

test "interp: if without else (true)" {
    // Push 42, if true -> drop 42, push 55. Result = 55.
    const result = try runCode(&.{
        0x41, 42, //   i32.const 42
        0x41, 1, //   i32.const 1 (condition)
        0x04, 0x40, // if (void)
        0x1A, //     drop (drops 42)
        0x41, 55, //   i32.const 55
        0x0B, //   end (if)
        0x0B, //   end (function)
    });
    try testing.expectEqual(@as(i32, 55), result);
}

test "interp: if without else (false)" {
    // (i32.const 42) (if (i32.const 0) (then (drop) (i32.const 99))) end → 42
    const result = try runCode(&.{
        0x41, 42, //   i32.const 42
        0x41, 0, //   i32.const 0 (condition)
        0x04, 0x40, // if (void)
        0x1A, //     drop
        0x41, 99, //   i32.const 99
        0x0B, //   end (if)
        0x0B, //   end (function)
    });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: nested blocks with br 1 skips outer" {
    // (block (result i32)
    //   (block (result i32)
    //     (i32.const 42)
    //     (br 1)            ;; branch to outer block, carrying 42
    //     (i32.const 99)    ;; unreachable
    //   )
    //   (i32.const 77)      ;; unreachable (br 1 skips past outer end)
    // ) end
    const result = try runCode(&.{
        0x02, 0x7F, // block (result i32) — outer
        0x02, 0x7F, //   block (result i32) — inner
        0x41, 42, //     i32.const 42
        0x0C, 0x01, //   br 1 (to outer)
        0x41, 99, //     i32.const 99 (unreachable)
        0x0B, //   end (inner)
        0x41, 77, //   i32.const 77 (unreachable)
        0x0B, //   end (outer)
        0x0B, //   end (function)
    });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: call another function" {
    const alloc = testing.allocator;

    // Function 0 (called): returns i32.const 42
    const callee_code = [_]u8{
        0x41, 42, // i32.const 42
        0x0B, //   end
    };
    const callee_type = types.FuncType{ .params = &.{}, .results = &.{.i32} };
    var functions = [_]types.WasmFunction{
        .{
            .type_idx = 0,
            .func_type = callee_type,
            .local_count = 0,
            .locals = &.{},
            .code = &callee_code,
        },
    };
    var func_types = [_]types.FuncType{callee_type};
    var dummy_module = types.WasmModule{
        .functions = &functions,
        .types = &func_types,
    };
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &.{},
        .tables = &.{},
        .globals = &.{},
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);

    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });

    // Caller code: call 0; end
    const caller_code = [_]u8{
        0x10, 0x00, // call 0
        0x0B, //       end
    };
    {
        var dummy_target: u32 = 0;
        _ = try dispatchLoop(&env, &caller_code, &dummy_target);
    }
    _ = try env.popFrame();
    const result = try env.popI32();
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: br_table dispatch" {
    // Uses void blocks + a local to track which branch was taken.
    // (local $r i32)
    // (block $L2 (block $L1 (block $L0
    //   br_table $L0 $L1 $L2 <idx>
    // ) i32.const 10; local.set 0; br 1)
    //   i32.const 20; local.set 0; br 0)
    // local.get 0; end

    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &.{},
        .tables = &.{},
        .globals = &.{},
        .allocator = alloc,
    };

    // Helper to run the br_table test with a given index byte
    const T = struct {
        fn run(inst: *types.ModuleInstance, idx_byte: u8) !i32 {
            var env = ExecEnv{
                .module_inst = inst,
                .operand_stack = try testing.allocator.alloc(types.Value, 256),
                .call_stack = try testing.allocator.alloc(CallFrame, 64),
                .label_stack = try testing.allocator.alloc(Label, exec_env_mod.label_stack_capacity),
                .allocator = testing.allocator,
            };
            defer testing.allocator.free(env.operand_stack);
            defer testing.allocator.free(env.call_stack);
            defer testing.allocator.free(env.label_stack);

            try env.pushI32(0); // local 0 (result)
            try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 1, .return_arity = 1, .prev_sp = 1 });

            const code = [_]u8{
                0x02, 0x40, // block (void) — L2
                0x02, 0x40, //   block (void) — L1
                0x02, 0x40, //     block (void) — L0
                0x41, idx_byte, // i32.const <idx>
                0x0E, //       br_table
                0x02, //         count=2
                0x00, 0x01, 0x02, // labels: 0, 1, default=2
                // Unreachable after br_table, but block scanners still must
                // skip the atomic subopcode and memarg.
                0x41, 0x00, 0x41,
                0x00, 0x41, 0x01,
                0xFE, 0x48, 0x02, 0x00, // i32.atomic.rmw.cmpxchg
                0x1A, // drop
                0x0B, //     end L0
                0x41, 10, //   i32.const 10
                0x21, 0x00, // local.set 0
                0x0C, 0x01, // br 1 (to L2)
                0x0B, //   end L1
                0x41, 20, //   i32.const 20
                0x21, 0x00, // local.set 0
                0x0C, 0x00, // br 0 (to L2)
                0x0B, //   end L2
                0x20, 0x00, // local.get 0
                0x0B, //   end (function)
            };

            {
                var dummy_target: u32 = 0;
                _ = try dispatchLoop(&env, &code, &dummy_target);
            }
            _ = try env.popFrame();
            return env.popI32();
        }
    };

    // idx=0 → br to L0 → falls through to "i32.const 10; local.set; br" → 10
    try testing.expectEqual(@as(i32, 10), try T.run(&dummy_inst, 0));
    // idx=1 → br to L1 → falls through to "i32.const 20; local.set; br" → 20
    try testing.expectEqual(@as(i32, 20), try T.run(&dummy_inst, 1));
    // idx=2 (default) → br to L2 → local stays 0
    try testing.expectEqual(@as(i32, 0), try T.run(&dummy_inst, 2));
    // idx=50 (out of range → default) → br to L2 → local stays 0
    try testing.expectEqual(@as(i32, 0), try T.run(&dummy_inst, 50));
}

// ── Helpers for i64/f32/f64 tests ────────────────────────────────────────

fn runCodeI64(code: []const u8) !i64 {
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    var memories = [_]*types.MemoryInstance{};
    var globals = [_]*types.GlobalInstance{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &memories,
        .tables = &.{},
        .globals = &globals,
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });
    {
        var dummy_target: u32 = 0;
        _ = try dispatchLoop(&env, code, &dummy_target);
    }
    return env.popI64();
}

fn runCodeF32(code: []const u8) !f32 {
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    var memories = [_]*types.MemoryInstance{};
    var globals = [_]*types.GlobalInstance{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &memories,
        .tables = &.{},
        .globals = &globals,
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });
    {
        var dummy_target: u32 = 0;
        _ = try dispatchLoop(&env, code, &dummy_target);
    }
    return env.popF32();
}

fn runCodeF64(code: []const u8) !f64 {
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    var memories = [_]*types.MemoryInstance{};
    var globals = [_]*types.GlobalInstance{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &memories,
        .tables = &.{},
        .globals = &globals,
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });
    {
        var dummy_target: u32 = 0;
        _ = try dispatchLoop(&env, code, &dummy_target);
    }
    return env.popF64();
}

fn runCodeExpectTrapAny(code: []const u8, expected: TrapError) !void {
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    var memories = [_]*types.MemoryInstance{};
    var globals = [_]*types.GlobalInstance{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &memories,
        .tables = &.{},
        .globals = &globals,
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });
    var dummy_target: u32 = 0;
    const result = dispatchLoop(&env, code, &dummy_target);
    try testing.expectError(expected, result);
}

// ── i64 tests ──

test "interp: i64.add" {
    // i64.const 3; i64.const 4; i64.add; end
    const result = try runCodeI64(&.{ 0x42, 3, 0x42, 4, 0x7C, 0x0B });
    try testing.expectEqual(@as(i64, 7), result);
}

test "interp: i64.sub" {
    const result = try runCodeI64(&.{ 0x42, 10, 0x42, 3, 0x7D, 0x0B });
    try testing.expectEqual(@as(i64, 7), result);
}

test "interp: i64.mul" {
    const result = try runCodeI64(&.{ 0x42, 6, 0x42, 7, 0x7E, 0x0B });
    try testing.expectEqual(@as(i64, 42), result);
}

test "interp: i64.div_s by zero traps" {
    try runCodeExpectTrapAny(&.{ 0x42, 1, 0x42, 0, 0x7F, 0x0B }, error.IntegerDivisionByZero);
}

test "interp: i64.div_u by zero traps" {
    try runCodeExpectTrapAny(&.{ 0x42, 1, 0x42, 0, 0x80, 0x0B }, error.IntegerDivisionByZero);
}

test "interp: i64.eqz true" {
    // i64.const 0; i64.eqz; end → 1 (as i32)
    const result = try runCode(&.{ 0x42, 0, 0x50, 0x0B });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: i64.eqz false" {
    const result = try runCode(&.{ 0x42, 5, 0x50, 0x0B });
    try testing.expectEqual(@as(i32, 0), result);
}

test "interp: i64.eq" {
    // i64.const 42; i64.const 42; i64.eq; end → 1
    const result = try runCode(&.{ 0x42, 42, 0x42, 42, 0x51, 0x0B });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: i64.lt_s" {
    // i64.const -1 (0x7F); i64.const 1; i64.lt_s; end → 1
    const result = try runCode(&.{ 0x42, 0x7F, 0x42, 1, 0x53, 0x0B });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: i64.gt_u" {
    // i64.const -1 (0x7F as LEB128 sign-extends to max u64); i64.const 1; i64.gt_u → 1
    const result = try runCode(&.{ 0x42, 0x7F, 0x42, 1, 0x56, 0x0B });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: i64.clz" {
    // i64.const 1; i64.clz; end → 63
    const result = try runCodeI64(&.{ 0x42, 1, 0x79, 0x0B });
    try testing.expectEqual(@as(i64, 63), result);
}

// ── f32 tests ──

test "interp: f32.add" {
    // f32.const 1.0; f32.const 2.0; f32.add; end
    // 1.0f = 0x3F800000 LE: 00 00 80 3F
    // 2.0f = 0x40000000 LE: 00 00 00 40
    const result = try runCodeF32(&.{
        0x43, 0x00, 0x00, 0x80, 0x3F, // f32.const 1.0
        0x43, 0x00, 0x00, 0x00, 0x40, // f32.const 2.0
        0x92, // f32.add
        0x0B, // end
    });
    try testing.expectApproxEqAbs(@as(f32, 3.0), result, 0.001);
}

test "interp: f32.sub" {
    const result = try runCodeF32(&.{
        0x43, 0x00, 0x00, 0x20, 0x41, // f32.const 10.0
        0x43, 0x00, 0x00, 0x80, 0x40, // f32.const 4.0
        0x93, // f32.sub
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f32, 6.0), result, 0.001);
}

test "interp: f32.mul" {
    const result = try runCodeF32(&.{
        0x43, 0x00, 0x00, 0x40, 0x40, // f32.const 3.0
        0x43, 0x00, 0x00, 0x80, 0x40, // f32.const 4.0
        0x94, // f32.mul
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f32, 12.0), result, 0.001);
}

test "interp: f32.div" {
    const result = try runCodeF32(&.{
        0x43, 0x00, 0x00, 0x20, 0x41, // f32.const 10.0
        0x43, 0x00, 0x00, 0x00, 0x40, // f32.const 2.0
        0x95, // f32.div
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f32, 5.0), result, 0.001);
}

test "interp: f32.eq" {
    const result = try runCode(&.{
        0x43, 0x00, 0x00, 0x80, 0x3F, // f32.const 1.0
        0x43, 0x00, 0x00, 0x80, 0x3F, // f32.const 1.0
        0x5B, // f32.eq
        0x0B,
    });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: f32.ne" {
    const result = try runCode(&.{
        0x43, 0x00, 0x00, 0x80, 0x3F, // f32.const 1.0
        0x43, 0x00, 0x00, 0x00, 0x40, // f32.const 2.0
        0x5C, // f32.ne
        0x0B,
    });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: f32.lt" {
    const result = try runCode(&.{
        0x43, 0x00, 0x00, 0x80, 0x3F, // f32.const 1.0
        0x43, 0x00, 0x00, 0x00, 0x40, // f32.const 2.0
        0x5D, // f32.lt
        0x0B,
    });
    try testing.expectEqual(@as(i32, 1), result);
}

// ── f64 tests ──

test "interp: f64.add" {
    // 1.0 as f64 LE = 0x3FF0000000000000 → 00 00 00 00 00 00 F0 3F
    // 2.0 as f64 LE = 0x4000000000000000 → 00 00 00 00 00 00 00 40
    const result = try runCodeF64(&.{
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x3F, // f64.const 1.0
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, // f64.const 2.0
        0xA0, // f64.add
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, 3.0), result, 0.001);
}

test "interp: f64.sub" {
    // 10.0 f64 LE: 00 00 00 00 00 00 24 40
    // 4.0 f64 LE: 00 00 00 00 00 00 10 40
    const result = try runCodeF64(&.{
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x24, 0x40, // f64.const 10.0
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x40, // f64.const 4.0
        0xA1, // f64.sub
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, 6.0), result, 0.001);
}

test "interp: f64.mul" {
    // 3.0 f64 LE: 00 00 00 00 00 00 08 40
    // 4.0 f64 LE: 00 00 00 00 00 00 10 40
    const result = try runCodeF64(&.{
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x40, // f64.const 3.0
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x40, // f64.const 4.0
        0xA2, // f64.mul
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, 12.0), result, 0.001);
}

test "interp: f64.div" {
    const result = try runCodeF64(&.{
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x24, 0x40, // f64.const 10.0
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, // f64.const 2.0
        0xA3, // f64.div
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, 5.0), result, 0.001);
}

test "interp: f64.sqrt" {
    // 9.0 f64 LE: 00 00 00 00 00 00 22 40
    const result = try runCodeF64(&.{
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x22, 0x40, // f64.const 9.0
        0x9F, // f64.sqrt
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, 3.0), result, 0.001);
}

test "interp: f64.abs" {
    // -5.0 f64 LE: 00 00 00 00 00 00 14 C0
    const result = try runCodeF64(&.{
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14, 0xC0, // f64.const -5.0
        0x99, // f64.abs
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, 5.0), result, 0.001);
}

test "interp: f64.neg" {
    // 5.0 f64 LE: 00 00 00 00 00 00 14 40
    const result = try runCodeF64(&.{
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14, 0x40, // f64.const 5.0
        0x9A, // f64.neg
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, -5.0), result, 0.001);
}

// ── Conversion tests ──

test "interp: i64.extend_i32_s" {
    // i32.const -1 (0x7F); i64.extend_i32_s; end → -1 as i64
    const result = try runCodeI64(&.{ 0x41, 0x7F, 0xAC, 0x0B });
    try testing.expectEqual(@as(i64, -1), result);
}

test "interp: i64.extend_i32_u" {
    // i32.const -1 (0x7F); i64.extend_i32_u; end → 0xFFFFFFFF as i64
    const result = try runCodeI64(&.{ 0x41, 0x7F, 0xAD, 0x0B });
    try testing.expectEqual(@as(i64, 0xFFFFFFFF), result);
}

test "interp: i32.wrap_i64" {
    // i64.const 0x1_0000_0001 (LEB128); i32.wrap_i64; end → 1
    // 0x1_0000_0001 = 4294967297
    // LEB128: 0x81 0x80 0x80 0x80 0x10
    const result = try runCode(&.{
        0x42, 0x81, 0x80, 0x80, 0x80, 0x10, // i64.const 4294967297
        0xA7, // i32.wrap_i64
        0x0B,
    });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: f32_reinterpret_i32 and i32_reinterpret_f32 roundtrip" {
    // i32.const 42; f32.reinterpret_i32; i32.reinterpret_f32; end → 42
    const result = try runCode(&.{
        0x41, 42, // i32.const 42
        0xBE, // f32.reinterpret_i32
        0xBC, // i32.reinterpret_f32
        0x0B,
    });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: f64_reinterpret_i64 and i64_reinterpret_f64 roundtrip" {
    // i64.const 42; f64.reinterpret_i64; i64.reinterpret_f64; end → 42
    const result = try runCodeI64(&.{
        0x42, 42, // i64.const 42
        0xBF, // f64.reinterpret_i64
        0xBD, // i64.reinterpret_f64
        0x0B,
    });
    try testing.expectEqual(@as(i64, 42), result);
}

test "interp: i32_trunc_f32_s NaN traps" {
    // f32.const NaN; i32.trunc_f32_s → InvalidConversionToInteger
    // NaN f32 LE: 00 00 C0 7F
    try runCodeExpectTrapAny(&.{
        0x43, 0x00, 0x00, 0xC0, 0x7F, // f32.const NaN
        0xA8, // i32.trunc_f32_s
        0x0B,
    }, error.InvalidConversionToInteger);
}

test "interp: f32.convert_i32_s" {
    // i32.const -3; f32.convert_i32_s → -3.0
    const result = try runCodeF32(&.{
        0x41, 0x7D, // i32.const -3 (LEB128)
        0xB2, // f32.convert_i32_s
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f32, -3.0), result, 0.001);
}

test "interp: f64.convert_i32_u" {
    // i32.const 100 (LEB128: 0xE4, 0x00); f64.convert_i32_u → 100.0
    const result = try runCodeF64(&.{
        0x41, 0xE4, 0x00, // i32.const 100
        0xB8, // f64.convert_i32_u
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, 100.0), result, 0.001);
}

test "interp: f64.promote_f32" {
    // f32.const 1.5; f64.promote_f32 → 1.5
    // 1.5f = 0x3FC00000 LE: 00 00 C0 3F
    const result = try runCodeF64(&.{
        0x43, 0x00, 0x00, 0xC0, 0x3F, // f32.const 1.5
        0xBB, // f64.promote_f32
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, 1.5), result, 0.001);
}

test "interp: f32.demote_f64" {
    // f64.const 1.5; f32.demote_f64 → 1.5
    // 1.5 f64 LE: 00 00 00 00 00 00 F8 3F
    const result = try runCodeF32(&.{
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF8, 0x3F, // f64.const 1.5
        0xB6, // f32.demote_f64
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f32, 1.5), result, 0.001);
}

// ── Memory-aware test helpers ──

fn runCodeWithMem(code: []const u8) !i32 {
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    const mem_data = try alloc.alloc(u8, types.MemoryInstance.page_size);
    @memset(mem_data, 0);
    var mem_inst = types.MemoryInstance{
        .memory_type = .{ .limits = .{ .min = 1, .max = 4 } },
        .data = mem_data,
        .current_pages = 1,
        .max_pages = 4,
    };
    defer alloc.free(mem_inst.data);
    var mem_ptrs = [_]*types.MemoryInstance{&mem_inst};
    var globals = [_]*types.GlobalInstance{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &mem_ptrs,
        .tables = &.{},
        .globals = &globals,
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });
    {
        var dummy_target: u32 = 0;
        _ = try dispatchLoop(&env, code, &dummy_target);
    }
    return env.popI32();
}

fn runCodeWithMemI64(code: []const u8) !i64 {
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    const mem_data = try alloc.alloc(u8, types.MemoryInstance.page_size);
    @memset(mem_data, 0);
    var mem_inst = types.MemoryInstance{
        .memory_type = .{ .limits = .{ .min = 1, .max = 4 } },
        .data = mem_data,
        .current_pages = 1,
        .max_pages = 4,
    };
    defer alloc.free(mem_inst.data);
    var mem_ptrs = [_]*types.MemoryInstance{&mem_inst};
    var globals = [_]*types.GlobalInstance{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &mem_ptrs,
        .tables = &.{},
        .globals = &globals,
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });
    {
        var dummy_target: u32 = 0;
        _ = try dispatchLoop(&env, code, &dummy_target);
    }
    return env.popI64();
}

fn runCodeWithMemF32(code: []const u8) !f32 {
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    const mem_data = try alloc.alloc(u8, types.MemoryInstance.page_size);
    @memset(mem_data, 0);
    var mem_inst = types.MemoryInstance{
        .memory_type = .{ .limits = .{ .min = 1, .max = 4 } },
        .data = mem_data,
        .current_pages = 1,
        .max_pages = 4,
    };
    defer alloc.free(mem_inst.data);
    var mem_ptrs = [_]*types.MemoryInstance{&mem_inst};
    var globals = [_]*types.GlobalInstance{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &mem_ptrs,
        .tables = &.{},
        .globals = &globals,
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });
    {
        var dummy_target: u32 = 0;
        _ = try dispatchLoop(&env, code, &dummy_target);
    }
    return env.popF32();
}

fn runCodeWithMemF64(code: []const u8) !f64 {
    const alloc = testing.allocator;
    var dummy_module = types.WasmModule{};
    const mem_data = try alloc.alloc(u8, types.MemoryInstance.page_size);
    @memset(mem_data, 0);
    var mem_inst = types.MemoryInstance{
        .memory_type = .{ .limits = .{ .min = 1, .max = 4 } },
        .data = mem_data,
        .current_pages = 1,
        .max_pages = 4,
    };
    defer alloc.free(mem_inst.data);
    var mem_ptrs = [_]*types.MemoryInstance{&mem_inst};
    var globals = [_]*types.GlobalInstance{};
    var dummy_inst = types.ModuleInstance{
        .module = &dummy_module,
        .memories = &mem_ptrs,
        .tables = &.{},
        .globals = &globals,
        .allocator = alloc,
    };
    var env = ExecEnv{
        .module_inst = &dummy_inst,
        .operand_stack = try alloc.alloc(types.Value, 256),
        .call_stack = try alloc.alloc(CallFrame, 64),
        .label_stack = try alloc.alloc(Label, exec_env_mod.label_stack_capacity),
        .allocator = alloc,
    };
    defer alloc.free(env.operand_stack);
    defer alloc.free(env.call_stack);
    defer alloc.free(env.label_stack);
    try env.pushFrame(.{ .func_idx = 0, .ip = 0, .stack_base = 0, .local_count = 0, .return_arity = 1, .prev_sp = 0 });
    {
        var dummy_target: u32 = 0;
        _ = try dispatchLoop(&env, code, &dummy_target);
    }
    return env.popF64();
}

// ── Memory opcode tests ──

test "interp: memory.size on 1-page memory" {
    // memory.size (0x3F) with mem index 0x00; end → 1
    const result = try runCodeWithMem(&.{ 0x3F, 0x00, 0x0B });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: memory.grow returns old page count" {
    // i32.const 1; memory.grow 0x00; end → 1 (old pages)
    // Then memory.size → 2
    // We test grow returns old=1 first:
    const result = try runCodeWithMem(&.{
        0x41, 1, // i32.const 1
        0x40, 0x00, // memory.grow
        0x0B,
    });
    try testing.expectEqual(@as(i32, 1), result);
}

test "interp: memory.grow then memory.size" {
    // i32.const 1; memory.grow; drop; memory.size; end → 2
    const result = try runCodeWithMem(&.{
        0x41, 1, // i32.const 1
        0x40, 0x00, // memory.grow
        0x1A, // drop
        0x3F, 0x00, // memory.size
        0x0B,
    });
    try testing.expectEqual(@as(i32, 2), result);
}

test "interp: memory.grow beyond max returns -1" {
    // max_pages=4, current=1, grow by 10 → -1
    const result = try runCodeWithMem(&.{
        0x41, 10, // i32.const 10
        0x40, 0x00, // memory.grow
        0x0B,
    });
    try testing.expectEqual(@as(i32, -1), result);
}

// ── Atomic opcode tests ──

test "interp: i32.atomic.store + i32.atomic.load" {
    // Store 42 at address 0, then load it back
    const result = try runCodeWithMem(&.{
        0x41, 0x00, // i32.const 0 (addr)
        0x41, 42, // i32.const 42 (value)
        0xFE, 0x17, 0x02, 0x00, // i32.atomic.store align=2 offset=0
        0x41, 0x00, // i32.const 0 (addr)
        0xFE, 0x10, 0x02, 0x00, // i32.atomic.load align=2 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: i32.atomic.rmw.add" {
    // Store 10 at addr 0, then add 5, returns old value (10)
    const result = try runCodeWithMem(&.{
        0x41, 0x00, // i32.const 0 (addr)
        0x41, 10, // i32.const 10
        0xFE, 0x17, 0x02, 0x00, // i32.atomic.store align=2 offset=0
        0x41, 0x00, // i32.const 0 (addr)
        0x41, 5, // i32.const 5
        0xFE, 0x1E, 0x02, 0x00, // i32.atomic.rmw.add align=2 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i32, 10), result); // returns OLD value
}

test "interp: i32.atomic.rmw.add and i64.atomic.rmw.add fuse trailing drop" {
    const result = try runCodeWithMem(&.{
        0x41, 0x00, // i32.const 0 (addr)
        0x41, 10, // i32.const 10
        0xFE, 0x17, 0x02, 0x00, // i32.atomic.store align=2 offset=0
        0x41, 0x00, // i32.const 0 (addr)
        0x41, 5, // i32.const 5
        0xFE, 0x1E, 0x02, 0x00, // i32.atomic.rmw.add align=2 offset=0
        0x1A, // drop (fused)
        0x41, 0x08, // i32.const 8 (addr)
        0x42, 20, // i64.const 20
        0xFE, 0x18, 0x03, 0x00, // i64.atomic.store align=3 offset=0
        0x41, 0x08, // i32.const 8 (addr)
        0x42, 7, // i64.const 7
        0xFE, 0x1F, 0x03, 0x00, // i64.atomic.rmw.add align=3 offset=0
        0x1A, // drop (fused)
        0x41, 0x00, // i32.const 0 (addr)
        0xFE, 0x10, 0x02, 0x00, // i32.atomic.load align=2 offset=0
        0x41, 0x08, // i32.const 8 (addr)
        0xFE, 0x11, 0x03, 0x00, // i64.atomic.load align=3 offset=0
        0xA7, // i32.wrap_i64
        0x6A, // i32.add (15 + 27 = 42)
        0x0B,
    });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: i32.atomic.rmw.cmpxchg success" {
    // Store 10 at addr 0, cmpxchg(expected=10, replacement=20) → returns old (10)
    const result = try runCodeWithMem(&.{
        0x41, 0x00, // i32.const 0 (addr)
        0x41, 10, // i32.const 10
        0xFE, 0x17, 0x02, 0x00, // i32.atomic.store align=2 offset=0
        0x41, 0x00, // i32.const 0 (addr)
        0x41, 10, // i32.const 10 (expected)
        0x41, 20, // i32.const 20 (replacement)
        0xFE, 0x48, 0x02, 0x00, // i32.atomic.rmw.cmpxchg align=2 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i32, 10), result);
}

test "interp: atomic.fence executes a real barrier and does not disturb the stack" {
    // The fence has no value-level effect, so what this pins down is that it
    // decodes its reserved byte correctly and leaves the operand stack alone.
    // The barrier itself is exercised by the store-buffer litmus test on
    // `platform.memoryFenceSeqCst`, which is what this opcode now lowers to
    // (previously it was a no-op, diverging from the MFENCE / DMB ISH that
    // the AOT backends emit for the same instruction).
    //
    // 77 in signed LEB128 = 0xCD 0x00 (two bytes, since 77 > 63)
    const result = try runCode(&.{
        0xFE, 0x03, 0x00, // atomic.fence reserved=0
        0x41, 0xCD, 0x00, // i32.const 77
        0x0B,
    });
    try testing.expectEqual(@as(i32, 77), result);
}

test "interp: atomic.fence orders surrounding atomic memory accesses" {
    // Store, fence, load-back through the same address. The fence must not
    // swallow or reorder the store it separates from the load.
    const result = try runCodeWithMem(&.{
        0x41, 0x00, // i32.const 0 (addr)
        0x41, 42, // i32.const 42
        0xFE, 0x17, 0x02, 0x00, // i32.atomic.store align=2 offset=0
        0xFE, 0x03, 0x00, // atomic.fence reserved=0
        0x41, 0x00, // i32.const 0 (addr)
        0xFE, 0x10, 0x02, 0x00, // i32.atomic.load align=2 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i32, 42), result);
}

test "interp: i32.load8_s with 0xFF" {
    // store 0xFF at addr 0, load8_s → -1
    const result = try runCodeWithMem(&.{
        0x41, 0, // i32.const 0 (addr)
        0x41, 0xFF, 0x01, // i32.const 255
        0x3A, 0x00, 0x00, // i32.store8 align=0 offset=0
        0x41, 0, // i32.const 0 (addr)
        0x2C, 0x00, 0x00, // i32.load8_s align=0 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i32, -1), result);
}

test "interp: i32.load8_u with 0xFF" {
    // store 0xFF at addr 0, load8_u → 255
    const result = try runCodeWithMem(&.{
        0x41, 0, // i32.const 0 (addr)
        0x41, 0xFF, 0x01, // i32.const 255
        0x3A, 0x00, 0x00, // i32.store8 align=0 offset=0
        0x41, 0, // i32.const 0 (addr)
        0x2D, 0x00, 0x00, // i32.load8_u align=0 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i32, 255), result);
}

test "interp: i32.store16/load16_s/load16_u roundtrip" {
    // store 0xFFFE (-2 as i16) at addr 0 via store16, then load16_s → -2, load16_u → 65534
    // Test load16_s:
    const result_s = try runCodeWithMem(&.{
        0x41, 0, // i32.const 0 (addr)
        0x41, 0xFE, 0xFF, 0x03, // i32.const 0xFFFE (65534)
        0x3B, 0x01, 0x00, // i32.store16 align=1 offset=0
        0x41, 0, // i32.const 0
        0x2E, 0x01, 0x00, // i32.load16_s align=1 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i32, -2), result_s);

    // Test load16_u:
    const result_u = try runCodeWithMem(&.{
        0x41, 0, // i32.const 0 (addr)
        0x41, 0xFE, 0xFF, 0x03, // i32.const 0xFFFE (65534)
        0x3B, 0x01, 0x00, // i32.store16 align=1 offset=0
        0x41, 0, // i32.const 0
        0x2F, 0x01, 0x00, // i32.load16_u align=1 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i32, 65534), result_u);
}

test "interp: i64.store/load roundtrip" {
    // i64.const -1 (0x7F LEB128); i64.store at addr 0; i64.load → -1
    const result = try runCodeWithMemI64(&.{
        0x41, 0, // i32.const 0 (addr)
        0x42, 0x7F, // i64.const -1
        0x37, 0x03, 0x00, // i64.store align=3 offset=0
        0x41, 0, // i32.const 0 (addr)
        0x29, 0x03, 0x00, // i64.load align=3 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i64, -1), result);
}

test "interp: f32.store/load roundtrip" {
    // f32.const 3.14; f32.store at addr 0; f32.load from addr 0
    // 3.14f ≈ 0x4048F5C3 LE: C3 F5 48 40
    const result = try runCodeWithMemF32(&.{
        0x41, 0, // i32.const 0 (addr)
        0x43, 0xC3, 0xF5, 0x48, 0x40, // f32.const 3.14
        0x38, 0x02, 0x00, // f32.store align=2 offset=0
        0x41, 0, // i32.const 0 (addr)
        0x2A, 0x02, 0x00, // f32.load align=2 offset=0
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f32, 3.14), result, 0.001);
}

test "interp: f64.store/load roundtrip" {
    // f64.const 2.718281828; f64.store; f64.load
    // 2.718281828 f64 LE: 0x4005BF0A8B125769 → 69 57 12 8B 0A BF 05 40
    const result = try runCodeWithMemF64(&.{
        0x41, 0, // i32.const 0 (addr)
        0x44, 0x69, 0x57, 0x12, 0x8B, 0x0A, 0xBF, 0x05, 0x40, // f64.const 2.718281828
        0x39, 0x03, 0x00, // f64.store align=3 offset=0
        0x41, 0, // i32.const 0 (addr)
        0x2B, 0x03, 0x00, // f64.load align=3 offset=0
        0x0B,
    });
    try testing.expectApproxEqAbs(@as(f64, 2.718281828), result, 0.000001);
}

test "interp: i64.store8/load8_u roundtrip" {
    // i64.const 0x1FF (511); i64.store8 at addr 0 → stores 0xFF; i64.load8_u → 255
    const result = try runCodeWithMemI64(&.{
        0x41, 0, // i32.const 0 (addr)
        0x42, 0xFF, 0x03, // i64.const 511
        0x3C, 0x00, 0x00, // i64.store8 align=0 offset=0
        0x41, 0, // i32.const 0 (addr)
        0x31, 0x00, 0x00, // i64.load8_u align=0 offset=0
        0x0B,
    });
    try testing.expectEqual(@as(i64, 255), result);
}
