//! Function instances for `wasm.h`:
//! `wasm_func_new`, `wasm_func_new_with_env`, `wasm_func_type`,
//! `wasm_func_param_arity`, `wasm_func_result_arity`, `wasm_func_call`,
//! plus interpreter & AOT/JIT host-callback dispatch adapters.

const std = @import("std");
const config = @import("../../config.zig");
const core_types = @import("../../runtime/common/types.zig");
const ExecEnv = @import("../../runtime/common/exec_env.zig").ExecEnv;
const interp = @import("../../runtime/interpreter/interp.zig");
const aot_runtime = @import("../../runtime/aot/runtime.zig");
const host_trampolines = @import("../../runtime/aot/host_trampolines.zig");
const c = @import("c_types.zig");
const refs = @import("refs.zig");
const ty = @import("types.zig");
const engine = @import("engine.zig");
const externs = @import("externs.zig");
const instance_mod = @import("instance.zig");
const wasi_api = @import("wasi.zig");

const alloc = c.allocator;

// ---------------------------------------------------------------------------
// FuncObj
// ---------------------------------------------------------------------------

pub const FuncObj = struct {
    header: c.RefHeader,
    store: *engine.StoreObj,
    func_type: *ty.ExternTypeObj,
    variant: Variant,

    pub const HostData = struct {
        callback: ?c.WasmFuncCallback = null,
        callback_with_env: ?c.WasmFuncCallbackWithEnv = null,
        env: ?*anyopaque = null,
        finalizer: ?c.WasmFinalizer = null,
    };

    pub const WasiData = struct {
        wasi_instance: *wasi_api.WasiInstanceObj,
        field_name: []u8,
    };

    pub const ExportData = struct {
        instance: *instance_mod.InstanceObj,
        func_idx: u32,
    };

    pub const Variant = union(enum) {
        host: HostData,
        wasi: WasiData,
        interp_export: ExportData,
        aot_export: ExportData,
    };

    fn destroyHdr(hdr: *c.RefHeader) void {
        const self: *FuncObj = @fieldParentPtr("header", hdr);
        switch (self.variant) {
            .host => |h| {
                if (h.finalizer) |fin| fin(h.env);
            },
            .wasi => |w| {
                w.wasi_instance.release();
                if (w.field_name.len > 0) alloc().free(w.field_name);
            },
            .interp_export => |e| e.instance.header.release(),
            .aot_export => |e| e.instance.header.release(),
        }
        self.func_type.destroy();
        alloc().destroy(self);
    }

    fn identity(hdr: *const c.RefHeader) *const FuncObj {
        const self: *const FuncObj = @fieldParentPtr("header", hdr);
        return switch (self.variant) {
            .aot_export => |e| e.instance.aotFunctionImport(e.func_idx) orelse self,
            else => self,
        };
    }

    fn sameHdr(a_hdr: *const c.RefHeader, b_hdr: *const c.RefHeader) bool {
        const a = identity(a_hdr);
        const b = identity(b_hdr);
        if (a == b) return true;
        return switch (a.variant) {
            .interp_export => |ae| switch (b.variant) {
                .interp_export => |be| ae.instance == be.instance and ae.func_idx == be.func_idx,
                else => false,
            },
            .aot_export => |ae| switch (b.variant) {
                .aot_export => |be| ae.instance == be.instance and ae.func_idx == be.func_idx,
                else => false,
            },
            else => false,
        };
    }

    pub fn createHost(
        store: *engine.StoreObj,
        ft_copy: *ty.ExternTypeObj,
        host_data: HostData,
    ) ?*FuncObj {
        const obj = alloc().create(FuncObj) catch return null;
        obj.* = .{
            .header = c.RefHeader.init(.func, destroyHdr, sameHdr),
            .store = store,
            .func_type = ft_copy,
            .variant = .{ .host = host_data },
        };
        return obj;
    }

    pub fn createWasi(
        store: *engine.StoreObj,
        ft_copy: *ty.ExternTypeObj,
        wasi_inst: *wasi_api.WasiInstanceObj,
        field_name: []const u8,
    ) ?*FuncObj {
        const owned_name = alloc().dupe(u8, field_name) catch return null;
        const obj = alloc().create(FuncObj) catch {
            alloc().free(owned_name);
            return null;
        };
        wasi_inst.retain();
        obj.* = .{
            .header = c.RefHeader.init(.func, destroyHdr, sameHdr),
            .store = store,
            .func_type = ft_copy,
            .variant = .{ .wasi = .{
                .wasi_instance = wasi_inst,
                .field_name = owned_name,
            } },
        };
        return obj;
    }

    pub fn createInterpExport(
        store: *engine.StoreObj,
        ft_copy: *ty.ExternTypeObj,
        inst: *instance_mod.InstanceObj,
        func_idx: u32,
    ) ?*FuncObj {
        const obj = alloc().create(FuncObj) catch return null;
        inst.header.retain();
        obj.* = .{
            .header = c.RefHeader.init(.func, destroyHdr, sameHdr),
            .store = store,
            .func_type = ft_copy,
            .variant = .{ .interp_export = .{
                .instance = inst,
                .func_idx = func_idx,
            } },
        };
        return obj;
    }

    pub fn createAotExport(
        store: *engine.StoreObj,
        ft_copy: *ty.ExternTypeObj,
        inst: *instance_mod.InstanceObj,
        func_idx: u32,
    ) ?*FuncObj {
        const obj = alloc().create(FuncObj) catch return null;
        inst.header.retain();
        obj.* = .{
            .header = c.RefHeader.init(.func, destroyHdr, sameHdr),
            .store = store,
            .func_type = ft_copy,
            .variant = .{ .aot_export = .{
                .instance = inst,
                .func_idx = func_idx,
            } },
        };
        return obj;
    }

    pub fn fromC(ptr: ?*c.WasmFunc) ?*FuncObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromCConst(ptr: ?*const c.WasmFunc) ?*const FuncObj {
        return @ptrCast(@alignCast(ptr orelse return null));
    }

    pub fn fromRef(ptr: ?*c.WasmRef) ?*FuncObj {
        const hdr: *c.RefHeader = @ptrCast(@alignCast(ptr orelse return null));
        if (hdr.kind != .func) return null;
        return @fieldParentPtr("header", hdr);
    }

    pub fn fromExtern(ptr: ?*c.WasmExtern) ?*FuncObj {
        const hdr: *c.RefHeader = @ptrCast(@alignCast(ptr orelse return null));
        if (hdr.kind != .func) return null;
        return @fieldParentPtr("header", hdr);
    }

    pub fn ownerInstance(self: *const FuncObj) ?*instance_mod.InstanceObj {
        return switch (self.variant) {
            .interp_export => |e| e.instance,
            .aot_export => |e| e.instance,
            else => null,
        };
    }

    pub fn ownerAotInst(self: *const FuncObj) ?*aot_runtime.AotInstance {
        if (comptime !config.aot) return null;
        return switch (self.variant) {
            .aot_export => |e| e.instance.aot_inst,
            else => null,
        };
    }

    pub fn moduleFuncIndex(self: *const FuncObj) ?u32 {
        return switch (self.variant) {
            .interp_export => |e| e.func_idx,
            .aot_export => |e| e.func_idx,
            else => null,
        };
    }

    pub fn aotNativeAddr(self: *const FuncObj) ?usize {
        if (comptime !config.aot) return null;
        return switch (self.variant) {
            .aot_export => |e| blk: {
                const aot_inst = e.instance.aot_inst orelse break :blk null;
                if (e.func_idx < aot_inst.funcptrs.len and aot_inst.funcptrs[e.func_idx] != 0) {
                    break :blk aot_inst.funcptrs[e.func_idx];
                }
                if (aot_runtime.getFuncAddr(aot_inst, e.func_idx)) |ptr| {
                    break :blk @intFromPtr(ptr);
                }
                break :blk null;
            },
            else => null,
        };
    }

    pub fn aotSigId(self: *const FuncObj) u32 {
        if (comptime !config.aot) return 0;
        return switch (self.variant) {
            .aot_export => |e| blk: {
                const aot_inst = e.instance.aot_inst orelse break :blk 0;
                if (e.func_idx < aot_inst.func_sig_ids.len) {
                    break :blk aot_inst.func_sig_ids[e.func_idx];
                }
                break :blk 0;
            },
            else => 0,
        };
    }
};

// ---------------------------------------------------------------------------
// Trap message formatting helpers
// ---------------------------------------------------------------------------

pub fn trapMessageForInterpError(err: anyerror) []const u8 {
    return switch (err) {
        error.Unreachable => "wasm trap: unreachable",
        error.IntegerDivideByZero => "wasm trap: integer divide by zero",
        error.IntegerOverflow => "wasm trap: integer overflow",
        error.InvalidConversionToInteger => "wasm trap: invalid conversion to integer",
        error.OutOfBoundsMemoryAccess => "wasm trap: out of bounds memory access",
        error.CallStackExhausted => "wasm trap: call stack exhausted",
        error.IndirectCallTypeMismatch => "wasm trap: indirect call type mismatch",
        error.UndefinedElement => "wasm trap: undefined element",
        error.UninitializedElement => "wasm trap: uninitialized element",
        error.OutOfFuel => "wasm trap: fuel exhausted",
        error.NullReference => "wasm trap: null reference",
        error.OutOfBoundsTableAccess => "wasm trap: out of bounds table access",
        else => @errorName(err),
    };
}

pub fn trapMessageForAotError(reason: aot_runtime.TrapReason, err: anyerror) []const u8 {
    return switch (reason) {
        inline .unreachable_or_invalid_table_use,
        .integer_divide_by_zero,
        .integer_overflow,
        .invalid_conversion_to_integer,
        .stack_overflow,
        .host_import_failed,
        .unresolved_import,
        => |tag| "wasm trap: " ++ comptime aot_runtime.trapReasonText(tag),
        .out_of_bounds_memory => "wasm trap: out of bounds memory access",
        .unaligned_atomic => "wasm trap: unaligned atomic",
        .expected_shared_memory => "wasm trap: expected shared memory",
        .fuel_exhausted => "wasm trap: fuel exhausted",
        .timed_out => "wasm trap: execution timed out",
        .uncaught_exception => "wasm trap: uncaught exception",
        .unknown, .guest_exit => switch (err) {
            error.WasmTrap => "wasm trap",
            error.ArgCountMismatch => "argument count mismatch",
            error.InvalidArgType => "argument type mismatch",
            error.UnsupportedSignature => "unsupported function signature",
            else => @errorName(err),
        },
    };
}

// ---------------------------------------------------------------------------
// Core call implementation
// ---------------------------------------------------------------------------

pub fn callFuncObj(
    self: *const FuncObj,
    args_opt: ?*const c.WasmValVec,
    results_opt: ?*c.WasmValVec,
) ?*refs.TrapObj {
    const expected_params = self.func_type.payload.func.params.slice();
    const expected_results = self.func_type.payload.func.results.slice();

    const empty_args = c.WasmValVec{};
    const args_vec = args_opt orelse &empty_args;
    var empty_results = c.WasmValVec{};
    const results_vec = results_opt orelse &empty_results;

    if (args_vec.size != expected_params.len) {
        return refs.TrapObj.create("argument count mismatch");
    }
    if (results_vec.size < expected_results.len) {
        return refs.TrapObj.create("result buffer too small");
    }
    const arg_slice = args_vec.slice();
    for (arg_slice, expected_params) |arg, maybe_vt| {
        const vt = ty.ValTypeObj.fromCConst(maybe_vt) orelse return refs.TrapObj.create("invalid parameter type");
        if (arg.kind != vt.kind) {
            return refs.TrapObj.create("argument type mismatch");
        }
    }

    return switch (self.variant) {
        .host => |h| blk: {
            const trap_c: ?*c.WasmTrap = if (h.callback_with_env) |cb|
                cb(h.env, args_vec, results_vec)
            else if (h.callback) |cb|
                cb(args_vec, results_vec)
            else
                return refs.TrapObj.create("null host callback");
            break :blk refs.TrapObj.fromC(trap_c);
        },
        .wasi => refs.TrapObj.create("direct host invocation of WASI import is unsupported"),
        .interp_export => |exp| callInterpExport(self, exp, arg_slice, results_vec.sliceMut()[0..expected_results.len]),
        .aot_export => |exp| callAotExport(self, exp, arg_slice, results_vec.sliceMut()[0..expected_results.len]),
    };
}

fn callInterpExport(
    self: *const FuncObj,
    exp: FuncObj.ExportData,
    args: []const c.WasmVal,
    results_out: []c.WasmVal,
) ?*refs.TrapObj {
    if (comptime !config.interp) return refs.TrapObj.create("interpreter backend not enabled");
    const mod_inst = exp.instance.interp_inst orelse return refs.TrapObj.create("invalid interpreter instance");
    const func_type = mod_inst.module.getFuncType(exp.func_idx) orelse return refs.TrapObj.create("function not found");

    const env = ExecEnv.create(mod_inst, 4096, alloc()) catch return refs.TrapObj.create("out of memory");
    defer env.destroy();

    for (args, func_type.params, 0..) |arg, pt, idx| {
        if (pt.isFuncRef() and arg.of.ref != null and idx < func_type.param_tidxs.len) {
            const fn_arg = FuncObj.fromRef(arg.of.ref) orelse
                return refs.TrapObj.create("argument type mismatch");
            if (!externs.checkTypedFuncRefMatch(exp.instance, func_type.param_tidxs[idx], fn_arg)) {
                return refs.TrapObj.create("typed funcref signature mismatch");
            }
        }
        const cv = externs.wasmValToCore(self.store, arg, pt, exp.instance) orelse
            return refs.TrapObj.create("argument type or instance mismatch");
        env.push(cv) catch return refs.TrapObj.create("operand stack overflow");
    }

    // `fuel == 0` means unlimited (`null`); non-zero preserves full 64-bit fuel.
    const fuel: ?u64 = if (self.store.engine.cfg.fuel > 0) self.store.engine.cfg.fuel else null;

    if (refs.takePendingHostTrap()) |stale| stale.header.release();

    interp.executeFunctionWithOptions(env, exp.func_idx, .{ .fuel = fuel }) catch |err| {
        if (refs.takePendingHostTrap()) |host_trap| return host_trap;
        if (exp.instance.wasi_state) |ws| {
            if (ws.getExitCode()) |code| {
                self.store.recordWasiExitCode(code);
                var buf: [64]u8 = undefined;
                const msg = std.fmt.bufPrint(&buf, "wasi proc_exit({d})", .{code}) catch "wasi proc_exit";
                return refs.TrapObj.createWithFrame(msg, exp.instance.asC(), exp.func_idx);
            }
        }
        return refs.TrapObj.createWithFrame(trapMessageForInterpError(err), exp.instance.asC(), exp.func_idx);
    };

    var i: usize = func_type.results.len;
    while (i > 0) {
        i -= 1;
        const popped = env.pop() catch return refs.TrapObj.create("operand stack underflow");
        results_out[i] = externs.coreValToWasm(self.store, popped, mod_inst) orelse
            return refs.TrapObj.create("funcref result provenance unavailable");
    }
    return null;
}

fn callAotExport(
    self: *const FuncObj,
    exp: FuncObj.ExportData,
    args: []const c.WasmVal,
    results_out: []c.WasmVal,
) ?*refs.TrapObj {
    if (comptime !config.aot) return refs.TrapObj.create("AOT backend not enabled");
    const aot_inst = exp.instance.aot_inst orelse return refs.TrapObj.create("invalid AOT instance");
    const aot_ft = @import("module.zig").aotGetFuncType(aot_inst.module, exp.func_idx) orelse
        return refs.TrapObj.create("function not found");

    var core_args_buf: [16]core_types.Value = undefined;
    if (args.len > core_args_buf.len) return refs.TrapObj.create("too many arguments for AOT call");
    for (args, aot_ft.params, 0..) |arg, pt, i| {
        // Fail closed on non-null funcref arguments in AOT/JIT: `.cwasm` does
        // not carry per-param concrete typed-ref metadata for `call_ref`.
        if (pt.isFuncRef() and arg.of.ref != null) {
            return refs.TrapObj.create("non-null funcref arguments are unsupported in AOT/JIT");
        }
        core_args_buf[i] = externs.wasmValToCore(self.store, arg, pt, exp.instance) orelse
            return refs.TrapObj.create("argument type or instance mismatch");
    }

    if (refs.takePendingHostTrap()) |stale| stale.header.release();

    var scalar_buf: [aot_runtime.MaxScalarResults]aot_runtime.ScalarResult = undefined;
    const called = aot_runtime.callFuncScalar(
        aot_inst,
        exp.func_idx,
        aot_ft.params,
        aot_ft.results,
        core_args_buf[0..args.len],
        scalar_buf[0..aot_ft.results.len],
    ) catch |err| {
        if (refs.takePendingHostTrap()) |host_trap| return host_trap;
        if (exp.instance.wasi_state) |ws| {
            if (ws.getExitCode()) |code| {
                self.store.recordWasiExitCode(code);
                var buf: [64]u8 = undefined;
                const msg = std.fmt.bufPrint(&buf, "wasi proc_exit({d})", .{code}) catch "wasi proc_exit";
                return refs.TrapObj.createWithFrame(msg, exp.instance.asC(), exp.func_idx);
            }
        }
        const reason = aot_runtime.lastTrapReason(aot_inst);
        return refs.TrapObj.createWithFrame(trapMessageForAotError(reason, err), exp.instance.asC(), exp.func_idx);
    };

    for (called, 0..) |res, i| {
        results_out[i] = switch (res) {
            .void => .{},
            .i32 => |v| .{ .kind = @backingInt(c.WasmValKind.i32), .of = .{ .i32 = v } },
            .i64 => |v| .{ .kind = @backingInt(c.WasmValKind.i64), .of = .{ .i64 = v } },
            .f32 => |v| .{ .kind = @backingInt(c.WasmValKind.f32), .of = .{ .f32 = v } },
            .f64 => |v| .{ .kind = @backingInt(c.WasmValKind.f64), .of = .{ .f64 = v } },
            .externref => |h| .{
                .kind = @backingInt(c.WasmValKind.externref),
                .of = .{ .ref = if (h) |v| self.store.lookupExternRefCopy(@truncate(v)) else null },
            },
            .funcref => |funcref| externs.rawU64ToWasmVal(
                self.store,
                .funcref,
                funcref.raw,
                aot_inst,
            ) orelse return refs.TrapObj.create("unmapped AOT funcref result"),
        };
    }
    return null;
}

// ---------------------------------------------------------------------------
// Interpreter HostFnWithCtx adapter (bridges interpreter guest -> FuncObj)
// ---------------------------------------------------------------------------

pub fn interpHostCallbackAdapter(env_opaque: *anyopaque, ctx_opaque: ?*anyopaque) core_types.HostFnError!void {
    const env: *ExecEnv = @ptrCast(@alignCast(env_opaque));
    const fn_obj: *FuncObj = @ptrCast(@alignCast(ctx_opaque orelse return error.Trap));

    const param_vts = fn_obj.func_type.payload.func.params.slice();
    const result_vts = fn_obj.func_type.payload.func.results.slice();

    var stack_args: [16]c.WasmVal = undefined;
    var heap_args: ?[]c.WasmVal = null;
    defer if (heap_args) |ha| alloc().free(ha);
    const args_slice: []c.WasmVal = if (param_vts.len <= stack_args.len)
        stack_args[0..param_vts.len]
    else blk: {
        const ha = alloc().alloc(c.WasmVal, param_vts.len) catch return error.Trap;
        heap_args = ha;
        break :blk ha;
    };

    var stack_res: [16]c.WasmVal = undefined;
    var heap_res: ?[]c.WasmVal = null;
    defer if (heap_res) |hr| alloc().free(hr);
    const res_slice: []c.WasmVal = if (result_vts.len <= stack_res.len)
        stack_res[0..result_vts.len]
    else blk: {
        const hr = alloc().alloc(c.WasmVal, result_vts.len) catch return error.Trap;
        heap_res = hr;
        break :blk hr;
    };
    for (res_slice, result_vts) |*slot, maybe_vt| {
        const k = if (ty.ValTypeObj.fromCConst(maybe_vt)) |vt| vt.kind else @backingInt(c.WasmValKind.i32);
        slot.* = .{ .kind = k, .of = .{ .i64 = 0 } };
    }

    const caller_inst = fn_obj.store.findInterpInstance(env.module_inst);

    // Pop arguments in reverse order (LIFO operand stack).
    var i: usize = param_vts.len;
    while (i > 0) {
        i -= 1;
        const popped = env.pop() catch return error.StackUnderflow;
        args_slice[i] = externs.coreValToWasm(fn_obj.store, popped, env.module_inst) orelse
            return error.Trap;
    }
    defer for (args_slice) |*a| refs.wasm_val_delete(a);

    var args_vec = c.WasmValVec{
        .size = args_slice.len,
        .data = if (args_slice.len > 0) args_slice.ptr else null,
    };
    var res_vec = c.WasmValVec{
        .size = res_slice.len,
        .data = if (res_slice.len > 0) res_slice.ptr else null,
    };

    if (callFuncObj(fn_obj, &args_vec, &res_vec)) |trap| {
        refs.setPendingHostTrap(trap);
        return error.Trap;
    }

    // Push results onto operand stack and release any owned C ref wrappers.
    defer for (res_slice) |*r| refs.wasm_val_delete(r);
    for (res_slice, result_vts) |rval, maybe_vt| {
        const vt = ty.ValTypeObj.fromCConst(maybe_vt) orelse return error.Trap;
        const kind = c.WasmValKind.fromByte(vt.kind) orelse return error.Trap;
        const cv = externs.wasmValToCore(fn_obj.store, rval, kind.toCore(), caller_inst) orelse {
            refs.setPendingHostTrap(refs.TrapObj.create("incompatible funcref result from host callback"));
            return error.Trap;
        };
        env.push(cv) catch return error.StackOverflow;
    }
}

// ---------------------------------------------------------------------------
// AOT / JIT DirectCallback adapter (bridges AOT/JIT guest -> FuncObj)
// ---------------------------------------------------------------------------

fn aotHostDispatchCommon(
    ctx_opaque: *anyopaque,
    vmctx_addr: u64,
    raw_args: []const u64,
) host_trampolines.DispatchResult {
    const fn_obj: *FuncObj = @ptrCast(@alignCast(ctx_opaque));
    const param_vts = fn_obj.func_type.payload.func.params.slice();
    const result_vts = fn_obj.func_type.payload.func.results.slice();
    const source_aot: ?*aot_runtime.AotInstance = if (comptime config.aot) blk: {
        if (vmctx_addr == 0) break :blk null;
        const vmctx: *aot_runtime.VmCtx = @ptrFromInt(vmctx_addr);
        if (vmctx.instance_ptr == 0) break :blk null;
        break :blk @ptrFromInt(vmctx.instance_ptr);
    } else null;

    if (param_vts.len > raw_args.len) {
        return .{ .status = 1, .value = 0, .err_name = "too many params for AOT host callback".ptr };
    }

    var args_buf: [16]c.WasmVal = undefined;
    for (param_vts, 0..) |maybe_vt, i| {
        const vt = ty.ValTypeObj.fromCConst(maybe_vt) orelse {
            for (args_buf[0..i]) |*a| refs.wasm_val_delete(a);
            return .{ .status = 1, .value = 0, .err_name = "invalid param type".ptr };
        };
        const kind = c.WasmValKind.fromByte(vt.kind) orelse {
            for (args_buf[0..i]) |*a| refs.wasm_val_delete(a);
            return .{ .status = 1, .value = 0, .err_name = "invalid val kind".ptr };
        };
        args_buf[i] = externs.rawU64ToWasmVal(
            fn_obj.store,
            kind,
            raw_args[i],
            source_aot,
        ) orelse {
            for (args_buf[0..i]) |*a| refs.wasm_val_delete(a);
            if (comptime config.aot) {
                if (vmctx_addr != 0) {
                    refs.setPendingHostTrap(refs.TrapObj.create("unmapped AOT funcref callback argument"));
                    const vmctx: *aot_runtime.VmCtx = @ptrFromInt(vmctx_addr);
                    aot_runtime.aotTrapHost(vmctx, 1);
                }
            }
            return .{ .status = 1, .value = 0, .err_name = "unmapped callback argument".ptr };
        };
    }

    var res_buf: [16]c.WasmVal = undefined;
    if (result_vts.len > res_buf.len) {
        for (args_buf[0..param_vts.len]) |*a| refs.wasm_val_delete(a);
        return .{ .status = 1, .value = 0, .err_name = "too many results for AOT host callback".ptr };
    }
    for (result_vts, 0..) |maybe_vt, i| {
        const k = if (ty.ValTypeObj.fromCConst(maybe_vt)) |vt| vt.kind else @backingInt(c.WasmValKind.i32);
        res_buf[i] = .{ .kind = k, .of = .{ .i64 = 0 } };
    }

    var args_vec = c.WasmValVec{
        .size = param_vts.len,
        .data = if (param_vts.len > 0) &args_buf else null,
    };
    var res_vec = c.WasmValVec{
        .size = result_vts.len,
        .data = if (result_vts.len > 0) &res_buf else null,
    };

    const call_trap = callFuncObj(fn_obj, &args_vec, &res_vec);

    // Release retained externref/funcref argument copies BEFORE any `longjmp`
    // in `aotTrapHost` (which skips `defer` blocks).
    for (args_buf[0..param_vts.len]) |*a| refs.wasm_val_delete(a);

    if (call_trap) |trap| {
        refs.setPendingHostTrap(trap);
        if (comptime config.aot) {
            if (vmctx_addr != 0) {
                const vmctx: *aot_runtime.VmCtx = @ptrFromInt(vmctx_addr);
                aot_runtime.aotTrapHost(vmctx, 1);
            }
        }
        return .{ .status = 1, .value = 0, .err_name = "host trap".ptr };
    }

    if (result_vts.len == 0) {
        return .{ .status = 0, .value = 0 };
    }

    const r0 = externs.wasmValToRawU64(fn_obj.store, res_buf[0]) orelse {
        for (res_buf[0..result_vts.len]) |*r| refs.wasm_val_delete(r);
        if (comptime config.aot) {
            if (vmctx_addr != 0) {
                refs.setPendingHostTrap(refs.TrapObj.create("incompatible funcref result from host callback"));
                const vmctx: *aot_runtime.VmCtx = @ptrFromInt(vmctx_addr);
                aot_runtime.aotTrapHost(vmctx, 1);
            }
        }
        return .{ .status = 1, .value = 0, .err_name = "incompatible host result".ptr };
    };
    if (result_vts.len > 1) {
        if (param_vts.len >= raw_args.len or raw_args[param_vts.len] == 0) {
            for (res_buf[0..result_vts.len]) |*r| refs.wasm_val_delete(r);
            return .{ .status = 1, .value = 0, .err_name = "missing multi-value HRP".ptr };
        }
        const hrp: [*]u64 = @ptrFromInt(raw_args[param_vts.len]);
        for (1..result_vts.len) |i| {
            hrp[i - 1] = externs.wasmValToRawU64(fn_obj.store, res_buf[i]) orelse {
                for (res_buf[0..result_vts.len]) |*r| refs.wasm_val_delete(r);
                if (comptime config.aot) {
                    if (vmctx_addr != 0) {
                        refs.setPendingHostTrap(refs.TrapObj.create("incompatible funcref result from host callback"));
                        const vmctx: *aot_runtime.VmCtx = @ptrFromInt(vmctx_addr);
                        aot_runtime.aotTrapHost(vmctx, 1);
                    }
                }
                return .{ .status = 1, .value = 0, .err_name = "incompatible host result".ptr };
            };
        }
    }
    for (res_buf[0..result_vts.len]) |*r| refs.wasm_val_delete(r);
    return .{ .status = 0, .value = r0 };
}

pub fn aotHostCallbackAdapter(
    ctx_opaque: *anyopaque,
    _: *const host_trampolines.LoweredSig,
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
    const raw = [_]u64{ a1, a2, a3, a4, a5, a6, a7, a8, a9 };
    return aotHostDispatchCommon(ctx_opaque, a0, &raw);
}

pub fn aotHostCallbackAdapterWide(
    ctx_opaque: *anyopaque,
    _: *const host_trampolines.LoweredSig,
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
    a10: u64,
    a11: u64,
    a12: u64,
    a13: u64,
    a14: u64,
    a15: u64,
) callconv(.c) host_trampolines.DispatchResult {
    const raw = [_]u64{ a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15 };
    return aotHostDispatchCommon(ctx_opaque, a0, &raw);
}

// ---------------------------------------------------------------------------
// Exported C API: Function Instances
// ---------------------------------------------------------------------------

pub export fn wasm_func_new(
    store_ptr: ?*c.WasmStore,
    ft_ptr: ?*const c.WasmFunctype,
    callback: ?c.WasmFuncCallback,
) callconv(.c) ?*c.WasmFunc {
    const store = engine.StoreObj.fromC(store_ptr) orelse return null;
    const ft: *const ty.ExternTypeObj = @ptrCast(@alignCast(ft_ptr orelse return null));
    if (ft.kind != .func) return null;
    const cb = callback orelse return null;
    const ft_copy = ft.copy() orelse return null;
    const obj = FuncObj.createHost(store, ft_copy, .{ .callback = cb }) orelse {
        ft_copy.destroy();
        return null;
    };
    return @ptrCast(obj);
}

pub export fn wasm_func_new_with_env(
    store_ptr: ?*c.WasmStore,
    ft_ptr: ?*const c.WasmFunctype,
    callback: ?c.WasmFuncCallbackWithEnv,
    env: ?*anyopaque,
    finalizer: ?c.WasmFinalizer,
) callconv(.c) ?*c.WasmFunc {
    const store = engine.StoreObj.fromC(store_ptr) orelse {
        if (finalizer) |fin| fin(env);
        return null;
    };
    const ft: *const ty.ExternTypeObj = @ptrCast(@alignCast(ft_ptr orelse {
        if (finalizer) |fin| fin(env);
        return null;
    }));
    if (ft.kind != .func) {
        if (finalizer) |fin| fin(env);
        return null;
    }
    const cb = callback orelse {
        if (finalizer) |fin| fin(env);
        return null;
    };
    const ft_copy = ft.copy() orelse {
        if (finalizer) |fin| fin(env);
        return null;
    };
    const obj = FuncObj.createHost(store, ft_copy, .{
        .callback_with_env = cb,
        .env = env,
        .finalizer = finalizer,
    }) orelse {
        ft_copy.destroy();
        if (finalizer) |fin| fin(env);
        return null;
    };
    return @ptrCast(obj);
}

pub export fn wasm_func_type(f_ptr: ?*const c.WasmFunc) callconv(.c) ?*c.WasmFunctype {
    const obj = FuncObj.fromCConst(f_ptr) orelse return null;
    return @ptrCast(obj.func_type.copy() orelse return null);
}

pub export fn wasm_func_param_arity(f_ptr: ?*const c.WasmFunc) callconv(.c) usize {
    const obj = FuncObj.fromCConst(f_ptr) orelse return 0;
    return obj.func_type.payload.func.params.size;
}

pub export fn wasm_func_result_arity(f_ptr: ?*const c.WasmFunc) callconv(.c) usize {
    const obj = FuncObj.fromCConst(f_ptr) orelse return 0;
    return obj.func_type.payload.func.results.size;
}

pub export fn wasm_func_call(
    f_ptr: ?*const c.WasmFunc,
    args: ?*const c.WasmValVec,
    results: ?*c.WasmValVec,
) callconv(.c) ?*c.WasmTrap {
    const obj = FuncObj.fromCConst(f_ptr) orelse return if (refs.TrapObj.create("null function")) |t| t.asC() else null;
    const trap = callFuncObj(obj, args, results) orelse return null;
    return trap.asC();
}
