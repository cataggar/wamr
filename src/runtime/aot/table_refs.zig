const std = @import("std");
const types = @import("../common/types.zig");
const runtime = @import("runtime.zig");
const context_thunks = @import("context_thunks.zig");
const function_refs = @import("function_refs.zig");

pub const Ref = struct {
    element: types.TableElement,
    signature: u32 = 0,
    call_address: usize = 0,
    reference_address: usize = 0,
};

const OwnedFunction = struct {
    owner: *runtime.AotInstance,
    idx: u32,
};

fn localFunctionIndex(inst: *const runtime.AotInstance, address: usize) ?u32 {
    var lo: usize = 0;
    var hi = inst.ptr_to_sig.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const entry = inst.ptr_to_sig[mid];
        if (entry.ptr < address) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < inst.ptr_to_sig.len and inst.ptr_to_sig[lo].ptr == address)
        return inst.ptr_to_sig[lo].func_idx;
    // Tier promotion can publish addresses after the sorted map was built.
    return runtime.findFuncIndex(inst, address);
}

pub fn resolve(inst: *runtime.AotInstance, destination: *types.TableInstance, address: usize) ?Ref {
    const elem_type = destination.table_type.elem_type;
    if (address == 0) return .{ .element = types.TableElement.nullForType(elem_type) };
    if (!elem_type.isFuncRef()) {
        if (elem_type != .externref and elem_type != .nonexternref) return null;
        const handle = std.math.cast(u32, address - 1) orelse return null;
        return .{
            .element = .{ .value = if (elem_type == .externref) .{ .externref = handle } else .{ .nonexternref = handle } },
            .call_address = address,
            .reference_address = address,
        };
    }

    const owned: ?OwnedFunction = if (localFunctionIndex(inst, address)) |idx|
        .{ .owner = inst, .idx = idx }
    else if (context_thunks.resolve(address)) |resolved|
        .{ .owner = @as(*runtime.AotInstance, @ptrCast(@alignCast(resolved.owner))), .idx = resolved.func_idx }
    else
        null;
    if (owned) |function| {
        if (function.idx >= function.owner.func_sig_ids.len or
            function.owner.func_sig_ids[function.idx] == 0 or
            function.idx >= function.owner.funcref_ptrs.len or
            function.idx >= function.owner.funcptrs.len)
            return null;
        const shared = function_refs.sharedTable(destination, inst);
        // Subscribing to a shared table gave every user its thunks; never fall back to a raw address.
        if (shared and !function_refs.contextSafe(function.owner, function.idx)) return null;
        const reference_address = function.owner.funcref_ptrs[function.idx];
        const call_address = if (function.owner == inst and !shared)
            @atomicLoad(usize, &function.owner.funcptrs[function.idx], .acquire)
        else
            reference_address;
        return .{
            .element = .{
                .value = if (elem_type == .nonfuncref) .{ .nonfuncref = function.idx } else .{ .funcref = function.idx },
                .aot_inst = @ptrCast(function.owner),
            },
            .signature = function.owner.func_sig_ids[function.idx],
            .call_address = call_address,
            .reference_address = reference_address,
        };
    }

    // A host-inserted function can be absent from the module's index space.
    // Copy its live provenance without ever holding two table locks.
    for (inst.tables) |table| {
        if (!table.table_type.elem_type.isFuncRef()) continue;
        table.lock();
        defer table.unlock();
        for (table.reference_backing, 0..) |reference, i| {
            if (reference != address or i >= table.elements.len or i >= table.type_backing.len or i >= table.native_backing.len) continue;
            const signature = table.type_backing[i];
            if (signature == 0) continue;
            var element = table.elements[i];
            const index = switch (element.value) {
                .funcref, .nonfuncref => |idx| idx,
                else => continue,
            };
            if (index == null and element.c_api_funcref == null) continue;
            element.value = if (elem_type == .nonfuncref) .{ .nonfuncref = index } else .{ .funcref = index };
            element.initialization_token = null;
            var call_address = table.native_backing[i];
            var reference_address = reference;
            if (element.aot_inst) |owner_opaque| if (index) |func_idx| {
                // A private table can hold its owner's raw call address.
                const owner: *runtime.AotInstance = @ptrCast(@alignCast(owner_opaque));
                if (function_refs.sharedTable(destination, inst)) {
                    if (func_idx >= owner.funcref_ptrs.len or !function_refs.contextSafe(owner, func_idx)) return null;
                    call_address = owner.funcref_ptrs[func_idx];
                    reference_address = call_address;
                }
            };
            return .{
                .element = element,
                .signature = signature,
                .call_address = call_address,
                .reference_address = reference_address,
            };
        }
    }
    return null;
}
