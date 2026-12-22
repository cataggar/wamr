const std = @import("std");
const types = @import("../common/types.zig");
const runtime = @import("runtime.zig");

pub const Ref = struct {
    element: types.TableElement,
    signature: u32 = 0,
};

fn functionIndex(inst: *const runtime.AotInstance, address: usize) ?u32 {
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
        return .{ .element = .{ .value = if (elem_type == .externref) .{ .externref = handle } else .{ .nonexternref = handle } } };
    }
    if (functionIndex(inst, address)) |idx| {
        if (idx >= inst.func_sig_ids.len or inst.func_sig_ids[idx] == 0) return null;
        return .{
            .element = .{
                .value = if (elem_type == .nonfuncref) .{ .nonfuncref = idx } else .{ .funcref = idx },
                .aot_inst = @ptrCast(inst),
            },
            .signature = inst.func_sig_ids[idx],
        };
    }

    // A host-inserted function can be absent from the module's index space.
    // Copy its live provenance without ever holding two table locks.
    for (inst.tables) |table| {
        if (!table.table_type.elem_type.isFuncRef()) continue;
        table.lock();
        defer table.unlock();
        for (table.native_backing, 0..) |native, i| {
            if (native != address or i >= table.elements.len or i >= table.type_backing.len) continue;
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
            return .{ .element = element, .signature = signature };
        }
    }
    return null;
}
