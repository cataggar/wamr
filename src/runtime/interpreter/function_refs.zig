//! Owner resolution for interpreter call_ref operations.

const types = @import("../common/types.zig");
const StackValue = @import("../common/exec_env.zig").StackValue;

pub const Resolved = struct {
    func_idx: u32,
    owner: *types.ModuleInstance,
    source: *types.ModuleInstance,
};

pub fn resolve(
    caller: *types.ModuleInstance,
    ref: StackValue,
) error{Unreachable}!Resolved {
    const func_idx = switch (ref.value) {
        .funcref, .nonfuncref => |value| value orelse return error.Unreachable,
        else => return error.Unreachable,
    };
    const owner = ref.function_owner orelse caller;
    return .{
        .func_idx = func_idx,
        .owner = owner,
        .source = if (caller.sharesThreadFamily(owner)) caller else owner,
    };
}
