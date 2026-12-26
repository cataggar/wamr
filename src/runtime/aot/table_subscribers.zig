const std = @import("std");

pub fn sameThreadFamily(a: anytype, b: @TypeOf(a)) bool {
    return (a.thread_family_root orelse a) == (b.thread_family_root orelse b);
}

pub fn hasUnrelated(table: anytype, inst: anytype) bool {
    const VmCtx = @TypeOf(inst.vmctx);
    table.subscriber_mutex.lock();
    defer table.subscriber_mutex.unlock();
    for (table.vmctx_subscribers.items) |subscriber_opaque| {
        const subscriber: *VmCtx = @ptrCast(@alignCast(subscriber_opaque));
        if (subscriber.instance_ptr == 0) continue;
        const other: @TypeOf(inst) = @ptrFromInt(subscriber.instance_ptr);
        if (!sameThreadFamily(inst, other)) return true;
    }
    return false;
}

/// Once a table has two compiled users, every function that one of them
/// stores there must enter its own instance. Give all of them their thunks
/// before the new subscriber can run.
fn ensureSubscriberThunks(table: anytype, inst: anytype, comptime ensure_thunks: anytype) !void {
    if (table.hasThreadStableAotBacking() or !table.hasOtherVmCtx(&inst.vmctx)) return;
    const VmCtx = @TypeOf(inst.vmctx);
    var instances: std.ArrayListUnmanaged(@TypeOf(inst)) = .empty;
    defer instances.deinit(inst.allocator);
    {
        table.subscriber_mutex.lock();
        defer table.subscriber_mutex.unlock();
        try instances.ensureTotalCapacity(inst.allocator, table.vmctx_subscribers.items.len);
        for (table.vmctx_subscribers.items) |subscriber_opaque| {
            const subscriber: *VmCtx = @ptrCast(@alignCast(subscriber_opaque));
            if (subscriber.instance_ptr == 0) return error.IncompatibleImport;
            instances.appendAssumeCapacity(@ptrFromInt(subscriber.instance_ptr));
        }
    }
    for (instances.items) |subscriber| try ensure_thunks(subscriber);
}

pub fn subscribe(inst: anytype, comptime ensure_thunks: anytype) !void {
    const vmctx_opaque: *anyopaque = @ptrCast(&inst.vmctx);
    var subscribed: usize = 0;
    errdefer for (inst.tables[0..subscribed]) |table|
        table.unsubscribeVmCtx(vmctx_opaque);
    for (inst.tables) |table| {
        if (table.hasThreadStableAotBacking() and hasUnrelated(table, inst))
            return error.IncompatibleImport;
        try table.subscribeVmCtx(vmctx_opaque, inst.allocator);
        subscribed += 1;
    }
    for (inst.tables) |table| try ensureSubscriberThunks(table, inst, ensure_thunks);
}

pub fn unsubscribe(inst: anytype) void {
    const vmctx_opaque: *anyopaque = @ptrCast(&inst.vmctx);
    for (inst.tables) |table| table.unsubscribeVmCtx(vmctx_opaque);
}
