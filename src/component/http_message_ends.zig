//! Host-owned ends of `wasi:http` futures and streams.

const std = @import("std");
const async_canon = @import("async_canon.zig");
const OnEnd = @import("async.zig").Future.OnEnd;
const handles = @import("handles.zig");
const error_codes = @import("wasi_error_codes.zig");
const InterfaceValue = @import("canonical_abi.zig").InterfaceValue;
const ComponentInstance = @import("instance.zig").ComponentInstance;

pub const End = enum { readable, writable };

/// Ends and children retained by a P3 request or response.
pub const HostEnds = struct {
    owner: ?*ComponentInstance = null,
    /// `new` gives the readable transmission result to the guest, while
    /// host-created messages retain the readable end themselves.
    transmission: End = .readable,
    body_taken: bool = false,
    consumer_result: ?u32 = null,

    pub fn consumeBody(
        self: *HostEnds,
        ci: *ComponentInstance,
        args: []const InterfaceValue,
    ) !void {
        if (self.owner != ci or args.len < 2 or args[1] != .handle)
            return error.InvalidHandle;
        self.body_taken = true;
        self.consumer_result = args[1].handle;
    }
};

/// Close one end of a future. The entry disappears after both ends close.
pub fn closeFutureEnd(
    ci: *ComponentInstance,
    handle: u32,
    end: End,
) void {
    var lease = ci.futures.acquire(handle) orelse return;
    const future = lease.value();
    const closed = switch (end) {
        .readable => &future.read_closed,
        .writable => &future.write_closed,
    };
    const waiting = if (closed.*) null else switch (end) {
        .readable => future.write_waitable,
        .writable => future.read_waitable,
    };
    closed.* = true;
    const unused = future.read_closed and future.write_closed;
    lease.release();
    _ = ci.notifyWaitable(waiting, async_canon.packStatus(.dropped, 0));
    if (unused) _ = ci.futures.remove(handle);
}

/// Release everything that the host side of `message` still owns. `fields_in`
/// returns the fields in an encoded trailers result.
pub fn closeMessage(message: anytype, fields_in: anytype) void {
    const ends = &message.host_ends;
    const ci = ends.owner orelse return;
    ends.owner = null;
    if (!ends.body_taken) {
        if (message.headers_table) |table|
            releaseTrailerFields(ci, message.trailers_future_handle, table, fields_in);
        closeFutureEnd(ci, message.trailers_future_handle, .readable);
        if (message.body_stream_handle) |body| _ = ci.streams.remove(body);
    }
    if (ends.consumer_result) |handle|
        closeFutureEnd(ci, handle, .readable);
    closeFutureEnd(ci, message.transmission_future_handle, ends.transmission);
}

/// Take the trailers out of a future whose reader goes away, and remove their fields.
fn releaseTrailerFields(
    ci: *ComponentInstance,
    future_handle: u32,
    table: anytype,
    fields_in: anytype,
) void {
    var lease = ci.futures.acquire(future_handle) orelse return;
    const payload = lease.value().payload;
    lease.value().payload = null;
    lease.release();
    const bytes = payload orelse return;
    defer ci.allocator.free(bytes);
    // An instance of `wamr serve` gets no memory back before it ends.
    if (fields_in(bytes, table.allocator)) |fields| _ = table.remove(fields);
}

/// Keeps the fields in a trailers payload alive and removes them if nobody
/// reads the payload. The lease keeps their handle from being reused.
fn TrailerFields(comptime Table: type) type {
    return struct {
        allocator: std.mem.Allocator,
        table: *Table,
        lease: Table.Lease,
        handle: u32,
        hook: OnEnd = .{ .call = &end },

        fn end(hook: *OnEnd, unread: ?[]const u8) void {
            const self: *@This() = @fieldParentPtr("hook", hook);
            if (unread != null) _ = self.table.remove(self.handle);
            self.lease.release();
            self.allocator.destroy(self);
        }
    };
}

/// Give a trailers future the duty to remove the fields in its payload if it
/// ends unread.
pub fn keepTrailerFields(
    ci: *ComponentInstance,
    future_handle: u32,
    table: anytype,
    fields_in: anytype,
) !void {
    const Keep = TrailerFields(@TypeOf(table.*));
    const allocator = table.allocator;
    var payload: ?[]u8 = null;
    {
        var future_lease = ci.futures.acquire(future_handle) orelse return;
        defer future_lease.release();
        const future = future_lease.value();
        if (future.on_end == null and future.payload != null)
            payload = try allocator.dupe(u8, future.payload.?);
    }
    const bytes = payload orelse return;
    defer allocator.free(bytes);
    const handle = fields_in(bytes, allocator) orelse return;
    var fields = table.acquire(handle) orelse return;
    errdefer fields.release();
    const keep = try allocator.create(Keep);
    keep.* = .{ .allocator = allocator, .table = table, .lease = fields, .handle = handle };
    var future_lease = ci.futures.acquire(future_handle) orelse return Keep.end(&keep.hook, null);
    defer future_lease.release();
    const future = future_lease.value();
    if (future.on_end != null or future.payload == null) return Keep.end(&keep.hook, null);
    future.on_end = &keep.hook;
}

/// End what the host still does for the instances of `root` before they are
/// destroyed: resources that the guest did not drop, outbound requests (their
/// workers included) and messages that refer to these instances.
pub fn releaseInstance(adapter: anytype, root: *ComponentInstance) void {
    handles.releaseHostResources(root, adapter.allocator);
    endFetches(adapter, root);
    removeMessages(&adapter.http_requests_p3, root, adapter.allocator);
    removeMessages(&adapter.http_responses_p3, root, adapter.allocator);
}

fn within(instance: *ComponentInstance, root: *ComponentInstance) bool {
    var at: ?*ComponentInstance = instance;
    while (at) |current| : (at = current.parent) if (current == root) return true;
    return false;
}

/// Removing a request joins its worker. Cancelling it first interrupts a
/// connect or read that waits for a server that does not answer.
fn endFetches(adapter: anytype, root: *ComponentInstance) void {
    const table = &adapter.pending_http_fetches_p3;
    const list = table.snapshotHandles(adapter.allocator) catch
        @panic("cannot end the HTTP requests of a component instance");
    defer adapter.allocator.free(list);
    for (list) |handle| {
        var lease = table.acquire(handle) orelse continue;
        const entry = lease.lock();
        const ends = within(entry.ci, root);
        if (ends) {
            entry.cancelled.store(true, .release);
            if (entry.shared) |shared| shared.cancelled.store(true, .release);
        }
        lease.unlock();
        lease.release();
        if (ends) _ = table.remove(handle);
    }
}

fn removeMessages(
    table: anytype,
    root: *ComponentInstance,
    allocator: std.mem.Allocator,
) void {
    const list = table.snapshotHandles(allocator) catch
        @panic("cannot end the HTTP messages of a component instance");
    defer allocator.free(list);
    for (list) |handle| {
        var lease = table.acquire(handle) orelse continue;
        const message = lease.value().*;
        message.operation_claim.acquire();
        const owner = message.host_ends.owner;
        message.operation_claim.release();
        lease.release();
        if (owner) |instance| if (within(instance, root)) {
            _ = table.remove(handle);
        };
    }
}

/// Move a message's body and trailers out, consume its result future, and
/// retire the parent resource.
pub fn consumeBody(
    table: anytype,
    ci: *ComponentInstance,
    args: []const InterfaceValue,
    results: []InterfaceValue,
    allocator: std.mem.Allocator,
    alloc_empty: anytype,
    fields_in: anytype,
) !void {
    if (args.len < 2 or results.len == 0) return error.InvalidArgs;
    const handle = switch (args[0]) {
        .handle => |value| value,
        else => return error.InvalidArgs,
    };
    const consumer_result = switch (args[1]) {
        .handle => |value| value,
        else => return error.InvalidArgs,
    };
    var consumer_owned = true;
    defer if (consumer_owned)
        closeFutureEnd(ci, consumer_result, .readable);
    var parent_owned = true;
    defer if (parent_owned) {
        _ = table.remove(handle);
    };

    var lease = table.acquire(handle) orelse return error.InvalidHandle;
    var lease_active = true;
    defer if (lease_active) lease.release();
    const message = lease.value().*;
    message.operation_claim.acquire();
    var claimed = true;
    defer if (claimed) message.operation_claim.release();
    const had_body = message.body_stream_handle != null;
    const body = message.body_stream_handle orelse try alloc_empty(ci);
    errdefer if (!had_body) {
        _ = ci.streams.remove(body);
    };
    const trailers = message.trailers_future_handle;
    const fields = message.headers_table;
    const tuple = try allocator.alloc(InterfaceValue, 2);
    errdefer allocator.free(tuple);
    tuple[0] = .{ .handle = body };
    tuple[1] = .{ .handle = trailers };
    try message.host_ends.consumeBody(ci, args);
    message.body_stream_handle = null;
    message.trailers_future_handle = 0;
    message.operation_claim.release();
    claimed = false;
    lease.release();
    lease_active = false;
    if (!table.remove(handle)) return error.InvalidHandle;
    parent_owned = false;
    consumer_owned = false;
    results[0] = .{ .tuple_val = tuple };
    // The guest may drop the trailers future without reading it.
    if (fields) |table_of_fields|
        keepTrailerFields(ci, trailers, table_of_fields, fields_in) catch {};
}

pub fn cloneFields(
    table: anytype,
    allocator: std.mem.Allocator,
    handle: u32,
    immutable: bool,
) !u32 {
    var source_lease = table.acquire(handle) orelse
        return error.InvalidHandle;
    defer source_lease.release();
    const source = source_lease.value().*;
    source.operation_claim.acquire();
    defer source.operation_claim.release();
    const clone = try allocator.create(@TypeOf(source.*));
    clone.* = .{ .immutable = immutable };
    errdefer {
        clone.deinit(allocator);
        allocator.destroy(clone);
    }
    for (source.entries.items) |entry| {
        const name = try allocator.dupe(u8, entry.name);
        const value = allocator.dupe(u8, entry.value) catch |err| {
            allocator.free(name);
            return err;
        };
        clone.entries.append(
            allocator,
            .{ .name = name, .value = value },
        ) catch |err| {
            allocator.free(name);
            allocator.free(value);
            return err;
        };
    }
    return table.publish(clone);
}

pub fn cloneOptions(
    table: anytype,
    allocator: std.mem.Allocator,
    handle: u32,
    immutable: bool,
) !u32 {
    var source_lease = table.acquire(handle) orelse
        return error.InvalidHandle;
    defer source_lease.release();
    const source = source_lease.value().*;
    const clone = try allocator.create(@TypeOf(source.*));
    errdefer allocator.destroy(clone);
    // Copy the values only: the claim of the source is taken.
    source.operation_claim.acquire();
    clone.* = .{
        .connect_timeout_ns = source.connect_timeout_ns,
        .first_byte_timeout_ns = source.first_byte_timeout_ns,
        .between_bytes_timeout_ns = source.between_bytes_timeout_ns,
        .immutable = immutable,
    };
    source.operation_claim.release();
    return table.publish(clone);
}

/// Build the nested result of `future-incoming-response.get`. The caller
/// holds the future's operation lock.
pub fn getIncomingResponse(
    future: anytype,
    allocator: std.mem.Allocator,
) !InterfaceValue {
    if (future.polled) {
        const inner = try allocator.create(InterfaceValue);
        inner.* = .{ .result_val = .{ .is_ok = false, .payload = null } };
        return .{ .option_val = .{ .is_some = true, .payload = inner } };
    }
    return switch (future.state) {
        .pending => .{
            .option_val = .{ .is_some = false, .payload = null },
        },
        .ready_ok => |response| blk: {
            const inner = try allocator.create(InterfaceValue);
            errdefer allocator.destroy(inner);
            inner.* = .{ .handle = response };
            const middle = try allocator.create(InterfaceValue);
            errdefer allocator.destroy(middle);
            middle.* = .{
                .result_val = .{ .is_ok = true, .payload = inner },
            };
            const outer = try allocator.create(InterfaceValue);
            errdefer allocator.destroy(outer);
            outer.* = .{
                .result_val = .{ .is_ok = true, .payload = middle },
            };
            future.polled = true;
            future.response_taken = true;
            break :blk .{
                .option_val = .{ .is_some = true, .payload = outer },
            };
        },
        .ready_err => |code| blk: {
            const payload = try allocator.create(InterfaceValue);
            errdefer allocator.destroy(payload);
            payload.* = try error_codes.http(allocator, code);
            errdefer payload.deinit(allocator);
            const middle = try allocator.create(InterfaceValue);
            errdefer allocator.destroy(middle);
            middle.* = .{
                .result_val = .{ .is_ok = false, .payload = payload },
            };
            const outer = try allocator.create(InterfaceValue);
            errdefer allocator.destroy(outer);
            outer.* = .{
                .result_val = .{ .is_ok = true, .payload = middle },
            };
            future.polled = true;
            break :blk .{
                .option_val = .{ .is_some = true, .payload = outer },
            };
        },
    };
}

/// Mark a ready response consumed by dropping the future and return the
/// response handle that the host must destroy.
pub fn dropIncomingResponse(future: anytype) ?u32 {
    if (future.response_taken or future.state != .ready_ok) return null;
    future.response_taken = true;
    future.polled = true;
    return future.state.ready_ok;
}
