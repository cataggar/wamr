const std = @import("std");
const core = @import("../../runtime/common/types.zig");
const c = @import("c_types.zig");

const alloc = c.allocator;

const Entry = struct {
    element: core.TableElement,
    native: ?usize,
    reference: ?usize,
    signature: ?u32,
};

const TableSnapshot = struct {
    table: *core.TableInstance,
    entries: std.AutoHashMapUnmanaged(usize, Entry) = .empty,
};

pub const TableSnapshots = struct {
    items: std.ArrayListUnmanaged(TableSnapshot) = .empty,
    token: u8 = 0,

    fn tokenPtr(self: *const TableSnapshots) *const anyopaque {
        return @ptrCast(&self.token);
    }

    pub fn add(self: *TableSnapshots, table: *core.TableInstance) !void {
        for (self.items.items) |snapshot| {
            if (snapshot.table == table) return;
        }
        try self.items.append(alloc(), .{ .table = table });
    }

    pub fn begin(self: *TableSnapshots) bool {
        for (self.items.items) |*snapshot| {
            snapshot.table.lock();
            if (snapshot.table.initialization != null) {
                snapshot.table.unlock();
                self.end();
                return false;
            }
            snapshot.table.initialization = .{
                .context = snapshot,
                .token = &self.token,
                .before = before,
            };
            snapshot.table.unlock();
        }
        return true;
    }

    pub fn end(self: *TableSnapshots) void {
        for (self.items.items) |*snapshot| {
            const table = snapshot.table;
            table.lock();
            defer table.unlock();
            const state = table.initialization orelse continue;
            if (state.token != self.tokenPtr()) continue;
            table.initialization = null;
            var indices = snapshot.entries.keyIterator();
            while (indices.next()) |index| {
                if (table.elements[index.*].initialization_token == self.tokenPtr()) {
                    table.elements[index.*].initialization_token = null;
                }
            }
        }
    }

    pub fn deinit(self: *TableSnapshots) void {
        for (self.items.items) |*snapshot| snapshot.entries.deinit(alloc());
        self.items.deinit(alloc());
    }

    fn before(context: *anyopaque, table: *core.TableInstance, index: usize) error{OutOfMemory}!void {
        const snapshot: *TableSnapshot = @ptrCast(@alignCast(context));
        // Overlapping segments undo to the last external write, not to each other.
        if (table.elements[index].initialization_token == table.initialization.?.token) return;
        try snapshot.entries.put(alloc(), index, .{
            .element = table.elements[index],
            .native = if (index < table.native_backing.len) table.native_backing[index] else null,
            .reference = if (index < table.reference_backing.len) table.reference_backing[index] else null,
            .signature = if (index < table.type_backing.len) table.type_backing[index] else null,
        });
    }

    pub fn restore(self: *TableSnapshots) void {
        for (self.items.items) |*snapshot| {
            const table = snapshot.table;
            table.lock();
            defer table.unlock();
            var entries = snapshot.entries.iterator();
            while (entries.next()) |entry| {
                const i = entry.key_ptr.*;
                if (table.elements[i].initialization_token != self.tokenPtr()) continue;
                table.elements[i] = entry.value_ptr.element;
                if (i < table.native_backing.len) table.native_backing[i] = entry.value_ptr.native orelse 0;
                if (i < table.reference_backing.len) table.reference_backing[i] = entry.value_ptr.reference orelse 0;
                if (i < table.type_backing.len) table.type_backing[i] = entry.value_ptr.signature orelse 0;
            }
        }
    }
};
