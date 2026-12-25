//! The `error-code` values that host functions return. Some cases carry a payload, and a
//! value without it does not have the form of its type, so lowering refuses it. Every
//! error code of HTTP and of the 0.3 sockets that the host builds comes from here.

const std = @import("std");
const abi = @import("canonical_abi.zig");

const Allocator = std.mem.Allocator;
const InterfaceValue = abi.InterfaceValue;

const none: InterfaceValue = .{ .option_val = .{ .is_some = false, .payload = null } };

/// The payload of each case of `wasi:http/types.error-code`, the same in 0.2 and 0.3: no
/// payload, an `option`, or a record of two `option`s (`DNS-error-payload`,
/// `TLS-alert-received-payload`, `field-size-payload`).
const http_payloads = blk: {
    var payloads: [39]enum { none, option, record } = @splat(.none);
    for ([_]u32{ 17, 21, 22, 23, 26, 28, 29, 31, 32, 38 }) |case| payloads[case] = .option;
    for ([_]u32{ 1, 14, 24, 27, 30 }) |case| payloads[case] = .record;
    break :blk payloads;
};

/// Case `case` of `wasi:http/types.error-code`, without details: its options are `none`.
pub fn http(allocator: Allocator, case: u32) error{OutOfMemory}!InterfaceValue {
    const kind = if (case < http_payloads.len) http_payloads[case] else .none;
    if (kind == .none) return .{ .variant_val = .{ .discriminant = case, .payload = null } };
    const payload = try allocator.create(InterfaceValue);
    errdefer allocator.destroy(payload);
    payload.* = if (kind == .option) none else .{ .record_val = try allocator.dupe(InterfaceValue, &.{ none, none }) };
    return .{ .variant_val = .{ .discriminant = case, .payload = payload } };
}

/// The case `other(option<string>)` of `wasi:sockets/types@0.3.error-code`.
pub const sockets_other: u32 = 14;

/// Case `case` of `wasi:sockets/types@0.3.error-code`. `other` gets `text`, a string in
/// the memory of the guest, if there is one.
pub fn sockets(allocator: Allocator, case: u32, text: ?InterfaceValue.PtrLen) error{OutOfMemory}!InterfaceValue {
    if (case != sockets_other) return .{ .variant_val = .{ .discriminant = case, .payload = null } };
    const option = try allocator.create(InterfaceValue);
    errdefer allocator.destroy(option);
    option.* = none;
    if (text) |string| {
        const inner = try allocator.create(InterfaceValue);
        inner.* = .{ .string = string };
        option.* = .{ .option_val = .{ .is_some = true, .payload = inner } };
    }
    return .{ .variant_val = .{ .discriminant = case, .payload = option } };
}

test "every case of an error code has the form of the type in the WIT" {
    const testing = std.testing;
    const adapter = @import("wasi_cli_adapter.zig");
    const lower = @import("lower.zig");
    const http_types = abi.TypeRegistry.fromTypes(&adapter.http_p3_local_types);
    const http_type: @import("types.zig").ValType = .{ .variant = adapter.HTTP_P3_ERROR_CODE_VARIANT_IDX };
    const http_cases = adapter.http_p3_local_types[adapter.HTTP_P3_ERROR_CODE_VARIANT_IDX].variant.cases;
    try testing.expectEqual(http_payloads.len, http_cases.len);
    for (0..http_cases.len) |case| {
        errdefer std.debug.print("http case {d}\n", .{case});
        const value = try http(testing.allocator, @intCast(case));
        defer value.deinit(testing.allocator);
        try lower.check(http_types, http_type, value);
    }
    const sockets_types = abi.TypeRegistry.fromTypes(&adapter.sockets_p3_local_types);
    const sockets_type: @import("types.zig").ValType = .{ .variant = adapter.SOCKETS_P3_ERROR_CODE_VARIANT_IDX };
    const sockets_cases = adapter.sockets_p3_local_types[adapter.SOCKETS_P3_ERROR_CODE_VARIANT_IDX].variant.cases;
    for (0..sockets_cases.len) |case| for ([_]?InterfaceValue.PtrLen{ null, .{ .ptr = 8, .len = 3 } }) |text| {
        errdefer std.debug.print("sockets case {d}\n", .{case});
        const value = try sockets(testing.allocator, @intCast(case), text);
        defer value.deinit(testing.allocator);
        try lower.check(sockets_types, sockets_type, value);
    };
}
