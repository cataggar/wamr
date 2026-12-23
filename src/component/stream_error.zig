//! The error arm of `wasi:io/streams@0.2` results.
//!
//! `variant stream-error { last-operation-failed(error), closed }`: an error
//! arm without a payload is stored as zeros, which means case 0, so the end
//! of a stream has to name its case.

const std = @import("std");
const InterfaceValue = @import("canonical_abi.zig").InterfaceValue;

/// `result::err(stream-error::closed)`. The caller of the host function frees it.
pub fn closed(allocator: std.mem.Allocator) error{OutOfMemory}!InterfaceValue {
    const payload = try allocator.create(InterfaceValue);
    payload.* = .{ .variant_val = .{ .discriminant = 1, .payload = null } };
    return .{ .result_val = .{ .is_ok = false, .payload = payload } };
}
