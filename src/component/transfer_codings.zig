//! The transfer codings of an HTTP/1.1 request, from all of its `Transfer-Encoding` fields.

const std = @import("std");

pub const TransferCodings = struct {
    present: bool = false,
    chunked_last: bool = false,
    /// A coding other than `chunked`, which the server does not implement.
    other: bool = false,

    /// As in hyper, which `wasmtime serve` uses, the last element of the last field
    /// decides, an empty one as well.
    pub fn add(self: *TransferCodings, value: []const u8) void {
        self.present = true;
        var elements = std.mem.splitScalar(u8, value, ',');
        while (elements.next()) |element| {
            const token = std.mem.trim(u8, element, " \t");
            self.chunked_last = std.ascii.eqlIgnoreCase(token, "chunked");
            if (!self.chunked_last and token.len != 0 and !std.ascii.eqlIgnoreCase(token, "identity")) self.other = true;
        }
    }

    /// Without `chunked` last, the length of the body is unknown, and RFC 9112 §6.3
    /// answers 400, as Wasmtime does; another coding is not implemented (§6.1).
    pub fn check(self: TransferCodings) error{ HttpBadRequest, HttpUnsupportedTransferCoding }!void {
        if (!self.present) return;
        if (!self.chunked_last) return error.HttpBadRequest;
        if (self.other) return error.HttpUnsupportedTransferCoding;
    }
};

test "transfer codings: an empty element or field after chunked leaves the body without an end" {
    const refused = [_][]const []const u8{ &.{ "chunked", "" }, &.{"chunked,"}, &.{"chunked, "}, &.{""} };
    for (refused) |fields| {
        var codings: TransferCodings = .{};
        for (fields) |field| codings.add(field);
        try std.testing.expectError(error.HttpBadRequest, codings.check());
    }
    const accepted = [_][]const []const u8{ &.{ "", "chunked" }, &.{", chunked"}, &.{"identity, chunked"}, &.{"CHUNKED"} };
    for (accepted) |fields| {
        var codings: TransferCodings = .{};
        for (fields) |field| codings.add(field);
        try codings.check();
    }
}
