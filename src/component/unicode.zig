//! Conversions of strings between the encodings of the canonical ABI.
//!
//! A conversion measures the text first, by counting bytes or units a vector at a
//! time, and then converts it, checking it while it reads it: it refuses what the
//! lift refuses, overlong, truncated and surrogate sequences in UTF-8, code points
//! above U+10FFFF, and unpaired surrogates in UTF-16. Runs of ASCII move a vector at
//! a time; other characters one at a time.

const std = @import("std");
const builtin = @import("builtin");

pub const Form = enum { utf8, utf16, latin1 };

pub const Error = error{InvalidString};

/// The sizes in bytes of a text in each form.
pub const Sizes = struct {
    utf8: usize,
    utf16: usize,
    /// Null if a character is above U+00FF.
    latin1: ?usize,

    pub fn in(self: Sizes, form: Form) ?usize {
        return switch (form) {
            .utf8 => self.utf8,
            .utf16 => self.utf16,
            .latin1 => self.latin1,
        };
    }
};

const lanes = 16;
const Bytes = @Vector(lanes, u8);
const Units = @Vector(lanes / 2, u16);
const invalid: u32 = std.math.maxInt(u32);

/// The sizes of `bytes` in each form, if it is valid text in `form`. Invalid text
/// gets sizes that `convert` refuses.
pub fn measure(bytes: []const u8, form: Form) Error!Sizes {
    return switch (form) {
        .latin1 => measureLatin1(bytes),
        .utf8 => measureUtf8(bytes),
        .utf16 => measureUtf16(bytes),
    };
}

/// Write the text `source` in `from` to `target` in `to`. An error if it does not fill
/// `target` exactly, which happens if the source changed after it was measured.
pub fn convert(source: []const u8, from: Form, target: []u8, to: Form) Error!void {
    const used = switch (from) {
        .utf8 => switch (to) {
            .utf8 => try copy(source, target),
            .utf16 => try utf8ToUtf16(source, target),
            .latin1 => try utf8ToLatin1(source, target),
        },
        .utf16 => switch (to) {
            .utf8 => try utf16ToUtf8(source, target),
            .utf16 => try copy(source, target),
            .latin1 => try utf16ToLatin1(source, target),
        },
        .latin1 => switch (to) {
            .utf8 => try latin1ToUtf8(source, target),
            .utf16 => try latin1ToUtf16(source, target),
            .latin1 => try copy(source, target),
        },
    };
    if (used != target.len) return error.InvalidString;
}

fn copy(source: []const u8, target: []u8) Error!usize {
    if (source.len != target.len) return error.InvalidString;
    @memcpy(target, source);
    return source.len;
}

fn measureLatin1(bytes: []const u8) Sizes {
    var high: usize = 0;
    var i: usize = 0;
    while (bytes.len - i >= lanes) : (i += lanes) {
        const chunk: Bytes = bytes[i..][0..lanes].*;
        high += @reduce(.Add, chunk >> @splat(7));
    }
    for (bytes[i..]) |b| high += b >> 7;
    return .{ .utf8 = bytes.len + high, .utf16 = bytes.len * 2, .latin1 = bytes.len };
}

fn measureUtf8(bytes: []const u8) Sizes {
    // Each character has one byte that does not continue another, and needs two
    // UTF-16 units if it has four bytes. Latin-1 has no lead byte above 0xC3.
    var chars: usize = 0;
    var long: usize = 0;
    var high: u8 = 0;
    var i: usize = 0;
    while (bytes.len - i >= lanes) : (i += lanes) {
        const chunk: Bytes = bytes[i..][0..lanes].*;
        chars += count(u8, chunk & @as(Bytes, @splat(0xc0)) != @as(Bytes, @splat(0x80)));
        long += count(u8, chunk >= @as(Bytes, @splat(0xf0)));
        high = @max(high, @reduce(.Max, chunk));
    }
    for (bytes[i..]) |b| {
        chars += @intFromBool(b & 0xc0 != 0x80);
        long += @intFromBool(b >= 0xf0);
        high = @max(high, b);
    }
    return .{ .utf8 = bytes.len, .utf16 = (chars + long) * 2, .latin1 = if (high >= 0xc4) null else chars };
}

fn measureUtf16(bytes: []const u8) Error!Sizes {
    if (bytes.len % 2 != 0) return error.InvalidString;
    // One UTF-8 byte for each unit, one more from U+0080 and one more from U+0800,
    // where a surrogate is half of a character of four bytes.
    var size: usize = bytes.len / 2;
    var high: u16 = 0;
    var i: usize = 0;
    while (bytes.len - i >= lanes) : (i += lanes) {
        const units = loadUnits(bytes, i);
        size += count(u16, units >= @as(Units, @splat(0x80)));
        size += count(u16, units >= @as(Units, @splat(0x800)));
        size -= count(u16, units & @as(Units, @splat(0xf800)) == @as(Units, @splat(0xd800)));
        high = @max(high, @reduce(.Max, units));
    }
    while (i < bytes.len) : (i += 2) {
        const unit: u16 = @intCast(readUnit(bytes, i));
        size += @as(usize, @intFromBool(unit >= 0x80)) + @intFromBool(unit >= 0x800) - @intFromBool(unit & 0xf800 == 0xd800);
        high = @max(high, unit);
    }
    return .{ .utf8 = size, .utf16 = bytes.len, .latin1 = if (high > 0xff) null else bytes.len / 2 };
}

/// Whether `bytes` is UTF-16 without unpaired surrogates.
pub fn validUtf16(bytes: []const u8) bool {
    if (bytes.len % 2 != 0) return false;
    var i: usize = 0;
    while (i < bytes.len) {
        if (bytes.len - i >= lanes) {
            const units = loadUnits(bytes, i);
            if (!@reduce(.Or, units & @as(Units, @splat(0xf800)) == @as(Units, @splat(0xd800)))) {
                i += lanes;
                continue;
            }
        }
        if (utf16Next(bytes, &i) == invalid) return false;
    }
    return true;
}

/// How many of `found` are true.
inline fn count(comptime T: type, found: @Vector(lanes / @sizeOf(T), bool)) usize {
    const Lanes = @Vector(lanes / @sizeOf(T), T);
    return @reduce(.Add, @select(T, found, @as(Lanes, @splat(1)), @as(Lanes, @splat(0))));
}

fn utf8ToUtf16(source: []const u8, target: []u8) Error!usize {
    var i: usize = 0;
    var o: usize = 0;
    var scalar_until: usize = 0;
    while (i < source.len) {
        if (i >= scalar_until and source.len - i >= lanes) {
            const chunk: Bytes = source[i..][0..lanes].*;
            if (ascii(chunk)) {
                if (target.len - o < 2 * lanes) return error.InvalidString;
                storeUnits(target[o..][0 .. 2 * lanes], @intCast(chunk));
                i += lanes;
                o += 2 * lanes;
                continue;
            }
            scalar_until = i + lanes;
        }
        const c = utf8Next(source, &i);
        if (c == invalid) return error.InvalidString;
        o = try putUtf16(target, o, c);
    }
    return o;
}

fn utf8ToLatin1(source: []const u8, target: []u8) Error!usize {
    var i: usize = 0;
    var o: usize = 0;
    var scalar_until: usize = 0;
    while (i < source.len) {
        if (i >= scalar_until and source.len - i >= lanes) {
            const chunk: Bytes = source[i..][0..lanes].*;
            if (ascii(chunk)) {
                if (target.len - o < lanes) return error.InvalidString;
                target[o..][0..lanes].* = chunk;
                i += lanes;
                o += lanes;
                continue;
            }
            scalar_until = i + lanes;
        }
        const c = utf8Next(source, &i);
        if (c > 0xff or o == target.len) return error.InvalidString;
        target[o] = @intCast(c);
        o += 1;
    }
    return o;
}

fn utf16ToUtf8(source: []const u8, target: []u8) Error!usize {
    if (source.len % 2 != 0) return error.InvalidString;
    var i: usize = 0;
    var o: usize = 0;
    var scalar_until: usize = 0;
    while (i < source.len) {
        if (i >= scalar_until and source.len - i >= lanes) {
            const units = loadUnits(source, i);
            if (@reduce(.Or, units) < 0x80) {
                if (target.len - o < lanes / 2) return error.InvalidString;
                target[o..][0 .. lanes / 2].* = @as(@Vector(lanes / 2, u8), @truncate(units));
                i += lanes;
                o += lanes / 2;
                continue;
            }
            scalar_until = i + lanes;
        }
        const c = utf16Next(source, &i);
        if (c == invalid) return error.InvalidString;
        o = try putUtf8(target, o, c);
    }
    return o;
}

fn utf16ToLatin1(source: []const u8, target: []u8) Error!usize {
    if (source.len % 2 != 0 or source.len / 2 != target.len) return error.InvalidString;
    var i: usize = 0;
    while (source.len - i >= lanes) : (i += lanes) {
        const units = loadUnits(source, i);
        if (@reduce(.Or, units) > 0xff) return error.InvalidString;
        target[i / 2 ..][0 .. lanes / 2].* = @as(@Vector(lanes / 2, u8), @truncate(units));
    }
    while (i < source.len) : (i += 2) {
        const unit = readUnit(source, i);
        if (unit > 0xff) return error.InvalidString;
        target[i / 2] = @intCast(unit);
    }
    return target.len;
}

fn latin1ToUtf8(source: []const u8, target: []u8) Error!usize {
    var i: usize = 0;
    var o: usize = 0;
    var scalar_until: usize = 0;
    while (i < source.len) {
        if (i >= scalar_until and source.len - i >= lanes) {
            const chunk: Bytes = source[i..][0..lanes].*;
            if (ascii(chunk)) {
                if (target.len - o < lanes) return error.InvalidString;
                target[o..][0..lanes].* = chunk;
                i += lanes;
                o += lanes;
                continue;
            }
            scalar_until = i + lanes;
        }
        o = try putUtf8(target, o, source[i]);
        i += 1;
    }
    return o;
}

fn latin1ToUtf16(source: []const u8, target: []u8) Error!usize {
    if (target.len != source.len * 2) return error.InvalidString;
    var i: usize = 0;
    while (source.len - i >= lanes) : (i += lanes) {
        const chunk: Bytes = source[i..][0..lanes].*;
        storeUnits(target[i * 2 ..][0 .. 2 * lanes], @intCast(chunk));
    }
    for (source[i..], i..) |b, at| std.mem.writeInt(u16, target[at * 2 ..][0..2], b, .little);
    return target.len;
}

inline fn ascii(chunk: Bytes) bool {
    return @reduce(.Or, chunk) < 0x80;
}

inline fn loadUnits(bytes: []const u8, at: usize) Units {
    const units: Units = @bitCast(bytes[at..][0..lanes].*);
    return if (builtin.cpu.arch.endian() == .little) units else @byteSwap(units);
}

inline fn storeUnits(target: *[2 * lanes]u8, units: @Vector(lanes, u16)) void {
    target.* = @bitCast(if (builtin.cpu.arch.endian() == .little) units else @byteSwap(units));
}

inline fn readUnit(bytes: []const u8, at: usize) u32 {
    return std.mem.readInt(u16, bytes[at..][0..2], .little);
}

/// The code point at `at.*` and the index after it, or `invalid`.
inline fn utf8Next(bytes: []const u8, at: *usize) u32 {
    const i = at.*;
    const b0: u32 = bytes[i];
    if (b0 < 0x80) {
        at.* = i + 1;
        return b0;
    }
    const left = bytes.len - i;
    if (b0 < 0xe0) {
        if (b0 < 0xc2 or left < 2) return invalid;
        const b1: u32 = bytes[i + 1];
        if (b1 & 0xc0 != 0x80) return invalid;
        at.* = i + 2;
        return (b0 & 0x1f) << 6 | (b1 & 0x3f);
    }
    if (b0 < 0xf0) {
        if (left < 3) return invalid;
        const b1: u32 = bytes[i + 1];
        const b2: u32 = bytes[i + 2];
        // No overlong forms and no surrogates.
        const low: u32 = if (b0 == 0xe0) 0xa0 else 0x80;
        const high: u32 = if (b0 == 0xed) 0x9f else 0xbf;
        if (b1 < low or b1 > high or b2 & 0xc0 != 0x80) return invalid;
        at.* = i + 3;
        return (b0 & 0x0f) << 12 | (b1 & 0x3f) << 6 | (b2 & 0x3f);
    }
    if (b0 > 0xf4 or left < 4) return invalid;
    const b1: u32 = bytes[i + 1];
    const b2: u32 = bytes[i + 2];
    const b3: u32 = bytes[i + 3];
    // No overlong forms and nothing above U+10FFFF.
    const low: u32 = if (b0 == 0xf0) 0x90 else 0x80;
    const high: u32 = if (b0 == 0xf4) 0x8f else 0xbf;
    if (b1 < low or b1 > high or b2 & 0xc0 != 0x80 or b3 & 0xc0 != 0x80) return invalid;
    at.* = i + 4;
    return (b0 & 0x07) << 18 | (b1 & 0x3f) << 12 | (b2 & 0x3f) << 6 | (b3 & 0x3f);
}

/// The code point at `at.*` and the index after it, or `invalid`.
inline fn utf16Next(bytes: []const u8, at: *usize) u32 {
    const i = at.*;
    const unit = readUnit(bytes, i);
    if (unit & 0xf800 != 0xd800) {
        at.* = i + 2;
        return unit;
    }
    if (unit >= 0xdc00 or bytes.len - i < 4) return invalid;
    const low = readUnit(bytes, i + 2);
    if (low & 0xfc00 != 0xdc00) return invalid;
    at.* = i + 4;
    return 0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00);
}

inline fn utf8Length(c: u32) usize {
    return @as(usize, 1) + @intFromBool(c >= 0x80) + @intFromBool(c >= 0x800) + @intFromBool(c >= 0x10000);
}

inline fn putUtf8(target: []u8, o: usize, c: u32) Error!usize {
    const size = utf8Length(c);
    if (target.len - o < size) return error.InvalidString;
    const out = target[o..];
    switch (size) {
        1 => out[0] = @intCast(c),
        2 => {
            out[0] = @intCast(0xc0 | (c >> 6));
            out[1] = @intCast(0x80 | (c & 0x3f));
        },
        3 => {
            out[0] = @intCast(0xe0 | (c >> 12));
            out[1] = @intCast(0x80 | ((c >> 6) & 0x3f));
            out[2] = @intCast(0x80 | (c & 0x3f));
        },
        else => {
            out[0] = @intCast(0xf0 | (c >> 18));
            out[1] = @intCast(0x80 | ((c >> 12) & 0x3f));
            out[2] = @intCast(0x80 | ((c >> 6) & 0x3f));
            out[3] = @intCast(0x80 | (c & 0x3f));
        },
    }
    return o + size;
}

inline fn putUtf16(target: []u8, o: usize, c: u32) Error!usize {
    if (c < 0x10000) {
        if (target.len - o < 2) return error.InvalidString;
        std.mem.writeInt(u16, target[o..][0..2], @intCast(c), .little);
        return o + 2;
    }
    if (target.len - o < 4) return error.InvalidString;
    std.mem.writeInt(u16, target[o..][0..2], @intCast(0xd800 + ((c - 0x10000) >> 10)), .little);
    std.mem.writeInt(u16, target[o + 2 ..][0..2], @intCast(0xdc00 + (c & 0x3ff)), .little);
    return o + 4;
}

/// The code points of `bytes`, decoded in the simplest way, or null if it is not valid.
fn reference(bytes: []const u8, form: Form, out: []u21) ?[]u21 {
    var n: usize = 0;
    switch (form) {
        .latin1 => for (bytes) |b| {
            out[n] = b;
            n += 1;
        },
        .utf8 => {
            if (!std.unicode.utf8ValidateSlice(bytes)) return null;
            var it = std.unicode.Utf8View.initUnchecked(bytes).iterator();
            while (it.nextCodepoint()) |c| {
                out[n] = c;
                n += 1;
            }
        },
        .utf16 => {
            var i: usize = 0;
            while (i < bytes.len) : (i += 2) {
                const unit: u21 = std.mem.readInt(u16, bytes[i..][0..2], .little);
                if (unit >= 0xdc00 and unit <= 0xdfff) return null;
                if (unit >= 0xd800 and unit <= 0xdbff) {
                    if (i + 4 > bytes.len) return null;
                    const low: u21 = std.mem.readInt(u16, bytes[i + 2 ..][0..2], .little);
                    if (low < 0xdc00 or low > 0xdfff) return null;
                    out[n] = 0x10000 + (unit - 0xd800) * 0x400 + (low - 0xdc00);
                    i += 2;
                } else out[n] = unit;
                n += 1;
            }
        },
    }
    return out[0..n];
}

/// `chars` in `form`, or null if one does not fit.
fn encode(chars: []const u21, form: Form, out: []u8) ?[]u8 {
    var n: usize = 0;
    for (chars) |c| switch (form) {
        .latin1 => {
            out[n] = std.math.cast(u8, c) orelse return null;
            n += 1;
        },
        .utf8 => n += std.unicode.utf8Encode(c, out[n..]) catch unreachable,
        .utf16 => if (c >= 0x10000) {
            std.mem.writeInt(u16, out[n..][0..2], @intCast(0xd800 + ((c - 0x10000) >> 10)), .little);
            std.mem.writeInt(u16, out[n + 2 ..][0..2], @intCast(0xdc00 + (c & 0x3ff)), .little);
            n += 4;
        } else {
            std.mem.writeInt(u16, out[n..][0..2], @intCast(c), .little);
            n += 2;
        },
    };
    return out[0..n];
}

/// Compare `measure` and `convert` of `source` with the reference, for every target form
/// and at an address that is not aligned.
fn expectLikeReference(source: []const u8, from: Form) !void {
    const testing = std.testing;
    var chars: [1024]u21 = undefined;
    var shifted: [1025]u8 = undefined;
    const input = shifted[1..][0..source.len];
    @memcpy(input, source);
    const decoded = reference(input, from, &chars) orelse {
        try testing.expect(!(from == .utf16 and validUtf16(input)));
        for ([_]Form{ .utf8, .utf16, .latin1 }) |to| {
            if (to == from) continue;
            var target: [1025]u8 = undefined;
            // Every size, also one that a changed source would fill.
            for (0..@min(source.len * 3 + 1, 64)) |size| try testing.expectError(error.InvalidString, convert(input, from, target[1..][0..size], to));
        }
        return;
    };
    const sizes = try measure(input, from);
    if (from == .utf16) try testing.expect(validUtf16(input));
    for ([_]Form{ .utf8, .utf16, .latin1 }) |to| {
        var expected: [1024]u8 = undefined;
        const want = encode(decoded, to, &expected) orelse {
            try testing.expect(sizes.in(to) == null);
            continue;
        };
        try testing.expectEqual(want.len, sizes.in(to).?);
        var target: [1027]u8 = undefined;
        const out = target[3..][0..want.len];
        try convert(input, from, out, to);
        try testing.expectEqualSlices(u8, want, out);
        // A target of another size means that the source changed.
        if (want.len > 0) try testing.expectError(error.InvalidString, convert(input, from, target[3..][0 .. want.len - 1], to));
        try testing.expectError(error.InvalidString, convert(input, from, target[3..][0 .. want.len + 1], to));
    }
}

test "unicode: conversions of random text agree with a simple decoder" {
    var prng: std.Random.DefaultPrng = .init(0x5eed);
    const random = prng.random();
    const kinds = [_][2]u21{ .{ 0, 0x7f }, .{ 0x80, 0xff }, .{ 0x100, 0x7ff }, .{ 0x800, 0xd7ff }, .{ 0xe000, 0xffff }, .{ 0x10000, 0x10ffff } };
    var chars: [80]u21 = undefined;
    var encoded: [400]u8 = undefined;
    for (0..3000) |round| {
        // Mostly ASCII around the width of a vector, with a few others anywhere in it.
        const len = random.uintAtMost(usize, if (round % 2 == 0) 40 else 80);
        const others = random.uintAtMost(usize, 3);
        for (chars[0..len]) |*c| c.* = random.intRangeAtMost(u21, 0x20, 0x7e);
        for (0..@min(others, len)) |_| {
            const kind = kinds[random.uintLessThan(usize, kinds.len)];
            chars[random.uintLessThan(usize, len)] = random.intRangeAtMost(u21, kind[0], kind[1]);
        }
        if (round % 7 == 0) for (chars[0..len]) |*c| {
            const kind = kinds[random.uintLessThan(usize, kinds.len)];
            c.* = random.intRangeAtMost(u21, kind[0], kind[1]);
        };
        for ([_]Form{ .utf8, .utf16, .latin1 }) |from| {
            const valid = encode(chars[0..len], from, &encoded) orelse continue;
            try expectLikeReference(valid, from);
            if (valid.len == 0) continue;
            // The same text with damage: a byte or a unit set to a random value, or cut off.
            var damaged: [400]u8 = undefined;
            @memcpy(damaged[0..valid.len], valid);
            damaged[random.uintLessThan(usize, valid.len)] = random.int(u8);
            try expectLikeReference(damaged[0..valid.len], from);
            if (from == .utf16) {
                const at = random.uintLessThan(usize, valid.len / 2) * 2;
                std.mem.writeInt(u16, damaged[at..][0..2], random.intRangeAtMost(u16, 0xd800, 0xdfff), .little);
                try expectLikeReference(damaged[0..valid.len], from);
                try expectLikeReference(valid[0 .. valid.len - 2], from);
            } else try expectLikeReference(valid[0 .. valid.len - 1], from);
        }
    }
}

test "unicode: invalid sequences are refused" {
    const utf8 = [_][]const u8{
        "\x80",             "\xbf",             "\xc0\x80",         "\xc1\xbf",
        "\xc2",             "\xc2\x41",         "\xe0\x80\x80",     "\xe0\x9f\xbf",
        "\xed\xa0\x80",     "\xed\xbf\xbf",     "\xe1\x80",         "\xef\xbf\x41",
        "\xf0\x80\x80\x80", "\xf0\x8f\xbf\xbf", "\xf4\x90\x80\x80", "\xf5\x80\x80\x80",
        "\xff",             "\xf0\x90\x80",
    };
    for (utf8) |bad| {
        // At the end and in the middle of a run of ASCII that fills a vector.
        var buffer: [64]u8 = undefined;
        for ([_]usize{ 0, 15, 16, 17, 31 }) |before| {
            @memset(buffer[0..before], 'a');
            @memcpy(buffer[before..][0..bad.len], bad);
            @memset(buffer[before + bad.len ..][0..16], 'b');
            try expectLikeReference(buffer[0 .. before + bad.len], .utf8);
            try expectLikeReference(buffer[0 .. before + bad.len + 16], .utf8);
        }
    }
    const utf16 = [_][]const u16{ &.{0xdc00}, &.{0xdfff}, &.{0xd800}, &.{ 0xd800, 0x41 }, &.{ 0xdbff, 0xd800 }, &.{ 0xdc00, 0xd800 } };
    for (utf16) |bad| {
        var buffer: [128]u8 = undefined;
        for ([_]usize{ 0, 7, 8, 9, 15 }) |before| {
            var units: [64]u16 = undefined;
            @memset(units[0..before], 'a');
            @memcpy(units[before..][0..bad.len], bad);
            @memset(units[before + bad.len ..][0..8], 'b');
            const total = before + bad.len + 8;
            for (units[0..total], 0..) |unit, i| std.mem.writeInt(u16, buffer[i * 2 ..][0..2], unit, .little);
            try expectLikeReference(buffer[0 .. total * 2], .utf16);
            try std.testing.expect(!validUtf16(buffer[0 .. total * 2]));
        }
    }
    try std.testing.expectError(error.InvalidString, measure("abc", .utf16));
    try std.testing.expect(!validUtf16("abc"));
}
