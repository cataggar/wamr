const std = @import("std");
const builtin = @import("builtin");

const Scalar = std.crypto.hash.sha2.Sha256;
const V4u32 = @Vector(4, u32);

pub const Sha256 = struct {
    pub const block_length = Scalar.block_length;
    pub const digest_length = Scalar.digest_length;
    pub const Options = Scalar.Options;

    state: union(enum) {
        scalar: Scalar,
        accelerated: Accelerated,
    },

    pub fn init(options: Options) Sha256 {
        return if (accelerationAvailable())
            .{ .state = .{ .accelerated = .init() } }
        else
            .{ .state = .{ .scalar = Scalar.init(options) } };
    }

    pub fn hash(bytes: []const u8, out: *[digest_length]u8, options: Options) void {
        var state = init(options);
        state.update(bytes);
        state.final(out);
    }

    pub fn update(self: *Sha256, bytes: []const u8) void {
        switch (self.state) {
            .scalar => |*state| state.update(bytes),
            .accelerated => |*state| state.update(bytes),
        }
    }

    pub fn final(self: *Sha256, out: *[digest_length]u8) void {
        switch (self.state) {
            .scalar => |*state| state.final(out),
            .accelerated => |*state| state.final(out),
        }
    }

    pub fn finalResult(self: *Sha256) [digest_length]u8 {
        var result: [digest_length]u8 = undefined;
        self.final(&result);
        return result;
    }
};

var acceleration_state = std.atomic.Value(u8).init(0);

fn accelerationAvailable() bool {
    const cached = acceleration_state.load(.acquire);
    if (cached != 0) return cached == 2;
    const available = detectAcceleration();
    acceleration_state.store(if (available) 2 else 1, .release);
    return available;
}

fn detectAcceleration() bool {
    if (comptime builtin.zig_backend == .stage2_c) return false;
    return switch (builtin.cpu.arch) {
        .x86_64 => if (comptime canCompileX86Sha()) x86ShaAvailable() else false,
        .aarch64 => aarch64ShaAvailable(),
        else => false,
    };
}

fn canCompileX86Sha() bool {
    return builtin.zig_backend != .stage2_x86_64 or
        (builtin.cpu.has(.x86, .sha) and builtin.cpu.has(.x86, .avx));
}

fn x86ShaAvailable() bool {
    const base = cpuid(0, 0);
    if (base.a < 7) return false;
    const leaf1 = cpuid(1, 0);
    const avx_os = leaf1.c & (1 << 27) != 0 and
        leaf1.c & (1 << 28) != 0 and
        xgetbv(0) & 0x6 == 0x6;
    const leaf7 = cpuid(7, 0);
    return avx_os and leaf7.b & (1 << 29) != 0;
}

fn cpuid(leaf: u32, subleaf: u32) struct { a: u32, b: u32, c: u32, d: u32 } {
    var a: u32 = undefined;
    var b: u32 = undefined;
    var c: u32 = undefined;
    var d: u32 = undefined;
    asm volatile ("cpuid"
        : [a] "={eax}" (a),
          [b] "={ebx}" (b),
          [c] "={ecx}" (c),
          [d] "={edx}" (d),
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (subleaf),
    );
    return .{ .a = a, .b = b, .c = c, .d = d };
}

fn xgetbv(index: u32) u64 {
    var low: u32 = undefined;
    var high: u32 = undefined;
    asm volatile ("xgetbv"
        : [low] "={eax}" (low),
          [high] "={edx}" (high),
        : [index] "{ecx}" (index),
    );
    return @as(u64, high) << 32 | low;
}

fn aarch64ShaAvailable() bool {
    return switch (builtin.os.tag) {
        .linux => std.os.linux.getauxval(std.elf.AT.HWCAP) & (1 << 6) != 0,
        .windows => std.os.windows.IsProcessorFeaturePresent(.ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE),
        .macos => true,
        else => builtin.cpu.has(.aarch64, .sha2),
    };
}

const Accelerated = struct {
    state: [8]u32 align(16) = .{
        0x6A09E667,
        0xBB67AE85,
        0x3C6EF372,
        0xA54FF53A,
        0x510E527F,
        0x9B05688C,
        0x1F83D9AB,
        0x5BE0CD19,
    },
    buffer: [64]u8 = undefined,
    buffer_len: u8 = 0,
    total_len: u64 = 0,

    fn init() Accelerated {
        return .{};
    }

    fn update(self: *Accelerated, bytes: []const u8) void {
        var offset: usize = 0;
        if (self.buffer_len != 0 and self.buffer_len + bytes.len >= Sha256.block_length) {
            offset = Sha256.block_length - self.buffer_len;
            @memcpy(self.buffer[self.buffer_len..][0..offset], bytes[0..offset]);
            self.round(&self.buffer);
            self.buffer_len = 0;
        }
        while (offset + Sha256.block_length <= bytes.len) : (offset += Sha256.block_length)
            self.round(bytes[offset..][0..Sha256.block_length]);
        const tail = bytes[offset..];
        @memcpy(self.buffer[self.buffer_len..][0..tail.len], tail);
        self.buffer_len += @intCast(tail.len);
        self.total_len += bytes.len;
    }

    fn final(self: *Accelerated, out: *[Sha256.digest_length]u8) void {
        @memset(self.buffer[self.buffer_len..], 0);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;
        if (Sha256.block_length - self.buffer_len < 8) {
            self.round(&self.buffer);
            @memset(&self.buffer, 0);
        }
        std.mem.writeInt(u64, self.buffer[56..64], self.total_len * 8, .big);
        self.round(&self.buffer);
        for (self.state, 0..) |word, i|
            std.mem.writeInt(u32, out[i * 4 ..][0..4], word, .big);
    }

    const constants = [64]u32{
        0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
        0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
        0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
        0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
        0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
        0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
        0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
        0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
    };

    fn round(self: *Accelerated, block: *const [Sha256.block_length]u8) void {
        if (comptime builtin.zig_backend == .stage2_c) unreachable;
        var schedule: [64]u32 align(16) = undefined;
        for (@as(*align(1) const [16]u32, @ptrCast(block)), 0..) |*word, i|
            schedule[i] = std.mem.readInt(u32, std.mem.asBytes(word), .big);
        switch (builtin.cpu.arch) {
            .x86_64 => if (comptime canCompileX86Sha())
                self.roundX86(&schedule)
            else
                unreachable,
            .aarch64 => self.roundAarch64(&schedule),
            else => unreachable,
        }
    }

    fn roundX86(self: *Accelerated, schedule: *align(16) [64]u32) void {
        // These rounds follow std.crypto.sha2. The standard library selects
        // them at compile time, so a baseline release cannot dispatch to them
        // after CPUID. The 128-bit vpalignr form needs AVX, not AVX2.
        var x: V4u32 = [_]u32{ self.state[5], self.state[4], self.state[1], self.state[0] };
        var y: V4u32 = [_]u32{ self.state[7], self.state[6], self.state[3], self.state[2] };
        const vectors = @as(*[16]V4u32, @ptrCast(schedule));
        comptime var k: u8 = 0;
        inline while (k < 16) : (k += 1) {
            if (k < 12) {
                var tmp = vectors[k];
                vectors[k + 4] = asm (
                    \\sha256msg1 %[next], %[tmp]
                    \\vpalignr $0x4, %[later], %[last], %[result]
                    \\paddd %[tmp], %[result]
                    \\sha256msg2 %[last], %[result]
                    : [tmp] "=&x" (tmp),
                      [result] "=&x" (-> V4u32),
                    : [_] "0" (tmp),
                      [next] "x" (vectors[k + 1]),
                      [later] "x" (vectors[k + 2]),
                      [last] "x" (vectors[k + 3]),
                );
            }
            const words: V4u32 = vectors[k] +% @as(V4u32, constants[4 * k ..][0..4].*);
            y = asm ("sha256rnds2 %[x], %[y]"
                : [y] "=x" (-> V4u32),
                : [_] "0" (y),
                  [x] "x" (x),
                  [_] "{xmm0}" (words),
            );
            x = asm ("sha256rnds2 %[y], %[x]"
                : [x] "=x" (-> V4u32),
                : [_] "0" (x),
                  [y] "x" (y),
                  [_] "{xmm0}" (@as(V4u32, @bitCast(@as(u128, @bitCast(words)) >> 64))),
            );
        }
        self.state[0] +%= x[3];
        self.state[1] +%= x[2];
        self.state[4] +%= x[1];
        self.state[5] +%= x[0];
        self.state[2] +%= y[3];
        self.state[3] +%= y[2];
        self.state[6] +%= y[1];
        self.state[7] +%= y[0];
    }

    fn roundAarch64(self: *Accelerated, schedule: *align(16) [64]u32) void {
        // This is the standard library's ARMv8 SHA-2 round sequence, reached
        // here through runtime feature detection instead of a target feature.
        var x: V4u32 = self.state[0..4].*;
        var y: V4u32 = self.state[4..8].*;
        const vectors = @as(*[16]V4u32, @ptrCast(schedule));
        comptime var k: u8 = 0;
        inline while (k < 16) : (k += 1) {
            if (k > 3) {
                vectors[k] = asm (
                    \\.arch_extension sha2
                    \\sha256su0.4s %[first], %[second]
                    \\sha256su1.4s %[first], %[third], %[fourth]
                    : [first] "=&w" (-> V4u32),
                    : [_] "0" (vectors[k - 4]),
                      [second] "w" (vectors[k - 3]),
                      [third] "w" (vectors[k - 2]),
                      [fourth] "w" (vectors[k - 1]),
                );
            }
            const words: V4u32 = vectors[k] +% @as(V4u32, constants[4 * k ..][0..4].*);
            asm volatile (
                \\.arch_extension sha2
                \\mov.4s v0, %[x]
                \\sha256h.4s %[x], %[y], %[words]
                \\sha256h2.4s %[y], v0, %[words]
                : [x] "=w" (x),
                  [y] "=w" (y),
                : [_] "0" (x),
                  [_] "1" (y),
                  [words] "w" (words),
                : .{ .v0 = true });
        }
        self.state[0..4].* = x +% @as(V4u32, self.state[0..4].*);
        self.state[4..8].* = y +% @as(V4u32, self.state[4..8].*);
    }
};

test "runtime SHA-256 matches standard vectors and split updates" {
    const testing = std.testing;
    const vectors = [_]struct { input: []const u8, hex: []const u8 }{
        .{ .input = "", .hex = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
        .{ .input = "abc", .hex = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" },
        .{ .input = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", .hex = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" },
    };
    for (vectors) |vector| {
        var expected: [Sha256.digest_length]u8 = undefined;
        _ = try std.fmt.hexToBytes(&expected, vector.hex);
        var actual: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(vector.input, &actual, .{});
        try testing.expectEqual(expected, actual);
    }

    var prng = std.Random.DefaultPrng.init(0x5a17_256);
    const random = prng.random();
    var bytes: [4096]u8 = undefined;
    random.bytes(&bytes);
    for ([_]usize{ 0, 1, 7, 55, 56, 63, 64, 65, 127, 128, 129, 1024, 4095, 4096 }) |len| {
        var expected: [Sha256.digest_length]u8 = undefined;
        Scalar.hash(bytes[0..len], &expected, .{});
        var state = Sha256.init(.{});
        var offset: usize = 0;
        while (offset < len) {
            const chunk = @min(1 + random.uintLessThan(usize, 97), len - offset);
            state.update(bytes[offset..][0..chunk]);
            offset += chunk;
        }
        var actual: [Sha256.digest_length]u8 = undefined;
        state.final(&actual);
        try testing.expectEqual(expected, actual);
    }
}
