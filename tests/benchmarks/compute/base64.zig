//! Standard RFC 4648 Base64 encode/decode round-trip kernel.
const guest = @import("guest.zig");

const plain_len: usize = 65_536;
const encoded_len: usize = ((plain_len + 2) / 3) * 4;

const encode_table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

const decode_table: [256]u8 = blk: {
    var table: [256]u8 = @splat(0xff);
    for (encode_table, 0..) |ch, idx| {
        table[ch] = @intCast(idx);
    }
    table['='] = 0;
    break :blk table;
};

var plain: [plain_len]u8 = undefined;
var encoded: [encoded_len]u8 = undefined;
var decoded: [plain_len]u8 = undefined;

noinline fn encode(src: []const u8, dst: []u8) usize {
    var si: usize = 0;
    var di: usize = 0;
    while (si + 3 <= src.len) : (si += 3) {
        const v: u32 = (@as(u32, src[si]) << 16) | (@as(u32, src[si + 1]) << 8) | @as(u32, src[si + 2]);
        dst[di] = encode_table[(v >> 18) & 0x3f];
        dst[di + 1] = encode_table[(v >> 12) & 0x3f];
        dst[di + 2] = encode_table[(v >> 6) & 0x3f];
        dst[di + 3] = encode_table[v & 0x3f];
        di += 4;
    }
    const rem = src.len - si;
    if (rem == 1) {
        const v: u32 = @as(u32, src[si]) << 16;
        dst[di] = encode_table[(v >> 18) & 0x3f];
        dst[di + 1] = encode_table[(v >> 12) & 0x3f];
        dst[di + 2] = '=';
        dst[di + 3] = '=';
        di += 4;
    } else if (rem == 2) {
        const v: u32 = (@as(u32, src[si]) << 16) | (@as(u32, src[si + 1]) << 8);
        dst[di] = encode_table[(v >> 18) & 0x3f];
        dst[di + 1] = encode_table[(v >> 12) & 0x3f];
        dst[di + 2] = encode_table[(v >> 6) & 0x3f];
        dst[di + 3] = '=';
        di += 4;
    }
    return di;
}

noinline fn decode(src: []const u8, dst: []u8) usize {
    var si: usize = 0;
    var di: usize = 0;
    while (si + 4 <= src.len) : (si += 4) {
        const a: u32 = decode_table[src[si]];
        const b: u32 = decode_table[src[si + 1]];
        const c: u32 = decode_table[src[si + 2]];
        const d: u32 = decode_table[src[si + 3]];
        const v = (a << 18) | (b << 12) | (c << 6) | d;
        dst[di] = @truncate(v >> 16);
        di += 1;
        if (src[si + 2] != '=') {
            dst[di] = @truncate(v >> 8);
            di += 1;
        }
        if (src[si + 3] != '=') {
            dst[di] = @truncate(v);
            di += 1;
        }
    }
    return di;
}

export fn _start() void {
    const iters = guest.blackBox(u32, 240);
    var seed: u32 = 0x9e37_79b9;
    for (&plain) |*b| {
        seed = seed *% 1103515245 +% 12345;
        b.* = @truncate(seed >> 16);
    }

    var checksum: u64 = 0x6464_6464_0000_0001;
    var iter: u32 = 0;
    while (iter < iters) : (iter += 1) {
        plain[(iter * 131) & (plain_len - 1)] ^= @truncate(iter +% 0x5a);
        const enc_n = encode(&plain, &encoded);
        const dec_n = decode(encoded[0..enc_n], &decoded);

        var mismatches: u64 = if (dec_n == plain_len) 0 else 0xdead;
        var i: usize = 0;
        while (i < plain_len) : (i += 64) {
            if (decoded[i] != plain[i]) mismatches += 1;
        }
        checksum = guest.mix64(checksum, (@as(u64, enc_n) << 16) ^ @as(u64, decoded[iter & (plain_len - 1)]) ^ mismatches);
    }

    guest.printChecksum("base64", checksum);
}
