//! Knows which general-purpose registers still hold what is in a frame slot,
//! so that reading the slot becomes a register move or nothing at all.
//!
//! It watches the emitted words instead of the emitters: whatever writes a
//! register or a slot is seen, and a word it does not know ends all knowledge.

const std = @import("std");
const coalesce_post = @import("coalesce_post.zig");
const emit = @import("emit.zig");

pub const FrameReuse = struct {
    const Entry = struct { reg: u5, offset: u32 };

    entries: [8]Entry = undefined,
    len: u8 = 0,
    /// An address inside the frame is in a register, so stores that do not
    /// name the frame can reach it.
    escaped: bool = false,

    /// Control can arrive here from elsewhere.
    pub fn join(self: *FrameReuse) void {
        self.len = 0;
    }

    pub fn startBlock(self: *FrameReuse) void {
        self.* = .{};
    }

    /// Accounts for `word`, which is about to be emitted.
    pub fn observe(self: *FrameReuse, word: u32) void {
        if (formsFrameAddress(word)) {
            self.escaped = true;
            self.len = 0;
        }
        if (self.len == 0) return;
        const effect = coalesce_post.decode(word);
        // Calls and branches are among the words that do not decode.
        if (!effect.decoded) return self.join();
        if (effect.writes != 0) self.dropRegisters(effect.writes);
        if (storeToFrame(word)) |stored| switch (stored) {
            .exact => |s| self.dropSlots(s.offset, s.size),
            .unknown => self.join(),
        };
    }

    /// `reg` and the slot at `offset` now hold the same 64 bits.
    pub fn record(self: *FrameReuse, reg: emit.Reg, offset: u32) void {
        if (self.escaped or reg == emit.Reg.xzr) return;
        if (self.len == self.entries.len) {
            std.mem.copyForwards(Entry, self.entries[0 .. self.entries.len - 1], self.entries[1..]);
            self.len -= 1;
        }
        self.entries[self.len] = .{ .reg = reg.encoding(), .offset = offset };
        self.len += 1;
    }

    /// A register that holds the slot at `offset`, `preferred` if it is one.
    pub fn holderOf(self: *const FrameReuse, offset: u32, preferred: emit.Reg) ?emit.Reg {
        var found: ?emit.Reg = null;
        for (self.entries[0..self.len]) |e| if (e.offset == offset) {
            const reg: emit.Reg = @fromBackingInt(e.reg);
            if (reg == preferred) return reg;
            found = reg;
        };
        return found;
    }

    fn dropRegisters(self: *FrameReuse, written: u32) void {
        var kept: u8 = 0;
        for (self.entries[0..self.len]) |e| if (written & (@as(u32, 1) << e.reg) == 0) {
            self.entries[kept] = e;
            kept += 1;
        };
        self.len = kept;
    }

    fn dropSlots(self: *FrameReuse, offset: u32, size: u32) void {
        var kept: u8 = 0;
        for (self.entries[0..self.len]) |e| if (e.offset + 8 <= offset or offset + size <= e.offset) {
            self.entries[kept] = e;
            kept += 1;
        };
        self.len = kept;
    }
};

const fp: u32 = emit.Reg.fp.encoding();
const sp: u32 = emit.Reg.sp.encoding();

/// ADD and SUB that read the frame or stack pointer, except to move the latter.
fn formsFrameAddress(word: u32) bool {
    if (word & 31 == sp) return false;
    const rn = (word >> 5) & 31;
    const immediate = (word & 0x1F000000) == 0x11000000;
    if (immediate) return rn == fp or rn == sp;
    if ((word & 0x1F000000) != 0x0B000000) return false;
    // Only the extended form names SP; in the shifted form 31 is XZR.
    const extended = word & (1 << 21) != 0;
    return rn == fp or (word >> 16) & 31 == fp or (extended and rn == sp);
}

const Stored = union(enum) {
    exact: struct { offset: u32, size: u32 },
    unknown,
};

fn storeToFrame(word: u32) ?Stored {
    const rn = (word >> 5) & 31;
    if (rn != fp and rn != sp) return null;
    if ((word & 0x3B000000) == 0x39000000) {
        const vector = word & (1 << 26) != 0;
        const opc = (word >> 22) & 3;
        const log2: u5 = if (vector and opc >= 2) 4 else @intCast(word >> 30);
        if (opc != 0 and !(vector and opc == 2)) return null;
        // SP moves around calls, so only offsets from FP name a slot.
        if (rn == sp) return .unknown;
        return .{ .exact = .{ .offset = ((word >> 10) & 0xFFF) << log2, .size = @as(u32, 1) << log2 } };
    }
    const memory = (word & 0x0A000000) == 0x08000000;
    const load = word & (1 << 22) != 0;
    return if (memory and !load) .unknown else null;
}

const testing = std.testing;

/// What `FrameReuse` claims after some instructions, against a machine that
/// executes them.
const Model = struct {
    code: emit.CodeBuffer,
    regs: [32]u64 = undefined,
    slots: [16]u64 = undefined,

    fn expectTruth(self: *Model) !void {
        for (self.code.frame_reuse.entries[0..self.code.frame_reuse.len]) |e| {
            try testing.expectEqual(self.slots[e.offset / 8], self.regs[e.reg]);
        }
    }
};

test "frame_reuse: every claim is true after random stores, loads and moves" {
    var prng = std.Random.DefaultPrng.init(0xF4A3E);
    const random = prng.random();
    var claims: usize = 0;
    for (0..200) |_| {
        var m: Model = .{ .code = .init(testing.allocator) };
        defer m.code.deinit();
        m.code.frame_reuse.startBlock();
        for (&m.regs) |*r| r.* = random.int(u64);
        for (&m.slots) |*s| s.* = random.int(u64);
        for (0..60) |_| {
            const a: emit.Reg = @fromBackingInt(random.uintLessThan(u5, 18));
            const b: emit.Reg = @fromBackingInt(random.uintLessThan(u5, 18));
            const slot = random.uintLessThan(u12, 16);
            const offset = @as(u32, slot) * 8;
            switch (random.uintLessThan(u8, 8)) {
                0, 1 => {
                    try m.code.strImm(a, .fp, slot);
                    m.slots[slot] = m.regs[a.encoding()];
                    m.code.frame_reuse.record(a, offset);
                },
                2, 3 => {
                    if (m.code.frame_reuse.holderOf(offset, a)) |r| {
                        claims += 1;
                        try testing.expectEqual(m.slots[slot], m.regs[r.encoding()]);
                    }
                    try m.code.ldrImm(a, .fp, slot);
                    m.regs[a.encoding()] = m.slots[slot];
                    m.code.frame_reuse.record(a, offset);
                },
                4 => {
                    try m.code.movRegReg(a, b);
                    m.regs[a.encoding()] = m.regs[b.encoding()];
                },
                5 => {
                    try m.code.addRegReg(a, a, b);
                    m.regs[a.encoding()] +%= m.regs[b.encoding()];
                },
                6 => { // str w, half a slot
                    try m.code.emit32(0xB90003A0 | (@as(u32, slot) * 2 + 1) << 10 | @as(u32, b.encoding()));
                    m.slots[slot] = (m.slots[slot] & 0xFFFF_FFFF) | (m.regs[b.encoding()] << 32);
                },
                else => { // str q, two slots
                    const at = slot & ~@as(u12, 1);
                    try m.code.emit32(0x3D8003A0 | @as(u32, at / 2) << 10);
                    m.slots[at] = 1;
                    m.slots[at + 1] = 2;
                },
            }
            try m.expectTruth();
        }
    }
    try testing.expect(claims > 500);
}

test "frame_reuse: calls, joins and addresses of the frame end all knowledge" {
    var code = emit.CodeBuffer.init(testing.allocator);
    defer code.deinit();
    const Case = struct { word: u32, keeps: bool };
    for ([_]Case{
        .{ .word = 0x94000000, .keeps = false }, // bl
        .{ .word = 0xD63F0200, .keeps = false }, // blr x16
        .{ .word = 0x910043A1, .keeps = false }, // add x1, x29, #16
        .{ .word = 0x8B1D0021, .keeps = false }, // add x1, x1, x29
        .{ .word = 0x910003E1, .keeps = false }, // mov x1, sp
        .{ .word = 0xA90107A0, .keeps = false }, // stp x0, x1, [x29, #16]
        .{ .word = 0xF90003E1, .keeps = false }, // str x1, [sp]
        .{ .word = 0xF80083A1, .keeps = false }, // stur x1, [x29, #8]
        .{ .word = 0xF9000681, .keeps = true }, // str x1, [x20, #8]
        .{ .word = 0xCB0203E1, .keeps = true }, // neg x1, x2
        .{ .word = 0xD10083FF, .keeps = true }, // sub sp, sp, #32
    }) |case| {
        code.frame_reuse.startBlock();
        try code.strImm(.x5, .fp, 9);
        code.frame_reuse.record(.x5, 72);
        try code.emit32(case.word);
        try testing.expectEqual(case.keeps, code.frame_reuse.holderOf(72, .x5) != null);
    }
    code.frame_reuse.startBlock();
    code.frame_reuse.record(.x5, 72);
    code.patch32(0, 0xD503201F);
    try testing.expectEqual(null, code.frame_reuse.holderOf(72, .x5));
}
