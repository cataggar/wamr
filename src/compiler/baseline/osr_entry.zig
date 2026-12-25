//! OSR continuation synthesis: turn "resume this function at that loop header"
//! into an ordinary Wasm function the SSA pipeline can compile unmodified.
//!
//! The continuation takes every local and every operand-stack value live at the
//! header as parameters. Locals keep their indices, so the original bytecode can
//! be copied verbatim apart from branch depths:
//!
//!     original                          continuation entered at `loop $in`
//!     loop $out                         block $exit
//!       A                                 block $restart
//!       loop $in B end                      <operand stack>
//!       C  (br $out)                        loop $in B end
//!     end                                   C  (br $restart)
//!     D                                     br $exit
//!                                         end
//!                                         loop $out A loop $in B end C end
//!                                       end
//!                                       D
//!
//! Enclosing blocks and `if` arms are reopened as blocks; each enclosing loop is
//! peeled, finishing its current iteration in a private copy before falling into
//! the untouched original loop. Every loop therefore still has a single entry
//! and is optimized exactly as it would be in the whole function.

const std = @import("std");
const types = @import("../../runtime/common/types.zig");
const GlobalSlot = @import("../../runtime/common/global_slots.zig").GlobalSlot;
const opcode_mod = @import("../../runtime/interpreter/opcode.zig");
const leb128 = @import("../../shared/utils/leb128.zig");
const immediates = @import("../../runtime/interpreter/immediates.zig");
const baseline = @import("x86_64.zig");
const emit = @import("x86_64_emit.zig");
const osr = @import("x86_64_osr.zig");
const stk = @import("x86_64_stack.zig");

const Allocator = std.mem.Allocator;
const Opcode = opcode_mod.Opcode;
const ValKind = stk.ValKind;
const Frame = baseline.OsrCaptureFrame;

pub const Error = baseline.BaselineError;

/// Peeling repeats the enclosing loop bodies once per nesting level. Decline
/// deeply nested loops in large functions rather than compile a huge variant.
fn maxContinuationBytes(function_bytes: usize) usize {
    return 16 * 1024 + 4 * function_bytes;
}

/// Alignment of a function start that the optimizing backend's loop padding
/// assumes (`code_layout.block_size`; asserted where both are visible).
pub const body_alignment = 64;

pub const Plan = struct {
    /// Shallow copy of the source module with synthetic signatures appended.
    module: types.WasmModule,
    func: types.WasmFunction,
    state: osr.FrameState,

    /// Native stack a transfer takes below the baseline frame, given that of the
    /// compiled continuation.
    pub fn stackBytes(self: *const Plan, body_bytes: u32) u32 {
        return osr.outgoingBytes(self.state) + body_bytes;
    }

    /// Prefix the compiled continuation `body` with its transfer thunk. The
    /// thunk, at offset 0, is the OSR entry point.
    pub fn link(self: *const Plan, body: []const u8, allocator: Allocator) ![]u8 {
        var code = emit.CodeBuffer.init(allocator);
        errdefer code.deinit();
        const call = try osr.emitTransferThunk(&code, self.state);
        while (code.len() % body_alignment != 0) try code.emitByte(0xCC);
        code.patchRel32(call, code.len());
        try code.emitSlice(body);
        return code.bytes.toOwnedSlice(allocator);
    }
};

/// Plan the OSR entry of function `local_idx` at the loop whose opcode is at
/// `loop_offset`. `opts` must be the options its baseline code was built with.
/// All results are allocated from `arena`.
pub fn plan(
    module: *const types.WasmModule,
    local_idx: u32,
    loop_offset: u32,
    global_offsets: []const GlobalSlot,
    arena: Allocator,
    opts: baseline.FunctionOptions,
) Error!Plan {
    // Re-running the baseline compiler is far cheaper than keeping frame maps
    // for every function, and cannot disagree with the code it generated.
    var capture: baseline.OsrCapture = .{ .allocator = arena, .loop_offset = loop_offset };
    var capture_opts = opts;
    capture_opts.osr_capture = &capture;
    _ = try baseline.compileFunction(module, local_idx, global_offsets, arena, capture_opts);
    const state = capture.state orelse return error.InvalidBytecode;

    const func = &module.functions[local_idx];
    const params = try arena.alloc(types.ValType, state.locals.len + state.stack.len);
    for (params[0..state.locals.len], state.locals) |*p, kind| p.* = valType(kind);
    for (params[state.locals.len..], state.stack) |*p, kind| p.* = valType(kind);

    var writer: Writer = .{
        .arena = arena,
        .source = func.code,
        .frames = capture.frames,
        .stack = state.stack,
        .first_stack_param = @intCast(state.locals.len),
        .limit = maxContinuationBytes(func.code.len),
    };
    try writer.types.appendSlice(arena, module.types);
    try writer.run(loop_offset);

    const signature: types.FuncType = .{ .params = params, .results = module.types[func.type_idx].results };
    const type_idx: u32 = @intCast(writer.types.items.len);
    try writer.types.append(arena, signature);

    var continuation_module = module.*;
    continuation_module.types = writer.types.items;
    return .{
        .module = continuation_module,
        .func = .{
            .type_idx = type_idx,
            .func_type = signature,
            .local_count = 0,
            .locals = &.{},
            .code = writer.out.items,
        },
        .state = state,
    };
}

fn valType(kind: ValKind) types.ValType {
    return switch (kind) {
        .i32 => .i32,
        .i64 => .i64,
        .f32 => .f32,
        .f64 => .f64,
        .funcref => .funcref,
        .externref => .externref,
    };
}

const Writer = struct {
    arena: Allocator,
    source: []const u8,
    /// Frames enclosing the target loop; `frames[0]` is the function.
    frames: []const Frame,
    stack: []const ValKind,
    first_stack_param: u32,
    limit: usize,
    out: std.ArrayList(u8) = .empty,
    types: std.ArrayList(types.FuncType) = .empty,

    /// Branch-depth context of a region being copied.
    const Region = struct {
        /// Innermost still-open entry of `frames`.
        enclosing: usize,
        /// Labels opened by the writer between the region and that frame.
        extra_labels: u32,
        /// Frames opened inside the region so far.
        nested: u32 = 0,
    };

    fn run(self: *Writer, loop_offset: usize) Error!void {
        var pushed: usize = 0;
        for (self.frames[1..]) |frame| {
            if (frame.base_height < pushed or frame.base_height > self.stack.len) return error.InvalidBytecode;
            try self.pushStack(&pushed, frame.base_height);
            try self.openBlock(frame.results);
            if (frame.kind == .loop) try self.openBlock(frame.params);
        }
        try self.pushStack(&pushed, self.stack.len);

        var region: Region = .{ .enclosing = self.frames.len - 1, .extra_labels = 0 };
        var ip = loop_offset;
        while (true) {
            if (ip >= self.source.len or self.out.items.len > self.limit) return error.BaselineUnsupported;
            const op: Opcode = @fromBackingInt(self.source[ip]);
            if (region.nested > 0 or (op != .end and op != .@"else")) {
                try self.copyInstruction(&ip, &region);
                continue;
            }

            // `else` here closes the arm being continued: the other arm is dead.
            const end = if (op == .@"else") try self.findEnd(ip + 1) else ip;
            ip = end + 1;
            if (region.enclosing == 0) {
                if (ip != self.source.len) return error.InvalidBytecode;
                try self.byte(@backingInt(Opcode.end));
                return;
            }
            const frame = self.frames[region.enclosing];
            region.enclosing -= 1;
            if (frame.kind == .loop) {
                try self.byte(@backingInt(Opcode.br));
                try self.unsigned(1);
                try self.byte(@backingInt(Opcode.end));
                try self.copyLoop(frame.start, end, region.enclosing);
            }
            try self.byte(@backingInt(Opcode.end));
        }
    }

    /// Copy the pristine `[start, end]` loop inside its writer-opened exit block.
    fn copyLoop(self: *Writer, start: usize, end: usize, enclosing: usize) Error!void {
        var region: Region = .{ .enclosing = enclosing, .extra_labels = 1 };
        var ip = start;
        while (ip <= end) {
            if (self.out.items.len > self.limit) return error.BaselineUnsupported;
            try self.copyInstruction(&ip, &region);
        }
        if (region.nested != 0) return error.InvalidBytecode;
    }

    fn copyInstruction(self: *Writer, ip: *usize, region: *Region) Error!void {
        const start = ip.*;
        const op: Opcode = @fromBackingInt(self.source[start]);
        ip.* += 1;
        switch (op) {
            .block, .loop, .@"if" => {
                try self.skipBlockType(op, ip);
                region.nested += 1;
            },
            .@"else" => {},
            .end => region.nested -= 1,
            .br, .br_if => {
                const depth = try self.readU32(ip);
                try self.byte(self.source[start]);
                return self.unsigned(try self.mapDepth(depth, region.*));
            },
            .br_table => {
                const count = try self.readU32(ip);
                try self.byte(self.source[start]);
                try self.unsigned(count);
                // `count` targets followed by the default.
                for (0..@as(usize, count) + 1) |_| {
                    const depth = try self.readU32(ip);
                    try self.unsigned(try self.mapDepth(depth, region.*));
                }
                return;
            },
            else => try baseline.skipDeadOpImmediates(op, self.source, ip),
        }
        if (ip.* > self.source.len) return error.InvalidBytecode;
        try self.out.appendSlice(self.arena, self.source[start..ip.*]);
    }

    /// Rebase a source branch depth onto the continuation's label stack. Each
    /// peeled loop contributes two labels, of which the inner one (`$restart`)
    /// stands for the original loop label.
    fn mapDepth(self: *const Writer, depth: u32, region: Region) Error!u32 {
        if (depth < region.nested) return depth;
        const outward = depth - region.nested;
        if (outward > region.enclosing) return error.InvalidBytecode;
        const target = region.enclosing - outward;
        var mapped = depth + region.extra_labels;
        for (self.frames[target + 1 .. region.enclosing + 1]) |frame| {
            if (frame.kind == .loop) mapped += 1;
        }
        return mapped;
    }

    /// Offset of the `end` matching the frame whose body continues at `from`.
    fn findEnd(self: *const Writer, from: usize) Error!usize {
        var ip = from;
        var nested: u32 = 0;
        while (ip < self.source.len) {
            const op: Opcode = @fromBackingInt(self.source[ip]);
            ip += 1;
            switch (op) {
                .block, .loop, .@"if" => {
                    try self.skipBlockType(op, &ip);
                    nested += 1;
                },
                .@"else" => {},
                .end => {
                    if (nested == 0) return ip - 1;
                    nested -= 1;
                },
                else => try baseline.skipDeadOpImmediates(op, self.source, &ip),
            }
        }
        return error.InvalidBytecode;
    }

    fn pushStack(self: *Writer, pushed: *usize, height: usize) Error!void {
        while (pushed.* < height) : (pushed.* += 1) {
            try self.byte(@backingInt(Opcode.local_get));
            try self.unsigned(self.first_stack_param + @as(u32, @intCast(pushed.*)));
        }
    }

    /// Open a block that takes nothing and yields `results`.
    fn openBlock(self: *Writer, results: []const ValKind) Error!void {
        try self.byte(@backingInt(Opcode.block));
        switch (results.len) {
            0 => try self.byte(0x40),
            1 => try self.byte(switch (results[0]) {
                .i32 => 0x7F,
                .i64 => 0x7E,
                .f32 => 0x7D,
                .f64 => 0x7C,
                .funcref => 0x70,
                .externref => 0x6F,
            }),
            else => {
                const values = try self.arena.alloc(types.ValType, results.len);
                for (values, results) |*v, kind| v.* = valType(kind);
                try self.signed(self.types.items.len);
                try self.types.append(self.arena, .{ .params = &.{}, .results = values });
            },
        }
    }

    fn readU32(self: *const Writer, ip: *usize) Error!u32 {
        const r = leb128.readUnsigned(u32, self.source[ip.*..]) catch return error.InvalidBytecode;
        ip.* += r.bytes_read;
        return r.value;
    }

    fn skipBlockType(self: *const Writer, op: Opcode, ip: *usize) Error!void {
        _ = immediates.after(self.source, ip, @backingInt(op)) catch return error.InvalidBytecode;
    }

    fn byte(self: *Writer, b: u8) Error!void {
        try self.out.append(self.arena, b);
    }

    fn unsigned(self: *Writer, value: u32) Error!void {
        var rest = value;
        while (rest >= 0x80) : (rest >>= 7) try self.byte(@as(u8, @truncate(rest)) | 0x80);
        try self.byte(@intCast(rest));
    }

    /// Non-negative signed LEB128, as used by type-index block types.
    fn signed(self: *Writer, value: usize) Error!void {
        var rest = value;
        while (rest >= 0x40) : (rest >>= 7) try self.byte(@as(u8, @truncate(rest & 0x7F)) | 0x80);
        try self.byte(@intCast(rest));
    }
};
