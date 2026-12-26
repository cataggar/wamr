pub fn forEachFillOperand(fill: anytype, ctx: anytype, cb: anytype) void {
    cb(ctx, fill.offset);
    cb(ctx, fill.val);
    cb(ctx, fill.len);
}

pub fn checkFill(ctx: anytype, fill: anytype) !void {
    try ctx.expect(fill.offset, .i32, "offset");
    try ctx.expect(fill.len, .i32, "len");
}
