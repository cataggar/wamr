const std = @import("std");
const zabt = @import("zabt");

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedInputAndOutput;
    const cwd = std.Io.Dir.cwd();
    const source = try cwd.readFileAlloc(init.io, args[1], allocator, .limited(zabt.max_input_file_size));
    defer allocator.free(source);
    var module = try zabt.text.Parser.parseModule(allocator, source);
    defer module.deinit();
    // The pinned Zabt validator rejects its own null-funcref sentinel.
    // The matching zamrc loader validates the emitted wasm instead.
    const bytes = try zabt.binary.writer.writeModule(allocator, &module);
    defer allocator.free(bytes);
    try cwd.writeFile(init.io, .{ .sub_path = args[2], .data = bytes });
}
