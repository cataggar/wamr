//! Standard WebAssembly C API (`include/wasm.h` + `include/wasi.h` +
//! `include/wamr_ext.h`) backed by WAMR's interpreter, AOT, and JIT engines.

const std = @import("std");
const builtin = @import("builtin");
const config = @import("../../config.zig");

pub const c_types = @import("c_types.zig");
pub const vec = @import("vec.zig");
pub const refs = @import("refs.zig");
pub const types = @import("types.zig");
pub const engine = @import("engine.zig");
pub const wasi = @import("wasi.zig");
pub const module = @import("module.zig");
pub const externs = @import("externs.zig");
pub const func = @import("func.zig");
pub const instance = @import("instance.zig");
pub const ext = @import("ext.zig");

// Force every `export fn` across all C-API submodules to be analyzed and
// emitted into static library archives (`libwamr.a`).
comptime {
    for (.{ vec, refs, types, engine, wasi, module, externs, func, instance, ext }) |m| {
        for (std.meta.declarations(m)) |decl_name| {
            _ = &@field(m, decl_name);
        }
    }
}

test {
    _ = @import("security_tests.zig");
    _ = @import("shared_table_tests.zig");
    _ = @import("memory_grow_tests.zig");
}

// ---------------------------------------------------------------------------
// Focused unit & security regression tests
// ---------------------------------------------------------------------------

const testing = std.testing;

/// (module (func (export "add") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add))
const test_add_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01,
    0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x07, 0x01,
    0x03, 'a',  'd',  'd',  0x00, 0x00, 0x0a, 0x09,
    0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a,
    0x0b,
};

/// (module
///   (import "env" "cb" (func $cb (param i32) (result i32)))
///   (func (export "run") (param i32) (result i32) local.get 0 call $cb))
const test_import_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x02, 0x0a, 0x01, 0x03, 'e',  'n',  'v',  0x02,
    'c',  'b',  0x00, 0x00, 0x03, 0x02, 0x01, 0x00,
    0x07, 0x07, 0x01, 0x03, 'r',  'u',  'n',  0x00,
    0x01, 0x0a, 0x08, 0x01, 0x06, 0x00, 0x20, 0x00,
    0x10, 0x00, 0x0b,
};

/// Exports "tbl" (table 1 4 funcref), "mem" (memory 1 4), "double", "call_ind", "load32".
const test_table_mem_grow_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x0c, 0x02, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x03, 0x04,
    0x03, 0x00, 0x01, 0x00, 0x04, 0x05, 0x01, 0x70,
    0x01, 0x01, 0x04, 0x05, 0x04, 0x01, 0x01, 0x01,
    0x04, 0x07, 0x2a, 0x05, 0x03, 't',  'b',  'l',
    0x01, 0x00, 0x03, 'm',  'e',  'm',  0x02, 0x00,
    0x06, 'd',  'o',  'u',  'b',  'l',  'e',  0x00,
    0x00, 0x08, 'c',  'a',  'l',  'l',  '_',  'i',
    'n',  'd',  0x00, 0x01, 0x06, 'l',  'o',  'a',
    'd',  '3',  '2',  0x00, 0x02, 0x09, 0x07, 0x01,
    0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x0a, 0x1b,
    0x03, 0x07, 0x00, 0x20, 0x00, 0x20, 0x00, 0x6a,
    0x0b, 0x09, 0x00, 0x20, 0x01, 0x20, 0x00, 0x11,
    0x00, 0x00, 0x0b, 0x07, 0x00, 0x20, 0x00, 0x28,
    0x02, 0x00, 0x0b,
};

/// Instance A: (global i32 (i32.const 1000)) (func (export "get") (result i32) global.get 0)
const test_inst_a_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x03,
    0x02, 0x01, 0x00, 0x06, 0x07, 0x01, 0x7f, 0x00,
    0x41, 0xe8, 0x07, 0x0b, 0x07, 0x07, 0x01, 0x03,
    'g',  'e',  't',  0x00, 0x00, 0x0a, 0x06, 0x01,
    0x04, 0x00, 0x23, 0x00, 0x0b,
};

/// Instance B: (global i32 (i32.const 2000)) (table (export "tbl") 1 4 funcref) (func (export "call0") (result i32) ...)
const test_inst_b_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x03,
    0x02, 0x01, 0x00, 0x04, 0x05, 0x01, 0x70, 0x01,
    0x01, 0x04, 0x06, 0x07, 0x01, 0x7f, 0x00, 0x41,
    0xd0, 0x0f, 0x0b, 0x07, 0x0f, 0x02, 0x03, 't',
    'b',  'l',  0x01, 0x00, 0x05, 'c',  'a',  'l',
    'l',  '0',  0x00, 0x00, 0x0a, 0x09, 0x01, 0x07,
    0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x0b,
};

/// (import "env" "echo" (func (param externref) (result externref))) (func (export "pass") ...)
const test_externref_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x6f, 0x01, 0x6f,
    0x02, 0x0c, 0x01, 0x03, 'e',  'n',  'v',  0x04,
    'e',  'c',  'h',  'o',  0x00, 0x00, 0x03, 0x02,
    0x01, 0x00, 0x07, 0x08, 0x01, 0x04, 'p',  'a',
    's',  's',  0x00, 0x01, 0x0a, 0x08, 0x01, 0x06,
    0x00, 0x20, 0x00, 0x10, 0x00, 0x0b,
};

/// Two mutable globals + host callback testing single-slot live global sync.
const test_two_globals_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x08, 0x02, 0x60, 0x00, 0x00, 0x60, 0x00,
    0x01, 0x7f, 0x02, 0x0c, 0x01, 0x03, 'e',  'n',
    'v',  0x04, 'b',  'u',  'm',  'p',  0x00, 0x00,
    0x03, 0x02, 0x01, 0x01, 0x06, 0x0b, 0x02, 0x7f,
    0x01, 0x41, 0x0a, 0x0b, 0x7f, 0x01, 0x41, 0x14,
    0x0b, 0x07, 0x11, 0x03, 0x02, 'g',  '0',  0x03,
    0x00, 0x02, 'g',  '1',  0x03, 0x01, 0x03, 'r',
    'u',  'n',  0x00, 0x01, 0x0a, 0x10, 0x01, 0x0e,
    0x00, 0x41, 0xe7, 0x07, 0x24, 0x01, 0x10, 0x00,
    0x23, 0x00, 0x23, 0x01, 0x6a, 0x0b,
};

/// Shared-table exporter: imports env.tbl (1..4 funcref), puts f0 (returns 777) at tbl[0].
const test_shared_tbl_exporter_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x02,
    0x0e, 0x01, 0x03, 'e',  'n',  'v',  0x03, 't',
    'b',  'l',  0x01, 0x70, 0x01, 0x01, 0x04, 0x03,
    0x02, 0x01, 0x00, 0x09, 0x07, 0x01, 0x00, 0x41,
    0x00, 0x0b, 0x01, 0x00, 0x0a, 0x07, 0x01, 0x05,
    0x00, 0x41, 0x89, 0x06, 0x0b,
};

/// Shared-table caller: imports env.tbl (1..4 funcref), exports call0 -> call_indirect(0).
const test_shared_tbl_caller_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x02,
    0x0e, 0x01, 0x03, 'e',  'n',  'v',  0x03, 't',
    'b',  'l',  0x01, 0x70, 0x01, 0x01, 0x04, 0x03,
    0x02, 0x01, 0x00, 0x07, 0x09, 0x01, 0x05, 'c',
    'a',  'l',  'l',  '0',  0x00, 0x00, 0x0a, 0x09,
    0x01, 0x07, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00,
    0x0b,
};

/// Module importing a 16-param host function (exceeds 15-arg AOT trampoline limit).
const test_wide_16_params_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x15, 0x01, 0x60, 0x10, 0x7f, 0x7f, 0x7f,
    0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f,
    0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x01, 0x7f, 0x02,
    0x0c, 0x01, 0x03, 'e',  'n',  'v',  0x04, 'w',
    'i',  'd',  'e',  0x00, 0x00,
};

/// Module importing a multi-result host function `(i32) -> (i32, i32)`.
const test_multi_res_import_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x07, 0x01, 0x60, 0x01, 0x7f, 0x02, 0x7f,
    0x7f, 0x02, 0x0c, 0x01, 0x03, 'e',  'n',  'v',
    0x04, 'p',  'a',  'i',  'r',  0x00, 0x00,
};

/// Imports mutable funcref env.gf. `set` stores `ref.func is_null` in it.
const test_mut_funcref_global_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x08, 0x02, 0x60, 0x00, 0x01, 0x7f, 0x60,
    0x00, 0x00, 0x02, 0x0b, 0x01, 0x03, 'e',  'n',
    'v',  0x02, 'g',  'f',  0x03, 0x70, 0x01, 0x03,
    0x03, 0x02, 0x00, 0x01, 0x07, 0x11, 0x02, 0x07,
    'i',  's',  '_',  'n',  'u',  'l',  'l',  0x00,
    0x00, 0x03, 's',  'e',  't',  0x00, 0x01, 0x09,
    0x05, 0x01, 0x03, 0x00, 0x01, 0x00, 0x0a, 0x0e,
    0x02, 0x05, 0x00, 0x23, 0x00, 0xd1, 0x0b, 0x06,
    0x00, 0xd2, 0x00, 0x24, 0x00, 0x0b,
};

/// Module importing env.get_fn () -> funcref and exporting call_cb() -> i32 (ref.is_null).
const test_interp_funcref_cb_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x09, 0x02, 0x60, 0x00, 0x01, 0x70, 0x60,
    0x00, 0x01, 0x7f, 0x02, 0x0e, 0x01, 0x03, 'e',
    'n',  'v',  0x06, 'g',  'e',  't',  '_',  'f',
    'n',  0x00, 0x00, 0x03, 0x02, 0x01, 0x01, 0x07,
    0x0b, 0x01, 0x07, 'c',  'a',  'l',  'l',  '_',
    'c',  'b',  0x00, 0x01, 0x0a, 0x07, 0x01, 0x05,
    0x00, 0x10, 0x00, 0xd1, 0x0b,
};

/// Active elem sets env.tbl[0] = f0 (returns 777), then (start f1) traps.
const test_elem_start_trap_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x08, 0x02, 0x60, 0x00, 0x01, 0x7f, 0x60,
    0x00, 0x00, 0x02, 0x0e, 0x01, 0x03, 'e',  'n',
    'v',  0x03, 't',  'b',  'l',  0x01, 0x70, 0x01,
    0x01, 0x04, 0x03, 0x03, 0x02, 0x00, 0x01, 0x08,
    0x01, 0x01, 0x09, 0x07, 0x01, 0x00, 0x41, 0x00,
    0x0b, 0x01, 0x00, 0x0a, 0x0b, 0x02, 0x05, 0x00,
    0x41, 0x89, 0x06, 0x0b, 0x03, 0x00, 0x00, 0x0b,
};

/// Imports env.on_start ()->() and env.tbl (table 1 4 funcref).
/// (start) calls on_start (which grows tbl via host wasm_table_grow), then calls tbl[2](21) -> global res.
const test_start_table_grow_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x09, 0x02, 0x60, 0x00, 0x00, 0x60, 0x01,
    0x7f, 0x01, 0x7f, 0x02, 0x1d, 0x02, 0x03, 'e',
    'n',  'v',  0x08, 'o',  'n',  '_',  's',  't',
    'a',  'r',  't',  0x00, 0x00, 0x03, 'e',  'n',
    'v',  0x03, 't',  'b',  'l',  0x01, 0x70, 0x01,
    0x01, 0x04, 0x03, 0x02, 0x01, 0x00, 0x06, 0x06,
    0x01, 0x7f, 0x01, 0x41, 0x00, 0x0b, 0x07, 0x07,
    0x01, 0x03, 'r',  'e',  's',  0x03, 0x00, 0x08,
    0x01, 0x01, 0x0a, 0x0f, 0x01, 0x0d, 0x00, 0x10,
    0x00, 0x41, 0x15, 0x41, 0x02, 0x11, 0x01, 0x00,
    0x24, 0x00, 0x0b,
};

/// Exports "tbl" (table 1 6000 funcref) and "call_ind" (i32, i32) -> i32.
const test_table_6000_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x0c, 0x02, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x03, 0x02,
    0x01, 0x01, 0x04, 0x06, 0x01, 0x70, 0x01, 0x01,
    0xf0, 0x2e, 0x07, 0x12, 0x02, 0x03, 't',  'b',
    'l',  0x01, 0x00, 0x08, 'c',  'a',  'l',  'l',
    '_',  'i',  'n',  'd',  0x00, 0x00, 0x0a, 0x0b,
    0x01, 0x09, 0x00, 0x20, 0x01, 0x20, 0x00, 0x11,
    0x00, 0x00, 0x0b,
};

/// (func (export "is_null") (param funcref) (result i32) local.get 0 ref.is_null)
const test_funcref_arg_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x70, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00, 0x07, 0x0b, 0x01, 0x07,
    'i',  's',  '_',  'n',  'u',  'l',  'l',  0x00,
    0x00, 0x0a, 0x07, 0x01, 0x05, 0x00, 0x20, 0x00,
    0xd1, 0x0b,
};

/// Imports observe(funcref), exports a table, local funcref producers, and guest table mutation.
const test_aot_ref_regression_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x11, 0x04, 0x60,
    0x00, 0x01, 0x7f, 0x60, 0x01, 0x70, 0x01, 0x7f, 0x60, 0x00, 0x01, 0x70,
    0x60, 0x00, 0x00, 0x02, 0x0f, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x07, 0x6f,
    0x62, 0x73, 0x65, 0x72, 0x76, 0x65, 0x00, 0x01, 0x03, 0x07, 0x06, 0x00,
    0x02, 0x00, 0x02, 0x03, 0x03, 0x04, 0x04, 0x01, 0x70, 0x00, 0x01, 0x07,
    0x47, 0x06, 0x05, 0x74, 0x61, 0x62, 0x6c, 0x65, 0x01, 0x00, 0x09, 0x67,
    0x65, 0x74, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x00, 0x02, 0x0a, 0x73,
    0x65, 0x6e, 0x64, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x00, 0x03, 0x0b,
    0x72, 0x65, 0x74, 0x75, 0x72, 0x6e, 0x5f, 0x73, 0x6c, 0x6f, 0x74, 0x00,
    0x04, 0x08, 0x73, 0x65, 0x74, 0x5f, 0x6e, 0x75, 0x6c, 0x6c, 0x00, 0x05,
    0x09, 0x73, 0x65, 0x74, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x00, 0x06,
    0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x01, 0x0a, 0x2c, 0x06,
    0x05, 0x00, 0x41, 0xcd, 0x00, 0x0b, 0x04, 0x00, 0xd2, 0x01, 0x0b, 0x06,
    0x00, 0xd2, 0x01, 0x10, 0x00, 0x0b, 0x06, 0x00, 0x41, 0x00, 0x25, 0x00,
    0x0b, 0x08, 0x00, 0x41, 0x00, 0xd0, 0x70, 0x26, 0x00, 0x0b, 0x08, 0x00,
    0x41, 0x00, 0xd2, 0x01, 0x26, 0x00, 0x0b,
};

/// Imports a mutable externref global and clears it from guest code.
const test_aot_externref_global_mutation_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60,
    0x00, 0x00, 0x02, 0x0a, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x01, 0x67, 0x03,
    0x6f, 0x01, 0x03, 0x02, 0x01, 0x00, 0x07, 0x09, 0x01, 0x05, 0x63, 0x6c,
    0x65, 0x61, 0x72, 0x00, 0x00, 0x0a, 0x08, 0x01, 0x06, 0x00, 0xd0, 0x6f,
    0x24, 0x00, 0x0b,
};

/// Exports a mutable funcref global plus guest clear/replace operations.
const test_funcref_global_mutation_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x60,
    0x00, 0x01, 0x7f, 0x60, 0x00, 0x00, 0x03, 0x05, 0x04, 0x00, 0x00, 0x01,
    0x01, 0x06, 0x06, 0x01, 0x70, 0x01, 0xd2, 0x00, 0x0b, 0x07, 0x1d, 0x05,
    0x01, 0x67, 0x03, 0x00, 0x01, 0x61, 0x00, 0x00, 0x01, 0x62, 0x00, 0x01,
    0x05, 0x63, 0x6c, 0x65, 0x61, 0x72, 0x00, 0x02, 0x05, 0x73, 0x65, 0x74,
    0x5f, 0x62, 0x00, 0x03, 0x0a, 0x19, 0x04, 0x04, 0x00, 0x41, 0x0b, 0x0b,
    0x04, 0x00, 0x41, 0x16, 0x0b, 0x06, 0x00, 0xd0, 0x70, 0x24, 0x00, 0x0b,
    0x06, 0x00, 0xd2, 0x01, 0x24, 0x00, 0x0b,
};

/// Imports a funcref table and clears slot zero from interpreter guest code.
const test_interp_table_mutator_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60,
    0x00, 0x00, 0x02, 0x0f, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x05, 0x74, 0x61,
    0x62, 0x6c, 0x65, 0x01, 0x70, 0x00, 0x01, 0x03, 0x02, 0x01, 0x00, 0x07,
    0x09, 0x01, 0x05, 0x63, 0x6c, 0x65, 0x61, 0x72, 0x00, 0x00, 0x0a, 0x0a,
    0x01, 0x08, 0x00, 0x41, 0x00, 0xd0, 0x70, 0x26, 0x00, 0x0b,
};

/// Imports typed funcref table `(table 1 (ref null 0))` and global `(global (mut (ref null 0)))`.
const test_typed_funcref_table_import_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x02, 0x0d, 0x01, 0x03, 'e',  'n',  'v',  0x02,
    't',  't',  0x01, 0x63, 0x00, 0x00, 0x01,
};

const test_typed_funcref_global_import_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x02, 0x0c, 0x01, 0x03, 'e',  'n',  'v',  0x02,
    't',  'g',  0x03, 0x63, 0x00, 0x01,
};

/// Exports a mutable typed funcref global initialized with a local function.
const test_mut_typed_funcref_global_export_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00, 0x06, 0x07, 0x01, 0x63,
    0x00, 0x01, 0xd2, 0x00, 0x0b, 0x07, 0x05, 0x01,
    0x01, 'g',  0x03, 0x00, 0x09, 0x05, 0x01, 0x03,
    0x00, 0x01, 0x00, 0x0a, 0x06, 0x01, 0x04, 0x00,
    0x20, 0x00, 0x0b,
};

/// Locally mutates a typed funcref global and calls the stored function.
const test_local_mut_typed_funcref_global_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x03,
    0x03, 0x02, 0x00, 0x00, 0x06, 0x07, 0x01, 0x63,
    0x00, 0x01, 0xd0, 0x00, 0x0b, 0x07, 0x07, 0x01,
    0x03, 'r',  'u',  'n',  0x00, 0x01, 0x09, 0x05,
    0x01, 0x03, 0x00, 0x01, 0x00, 0x0a, 0x11, 0x02,
    0x04, 0x00, 0x41, 0x2a, 0x0b, 0x0a, 0x00, 0xd2,
    0x00, 0x24, 0x00, 0x23, 0x00, 0x14, 0x00, 0x0b,
};

/// Exports an immutable typed funcref global and typed table containing f0 -> 111.
const test_funcref_provenance_exporter_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x03,
    0x02, 0x01, 0x00, 0x04, 0x05, 0x01, 0x63, 0x00,
    0x00, 0x01, 0x06, 0x07, 0x01, 0x63, 0x00, 0x00,
    0xd2, 0x00, 0x0b, 0x07, 0x09, 0x02, 0x01, 'g',
    0x03, 0x00, 0x01, 't',  0x01, 0x00, 0x09, 0x10,
    0x02, 0x03, 0x00, 0x01, 0x00, 0x06, 0x00, 0x41,
    0x00, 0x0b, 0x63, 0x00, 0x01, 0xd2, 0x00, 0x0b,
    0x0a, 0x07, 0x01, 0x05, 0x00, 0x41, 0xef, 0x00,
    0x0b,
};

/// Re-exports imported g/t and defines its own f0 -> 222 at the same function index.
const test_funcref_provenance_reexporter_wasm = [_]u8{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x02,
    0x16, 0x02, 0x03, 'e',  'n',  'v',  0x01, 'g',
    0x03, 0x63, 0x00, 0x00, 0x03, 'e',  'n',  'v',
    0x01, 't',  0x01, 0x63, 0x00, 0x00, 0x01, 0x03,
    0x02, 0x01, 0x00, 0x07, 0x0f, 0x03, 0x01, 'g',
    0x03, 0x00, 0x01, 't',  0x01, 0x00, 0x03, 'o',
    'w',  'n',  0x00, 0x00, 0x0a, 0x07, 0x01, 0x05,
    0x00, 0x41, 0xde, 0x01, 0x0b,
};

fn makeFuncType1_1(p_kind: c_types.WasmValKind, r_kind: c_types.WasmValKind) *c_types.WasmFunctype {
    var p_arr = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(p_kind))};
    var r_arr = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(r_kind))};
    var p_vec: c_types.WasmValtypeVec = .{};
    var r_vec: c_types.WasmValtypeVec = .{};
    vec.wasm_valtype_vec_new(&p_vec, 1, &p_arr);
    vec.wasm_valtype_vec_new(&r_vec, 1, &r_arr);
    return types.wasm_functype_new(&p_vec, &r_vec).?;
}

test "wasm-c-api: validate, load, call, serialize/deserialize, share/obtain" {
    if (!config.interp and !config.jit) return error.SkipZigTest;

    const eng = engine.wasm_engine_new() orelse return error.TestUnexpectedResult;
    defer engine.wasm_engine_delete(eng);

    const store = engine.wasm_store_new(eng) orelse return error.TestUnexpectedResult;
    defer engine.wasm_store_delete(store);

    var bin: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&bin, test_add_wasm.len, &test_add_wasm);
    defer vec.wasm_byte_vec_delete(&bin);

    try testing.expect(module.wasm_module_validate(store, &bin));

    var bad_bytes = [_]u8{ 0xde, 0xad, 0xbe, 0xef };
    var bad_vec: c_types.WasmByteVec = .{ .size = bad_bytes.len, .data = &bad_bytes };
    try testing.expect(!module.wasm_module_validate(store, &bad_vec));

    const mod = module.wasm_module_new(store, &bin) orelse return error.TestUnexpectedResult;
    defer refs.wasm_module_delete(mod);

    var serialized: c_types.WasmByteVec = .{};
    module.wasm_module_serialize(mod, &serialized);
    defer vec.wasm_byte_vec_delete(&serialized);
    try testing.expect(serialized.size >= 8);

    const mod2 = module.wasm_module_deserialize(store, &serialized) orelse return error.TestUnexpectedResult;
    defer refs.wasm_module_delete(mod2);

    const shared = module.wasm_module_share(mod2) orelse return error.TestUnexpectedResult;
    defer module.wasm_shared_module_delete(shared);
    const mod3 = module.wasm_module_obtain(store, shared) orelse return error.TestUnexpectedResult;
    defer refs.wasm_module_delete(mod3);
    try testing.expect(refs.wasm_module_same(mod2, mod3));

    var exp_types: c_types.WasmExporttypeVec = .{};
    module.wasm_module_exports(mod3, &exp_types);
    defer vec.wasm_exporttype_vec_delete(&exp_types);
    try testing.expectEqual(@as(usize, 1), exp_types.size);
    try testing.expectEqualStrings("add", types.wasm_exporttype_name(exp_types.data.?[0]).?.slice());

    var empty_imports = c_types.WasmExternVec{};
    var trap: ?*c_types.WasmTrap = null;
    const inst = instance.wasm_instance_new(store, mod3, &empty_imports, &trap) orelse return error.TestUnexpectedResult;
    defer refs.wasm_instance_delete(inst);
    try testing.expect(trap == null);

    var exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exps);
    defer vec.wasm_extern_vec_delete(&exps);
    try testing.expectEqual(@as(usize, 1), exps.size);

    const add_fn = externs.wasm_extern_as_func(exps.data.?[0]) orelse return error.TestUnexpectedResult;
    var args_arr = [_]c_types.WasmVal{
        .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 19 } },
        .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 23 } },
    };
    var res_arr = [_]c_types.WasmVal{.{}};
    var args_vec = c_types.WasmValVec{ .size = 2, .data = &args_arr };
    var res_vec = c_types.WasmValVec{ .size = 1, .data = &res_arr };

    try testing.expect(func.wasm_func_call(add_fn, &args_vec, &res_vec) == null);
    try testing.expectEqual(@as(i32, 42), res_arr[0].of.i32);
}

test "wasm-c-api: interpreter C funcref reads preserve source instance" {
    if (!config.interp) return error.SkipZigTest;

    const cfg = engine.wasm_config_new().?;
    ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.interp));
    const eng = engine.wasm_engine_new_with_config(cfg).?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    var exporter_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(
        &exporter_bytes,
        test_funcref_provenance_exporter_wasm.len,
        &test_funcref_provenance_exporter_wasm,
    );
    defer vec.wasm_byte_vec_delete(&exporter_bytes);
    const exporter_mod = module.wasm_module_new(store, &exporter_bytes).?;
    defer refs.wasm_module_delete(exporter_mod);

    var reexporter_bytes: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(
        &reexporter_bytes,
        test_funcref_provenance_reexporter_wasm.len,
        &test_funcref_provenance_reexporter_wasm,
    );
    defer vec.wasm_byte_vec_delete(&reexporter_bytes);
    const reexporter_mod = module.wasm_module_new(store, &reexporter_bytes).?;
    defer refs.wasm_module_delete(reexporter_mod);

    var no_imports: c_types.WasmExternVec = .{};
    var trap: ?*c_types.WasmTrap = null;
    const exporter_inst = instance.wasm_instance_new(store, exporter_mod, &no_imports, &trap).?;
    defer refs.wasm_instance_delete(exporter_inst);
    var exporter_exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(exporter_inst, &exporter_exps);
    defer vec.wasm_extern_vec_delete(&exporter_exps);

    var imports = [_]?*c_types.WasmExtern{
        exporter_exps.data.?[0],
        exporter_exps.data.?[1],
    };
    var import_vec = c_types.WasmExternVec{ .size = imports.len, .data = &imports };
    const reexporter_inst = instance.wasm_instance_new(store, reexporter_mod, &import_vec, &trap).?;
    defer refs.wasm_instance_delete(reexporter_inst);
    var reexporter_exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(reexporter_inst, &reexporter_exps);
    defer vec.wasm_extern_vec_delete(&reexporter_exps);

    var empty_args: c_types.WasmValVec = .{};
    var result = [_]c_types.WasmVal{.{}};
    var results = c_types.WasmValVec{ .size = 1, .data = &result };

    const own_fn = externs.wasm_extern_as_func(reexporter_exps.data.?[2]).?;
    try testing.expect(func.wasm_func_call(own_fn, &empty_args, &results) == null);
    try testing.expectEqual(@as(i32, 222), result[0].of.i32);

    var global_val: c_types.WasmVal = .{};
    externs.wasm_global_get(
        externs.wasm_extern_as_global(reexporter_exps.data.?[0]).?,
        &global_val,
    );
    defer refs.wasm_val_delete(&global_val);
    const global_fn = refs.wasm_ref_as_func(global_val.of.ref).?;
    try testing.expect(func.wasm_func_call(global_fn, &empty_args, &results) == null);
    try testing.expectEqual(@as(i32, 111), result[0].of.i32);

    const table_ref = externs.wasm_table_get(
        externs.wasm_extern_as_table(reexporter_exps.data.?[1]).?,
        0,
    ).?;
    defer refs.wasm_ref_delete(table_ref);
    const table_fn = refs.wasm_ref_as_func(table_ref).?;
    try testing.expect(func.wasm_func_call(table_fn, &empty_args, &results) == null);
    try testing.expectEqual(@as(i32, 111), result[0].of.i32);
}

test "wasm-c-api: host callback with env, finalizer, and trap propagation" {
    if (!config.interp and !config.jit) return error.SkipZigTest;

    const EnvState = struct {
        factor: i32,
        finalized: bool = false,
        should_trap: bool = false,
    };
    const Callbacks = struct {
        fn cb(env_ptr: ?*anyopaque, args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            const st: *EnvState = @ptrCast(@alignCast(env_ptr.?));
            if (st.should_trap) {
                var msg: c_types.WasmMessage = .{};
                vec.wasm_byte_vec_new(&msg, "boom".len, "boom");
                defer vec.wasm_byte_vec_delete(&msg);
                return refs.wasm_trap_new(null, &msg);
            }
            const x = args.?.data.?[0].of.i32;
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = x * st.factor } };
            return null;
        }
        fn finalize(env_ptr: ?*anyopaque) callconv(.c) void {
            const st: *EnvState = @ptrCast(@alignCast(env_ptr.?));
            st.finalized = true;
        }
    };

    var env_state = EnvState{ .factor = 7 };
    {
        const eng = engine.wasm_engine_new() orelse return error.TestUnexpectedResult;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng) orelse return error.TestUnexpectedResult;
        defer engine.wasm_store_delete(store);

        var bin: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&bin, test_import_wasm.len, &test_import_wasm);
        defer vec.wasm_byte_vec_delete(&bin);
        const mod = module.wasm_module_new(store, &bin) orelse return error.TestUnexpectedResult;
        defer refs.wasm_module_delete(mod);

        const ft = makeFuncType1_1(.i32, .i32);
        defer types.wasm_functype_delete(ft);
        const host_fn = func.wasm_func_new_with_env(store, ft, &Callbacks.cb, &env_state, &Callbacks.finalize) orelse return error.TestUnexpectedResult;
        defer refs.wasm_func_delete(host_fn);

        var imp_arr = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(host_fn)};
        var imp_vec = c_types.WasmExternVec{ .size = 1, .data = &imp_arr };
        var trap: ?*c_types.WasmTrap = null;
        const inst = instance.wasm_instance_new(store, mod, &imp_vec, &trap) orelse return error.TestUnexpectedResult;
        defer refs.wasm_instance_delete(inst);
        try testing.expect(trap == null);

        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst, &exps);
        defer vec.wasm_extern_vec_delete(&exps);
        const run_fn = externs.wasm_extern_as_func(exps.data.?[0]).?;

        var args_arr = [_]c_types.WasmVal{.{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 6 } }};
        var res_arr = [_]c_types.WasmVal{.{}};
        var args_vec = c_types.WasmValVec{ .size = 1, .data = &args_arr };
        var res_vec = c_types.WasmValVec{ .size = 1, .data = &res_arr };

        try testing.expect(func.wasm_func_call(run_fn, &args_vec, &res_vec) == null);
        try testing.expectEqual(@as(i32, 42), res_arr[0].of.i32);

        env_state.should_trap = true;
        const host_trap = func.wasm_func_call(run_fn, &args_vec, &res_vec) orelse return error.TestUnexpectedResult;
        defer refs.wasm_trap_delete(host_trap);
        var msg: c_types.WasmMessage = .{};
        refs.wasm_trap_message(host_trap, &msg);
        defer vec.wasm_byte_vec_delete(&msg);
        try testing.expectEqualStrings("boom", std.mem.sliceTo(msg.slice(), 0));
    }
    try testing.expect(env_state.finalized);
}

test "wasm-c-api: .cwasm rejected by wasm_module_new/validate, accepted by wamr_module_new_precompiled" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_import_wasm, .{});
    defer testing.allocator.free(cwasm);

    var aot_vec: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&aot_vec, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&aot_vec);

    // 1. Standard AUTO store: wasm_module_validate and wasm_module_new MUST reject .cwasm!
    {
        const eng = engine.wasm_engine_new() orelse return error.TestUnexpectedResult;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng) orelse return error.TestUnexpectedResult;
        defer engine.wasm_store_delete(store);

        try testing.expect(!module.wasm_module_validate(store, &aot_vec));
        try testing.expect(module.wasm_module_new(store, &aot_vec) == null);

        // Trusted deserialize & wamr_module_new_precompiled succeed.
        const mod_d = module.wasm_module_deserialize(store, &aot_vec) orelse return error.TestUnexpectedResult;
        defer refs.wasm_module_delete(mod_d);
        try testing.expectEqual(@backingInt(c_types.WamrBackend.aot), ext.wamr_module_backend(mod_d));
    }

    // 2. WAMR_BACKEND_INTERP store: deserialize and precompiled MUST reject .cwasm!
    {
        const cfg = engine.wasm_config_new() orelse return error.TestUnexpectedResult;
        ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.interp));
        const eng = engine.wasm_engine_new_with_config(cfg) orelse return error.TestUnexpectedResult;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng) orelse return error.TestUnexpectedResult;
        defer engine.wasm_store_delete(store);

        try testing.expect(module.wasm_module_deserialize(store, &aot_vec) == null);
        try testing.expect(ext.wamr_module_new_precompiled(store, &aot_vec) == null);
    }

    // 3. Fuel > 0 fails closed for AOT/JIT engines and wamr_module_new_precompiled!
    {
        const cfg_aot = engine.wasm_config_new().?;
        ext.wamr_config_set_backend(cfg_aot, @backingInt(c_types.WamrBackend.aot));
        ext.wamr_config_set_fuel(cfg_aot, 100);
        try testing.expect(engine.wasm_engine_new_with_config(cfg_aot) == null);

        const cfg_jit = engine.wasm_config_new().?;
        ext.wamr_config_set_backend(cfg_jit, @backingInt(c_types.WamrBackend.jit));
        ext.wamr_config_set_fuel(cfg_jit, 100);
        try testing.expect(engine.wasm_engine_new_with_config(cfg_jit) == null);

        const cfg_auto = engine.wasm_config_new().?;
        ext.wamr_config_set_fuel(cfg_auto, 100);
        const eng_auto = engine.wasm_engine_new_with_config(cfg_auto) orelse return error.TestUnexpectedResult;
        defer engine.wasm_engine_delete(eng_auto);
        const store_auto = engine.wasm_store_new(eng_auto) orelse return error.TestUnexpectedResult;
        defer engine.wasm_store_delete(store_auto);
        try testing.expect(ext.wamr_module_new_precompiled(store_auto, &aot_vec) == null);
        try testing.expect(module.wasm_module_deserialize(store_auto, &aot_vec) == null);
    }

    // 4. WAMR_BACKEND_AOT store loads trusted .cwasm via wamr_module_new_precompiled and calls host callback.
    {
        const cfg = engine.wasm_config_new() orelse return error.TestUnexpectedResult;
        ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.aot));
        const eng = engine.wasm_engine_new_with_config(cfg) orelse return error.TestUnexpectedResult;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng) orelse return error.TestUnexpectedResult;
        defer engine.wasm_store_delete(store);

        const mod = ext.wamr_module_new_precompiled(store, &aot_vec) orelse return error.TestUnexpectedResult;
        defer refs.wasm_module_delete(mod);
        try testing.expectEqual(@backingInt(c_types.WamrBackend.aot), ext.wamr_module_backend(mod));

        const Host = struct {
            fn cb(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
                results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = args.?.data.?[0].of.i32 + 100 } };
                return null;
            }
        };
        const ft = makeFuncType1_1(.i32, .i32);
        defer types.wasm_functype_delete(ft);
        const host_fn = func.wasm_func_new(store, ft, &Host.cb) orelse return error.TestUnexpectedResult;
        defer refs.wasm_func_delete(host_fn);

        var imp_arr = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(host_fn)};
        var imp_vec = c_types.WasmExternVec{ .size = 1, .data = &imp_arr };
        var trap: ?*c_types.WasmTrap = null;
        const inst = instance.wasm_instance_new(store, mod, &imp_vec, &trap) orelse return error.TestUnexpectedResult;
        defer refs.wasm_instance_delete(inst);
        try testing.expect(trap == null);

        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst, &exps);
        defer vec.wasm_extern_vec_delete(&exps);
        const run_fn = externs.wasm_extern_as_func(exps.data.?[0]).?;

        var args_arr = [_]c_types.WasmVal{.{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 23 } }};
        var res_arr = [_]c_types.WasmVal{.{}};
        var args_vec = c_types.WasmValVec{ .size = 1, .data = &args_arr };
        var res_vec = c_types.WasmValVec{ .size = 1, .data = &res_arr };
        try testing.expect(func.wasm_func_call(run_fn, &args_vec, &res_vec) == null);
        try testing.expectEqual(@as(i32, 123), res_arr[0].of.i32);
    }
}

test "wasm-c-api: AOT host table_grow + memory_grow refresh vmctx without UAF" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_table_mem_grow_wasm, .{});
    defer testing.allocator.free(cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    var aot_vec: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&aot_vec, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&aot_vec);

    const mod = ext.wamr_module_new_precompiled(store, &aot_vec) orelse return error.TestUnexpectedResult;
    defer refs.wasm_module_delete(mod);

    var empty = c_types.WasmExternVec{};
    var trap: ?*c_types.WasmTrap = null;
    const inst = instance.wasm_instance_new(store, mod, &empty, &trap) orelse return error.TestUnexpectedResult;
    defer refs.wasm_instance_delete(inst);

    var exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exps);
    defer vec.wasm_extern_vec_delete(&exps);

    const tbl = externs.wasm_extern_as_table(exps.data.?[0]).?;
    const mem = externs.wasm_extern_as_memory(exps.data.?[1]).?;
    const double_fn = externs.wasm_extern_as_func(exps.data.?[2]).?;
    const call_ind = externs.wasm_extern_as_func(exps.data.?[3]).?;
    const load32 = externs.wasm_extern_as_func(exps.data.?[4]).?;

    // Grow table from 1 -> 3 from host, install host callback at slot 1 and same-instance fn at slot 2.
    const Host = struct {
        fn triple(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = args.?.data.?[0].of.i32 * 3 } };
            return null;
        }
    };
    const ft = makeFuncType1_1(.i32, .i32);
    defer types.wasm_functype_delete(ft);
    const triple_fn = func.wasm_func_new(store, ft, &Host.triple).?;
    defer refs.wasm_func_delete(triple_fn);

    try testing.expect(externs.wasm_table_grow(tbl, 2, null));
    try testing.expectEqual(@as(u32, 3), externs.wasm_table_size(tbl));
    try testing.expect(externs.wasm_table_set(tbl, 1, refs.wasm_func_as_ref(triple_fn)));
    try testing.expect(externs.wasm_table_set(tbl, 2, refs.wasm_func_as_ref(double_fn)));
    const aot_runtime = @import("../../runtime/aot/runtime.zig");
    const aot_inst = instance.InstanceObj.fromC(inst).?.aot_inst.?;
    const core_table = externs.TableObj.fromC(tbl).?.core_table;
    const double_idx = aot_runtime.findExportFunc(aot_inst, "double").?;
    try testing.expect(core_table.referenceCount() > 1);
    try testing.expect(!core_table.hasOtherVmCtx(&aot_inst.vmctx));
    try testing.expectEqual(aot_inst.funcptrs[double_idx], core_table.native_backing[2]);

    // Invoke newly grown slots via AOT call_indirect.
    var a1 = [_]c_types.WasmVal{
        .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 1 } },
        .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 14 } },
    };
    var r1 = [_]c_types.WasmVal{.{}};
    var av1 = c_types.WasmValVec{ .size = 2, .data = &a1 };
    var rv1 = c_types.WasmValVec{ .size = 1, .data = &r1 };
    try testing.expect(func.wasm_func_call(call_ind, &av1, &rv1) == null);
    try testing.expectEqual(@as(i32, 42), r1[0].of.i32);

    a1[0].of.i32 = 2;
    try testing.expect(func.wasm_func_call(call_ind, &av1, &rv1) == null);
    try testing.expectEqual(@as(i32, 28), r1[0].of.i32);

    // Grow memory from 1 -> 2 pages from host, write into page 1, and load from AOT guest.
    try testing.expect(externs.wasm_memory_grow(mem, 1));
    try testing.expectEqual(@as(u32, 2), externs.wasm_memory_size(mem));
    const ptr = externs.wasm_memory_data(mem).?;
    std.mem.writeInt(i32, ptr[65536..][0..4], 0x1234_5678, .little);

    var la = [_]c_types.WasmVal{.{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 65536 } }};
    var lr = [_]c_types.WasmVal{.{}};
    var lav = c_types.WasmValVec{ .size = 1, .data = &la };
    var lrv = c_types.WasmValVec{ .size = 1, .data = &lr };
    try testing.expect(func.wasm_func_call(load32, &lav, &lrv) == null);
    try testing.expectEqual(@as(i32, 0x1234_5678), lr[0].of.i32);
}

test "wasm-c-api: failed AOT table_grow leaves table unchanged" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const host_trampolines = @import("../../runtime/aot/host_trampolines.zig");
    const old_max_slots = host_trampolines.current_max_slots;
    host_trampolines.current_max_slots = 1;
    defer host_trampolines.current_max_slots = old_max_slots;

    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_inst_b_wasm, .{});
    defer testing.allocator.free(cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    var aot_vec: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&aot_vec, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&aot_vec);
    const mod = ext.wamr_module_new_precompiled(store, &aot_vec).?;
    defer refs.wasm_module_delete(mod);

    var no_imports: c_types.WasmExternVec = .{};
    var trap: ?*c_types.WasmTrap = null;
    const inst = instance.wasm_instance_new(store, mod, &no_imports, &trap).?;
    defer refs.wasm_instance_delete(inst);
    var exps: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst, &exps);
    defer vec.wasm_extern_vec_delete(&exps);
    const tbl = externs.wasm_extern_as_table(exps.data.?[0]).?;
    const call0 = externs.wasm_extern_as_func(exps.data.?[1]).?;

    const Host = struct {
        fn first(_: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 1111 } };
            return null;
        }
        fn second(_: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 2222 } };
            return null;
        }
    };
    var params: c_types.WasmValtypeVec = .{};
    var result_types_arr = [_]?*c_types.WasmValtype{
        types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
    };
    var result_types: c_types.WasmValtypeVec = .{};
    vec.wasm_valtype_vec_new(&result_types, 1, &result_types_arr);
    const ft = types.wasm_functype_new(&params, &result_types).?;
    defer types.wasm_functype_delete(ft);
    const first_fn = func.wasm_func_new(store, ft, &Host.first).?;
    defer refs.wasm_func_delete(first_fn);
    const second_fn = func.wasm_func_new(store, ft, &Host.second).?;
    defer refs.wasm_func_delete(second_fn);

    try testing.expect(externs.wasm_table_set(tbl, 0, refs.wasm_func_as_ref(first_fn)));
    engine.StoreObj.fromC(store).?.trampoline_pool.?.exhausted = true;
    try testing.expect(!externs.wasm_table_grow(tbl, 1, refs.wasm_func_as_ref(second_fn)));
    try testing.expectEqual(@as(u32, 1), externs.wasm_table_size(tbl));
    const slot0 = externs.wasm_table_get(tbl, 0).?;
    defer refs.wasm_ref_delete(slot0);
    try testing.expect(refs.wasm_ref_same(slot0, refs.wasm_func_as_ref(first_fn)));

    var empty_args: c_types.WasmValVec = .{};
    var result = [_]c_types.WasmVal{.{}};
    var results = c_types.WasmValVec{ .size = 1, .data = &result };
    try testing.expect(func.wasm_func_call(call0, &empty_args, &results) == null);
    try testing.expectEqual(@as(i32, 1111), result[0].of.i32);
}

test "wasm-c-api: cross-instance AOT funcref preserves owning VmCtx" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm_a = try aot_compile.compileCoreWasm(testing.allocator, &test_inst_a_wasm, .{});
    defer testing.allocator.free(cwasm_a);
    const cwasm_b = try aot_compile.compileCoreWasm(testing.allocator, &test_inst_b_wasm, .{});
    defer testing.allocator.free(cwasm_b);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    var va: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&va, cwasm_a.len, cwasm_a.ptr);
    defer vec.wasm_byte_vec_delete(&va);
    var vb: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&vb, cwasm_b.len, cwasm_b.ptr);
    defer vec.wasm_byte_vec_delete(&vb);

    const mod_a = ext.wamr_module_new_precompiled(store, &va).?;
    defer refs.wasm_module_delete(mod_a);
    const mod_b = ext.wamr_module_new_precompiled(store, &vb).?;
    defer refs.wasm_module_delete(mod_b);

    var empty = c_types.WasmExternVec{};
    var trap: ?*c_types.WasmTrap = null;
    const inst_a = instance.wasm_instance_new(store, mod_a, &empty, &trap).?;
    defer refs.wasm_instance_delete(inst_a);
    const inst_b = instance.wasm_instance_new(store, mod_b, &empty, &trap).?;
    defer refs.wasm_instance_delete(inst_b);

    var exps_a: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst_a, &exps_a);
    defer vec.wasm_extern_vec_delete(&exps_a);
    var exps_b: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst_b, &exps_b);
    defer vec.wasm_extern_vec_delete(&exps_b);

    const get_a = externs.wasm_extern_as_func(exps_a.data.?[0]).?;
    const tbl_b = externs.wasm_extern_as_table(exps_b.data.?[0]).?;
    const call0_b = externs.wasm_extern_as_func(exps_b.data.?[1]).?;

    try testing.expect(externs.wasm_table_set(tbl_b, 0, refs.wasm_func_as_ref(get_a)));

    var res_arr = [_]c_types.WasmVal{.{}};
    var empty_v = c_types.WasmValVec{};
    var rv = c_types.WasmValVec{ .size = 1, .data = &res_arr };
    try testing.expect(func.wasm_func_call(call0_b, &empty_v, &rv) == null);
    // Must observe Instance A's global (1000), NOT Instance B's global (2000)!
    try testing.expectEqual(@as(i32, 1000), res_arr[0].of.i32);
}

test "wasm-c-api: nested two-store AOT callbacks & slot recycling" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_import_wasm, .{});
    defer testing.allocator.free(cwasm);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store1 = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store1);
    const store2 = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store2);

    var aot_vec: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&aot_vec, cwasm.len, cwasm.ptr);
    defer vec.wasm_byte_vec_delete(&aot_vec);

    const mod1 = ext.wamr_module_new_precompiled(store1, &aot_vec).?;
    defer refs.wasm_module_delete(mod1);
    const mod2 = ext.wamr_module_new_precompiled(store2, &aot_vec).?;
    defer refs.wasm_module_delete(mod2);

    const Inner = struct {
        fn cb2(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = args.?.data.?[0].of.i32 * 5 } };
            return null;
        }
        fn cb1(env_ptr: ?*anyopaque, args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            const run2: *const c_types.WasmFunc = @ptrCast(@alignCast(env_ptr.?));
            var inner_res = [_]c_types.WasmVal{.{}};
            var rv = c_types.WasmValVec{ .size = 1, .data = &inner_res };
            if (func.wasm_func_call(run2, args, &rv)) |t| return t;
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = inner_res[0].of.i32 + 2 } };
            return null;
        }
    };

    const ft = makeFuncType1_1(.i32, .i32);
    defer types.wasm_functype_delete(ft);

    const h2 = func.wasm_func_new(store2, ft, &Inner.cb2).?;
    defer refs.wasm_func_delete(h2);
    var imp2 = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(h2)};
    var iv2 = c_types.WasmExternVec{ .size = 1, .data = &imp2 };
    var trap: ?*c_types.WasmTrap = null;
    const inst2 = instance.wasm_instance_new(store2, mod2, &iv2, &trap).?;
    defer refs.wasm_instance_delete(inst2);
    var exps2: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst2, &exps2);
    defer vec.wasm_extern_vec_delete(&exps2);
    const run2 = externs.wasm_extern_as_func(exps2.data.?[0]).?;

    const h1 = func.wasm_func_new_with_env(store1, ft, &Inner.cb1, run2, null).?;
    defer refs.wasm_func_delete(h1);
    var imp1 = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(h1)};
    var iv1 = c_types.WasmExternVec{ .size = 1, .data = &imp1 };
    const inst1 = instance.wasm_instance_new(store1, mod1, &iv1, &trap).?;
    defer refs.wasm_instance_delete(inst1);
    var exps1: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst1, &exps1);
    defer vec.wasm_extern_vec_delete(&exps1);
    const run1 = externs.wasm_extern_as_func(exps1.data.?[0]).?;

    var a = [_]c_types.WasmVal{.{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 8 } }};
    var r = [_]c_types.WasmVal{.{}};
    var av = c_types.WasmValVec{ .size = 1, .data = &a };
    var rv = c_types.WasmValVec{ .size = 1, .data = &r };
    try testing.expect(func.wasm_func_call(run1, &av, &rv) == null);
    try testing.expectEqual(@as(i32, 42), r[0].of.i32);
}

test "wasm-c-api: externref roundtrip through guest and host callback (interp & AOT)" {
    const sentinel: usize = 0xCAFE_BABE;
    const Host = struct {
        fn echo(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            const ref = args.?.data.?[0].of.ref;
            if (ref == null) return refs.wasm_trap_new(null, null);
            const info = refs.wasm_ref_get_host_info(ref);
            if (info == null or @as(*const usize, @ptrCast(@alignCast(info.?))).* != 0xCAFE_BABE) {
                return refs.wasm_trap_new(null, null);
            }
            results.?.data.?[0] = .{
                .kind = @backingInt(c_types.WasmValKind.externref),
                .of = .{ .ref = refs.wasm_ref_copy(ref) },
            };
            return null;
        }
    };

    const runBackend = struct {
        fn run(use_aot: bool, sent: *const usize) !void {
            const eng = engine.wasm_engine_new().?;
            defer engine.wasm_engine_delete(eng);
            const store = engine.wasm_store_new(eng).?;
            defer engine.wasm_store_delete(store);

            const mod: *c_types.WasmModule = if (use_aot) blk: {
                const aot_compile = @import("../../component/aot_compile.zig");
                const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_externref_wasm, .{});
                defer testing.allocator.free(cwasm);
                var av: c_types.WasmByteVec = .{};
                vec.wasm_byte_vec_new(&av, cwasm.len, cwasm.ptr);
                defer vec.wasm_byte_vec_delete(&av);
                break :blk ext.wamr_module_new_precompiled(store, &av) orelse return error.TestUnexpectedResult;
            } else blk: {
                var wv: c_types.WasmByteVec = .{};
                vec.wasm_byte_vec_new(&wv, test_externref_wasm.len, &test_externref_wasm);
                defer vec.wasm_byte_vec_delete(&wv);
                break :blk module.wasm_module_new(store, &wv) orelse return error.TestUnexpectedResult;
            };
            defer refs.wasm_module_delete(mod);

            const ft = makeFuncType1_1(.externref, .externref);
            defer types.wasm_functype_delete(ft);
            const echo_fn = func.wasm_func_new(store, ft, &Host.echo).?;
            defer refs.wasm_func_delete(echo_fn);

            var imp = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(echo_fn)};
            var iv = c_types.WasmExternVec{ .size = 1, .data = &imp };
            var trap: ?*c_types.WasmTrap = null;
            const inst = instance.wasm_instance_new(store, mod, &iv, &trap) orelse return error.TestUnexpectedResult;
            defer refs.wasm_instance_delete(inst);

            var exps: c_types.WasmExternVec = .{};
            instance.wasm_instance_exports(inst, &exps);
            defer vec.wasm_extern_vec_delete(&exps);
            const pass_fn = externs.wasm_extern_as_func(exps.data.?[0]).?;

            const fobj = refs.wasm_foreign_new(store).?;
            defer refs.wasm_foreign_delete(fobj);
            refs.wasm_foreign_set_host_info(fobj, @constCast(sent));

            var a = [_]c_types.WasmVal{.{ .kind = @backingInt(c_types.WasmValKind.externref), .of = .{ .ref = refs.wasm_foreign_as_ref(fobj) } }};
            var r = [_]c_types.WasmVal{.{}};
            var av = c_types.WasmValVec{ .size = 1, .data = &a };
            var rv = c_types.WasmValVec{ .size = 1, .data = &r };

            try testing.expect(func.wasm_func_call(pass_fn, &av, &rv) == null);
            defer refs.wasm_val_delete(&r[0]);
            try testing.expect(r[0].of.ref != null);
            try testing.expect(refs.wasm_ref_same(r[0].of.ref, refs.wasm_foreign_as_ref(fobj)));
            try testing.expectEqual(@as(?*anyopaque, @constCast(sent)), refs.wasm_ref_get_host_info(r[0].of.ref));
        }
    }.run;

    if (config.interp) try runBackend(false, &sentinel);
    if (config.aot and (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .aarch64)) {
        try runBackend(true, &sentinel);
    }
}

test "wasm-c-api: AOT live wasm_global_set preserves sibling globals, shared-table lifetime, wide import rejection, and WASI deny-by-default" {
    // 1. WASI deny-by-default stdio check
    {
        const cfg = wasi.wasi_config_new().?;
        defer wasi.wasi_config_delete(cfg);
        const state = try wasi.WasiConfigObj.fromC(cfg).?.buildProcessState();
        defer state.deinit();
        if (state.fd_table.snapshot(1)) |snap| {
            try testing.expect(snap.kind != .stdout);
        }

        wasi.wasi_config_inherit_stdout(cfg);
        const state_inh = try wasi.WasiConfigObj.fromC(cfg).?.buildProcessState();
        defer state_inh.deinit();
        try testing.expectEqual(wasi.WasiConfigObj.fromC(cfg).?.stdout_mode, .inherit);
        try testing.expectEqual(@import("../../wasi/wasi.zig").FdKind.stdout, state_inh.fd_table.snapshot(1).?.kind);
    }

    if (comptime !config.aot) return;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return;
    const aot_compile = @import("../../component/aot_compile.zig");

    // 2. Live single-slot wasm_global_set during AOT host callback does NOT clobber sibling global g1.
    {
        const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_two_globals_wasm, .{});
        defer testing.allocator.free(cwasm);

        const eng = engine.wasm_engine_new().?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);

        var av: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&av, cwasm.len, cwasm.ptr);
        defer vec.wasm_byte_vec_delete(&av);
        const mod = ext.wamr_module_new_precompiled(store, &av).?;
        defer refs.wasm_module_delete(mod);

        var g0_slot: ?*c_types.WasmGlobal = null;
        const Bump = struct {
            fn cb(env_ptr: ?*anyopaque, _: ?*const c_types.WasmValVec, _: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
                const slot: *?*c_types.WasmGlobal = @ptrCast(@alignCast(env_ptr.?));
                const v = c_types.WasmVal{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 50 } };
                externs.wasm_global_set(slot.*, &v);
                return null;
            }
        };
        var p_empty: c_types.WasmValtypeVec = .{};
        var r_empty: c_types.WasmValtypeVec = .{};
        const ft0 = types.wasm_functype_new(&p_empty, &r_empty).?;
        defer types.wasm_functype_delete(ft0);
        const bump_fn = func.wasm_func_new_with_env(store, ft0, &Bump.cb, @ptrCast(&g0_slot), null).?;
        defer refs.wasm_func_delete(bump_fn);

        var imp = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(bump_fn)};
        var iv = c_types.WasmExternVec{ .size = 1, .data = &imp };
        var trap: ?*c_types.WasmTrap = null;
        const inst = instance.wasm_instance_new(store, mod, &iv, &trap).?;
        defer refs.wasm_instance_delete(inst);

        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst, &exps);
        defer vec.wasm_extern_vec_delete(&exps);
        g0_slot = externs.wasm_extern_as_global(exps.data.?[0]).?;
        const run_fn = externs.wasm_extern_as_func(exps.data.?[2]).?;

        var res = [_]c_types.WasmVal{.{}};
        var ev = c_types.WasmValVec{};
        var rv = c_types.WasmValVec{ .size = 1, .data = &res };
        try testing.expect(func.wasm_func_call(run_fn, &ev, &rv) == null);
        // g0 became 50 via host callback, g1 stayed 999 (in-flight guest mutation preserved!) -> 1049.
        try testing.expectEqual(@as(i32, 1049), res[0].of.i32);
    }

    // 3. Shared-table lifetime: deleting exporter instance before caller executes must NOT UAF.
    if (config.interp) {
        const cfg = engine.wasm_config_new().?;
        ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.interp));
        const eng = engine.wasm_engine_new_with_config(cfg).?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);

        const tlim = c_types.WasmLimits{ .min = 1, .max = 4 };
        const tt = types.wasm_tabletype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), &tlim).?;
        const shared_tbl = externs.wasm_table_new(store, tt, null).?;
        types.wasm_tabletype_delete(tt);
        defer refs.wasm_table_delete(shared_tbl);

        var ev1: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&ev1, test_shared_tbl_exporter_wasm.len, &test_shared_tbl_exporter_wasm);
        defer vec.wasm_byte_vec_delete(&ev1);
        const mod_exp = module.wasm_module_new(store, &ev1).?;
        defer refs.wasm_module_delete(mod_exp);

        var ev2: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&ev2, test_shared_tbl_caller_wasm.len, &test_shared_tbl_caller_wasm);
        defer vec.wasm_byte_vec_delete(&ev2);
        const mod_cal = module.wasm_module_new(store, &ev2).?;
        defer refs.wasm_module_delete(mod_cal);

        var timp = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(shared_tbl)};
        var tiv = c_types.WasmExternVec{ .size = 1, .data = &timp };
        var trap: ?*c_types.WasmTrap = null;

        const inst_exp = instance.wasm_instance_new(store, mod_exp, &tiv, &trap).?;
        // Delete exporter handle immediately while shared_tbl still holds its func!
        refs.wasm_instance_delete(inst_exp);

        const inst_cal = instance.wasm_instance_new(store, mod_cal, &tiv, &trap).?;
        defer refs.wasm_instance_delete(inst_cal);
        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_cal, &exps);
        defer vec.wasm_extern_vec_delete(&exps);

        var res = [_]c_types.WasmVal{.{}};
        var empty_v = c_types.WasmValVec{};
        var rv = c_types.WasmValVec{ .size = 1, .data = &res };
        try testing.expect(func.wasm_func_call(externs.wasm_extern_as_func(exps.data.?[0]).?, &empty_v, &rv) == null);
        try testing.expectEqual(@as(i32, 777), res[0].of.i32);
    }

    // 4. Reject >15-arg host imports cleanly at wasm_instance_new time in AOT.
    {
        const cwasm = try aot_compile.compileCoreWasm(testing.allocator, &test_wide_16_params_wasm, .{});
        defer testing.allocator.free(cwasm);

        const eng = engine.wasm_engine_new().?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);

        var av: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&av, cwasm.len, cwasm.ptr);
        defer vec.wasm_byte_vec_delete(&av);
        const mod = ext.wamr_module_new_precompiled(store, &av).?;
        defer refs.wasm_module_delete(mod);

        var p_arr: [16]?*c_types.WasmValtype = undefined;
        for (&p_arr) |*slot| slot.* = types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32));
        var r_arr = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32))};
        var p_vec: c_types.WasmValtypeVec = .{};
        var r_vec: c_types.WasmValtypeVec = .{};
        vec.wasm_valtype_vec_new(&p_vec, 16, &p_arr);
        vec.wasm_valtype_vec_new(&r_vec, 1, &r_arr);
        const ft16 = types.wasm_functype_new(&p_vec, &r_vec).?;
        defer types.wasm_functype_delete(ft16);

        const Wide = struct {
            fn cb(_: ?*const c_types.WasmValVec, _: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
                return null;
            }
        };
        const hf = func.wasm_func_new(store, ft16, &Wide.cb).?;
        defer refs.wasm_func_delete(hf);
        const hf_copy = refs.wasm_func_copy(hf).?;
        defer refs.wasm_func_delete(hf_copy);

        var imp = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(hf)};
        var iv = c_types.WasmExternVec{ .size = 1, .data = &imp };
        var trap: ?*c_types.WasmTrap = null;
        try testing.expect(instance.wasm_instance_new(store, mod, &iv, &trap) == null);
        try testing.expect(trap != null);
        try testing.expectEqual(
            @as(usize, 2),
            func.FuncObj.fromC(hf).?.header.ref_count.load(.acquire),
        );
        refs.wasm_trap_delete(trap);
    }
}

test "wasm-c-api: store-scoped trampolines survive transient export table handle drop + multi-result import" {
    if (comptime !config.aot) return error.SkipZigTest;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return error.SkipZigTest;

    const aot_compile = @import("../../component/aot_compile.zig");
    const cwasm_b = try aot_compile.compileCoreWasm(testing.allocator, &test_inst_b_wasm, .{});
    defer testing.allocator.free(cwasm_b);
    const cwasm_m = try aot_compile.compileCoreWasm(testing.allocator, &test_multi_res_import_wasm, .{});
    defer testing.allocator.free(cwasm_m);

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    var vb: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&vb, cwasm_b.len, cwasm_b.ptr);
    defer vec.wasm_byte_vec_delete(&vb);
    const mod_b = ext.wamr_module_new_precompiled(store, &vb).?;
    defer refs.wasm_module_delete(mod_b);

    var vm: c_types.WasmByteVec = .{};
    vec.wasm_byte_vec_new(&vm, cwasm_m.len, cwasm_m.ptr);
    defer vec.wasm_byte_vec_delete(&vm);
    const mod_m = ext.wamr_module_new_precompiled(store, &vm).?;
    defer refs.wasm_module_delete(mod_m);

    var empty = c_types.WasmExternVec{};
    var trap: ?*c_types.WasmTrap = null;
    const inst_b = instance.wasm_instance_new(store, mod_b, &empty, &trap).?;
    defer refs.wasm_instance_delete(inst_b);

    const Cbs = struct {
        fn hostGet(_: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 12345 } };
            return null;
        }
        fn multiPair(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
            const x = args.?.data.?[0].of.i32;
            results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = x + 1 } };
            results.?.data.?[1] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = x + 2 } };
            return null;
        }
    };

    // Populate B table slot 0 with hostGet, then drop the transient exports vec & host_fn handle.
    {
        var p0: c_types.WasmValtypeVec = .{};
        var r0_arr = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32))};
        var r0: c_types.WasmValtypeVec = .{};
        vec.wasm_valtype_vec_new(&r0, 1, &r0_arr);
        const ft0 = types.wasm_functype_new(&p0, &r0).?;
        defer types.wasm_functype_delete(ft0);
        const host_fn = func.wasm_func_new(store, ft0, &Cbs.hostGet).?;
        defer refs.wasm_func_delete(host_fn);

        var exps_b: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_b, &exps_b);
        defer vec.wasm_extern_vec_delete(&exps_b);
        const tbl_b = externs.wasm_extern_as_table(exps_b.data.?[0]).?;
        try testing.expect(externs.wasm_table_set(tbl_b, 0, refs.wasm_func_as_ref(host_fn)));
    }

    // Instantiate a second module with a multi-result host import.
    {
        var pm_arr = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32))};
        var rm_arr = [_]?*c_types.WasmValtype{
            types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
            types.wasm_valtype_new(@backingInt(c_types.WasmValKind.i32)),
        };
        var pm: c_types.WasmValtypeVec = .{};
        var rm: c_types.WasmValtypeVec = .{};
        vec.wasm_valtype_vec_new(&pm, 1, &pm_arr);
        vec.wasm_valtype_vec_new(&rm, 2, &rm_arr);
        const ftm = types.wasm_functype_new(&pm, &rm).?;
        defer types.wasm_functype_delete(ftm);
        const multi_fn = func.wasm_func_new(store, ftm, &Cbs.multiPair).?;
        defer refs.wasm_func_delete(multi_fn);

        var imps = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(multi_fn)};
        var iv = c_types.WasmExternVec{ .size = 1, .data = &imps };
        const inst_m = instance.wasm_instance_new(store, mod_m, &iv, &trap).?;
        refs.wasm_instance_delete(inst_m);
    }

    // Calling B.call0() MUST still invoke hostGet cleanly and return 12345.
    var exps_b2: c_types.WasmExternVec = .{};
    instance.wasm_instance_exports(inst_b, &exps_b2);
    defer vec.wasm_extern_vec_delete(&exps_b2);
    const call0 = externs.wasm_extern_as_func(exps_b2.data.?[1]).?;
    var res = [_]c_types.WasmVal{.{}};
    var ev = c_types.WasmValVec{};
    var rv = c_types.WasmValVec{ .size = 1, .data = &res };
    try testing.expect(func.wasm_func_call(call0, &ev, &rv) == null);
    try testing.expectEqual(@as(i32, 12345), res[0].of.i32);
}

test "wasm-c-api: shared table lifetime, multi-AOT tables, funcref globals, and cross-store policy" {
    // 1. Caller-first, exporter-second interpreter shared-table lifetime (zero UAF after deleting T & exporter).
    if (config.interp) {
        const cfg = engine.wasm_config_new().?;
        ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.interp));
        const eng = engine.wasm_engine_new_with_config(cfg).?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);

        const tlim = c_types.WasmLimits{ .min = 1, .max = 4 };
        const tt = types.wasm_tabletype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), &tlim).?;
        const shared_tbl = externs.wasm_table_new(store, tt, null).?;
        types.wasm_tabletype_delete(tt);

        var vc: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vc, test_shared_tbl_caller_wasm.len, &test_shared_tbl_caller_wasm);
        defer vec.wasm_byte_vec_delete(&vc);
        const mod_cal = module.wasm_module_new(store, &vc).?;
        defer refs.wasm_module_delete(mod_cal);

        var ve: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&ve, test_shared_tbl_exporter_wasm.len, &test_shared_tbl_exporter_wasm);
        defer vec.wasm_byte_vec_delete(&ve);
        const mod_exp = module.wasm_module_new(store, &ve).?;
        defer refs.wasm_module_delete(mod_exp);

        var timp = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(shared_tbl)};
        var tiv = c_types.WasmExternVec{ .size = 1, .data = &timp };
        var trap: ?*c_types.WasmTrap = null;

        // Instantiate CALLER first, then EXPORTER second.
        const inst_cal = instance.wasm_instance_new(store, mod_cal, &tiv, &trap).?;
        defer refs.wasm_instance_delete(inst_cal);
        const inst_exp = instance.wasm_instance_new(store, mod_exp, &tiv, &trap).?;
        // Drop BOTH table handle and exporter instance handle before calling caller.
        refs.wasm_table_delete(shared_tbl);
        refs.wasm_instance_delete(inst_exp);

        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_cal, &exps);
        defer vec.wasm_extern_vec_delete(&exps);
        var res = [_]c_types.WasmVal{.{}};
        var ev = c_types.WasmValVec{};
        var rv = c_types.WasmValVec{ .size = 1, .data = &res };
        try testing.expect(func.wasm_func_call(externs.wasm_extern_as_func(exps.data.?[0]).?, &ev, &rv) == null);
        try testing.expectEqual(@as(i32, 777), res[0].of.i32);

        // Verify interpreter host callback returning a foreign-instance funcref traps cleanly.
        var va: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&va, test_inst_a_wasm.len, &test_inst_a_wasm);
        defer vec.wasm_byte_vec_delete(&va);
        const mod_a = module.wasm_module_new(store, &va).?;
        defer refs.wasm_module_delete(mod_a);
        var empty_imp = c_types.WasmExternVec{};
        const inst_a = instance.wasm_instance_new(store, mod_a, &empty_imp, &trap).?;
        defer refs.wasm_instance_delete(inst_a);
        var exps_a: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_a, &exps_a);
        defer vec.wasm_extern_vec_delete(&exps_a);
        const foreign_fn = externs.wasm_extern_as_func(exps_a.data.?[0]).?;

        var vcb: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vcb, test_interp_funcref_cb_wasm.len, &test_interp_funcref_cb_wasm);
        defer vec.wasm_byte_vec_delete(&vcb);
        const mod_cb = module.wasm_module_new(store, &vcb).?;
        defer refs.wasm_module_delete(mod_cb);

        const ForeignCb = struct {
            fn cb(env_ptr: ?*anyopaque, _: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
                const f: *c_types.WasmFunc = @ptrCast(@alignCast(env_ptr.?));
                results.?.data.?[0] = .{
                    .kind = @backingInt(c_types.WasmValKind.funcref),
                    .of = .{ .ref = refs.wasm_ref_copy(refs.wasm_func_as_ref(f)) },
                };
                return null;
            }
        };
        var p0: c_types.WasmValtypeVec = .{};
        var r0_arr = [_]?*c_types.WasmValtype{types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref))};
        var r0: c_types.WasmValtypeVec = .{};
        vec.wasm_valtype_vec_new(&r0, 1, &r0_arr);
        const ft_fr = types.wasm_functype_new(&p0, &r0).?;
        defer types.wasm_functype_delete(ft_fr);
        const host_ret_foreign = func.wasm_func_new_with_env(store, ft_fr, &ForeignCb.cb, foreign_fn, null).?;
        defer refs.wasm_func_delete(host_ret_foreign);

        var cb_imp = [_]?*c_types.WasmExtern{externs.wasm_func_as_extern(host_ret_foreign)};
        var cb_iv = c_types.WasmExternVec{ .size = 1, .data = &cb_imp };
        const inst_cb = instance.wasm_instance_new(store, mod_cb, &cb_iv, &trap).?;
        defer refs.wasm_instance_delete(inst_cb);
        var cb_exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_cb, &cb_exps);
        defer vec.wasm_extern_vec_delete(&cb_exps);
        const bad_trap = func.wasm_func_call(externs.wasm_extern_as_func(cb_exps.data.?[0]).?, &ev, &rv);
        try testing.expect(bad_trap != null);
        refs.wasm_trap_delete(bad_trap);
    }

    if (comptime !config.aot) return;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return;
    const aot_compile = @import("../../component/aot_compile.zig");

    // 2. Share a funcref table between AOT instances & enforce funcref global provenance.
    {
        const cwasm_exp = try aot_compile.compileCoreWasm(testing.allocator, &test_shared_tbl_exporter_wasm, .{});
        defer testing.allocator.free(cwasm_exp);
        const cwasm_cal = try aot_compile.compileCoreWasm(testing.allocator, &test_shared_tbl_caller_wasm, .{});
        defer testing.allocator.free(cwasm_cal);
        const cwasm_gf = try aot_compile.compileCoreWasm(testing.allocator, &test_mut_funcref_global_wasm, .{});
        defer testing.allocator.free(cwasm_gf);

        const eng = engine.wasm_engine_new().?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);

        var v1: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&v1, cwasm_exp.len, cwasm_exp.ptr);
        defer vec.wasm_byte_vec_delete(&v1);
        const mod1 = ext.wamr_module_new_precompiled(store, &v1).?;
        defer refs.wasm_module_delete(mod1);

        var v2: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&v2, cwasm_cal.len, cwasm_cal.ptr);
        defer vec.wasm_byte_vec_delete(&v2);
        const mod2 = ext.wamr_module_new_precompiled(store, &v2).?;
        defer refs.wasm_module_delete(mod2);

        const tlim = c_types.WasmLimits{ .min = 1, .max = 4 };
        const tt = types.wasm_tabletype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), &tlim).?;
        const tbl = externs.wasm_table_new(store, tt, null).?;
        types.wasm_tabletype_delete(tt);
        defer refs.wasm_table_delete(tbl);

        var timp = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(tbl)};
        var tiv = c_types.WasmExternVec{ .size = 1, .data = &timp };
        var trap: ?*c_types.WasmTrap = null;
        // First AOT instance importing fresh standalone table succeeds.
        const inst1 = instance.wasm_instance_new(store, mod1, &tiv, &trap).?;
        defer refs.wasm_instance_delete(inst1);
        const inst2 = instance.wasm_instance_new(store, mod2, &tiv, &trap).?;
        defer refs.wasm_instance_delete(inst2);
        try testing.expect(trap == null);
        var caller_exports: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst2, &caller_exports);
        defer vec.wasm_extern_vec_delete(&caller_exports);
        var caller_args: c_types.WasmValVec = .{};
        var call_result = [_]c_types.WasmVal{.{}};
        var call_results = c_types.WasmValVec{ .size = 1, .data = &call_result };
        try testing.expect(func.wasm_func_call(
            externs.wasm_extern_as_func(caller_exports.data.?[0]).?,
            &caller_args,
            &call_results,
        ) == null);
        try testing.expectEqual(@as(i32, 777), call_result[0].of.i32);

        // Standalone mutable funcref global bound to an AOT instance rejects host/foreign funcref on wasm_global_set.
        var vgf: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vgf, cwasm_gf.len, cwasm_gf.ptr);
        defer vec.wasm_byte_vec_delete(&vgf);
        const mod_gf = ext.wamr_module_new_precompiled(store, &vgf).?;
        defer refs.wasm_module_delete(mod_gf);

        const gt = types.wasm_globaltype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), @backingInt(c_types.WasmMutability.@"var")).?;
        const null_fr = c_types.WasmVal{ .kind = @backingInt(c_types.WasmValKind.funcref), .of = .{ .ref = null } };
        const gf = externs.wasm_global_new(store, gt, &null_fr).?;
        types.wasm_globaltype_delete(gt);
        defer refs.wasm_global_delete(gf);

        var gimp = [_]?*c_types.WasmExtern{externs.wasm_global_as_extern(gf)};
        var giv = c_types.WasmExternVec{ .size = 1, .data = &gimp };
        const inst_gf = instance.wasm_instance_new(store, mod_gf, &giv, &trap).?;
        defer refs.wasm_instance_delete(inst_gf);

        const Noop = struct {
            fn cb(_: ?*const c_types.WasmValVec, _: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
                return null;
            }
        };
        var p0: c_types.WasmValtypeVec = .{};
        var r0: c_types.WasmValtypeVec = .{};
        const ft0 = types.wasm_functype_new(&p0, &r0).?;
        defer types.wasm_functype_delete(ft0);
        const host_fn = func.wasm_func_new(store, ft0, &Noop.cb).?;
        defer refs.wasm_func_delete(host_fn);
        const host_fr_val = c_types.WasmVal{ .kind = @backingInt(c_types.WasmValKind.funcref), .of = .{ .ref = refs.wasm_func_as_ref(host_fn) } };
        externs.wasm_global_set(gf, &host_fr_val);
        var out_fr: c_types.WasmVal = .{};
        externs.wasm_global_get(gf, &out_fr);
        defer refs.wasm_val_delete(&out_fr);
        try testing.expect(out_fr.of.ref == null);

        var gf_exports: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_gf, &gf_exports);
        defer vec.wasm_extern_vec_delete(&gf_exports);
        const set = externs.wasm_extern_as_func(gf_exports.data.?[1]).?;
        var no_args: c_types.WasmValVec = .{};
        try testing.expect(func.wasm_func_call(set, &no_args, &no_args) == null);
        const inst_gf2 = instance.wasm_instance_new(store, mod_gf, &giv, &trap).?;
        defer refs.wasm_instance_delete(inst_gf2);
        var gf_exports2: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_gf2, &gf_exports2);
        defer vec.wasm_extern_vec_delete(&gf_exports2);
        const is_null2 = externs.wasm_extern_as_func(gf_exports2.data.?[0]).?;
        var null_result = [_]c_types.WasmVal{.{}};
        var null_results = c_types.WasmValVec{ .size = 1, .data = &null_result };
        try testing.expect(func.wasm_func_call(is_null2, &no_args, &null_results) == null);
        try testing.expectEqual(@as(i32, 0), null_result[0].of.i32);
        externs.wasm_global_get(gf, &out_fr);
        try testing.expectEqual(@backingInt(c_types.WasmValKind.funcref), out_fr.kind);
        const stored = refs.wasm_ref_as_func(out_fr.of.ref) orelse return error.TestUnexpectedResult;
        var result = [_]c_types.WasmVal{.{}};
        var gf_results = c_types.WasmValVec{ .size = 1, .data = &result };
        try testing.expect(func.wasm_func_call(stored, &no_args, &gf_results) == null);
        try testing.expectEqual(@as(i32, 0), result[0].of.i32);
        externs.wasm_global_set(gf, &null_fr);
        try testing.expect(func.wasm_func_call(stored, &no_args, &gf_results) == null);
        try testing.expectEqual(@as(i32, 1), result[0].of.i32);
        try testing.expect(func.wasm_func_call(is_null2, &no_args, &null_results) == null);
        try testing.expectEqual(@as(i32, 1), null_result[0].of.i32);

        // 3. Cross-store engine policy enforced in wasm_module_obtain AND wasm_instance_new.
        const shared_aot = module.wasm_module_share(mod1).?;
        defer module.wasm_shared_module_delete(shared_aot);

        const icfg = engine.wasm_config_new().?;
        ext.wamr_config_set_backend(icfg, @backingInt(c_types.WamrBackend.interp));
        const ieng = engine.wasm_engine_new_with_config(icfg).?;
        defer engine.wasm_engine_delete(ieng);
        const istore = engine.wasm_store_new(ieng).?;
        defer engine.wasm_store_delete(istore);
        try testing.expect(module.wasm_module_obtain(istore, shared_aot) == null);
        try testing.expect(instance.wasm_instance_new(istore, mod1, &tiv, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
        trap = null;

        const fcfg = engine.wasm_config_new().?;
        ext.wamr_config_set_fuel(fcfg, 50);
        const feng = engine.wasm_engine_new_with_config(fcfg).?;
        defer engine.wasm_engine_delete(feng);
        const fstore = engine.wasm_store_new(feng).?;
        defer engine.wasm_store_delete(fstore);
        try testing.expect(module.wasm_module_obtain(fstore, shared_aot) == null);
        try testing.expect(instance.wasm_instance_new(fstore, mod1, &tiv, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
    }
}

test "wasm-c-api: trapping (start) retains elem owner, (start) table_grow refreshes vmctx, cross-store/typed-ref/bulk-grow-cache" {
    // 1. Interpreter: active elem + trapping (start) keeps table entry safely callable;
    //    cross-store import fails closed; untyped host table/global into typed funcref import fails closed.
    if (config.interp) {
        const cfg = engine.wasm_config_new().?;
        ext.wamr_config_set_backend(cfg, @backingInt(c_types.WamrBackend.interp));
        const eng = engine.wasm_engine_new_with_config(cfg).?;
        defer engine.wasm_engine_delete(eng);
        const store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store);
        const store2 = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(store2);

        const tlim = c_types.WasmLimits{ .min = 1, .max = 4 };
        const tt = types.wasm_tabletype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), &tlim).?;
        const tbl = externs.wasm_table_new(store, tt, null).?;
        types.wasm_tabletype_delete(tt);
        defer refs.wasm_table_delete(tbl);

        var vt: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vt, test_elem_start_trap_wasm.len, &test_elem_start_trap_wasm);
        defer vec.wasm_byte_vec_delete(&vt);
        const mod_trap = module.wasm_module_new(store, &vt).?;
        defer refs.wasm_module_delete(mod_trap);

        var vc: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vc, test_shared_tbl_caller_wasm.len, &test_shared_tbl_caller_wasm);
        defer vec.wasm_byte_vec_delete(&vc);
        const mod_cal = module.wasm_module_new(store, &vc).?;
        defer refs.wasm_module_delete(mod_cal);

        var timp = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(tbl)};
        var tiv = c_types.WasmExternVec{ .size = 1, .data = &timp };
        var trap: ?*c_types.WasmTrap = null;

        // Cross-store table import must fail closed.
        const mod_cal2 = module.wasm_module_new(store2, &vc).?;
        defer refs.wasm_module_delete(mod_cal2);
        try testing.expect(instance.wasm_instance_new(store2, mod_cal2, &tiv, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
        trap = null;

        // Active elem + trapping (start): instantiation fails with trap, but tbl[0] stays live & callable.
        try testing.expect(instance.wasm_instance_new(store, mod_trap, &tiv, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
        trap = null;

        const inst_cal = instance.wasm_instance_new(store, mod_cal, &tiv, &trap).?;
        defer refs.wasm_instance_delete(inst_cal);
        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_cal, &exps);
        defer vec.wasm_extern_vec_delete(&exps);
        var res = [_]c_types.WasmVal{.{}};
        var ev = c_types.WasmValVec{};
        var rv = c_types.WasmValVec{ .size = 1, .data = &res };
        try testing.expect(func.wasm_func_call(externs.wasm_extern_as_func(exps.data.?[0]).?, &ev, &rv) == null);
        try testing.expectEqual(@as(i32, 777), res[0].of.i32);

        // Local mutable typed funcref globals remain valid because their function
        // indices never cross an instance boundary.
        var vlg: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vlg, test_local_mut_typed_funcref_global_wasm.len, &test_local_mut_typed_funcref_global_wasm);
        defer vec.wasm_byte_vec_delete(&vlg);
        const mod_lg = module.wasm_module_new(store, &vlg).?;
        defer refs.wasm_module_delete(mod_lg);
        var no_imports: c_types.WasmExternVec = .{};
        const inst_lg = instance.wasm_instance_new(store, mod_lg, &no_imports, &trap).?;
        defer refs.wasm_instance_delete(inst_lg);
        var lg_exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_lg, &lg_exps);
        defer vec.wasm_extern_vec_delete(&lg_exps);
        var lg_res = [_]c_types.WasmVal{.{}};
        var lg_args: c_types.WasmValVec = .{};
        var lg_results = c_types.WasmValVec{ .size = 1, .data = &lg_res };
        try testing.expect(func.wasm_func_call(externs.wasm_extern_as_func(lg_exps.data.?[0]).?, &lg_args, &lg_results) == null);
        try testing.expectEqual(@as(i32, 42), lg_res[0].of.i32);

        // Untyped host-created table MUST fail closed when imported into a typed
        // funcref table import.
        var vtt: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vtt, test_typed_funcref_table_import_wasm.len, &test_typed_funcref_table_import_wasm);
        defer vec.wasm_byte_vec_delete(&vtt);
        const mod_tt = module.wasm_module_new(store, &vtt).?;
        defer refs.wasm_module_delete(mod_tt);
        try testing.expect(instance.wasm_instance_new(store, mod_tt, &tiv, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
        trap = null;

        var vtg: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vtg, test_typed_funcref_global_import_wasm.len, &test_typed_funcref_global_import_wasm);
        defer vec.wasm_byte_vec_delete(&vtg);
        const mod_tg = module.wasm_module_new(store, &vtg).?;
        defer refs.wasm_module_delete(mod_tg);

        // A mutable typed funcref exported by one interpreter instance cannot
        // be shared with another: guest global.set cannot update provenance.
        var veg: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&veg, test_mut_typed_funcref_global_export_wasm.len, &test_mut_typed_funcref_global_export_wasm);
        defer vec.wasm_byte_vec_delete(&veg);
        const mod_eg = module.wasm_module_new(store, &veg).?;
        defer refs.wasm_module_delete(mod_eg);
        const inst_eg = instance.wasm_instance_new(store, mod_eg, &no_imports, &trap).?;
        defer refs.wasm_instance_delete(inst_eg);
        var eg_exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_eg, &eg_exps);
        defer vec.wasm_extern_vec_delete(&eg_exps);
        var eg_imp = [_]?*c_types.WasmExtern{eg_exps.data.?[0]};
        var eg_iv = c_types.WasmExternVec{ .size = 1, .data = &eg_imp };
        try testing.expect(instance.wasm_instance_new(store, mod_tg, &eg_iv, &trap) == null);
        try testing.expect(trap != null);
        var eg_msg: c_types.WasmMessage = .{};
        refs.wasm_trap_message(trap, &eg_msg);
        defer vec.wasm_byte_vec_delete(&eg_msg);
        try testing.expectEqualStrings(
            "mutable funcref global imports are unsupported by interpreter",
            std.mem.sliceTo(eg_msg.slice(), 0),
        );
        refs.wasm_trap_delete(trap);
        trap = null;

        // Standalone host-created mutable funcref globals are rejected by the
        // same fail-closed import policy.
        const gt = types.wasm_globaltype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), @backingInt(c_types.WasmMutability.@"var")).?;
        const null_fr = c_types.WasmVal{ .kind = @backingInt(c_types.WasmValKind.funcref), .of = .{ .ref = null } };
        const host_g = externs.wasm_global_new(store, gt, &null_fr).?;
        types.wasm_globaltype_delete(gt);
        defer refs.wasm_global_delete(host_g);
        var gimp = [_]?*c_types.WasmExtern{externs.wasm_global_as_extern(host_g)};
        var giv = c_types.WasmExternVec{ .size = 1, .data = &gimp };
        try testing.expect(instance.wasm_instance_new(store, mod_tg, &giv, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
    }

    if (comptime !config.aot) return;
    if (comptime (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)) return;
    const aot_compile = @import("../../component/aot_compile.zig");

    const eng = engine.wasm_engine_new().?;
    defer engine.wasm_engine_delete(eng);
    const store = engine.wasm_store_new(eng).?;
    defer engine.wasm_store_delete(store);

    // 2. AOT: active elem + trapping (start) remains callable from a second instance.
    {
        const cwasm_trap = try aot_compile.compileCoreWasm(testing.allocator, &test_elem_start_trap_wasm, .{});
        defer testing.allocator.free(cwasm_trap);
        const cwasm_cal = try aot_compile.compileCoreWasm(testing.allocator, &test_shared_tbl_caller_wasm, .{});
        defer testing.allocator.free(cwasm_cal);

        var vt: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vt, cwasm_trap.len, cwasm_trap.ptr);
        defer vec.wasm_byte_vec_delete(&vt);
        const mod_trap = ext.wamr_module_new_precompiled(store, &vt).?;
        defer refs.wasm_module_delete(mod_trap);

        var vc: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vc, cwasm_cal.len, cwasm_cal.ptr);
        defer vec.wasm_byte_vec_delete(&vc);
        const mod_cal = ext.wamr_module_new_precompiled(store, &vc).?;
        defer refs.wasm_module_delete(mod_cal);

        const tlim = c_types.WasmLimits{ .min = 1, .max = 4 };
        const tt = types.wasm_tabletype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), &tlim).?;
        const tbl = externs.wasm_table_new(store, tt, null).?;
        types.wasm_tabletype_delete(tt);
        defer refs.wasm_table_delete(tbl);

        var timp = [_]?*c_types.WasmExtern{externs.wasm_table_as_extern(tbl)};
        var tiv = c_types.WasmExternVec{ .size = 1, .data = &timp };
        var trap: ?*c_types.WasmTrap = null;
        try testing.expect(instance.wasm_instance_new(store, mod_trap, &tiv, &trap) == null);
        try testing.expect(trap != null);
        refs.wasm_trap_delete(trap);
        trap = null;
        const caller = instance.wasm_instance_new(store, mod_cal, &tiv, &trap).?;
        defer refs.wasm_instance_delete(caller);
        try testing.expect(trap == null);
        var caller_exports: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(caller, &caller_exports);
        defer vec.wasm_extern_vec_delete(&caller_exports);
        var no_args: c_types.WasmValVec = .{};
        var call_result = [_]c_types.WasmVal{.{}};
        var call_results = c_types.WasmValVec{ .size = 1, .data = &call_result };
        try testing.expect(func.wasm_func_call(
            externs.wasm_extern_as_func(caller_exports.data.?[0]).?,
            &no_args,
            &call_results,
        ) == null);
        try testing.expectEqual(@as(i32, 777), call_result[0].of.i32);
    }

    // 3. AOT: host wasm_table_grow called during `(start)` refreshes AOT vmctx live.
    {
        const cwasm_sg = try aot_compile.compileCoreWasm(testing.allocator, &test_start_table_grow_wasm, .{});
        defer testing.allocator.free(cwasm_sg);
        var vsg: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vsg, cwasm_sg.len, cwasm_sg.ptr);
        defer vec.wasm_byte_vec_delete(&vsg);
        const mod_sg = ext.wamr_module_new_precompiled(store, &vsg).?;
        defer refs.wasm_module_delete(mod_sg);

        const tlim = c_types.WasmLimits{ .min = 1, .max = 4 };
        const tt = types.wasm_tabletype_new(types.wasm_valtype_new(@backingInt(c_types.WasmValKind.funcref)), &tlim).?;
        const tbl = externs.wasm_table_new(store, tt, null).?;
        types.wasm_tabletype_delete(tt);
        defer refs.wasm_table_delete(tbl);

        const GrowCtx = struct {
            tbl: *c_types.WasmTable,
            dbl: *c_types.WasmFunc,
        };
        const Cbs = struct {
            fn dbl(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
                results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = args.?.data.?[0].of.i32 * 2 } };
                return null;
            }
            fn onStart(env_ptr: ?*anyopaque, _: ?*const c_types.WasmValVec, _: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
                const ctx: *GrowCtx = @ptrCast(@alignCast(env_ptr.?));
                if (!externs.wasm_table_grow(ctx.tbl, 2, refs.wasm_func_as_ref(ctx.dbl))) {
                    return refs.wasm_trap_new(null, null);
                }
                return null;
            }
        };
        const ft1 = makeFuncType1_1(.i32, .i32);
        defer types.wasm_functype_delete(ft1);
        const dbl_fn = func.wasm_func_new(store, ft1, &Cbs.dbl).?;
        defer refs.wasm_func_delete(dbl_fn);

        var gctx = GrowCtx{ .tbl = tbl, .dbl = dbl_fn };
        var p0: c_types.WasmValtypeVec = .{};
        var r0: c_types.WasmValtypeVec = .{};
        const ft0 = types.wasm_functype_new(&p0, &r0).?;
        defer types.wasm_functype_delete(ft0);
        const start_cb = func.wasm_func_new_with_env(store, ft0, &Cbs.onStart, &gctx, null).?;
        defer refs.wasm_func_delete(start_cb);

        var imps = [_]?*c_types.WasmExtern{ externs.wasm_func_as_extern(start_cb), externs.wasm_table_as_extern(tbl) };
        var iv = c_types.WasmExternVec{ .size = 2, .data = &imps };
        var trap: ?*c_types.WasmTrap = null;
        const inst_sg = instance.wasm_instance_new(store, mod_sg, &iv, &trap) orelse return error.TestUnexpectedResult;
        defer refs.wasm_instance_delete(inst_sg);

        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_sg, &exps);
        defer vec.wasm_extern_vec_delete(&exps);
        var out_g: c_types.WasmVal = .{};
        externs.wasm_global_get(externs.wasm_extern_as_global(exps.data.?[0]).?, &out_g);
        try testing.expectEqual(@as(i32, 42), out_g.of.i32);
    }

    // 4. AOT: non-null funcref arg fails closed (null funcref arg succeeds).
    {
        const cwasm_fa = try aot_compile.compileCoreWasm(testing.allocator, &test_funcref_arg_wasm, .{});
        defer testing.allocator.free(cwasm_fa);
        var vfa: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&vfa, cwasm_fa.len, cwasm_fa.ptr);
        defer vec.wasm_byte_vec_delete(&vfa);
        const mod_fa = ext.wamr_module_new_precompiled(store, &vfa).?;
        defer refs.wasm_module_delete(mod_fa);
        var empty = c_types.WasmExternVec{};
        var trap: ?*c_types.WasmTrap = null;
        const inst_fa = instance.wasm_instance_new(store, mod_fa, &empty, &trap).?;
        defer refs.wasm_instance_delete(inst_fa);
        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_fa, &exps);
        defer vec.wasm_extern_vec_delete(&exps);
        const is_null_fn = externs.wasm_extern_as_func(exps.data.?[0]).?;

        var a_null = [_]c_types.WasmVal{.{ .kind = @backingInt(c_types.WasmValKind.funcref), .of = .{ .ref = null } }};
        var r_out = [_]c_types.WasmVal{.{}};
        var av_null = c_types.WasmValVec{ .size = 1, .data = &a_null };
        var rv = c_types.WasmValVec{ .size = 1, .data = &r_out };
        try testing.expect(func.wasm_func_call(is_null_fn, &av_null, &rv) == null);
        try testing.expectEqual(@as(i32, 1), r_out[0].of.i32);

        var a_nonnull = [_]c_types.WasmVal{.{ .kind = @backingInt(c_types.WasmValKind.funcref), .of = .{ .ref = refs.wasm_func_as_ref(is_null_fn) } }};
        var av_nonnull = c_types.WasmValVec{ .size = 1, .data = &a_nonnull };
        const fr_trap = func.wasm_func_call(is_null_fn, &av_nonnull, &rv);
        try testing.expect(fr_trap != null);
        refs.wasm_trap_delete(fr_trap);
    }

    // 5. Direct-callback stub cache: wasm_table_grow(aot_tbl, 5000, host_ref) consumes 1 slot total.
    {
        const cache_store = engine.wasm_store_new(eng).?;
        defer engine.wasm_store_delete(cache_store);
        const cwasm_6k = try aot_compile.compileCoreWasm(testing.allocator, &test_table_6000_wasm, .{});
        defer testing.allocator.free(cwasm_6k);
        var v6k: c_types.WasmByteVec = .{};
        vec.wasm_byte_vec_new(&v6k, cwasm_6k.len, cwasm_6k.ptr);
        defer vec.wasm_byte_vec_delete(&v6k);
        const mod_6k = ext.wamr_module_new_precompiled(cache_store, &v6k).?;
        defer refs.wasm_module_delete(mod_6k);

        var empty = c_types.WasmExternVec{};
        var trap: ?*c_types.WasmTrap = null;
        const inst_6k = instance.wasm_instance_new(cache_store, mod_6k, &empty, &trap).?;
        defer refs.wasm_instance_delete(inst_6k);
        var exps: c_types.WasmExternVec = .{};
        instance.wasm_instance_exports(inst_6k, &exps);
        defer vec.wasm_extern_vec_delete(&exps);
        const tbl_6k = externs.wasm_extern_as_table(exps.data.?[0]).?;
        const call_ind = externs.wasm_extern_as_func(exps.data.?[1]).?;

        const Triple = struct {
            fn cb(args: ?*const c_types.WasmValVec, results: ?*c_types.WasmValVec) callconv(.c) ?*c_types.WasmTrap {
                results.?.data.?[0] = .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = args.?.data.?[0].of.i32 * 3 } };
                return null;
            }
        };
        const ft = makeFuncType1_1(.i32, .i32);
        defer types.wasm_functype_delete(ft);
        const triple_fn = func.wasm_func_new(cache_store, ft, &Triple.cb).?;
        defer refs.wasm_func_delete(triple_fn);

        try testing.expect(externs.wasm_table_grow(tbl_6k, 5000, refs.wasm_func_as_ref(triple_fn)));
        try testing.expectEqual(@as(u32, 5001), externs.wasm_table_size(tbl_6k));
        const cs_obj = engine.StoreObj.fromC(cache_store).?;
        try testing.expectEqual(@as(u32, 1), cs_obj.trampoline_pool.?.next_slot);

        var ca = [_]c_types.WasmVal{
            .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 5000 } },
            .{ .kind = @backingInt(c_types.WasmValKind.i32), .of = .{ .i32 = 14 } },
        };
        var cr = [_]c_types.WasmVal{.{}};
        var cav = c_types.WasmValVec{ .size = 2, .data = &ca };
        var crv = c_types.WasmValVec{ .size = 1, .data = &cr };
        try testing.expect(func.wasm_func_call(call_ind, &cav, &crv) == null);
        try testing.expectEqual(@as(i32, 42), cr[0].of.i32);
    }
}
