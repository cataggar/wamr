//! Minimal zero-dependency Rust FFI smoke test exercising `include/wasm.h`,
//! `include/wasi.h`, and `include/wamr_ext.h` directly against `libwamr.a`.

use std::ffi::{c_char, c_void, CString};
use std::ptr;

#[repr(C)]
struct WasmEngine { _private: [u8; 0] }
#[repr(C)]
struct WasmStore { _private: [u8; 0] }
#[repr(C)]
struct WasmModule { _private: [u8; 0] }
#[repr(C)]
struct WasmInstance { _private: [u8; 0] }
#[repr(C)]
struct WasmFunc { _private: [u8; 0] }
#[repr(C)]
struct WasmGlobal { _private: [u8; 0] }
#[repr(C)]
struct WasmMemory { _private: [u8; 0] }
#[repr(C)]
struct WasmExtern { _private: [u8; 0] }
#[repr(C)]
struct WasmRef { _private: [u8; 0] }
#[repr(C)]
struct WasmTrap { _private: [u8; 0] }
#[repr(C)]
struct WasmValtype { _private: [u8; 0] }
#[repr(C)]
struct WasmFunctype { _private: [u8; 0] }
#[repr(C)]
struct WasmGlobaltype { _private: [u8; 0] }
#[repr(C)]
struct WasmMemorytype { _private: [u8; 0] }
#[repr(C)]
struct WasiConfig { _private: [u8; 0] }

#[repr(C)]
#[derive(Copy, Clone)]
struct WasmLimits {
    min: u32,
    max: u32,
}

#[repr(C)]
struct WasmByteVec {
    size: usize,
    data: *mut u8,
}

#[repr(C)]
struct WasmValtypeVec {
    size: usize,
    data: *mut *mut WasmValtype,
}

#[repr(C)]
struct WasmExternVec {
    size: usize,
    data: *mut *mut WasmExtern,
}

#[repr(C)]
#[derive(Copy, Clone)]
union WasmValUnion {
    i32_: i32,
    i64_: i64,
    f32_: f32,
    f64_: f64,
    ref_: *mut WasmRef,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct WasmVal {
    kind: u8,
    of: WasmValUnion,
}

#[repr(C)]
struct WasmValVec {
    size: usize,
    data: *mut WasmVal,
}

const WASM_I32: u8 = 0;
const WASM_VAR: u8 = 1;

type WasmFuncCallbackWithEnv =
    extern "C" fn(*mut c_void, *const WasmValVec, *mut WasmValVec) -> *mut WasmTrap;
type WasmFinalizer = extern "C" fn(*mut c_void);

extern "C" {
    fn wasm_engine_new() -> *mut WasmEngine;
    fn wasm_engine_delete(engine: *mut WasmEngine);
    fn wasm_store_new(engine: *mut WasmEngine) -> *mut WasmStore;
    fn wasm_store_delete(store: *mut WasmStore);

    fn wasm_byte_vec_new(out: *mut WasmByteVec, size: usize, data: *const u8);
    fn wasm_byte_vec_delete(vec: *mut WasmByteVec);
    fn wasm_valtype_new(kind: u8) -> *mut WasmValtype;
    fn wasm_valtype_vec_new(out: *mut WasmValtypeVec, size: usize, data: *const *mut WasmValtype);
    fn wasm_functype_new(params: *mut WasmValtypeVec, results: *mut WasmValtypeVec) -> *mut WasmFunctype;
    fn wasm_functype_delete(ft: *mut WasmFunctype);
    fn wasm_globaltype_new(vt: *mut WasmValtype, mutability: u8) -> *mut WasmGlobaltype;
    fn wasm_globaltype_delete(gt: *mut WasmGlobaltype);
    fn wasm_memorytype_new(limits: *const WasmLimits) -> *mut WasmMemorytype;
    fn wasm_memorytype_delete(mt: *mut WasmMemorytype);

    fn wasm_module_validate(store: *mut WasmStore, binary: *const WasmByteVec) -> bool;
    fn wasm_module_new(store: *mut WasmStore, binary: *const WasmByteVec) -> *mut WasmModule;
    fn wasm_module_delete(module: *mut WasmModule);

    fn wasm_func_new_with_env(
        store: *mut WasmStore,
        ft: *const WasmFunctype,
        cb: WasmFuncCallbackWithEnv,
        env: *mut c_void,
        finalizer: Option<WasmFinalizer>,
    ) -> *mut WasmFunc;
    fn wasm_func_delete(f: *mut WasmFunc);
    fn wasm_func_call(f: *const WasmFunc, args: *const WasmValVec, results: *mut WasmValVec) -> *mut WasmTrap;

    fn wasm_global_new(store: *mut WasmStore, gt: *const WasmGlobaltype, val: *const WasmVal) -> *mut WasmGlobal;
    fn wasm_global_get(g: *const WasmGlobal, out: *mut WasmVal);
    fn wasm_global_set(g: *mut WasmGlobal, val: *const WasmVal);
    fn wasm_global_delete(g: *mut WasmGlobal);

    fn wasm_memory_new(store: *mut WasmStore, mt: *const WasmMemorytype) -> *mut WasmMemory;
    fn wasm_memory_size(m: *const WasmMemory) -> u32;
    fn wasm_memory_grow(m: *mut WasmMemory, delta: u32) -> bool;
    fn wasm_memory_delete(m: *mut WasmMemory);

    fn wasm_func_as_extern(f: *mut WasmFunc) -> *mut WasmExtern;
    fn wasm_extern_as_func(e: *mut WasmExtern) -> *mut WasmFunc;
    fn wasm_extern_vec_delete(vec: *mut WasmExternVec);

    fn wasm_instance_new(
        store: *mut WasmStore,
        module: *const WasmModule,
        imports: *const WasmExternVec,
        trap: *mut *mut WasmTrap,
    ) -> *mut WasmInstance;
    fn wasm_instance_exports(inst: *const WasmInstance, out: *mut WasmExternVec);
    fn wasm_instance_delete(inst: *mut WasmInstance);
    fn wasm_trap_delete(trap: *mut WasmTrap);

    fn wasi_config_new() -> *mut WasiConfig;
    fn wasi_config_set_argv(cfg: *mut WasiConfig, argc: usize, argv: *const *const c_char) -> bool;
    fn wamr_instance_new_wasi(
        store: *mut WasmStore,
        module: *const WasmModule,
        cfg: *mut WasiConfig,
        extra_imports: *const WasmExternVec,
        trap: *mut *mut WasmTrap,
    ) -> *mut WasmInstance;
    fn wamr_store_wasi_exit_code(store: *const WasmStore, out: *mut u32) -> bool;
}

/* (module
 *   (import "env" "cb" (func $cb (param i32) (result i32)))
 *   (func (export "run") (param i32) (result i32) local.get 0 call $cb))
 */
const IMPORT_WASM: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    0x02, 0x0a, 0x01, 0x03, b'e', b'n', b'v', 0x02, b'c', b'b', 0x00, 0x00,
    0x03, 0x02, 0x01, 0x00,
    0x07, 0x07, 0x01, 0x03, b'r', b'u', b'n', 0x00, 0x01,
    0x0a, 0x08, 0x01, 0x06, 0x00, 0x20, 0x00, 0x10, 0x00, 0x0b,
];

/* (module
 *   (import "wasi_snapshot_preview1" "proc_exit" (func $exit (param i32)))
 *   (func (export "_start") i32.const 7 call $exit))
 */
const WASI_EXIT_WASM: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x08, 0x02,
    0x60, 0x01, 0x7f, 0x00,
    0x60, 0x00, 0x00,
    0x02, 0x24, 0x01,
    0x16, b'w',b'a',b's',b'i',b'_',b's',b'n',b'a',b'p',b's',b'h',b'o',b't',b'_',b'p',b'r',b'e',b'v',b'i',b'e',b'w',b'1',
    0x09, b'p',b'r',b'o',b'c',b'_',b'e',b'x',b'i',b't', 0x00, 0x00,
    0x03, 0x02, 0x01, 0x01,
    0x07, 0x0a, 0x01, 0x06, b'_',b's',b't',b'a',b'r',b't', 0x00, 0x01,
    0x0a, 0x08, 0x01, 0x06, 0x00, 0x41, 0x07, 0x10, 0x00, 0x0b,
];

struct RustEnv {
    addend: i32,
    finalized: bool,
}

extern "C" fn rust_host_cb(
    env: *mut c_void,
    args: *const WasmValVec,
    results: *mut WasmValVec,
) -> *mut WasmTrap {
    unsafe {
        let state = &*(env as *const RustEnv);
        let x = (*(*args).data).of.i32_;
        *(*results).data = WasmVal {
            kind: WASM_I32,
            of: WasmValUnion { i32_: x + state.addend },
        };
    }
    ptr::null_mut()
}

extern "C" fn rust_env_finalize(env: *mut c_void) {
    unsafe {
        let state = &mut *(env as *mut RustEnv);
        state.finalized = true;
    }
}

fn main() {
    unsafe {
        let engine = wasm_engine_new();
        assert!(!engine.is_null());
        let store = wasm_store_new(engine);
        assert!(!store.is_null());

        // Standard wasm_module_validate / wasm_module_new MUST reject .cwasm (\0aot).
        let fake_cwasm: [u8; 8] = [0x00, b'a', b'o', b't', 0x0b, 0x00, 0x00, 0x00];
        let mut cwasm_vec = WasmByteVec { size: 0, data: ptr::null_mut() };
        wasm_byte_vec_new(&mut cwasm_vec, fake_cwasm.len(), fake_cwasm.as_ptr());
        assert!(!wasm_module_validate(store, &cwasm_vec));
        assert!(wasm_module_new(store, &cwasm_vec).is_null());
        wasm_byte_vec_delete(&mut cwasm_vec);

        let mut env = RustEnv { addend: 30, finalized: false };
        {
            let cb_store = wasm_store_new(engine);
            assert!(!cb_store.is_null());
            let mut bin = WasmByteVec { size: 0, data: ptr::null_mut() };
            wasm_byte_vec_new(&mut bin, IMPORT_WASM.len(), IMPORT_WASM.as_ptr());
            assert!(wasm_module_validate(cb_store, &bin));
            let module = wasm_module_new(cb_store, &bin);
            wasm_byte_vec_delete(&mut bin);
            assert!(!module.is_null());

            let p_vt = wasm_valtype_new(WASM_I32);
            let r_vt = wasm_valtype_new(WASM_I32);
            let mut p_vec = WasmValtypeVec { size: 0, data: ptr::null_mut() };
            let mut r_vec = WasmValtypeVec { size: 0, data: ptr::null_mut() };
            wasm_valtype_vec_new(&mut p_vec, 1, &p_vt);
            wasm_valtype_vec_new(&mut r_vec, 1, &r_vt);
            let ft = wasm_functype_new(&mut p_vec, &mut r_vec);
            let host_fn = wasm_func_new_with_env(
                cb_store,
                ft,
                rust_host_cb,
                (&mut env as *mut RustEnv).cast::<c_void>(),
                Some(rust_env_finalize),
            );
            wasm_functype_delete(ft);
            assert!(!host_fn.is_null());

            let mut imp_ext = wasm_func_as_extern(host_fn);
            let imports = WasmExternVec { size: 1, data: &mut imp_ext };
            let mut trap: *mut WasmTrap = ptr::null_mut();
            let inst = wasm_instance_new(cb_store, module, &imports, &mut trap);
            assert!(!inst.is_null() && trap.is_null());

            let mut exports = WasmExternVec { size: 0, data: ptr::null_mut() };
            wasm_instance_exports(inst, &mut exports);
            assert_eq!(exports.size, 1);
            let run_fn = wasm_extern_as_func(*exports.data);
            assert!(!run_fn.is_null());

            let mut arg = WasmVal { kind: WASM_I32, of: WasmValUnion { i32_: 12 } };
            let mut res = WasmVal { kind: WASM_I32, of: WasmValUnion { i32_: 0 } };
            let args_vec = WasmValVec { size: 1, data: &mut arg };
            let mut res_vec = WasmValVec { size: 1, data: &mut res };
            let call_trap = wasm_func_call(run_fn, &args_vec, &mut res_vec);
            assert!(call_trap.is_null());
            assert_eq!(res.of.i32_, 42);

            wasm_extern_vec_delete(&mut exports);
            wasm_instance_delete(inst);
            wasm_func_delete(host_fn);
            wasm_module_delete(module);
            wasm_store_delete(cb_store);
        }
        assert!(env.finalized);

        let gt = wasm_globaltype_new(wasm_valtype_new(WASM_I32), WASM_VAR);
        let init_val = WasmVal { kind: WASM_I32, of: WasmValUnion { i32_: 5 } };
        let g = wasm_global_new(store, gt, &init_val);
        wasm_globaltype_delete(gt);
        assert!(!g.is_null());
        let next_val = WasmVal { kind: WASM_I32, of: WasmValUnion { i32_: 99 } };
        wasm_global_set(g, &next_val);
        let mut out_val = WasmVal { kind: WASM_I32, of: WasmValUnion { i32_: 0 } };
        wasm_global_get(g, &mut out_val);
        assert_eq!(out_val.of.i32_, 99);
        wasm_global_delete(g);

        let limits = WasmLimits { min: 1, max: 4 };
        let mt = wasm_memorytype_new(&limits);
        let mem = wasm_memory_new(store, mt);
        wasm_memorytype_delete(mt);
        assert!(!mem.is_null());
        assert_eq!(wasm_memory_size(mem), 1);
        assert!(wasm_memory_grow(mem, 1));
        assert_eq!(wasm_memory_size(mem), 2);
        wasm_memory_delete(mem);

        let mut wbin = WasmByteVec { size: 0, data: ptr::null_mut() };
        wasm_byte_vec_new(&mut wbin, WASI_EXIT_WASM.len(), WASI_EXIT_WASM.as_ptr());
        let wmod = wasm_module_new(store, &wbin);
        wasm_byte_vec_delete(&mut wbin);
        assert!(!wmod.is_null());

        let wcfg = wasi_config_new();
        let arg0 = CString::new("rust-smoke").unwrap();
        let argv = [arg0.as_ptr()];
        assert!(wasi_config_set_argv(wcfg, 1, argv.as_ptr()));
        let mut wtrap: *mut WasmTrap = ptr::null_mut();
        let winst = wamr_instance_new_wasi(store, wmod, wcfg, ptr::null(), &mut wtrap);
        assert!(!winst.is_null() && wtrap.is_null());

        let mut wexps = WasmExternVec { size: 0, data: ptr::null_mut() };
        wasm_instance_exports(winst, &mut wexps);
        assert_eq!(wexps.size, 1);
        let start_fn = wasm_extern_as_func(*wexps.data);
        let empty = WasmValVec { size: 0, data: ptr::null_mut() };
        let mut empty_mut = WasmValVec { size: 0, data: ptr::null_mut() };
        let exit_trap = wasm_func_call(start_fn, &empty, &mut empty_mut);
        assert!(!exit_trap.is_null());
        wasm_trap_delete(exit_trap);

        let mut exit_code: u32 = 0;
        assert!(wamr_store_wasi_exit_code(store, &mut exit_code));
        assert_eq!(exit_code, 7);

        wasm_extern_vec_delete(&mut wexps);
        wasm_instance_delete(winst);
        wasm_module_delete(wmod);

        wasm_store_delete(store);
        wasm_engine_delete(engine);
    }
    println!("wasm-c-api Rust FFI smoke test passed!");
}
