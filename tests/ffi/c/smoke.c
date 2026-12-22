/*
 * Standard wasm-c-api (include/wasm.h + include/wasi.h + include/wamr_ext.h)
 * C11 FFI smoke test against libwamr.a.
 */

#include "wasm.h"
#include "wasi.h"
#include "wamr_ext.h"

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      return 1;                                                              \
    }                                                                        \
  } while (0)

/* (module
 *   (func (export "add")    (param i32 i32) (result i32) local.get 0 local.get 1 i32.add)
 *   (func (export "add64")  (param i64 i64) (result i64) local.get 0 local.get 1 i64.add)
 *   (func (export "addf32") (param f32 f32) (result f32) local.get 0 local.get 1 f32.add)
 *   (func (export "addf64") (param f64 f64) (result f64) local.get 0 local.get 1 f64.add)
 *   (func (export "swap")   (param i32 i64) (result i64 i32) local.get 1 local.get 0))
 */
static const uint8_t ARITH_WASM[] = {
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  /* type section */
  0x01, 0x20, 0x05,
  0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
  0x60, 0x02, 0x7e, 0x7e, 0x01, 0x7e,
  0x60, 0x02, 0x7d, 0x7d, 0x01, 0x7d,
  0x60, 0x02, 0x7c, 0x7c, 0x01, 0x7c,
  0x60, 0x02, 0x7f, 0x7e, 0x02, 0x7e, 0x7f,
  /* func section */
  0x03, 0x06, 0x05, 0x00, 0x01, 0x02, 0x03, 0x04,
  /* export section */
  0x07, 0x28, 0x05,
  0x03, 'a', 'd', 'd', 0x00, 0x00,
  0x05, 'a', 'd', 'd', '6', '4', 0x00, 0x01,
  0x06, 'a', 'd', 'd', 'f', '3', '2', 0x00, 0x02,
  0x06, 'a', 'd', 'd', 'f', '6', '4', 0x00, 0x03,
  0x04, 's', 'w', 'a', 'p', 0x00, 0x04,
  /* code section */
  0x0a, 0x28, 0x05,
  0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
  0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x7c, 0x0b,
  0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x92, 0x0b,
  0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0xa0, 0x0b,
  0x06, 0x00, 0x20, 0x01, 0x20, 0x00, 0x0b,
};

/* (module
 *   (import "env" "mul_env" (func $cb (param i32) (result i32)))
 *   (func (export "call_cb") (param i32) (result i32) local.get 0 call $cb))
 */
static const uint8_t HOST_CB_WASM[] = {
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
  0x02, 0x0f, 0x01, 0x03, 'e', 'n', 'v', 0x07, 'm', 'u', 'l', '_', 'e', 'n', 'v', 0x00, 0x00,
  0x03, 0x02, 0x01, 0x00,
  0x07, 0x0b, 0x01, 0x07, 'c', 'a', 'l', 'l', '_', 'c', 'b', 0x00, 0x01,
  0x0a, 0x08, 0x01, 0x06, 0x00, 0x20, 0x00, 0x10, 0x00, 0x0b,
};

/* (module (func (export "boom") unreachable)) */
static const uint8_t TRAP_WASM[] = {
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
  0x03, 0x02, 0x01, 0x00,
  0x07, 0x08, 0x01, 0x04, 'b', 'o', 'o', 'm', 0x00, 0x00,
  0x0a, 0x05, 0x01, 0x03, 0x00, 0x00, 0x0b,
};

/* (module (func $init unreachable) (start $init)) */
static const uint8_t START_TRAP_WASM[] = {
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
  0x03, 0x02, 0x01, 0x00,
  0x08, 0x01, 0x00,
  0x0a, 0x05, 0x01, 0x03, 0x00, 0x00, 0x0b,
};

/* (module
 *   (import "env" "mem" (memory 1 4))
 *   (import "env" "g" (global (mut i32)))
 *   (func (export "touch") (param i32) (result i32)
 *     i32.const 0 local.get 0 i32.store
 *     global.get 0 local.get 0 i32.add global.set 0
 *     global.get 0)
 *   (export "mem" (memory 0))
 *   (export "g" (global 0)))
 */
static const uint8_t MEM_GLOBAL_WASM[] = {
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
  0x02, 0x16, 0x02,
  0x03, 'e', 'n', 'v', 0x03, 'm', 'e', 'm', 0x02, 0x01, 0x01, 0x04,
  0x03, 'e', 'n', 'v', 0x01, 'g', 0x03, 0x7f, 0x01,
  0x03, 0x02, 0x01, 0x00,
  0x07, 0x13, 0x03,
  0x05, 't', 'o', 'u', 'c', 'h', 0x00, 0x00,
  0x03, 'm', 'e', 'm', 0x02, 0x00,
  0x01, 'g', 0x03, 0x00,
  0x0a, 0x14, 0x01, 0x12, 0x00,
  0x41, 0x00, 0x20, 0x00, 0x36, 0x02, 0x00,
  0x23, 0x00, 0x20, 0x00, 0x6a, 0x24, 0x00,
  0x23, 0x00, 0x0b,
};

/* WASI preview1 module: writes "hello wasi!\n" to fd 1 and calls proc_exit(42). */
static const uint8_t WASI_HELLO_EXIT_WASM[] = {
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  /* type section: (4xi32)->i32, (i32)->(), ()->() */
  0x01, 0x10, 0x03,
  0x60, 0x04, 0x7f, 0x7f, 0x7f, 0x7f, 0x01, 0x7f,
  0x60, 0x01, 0x7f, 0x00,
  0x60, 0x00, 0x00,
  /* import section */
  0x02, 0x46, 0x02,
  0x16, 'w','a','s','i','_','s','n','a','p','s','h','o','t','_','p','r','e','v','i','e','w','1',
  0x08, 'f','d','_','w','r','i','t','e', 0x00, 0x00,
  0x16, 'w','a','s','i','_','s','n','a','p','s','h','o','t','_','p','r','e','v','i','e','w','1',
  0x09, 'p','r','o','c','_','e','x','i','t', 0x00, 0x01,
  /* func section: local func 0 (funcidx 2) -> type 2 */
  0x03, 0x02, 0x01, 0x02,
  /* memory section: 1 page */
  0x05, 0x03, 0x01, 0x00, 0x01,
  /* export section: "memory" + "_start" */
  0x07, 0x13, 0x02,
  0x06, 'm','e','m','o','r','y', 0x02, 0x00,
  0x06, '_','s','t','a','r','t', 0x00, 0x02,
  /* code section: fd_write(1, 0, 1, 32); proc_exit(42); */
  0x0a, 0x13, 0x01, 0x11, 0x00,
  0x41, 0x01, 0x41, 0x00, 0x41, 0x01, 0x41, 0x20,
  0x10, 0x00, 0x1a,
  0x41, 0x2a, 0x10, 0x01, 0x0b,
  /* data section */
  0x0b, 0x1f, 0x02,
  0x00, 0x41, 0x00, 0x0b, 0x08, 0x10, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00,
  0x00, 0x41, 0x10, 0x0b, 0x0c, 'h','e','l','l','o',' ','w','a','s','i','!','\n',
};

/* (module (func (export "spin") (loop br 0))) */
static const uint8_t SPIN_WASM[] = {
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
  0x03, 0x02, 0x01, 0x00,
  0x07, 0x08, 0x01, 0x04, 's', 'p', 'i', 'n', 0x00, 0x00,
  0x0a, 0x09, 0x01, 0x07, 0x00, 0x03, 0x40, 0x0c, 0x00, 0x0b, 0x0b,
};

/* (module
 *   (import "env" "echo" (func $echo (param externref) (result externref)))
 *   (func (export "pass") (param externref) (result externref) local.get 0 call $echo))
 */
static const uint8_t EXTERNREF_ECHO_WASM[] = {
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x06, 0x01, 0x60, 0x01, 0x6f, 0x01, 0x6f,
  0x02, 0x0c, 0x01, 0x03, 'e', 'n', 'v', 0x04, 'e', 'c', 'h', 'o', 0x00, 0x00,
  0x03, 0x02, 0x01, 0x00,
  0x07, 0x08, 0x01, 0x04, 'p', 'a', 's', 's', 0x00, 0x01,
  0x0a, 0x08, 0x01, 0x06, 0x00, 0x20, 0x00, 0x10, 0x00, 0x0b,
};

/* Exports "tbl" (table 1 4 funcref), "mem" (memory 1 4), "double", "call_ind", "load32". */
static const uint8_t GROW_TABLE_MEM_WASM[] = {
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x0c, 0x02, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
  0x03, 0x04, 0x03, 0x00, 0x01, 0x00,
  0x04, 0x05, 0x01, 0x70, 0x01, 0x01, 0x04,
  0x05, 0x04, 0x01, 0x01, 0x01, 0x04,
  0x07, 0x2a, 0x05,
  0x03, 't', 'b', 'l', 0x01, 0x00,
  0x03, 'm', 'e', 'm', 0x02, 0x00,
  0x06, 'd', 'o', 'u', 'b', 'l', 'e', 0x00, 0x00,
  0x08, 'c', 'a', 'l', 'l', '_', 'i', 'n', 'd', 0x00, 0x01,
  0x06, 'l', 'o', 'a', 'd', '3', '2', 0x00, 0x02,
  0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00,
  0x0a, 0x1b, 0x03,
  0x07, 0x00, 0x20, 0x00, 0x20, 0x00, 0x6a, 0x0b,
  0x09, 0x00, 0x20, 0x01, 0x20, 0x00, 0x11, 0x00, 0x00, 0x0b,
  0x07, 0x00, 0x20, 0x00, 0x28, 0x02, 0x00, 0x0b,
};

static const uint8_t FAKE_CWASM_HEADER[] = { 0x00, 'a', 'o', 't', 0x0b, 0x00, 0x00, 0x00 };

typedef struct {
  int32_t multiplier;
  bool finalized;
  bool should_trap;
} HostEnv;

static wasm_trap_t* host_mul_cb(
  void* env_ptr, const wasm_val_vec_t* args, wasm_val_vec_t* results
) {
  HostEnv* env = (HostEnv*)env_ptr;
  if (env->should_trap) {
    wasm_message_t msg;
    wasm_name_new_from_string_nt(&msg, "host-callback-trap");
    wasm_trap_t* trap = wasm_trap_new(NULL, &msg);
    wasm_byte_vec_delete(&msg);
    return trap;
  }
  results->data[0].kind = WASM_I32;
  results->data[0].of.i32 = args->data[0].of.i32 * env->multiplier;
  return NULL;
}

static void host_env_finalizer(void* env_ptr) {
  HostEnv* env = (HostEnv*)env_ptr;
  env->finalized = true;
}

static int g_foreign_finalized = 0;
static void foreign_finalizer(void* ptr) {
  int* counter = (int*)ptr;
  (*counter)++;
}

static int g_extref_tag = 0x55aa;
static wasm_trap_t* host_echo_externref(
  const wasm_val_vec_t* args, wasm_val_vec_t* results
) {
  wasm_ref_t* r = args->data[0].of.ref;
  if (!r || wasm_ref_get_host_info(r) != &g_extref_tag) {
    wasm_message_t msg;
    wasm_name_new_from_string_nt(&msg, "externref host_info mismatch");
    wasm_trap_t* t = wasm_trap_new(NULL, &msg);
    wasm_byte_vec_delete(&msg);
    return t;
  }
  results->data[0].kind = WASM_EXTERNREF;
  results->data[0].of.ref = wasm_ref_copy(r);
  return NULL;
}

static int test_arith_and_module_ops(wasm_store_t* store) {
  wasm_byte_vec_t bin;
  wasm_byte_vec_new(&bin, sizeof(ARITH_WASM), (const byte_t*)ARITH_WASM);
  CHECK(wasm_module_validate(store, &bin));

  const byte_t garbage[4] = {0x01, 0x02, 0x03, 0x04};
  wasm_byte_vec_t bad;
  wasm_byte_vec_new(&bad, sizeof(garbage), garbage);
  CHECK(!wasm_module_validate(store, &bad));
  wasm_byte_vec_delete(&bad);

  /* Standard wasm_module_validate / wasm_module_new MUST reject .cwasm (\0aot). */
  wasm_byte_vec_t fake_cwasm;
  wasm_byte_vec_new(&fake_cwasm, sizeof(FAKE_CWASM_HEADER), (const byte_t*)FAKE_CWASM_HEADER);
  CHECK(!wasm_module_validate(store, &fake_cwasm));
  CHECK(wasm_module_new(store, &fake_cwasm) == NULL);
  wasm_byte_vec_delete(&fake_cwasm);

  wasm_module_t* mod = wasm_module_new(store, &bin);
  wasm_byte_vec_delete(&bin);
  CHECK(mod != NULL);

  wamr_backend_t backend = wamr_module_backend(mod);
  CHECK(backend == WAMR_BACKEND_INTERP || backend == WAMR_BACKEND_JIT || backend == WAMR_BACKEND_AOT);

  /* Serialize + deserialize */
  wasm_byte_vec_t serialized;
  wasm_module_serialize(mod, &serialized);
  CHECK(serialized.size >= 8);
  /* If JIT produced a precompiled .cwasm (\0aot), verify wasm_module_new/validate
   * reject it while trusted wamr_module_new_precompiled loads and executes it. */
  if (serialized.data[0] == 0x00 && serialized.data[1] == 'a' &&
      serialized.data[2] == 'o' && serialized.data[3] == 't') {
    CHECK(!wasm_module_validate(store, &serialized));
    CHECK(wasm_module_new(store, &serialized) == NULL);

    wasm_config_t* icfg = wasm_config_new();
    wamr_config_set_backend(icfg, WAMR_BACKEND_INTERP);
    wasm_engine_t* ieng = wasm_engine_new_with_config(icfg);
    wasm_store_t* istore = wasm_store_new(ieng);
    CHECK(wasm_module_deserialize(istore, &serialized) == NULL);
    CHECK(wamr_module_new_precompiled(istore, &serialized) == NULL);
    wasm_store_delete(istore);
    wasm_engine_delete(ieng);

    wasm_module_t* pre = wamr_module_new_precompiled(store, &serialized);
    CHECK(pre != NULL);
    CHECK(wamr_module_backend(pre) == WAMR_BACKEND_AOT);
    wasm_extern_vec_t empty_imp = WASM_EMPTY_VEC;
    wasm_trap_t* p_trap = NULL;
    wasm_instance_t* p_inst = wasm_instance_new(store, pre, &empty_imp, &p_trap);
    CHECK(p_inst != NULL && p_trap == NULL);
    wasm_extern_vec_t p_exps;
    wasm_instance_exports(p_inst, &p_exps);
    wasm_val_t pa[2] = {WASM_I32_VAL(10), WASM_I32_VAL(32)};
    wasm_val_t pr[1] = {WASM_INIT_VAL};
    wasm_val_vec_t pav = WASM_ARRAY_VEC(pa), prv = WASM_ARRAY_VEC(pr);
    CHECK(wasm_func_call(wasm_extern_as_func(p_exps.data[0]), &pav, &prv) == NULL && pr[0].of.i32 == 42);
    wasm_extern_vec_delete(&p_exps);
    wasm_instance_delete(p_inst);
    wasm_module_delete(pre);
  }
  wasm_module_t* mod2 = wasm_module_deserialize(store, &serialized);
  wasm_byte_vec_delete(&serialized);
  CHECK(mod2 != NULL);

  /* Share + obtain */
  wasm_shared_module_t* shared = wasm_module_share(mod2);
  CHECK(shared != NULL);
  wasm_module_t* mod3 = wasm_module_obtain(store, shared);
  CHECK(mod3 != NULL);
  CHECK(wasm_module_same(mod2, mod3));
  wasm_shared_module_delete(shared);

  /* Export type introspection */
  wasm_exporttype_vec_t exp_types;
  wasm_module_exports(mod3, &exp_types);
  CHECK(exp_types.size == 5);
  wasm_exporttype_vec_delete(&exp_types);

  wasm_extern_vec_t imports = WASM_EMPTY_VEC;
  wasm_trap_t* trap = NULL;
  wasm_instance_t* inst = wasm_instance_new(store, mod3, &imports, &trap);
  CHECK(inst != NULL && trap == NULL);

  wasm_extern_vec_t exports;
  wasm_instance_exports(inst, &exports);
  CHECK(exports.size == 5);

  /* i32 add */
  {
    const wasm_func_t* f = wasm_extern_as_func(exports.data[0]);
    CHECK(f != NULL);
    wasm_val_t args_arr[2] = {WASM_I32_VAL(17), WASM_I32_VAL(25)};
    wasm_val_t res_arr[1] = {WASM_INIT_VAL};
    wasm_val_vec_t args = WASM_ARRAY_VEC(args_arr);
    wasm_val_vec_t res = WASM_ARRAY_VEC(res_arr);
    CHECK(wasm_func_call(f, &args, &res) == NULL);
    CHECK(res_arr[0].kind == WASM_I32 && res_arr[0].of.i32 == 42);
  }
  /* i64 add */
  {
    const wasm_func_t* f = wasm_extern_as_func(exports.data[1]);
    CHECK(f != NULL);
    wasm_val_t args_arr[2] = {WASM_I64_VAL(10000000000LL), WASM_I64_VAL(23456789012LL)};
    wasm_val_t res_arr[1] = {WASM_INIT_VAL};
    wasm_val_vec_t args = WASM_ARRAY_VEC(args_arr);
    wasm_val_vec_t res = WASM_ARRAY_VEC(res_arr);
    CHECK(wasm_func_call(f, &args, &res) == NULL);
    CHECK(res_arr[0].kind == WASM_I64 && res_arr[0].of.i64 == 33456789012LL);
  }
  /* f32 add */
  {
    const wasm_func_t* f = wasm_extern_as_func(exports.data[2]);
    CHECK(f != NULL);
    wasm_val_t args_arr[2] = {WASM_F32_VAL(1.5f), WASM_F32_VAL(2.25f)};
    wasm_val_t res_arr[1] = {WASM_INIT_VAL};
    wasm_val_vec_t args = WASM_ARRAY_VEC(args_arr);
    wasm_val_vec_t res = WASM_ARRAY_VEC(res_arr);
    CHECK(wasm_func_call(f, &args, &res) == NULL);
    CHECK(res_arr[0].kind == WASM_F32 && fabsf(res_arr[0].of.f32 - 3.75f) < 1e-6f);
  }
  /* f64 add */
  {
    const wasm_func_t* f = wasm_extern_as_func(exports.data[3]);
    CHECK(f != NULL);
    wasm_val_t args_arr[2] = {WASM_F64_VAL(10.5), WASM_F64_VAL(0.75)};
    wasm_val_t res_arr[1] = {WASM_INIT_VAL};
    wasm_val_vec_t args = WASM_ARRAY_VEC(args_arr);
    wasm_val_vec_t res = WASM_ARRAY_VEC(res_arr);
    CHECK(wasm_func_call(f, &args, &res) == NULL);
    CHECK(res_arr[0].kind == WASM_F64 && fabs(res_arr[0].of.f64 - 11.25) < 1e-12);
  }
  /* multi-value swap */
  {
    const wasm_func_t* f = wasm_extern_as_func(exports.data[4]);
    CHECK(f != NULL);
    CHECK(wasm_func_param_arity(f) == 2 && wasm_func_result_arity(f) == 2);
    wasm_val_t args_arr[2] = {WASM_I32_VAL(99), WASM_I64_VAL(123456789LL)};
    wasm_val_t res_arr[2] = {WASM_INIT_VAL, WASM_INIT_VAL};
    wasm_val_vec_t args = WASM_ARRAY_VEC(args_arr);
    wasm_val_vec_t res = WASM_ARRAY_VEC(res_arr);
    CHECK(wasm_func_call(f, &args, &res) == NULL);
    CHECK(res_arr[0].kind == WASM_I64 && res_arr[0].of.i64 == 123456789LL);
    CHECK(res_arr[1].kind == WASM_I32 && res_arr[1].of.i32 == 99);
  }

  wasm_extern_vec_delete(&exports);
  wasm_instance_delete(inst);
  wasm_module_delete(mod3);
  wasm_module_delete(mod2);
  wasm_module_delete(mod);
  return 0;
}

static int test_host_callback_and_traps(wasm_engine_t* engine, wasm_store_t* store) {
  /* Use a scoped store so `HostEnv` finalizer runs deterministically on
   * `wasm_store_delete` (standard wasm-c-api store-scoped lifetime). */
  HostEnv env = {.multiplier = 11, .finalized = false, .should_trap = false};
  wasm_store_t* cb_store = wasm_store_new(engine);
  CHECK(cb_store != NULL);

  wasm_byte_vec_t bin;
  wasm_byte_vec_new(&bin, sizeof(HOST_CB_WASM), (const byte_t*)HOST_CB_WASM);
  wasm_module_t* mod = wasm_module_new(cb_store, &bin);
  wasm_byte_vec_delete(&bin);
  CHECK(mod != NULL);

  wasm_importtype_vec_t imp_types;
  wasm_module_imports(mod, &imp_types);
  CHECK(imp_types.size == 1);
  CHECK(wasm_importtype_module(imp_types.data[0])->size == 3);
  CHECK(memcmp(wasm_importtype_module(imp_types.data[0])->data, "env", 3) == 0);
  wasm_importtype_vec_delete(&imp_types);

  wasm_functype_t* ft = wasm_functype_new_1_1(wasm_valtype_new_i32(), wasm_valtype_new_i32());
  wasm_func_t* host_fn = wasm_func_new_with_env(cb_store, ft, host_mul_cb, &env, host_env_finalizer);
  wasm_functype_delete(ft);
  CHECK(host_fn != NULL);

  wasm_extern_t* imp_arr[1] = {wasm_func_as_extern(host_fn)};
  wasm_extern_vec_t imports = WASM_ARRAY_VEC(imp_arr);
  wasm_trap_t* trap = NULL;
  wasm_instance_t* inst = wasm_instance_new(cb_store, mod, &imports, &trap);
  CHECK(inst != NULL && trap == NULL);

  wasm_extern_vec_t exports;
  wasm_instance_exports(inst, &exports);
  CHECK(exports.size == 1);
  const wasm_func_t* call_cb = wasm_extern_as_func(exports.data[0]);
  CHECK(call_cb != NULL);

  wasm_val_t args_arr[1] = {WASM_I32_VAL(6)};
  wasm_val_t res_arr[1] = {WASM_INIT_VAL};
  wasm_val_vec_t args = WASM_ARRAY_VEC(args_arr);
  wasm_val_vec_t res = WASM_ARRAY_VEC(res_arr);
  CHECK(wasm_func_call(call_cb, &args, &res) == NULL);
  CHECK(res_arr[0].of.i32 == 66);

  /* Host trap propagation */
  env.should_trap = true;
  wasm_trap_t* host_trap = wasm_func_call(call_cb, &args, &res);
  CHECK(host_trap != NULL);
  wasm_message_t msg;
  wasm_trap_message(host_trap, &msg);
  CHECK(msg.size > 0 && strcmp(msg.data, "host-callback-trap") == 0);
  wasm_byte_vec_delete(&msg);
  wasm_trap_delete(host_trap);

  wasm_extern_vec_delete(&exports);
  wasm_instance_delete(inst);
  wasm_func_delete(host_fn);
  wasm_module_delete(mod);
  wasm_store_delete(cb_store);
  CHECK(env.finalized);

  /* Guest unreachable trap */
  {
    wasm_byte_vec_t tbin;
    wasm_byte_vec_new(&tbin, sizeof(TRAP_WASM), (const byte_t*)TRAP_WASM);
    wasm_module_t* tmod = wasm_module_new(store, &tbin);
    wasm_byte_vec_delete(&tbin);
    CHECK(tmod != NULL);

    wasm_extern_vec_t empty = WASM_EMPTY_VEC;
    wasm_trap_t* itrap = NULL;
    wasm_instance_t* tinst = wasm_instance_new(store, tmod, &empty, &itrap);
    CHECK(tinst != NULL && itrap == NULL);

    wasm_extern_vec_t texps;
    wasm_instance_exports(tinst, &texps);
    const wasm_func_t* boom = wasm_extern_as_func(texps.data[0]);
    wasm_val_vec_t empty_vals = WASM_EMPTY_VEC;
    wasm_trap_t* btrap = wasm_func_call(boom, &empty_vals, &empty_vals);
    CHECK(btrap != NULL);
    wasm_frame_t* origin = wasm_trap_origin(btrap);
    CHECK(origin != NULL);
    CHECK(wasm_frame_func_index(origin) == 0);
    wasm_frame_delete(origin);
    wasm_frame_vec_t trace;
    wasm_trap_trace(btrap, &trace);
    CHECK(trace.size >= 1);
    wasm_frame_vec_delete(&trace);
    wasm_trap_delete(btrap);

    wasm_extern_vec_delete(&texps);
    wasm_instance_delete(tinst);
    wasm_module_delete(tmod);
  }

  /* (start) function trap reporting via wasm_instance_new */
  {
    wasm_byte_vec_t sbin;
    wasm_byte_vec_new(&sbin, sizeof(START_TRAP_WASM), (const byte_t*)START_TRAP_WASM);
    wasm_module_t* smod = wasm_module_new(store, &sbin);
    wasm_byte_vec_delete(&sbin);
    CHECK(smod != NULL);

    wasm_extern_vec_t empty = WASM_EMPTY_VEC;
    wasm_trap_t* strap = NULL;
    wasm_instance_t* sinst = wasm_instance_new(store, smod, &empty, &strap);
    CHECK(sinst == NULL && strap != NULL);
    wasm_trap_delete(strap);
    wasm_module_delete(smod);
  }

  return 0;
}

static int test_memory_global_table_foreign(wasm_store_t* store) {
  wasm_limits_t mlim = {1, 4};
  wasm_memorytype_t* mt = wasm_memorytype_new(&mlim);
  wasm_memory_t* mem = wasm_memory_new(store, mt);
  wasm_memorytype_delete(mt);
  CHECK(mem != NULL);
  CHECK(wasm_memory_size(mem) == 1);
  CHECK(wasm_memory_data_size(mem) == MEMORY_PAGE_SIZE);
  CHECK(wasm_memory_grow(mem, 1));
  CHECK(wasm_memory_size(mem) == 2);

  wasm_globaltype_t* gt = wasm_globaltype_new(wasm_valtype_new_i32(), WASM_VAR);
  wasm_val_t ginit = WASM_I32_VAL(100);
  wasm_global_t* glb = wasm_global_new(store, gt, &ginit);
  wasm_globaltype_delete(gt);
  CHECK(glb != NULL);

  wasm_byte_vec_t bin;
  wasm_byte_vec_new(&bin, sizeof(MEM_GLOBAL_WASM), (const byte_t*)MEM_GLOBAL_WASM);
  wasm_module_t* mod = wasm_module_new(store, &bin);
  wasm_byte_vec_delete(&bin);
  CHECK(mod != NULL);

  wasm_extern_t* imp_arr[2] = {wasm_memory_as_extern(mem), wasm_global_as_extern(glb)};
  wasm_extern_vec_t imports = WASM_ARRAY_VEC(imp_arr);
  wasm_trap_t* trap = NULL;
  wasm_instance_t* inst = wasm_instance_new(store, mod, &imports, &trap);
  CHECK(inst != NULL && trap == NULL);

  wasm_extern_vec_t exports;
  wasm_instance_exports(inst, &exports);
  CHECK(exports.size == 3);
  const wasm_func_t* touch = wasm_extern_as_func(exports.data[0]);
  wasm_memory_t* exp_mem = wasm_extern_as_memory(exports.data[1]);
  wasm_global_t* exp_glb = wasm_extern_as_global(exports.data[2]);
  CHECK(wasm_memory_same(mem, exp_mem));
  CHECK(wasm_global_same(glb, exp_glb));

  wasm_val_t args_arr[1] = {WASM_I32_VAL(23)};
  wasm_val_t res_arr[1] = {WASM_INIT_VAL};
  wasm_val_vec_t args = WASM_ARRAY_VEC(args_arr);
  wasm_val_vec_t res = WASM_ARRAY_VEC(res_arr);
  CHECK(wasm_func_call(touch, &args, &res) == NULL);
  CHECK(res_arr[0].of.i32 == 123);

  /* Verify memory bytes written by guest and global updated */
  const byte_t* mem_bytes = wasm_memory_data(mem);
  int32_t stored = 0;
  memcpy(&stored, mem_bytes, sizeof(stored));
  CHECK(stored == 23);

  wasm_val_t cur = WASM_INIT_VAL;
  wasm_global_get(glb, &cur);
  CHECK(cur.of.i32 == 123);
  wasm_val_t updated = WASM_I32_VAL(500);
  wasm_global_set(glb, &updated);
  wasm_global_get(exp_glb, &cur);
  CHECK(cur.of.i32 == 500);

  /* Table + Foreign externref + host_info finalizer */
  g_foreign_finalized = 0;
  wasm_foreign_t* fobj = wasm_foreign_new(store);
  CHECK(fobj != NULL);
  wasm_foreign_set_host_info_with_finalizer(fobj, &g_foreign_finalized, foreign_finalizer);
  CHECK(wasm_foreign_get_host_info(fobj) == &g_foreign_finalized);

  wasm_limits_t tlim = {2, 8};
  wasm_tabletype_t* tt = wasm_tabletype_new(wasm_valtype_new_externref(), &tlim);
  wasm_table_t* tbl = wasm_table_new(store, tt, NULL);
  wasm_tabletype_delete(tt);
  CHECK(tbl != NULL && wasm_table_size(tbl) == 2);
  CHECK(wasm_table_set(tbl, 1, wasm_foreign_as_ref(fobj)));
  wasm_ref_t* got = wasm_table_get(tbl, 1);
  CHECK(got != NULL && wasm_ref_same(got, wasm_foreign_as_ref(fobj)));
  wasm_ref_delete(got);
  CHECK(wasm_table_grow(tbl, 2, NULL));
  CHECK(wasm_table_size(tbl) == 4);

  wasm_table_delete(tbl);
  wasm_foreign_delete(fobj);

  wasm_extern_vec_delete(&exports);
  wasm_instance_delete(inst);
  wasm_module_delete(mod);
  wasm_global_delete(glb);
  wasm_memory_delete(mem);
  return 0;
}

static int test_wasi_preview1(wasm_store_t* store) {
  const char* out_path = ".c_api_smoke_wasi_stdout.txt";
  remove(out_path);

  wasi_config_t* wcfg = wasi_config_new();
  CHECK(wcfg != NULL);
  const char* argv[] = {"smoke", "arg1"};
  CHECK(wasi_config_set_argv(wcfg, 2, argv));
  const char* env_names[] = {"WAMR_TEST"};
  const char* env_vals[] = {"ok"};
  CHECK(wasi_config_set_env(wcfg, 1, env_names, env_vals));
  CHECK(wasi_config_set_stdout_file(wcfg, out_path));
  wasm_byte_vec_t stdin_data;
  wasm_name_new_from_string(&stdin_data, "input-bytes");
  wasi_config_set_stdin_bytes(wcfg, &stdin_data);

  wasm_trap_t* wtrap = NULL;
  wasi_instance_t* wasi = wasi_instance_new(store, "wasi_snapshot_preview1", wcfg, &wtrap);
  CHECK(wasi != NULL && wtrap == NULL);

  wasm_byte_vec_t bin;
  wasm_byte_vec_new(&bin, sizeof(WASI_HELLO_EXIT_WASM), (const byte_t*)WASI_HELLO_EXIT_WASM);
  wasm_module_t* mod = wasm_module_new(store, &bin);
  wasm_byte_vec_delete(&bin);
  CHECK(mod != NULL);

  wasm_importtype_vec_t imp_types;
  wasm_module_imports(mod, &imp_types);
  CHECK(imp_types.size == 2);

  wasm_extern_vec_t imports;
  wasm_extern_vec_new_uninitialized(&imports, imp_types.size);
  for (size_t i = 0; i < imp_types.size; i++) {
    imports.data[i] = wasi_instance_bind_import(wasi, imp_types.data[i]);
    CHECK(imports.data[i] != NULL);
  }
  wasm_importtype_vec_delete(&imp_types);

  wasm_trap_t* itrap = NULL;
  wasm_instance_t* inst = wasm_instance_new(store, mod, &imports, &itrap);
  wasm_extern_vec_delete(&imports);
  CHECK(inst != NULL && itrap == NULL);

  wasm_extern_vec_t exports;
  wasm_instance_exports(inst, &exports);
  CHECK(exports.size == 2);
  const wasm_func_t* start_fn = wasm_extern_as_func(exports.data[1]);
  CHECK(start_fn != NULL);

  wasm_val_vec_t empty_vals = WASM_EMPTY_VEC;
  wasm_trap_t* exit_trap = wasm_func_call(start_fn, &empty_vals, &empty_vals);
  CHECK(exit_trap != NULL);
  wasm_trap_delete(exit_trap);

  uint32_t exit_code = 0;
  CHECK(wasi_instance_exit_code(wasi, &exit_code));
  CHECK(exit_code == 42);
  uint32_t store_exit = 0;
  CHECK(wamr_store_wasi_exit_code(store, &store_exit));
  CHECK(store_exit == 42);

  /* Close WASI descriptors before reading output file. */
  wasm_extern_vec_delete(&exports);
  wasm_instance_delete(inst);
  wasm_module_delete(mod);
  wasi_instance_delete(wasi);

  FILE* f = fopen(out_path, "rb");
  CHECK(f != NULL);
  char buf[64] = {0};
  size_t n = fread(buf, 1, sizeof(buf) - 1, f);
  fclose(f);
  remove(out_path);
  CHECK(n == 12 && memcmp(buf, "hello wasi!\n", 12) == 0);
  return 0;
}

static int test_wamr_ext_controls(void) {
  /* Explicit interpreter backend + fuel limit trapping an infinite loop. */
  wasm_config_t* cfg = wasm_config_new();
  CHECK(cfg != NULL);
  wamr_config_set_backend(cfg, WAMR_BACKEND_INTERP);
  wamr_config_set_fuel(cfg, 64);
  wasm_engine_t* eng = wasm_engine_new_with_config(cfg);
  CHECK(eng != NULL);
  wasm_store_t* store = wasm_store_new(eng);
  CHECK(store != NULL);

  wasm_byte_vec_t bin;
  wasm_byte_vec_new(&bin, sizeof(SPIN_WASM), (const byte_t*)SPIN_WASM);
  wasm_module_t* mod = wasm_module_new(store, &bin);
  wasm_byte_vec_delete(&bin);
  CHECK(mod != NULL);
  CHECK(wamr_module_backend(mod) == WAMR_BACKEND_INTERP);

  wasm_extern_vec_t empty = WASM_EMPTY_VEC;
  wasm_trap_t* trap = NULL;
  wasm_instance_t* inst = wasm_instance_new(store, mod, &empty, &trap);
  CHECK(inst != NULL && trap == NULL);

  wasm_extern_vec_t exps;
  wasm_instance_exports(inst, &exps);
  wasm_val_vec_t ev = WASM_EMPTY_VEC;
  wasm_trap_t* fuel_trap = wasm_func_call(wasm_extern_as_func(exps.data[0]), &ev, &ev);
  CHECK(fuel_trap != NULL);
  wasm_trap_delete(fuel_trap);
  wasm_extern_vec_delete(&exps);
  wasm_instance_delete(inst);
  wasm_module_delete(mod);

  /* Store-level WASI auto-binding via wamr_store_set_wasi + NULL imports. */
  wasi_config_t* scfg = wasi_config_new();
  CHECK(scfg != NULL);
  wamr_store_set_wasi(store, scfg);
  wasm_byte_vec_t wbin;
  wasm_byte_vec_new(&wbin, sizeof(WASI_HELLO_EXIT_WASM), (const byte_t*)WASI_HELLO_EXIT_WASM);
  wasm_module_t* wmod = wasm_module_new(store, &wbin);
  wasm_byte_vec_delete(&wbin);
  CHECK(wmod != NULL);
  wasm_trap_t* wtrap = NULL;
  wasm_instance_t* winst = wasm_instance_new(store, wmod, NULL, &wtrap);
  CHECK(winst != NULL && wtrap == NULL);
  wasm_instance_delete(winst);
  wasm_module_delete(wmod);
  wamr_store_set_wasi(store, NULL);

  /* Non-zero fuel MUST fail closed on AOT/JIT backends. */
  wasm_config_t* aot_fuel_cfg = wasm_config_new();
  wamr_config_set_backend(aot_fuel_cfg, WAMR_BACKEND_AOT);
  wamr_config_set_fuel(aot_fuel_cfg, 100);
  CHECK(wasm_engine_new_with_config(aot_fuel_cfg) == NULL);

  wasm_config_t* jit_fuel_cfg = wasm_config_new();
  wamr_config_set_backend(jit_fuel_cfg, WAMR_BACKEND_JIT);
  wamr_config_set_fuel(jit_fuel_cfg, 100);
  CHECK(wasm_engine_new_with_config(jit_fuel_cfg) == NULL);

  wasm_store_delete(store);
  wasm_engine_delete(eng);
  return 0;
}

static int test_externref_and_host_grow(wasm_store_t* store) {
  /* 1. externref with host_info roundtrip across guest -> host callback -> guest */
  {
    wasm_byte_vec_t bin;
    wasm_byte_vec_new(&bin, sizeof(EXTERNREF_ECHO_WASM), (const byte_t*)EXTERNREF_ECHO_WASM);
    wasm_module_t* mod = wasm_module_new(store, &bin);
    wasm_byte_vec_delete(&bin);
    CHECK(mod != NULL);

    wasm_functype_t* ft = wasm_functype_new_1_1(wasm_valtype_new_externref(), wasm_valtype_new_externref());
    wasm_func_t* echo_fn = wasm_func_new(store, ft, host_echo_externref);
    wasm_functype_delete(ft);
    CHECK(echo_fn != NULL);

    wasm_extern_t* imp_arr[1] = {wasm_func_as_extern(echo_fn)};
    wasm_extern_vec_t imps = WASM_ARRAY_VEC(imp_arr);
    wasm_trap_t* trap = NULL;
    wasm_instance_t* inst = wasm_instance_new(store, mod, &imps, &trap);
    CHECK(inst != NULL && trap == NULL);

    wasm_extern_vec_t exps;
    wasm_instance_exports(inst, &exps);
    const wasm_func_t* pass_fn = wasm_extern_as_func(exps.data[0]);

    wasm_foreign_t* fobj = wasm_foreign_new(store);
    wasm_foreign_set_host_info(fobj, &g_extref_tag);
    wasm_val_t args_arr[1] = {WASM_REF_VAL(wasm_foreign_as_ref(fobj))};
    wasm_val_t res_arr[1] = {WASM_INIT_VAL};
    wasm_val_vec_t args = WASM_ARRAY_VEC(args_arr), res = WASM_ARRAY_VEC(res_arr);
    CHECK(wasm_func_call(pass_fn, &args, &res) == NULL);
    CHECK(res_arr[0].of.ref != NULL);
    CHECK(wasm_ref_same(res_arr[0].of.ref, wasm_foreign_as_ref(fobj)));
    CHECK(wasm_ref_get_host_info(res_arr[0].of.ref) == &g_extref_tag);
    wasm_val_delete(&res_arr[0]);
    wasm_foreign_delete(fobj);
    wasm_extern_vec_delete(&exps);
    wasm_instance_delete(inst);
    wasm_func_delete(echo_fn);
    wasm_module_delete(mod);
  }

  /* 2. Host wasm_table_grow + wasm_memory_grow on active instance */
  {
    wasm_byte_vec_t bin;
    wasm_byte_vec_new(&bin, sizeof(GROW_TABLE_MEM_WASM), (const byte_t*)GROW_TABLE_MEM_WASM);
    wasm_module_t* mod = wasm_module_new(store, &bin);
    wasm_byte_vec_delete(&bin);
    CHECK(mod != NULL);

    wasm_extern_vec_t empty = WASM_EMPTY_VEC;
    wasm_trap_t* trap = NULL;
    wasm_instance_t* inst = wasm_instance_new(store, mod, &empty, &trap);
    CHECK(inst != NULL && trap == NULL);

    wasm_extern_vec_t exps;
    wasm_instance_exports(inst, &exps);
    wasm_table_t* tbl = wasm_extern_as_table(exps.data[0]);
    wasm_memory_t* mem = wasm_extern_as_memory(exps.data[1]);
    wasm_func_t* dbl = wasm_extern_as_func(exps.data[2]);
    const wasm_func_t* call_ind = wasm_extern_as_func(exps.data[3]);
    const wasm_func_t* load32 = wasm_extern_as_func(exps.data[4]);

    CHECK(wasm_table_grow(tbl, 2, NULL));
    CHECK(wasm_table_size(tbl) == 3);
    CHECK(wasm_table_set(tbl, 2, wasm_func_as_ref(dbl)));

    wasm_val_t ca[2] = {WASM_I32_VAL(2), WASM_I32_VAL(21)};
    wasm_val_t cr[1] = {WASM_INIT_VAL};
    wasm_val_vec_t cav = WASM_ARRAY_VEC(ca), crv = WASM_ARRAY_VEC(cr);
    CHECK(wasm_func_call(call_ind, &cav, &crv) == NULL && cr[0].of.i32 == 42);

    CHECK(wasm_memory_grow(mem, 1));
    CHECK(wasm_memory_size(mem) == 2);
    int32_t expected = 0x13572468;
    memcpy(wasm_memory_data(mem) + MEMORY_PAGE_SIZE, &expected, sizeof(expected));
    wasm_val_t la[1] = {WASM_I32_VAL((int32_t)MEMORY_PAGE_SIZE)};
    wasm_val_t lr[1] = {WASM_INIT_VAL};
    wasm_val_vec_t lav = WASM_ARRAY_VEC(la), lrv = WASM_ARRAY_VEC(lr);
    CHECK(wasm_func_call(load32, &lav, &lrv) == NULL && lr[0].of.i32 == expected);

    wasm_extern_vec_delete(&exps);
    wasm_instance_delete(inst);
    wasm_module_delete(mod);
  }
  return 0;
}

int main(void) {
  wasm_assertions();

  wasm_config_t* cfg = wasm_config_new();
  CHECK(cfg != NULL);
  wamr_config_set_backend(cfg, WAMR_BACKEND_AUTO);
  wamr_config_set_max_memory_pages(cfg, 64);
  wamr_config_set_max_table_elements(cfg, 1024);

  wasm_engine_t* engine = wasm_engine_new_with_config(cfg);
  CHECK(engine != NULL);
  wasm_store_t* store = wasm_store_new(engine);
  CHECK(store != NULL);

  if (test_arith_and_module_ops(store) != 0) return 1;
  if (test_host_callback_and_traps(engine, store) != 0) return 1;
  if (test_memory_global_table_foreign(store) != 0) return 1;
  if (test_wasi_preview1(store) != 0) return 1;
  if (test_wamr_ext_controls() != 0) return 1;
  if (test_externref_and_host_grow(store) != 0) return 1;

  wasm_store_delete(store);
  CHECK(g_foreign_finalized == 1);
  wasm_engine_delete(engine);

  printf("wasm-c-api C11 FFI smoke test passed!\n");
  return 0;
}
