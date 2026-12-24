/*
 * WAMR Extensions to the WebAssembly C API (wasm.h + wasi.h)
 *
 * Exposes WAMR-specific backend selection (interpreter / AOT / JIT),
 * precompiled `.cwasm` AOT loading, sandbox limits, and ergonomic WASI
 * store/instance wiring.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

#ifndef WAMR_EXT_H
#define WAMR_EXT_H

#include "wasm.h"
#include "wasi.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define own

/* Execution backend selector for `wamr_config_set_backend` and
 * `wamr_module_backend`. */
typedef uint32_t wamr_backend_t;
enum wamr_backend_enum {
  WAMR_BACKEND_AUTO = 0,
  WAMR_BACKEND_INTERP = 1,
  WAMR_BACKEND_AOT = 2,
  WAMR_BACKEND_JIT = 3,
};

/* Select execution backend on a `wasm_config_t` before creating an engine.
 * - WAMR_BACKEND_AUTO: compiles `.wasm` with JIT when built with `-Djit=true`
 *   (and fuel == 0), otherwise loads via interpreter; precompiled `.cwasm` is
 *   accepted via `wamr_module_new_precompiled` and `wasm_module_deserialize`.
 * - WAMR_BACKEND_INTERP: force bytecode interpreter for `.wasm` modules.
 * - WAMR_BACKEND_AOT: require trusted precompiled `.cwasm` modules (via
 *   `wamr_module_new_precompiled` or `wasm_module_deserialize`).
 * - WAMR_BACKEND_JIT: force in-process JIT compilation for `.wasm` modules
 *   (requires `-Djit=true` and fuel == 0). */
WASM_API_EXTERN void wamr_config_set_backend(
  wasm_config_t* config, wamr_backend_t backend);

/* Configure sandbox limits on `wasm_config_t` (0 means unlimited).
 * Non-zero fuel requires the interpreter backend; AOT/JIT fail closed when
 * fuel > 0 rather than silently ignoring the limit. */
WASM_API_EXTERN void wamr_config_set_fuel(
  wasm_config_t* config, uint64_t fuel);
WASM_API_EXTERN void wamr_config_set_max_memory_pages(
  wasm_config_t* config, uint32_t max_pages);
WASM_API_EXTERN void wamr_config_set_max_table_elements(
  wasm_config_t* config, uint32_t max_elements);

/* Explicitly load a trusted precompiled `.cwasm` AOT artifact (`\0aot` magic).
 * SECURITY: `.cwasm` binaries contain native machine code and MUST come from a
 * trusted build pipeline (`wasm_module_deserialize` has the same trust
 * boundary). Standard `wasm_module_new` and `wasm_module_validate` accept only
 * `.wasm` bytecode (`\0asm`) and reject `.cwasm` blobs. Returns NULL when
 * `WAMR_BACKEND_INTERP` is forced or fuel metering (`fuel > 0`) is enabled. */
WASM_API_EXTERN own wasm_module_t* wamr_module_new_precompiled(
  wasm_store_t* store, const wasm_byte_vec_t* binary);

/* Query the concrete backend backing a loaded `wasm_module_t`. */
WASM_API_EXTERN wamr_backend_t wamr_module_backend(const wasm_module_t* module);

/* Attach a WASI Preview 1 configuration to a store (takes ownership of
 * `config`; pass NULL to clear). Subsequent `wasm_instance_new` calls on this
 * store automatically bind `wasi_snapshot_preview1` / `wasi_unstable` imports
 * that are left NULL in the imports vector, or all of them if the vector is NULL
 * or empty. */
WASM_API_EXTERN void wamr_store_set_wasi(
  wasm_store_t* store, own wasi_config_t* config);

/* Read the WASI `proc_exit` exit status recorded by the most recent call on
 * `store`. Returns true and writes `*out` when the guest called `proc_exit`. */
WASM_API_EXTERN bool wamr_store_wasi_exit_code(
  const wasm_store_t* store, uint32_t* out);

/* Instantiate a module with WASI Preview 1 configured from `config` (takes
 * ownership of `config`) and optional `extra_imports` (NULL, empty, or one entry
 * for each import of the module; non-NULL entries override WASI or satisfy
 * non-WASI imports in module import order). */
WASM_API_EXTERN own wasm_instance_t* wamr_instance_new_wasi(
  wasm_store_t* store, const wasm_module_t* module, own wasi_config_t* config,
  const wasm_extern_vec_t* extra_imports, own wasm_trap_t** trap);

#undef own

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // #ifndef WAMR_EXT_H
