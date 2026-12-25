/*
 * WASI C API
 *
 * Standard WASI Preview 1 host-configuration and instance binding header
 * compatible with wasm-c-api (wasm.h).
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

#ifndef WASI_H
#define WASI_H

#include "wasm.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef WASI_API_EXTERN
#define WASI_API_EXTERN WASM_API_EXTERN
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define own

#define WASI_DECLARE_OWN(name) \
  typedef struct wasi_##name##_t wasi_##name##_t; \
  WASI_API_EXTERN void wasi_##name##_delete(own wasi_##name##_t*);

/* ---------------------------------------------------------------------------
 * WASI Configuration
 * ------------------------------------------------------------------------- */

WASI_DECLARE_OWN(config)

WASI_API_EXTERN own wasi_config_t* wasi_config_new(void);

WASI_API_EXTERN bool wasi_config_set_argv(
  wasi_config_t* config, size_t argc, const char* const argv[]);
WASI_API_EXTERN void wasi_config_inherit_argv(wasi_config_t* config);

WASI_API_EXTERN bool wasi_config_set_env(
  wasi_config_t* config, size_t envc,
  const char* const names[], const char* const values[]);
WASI_API_EXTERN void wasi_config_inherit_env(wasi_config_t* config);

WASI_API_EXTERN bool wasi_config_set_stdin_file(
  wasi_config_t* config, const char* path);
WASI_API_EXTERN void wasi_config_set_stdin_bytes(
  wasi_config_t* config, own wasm_byte_vec_t* binary);
WASI_API_EXTERN void wasi_config_inherit_stdin(wasi_config_t* config);

WASI_API_EXTERN bool wasi_config_set_stdout_file(
  wasi_config_t* config, const char* path);
WASI_API_EXTERN void wasi_config_inherit_stdout(wasi_config_t* config);

WASI_API_EXTERN bool wasi_config_set_stderr_file(
  wasi_config_t* config, const char* path);
WASI_API_EXTERN void wasi_config_inherit_stderr(wasi_config_t* config);

WASI_API_EXTERN bool wasi_config_preopen_dir(
  wasi_config_t* config, const char* host_path, const char* guest_path);

/* ---------------------------------------------------------------------------
 * WASI Instance (import binding helper)
 * ------------------------------------------------------------------------- */

WASI_DECLARE_OWN(instance)

/* Create a WASI Preview 1 host instance from `config` (takes ownership of
 * `config`, even on error). `name` may be NULL or "wasi_snapshot_preview1". */
WASI_API_EXTERN own wasi_instance_t* wasi_instance_new(
  wasm_store_t* store, const char* name, own wasi_config_t* config,
  own wasm_trap_t** trap);

/* Resolve a WASI module import descriptor into a bindable `wasm_extern_t*`
 * suitable for passing to `wasm_instance_new`. Returns NULL if the import
 * is not a supported WASI function or has another type than that function. */
WASI_API_EXTERN own wasm_extern_t* wasi_instance_bind_import(
  const wasi_instance_t* instance, const wasm_importtype_t* import_type);

/* Read the exit status reported via WASI `proc_exit` on this WASI instance.
 * Returns true and writes `*out` when `proc_exit` was invoked; otherwise
 * returns false and leaves `*out` unchanged. */
WASI_API_EXTERN bool wasi_instance_exit_code(
  const wasi_instance_t* instance, uint32_t* out);

#undef own

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // #ifndef WASI_H
