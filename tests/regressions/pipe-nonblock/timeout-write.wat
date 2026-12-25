(module
  (import "wasi_snapshot_preview1" "fd_write"
    (func $write (param i32 i32 i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "proc_exit"
    (func $exit (param i32)))
  (memory (export "memory") 20)
  (func (export "_start")
    (local $errno i32)
    (i32.store (i32.const 0) (i32.const 65536))
    (i32.store (i32.const 4) (i32.const 1048576))
    (local.set $errno
      (call $write
        (i32.const 1)
        (i32.const 0)
        (i32.const 1)
        (i32.const 8)))
    (if (i32.eq (local.get $errno) (i32.const -1))
      (then (call $exit (i32.const 77))))
    (if (local.get $errno)
      (then (call $exit (i32.const 78))))
    (call $exit (i32.const 79))))
