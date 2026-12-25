(module
  (import "wasi_snapshot_preview1" "fd_fdstat_set_flags"
    (func $set-flags (param i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "proc_exit"
    (func $exit (param i32)))
  (memory (export "memory") 1)

  (func $set-all
    i32.const 0
    i32.const 4
    call $set-flags
    drop
    i32.const 1
    i32.const 4
    call $set-flags
    drop
    i32.const 2
    i32.const 4
    call $set-flags
    drop)

  (func (export "_start")
    call $set-all)
  (func (export "trap")
    call $set-all
    unreachable)
  (func (export "exit")
    call $set-all
    i32.const 7
    call $exit))
