;; Every guest thread writes one byte to stdout once it runs. The main thread
;; then waits for the end of stdin and the children wait for the main thread,
;; so `cpu_affinity.zig` can inspect all threads of the process. Without WASI
;; threads every spawn fails and only the main thread writes.
(module
  (import "wasi" "thread-spawn" (func $thread_spawn (param i32) (result i32)))
  (import "wasi_snapshot_preview1" "fd_write"
    (func $fd_write (param i32 i32 i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "fd_read"
    (func $fd_read (param i32 i32 i32 i32) (result i32)))
  (memory (export "memory") 1 8)
  (global $__stack_pointer (export "__stack_pointer") (mut i32) (i32.const 4096))
  (global $__heap_base (export "__heap_base") (mut i32) (i32.const 8192))
  ;; One iovec at 96: address 128, length 1.
  (data (i32.const 96) "\80\00\00\00\01\00\00\00")
  (data (i32.const 128) "r")
  (func $ready
    i32.const 1
    i32.const 96
    i32.const 1
    i32.const 104
    call $fd_write
    drop)
  (func (export "wasi_thread_start") (param i32 i32)
    call $ready
    i32.const 16
    i32.const 0
    i64.const -1
    memory.atomic.wait32
    drop)
  (func (export "_start")
    i32.const 0
    call $thread_spawn
    drop
    i32.const 0
    call $thread_spawn
    drop
    i32.const 0
    call $thread_spawn
    drop
    call $ready
    i32.const 0
    i32.const 96
    i32.const 1
    i32.const 104
    call $fd_read
    drop
    i32.const 16
    i32.const 1
    i32.atomic.store align=4
    i32.const 16
    i32.const -1
    memory.atomic.notify
    drop))
