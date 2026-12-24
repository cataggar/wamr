(module
  (type $get-stdout (func (result i32)))
  (type $blocking-write (func (param i32 i32 i32) (result i32)))
  (type $check-write (func (param i32 i32)))
  (type $write (func (param i32 i32 i32) (result i32)))
  (type $drop-stream (func (param i32)))
  (import "host" "get_stdout" (func $get-stdout (type $get-stdout)))
  (import "host" "blocking_write" (func $blocking-write (type $blocking-write)))
  (import "host" "check_write" (func $check-write (type $check-write)))
  (import "host" "write" (func $write (type $write)))
  (import "host" "drop_stream" (func $drop-stream (type $drop-stream)))
  (memory 17)
  (export "memory" (memory 0))

  (func $fill
    i32.const 0
    i32.const 120
    i32.const 1048576
    memory.fill)

  (func (export "blocking") (result i32)
    (local $stream i32)
    call $fill
    call $get-stdout
    local.tee $stream
    i32.const 0
    i32.const 1048576
    call $blocking-write
    drop
    local.get $stream
    call $drop-stream
    i32.const 0)

  (func (export "checked") (result i32)
    (local $stream i32)
    call $fill
    call $get-stdout
    local.tee $stream
    i32.const 1048576
    call $check-write
    local.get $stream
    i32.const 0
    i32.const 1048576
    call $write
    drop
    local.get $stream
    call $drop-stream
    i32.const 0))
