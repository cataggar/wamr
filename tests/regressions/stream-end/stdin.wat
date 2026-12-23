;; Reads stdin to its end. Exit code 0: `closed`. 10: `last-operation-failed`.
(component
  (import "wasi:io/error@0.2.6" (instance $error (export "error" (type (sub resource)))))
  (alias export $error "error" (type $io-error))
  (import "wasi:io/streams@0.2.6" (instance $streams
    (alias outer 1 $io-error (type $io-error'))
    (export "error" (type $err (eq $io-error')))
    (export "input-stream" (type $in (sub resource)))
    (type $stream-error' (variant (case "last-operation-failed" (own $err)) (case "closed")))
    (export "stream-error" (type $stream-error (eq $stream-error')))
    (export "[method]input-stream.blocking-read"
      (func (param "self" (borrow $in)) (param "len" u64) (result (result (list u8) (error $stream-error)))))))
  (alias export $streams "input-stream" (type $in))
  (import "wasi:cli/stdin@0.2.6" (instance $stdin
    (alias outer 1 $in (type $in'))
    (export "input-stream" (type $in'' (eq $in')))
    (export "get-stdin" (func (result (own $in''))))))
  (import "wasi:cli/exit@0.2.6" (instance $exit (export "exit-with-code" (func (param "status-code" u8)))))

  (core module $Memory (memory (export "memory") 2)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024)))
  (core instance $memory (instantiate $Memory))
  (core func $read (canon lower (func $streams "[method]input-stream.blocking-read")
    (memory (core memory $memory "memory")) (realloc (core func $memory "cabi_realloc"))))
  (core func $get-stdin (canon lower (func $stdin "get-stdin")))
  (core func $exit' (canon lower (func $exit "exit-with-code")))
  (core module $Main
    (import "m" "memory" (memory 1))
    (import "h" "read" (func $read (param i32 i64 i32)))
    (import "h" "get-stdin" (func $get-stdin (result i32)))
    (import "h" "exit" (func $exit (param i32)))
    (func (export "run") (result i32) (local $in i32)
      (local.set $in (call $get-stdin))
      (loop $next
        (call $read (local.get $in) (i64.const 5) (i32.const 0))
        (br_if $next (i32.eqz (i32.load8_u (i32.const 0)))))
      (if (i32.ne (i32.load8_u (i32.const 4)) (i32.const 1)) (then (call $exit (i32.const 10))))
      (i32.const 0)))
  (core instance $main (instantiate $Main
    (with "m" (instance $memory))
    (with "h" (instance (export "read" (func $read)) (export "get-stdin" (func $get-stdin)) (export "exit" (func $exit'))))))
  (func $run (result (result)) (canon lift (core func $main "run")))
  (instance $i (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $i)))
