;; WASI 0.3 standard input, output and error. The host frees memory of the instance:
;; bytes that the component wrote into a stream before it gave the stream to
;; `write-via-stream`. The instance frees memory that the host allocated: the results of
;; the futures of `read-via-stream` and `write-via-stream`. Writes "early late\n" to
;; standard output and standard error, and traps if a future fails.
(component
  (type $ec (enum "io" "illegal-byte-sequence" "pipe"))
  (import "wasi:cli/stdin@0.3.0" (instance $stdin
    (alias outer 1 $ec (type $ec'))
    (export "error-code" (type $error-code (eq $ec')))
    (export "read-via-stream" (func (result (tuple (stream u8) (future (result (error $error-code)))))))))
  (import "wasi:cli/stdout@0.3.0" (instance $stdout
    (alias outer 1 $ec (type $ec'))
    (export "error-code" (type $error-code (eq $ec')))
    (export "write-via-stream" (func (param "data" (stream u8)) (result (future (result (error $error-code))))))))
  (import "wasi:cli/stderr@0.3.0" (instance $stderr
    (alias outer 1 $ec (type $ec'))
    (export "error-code" (type $error-code (eq $ec')))
    (export "write-via-stream" (func (param "data" (stream u8)) (result (future (result (error $error-code))))))))
  (type $bytes (stream u8))
  (type $done (future (result (error $ec))))

  (core module $Memory (memory (export "memory") 1))
  (core instance $memory (instantiate $Memory))
  (alias core export $memory "memory" (core memory $mem))
  (core func $stdin (canon lower (func $stdin "read-via-stream") (memory $mem)))
  (core func $stdout (canon lower (func $stdout "write-via-stream")))
  (core func $stderr (canon lower (func $stderr "write-via-stream")))
  (core func $new (canon stream.new $bytes))
  (core func $read (canon stream.read $bytes (memory $mem)))
  (core func $write (canon stream.write $bytes (memory $mem)))
  (core func $drop_reader (canon stream.drop-readable $bytes))
  (core func $end (canon stream.drop-writable $bytes))
  (core func $wait (canon future.read $done (memory $mem)))
  (core func $drop_done (canon future.drop-readable $done))
  (core func $return (canon task.return (result (result))))

  (core module $Main
    (import "" "memory" (memory 1))
    (import "" "stdin" (func $stdin (param i32)))
    (import "" "stdout" (func $stdout (param i32) (result i32)))
    (import "" "stderr" (func $stderr (param i32) (result i32)))
    (import "" "new" (func $new (result i64)))
    (import "" "read" (func $read (param i32 i32 i32) (result i32)))
    (import "" "write" (func $write (param i32 i32 i32) (result i32)))
    (import "" "drop reader" (func $drop_reader (param i32)))
    (import "" "end" (func $end (param i32)))
    (import "" "wait" (func $wait (param i32 i32) (result i32)))
    (import "" "drop done" (func $drop_done (param i32)))
    (import "" "return" (func $return (param i32)))
    (data (i32.const 0) "early late\n") ;; 64: tuple of read-via-stream, 72: a future's result, 256: input
    ;; The future of a stream is ready and says ok.
    (func $ok (param $future i32)
      (if (i32.ne (call $wait (local.get $future) (i32.const 72)) (i32.const 0)) (then (unreachable)))
      (if (i32.load8_u (i32.const 72)) (then (unreachable)))
      (call $drop_done (local.get $future)))
    (global $writer (mut i32) (i32.const 0))
    ;; The first write is buffered: nobody reads the stream yet. Returns the readable end.
    (func $early (result i32) (local $ends i64)
      (local.set $ends (call $new))
      (global.set $writer (i32.wrap_i64 (i64.shr_u (local.get $ends) (i64.const 32))))
      (drop (call $write (global.get $writer) (i32.const 0) (i32.const 6)))
      (i32.wrap_i64 (local.get $ends)))
    ;; The second write goes to the host, and the future is ready after the end of the stream.
    (func $late (param $future i32)
      (drop (call $write (global.get $writer) (i32.const 6) (i32.const 5)))
      (call $end (global.get $writer))
      (call $ok (local.get $future)))
    (func (export "run") (result i32) (local $in i32) (local $status i32)
      (call $stdin (i32.const 64))
      (local.set $in (i32.load (i32.const 64)))
      (block $eof (loop $more
        (local.set $status (call $read (local.get $in) (i32.const 256) (i32.const 64)))
        (br_if $eof (i32.and (local.get $status) (i32.const 15)))
        (br_if $more (i32.shr_u (local.get $status) (i32.const 4)))))
      (call $drop_reader (local.get $in))
      (call $ok (i32.load (i32.const 68)))
      (call $late (call $stdout (call $early)))
      (call $late (call $stderr (call $early)))
      (call $return (i32.const 0))
      (i32.const 0))
    (func (export "callback") (param i32 i32 i32) (result i32) (unreachable)))
  (core instance $main (instantiate $Main (with "" (instance
    (export "memory" (memory $mem))
    (export "stdin" (func $stdin)) (export "stdout" (func $stdout)) (export "stderr" (func $stderr))
    (export "new" (func $new)) (export "read" (func $read)) (export "write" (func $write))
    (export "drop reader" (func $drop_reader)) (export "end" (func $end))
    (export "wait" (func $wait)) (export "drop done" (func $drop_done)) (export "return" (func $return))))))
  (func $run async (result (result))
    (canon lift (core func $main "run") async (memory $mem) (callback (core func $main "callback"))))
  (instance $run-instance (export "run" (func $run)))
  (export "wasi:cli/run@0.3.0" (instance $run-instance)))
