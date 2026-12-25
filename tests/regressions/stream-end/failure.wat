;; Writes to a full disk on stdout and stderr, and uses the `error` resources it gets.
;; Stdin: "n" ends normally, "u" uses an error after its drop, "d" drops it twice.
;; Exit code: 0, or 100 + the step that went wrong.
(component
  (import "wasi:io/error@0.2.6" (instance $error (export "error" (type (sub resource)))))
  (alias export $error "error" (type $io-error))
  (import "wasi:io/streams@0.2.6" (instance $streams
    (alias outer 1 $io-error (type $io-error'))
    (export "error" (type $err (eq $io-error')))
    (export "input-stream" (type $in (sub resource)))
    (export "output-stream" (type $out (sub resource)))
    (type $stream-error' (variant (case "last-operation-failed" (own $err)) (case "closed")))
    (export "stream-error" (type $stream-error (eq $stream-error')))
    (type $list (result (list u8) (error $stream-error)))
    (type $done (result (error $stream-error)))
    (export "[method]input-stream.blocking-read" (func (param "self" (borrow $in)) (param "len" u64) (result $list)))
    (export "[method]output-stream.blocking-write-and-flush" (func (param "self" (borrow $out)) (param "contents" (list u8)) (result $done)))))
  (alias export $streams "input-stream" (type $in))
  (alias export $streams "output-stream" (type $out))
  (import "wasi:filesystem/types@0.2.6" (instance $types
    (alias outer 1 $io-error (type $io-error''))
    (export "error" (type $err' (eq $io-error'')))
    (type $error-code' (enum "access" "would-block" "already" "bad-descriptor" "busy" "deadlock" "quota" "exist"
      "file-too-large" "illegal-byte-sequence" "in-progress" "interrupted" "invalid" "io" "is-directory" "loop"
      "too-many-links" "message-size" "name-too-long" "no-device" "no-entry" "no-lock" "insufficient-memory"
      "insufficient-space" "not-directory" "not-empty" "not-recoverable" "unsupported" "no-tty" "no-such-device"
      "overflow" "not-permitted" "pipe" "read-only" "invalid-seek" "text-file-busy" "cross-device"))
    (export "error-code" (type $error-code (eq $error-code')))
    (export "filesystem-error-code" (func (param "err" (borrow $err')) (result (option $error-code))))))
  (import "wasi:cli/stdin@0.2.6" (instance $stdin
    (alias outer 1 $in (type $in'))
    (export "input-stream" (type $in'' (eq $in')))
    (export "get-stdin" (func (result (own $in''))))))
  (import "wasi:cli/stdout@0.2.6" (instance $stdout
    (alias outer 1 $out (type $out'))
    (export "output-stream" (type $out'' (eq $out')))
    (export "get-stdout" (func (result (own $out''))))))
  (import "wasi:cli/stderr@0.2.6" (instance $stderr
    (alias outer 1 $out (type $out'))
    (export "output-stream" (type $out'' (eq $out')))
    (export "get-stderr" (func (result (own $out''))))))
  (import "wasi:cli/exit@0.2.6" (instance $exit (export "exit-with-code" (func (param "status-code" u8)))))

  (core module $Memory (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024)))
  (core instance $m (instantiate $Memory))
  (alias core export $m "memory" (core memory $memory))
  (alias core export $m "cabi_realloc" (core func $realloc))
  (core func $read (canon lower (func $streams "[method]input-stream.blocking-read") (memory $memory) (realloc $realloc)))
  (core func $write (canon lower (func $streams "[method]output-stream.blocking-write-and-flush") (memory $memory)))
  (core func $code (canon lower (func $types "filesystem-error-code") (memory $memory)))
  (core func $get-stdin (canon lower (func $stdin "get-stdin")))
  (core func $get-stdout (canon lower (func $stdout "get-stdout")))
  (core func $get-stderr (canon lower (func $stderr "get-stderr")))
  (core func $exit' (canon lower (func $exit "exit-with-code")))
  (core func $drop-error (canon resource.drop $io-error))

  (core module $Main
    (import "m" "memory" (memory 1))
    (import "h" "read" (func $read (param i32 i64 i32)))
    (import "h" "write" (func $write (param i32 i32 i32 i32)))
    (import "h" "code" (func $code (param i32 i32)))
    (import "h" "get-stdin" (func $get-stdin (result i32)))
    (import "h" "get-stdout" (func $get-stdout (result i32)))
    (import "h" "get-stderr" (func $get-stderr (result i32)))
    (import "h" "exit" (func $exit (param i32)))
    (import "h" "drop-error" (func $drop-error (param i32)))
    (func $check (param $ok i32) (param $step i32)
      (if (i32.eqz (local.get $ok)) (then (call $exit (local.get $step)) (unreachable))))

    ;; Writes 4 bytes and returns the error.
    (func $fail (param $stream i32) (result i32)
      (call $write (local.get $stream) (i32.const 0) (i32.const 4) (i32.const 32))
      (call $check (i32.load8_u (i32.const 32)) (i32.const 101))
      (call $check (i32.eqz (i32.load8_u (i32.const 36))) (i32.const 102))
      (i32.load (i32.const 40)))
    ;; The error is `insufficient-space`.
    (func $check-code (param $error i32)
      (call $code (local.get $error) (i32.const 32))
      (call $check (i32.eq (i32.load16_u (i32.const 32)) (i32.const 0x1701)) (i32.const 103)))

    (func (export "run") (result i32)
      (local $first i32) (local $second i32) (local $mode i32)
      (call $read (call $get-stdin) (i64.const 1) (i32.const 32))
      (local.set $mode (i32.load8_u (i32.load (i32.const 36))))
      (local.set $first (call $fail (call $get-stdout)))
      (local.set $second (call $fail (call $get-stderr)))
      (call $check (i32.ne (local.get $first) (local.get $second)) (i32.const 104))
      (call $check-code (local.get $first))
      (call $check-code (local.get $second))
      (call $drop-error (local.get $first))
      (call $check-code (local.get $second))
      (if (i32.eq (local.get $mode) (i32.const 0x75))
        (then (call $code (local.get $first) (i32.const 32)) (call $exit (i32.const 105))))
      (if (i32.eq (local.get $mode) (i32.const 0x64))
        (then (call $drop-error (local.get $first)) (call $exit (i32.const 106))))
      (call $drop-error (local.get $second))
      (i32.const 0)))
  (core instance $main (instantiate $Main (with "m" (instance $m)) (with "h" (instance
    (export "read" (func $read)) (export "write" (func $write)) (export "code" (func $code))
    (export "get-stdin" (func $get-stdin)) (export "get-stdout" (func $get-stdout)) (export "get-stderr" (func $get-stderr))
    (export "exit" (func $exit')) (export "drop-error" (func $drop-error))))))
  (func $run (result (result)) (canon lift (core func $main "run")))
  (instance $run-instance (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $run-instance)))
