;; Opens and drops more files than the host may have open at once, then reads a stream
;; whose descriptor is gone. The directory has the files `first` and `second`.
;; Exit code: 0, or 100 + the step that went wrong.
(component
  (import "wasi:io/error@0.2.6" (instance $error (export "error" (type (sub resource)))))
  (alias export $error "error" (type $io-error))
  (import "wasi:io/streams@0.2.6" (instance $streams
    (alias outer 1 $io-error (type $io-error'))
    (export "error" (type $err (eq $io-error')))
    (export "input-stream" (type $in (sub resource)))
    (type $stream-error' (variant (case "last-operation-failed" (own $err)) (case "closed")))
    (export "stream-error" (type $stream-error (eq $stream-error')))
    (type $list (result (list u8) (error $stream-error)))
    (export "[method]input-stream.blocking-read" (func (param "self" (borrow $in)) (param "len" u64) (result $list)))))
  (alias export $streams "input-stream" (type $in))
  (import "wasi:filesystem/types@0.2.6" (instance $types
    (alias outer 1 $in (type $in'))
    (export "input-stream" (type $in'' (eq $in')))
    (export "descriptor" (type $descriptor (sub resource)))
    (type $error-code' (enum "access" "would-block" "already" "bad-descriptor" "busy" "deadlock" "quota" "exist"
      "file-too-large" "illegal-byte-sequence" "in-progress" "interrupted" "invalid" "io" "is-directory" "loop"
      "too-many-links" "message-size" "name-too-long" "no-device" "no-entry" "no-lock" "insufficient-memory"
      "insufficient-space" "not-directory" "not-empty" "not-recoverable" "unsupported" "no-tty" "no-such-device"
      "overflow" "not-permitted" "pipe" "read-only" "invalid-seek" "text-file-busy" "cross-device"))
    (export "error-code" (type $error-code (eq $error-code')))
    (type $descriptor-flags' (flags "read" "write" "file-integrity-sync" "data-integrity-sync" "requested-write-sync" "mutate-directory"))
    (export "descriptor-flags" (type $descriptor-flags (eq $descriptor-flags')))
    (type $path-flags' (flags "symlink-follow"))
    (export "path-flags" (type $path-flags (eq $path-flags')))
    (type $open-flags' (flags "create" "directory" "exclusive" "truncate"))
    (export "open-flags" (type $open-flags (eq $open-flags')))
    (export "[method]descriptor.open-at" (func (param "self" (borrow $descriptor)) (param "path-flags" $path-flags)
      (param "path" string) (param "open-flags" $open-flags) (param "flags" $descriptor-flags)
      (result (result (own $descriptor) (error $error-code)))))
    (export "[method]descriptor.read-via-stream" (func (param "self" (borrow $descriptor)) (param "offset" u64)
      (result (result (own $in'') (error $error-code)))))))
  (alias export $types "descriptor" (type $descriptor))
  (import "wasi:filesystem/preopens@0.2.6" (instance $preopens
    (alias outer 1 $descriptor (type $descriptor'))
    (export "descriptor" (type $descriptor'' (eq $descriptor')))
    (export "get-directories" (func (result (list (tuple (own $descriptor'') string)))))))
  (import "wasi:cli/exit@0.2.6" (instance $exit (export "exit-with-code" (func (param "status-code" u8)))))

  (core module $Memory (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
      (local $at i32)
      (local.set $at (i32.and (i32.add (i32.load (i32.const 0)) (i32.const 7)) (i32.const -8)))
      (i32.store (i32.const 0) (i32.add (local.get $at) (local.get 3)))
      (local.get $at))
    (data (i32.const 0) "\00\04\00\00") (data (i32.const 16) "firstsecond"))
  (core instance $m (instantiate $Memory))
  (alias core export $m "memory" (core memory $memory))
  (alias core export $m "cabi_realloc" (core func $realloc))
  (core func $get-directories (canon lower (func $preopens "get-directories") (memory $memory) (realloc $realloc)))
  (core func $open-at (canon lower (func $types "[method]descriptor.open-at") (memory $memory)))
  (core func $read-via-stream (canon lower (func $types "[method]descriptor.read-via-stream") (memory $memory)))
  (core func $blocking-read (canon lower (func $streams "[method]input-stream.blocking-read") (memory $memory) (realloc $realloc)))
  (core func $exit' (canon lower (func $exit "exit-with-code")))
  (core func $drop-descriptor (canon resource.drop $descriptor))
  (core func $drop-stream (canon resource.drop $in))

  (core module $Main
    (import "m" "memory" (memory 1))
    (import "h" "get-directories" (func $get-directories (param i32)))
    (import "h" "open-at" (func $open-at (param i32 i32 i32 i32 i32 i32 i32)))
    (import "h" "read-via-stream" (func $read-via-stream (param i32 i64 i32)))
    (import "h" "blocking-read" (func $blocking-read (param i32 i64 i32)))
    (import "h" "exit" (func $exit (param i32)))
    (import "h" "drop-descriptor" (func $drop-descriptor (param i32)))
    (import "h" "drop-stream" (func $drop-stream (param i32)))
    (global $directory (mut i32) (i32.const 0))
    (global $step (mut i32) (i32.const 100))

    ;; The handle in the result at 32, or the end of the program.
    (func $handle (result i32)
      (if (i32.load8_u (i32.const 32)) (then (call $exit (global.get $step)) (unreachable)))
      (i32.load (i32.const 36)))
    (func $open (param $name i32) (param $length i32) (result i32)
      (call $open-at (global.get $directory) (i32.const 0) (local.get $name) (local.get $length) (i32.const 0) (i32.const 1) (i32.const 32))
      (call $handle))

    (func (export "run") (result i32)
      (local $i i32) (local $file i32) (local $stream i32)
      (call $get-directories (i32.const 32))
      (global.set $directory (i32.load (i32.load (i32.const 32))))
      (loop $again
        (call $drop-descriptor (call $open (i32.const 16) (i32.const 5)))
        (br_if $again (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (i32.const 500))))

      (global.set $step (i32.const 101))
      (local.set $file (call $open (i32.const 16) (i32.const 5)))
      (call $read-via-stream (local.get $file) (i64.const 0) (i32.const 32))
      (local.set $stream (call $handle))
      (call $drop-descriptor (local.get $file))
      ;; The host uses the lowest free file number.
      (local.set $file (call $open (i32.const 21) (i32.const 6)))
      (global.set $step (i32.const 102))
      (call $blocking-read (local.get $stream) (i64.const 8) (i32.const 32))
      (if (i32.ne (i32.load8_u (call $handle)) (i32.const 0x66)) (then (call $exit (i32.const 103))))
      (call $drop-stream (local.get $stream))
      (call $drop-descriptor (local.get $file))
      (i32.const 0)))
  (core instance $main (instantiate $Main (with "m" (instance $m)) (with "h" (instance
    (export "get-directories" (func $get-directories)) (export "open-at" (func $open-at))
    (export "read-via-stream" (func $read-via-stream)) (export "blocking-read" (func $blocking-read))
    (export "exit" (func $exit')) (export "drop-descriptor" (func $drop-descriptor)) (export "drop-stream" (func $drop-stream))))))
  (func $run (result (result)) (canon lift (core func $main "run")))
  (instance $run-instance (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $run-instance)))
