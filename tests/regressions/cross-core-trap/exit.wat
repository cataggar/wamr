;; "exit" and the callback of "async" end the program with `wasi:cli/exit` in the
;; middle of their call. Every guest function counts its call in "entered".
(component
  (import "wasi:cli/exit@0.2.6" (instance $cli (export "exit" (func (param "status" (result))))))
  (core func $exit (canon lower (func $cli "exit")))
  (core module $M
    (global $entered (export "entered") (mut i32) (i32.const 0))
    (memory (export "memory") 1)
    (func $enter (export "enter") (global.set $entered (i32.add (global.get $entered) (i32.const 1))))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (call $enter) (i32.const 64))
    (func (export "ok") (result i32) (call $enter) (i32.const 7)))
  (core instance $m (instantiate $M))
  (core module $N
    (import "m" "enter" (func $enter))
    (import "cli" "exit" (func $exit (param i32)))
    (func $end (call $enter) (call $exit (i32.const 1)) (call $enter))
    (func (export "exit") (result i32) (call $end) (i32.const 0))
    (func (export "yield") (result i32) (i32.const 1))
    (func (export "callback") (param i32 i32 i32) (result i32) (call $end) (i32.const 0)))
  (core instance $n (instantiate $N
    (with "m" (instance $m)) (with "cli" (instance (export "exit" (func $exit))))))
  (func (export "ok") (result u32) (canon lift (core func $m "ok")))
  (func (export "exit") (result u32) (canon lift (core func $n "exit")))
  (func (export "async") async (result u32)
    (canon lift (core func $n "yield") async (callback (func $n "callback")))))
