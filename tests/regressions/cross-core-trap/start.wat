;; The start function traps, so the component must not be used.
(component
  (core module $M
    (global $entered (export "entered") (mut i32) (i32.const 0))
    (memory (export "memory") 1)
    (func $enter (global.set $entered (i32.add (global.get $entered) (i32.const 1))))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (call $enter) (i32.const 64))
    (func (export "ok") (result i32) (call $enter) (i32.const 7))
    (func $start (call $enter) (unreachable))
    (start $start))
  (core instance $m (instantiate $M))
  (func (export "ok") (result u32) (canon lift (core func $m "ok")))
)
