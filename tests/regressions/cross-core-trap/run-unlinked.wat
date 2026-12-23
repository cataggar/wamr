;; An import of a sibling core module that `wamr` cannot link. The call must fail
;; with a message, not return a made-up value.
(component
  (core module $A (func (export "f") (result i32 i32) (i32.const 1) (i32.const 2)))
  (core module $B
    (import "a" "f" (func $f (result i32 i32)))
    (func (export "run") (result i32) (drop (i32.add (call $f))) (i32.const 0)))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B (with "a" (instance $a))))
  (func $run (result (result)) (canon lift (core func $b "run")))
  (instance $i (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $i)))
