;; `wamr run` must report the division by zero in $A, not that the calls in $B and $C
;; failed, and exit with an error.
(component
  (core module $A (func (export "f") (result i32) (i32.div_s (i32.const 1) (i32.const 0))))
  (core module $B
    (import "a" "f" (func $f (result i32)))
    (func (export "f") (result i32) (i32.add (call $f) (i32.const 1))))
  (core module $C
    (import "b" "f" (func $f (result i32)))
    (func (export "run") (result i32) (drop (call $f)) (i32.const 0)))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B (with "a" (instance $a))))
  (core instance $c (instantiate $C (with "b" (instance $b))))
  (func $run (result (result)) (canon lift (core func $c "run")))
  (instance $i (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $i)))
