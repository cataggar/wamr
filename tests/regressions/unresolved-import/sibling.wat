;; $B calls $A, and $A calls an import that nothing was linked to. The trap has to
;; end the call of $B too, which returns success otherwise.
(component
  (core module $A
    (import "env" "missing" (func $missing (result i32)))
    (func (export "f") (result i32) (call $missing)))
  (core module $B
    (import "a" "f" (func $f (result i32)))
    (func (export "run") (result i32) (drop (call $f)) (i32.const 0)))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B (with "a" (instance $a))))
  (func $run (result (result)) (canon lift (core func $b "run")))
  (instance $i (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $i)))
