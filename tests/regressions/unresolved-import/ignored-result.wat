;; Like `component.wat`, but the import is not a WASI function, and the module
;; does not look at the result. The call must not return. The message must not
;; pass the control character in the name on to the terminal.
(component
  (core module $M
    (import "env" "missing\1b[1m" (func $m (result i32)))
    (func (export "run") (result i32) (drop (call $m)) (i32.const 0)))
  (core instance $m (instantiate $M))
  (func $run (result (result)) (canon lift (core func $m "run")))
  (instance $i (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $i)))
