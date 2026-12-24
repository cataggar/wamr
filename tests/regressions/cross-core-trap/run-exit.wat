;; `wamr run` must exit with code 7, which $A asks for in the middle of a call by $B.
(component
  (import "wasi:cli/exit@0.2.6" (instance $cli (export "exit-with-code" (func (param "status-code" u8)))))
  (core func $exit (canon lower (func $cli "exit-with-code")))
  (core module $A
    (import "cli" "exit" (func $exit (param i32)))
    (func (export "f") (call $exit (i32.const 7))))
  (core module $B
    (import "a" "f" (func $f))
    (func (export "run") (result i32) (call $f) (i32.const 0)))
  (core instance $a (instantiate $A (with "cli" (instance (export "exit" (func $exit))))))
  (core instance $b (instantiate $B (with "a" (instance $a))))
  (func $run (result (result)) (canon lift (core func $b "run")))
  (instance $i (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $i)))
