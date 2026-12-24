;; The start function ends the program with exit code 1.
(component
  (import "wasi:cli/exit@0.2.6" (instance $cli (export "exit" (func (param "status" (result))))))
  (core func $exit (canon lower (func $cli "exit")))
  (core module $M
    (import "cli" "exit" (func $exit (param i32)))
    (func (export "run") (result i32) (i32.const 0))
    (func $start (call $exit (i32.const 1)))
    (start $start))
  (core instance $m (instantiate $M (with "cli" (instance (export "exit" (func $exit))))))
  (func $run (result (result)) (canon lift (core func $m "run")))
  (instance $i (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $i)))
