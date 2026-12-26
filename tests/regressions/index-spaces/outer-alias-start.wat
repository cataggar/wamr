;; The start function of a component that only an outer alias instantiates traps.
(component
  (component $trap
    (core module $m (func $start unreachable) (start $start))
    (core instance (instantiate $m)))
  (component $outer
    (alias outer 1 $trap (component $t))
    (instance (instantiate $t)))
  (instance (instantiate $outer))
  (core module $m (func (export "run") (result i32) (i32.const 0)))
  (core instance $i (instantiate $m))
  (func $run (result (result)) (canon lift (core func $i "run")))
  (instance $cli (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $cli)))
