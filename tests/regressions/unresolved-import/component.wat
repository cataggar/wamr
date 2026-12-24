;; Nothing is passed for the import of the core module, so the component is
;; invalid. `wamr` does not validate that; the call must trap and not crash it.
;; The tail call leaves no return address in compiled code.
(component
  (core module $M
    (type $t (func (result i32)))
    (import "wasi_snapshot_preview1" "no_such_call" (func $m (type $t)))
    (table funcref (elem $m))
    (func (export "run") (result i32) (return_call_indirect (type $t) (i32.const 0))))
  (core instance $m (instantiate $M))
  (func $run (result (result)) (canon lift (core func $m "run")))
  (instance $i (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $i)))
