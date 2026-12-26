;; $A imports an interface that has only types, by type 0 of the component that defines $A. $B
;; instantiates $A through an outer alias, and its own type 0 is an interface with a function.
(component
  (type (instance (type $r (record (field "v" u32))) (export "r" (type (eq $r)))))
  (component $A
    (alias outer 1 0 (type $t))
    (import "x" (instance (type $t))))
  (component $B
    (type (instance (export "f" (func))))
    (alias outer 1 $A (component $a))
    (type $r2 (record (field "v" u32)))
    (instance $e (export "r" (type $r2)))
    (instance (instantiate $a (with "x" (instance $e)))))
  (instance (instantiate $B))
  (core module $m (func (export "run") (result i32) (i32.const 0)))
  (core instance $i (instantiate $m))
  (func $run (result (result)) (canon lift (core func $i "run")))
  (instance $cli (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $cli)))
