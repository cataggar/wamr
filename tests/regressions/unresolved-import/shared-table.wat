;; $A stores its unresolved import in a table shared with $B. The reference
;; must keep the unresolved import's distinct trap stub instead of becoming a
;; context thunk or a raw address that uses $B's VmCtx.
(component
  (core module $A
    (type $t (func (result i32)))
    (import "env" "missing" (func $missing (type $t)))
    (table (export "table") 1 funcref)
    (elem declare func $missing)
    (func (export "put")
      (table.set (i32.const 0) (ref.func $missing))))
  (core module $B
    (type $t (func (result i32)))
    (import "a" "table" (table $table 1 funcref))
    (import "a" "put" (func $put))
    (func (export "run") (result i32)
      (call $put)
      (drop (call_indirect (type $t) (i32.const 0)))
      (i32.const 0)))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B
    (with "a" (instance
      (export "table" (table $a "table"))
      (export "put" (func $a "put"))))))
  (func $run (result (result)) (canon lift (core func $b "run")))
  (instance $i (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $i)))
