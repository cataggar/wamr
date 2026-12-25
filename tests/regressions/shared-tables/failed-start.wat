;; A start function publishes references into another instance's table and
;; global, then traps. The failed instance must stay alive because later core
;; instances can still read and call those references.
(component
  (core module $A
    (table (export "table") 1 funcref)
    (global (export "function") (mut funcref) (ref.null func)))
  (core module $B
    (type $t (func (param i32) (result i32)))
    (import "a" "table" (table $table 1 funcref))
    (import "a" "function" (global $function (mut funcref)))
    (global $offset (mut i32) (i32.const 20))
    (elem declare func $add)
    (func $add (type $t) (param $x i32) (result i32)
      (i32.add (local.get $x) (global.get $offset)))
    (func $start
      (table.set (i32.const 0) (ref.func $add))
      (global.set $function (ref.func $add))
      unreachable)
    (start $start))
  (core module $C
    (type $t (func (param i32) (result i32)))
    (import "a" "table" (table $table 1 funcref))
    (func (export "indirect") (result i32)
      (call_indirect (type $t) (i32.const 1) (i32.const 0))))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B
    (with "a" (instance
      (export "table" (table $a "table"))
      (export "function" (global $a "function"))))))
  (core instance $c (instantiate $C
    (with "a" (instance
      (export "table" (table $a "table"))))))
)
