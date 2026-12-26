;; The first active segment publishes $B.$add into $A's table. The second is
;; out of bounds, so $B fails creation after the reference has escaped. $C can
;; still read and call the first entry while the component keeps $B alive.
(component
  (core module $A
    (table (export "table") 2 funcref))
  (core module $B
    (type $t (func (param i32) (result i32)))
    (import "a" "table" (table $table 2 funcref))
    (global $offset (mut i32) (i32.const 20))
    (func $add (type $t) (param $x i32) (result i32)
      (i32.add (local.get $x) (global.get $offset)))
    (elem (table $table) (i32.const 1) func $add)
    (elem (table $table) (i32.const 2) func $add))
  (core module $C
    (type $t (func (param i32) (result i32)))
    (import "a" "table" (table $table 2 funcref))
    (func (export "indirect") (result i32)
      (call_indirect (type $t) (i32.const 1) (i32.const 1))))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B
    (with "a" (instance
      (export "table" (table $a "table"))))))
  (core instance $c (instantiate $C
    (with "a" (instance
      (export "table" (table $a "table"))))))
)
