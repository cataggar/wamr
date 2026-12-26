;; R only imports A's table and exports it again; B gets the table from R. R makes the table
;; shared, so A's function enters A when B calls it.
(component
  (core module $A
    (type $sig (func (result i32)))
    (memory 1) (data (i32.const 0) "\0a")
    (table $t (export "t") 1 funcref)
    (func $fa (type $sig) (i32.load8_u (i32.const 0)))
    (elem declare func $fa)
    (func (export "set-table") (table.set $t (i32.const 0) (ref.func $fa))))
  (core module $R
    (import "a" "t" (table $t 1 funcref))
    (export "t" (table $t)))
  (core module $B
    (type $sig (func (result i32)))
    (import "r" "t" (table $t 1 funcref))
    (import "a" "set-table" (func $set-table))
    (memory 1) (data (i32.const 0) "\14")
    (func (export "after-set") (result i32) (call $set-table) (call_indirect $t (type $sig) (i32.const 0))))
  (core instance $a (instantiate $A))
  (core instance $r (instantiate $R (with "a" (instance $a))))
  (core instance $b (instantiate $B (with "a" (instance $a)) (with "r" (instance $r))))
  (func (export "after-set") (result u32) (canon lift (core func $b "after-set"))))
