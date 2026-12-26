;; A exports only its table, which has no function in it when B is instantiated.
;; A stores its own function afterwards; B calls it through the table.
(component
  (core module $A
    (type $sig (func (result i32)))
    (memory 1) (data (i32.const 0) "\0a")
    (table $t (export "t") 4 funcref)
    (func $fa (type $sig) (i32.load8_u (i32.const 0)))
    (elem declare func $fa)
    (func (export "set-table") (table.set $t (i32.const 0) (ref.func $fa))))
  (core module $B
    (type $sig (func (result i32)))
    (import "a" "t" (table $t 4 funcref))
    (import "a" "set-table" (func $set-table))
    (memory 1) (data (i32.const 0) "\14")
    (func (export "after-set") (result i32) (call $set-table) (call_indirect $t (type $sig) (i32.const 0))))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B (with "a" (instance $a))))
  (func (export "after-set") (result u32) (canon lift (core func $b "after-set"))))
