;; Holds its function in a local while the host instantiates a module that imports its table,
;; then passes the local to that module's function in the table.
(module
  (type $sig (func (result i32)))
  (type $use (func (param (ref null $sig)) (result i32)))
  (import "host" "make" (func $make))
  (memory 1) (data (i32.const 0) "\0a")
  (table $t (export "t") 1 funcref)
  (func $fa (type $sig) (i32.load8_u (i32.const 0)))
  (elem declare func $fa)
  (func (export "to-argument") (result i32)
    (local $f (ref null $sig))
    (local.set $f (ref.func $fa))
    (call $make)
    (call_indirect $t (type $use) (local.get $f) (i32.const 0))))
