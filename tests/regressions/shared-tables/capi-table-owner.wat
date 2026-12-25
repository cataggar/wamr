(module
  (type $sig (func (result i32)))
  (import "a" "t" (table 2 funcref))
  (memory 1) (data (i32.const 0) "\0a")
  (func $fa (type $sig) (i32.load8_u (i32.const 0)))
  (elem declare func $fa)
  (func (export "put") (table.set (i32.const 0) (ref.func $fa)))
  (func (export "get") (result funcref) (table.get (i32.const 0)))
  (export "fa" (func $fa)))
