(module
  (type $sig (func (result i32)))
  (import "a" "t" (table 2 funcref))
  (import "host" "observe" (func $observe (param funcref) (result i32)))
  (memory 1) (data (i32.const 0) "\14")
  (func (export "call0") (result i32) (call_indirect (type $sig) (i32.const 0)))
  (func (export "get") (result funcref) (table.get (i32.const 0)))
  (func (export "call1") (result i32) (call_indirect (type $sig) (i32.const 1)))
  (func (export "observe0") (result i32) (call $observe (table.get (i32.const 0)))))
