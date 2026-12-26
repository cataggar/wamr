;; Calls the function in an imported global through its own table. Its own function 0 reads
;; its own memory, so a function index taken as its own gives 20 instead of 10.
(module
  (type $sig (func (result i32)))
  (import "a" "g" (global $g (mut funcref)))
  (memory 1) (data (i32.const 0) "\14")
  (table 1 funcref)
  (func $fb (type $sig) (i32.load8_u (i32.const 0)))
  (elem declare func $fb)
  (func (export "call") (result i32) (table.set (i32.const 0) (global.get $g)) (call_indirect (type $sig) (i32.const 0))))
