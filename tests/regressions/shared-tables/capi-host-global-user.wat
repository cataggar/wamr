;; Stores its own function into an imported global.
(module
  (type $sig (func (result i32)))
  (import "a" "g" (global $g (mut funcref)))
  (memory 1) (data (i32.const 0) "\0a")
  (func $fa (type $sig) (i32.load8_u (i32.const 0)))
  (elem declare func $fa)
  (func (export "store") (global.set $g (ref.func $fa))))
