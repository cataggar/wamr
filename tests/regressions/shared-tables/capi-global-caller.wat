;; Calls the function in an imported global with call_ref.
(module
  (type $sig (func (result i32)))
  (import "a" "g" (global $g (mut (ref null $sig))))
  (memory 1) (data (i32.const 0) "\14")
  (func (export "call") (result i32) (call_ref $sig (global.get $g))))
