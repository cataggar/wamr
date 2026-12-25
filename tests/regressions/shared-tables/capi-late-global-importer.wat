;; Calls the function in the owner's global.
(module
  (type $sig (func (result i32)))
  (import "a" "g" (global $g (mut (ref null $sig))))
  (memory 1) (data (i32.const 0) "\14")
  (func (export "call-global") (result i32) (call_ref $sig (global.get $g))))
