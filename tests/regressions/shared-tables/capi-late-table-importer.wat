;; Puts a function into the owner's table that calls the function it gets.
(module
  (type $sig (func (result i32)))
  (type $use (func (param (ref null $sig)) (result i32)))
  (import "a" "t" (table 1 funcref))
  (memory 1) (data (i32.const 0) "\14")
  (func $use (type $use) (call_ref $sig (local.get 0)))
  (elem (i32.const 0) func $use))
