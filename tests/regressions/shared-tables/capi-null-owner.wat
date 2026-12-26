;; Exports a mutable function global that is null until it stores its own function.
(module
  (type $sig (func (result i32)))
  (memory 1) (data (i32.const 0) "\0a")
  (global $g (export "g") (mut (ref null $sig)) (ref.null $sig))
  (func $fa (type $sig) (i32.load8_u (i32.const 0)))
  (elem declare func $fa)
  (func (export "noop"))
  (func (export "store") (global.set $g (ref.func $fa))))
