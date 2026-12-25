;; Holds its function in a local while the host instantiates a module that imports its global,
;; then stores the local into the global.
(module
  (type $sig (func (result i32)))
  (import "host" "make" (func $make))
  (memory 1) (data (i32.const 0) "\0a")
  (global $g (export "g") (mut (ref null $sig)) (ref.null $sig))
  (func $fa (type $sig) (i32.load8_u (i32.const 0)))
  (elem declare func $fa)
  (func (export "to-global")
    (local $f (ref null $sig))
    (local.set $f (ref.func $fa))
    (call $make)
    (global.set $g (local.get $f))))
