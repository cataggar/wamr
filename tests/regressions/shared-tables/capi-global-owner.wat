;; Its code changes a private funcref global before a host global gets its exported function.
(module
  (type $sig (func (result i32)))
  (memory 1) (data (i32.const 0) "\0a")
  (table 1 funcref)
  (global $priv (mut funcref) (ref.func $f1))
  (func $fa (export "fa") (type $sig) (i32.load8_u (i32.const 0)))
  (func $f1 (type $sig) (i32.const 1))
  (func $f2 (type $sig) (i32.const 2))
  (elem declare func $f1 $f2)
  (func (export "set") (global.set $priv (ref.func $f2)))
  (func (export "get_priv") (result i32) (table.set (i32.const 0) (global.get $priv)) (call_indirect (type $sig) (i32.const 0))))
