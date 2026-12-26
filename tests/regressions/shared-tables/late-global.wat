;; A keeps its function in a private table (active segment), and its start function, which runs
;; after all core instances exist, stores it into a private and an exported global. B calls
;; each value through the exported global.
(component
  (core module $A
    (type $sig (func (result i32)))
    (memory 1) (data (i32.const 0) "\0a")
    (table $p 1 (ref null $sig))
    (global $priv (mut (ref null $sig)) (ref.null $sig))
    (global $g (export "g") (mut (ref null $sig)) (ref.null $sig))
    (func $fa (type $sig) (i32.load8_u (i32.const 0)))
    (elem (table $p) (i32.const 0) (ref null $sig) (ref.func $fa))
    (func $start
      (global.set $priv (ref.func $fa))
      (global.set $g (ref.func $fa)))
    (start $start)
    (func (export "from-private-global") (global.set $g (global.get $priv)))
    (func (export "from-private-table") (global.set $g (table.get $p (i32.const 0)))))
  (core module $B
    (type $sig (func (result i32)))
    (import "a" "g" (global $g (mut (ref null $sig))))
    (import "a" "from-private-global" (func $from-private-global))
    (import "a" "from-private-table" (func $from-private-table))
    (memory 1) (data (i32.const 0) "\14")
    (func (export "from-start") (result i32) (call_ref $sig (global.get $g)))
    (func (export "from-private-global") (result i32) (call $from-private-global) (call_ref $sig (global.get $g)))
    (func (export "from-private-table") (result i32) (call $from-private-table) (call_ref $sig (global.get $g))))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B (with "a" (instance $a))))
  (func (export "from-start") (result u32) (canon lift (core func $b "from-start")))
  (func (export "from-private-global") (result u32) (canon lift (core func $b "from-private-global")))
  (func (export "from-private-table") (result u32) (canon lift (core func $b "from-private-table"))))
