;; One core module, instantiated twice in a component. Both instances have the
;; same table; each has a memory and a global of its own.
(component
  (core module $T
    (table (export "t") 4 funcref))
  (core module $G1
    (global (export "g") i32 (i32.const 111))
    (memory (export "m") 1))
  (core module $G2
    (global (export "g") i32 (i32.const 222))
    (memory (export "m") 1))
  (core module $M
    (import "e" "t" (table 4 funcref))
    (import "e" "g" (global i32))
    (import "e" "m" (memory 1))
    (func $f (result i32) (i32.add (global.get 0) (i32.load (i32.const 0))))
    (func (export "init") (param i32) (i32.store (i32.const 0) (local.get 0)))
    (func (export "put") (param i32) (table.set 0 (local.get 0) (ref.func $f)))
    (func (export "copy") (param i32 i32) (table.set 0 (local.get 1) (table.get 0 (local.get 0))))
    (func (export "own") (result i32) (call $f))
    (elem declare func $f))
  (core instance $t (instantiate $T))
  (core instance $g1 (instantiate $G1))
  (core instance $g2 (instantiate $G2))
  (core instance $ea (export "t" (table $t "t")) (export "g" (global $g1 "g")) (export "m" (memory $g1 "m")))
  (core instance $eb (export "t" (table $t "t")) (export "g" (global $g2 "g")) (export "m" (memory $g2 "m")))
  (core instance (instantiate $M (with "e" (instance $ea))))
  (core instance (instantiate $M (with "e" (instance $eb))))
)
