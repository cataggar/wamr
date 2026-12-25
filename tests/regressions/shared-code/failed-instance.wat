;; One core module instantiated twice in one component with a shared table. The first instance
;; stores $f in slot 0 with its first active element segment and then fails in its second one
;; (offset 100 in a table of 4). The second instance fills slots 1 and 2 and copies slot 0 to 3.
(component
  (core module $T
    (table (export "t") 4 funcref))
  (core module $G1
    (global (export "a") i32 (i32.const 0))
    (global (export "b") i32 (i32.const 100)))
  (core module $G2
    (global (export "a") i32 (i32.const 1))
    (global (export "b") i32 (i32.const 2)))
  (core module $M
    (import "e" "t" (table 4 funcref))
    (import "e" "a" (global $a i32))
    (import "e" "b" (global $b i32))
    (func $f (result i32) (i32.const 7))
    (func (export "copy") (param i32 i32)
      (table.set 0 (local.get 1) (table.get 0 (local.get 0))))
    (elem (table 0) (global.get $a) func $f)
    (elem (table 0) (global.get $b) func $f))
  (core instance $t (instantiate $T))
  (core instance $g1 (instantiate $G1))
  (core instance $g2 (instantiate $G2))
  (core instance $ea (export "t" (table $t "t")) (export "a" (global $g1 "a")) (export "b" (global $g1 "b")))
  (core instance $eb (export "t" (table $t "t")) (export "a" (global $g2 "a")) (export "b" (global $g2 "b")))
  (core instance $first (instantiate $M (with "e" (instance $ea))))
  (core instance $second (instantiate $M (with "e" (instance $eb)))))
