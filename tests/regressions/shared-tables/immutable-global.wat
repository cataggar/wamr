;; Imported immutable funcref globals and globals initialized from them retain
;; the core instance that owns the referenced function.
(component
  (core module $A
    (type $t (func (result i32)))
    (func $pad (param i64 i64) (result i64) (i64.const 99))
    (func $f (type $t) (i32.const 5))
    (elem declare func $f)
    (global (export "f") (ref $t) (ref.func $f))
    (global (export "n") funcref (ref.func $f)))
  (core module $B
    (type $t (func (result i32)))
    (import "a" "f" (global $f (ref $t)))
    (import "a" "n" (global $n funcref))
    (func $x (type $t) (i32.const 1000))
    (func $y (type $t) (i32.const 1001))
    (func $z (type $t) (i32.const 1002))
    (global $g (ref $t) (global.get $f))
    (global $h funcref (global.get $n))
    (global $i (export "i") (ref $t) (global.get $f))
    (table 1 funcref)
    (func (export "import") (result i32)
      (call_ref $t (global.get $f)))
    (func (export "own") (result i32)
      (call_ref $t (global.get $g)))
    (func (export "exported") (result i32)
      (call_ref $t (global.get $i)))
    (func (export "table") (result i32)
      (table.set (i32.const 0) (global.get $h))
      (call_indirect (type $t) (i32.const 0))))
  (core module $C
    (type $t (func (result i32)))
    (import "b" "i" (global $f (ref $t)))
    (global $g (ref $t) (global.get $f))
    (func (export "own") (result i32)
      (call_ref $t (global.get $g))))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B
    (with "a" (instance
      (export "f" (global $a "f"))
      (export "n" (global $a "n"))))))
  (core instance $c (instantiate $C
    (with "b" (instance
      (export "i" (global $b "i"))))))
  (func (export "import") (result u32) (canon lift (core func $b "import")))
  (func (export "own") (result u32) (canon lift (core func $b "own")))
  (func (export "exported") (result u32) (canon lift (core func $b "exported")))
  (func (export "table") (result u32) (canon lift (core func $b "table")))
  (func (export "reimported") (result u32) (canon lift (core func $c "own"))))
