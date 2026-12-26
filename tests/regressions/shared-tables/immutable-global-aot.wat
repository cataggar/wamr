;; A compiled importer calls a function held by an immutable global of another
;; compiled instance. The function must run with the exporter's memory and
;; high-numbered global, including after the global is re-exported.
(component
  (core module $A
    (type $t (func (result i32)))
    (memory 1)
    (data (i32.const 0) "\05")
    (global i32 (i32.const 0)) (global i32 (i32.const 1))
    (global i32 (i32.const 2)) (global i32 (i32.const 3))
    (global i32 (i32.const 4)) (global i32 (i32.const 5))
    (global i32 (i32.const 6)) (global i32 (i32.const 7))
    (global $high i32 (i32.const 100))
    (func $f (type $t) (result i32)
      (i32.add (i32.load8_u (i32.const 0)) (global.get $high)))
    (elem declare func $f)
    (global (export "function") (ref $t) (ref.func $f)))
  (core module $B
    (type $t (func (result i32)))
    (import "a" "function" (global $function (ref $t)))
    (export "function" (global $function))
    (table 1 funcref)
    (func (export "direct") (result i32)
      (call_ref $t (global.get $function)))
    (func (export "table") (result i32)
      (table.set (i32.const 0) (global.get $function))
      (call_indirect (type $t) (i32.const 0))))
  (core module $C
    (type $t (func (result i32)))
    (import "b" "function" (global $function (ref $t)))
    (func (export "direct") (result i32)
      (call_ref $t (global.get $function))))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B
    (with "a" (instance
      (export "function" (global $a "function"))))))
  (core instance $c (instantiate $C
    (with "b" (instance
      (export "function" (global $b "function"))))))
  (func (export "direct") (result u32) (canon lift (core func $b "direct")))
  (func (export "table") (result u32) (canon lift (core func $b "table")))
  (func (export "reimported") (result u32) (canon lift (core func $c "direct"))))
