;; An export of a function adds an index for it, and lifts and aliases count in binary order. The
;; function that each export names returns 7, and 9 if exports are not counted or if lifts are
;; counted after aliases.
(component
  (core module $m
    (func (export "seven") (result i32) (i32.const 7))
    (func (export "nine") (result i32) (i32.const 9)))
  (core instance $i (instantiate $m))
  (component $nine_component
    (core module $m (func (export "nine") (result i32) (i32.const 9)))
    (core instance $i (instantiate $m))
    (func (export "f") (result u32) (canon lift (core func $i "nine"))))
  (instance $n (instantiate $nine_component))

  (func $lift_before_alias (result u32) (canon lift (core func $i "seven")))
  (alias export $n "f" (func $nine_alias))
  (export $exported "exported" (func $lift_before_alias))
  (func $after_export (result u32) (canon lift (core func $i "seven")))
  (func $nine (result u32) (canon lift (core func $i "nine")))
  (func $nine_again (result u32) (canon lift (core func $i "nine")))
  (export $exported_again "exported-again" (func $exported))

  (instance $a (export "f" (func $lift_before_alias)))
  (instance $b (export "f" (func $after_export)))
  (instance $c (export "f" (func $exported_again)))
  ;; Like the shim of `wasi:cli/run` that wit-component emits.
  (component $shim
    (import "import-func-f" (func $f (result u32)))
    (export "f" (func $f)))
  (instance $s (instantiate $shim (with "import-func-f" (func $after_export))))
  (export "lift-before-alias" (instance $a))
  (export "after-export" (instance $b))
  (export "export-of-export" (instance $c))
  (export "shim" (instance $s))
  (export "direct" (func $after_export)))
