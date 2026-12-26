;; `instantiate` names a component or a core module by its index. Outer aliases and exports add
;; indices too. The function "f" of each exported instance returns 7 if the index names the right
;; component or core module, and 9 if it names the one defined next to the alias.
(component
  (component $seven
    (core module $m (func (export "f") (result i32) (i32.const 7)))
    (core instance $i (instantiate $m))
    (func $f (result u32) (canon lift (core func $i "f")))
    (instance $x (export "f" (func $f)))
    (export "x" (instance $x)))
  (core module $seven_module (func (export "f") (result i32) (i32.const 7)))
  (instance $root (instantiate $seven))

  (component $alias_first
    (alias outer 1 $seven (component $a))
    (component $nine
      (core module $m (func (export "f") (result i32) (i32.const 9)))
      (core instance $i (instantiate $m))
      (func $f (result u32) (canon lift (core func $i "f")))
      (instance $x (export "f" (func $f)))
      (export "x" (instance $x)))
    (instance $i (instantiate $a))
    (export "x" (instance $i "x")))
  (component $alias_last
    (component $nine
      (core module $m (func (export "f") (result i32) (i32.const 9)))
      (core instance $i (instantiate $m))
      (func $f (result u32) (canon lift (core func $i "f")))
      (instance $x (export "f" (func $f)))
      (export "x" (instance $x)))
    (alias outer 1 $seven (component $a))
    (instance $i (instantiate $a))
    (export "x" (instance $i "x")))
  (component $two_levels
    (component $nine
      (core module $m (func (export "f") (result i32) (i32.const 9)))
      (core instance $i (instantiate $m))
      (func $f (result u32) (canon lift (core func $i "f")))
      (instance $x (export "f" (func $f)))
      (export "x" (instance $x)))
    (component $inner
      (alias outer 2 $seven (component $a))
      (instance $i (instantiate $a))
      (export "x" (instance $i "x")))
    (instance $i (instantiate $inner))
    (export "x" (instance $i "x")))
  (component $exported
    (component $nine
      (core module $m (func (export "f") (result i32) (i32.const 9)))
      (core instance $i (instantiate $m))
      (func $f (result u32) (canon lift (core func $i "f")))
      (instance $x (export "f" (func $f)))
      (export "x" (instance $x)))
    (component $own_seven
      (core module $m (func (export "f") (result i32) (i32.const 7)))
      (core instance $i (instantiate $m))
      (func $f (result u32) (canon lift (core func $i "f")))
      (instance $x (export "f" (func $f)))
      (export "x" (instance $x)))
    (export $e "seven" (component $own_seven))
    (instance $i (instantiate $e))
    (export "x" (instance $i "x")))
  (component $module_first
    (alias outer 1 $seven_module (core module $m))
    (core module $nine (func (export "f") (result i32) (i32.const 9)))
    (core instance $i (instantiate $m))
    (func $f (result u32) (canon lift (core func $i "f")))
    (instance $x (export "f" (func $f)))
    (export "x" (instance $x)))
  (component $module_last
    (core module $nine (func (export "f") (result i32) (i32.const 9)))
    (alias outer 1 $seven_module (core module $m))
    (core instance $i (instantiate $m))
    (func $f (result u32) (canon lift (core func $i "f")))
    (instance $x (export "f" (func $f)))
    (export "x" (instance $x)))
  (component $module_exported
    (core module $nine (func (export "f") (result i32) (i32.const 9)))
    (core module $own_seven (func (export "f") (result i32) (i32.const 7)))
    (export $e "seven" (core module $own_seven))
    (core instance $i (instantiate $e))
    (func $f (result u32) (canon lift (core func $i "f")))
    (instance $x (export "f" (func $f)))
    (export "x" (instance $x)))

  (instance $alias_first_i (instantiate $alias_first))
  (instance $alias_last_i (instantiate $alias_last))
  (instance $two_levels_i (instantiate $two_levels))
  (instance $exported_i (instantiate $exported))
  (instance $module_first_i (instantiate $module_first))
  (instance $module_last_i (instantiate $module_last))
  (instance $module_exported_i (instantiate $module_exported))
  (export "root" (instance $root "x"))
  (export "alias-first" (instance $alias_first_i "x"))
  (export "alias-last" (instance $alias_last_i "x"))
  (export "two-levels" (instance $two_levels_i "x"))
  (export "exported" (instance $exported_i "x"))
  (export "module-first" (instance $module_first_i "x"))
  (export "module-last" (instance $module_last_i "x"))
  (export "module-exported" (instance $module_exported_i "x")))
