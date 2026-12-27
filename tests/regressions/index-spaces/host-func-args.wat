;; Functions of the host, passed to nested components as arguments of `instantiate`: a function
;; of an imported instance, an imported function, and a function that a nested component
;; imports and passes on. With a host function that returns 41, each `f` returns 42.
(component
  (import "host" (instance $host (export "get" (func (result u32)))))
  (import "get" (func $get (result u32)))
  (component $C
    (import "get" (func $get (result u32)))
    (core func $g (canon lower (func $get)))
    (core module $M
      (import "" "get" (func $g (result i32)))
      (func (export "f") (result i32) (i32.add (call $g) (i32.const 1))))
    (core instance $m (instantiate $M (with "" (instance (export "get" (func $g))))))
    (func $f (result u32) (canon lift (core func $m "f")))
    (instance $o (export "f" (func $f)))
    (export "o" (instance $o)))
  (component $B
    (import "get" (func $get (result u32)))
    (alias outer 1 $C (component $outer-c))
    (instance $c (instantiate $outer-c (with "get" (func $get))))
    (alias export $c "o" (instance $o))
    (export "o" (instance $o)))
  (instance $member (instantiate $C (with "get" (func $host "get"))))
  (instance $import (instantiate $C (with "get" (func $get))))
  (instance $two-levels (instantiate $B (with "get" (func $host "get"))))
  (alias export $member "o" (instance $member-o))
  (alias export $import "o" (instance $import-o))
  (alias export $two-levels "o" (instance $two-levels-o))
  (export "member" (instance $member-o))
  (export "import" (instance $import-o))
  (export "two-levels" (instance $two-levels-o)))
