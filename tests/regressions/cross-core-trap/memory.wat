;; Calls that take memory of the host for their arguments and results, for a test that
;; makes them many times and checks that the instance does not grow. $C uses UTF-16 and
;; passes a text of `n` units to the host ("h"), which uses UTF-8, and to $K, which uses
;; UTF-8 too and returns it in a tuple, and lends a handle of $K together with it.
;; `t:c/c/run` returns the number of units that came back.
(component
  (import "h" (instance $h (export "echo" (func (param "s" string) (result string)))))
  (component $K
    (type $R' (resource (rep i32)))
    (core func $new (canon resource.new $R'))
    (core module $M
      (import "" "new" (func $new (param i32) (result i32)))
      (memory (export "memory") 1)
      ;; Every text gets the same place.
      (func (export "realloc") (param i32 i32 i32 i32) (result i32) (i32.const 0x100))
      (func (export "make") (result i32) (call $new (i32.const 7)))
      ;; tuple<u32, option<string>> at 16: the length, then some(the text).
      (func (export "pair") (param $at i32) (param $len i32) (result i32)
        (i32.store (i32.const 16) (local.get $len))
        (i32.store8 (i32.const 20) (i32.const 1))
        (i32.store (i32.const 24) (local.get $at))
        (i32.store (i32.const 28) (local.get $len))
        (i32.const 16))
      (func (export "size") (param $r i32) (param $at i32) (param $len i32) (result i32)
        (i32.add (local.get $r) (local.get $len))))
    (core instance $m (instantiate $M (with "" (instance (export "new" (func $new))))))
    (alias core export $m "memory" (core memory $memory))
    (alias core export $m "realloc" (core func $realloc))
    (export $R "r" (type $R'))
    (func (export "make") (result (own $R)) (canon lift (core func $m "make")))
    (func (export "pair") (param "s" string) (result (tuple u32 (option string)))
      (canon lift (core func $m "pair") (memory $memory) (realloc $realloc)))
    (func (export "size") (param "r" (borrow $R)) (param "s" string) (result u32)
      (canon lift (core func $m "size") (memory $memory) (realloc $realloc))))
  (component $C
    (import "h" (instance $h (export "echo" (func (param "s" string) (result string)))))
    (import "k" (instance $k
      (export "r" (type $R (sub resource)))
      (export "make" (func (result (own $R))))
      (export "pair" (func (param "s" string) (result (tuple u32 (option string)))))
      (export "size" (func (param "r" (borrow $R)) (param "s" string) (result u32)))))
    (alias export $k "r" (type $R))
    (core module $Memory
      (memory (export "memory") 2)
      ;; Every result gets the same place.
      (func (export "realloc") (param i32 i32 i32 i32) (result i32) (i32.const 0x10000)))
    (core instance $memory (instantiate $Memory))
    (alias core export $memory "memory" (core memory $memory))
    (alias core export $memory "realloc" (core func $realloc))
    (core func $echo (canon lower (func $h "echo") (memory $memory) (realloc $realloc) string-encoding=utf16))
    (core func $pair (canon lower (func $k "pair") (memory $memory) (realloc $realloc) string-encoding=utf16))
    (core func $size (canon lower (func $k "size") (memory $memory) (realloc $realloc) string-encoding=utf16))
    (core func $make (canon lower (func $k "make")))
    (core func $drop (canon resource.drop $R))
    (core module $Main
      (import "m" "memory" (memory 2))
      (import "k" "echo" (func $echo (param i32 i32 i32)))
      (import "k" "pair" (func $pair (param i32 i32 i32)))
      (import "k" "size" (func $size (param i32 i32 i32) (result i32)))
      (import "k" "make" (func $make (result i32)))
      (import "k" "drop" (func $drop (param i32)))
      ;; `n` units of "a" from 256 on, then a call of the host (0), of $K with a result
      ;; that has the text in it (1), or of $K with a handle (2).
      (func (export "run") (param $n i32) (param $callee i32) (result i32) (local $i i32) (local $r i32)
        (loop $fill
          (if (i32.lt_u (local.get $i) (local.get $n)) (then
            (i32.store16 (i32.add (i32.const 0x100) (i32.shl (local.get $i) (i32.const 1))) (i32.const 0x61))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $fill))))
        (if (i32.eqz (local.get $callee)) (then
          (call $echo (i32.const 0x100) (local.get $n) (i32.const 0))
          (return (i32.load (i32.const 4)))))
        (if (i32.eq (local.get $callee) (i32.const 1)) (then
          (call $pair (i32.const 0x100) (local.get $n) (i32.const 0))
          (return (i32.load (i32.const 12)))))
        (local.set $r (call $make))
        (local.set $i (call $size (local.get $r) (i32.const 0x100) (local.get $n)))
        (call $drop (local.get $r))
        (i32.sub (local.get $i) (i32.const 7))))
    (core instance $main (instantiate $Main
      (with "m" (instance $memory))
      (with "k" (instance (export "echo" (func $echo)) (export "pair" (func $pair)) (export "size" (func $size))
        (export "make" (func $make)) (export "drop" (func $drop))))))
    (func $run (param "n" u32) (param "callee" u32) (result u32) (canon lift (core func $main "run")))
    (instance $i (export "run" (func $run)))
    (export "c" (instance $i)))
  (instance $k (instantiate $K))
  (instance $c (instantiate $C (with "h" (instance $h)) (with "k" (instance $k))))
  (alias export $c "c" (instance $c_c))
  (export "t:c/c" (instance $c_c)))
