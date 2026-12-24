;; A thread of $K that is ready when "text" returns overwrites the string, so that it is
;; no longer UTF-8. $C returns 7 if it got the string as it was when "text" returned.
;; Needs wasm-tools 1.264.
(component
  (component $K
    (core module $Shim ;; $M needs `thread.new-indirect`, which needs the table of $M
      (table (export "table") 1 1 funcref)
      (func (export "new") (param i32 i32) (result i32)
        (call_indirect (param i32 i32) (result i32) (local.get 0) (local.get 1) (i32.const 0))))
    (core module $Fixup
      (import "" "new" (func $new (param i32 i32) (result i32)))
      (import "" "table" (table 1 1 funcref))
      (elem (i32.const 0) func $new))
    (core instance $shim (instantiate $Shim))
    (core func $later (canon thread.resume-later))
    (core module $M
      (import "thread" "new" (func $new (param i32 i32) (result i32)))
      (import "thread" "later" (func $later (param i32)))
      (memory (export "memory") 1)
      (table (export "table") 1 1 funcref)
      (elem (i32.const 0) func $overwrite)
      (data (i32.const 8) "\40\00\00\00\05\00\00\00")
      (data (i32.const 64) "hello")
      (func $overwrite (param i32) (i32.store8 (i32.const 64) (i32.const 0xff)))
      (func (export "text") (result i32)
        (call $later (call $new (i32.const 0) (i32.const 0)))
        (i32.const 8)))
    (core instance $m (instantiate $M (with "thread" (instance
      (export "new" (func $shim "new")) (export "later" (func $later))))))
    (core type $start (func (param i32)))
    (alias core export $m "table" (core table $table))
    (core func $new (canon thread.new-indirect $start $table))
    (core instance (instantiate $Fixup (with "" (instance
      (export "new" (func $new)) (export "table" (table $shim "table"))))))
    (alias core export $m "memory" (core memory $memory))
    (func (export "text") (result string) (canon lift (core func $m "text") (memory $memory))))
  (component $C
    (import "text" (func $string (result string)))
    (core module $Memory
      (memory (export "memory") 1)
      (global $next (mut i32) (i32.const 1024))
      (func (export "realloc") (param i32 i32 i32 i32) (result i32)
        (global.get $next)
        (global.set $next (i32.add (global.get $next) (i32.const 64)))))
    (core instance $m (instantiate $Memory))
    (alias core export $m "memory" (core memory $memory))
    (alias core export $m "realloc" (core func $realloc))
    (core func $string' (canon lower (func $string) (memory $memory) (realloc $realloc)))
    (core module $Main
      (import "m" "memory" (memory 1))
      (import "k" "text" (func $string (param i32)))
      (func (export "text") (result i32)
        (call $string (i32.const 0))
        (i32.mul (i32.const 7)
          (i32.and (i32.eq (i32.load offset=4 (i32.const 0)) (i32.const 5))
            (i64.eq (i64.load (i32.load (i32.const 0))) (i64.const 0x6f6c6c6568))))))
    (core instance $main (instantiate $Main
      (with "m" (instance $m)) (with "k" (instance (export "text" (func $string'))))))
    (func $a (result u32) (canon lift (core func $main "text")))
    (instance (export "t:c/c") (export "text" (func $a))))
  (instance $k (instantiate $K))
  (instance $c (instantiate $C (with "text" (func $k "text"))))
  (export "t:c/c" (instance $c "t:c/c")))
