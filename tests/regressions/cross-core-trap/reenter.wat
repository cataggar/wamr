;; Every guest function counts its call in "entered". A trap, a result that cannot
;; be lifted and a failing realloc of an import must each be the last call.
(component
  (import "t:h/h" (instance $h (export "strings" (func (result (list string))))))
  (core module $M
    (global $entered (export "entered") (mut i32) (i32.const 0))
    (memory (export "memory") 1)
    ;; A string that leaves the memory.
    (data (i32.const 8) "\ff\ff\00\00\05\00\00\00")
    (func $enter (global.set $entered (i32.add (global.get $entered) (i32.const 1))))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (call $enter) (i32.const 64))
    (func (export "bad realloc") (param i32 i32 i32 i32) (result i32) (call $enter) (unreachable))
    (func (export "ok") (result i32) (call $enter) (i32.const 7))
    (func (export "trap") (result i32) (call $enter) (unreachable))
    (func (export "bad string") (result i32) (call $enter) (i32.const 8)))
  (core instance $m (instantiate $M))
  (core func $strings (canon lower (func $h "strings") (memory $m "memory") (realloc (func $m "bad realloc"))))
  (core module $N
    (import "h" "strings" (func $strings (param i32)))
    (func (export "strings") (result i32) (call $strings (i32.const 32)) (i32.const 1)))
  (core instance $n (instantiate $N (with "h" (instance (export "strings" (func $strings))))))
  (func (export "ok") (result u32) (canon lift (core func $m "ok")))
  (func (export "trap") (result u32) (canon lift (core func $m "trap")))
  (func (export "strings") (result u32) (canon lift (core func $n "strings")))
  (func (export "bad-string") (result string) (canon lift (core func $m "bad string") (memory $m "memory")))
)
