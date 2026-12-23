;; A second thread divides by zero: while the first one waits for it in "waits", and
;; after the first one has returned in "leaves". Needs wasm-tools 1.264.
(component
  (core module $Shim ;; $M needs `thread.new-indirect`, which needs the table of $M
    (table (export "table") 1 1 funcref)
    (func (export "new") (param i32 i32) (result i32)
      (call_indirect (param i32 i32) (result i32) (local.get 0) (local.get 1) (i32.const 0))))
  (core module $Fixup
    (import "" "new" (func $new (param i32 i32) (result i32)))
    (import "" "table" (table 1 1 funcref))
    (elem (i32.const 0) func $new))
  (core instance $shim (instantiate $Shim))
  (core func $resume (canon thread.suspend-then-resume))
  (core func $later (canon thread.resume-later))
  (core func $return (canon task.return (result u32)))
  (core module $M
    (import "thread" "new" (func $new (param i32 i32) (result i32)))
    (import "thread" "resume" (func $resume (param i32) (result i32)))
    (import "thread" "later" (func $later (param i32)))
    (import "thread" "return" (func $return (param i32)))
    (table (export "table") 1 1 funcref)
    (elem (i32.const 0) func $divide)
    (func $divide (param i32) (drop (i32.div_s (i32.const 1) (local.get 0))))
    (func (export "ok") (result i32) (i32.const 7))
    (func (export "waits")
      (drop (call $resume (call $new (i32.const 0) (i32.const 0)))) (call $return (i32.const 1)))
    (func (export "leaves")
      (call $later (call $new (i32.const 0) (i32.const 0))) (call $return (i32.const 1))))
  (core instance $m (instantiate $M (with "thread" (instance
    (export "new" (func $shim "new")) (export "resume" (func $resume))
    (export "later" (func $later)) (export "return" (func $return))))))
  (core type $start (func (param i32)))
  (alias core export $m "table" (core table $table))
  (core func $new (canon thread.new-indirect $start $table))
  (core instance (instantiate $Fixup (with "" (instance
    (export "new" (func $new)) (export "table" (table $shim "table"))))))
  (func (export "ok") (result u32) (canon lift (core func $m "ok")))
  (func (export "waits") async (result u32) (canon lift (core func $m "waits") async))
  (func (export "leaves") async (result u32) (canon lift (core func $m "leaves") async)))
