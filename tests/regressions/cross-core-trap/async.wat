;; Async lifts that fail while no guest code runs: a callback code that does not
;; exist, a waitable set that does not exist, a wait that nothing can end, and a
;; task that exits without `task.return`.
(component
  (core func $set (canon waitable-set.new))
  (core func $return (canon task.return (result u32)))
  (core module $M
    (import "canon" "waitable-set.new" (func $set (result i32)))
    (import "canon" "task.return" (func $return (param i32)))
    (func (export "callback") (param i32 i32 i32) (result i32) (unreachable))
    (func (export "ok") (result i32) (i32.const 7))
    (func (export "returns") (result i32) (call $return (i32.const 7)) (i32.const 0))
    (func (export "code") (result i32) (i32.const 7))
    (func (export "set") (result i32) (i32.const 0x992))
    (func (export "wait") (result i32) (i32.or (i32.shl (call $set) (i32.const 4)) (i32.const 2)))
    (func (export "exit") (result i32) (i32.const 0)))
  (core instance $m (instantiate $M (with "canon" (instance
    (export "waitable-set.new" (func $set)) (export "task.return" (func $return))))))
  (func (export "ok") (result u32) (canon lift (core func $m "ok")))
  (func (export "returns") (result u32)
    (canon lift (core func $m "returns") async (callback (func $m "callback"))))
  (func (export "code") (result u32)
    (canon lift (core func $m "code") async (callback (func $m "callback"))))
  (func (export "set") (result u32)
    (canon lift (core func $m "set") async (callback (func $m "callback"))))
  (func (export "wait") (result u32)
    (canon lift (core func $m "wait") async (callback (func $m "callback"))))
  (func (export "exit") (result u32)
    (canon lift (core func $m "exit") async (callback (func $m "callback"))))
)
