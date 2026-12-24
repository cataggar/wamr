;; Imports that stay open next to imports that are linked. The interpreter used
;; to run function 0 of $A instead of the open one of $B, and to read an
;; uninitialized slot for the others.
(component
  (core module $A
    (memory (export "mem") 1)
    (tag $tag (export "tag") (param i32))
    (func (export "first") (result i32) (i32.const 1111))
    (func (export "ok") (result i32) (i32.const 5))
    (func (export "throw") (throw $tag (i32.const 6))))
  (core module $B
    (import "a" "ok" (func $ok (result i32)))
    (import "x" "missing" (func $missing (result i32)))
    (func (export "linked") (result i32) (call $ok))
    (func (export "open") (result i32) (call $missing)))
  (core module $C
    (import "a" "mem" (memory 1))
    (import "x" "missing" (func $missing (result i32)))
    (func (export "open") (result i32) (call $missing)))
  (core module $Tag
    (import "a" "tag" (tag $tag (param i32)))
    (import "a" "throw" (func $throw))
    (func (export "linked") (result i32)
      (block $caught (result i32)
        (try_table (result i32) (catch $tag $caught) (call $throw) (i32.const 0)))))
  (core module $NoMemory
    (import "a" "ok" (func $ok (result i32)))
    (import "x" "missing" (memory 1))
    (func (export "open") (result i32) (i32.load (i32.const 0))))
  (core module $NoTable
    (import "a" "ok" (func $ok (result i32)))
    (import "x" "missing" (table 1 funcref))
    (func (export "open") (result i32) (table.size 0)))
  (core module $NoGlobal
    (import "a" "ok" (func $ok (result i32)))
    (import "x" "missing" (global i32))
    (func (export "open") (result i32) (global.get 0)))
  (core module $NoTag
    (import "a" "ok" (func $ok (result i32)))
    (import "x" "missing" (tag (param i32)))
    (func (export "open") (result i32) (throw 0 (i32.const 1))))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B (with "a" (instance $a))))
  (core instance $c (instantiate $C (with "a" (instance $a))))
  (core instance $tag (instantiate $Tag (with "a" (instance $a))))
  (core instance $no-memory (instantiate $NoMemory (with "a" (instance $a))))
  (core instance $no-table (instantiate $NoTable (with "a" (instance $a))))
  (core instance $no-global (instantiate $NoGlobal (with "a" (instance $a))))
  (core instance $no-tag (instantiate $NoTag (with "a" (instance $a))))
  (func (export "linked") (result u32) (canon lift (core func $b "linked")))
  (func (export "open") (result u32) (canon lift (core func $b "open")))
  (func (export "open-memory") (result u32) (canon lift (core func $c "open")))
  (func (export "linked-tag") (result u32) (canon lift (core func $tag "linked")))
  (func (export "no-memory") (result u32) (canon lift (core func $no-memory "open")))
  (func (export "no-table") (result u32) (canon lift (core func $no-table "open")))
  (func (export "no-global") (result u32) (canon lift (core func $no-global "open")))
  (func (export "no-tag") (result u32) (canon lift (core func $no-tag "open"))))
