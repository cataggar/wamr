;; "poll" waits for three timers, of which only the second one is due.
;; "poll-nothing" passes an empty list, which has to trap.
(component
  (import "wasi:io/poll@0.2.6" (instance $poll
    (export "pollable" (type $P (sub resource)))
    (export "poll" (func (param "in" (list (borrow $P))) (result (list u32))))))
  (alias export $poll "pollable" (type $P))
  (import "wasi:clocks/monotonic-clock@0.2.6" (instance $clock
    (alias outer 1 $P (type $P'))
    (export "pollable" (type $Q (eq $P')))
    (export "subscribe-duration" (func (param "when" u64) (result (own $Q))))))
  (core module $L (memory (export "memory") 1)
    (func (export "realloc") (param i32 i32 i32 i32) (result i32) (i32.const 1024)))
  (core instance $l (instantiate $L))
  (alias core export $l "memory" (core memory $m))
  (alias core export $l "realloc" (core func $r))
  (core func $list (canon lower (func $poll "poll") (memory $m) (realloc $r)))
  (core func $sub (canon lower (func $clock "subscribe-duration")))
  (core module $M
    (import "l" "memory" (memory 1))
    (import "" "poll" (func $poll (param i32 i32 i32)))
    (import "" "sub" (func $sub (param i64) (result i32)))
    ;; 10 times the length of the result and its first element
    (func (export "poll") (result i32)
      (i32.store (i32.const 0) (call $sub (i64.const 60000000000)))
      (i32.store (i32.const 4) (call $sub (i64.const 0)))
      (i32.store (i32.const 8) (call $sub (i64.const 60000000000)))
      (call $poll (i32.const 0) (i32.const 3) (i32.const 64))
      (i32.add (i32.mul (i32.const 10) (i32.load (i32.const 68))) (i32.load (i32.load (i32.const 64)))))
    (func (export "poll-nothing") (result i32)
      (call $poll (i32.const 0) (i32.const 0) (i32.const 64))
      (i32.load (i32.const 68))))
  (core instance $i (instantiate $M (with "l" (instance $l)) (with "" (instance
    (export "poll" (func $list)) (export "sub" (func $sub))))))
  (func (export "poll") (result u32) (canon lift (core func $i "poll")))
  (func (export "poll-nothing") (result u32) (canon lift (core func $i "poll-nothing"))))
