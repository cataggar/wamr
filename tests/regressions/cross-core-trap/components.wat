;; Component $C calls functions of component $K through canon lift and lower. The
;; calls fail in the callee, in its post-return function, in the caller's realloc
;; and in the lift itself. $C sets "after" if it continues after the call.
(component
  (component $K
    (core module $A
      (memory (export "memory") 1)
      (data (i32.const 8) "hello")
      ;; Returned strings: "hello", and one that leaves the memory.
      (data (i32.const 32) "\08\00\00\00\05\00\00\00\ff\ff\00\00\05\00\00\00")
      (func (export "ok") (result i32) (i32.const 7))
      (func (export "div") (result i32) (i32.div_s (i32.const 1) (i32.const 0)))
      (func (export "post") (param i32) (unreachable))
      (func (export "string") (result i32) (i32.const 32))
      (func (export "bad string") (result i32) (i32.const 40)))
    (core instance $a (instantiate $A))
    (func $ok (result u32) (canon lift (core func $a "ok")))
    (func $div (result u32) (canon lift (core func $a "div")))
    (func $post (result u32) (canon lift (core func $a "ok") (post-return (func $a "post"))))
    (func $string (result string) (canon lift (core func $a "string") (memory $a "memory")))
    (func $bad (result string) (canon lift (core func $a "bad string") (memory $a "memory")))
    (instance $i
      (export "ok" (func $ok)) (export "div" (func $div)) (export "post" (func $post))
      (export "string" (func $string)) (export "bad-string" (func $bad)))
    (export "t:k/k" (instance $i)))
  (component $C
    (import "t:k/k" (instance $k
      (export "ok" (func (result u32))) (export "div" (func (result u32))) (export "post" (func (result u32)))
      (export "string" (func (result string))) (export "bad-string" (func (result string)))))
    (core module $M
      (memory (export "memory") 1)
      (func (export "realloc") (param i32 i32 i32 i32) (result i32) (unreachable)))
    (core instance $m (instantiate $M))
    (core func $ok (canon lower (func $k "ok")))
    (core func $div (canon lower (func $k "div")))
    (core func $post (canon lower (func $k "post")))
    (core func $string (canon lower (func $k "string") (memory $m "memory") (realloc (func $m "realloc"))))
    (core func $bad (canon lower (func $k "bad-string") (memory $m "memory") (realloc (func $m "realloc"))))
    (core module $B
      (import "k" "ok" (func $ok (result i32)))
      (import "k" "div" (func $div (result i32)))
      (import "k" "post" (func $post (result i32)))
      (import "k" "string" (func $string (param i32)))
      (import "k" "bad-string" (func $bad (param i32)))
      (global $after (export "after") (mut i32) (i32.const 0))
      (func $done (param i32) (result i32) (global.set $after (i32.const 1)) (local.get 0))
      (func (export "ok") (result i32) (call $done (call $ok)))
      (func (export "div") (result i32) (call $done (call $div)))
      (func (export "post") (result i32) (call $done (call $post)))
      (func (export "string") (result i32) (call $string (i32.const 16)) (call $done (i32.const 1)))
      (func (export "bad string") (result i32) (call $bad (i32.const 16)) (call $done (i32.const 1))))
    (core instance $b (instantiate $B (with "k" (instance
      (export "ok" (func $ok)) (export "div" (func $div)) (export "post" (func $post))
      (export "string" (func $string)) (export "bad-string" (func $bad))))))
    (func $l_ok (result u32) (canon lift (core func $b "ok")))
    (func $l_div (result u32) (canon lift (core func $b "div")))
    (func $l_post (result u32) (canon lift (core func $b "post")))
    (func $l_string (result u32) (canon lift (core func $b "string")))
    (func $l_bad (result u32) (canon lift (core func $b "bad string")))
    (instance $i
      (export "ok" (func $l_ok)) (export "div" (func $l_div)) (export "post" (func $l_post))
      (export "string" (func $l_string)) (export "bad-string" (func $l_bad)))
    (export "t:c/c" (instance $i)))
  (instance $k (instantiate $K))
  (instance $c (instantiate $C (with "t:k/k" (instance $k "t:k/k"))))
  (export "t:c/c" (instance $c "t:c/c"))
)
