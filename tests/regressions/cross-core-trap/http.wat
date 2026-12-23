;; The handler sends no response to the first request that an instance gets and
;; traps in $A at every later one.
(component
  (import "wasi:http/types@0.2.6" (instance $types
    (export "incoming-request" (type (sub resource)))
    (export "response-outparam" (type (sub resource)))))
  (alias export $types "incoming-request" (type $request))
  (alias export $types "response-outparam" (type $response))
  (core module $A
    (global $requests (mut i32) (i32.const 0))
    (func (export "count")
      (if (global.get $requests) (then (unreachable)))
      (global.set $requests (i32.const 1))))
  (core module $B
    (import "a" "count" (func $count))
    (func (export "handle") (param i32 i32) (call $count)))
  (core instance $a (instantiate $A))
  (core instance $b (instantiate $B (with "a" (instance $a))))
  (func $handle (param "request" (own $request)) (param "response-out" (own $response))
    (canon lift (core func $b "handle")))
  (instance $i (export "handle" (func $handle)))
  (export "wasi:http/incoming-handler@0.2.6" (instance $i)))
