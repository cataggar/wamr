;; One start function acquires stdout and succeeds; a later one traps. A failed
;; serve instance must release the first function's output-stream resource before
;; destroying the component instance.
(component
  (import "wasi:io/streams@0.2.6" (instance $streams
    (export "output-stream" (type $out (sub resource)))))
  (alias export $streams "output-stream" (type $out))
  (import "wasi:cli/stdout@0.2.6" (instance $stdout
    (alias outer 1 $out (type $out'))
    (export "output-stream" (type $out'' (eq $out')))
    (export "get-stdout" (func (result (own $out''))))))
  (core func $get-stdout (canon lower (func $stdout "get-stdout")))
  (core module $Acquire
    (import "h" "get-stdout" (func $get-stdout (result i32)))
    (func $start
      (drop (call $get-stdout)))
    (start $start))
  (core instance (instantiate $Acquire
    (with "h" (instance
      (export "get-stdout" (func $get-stdout))))))
  (core module $Trap
    (func $start unreachable)
    (start $start))
  (core instance (instantiate $Trap)))
