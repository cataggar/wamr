;; Interfaces that have only types, and nothing provides them. One exports a record that the
;; component uses in an export, one, as WIT `use` encodes it, the resource of another interface,
;; two export instances with only types, one of them through an outer alias, and one is empty. A
;; nested component gets one of them with `with`, as composed components do, passes it on to its
;; own child and exports it again. Another one declares its import with an outer alias.
(component
  (import "test:types/records" (instance $records
    (type $record (record (field "value" u32)))
    (export "record" (type (eq $record)))))
  (alias export $records "record" (type $record))
  (import "wasi:io/error@0.2.6" (instance $error
    (export "error" (type (sub resource)))))
  (alias export $error "error" (type $error-type))
  (import "test:types/uses" (instance
    (alias outer 1 $error-type (type $error-type))
    (export "error" (type (eq $error-type)))))
  (import "test:types/nested" (instance
    (type $inner (instance
      (type $record (record (field "value" u32)))
      (export "record" (type (eq $record)))))
    (export "inner" (instance (type $inner)))))
  (import "test:types/mixed" (instance
    (type $record (record (field "value" u32)))
    (export "record" (type (eq $record)))
    (type $inner (instance))
    (export "inner" (instance (type $inner)))))
  (type $records-type (instance
    (type $record (record (field "value" u32)))
    (export "record" (type (eq $record)))))
  (import "test:types/outer" (instance
    (alias outer 1 $records-type (type))
    (export "inner" (instance (type 0)))))
  (import "test:types/empty" (instance))
  (component $child
    (import "test:types/records" (instance $records
      (type $record (record (field "value" u32)))
      (export "record" (type (eq $record)))))
    (component $grandchild
      (import "test:types/records" (instance
        (type $record (record (field "value" u32)))
        (export "record" (type (eq $record))))))
    (instance (instantiate $grandchild (with "test:types/records" (instance $records))))
    (export "records" (instance $records)))
  (component $aliasing-child
    (alias outer 1 $records-type (type $records-type))
    (import "test:types/records" (instance (type $records-type))))
  (instance (instantiate $aliasing-child (with "test:types/records" (instance $records))))
  (instance $child-instance (instantiate $child (with "test:types/records" (instance $records))))
  (export "child" (instance $child-instance))
  (export "records" (instance $records))
  (core module $M
    (func (export "run") (result i32) (i32.const 0))
    (func (export "take") (param i32)))
  (core instance $m (instantiate $M))
  (func $run (result (result)) (canon lift (core func $m "run")))
  (func $take (param "record" $record) (canon lift (core func $m "take")))
  (instance $run-instance (export "run" (func $run)))
  (export "wasi:cli/run@0.2.6" (instance $run-instance))
  (export "take" (func $take)))
