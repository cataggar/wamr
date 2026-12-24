(module
  (global $int i32 (i32.const -7))
  (global $float f64 (f64.const 1.5))
  (global $copy f64 (global.get $float))
  (global $single (mut f32) (f32.const 0.5))
  (global $sum i64 (i64.add (i64.const 40) (i64.const 2)))
  (global $twice (mut i32) (i32.mul (global.get $int) (i32.const 2)))
  (type $value_type (func (result i32)))
  (table 4 8 funcref)
  (func $value (type $value_type) i32.const 42)
  (elem (i32.const 0) funcref (ref.func $value) (ref.null func))
  (elem $passive funcref (ref.null func) (ref.func $value))
  (func (export "is_null") (param i32) (result i32)
    local.get 0
    table.get 0
    ref.is_null)
  (func (export "indirect") (param i32) (result i32)
    local.get 0
    call_indirect (type $value_type))
  (func (export "init") (param i32 i32 i32)
    local.get 0
    local.get 1
    local.get 2
    table.init $passive)
  (func (export "drop") elem.drop $passive))
