(module
  (import "wasi_snapshot_preview1" "fd_fdstat_set_flags"
    (func $set-flags (param i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "fd_read"
    (func $read (param i32 i32 i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "fd_write"
    (func $write (param i32 i32 i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "poll_oneoff"
    (func $poll (param i32 i32 i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "proc_exit"
    (func $exit (param i32)))
  (memory (export "memory") 2)

  (func (export "_start")
    (local $total i32)
    (local $errno i32)
    (local $n i32)
    (local $expected-ready i32)

    i32.const 0
    i32.const 65536
    i32.store
    i32.const 4
    i32.const 65536
    i32.store
    i32.const 24
    i32.const 1
    i32.store8
    i32.const 32
    i32.const 0
    i32.store
    i32.const 48
    i32.const 60
    i32.store
    i32.const 52
    i32.const 1
    i32.store
    i32.const 60
    i32.const 127
    i32.store8
    i32.const 80
    i32.const 1
    i32.store
    i32.const 88
    i64.const 10000000
    i64.store

    i32.const 0
    i32.const 4
    call $set-flags
    if
      i32.const 100
      call $exit
    end

    i32.const 0
    i32.const 0
    i32.const 1
    i32.const 8
    call $read
    local.set $errno
    local.get $errno
    i32.const 6
    i32.ne
    if
      i32.const 94
      call $exit
    end

    i32.const 1
    i32.const 48
    i32.const 1
    i32.const 56
    call $write
    if
      i32.const 96
      call $exit
    end
    i32.const 56
    i32.load
    i32.const 1
    i32.ne
    if
      i32.const 97
      call $exit
    end

    i32.const 16
    i32.const 128
    i32.const 1
    i32.const 192
    call $poll
    if
      i32.const 92
      call $exit
    end
    i32.const 192
    i32.load
    i32.const 1
    i32.ne
    if
      i32.const 93
      call $exit
    end
    i32.const 138
    i32.load8_u
    i32.const 1
    i32.ne
    if
      i32.const 98
      call $exit
    end
    i32.const 1
    local.set $expected-ready

    block $done
      loop $again
        local.get $total
        i32.const 1048576
        i32.ge_u
        br_if $done

        i32.const 0
        i32.const 0
        i32.const 1
        i32.const 8
        call $read
        local.tee $errno
        i32.eqz
        if
          i32.const 8
          i32.load
          local.tee $n
          i32.eqz
          if
            i32.const 90
            call $exit
          end
          local.get $total
          local.get $n
          i32.add
          local.set $total
          i32.const 0
          local.set $expected-ready
          br $again
        end

        local.get $errno
        i32.const 6
        i32.ne
        if
          local.get $errno
          call $exit
        end
        local.get $expected-ready
        if
          i32.const 91
          call $exit
        end

        i32.const 16
        i32.const 128
        i32.const 2
        i32.const 192
        call $poll
        if
          i32.const 92
          call $exit
        end
        i32.const 192
        i32.load
        i32.eqz
        if
          i32.const 93
          call $exit
        end

        i32.const 138
        i32.load8_u
        i32.const 1
        i32.eq
        i32.const 192
        i32.load
        i32.const 1
        i32.gt_u
        if (result i32)
          i32.const 170
          i32.load8_u
          i32.const 1
          i32.eq
        else
          i32.const 0
        end
        i32.or
        local.set $expected-ready
        br $again
      end
    end))
