# On-stack replacement in the x86_64 tiered JIT

Tier-1 promotion (#1138) replaces a function's entry point, so it only helps later calls. A program that spends its life in one long call, such as a benchmark's `_start` or a batch job's main loop, stayed in Tier-0 baseline code until that call returned. On-stack replacement (OSR) lets the running activation continue in optimized code from a loop header.

OSR exists only where the baseline tier does: x86_64, `-Djit=true`, `WAMR_JIT_TIER=tiered` (the default), and modules without imported or exported tables.

## Switch

| `WAMR_JIT_OSR` | Effect |
|---|---|
| unset, `on`, `1`, `true` | on |
| `off`, `0`, `false`, empty | off: the pre-OSR shared hotness counter at outermost loop headers |
| `force` | testing aid: every activation blocks at its `WAMR_JIT_TIER1_THRESHOLD`-th loop header until the variant is compiled, then transfers unless it is too deep (see [Native stack](#native-stack)); whole functions are never promoted |

Values are case-insensitive. Anything else prints a warning and means the default.

## Pieces

| File | Role |
|---|---|
| `src/compiler/baseline/x86_64_osr.zig` | loop-header countdown, out-of-line poll, transfer thunk |
| `src/compiler/baseline/osr_entry.zig` | rewrites "resume at loop L" into an ordinary Wasm function |
| `src/component/jit_tiering.zig` | compiles that function with the unmodified SSA `.full` pipeline |
| `src/runtime/aot/osr.zig` | policy, variant table, worker job |

## Loop headers

Every baseline loop header, at any depth, executes `sub r14d, 1; jle poll`. `r14` is reserved in functions that contain a loop; everything else about the poll is out of line. The countdown belongs to the activation, so threads running the same function do not share a cache line, and only an activation that really loops for a long time pays for a poll.

`osr.poll` runs on the guest thread. The first poll, at the hotness threshold, marks the function so that its *next call* requests Tier-1: whole-function code cannot help the current activation, and a function that is never called again is never compiled as a whole. The second poll, about a thousand headers later, requests a variant for the header that happened to be polled, which is most likely the innermost hot loop. If Tier-1 is already on its way the activation has to run about 32 times longer first. While a compile is pending, and when an activation is polled at a header without a variant, baseline code simply continues; after eight such polls another variant is requested, up to four per function.

## State-transfer contract

At a loop header the baseline compiler has flushed every deferred value, so the frame holds the complete Wasm state:

- local `i` at `FrameLayout.localOffset(i)`;
- operand-stack entry `k`, including the loop's parameters, at `FrameLayout.stackSlotOffset(k)`;
- the caller's hidden return pointer at `hrpSaveOffset()`.

Globals, memory contents and tables are never cached by baseline code. `rbx` is the `VmCtx`, `rbp` the frame, `rsp` is 16-byte aligned, and no other register is live.

A non-zero poll result is the address of a thunk entered in exactly that state. The thunk loads each slot at the width of its type (so 32-bit values arrive zero-extended), passes all locals and then all operand-stack entries using the normal Wasm calling convention (which carries floats in general-purpose registers and stack slots, wherever optimized code keeps them later), calls the OSR function, unwinds the *baseline* frame and returns to the original caller with `rax` untouched.

The baseline frame is therefore kept until the optimized continuation returns. That costs stack (see below) and buys a lot: there is no transfer buffer to share between threads or recursive activations, stack arguments and the hidden return pointer stay valid, and Win64 shadow space needs no special case. Traps and cancellation unwind with `longjmp` and never see the difference.

## Native stack

An activation that transfers holds its baseline frame and the stack arguments (each under 4 KiB) on top of the optimized frame. A recursive function whose every activation transfers would therefore reach a much smaller depth than in baseline code.

Checking that each transfer fits does not prevent this: the outer activations would use up the space that the inner ones still need for their baseline frames. Instead, a transfer must fit, with its arguments and optimized frame, into the top eighth of the stack below the shallowest activation that polled on the thread. Anything polled after a transfer is deeper than it, so all live transfers share that one eighth, and together they add at most that much. An activation too deep to transfer stays in baseline code and stops polling.

The other seven eighths lie below every continuation when it starts. Its prologue does not probe the stack, but it cannot step over the guard page. Windows also needs each new page touched in order, so there a transfer that takes 3584 bytes or more is declined.

The stack bounds come from the system the first time a thread wants to transfer. Without them (for example, no `/proc` in a static Linux build) OSR stays in baseline code.

This limits only what OSR adds. A stack overflow in guest code is still fatal. Promotion to Tier-1 does not bring it closer for small recursive functions, whose optimized frames are smaller than their baseline ones.

## Continuations

The OSR function is synthesized as Wasm bytecode, not as IR, so the frontend, optimizer and register allocator need no notion of a second entry point. Its parameters are all locals (keeping their indices) followed by the operand stack. Enclosing blocks and `if` arms are reopened as blocks. Each enclosing loop is peeled: the rest of its current iteration runs in a private copy, whose back edge leads to the untouched original loop:

```
loop $out                block $exit
  A                        block $restart
  loop $in B end             <operand stack>
  C  (br $out)               loop $in B end
end                          C  (br $restart)
D                            br $exit
                           end
                           loop $out A loop $in B end C end
                         end
                         D
```

Every loop keeps a single entry, so loop optimizations apply as usual. A continuation larger than 16 KiB + 4 × the function is declined.

The frame description comes from re-running the baseline compiler with `osr_capture`, which stops the two from disagreeing about the layout and costs nothing for functions that never get hot.

## Publication and lifetime

Baseline code is never patched and holds no OSR addresses; an activation learns one only as the result of its own poll. Variants are guarded by `TieringState.queue_mutex`, compiled on the tiering worker (ahead of queued Tier-1 jobs), counted against `JitCodeCache`, and unmapped in `TieringState.deinit` after the worker has been joined. Any failure (budget, unsupported or oversized continuation, invalid optimized IR, shutdown) marks the variant failed and baseline code keeps running. Invalid IR means a use that its definition does not dominate. `def_dominance.zig` looks for one after the last optimizer pass but before phis become parallel copies, because those define loop variables more than once.

A funcref can carry code into another instance, where it runs with a foreign `VmCtx`. The poll helper checks that its caller's return address lies in this instance's code before it trusts the function and loop indices.

## Known limits

- Functions the baseline compiler refuses (SIMD, tail calls, exception operations, typed references, memory64, shared memory, frames of 3584 bytes or more) start in fully optimized code and never poll.
- Variants are per instance, like Tier-1 code.
- There is one worker, so an OSR request waits for a compile already in progress.
- There is no deoptimization. OSR is one-way, and so is Tier-1.
