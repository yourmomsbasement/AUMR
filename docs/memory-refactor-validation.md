# Memory refactor: implementation and validation

Branch: `codex/memory-refactor`, based on `0b99e2e`.
The supplied plan references an older `92c9b251` tree and a Windows path; changes
were applied to the current AUMR checkout instead.

## Implemented

- Always-on title ledger, layer gauges, release MEM panel and opted-in trace/
  reclaim tick. Heap counters avoid per-allocation map locking. Virtual commits
  use idempotent 4 KiB bitmaps; physical sections retain their existing commit
  deduplication. Working-set reporting excludes host caches and alias views,
  accounts for GPU-optimal allocation classes, and clamps remaining budget
  under pressure. `VICTORY_ACCURATE_WORKING_SET=0` restores process commit.
- One cached pressure controller and policy budgets for reusable uploads,
  scratch, snapshots, loose windows, submission retention and reclaim cooldown.
  Active/in-flight resources are not evicted to meet a pool budget.
- Split/coalesced property intervals and the GPU physical section/view/alias
  registry moved into `AddressTopology`. HLE section handles and lazy/soft
  materialization queues remain OS-operation state; they are not replaced by
  the diagnostic ledger. Trace alias groups come from the topology registry.
- A sparse two-level page directory with shared physical backing slots, write
  generations, leases and cooldown. Safe `OnceLock` publication replaces the
  proposed raw `AtomicPtr` directory. Addresses outside the console's 1 TiB
  range are conservatively dirty and never reclaimed.
- Generation-tagged restore slots, duplicate checking across recycled slots,
  a recycled lazy compressed block pool, zero-only live reclaim, batched
  residency queries, lifetime pins, kernel-I/O exclusion, free-time purging,
  one VEH dispatch chain and isolated LZ4 scratch storage.
- Atomic relay counters and a 4096-slot backing table. If cardinality exceeds
  capacity, reason totals remain exact and a visible overflow bucket records
  lost backing attribution. Real compare/merge/readback, texture conversion/
  aliasing, BVH copies and fence-settle sites supply telemetry.
- Optional GPU-only refresh uses exact changed-byte `MemoryPatch` runs; existing
  ordered `CopyBufferRegion` uploads apply those runs without widening to whole
  pages or dwords. This uses the existing copy prelude instead of a second
  compute dispatch system. Unchanged GPU bytes are preserved, including bytes
  in the same dword as a CPU edit.
- Strict GPU-only diagnostic read traps, with persistent alias protection,
  fail-stop VEH precedence and command-list reset/replay tracking.
- Compiled masked signatures, feature masks, allocation-free replacement guard
  evaluation, and structured trace v2 reports/candidate cost ranking. V1 JSON
  remains readable; `.log` candidates keep the historical parser.
- Audited async bugs fixed: canceled workers retain their result state and
  cannot complete a reused async block; queue termination waits for active
  callbacks and cancels only its own work on shared ports. Shader cache identity
  uses the translator's generated switch fingerprint.
- Clean checkouts build the four HLSL kernels via `DXC` into Cargo's `OUT_DIR`.
  Existing manually generated kernel assets remain supported.

## Checks executed in this workspace

- 32 portable `victory-memory` tests passed, including concurrent ledger/restore/
  relay and audit publication tests, alias guard expansion, v1/v2 JSON
  compatibility and partial-byte preservation.
- 16 tests against the actual async implementation passed under AddressSanitizer.
  The cancellation use-after-free reproduced on the original source and no
  longer reproduces on the branch. Queue wait/composite isolation regressions pass.
- Windows MSVC-target workspace checks passed for all targets with diagnostics
  off and on, with zero compiler warnings. DXC compiled all four HLSL kernels.
- `victory-memory` Windows-target Clippy passed with `-D warnings`, including
  the unsafe-block documentation lint.

## Gates deliberately left closed

No Windows game dump or RTX machine was available. The following are **not
verified**: native HLE/GPU tests, VEH execution, 150 s world stability, visual
captures, device-loss counts, PGO performance, or the proposed RAM reduction.
No measured frame-time or memory-saving claim is made.

`balanced` remains the default. `VICTORY_PAGE_STATE=1` currently performs the same
observational comparison as `shadow`; active skips remain disabled until zero
mismatches are demonstrated on the game. `VICTORY_REPLACE=0`, lazy readback and
GPU patch merge remain off by default. Live LZ4 reclamation stays unavailable.

`VICTORY_DMC_STRICT_AUDIT=1` now exercises the real GPU-only skip paths and
arms persistent `PAGE_NOACCESS` guards after submission-time CPU preparation,
before queue execution. It catches CPU reads (including safe-copy assembly),
writes and execution through registered title aliases and GPU whole-section
aliases. It is a fail-stop diagnostic, not an eager-readback reference mode.
The guard granularity is 64 KiB; adjacent bytes in the same page are also trapped.
`=0` disables audit recording/protection and preserves the normal runtime paths.

A violation writes `DMC STRICT AUDIT` to stderr and the Windows debug output,
with address, instruction pointer and operation, then exits with `0xE0444D43`.
Operations 0/1/8 mean read/write/execute. Operations 16/17/18 identify unsupported
mapping/protection changes, kernel destinations, and guard setup failures.
Windows has no write-only protection: CPU writes deliberately stop too. Guards
persist until process exit; free/protect/commit of guarded pages and subsequent
physical remapping stop rather than exposing stale bytes. Creating a new GPU
whole-section alias also stops once guards are active. Busy mapping/kernel-I/O
exclusion, registry exhaustion or OS protection failure stops before submission.
These diagnostic stops are not evidence of an unmediated guest read; only a
read fault with a guest instruction address establishes that finding. Host reads
may also fault and must be distinguished by their instruction addresses.

Portable tests cover range boundaries/overflow, bounded registry capacity,
concurrent publication and partial/soft/whole alias expansion. Windows subprocess
tests cover reads, writes, safe-copy precedence, kernel preflight, remapping,
protection rejection, failed arming and preservation of guards by write-watch.
Those subprocess tests are cross-compiled here but have **not run on Windows**.
On Windows, run `cargo test -p victory-gpu strict_audit_ -- --nocapture` before
the game audit. Run the game separately with strict mode plus either
`VICTORY_LAZY_READBACK=1` or `VICTORY_GPU_PATCH_MERGE=1`, recording the first stop.
Use strict mode off and eager coherency for the visual/performance reference.
Optional diff-based patches cannot distinguish a CPU store of the same value
as its previous snapshot; workloads needing that distinction must retain eager
coherency.

The flat backing directory retains allocated metadata for process lifetime.
The recycled compressed payload does not exhaust after repeated restores, but
allocated slab blocks are retained for reuse. Policy budgets bound idle storage;
they do not impose hard limits on live guest allocations.

## Reproduce portable checks

Use the repository's pinned Rust toolchain from the repository root:

```sh
cargo test -p victory-memory --locked
rustc --edition=2024 --test tests/portable-xasync.rs -o /tmp/aumr-xasync-tests
/tmp/aumr-xasync-tests
```

The async harness compiles the actual implementation and stubs only its COM
registration types. It does not simulate Windows I/O or GPU behavior. An optional
AddressSanitizer run requires a toolchain supporting `-Zsanitizer=address`:

```sh
RUSTC_BOOTSTRAP=1 rustc --edition=2024 --test -g -Zsanitizer=address \
  tests/portable-xasync.rs -o /tmp/aumr-xasync-asan
ASAN_OPTIONS=detect_leaks=0 /tmp/aumr-xasync-asan
```

## Windows build and runtime gate

Run from a Visual Studio developer PowerShell with the Windows SDK and DXC.
Set `DXC` to its executable if it is not on PATH:

```powershell
$env:DXC = 'C:\path\to\dxc.exe'
cargo check --workspace --all-targets --locked
cargo check --workspace --all-targets --features diagnostics --locked
cargo clippy -p victory-memory --all-targets --locked -- -D warnings
cargo test -p victory-memory -p victory-hle -p victory-gpu --locked
cargo build --release -p victory --locked
cargo build --profile diag -p victory --features diagnostics --locked
```

Linux cross-checks use `--target x86_64-pc-windows-msvc`; the audit environment
used Microsoft's Linux DXC 1.8.2407 and `CARGO_FEATURE_PURE=1` to avoid requiring
MSVC's `ml64.exe` for BLAKE3's build script. This checks Rust/HLSL compilation,
not Windows linking or execution. The portable BLAKE3 override is not a release
configuration change.

For each of `balanced`, `low-memory`, `extreme-low-memory`, run paired sessions
with `VICTORY_RECLAIM=0` and `1`, preserving the same title/save, driver, shader
cache, console mode and PGO build. Example (replace the title path):

```powershell
$env:VICTORY_MEM_POLICY = 'low-memory'
$env:VICTORY_RECLAIM = '1'
$env:VICTORY_PAGE_STATE = 'shadow'
$env:VICTORY_LAZY_READBACK = '0'
$env:VICTORY_GPU_PATCH_MERGE = '0'
$env:VICTORY_REPLACE = '0'
$env:VICTORY_MEMORY_TRACE = "$PWD\memory-low-on.json"
$env:VICTORY_FRAME_INTERVAL_US = '1000'
$env:VICTORY_EXIT_AFTER_S = '150'
$env:VICTORY_CAPTURE_WORLD = '1'
.\target\release\victory.exe run 'D:\game\game_scarlett_master.exe' --execute --console series-s
.\target\release\victory.exe memreport .\memory-low-on.json --timeline --aliases
.\target\release\victory.exe memreport .\memory-low-on.json --candidates
```

Archive each run's log, trace and captures before the next run. Require zero
D3D12 device losses, restore recursion aborts, kernel-read `ERROR_NOACCESS` loops,
and page-state mismatches. Review at least 200 world captures for flashes,
blowouts, ghosting and tile artifacts. Compare paired median frame time and
private/working-set peaks; the plan's 25.7 ms and 18–20 GiB figures are targets,
not results from this branch. Validate lazy/patch paths separately, with eager
coherency as the reference, before using them for normal gameplay.
