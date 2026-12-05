# AUMR Progress Statement

**Current HEAD:** `8203a5f9` (branch `work/victory-memory` / `main`)  
**Reference Test Hardware:** AMD Ryzen 7 9800X3D (8 physical Zen 5 cores, SMT off) · NVIDIA GeForce RTX 5070 Ti (16 GB VRAM) · Windows 11  
**Verification Standard:** Every kept change requires passing unit tests, paired A/B benchmarks, zero D3D12 device losses, and visual frame capture verification (`VICTORY_CAPTURE_WORLD=1`) confirming zero rendering artifacts.

---

## Recent Engineering Milestones

### 1. `victory-submit` CPU Pipeline Reduction (`21.5 ms → 17.1 ms`, min `14.1 ms`)
- **Lock-free `refresh_front` & AVX2 `take_landed`** (`763bcb28`): Replaced mutex-guarded span queues with lock-free work stealing and single-pass AVX2 diff/landing.
- **Lock-free `card_dirty` & deduplicated compare binds** (`e850fc5f`): Raised parallel `card_dirty` threshold (`4 → 16`) with lock-free per-shadow slots (`card_front` `-18%` to `-54%`) and deduplicated consecutive same-shadow SRV/UAV binds in `card_record_compare`.
- **Fast `merge_under_writes` (`stale_batch`)** (`551b68c4`): Added O(|written|) / two-pointer `stale_pages_in_fast`, lock-free per-page run collection with a single sorted `card_changed_runs` lock after `each_under` (coalescing cross-page runs), and lazy `word_runs_avx2` allocation. Cut `stale_batch` from `2.50–3.31 ms` to **`0.70–1.73 ms`** (`-43%` to `-61%`).
- **Zero-refcount & bitset `card_take_steps`** (`551b68c4`): Compacted `fills` via `Does::Fill.fill_idx` + `.take()`, interned unique `Arc<Shadow>` instances into a tiny `Vec` indexed by `u32` (eliminating ~11,500 atomic refcount ops/frame), and replaced `Taken`'s `HashSet` with compact per-list bitsets (`list_bits()`). Cut `card_take_steps` from `2.17–2.73 ms` to **`1.35–1.61 ms`** (`-41%` to `-49%`).

### 2. Visual Correctness Fix — Texture UAV Readiness (`dff8ca8d`)
- **Root cause:** `is_texture_view(&view)` returned `false` for `View::Unordered` texture UAVs (`RWTexture2D`/`RWTexture3D`), allowing entry-cache paths to treat texture UAVs as pure buffers and skip `texture_written`, `twin_use`, and `ensure_state(UNORDERED_ACCESS)`. This produced screen-space tile boxes and temporal ghosting.
- **Fix:** Added `is_pure_buffer_view(&view)` and gated all entry-cache paths so texture UAVs always flow through `readable_texture`.
- **Verification:** Verified across 200+ captured 3D world frames per build with automated luminance-flash scanning (**0 single-frame flashes, 0 blowouts, 0 device losses**) and direct visual inspection.

### 3. Descriptor Binding & Command-List Recording (`bf6b90bc`, `39ab87aa`)
- **Shared-read `Resource.host.made` (`RwLock`) + `hosted_pair()`:** Eliminated exclusive `Mutex` contention across concurrent render threads when looking up shared textures.
- **Single-lookup `readable_texture` + `AddressHash` `HostList::states`:** Reduced `hosted()` lookups from 3× to 1× per texture SRV, skipped `twin_use` on the ~99.7% of textures without colour twins, and replaced SipHash in `HostList::states` with `AddressHash`.
- **Direct-table view caching (`DirectReady`):** Cached resolved texture views across list epoch bumps and cached pure-buffer direct UAVs (while keeping texture UAVs on the full path), cutting `tables: direct entries` by **-16% to -27%** (`14.29–16.35 ms → 11.92 ms` on matched slices) and `tables: made before, entries looked at again` by **-8% to -10%**.
- **Skip `ListViews` invalidation on idle eviction + probe-order hint (`39ab87aa`):** Marked `let_go_idle`-evicted textures (which already proved `Arc::strong_count == 1` and `references == 1`) so `HostTexture::drop` no longer nukes all 8,192 thread-local cached views across worker threads, added a `last_buf` probe-order hint in `make_listed_with`, and cached `kept_raw` on `ListView`. Cut `listed: lookup` by **-14.9%** (`26.07 → 22.44 ms` on matched slices) and pushed non-PGO in-game median to **`32.85 ms` (`30.4 FPS`)**.

### 4. Warning-Free Workspace & Hot-Path Cleanup (`92c9b251`, `c310a348`)
- Fixed all 22 release warnings and 2 diagnostic-profile warnings (`fetch_update` → `try_update`, `drop` on `Copy`, and diagnostic-only dead-code annotations) across `victory-gpu` and `victory-hle` — workspace builds with **0 warnings** in both `--release` and `diag`.
- Pruned superseded legacy fallback branches (`!fast_send`, `!one_lookup`, `!fast_landed`, `!fast_card_steps`, `!cache_entries`, `!VICTORY_CACHE_LIST_BUF_COPY`) and removed redundant launcher scripts and dead code.

### 5. Five P0 Memory, Reclamation, VEH & Ledger Fixes (`31a55d81`)
- **Release-build reclamation & ledger:** Removed `#[cfg(feature = "diagnostics")]` gating from `residency::update_memory_ledger()` and `xmem.rs` ledger recording calls so Phase 5 cold-page reclamation and layer gauges run in `--release` and PGO builds (live-verified: **33,400 cold zero pages reclaimed / 2,087 MiB saved**, **8,427 pages restored** on demand in `--release` with `VICTORY_MEM_POLICY=extreme-low-memory`).
- **Kernel I/O hang fix:** Added `ensure_committed_if_reclaimed()` to `watch::kernel_writing()` so kernel `ReadFile` / DirectStorage writes into reclaimed pages re-commit first instead of returning `ERROR_NOACCESS` (998).
- **`RestoreTable` safety & slab reuse:** Added `purge_range()` before `VirtualFree` (`title_virtual_free` & `XMemFree`) so recycled VAs never match stale slots, fixed `store_page()` to scan the full probe chain before claiming a tombstone (preventing duplicate entries), and replaced the append-only `slab_cursor` with a lock-free bitmap of reusable 48 KiB blocks.
- **VEH stack frame, deterministic ordering, and tear-free restore:** Eliminated the 48 KiB stack frame on every process fault via zero-scratch `try_begin_restore()` + cold `#[inline(never)]` `restore_lz4_page()` (which decompresses off-page before committing); `KIND_ZERO` commits atomically with `target_protect` in one syscall; unified VEH dispatch inside `watch::on_write` in deterministic order (`soft.fault` → Phase 5 restore → write-guard → `safecopy` fail).
- **Exact sub-range commit tracking & title-only working set:** Added disjoint interval tracking (`record_commit_range` / `record_decommit_range`) in `Ledger` keyed by containing reservation, and updated `XMemGetWorkingSetStatistics` to report title-only committed bytes (`7,184 MB / 7,776 MB` Series S) instead of whole-process `PagefileUsage` (~24–27 GiB).

### 6. `victory-submit` Critical-Path Batching, Card-Memory & Lock-Free Write-Faults (`8a861408`, `bd90078d`, `48f9aafd`)
- **`VICTORY_BATCH_GUARD_CLEAN`, `VICTORY_BATCH_TAKE_LANDED`, and zero-alloc `SoftViews::has_soft` (`8a861408`):** Batch-filtered clean guarded intervals under one `GUARDS.lock()` in `query_guarded_ranges`, batched per-run `has_soft` / `ECHO` / `card_changed_runs` in `Shadow::take_landed`, and added a zero-allocation `SoftViews::has_soft` overlap check for `diff_copy_mapped`. Paired A/B cut non-PGO in-game median `35.00 → 33.45 ms` (`-4.4%`) and `prep_med` `17.65 → 16.35 ms` (`-7.4%`).
- **Landing-thread card list pre-reset & fast `send::take` (`bd90078d`):** Pre-reset finished `sync` and `check` D3D12 command lists on the background landing thread (`card_done`), added single-pass short-run extraction and a `< 128 KiB` inline fast path in `send::take`, skipped the redundant `SEND_COPIES` loop when `own.is_some()`, and batched `CARD_PASSES` atomics. Paired A/B cut `send_own_record` `-30.0%` (`0.667 → 0.467 ms`), `card_record_compare` `-26.0%` (`0.327 → 0.242 ms`), `send_copies` `-90.0%`, and hit a non-PGO in-game best of `25.20 ms` (`39.7 FPS`).
- **Lock-free write-fault opening & `protect_here` coalescing (`48f9aafd`):** Enabled `VICTORY_FAULT_UNLOCKED` by default (opening guarded write faults lock-free without contending on `GUARDS.lock()`) and coalesced contiguous non-soft page runs in `watch::protect_here()` into single `VirtualProtect` calls (`VICTORY_COALESCE_PROTECT_HERE`). Cut write-fault `GUARDS.lock()` waits by **`-99.4%`** (`432 / 38.15 ms → 2 / 0.23 ms`), cut `victory-submit` guard waits by **`-80%` to `-97%`** (`3.9–25.8 ms → 0.5–0.8 ms`), dropped `frame_ms_p99` **`-11.3%`** (`65.2 → 57.8 ms`), and set a new non-PGO best of **`25.10 ms` (`39.8 FPS`)**.

### 7. ReBAR `GPU_UPLOAD`, Persistent Specialized PSO Cache, GPU Texture Detiler & D3D12 Tiled Pool (`dfedaaae`..`4ace84ab`)
- **ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` defaults, persistent specialized PSO cache, & 0-RAM shader spool (`dfedaaae`):**
  - Enabled `VICTORY_WC_BAR` and `VICTORY_WINDOWS_BAR_MB=512` by default on ReBAR GPUs (auto-falling back on non-ReBAR GPUs), cutting `copies_med` `-16.9%` and `prep_med` `-13.7%`.
  - Persisted `VICTORY_SPECIALIZE` guard keys + DXIL to `<cache>/pipelines/specialize/<hash>.spec` and integrated compiled SASS PSOs into `ID3D12PipelineLibrary1` (**11/11 dispatch-#1 cache hits**; 5 large compute PSOs load in **33 ms total** vs. 5.5 s cold).
  - Upgraded `SHADERS` from `Mutex` to `RwLock` and added a lock-free `FILE_FLAG_DELETE_ON_CLOSE` shader container spool (`VICTORY_SHADER_SPOOL`), dropping ~189 MB of unused shader containers to 0 MB private heap RAM (`-1.44 GB` peak private commit combined with ReBAR).
- **Background prelude command-list pre-reset (`db40db96`):** Added `VICTORY_PRERESET_PRELUDE` to pre-reset `HostList::prelude` on the background recycle thread inside `HostList::reset()`, and lowered parallel prelude recording threshold from `>= 4` to `>= 2`.
- **Partial-mip dirty detiling & live async-compute GPU 2D texture detiler (`a9797536`, `c6076e8c`):**
  - Added `Layout::subresource_range(mip, slice)` and `VICTORY_PARTIAL_DETILE` so DirectStorage / guarded page updates only detile affected `(mip, slice)` subresources.
  - Authored and compiled `detile_2d.hlsl` (`cs_6_0`, 1B/2B/4B/8B/16B elements, mip tails, 2D arrays; verified 100% bit-for-bit exact on RTX 5070 Ti) and wired it into live `Staging` uploads (`VICTORY_GPU_DETILE`) via ReBAR UAV staging buffers + a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue (**5,500+ textures** detiled live in VRAM per run).
- **D3D12 Reserved Resource 64 KiB physical-page buffer pool (`fac74061`, `4ace84ab`):** Implemented `tiled_pool.rs` (`VICTORY_TILED_POOL=1`, staged opt-in) backing 64 KiB-aligned physical-page `Shadow` buffers with `CreateReservedResource` + coalesced batched `UpdateTileMappings` (hardware-verified VA-to-VA aliasing & Tier 2 NULL zero-reads; live-verified on 96 physical-page shadows including the 174 MiB main heap with 0 device losses).

### 8. 64 KiB `BLOCK_MAX_WRITE`, 19-Slot `CachedNulls`, & Lock-Free Descriptor `VIEWS`/`SHAPES` (`92a01166`, `34956533`, `7a6d63f7`)
- **64 KiB `BLOCK_MAX_WRITE` fast-path & `parallel_fast` threshold (`92a01166`):** Added a 64 KiB-aligned `BLOCK_MAX_WRITE` table in `watch.rs` (16× fewer atomic loads, extending lock-free `nothing_new_fast` from 2 MiB → 32 MiB), added `nothing_new_slow_covered()` to skip duplicate `covered()` checks in `shadow.rs`, and lowered the `parallel_fast` fan-out threshold from `>= 64` to `>= 16` in `host.rs`. Cut non-PGO `victory-submit` total `19.70 → 18.45 ms`, `steps` `7.70 → 7.25 ms`, and overall `p50` `30.3 → 27.8 ms`.
- **19-slot `CachedNulls` & `sync_heaps` `quick_key_at` fast-skip (`34956533`):** Expanded `CachedNulls` from 2 slots to all 19 constant null CBV/SRV/UAV variants (`cached_null_for`), wired synchronous `copy_from_now` under `self.made.lock(index)` in `HostHeap::mirror` / `unmake` (race-free, eliminating ~9,000 `Create*View(None)` driver calls/frame) and batched `copy_from` in dynamic-slot paths, and skipped already-mirrored slots in `sync_heaps` via `quick_key_at`. Cut `sync_heaps` deferred `before` pass **`1.64–2.09 ms → 0.41–0.64 ms`** (`-70%`), `making` **`4.30–4.72 ms → 3.39–3.76 ms`** (`-22%`), `victory-submit` tail wait **`0.85–1.05 ms → 0.40–0.68 ms`** (`-42%`), and 10-sample non-PGO in-game median **`44.20 → 38.35 ms`** (`+15.5%` FPS).
- **100% lock-free `view_at` & placed `SHAPE_CHUNKS` (`7a6d63f7`):** Replaced global `VIEWS` `RwLock` reads on every descriptor lookup with an append-only lock-free `SHAPE_CHUNKS` array (for `PLACED` views) and an atomic-word SeqLock `VIEW_CHUNKS` mirror (for table entries), plus a separate `SHAPE_INDEX` and read-check guard in `forget(resource)`. Eliminated **`1,130 ms` (worker threads) + `119 ms` (texture pass) → `0 ms + 0 ms`** of 5-second `VIEWS` lock stalls (`-100%`), cut non-PGO **`p99` `72.4 → 56.1 ms`** (`-22.5%`) and `diag` `p99` **`144.3 → 68.9 ms`**, and lifted texture pass throughput by **+16% slots in 15% less time** (`70,782` in `1,324 ms` → `82,054` in `1,122 ms`).
- **Decoupled `PendingQueue`, batched `TELL`, & empty `MADE_DUE` guards (`4ed4b716`, `004d56c7`):** Routed fire-and-forget `WRITE`/`TABLE`/`STALE` texture-queue mutations through a ~15 ns `pending_ops` buffer (`VICTORY_PENDING_QUEUE`, default ON) with CAS `QueueMarks::clear_if` in `TextureQueue::done`, skipped stale `texture_slot_checked` locks when `texture_slot_write` already indicates removal/overwrite, raised `Tells::BATCH` `16 → 128`, and guarded empty `MADE_DUE` locks. Cut `TextureQueue` lock acquisitions per 5 s **`96,827 → 949–1,344`** (**`-98.7%`**), eliminated other-thread queue waits (`355 ms → 0 ms`), cut `telling the queue` **`253 → 66–131 ms`**, and cut `heaps_end` to **`0.50–0.60 ms`**.
- **Audited correctness & safety fixes (`ed4d41fe`, PRs #2–#7):** Fixed `xasync` detached worker UAF on cancel and `XTaskQueueTerminate(wait=true)` / composite queue ownership, verified faulting 4 KiB subpage protection before retrying restored-page faults, held reclamation exclusion across `KernelWrite` I/O lifetimes, bounded cold-page reclamation scanning to 256 pages/tick with a wrapping `ScanCursor`, and switched tiled-pool upload dedup to exact sorted interval unions.

### 9. Write-Watch Syscall Pruning, Graphics PS Specialization, Async `GpuDetiler`, & −20% Descriptor Tables (`da685f31`..`6baee1d2`)
- **Skip doomed `GetWriteWatch` syscalls on `PROTECTED` view ranges (`da685f31`):** Added a live `PROTECTED.any(first, last)` guard (`VICTORY_SKIP_KNOWN_VIEW_WATCH`, default ON) at the top of `watch.rs::kernel_written()`. Cut refused `GetWriteWatch` syscalls per frame **`200–205 → 0–4`** (**`-98.5%`**) and total `GetWriteWatch` time **`2.4–2.9 → 1.7–2.0 ms`** (**`-30%`**); `50/50` `watch::` tests passed.
- **Graphics pixel-shader runtime specialization (`e737d11e`):** Extended `VICTORY_SPECIALIZE=1` (`VICTORY_SPECIALIZE_PS`, default ON) with owned `GraphicsSpecDesc` on `HostPipeline`, disk + `ID3D12PipelineLibrary1` caching, and `maybe_specialize_graphics` in `draw` / `draw_indexed`; `25/25` `specialize::` + `pipeline::` tests passed.
- **Async pooled `GpuDetiler` with GPU-side consumer queue waits (`d40ab636`, closes #1):** Replaced the single-slot mutex-serialized `GpuDetiler` + per-texture `WaitForSingleObject(INFINITE)` with `MAX_DETILE_FLIGHTS = 16` pooled `DetileFlight` slots, lock-free parallel `memcpy`/recording, GPU-side `consumer_queue.Wait` (`gpu_detile_sync_queue`) on both direct and copy-ahead queues, `Staging::wait_gpu_detile_cpu()` for CPU fallback/zero-fills, and `u64::MAX` device-removed protection. Live paired A/B detiled **2,500+ textures (`2,252+ MB`) with `cpu_waits = 0`**, `prep_p95` **`18.6 → 18.0 ms`**; `9/9` `texture::` tests passed.
- **−20% multi-threaded `descriptor tables` CPU (`6baee1d2`):** Converted `HOST_WRITTEN` and `TARGETS_AT` from global `Mutex` to `RwLock` with `first_use` fast-exit, added `Weak<HostTexture>` `CachedTexCopy` across `ListView`, `DirectReady`, and `FreshTable` (zero VRAM pinned; `let_go_idle` eviction preserved at `9.39 GB` peak VRAM), keyed `ListViews` by `u64`, and changed `transition_copy`/`ensure_state_copy` to `&Arc<HostTexture>`. Cut all-thread `descriptor tables` **`93.92 / 96.44 ms → 78.08 / 74.63 ms`** (**`-20%`**), `entries: readiness` **`21.87 / 21.31 → 12.27 / 13.67 ms`** (**`-40%`**), `tables: direct entries` **`14.14 / 15.06 → 10.40 / 8.79 ms`** (**`-34%`**), and `T_HIT_CHECK` **`9.26 / 7.66 → 5.08 / 4.66 ms`** (**`-42%`**).

### 10. Audit Cleanup, Cutscene Frame Stability, & Visual Correctness Fixes (`2c6236df`..`8203a5f9`)
- **Codebase audit & dead-code cleanup (`2c6236df`, `c1917c1f`, `898755e3`):** Removed `−572` net lines of superseded legacy fallbacks (`HostList::prelude`, `Batch::touches`, 11 retired internal A/B toggles, duplicate `make_listed`), boxed `Late::Run(Box<Flight>)` (shrinking `Late` from `1,760 → 40` bytes), and resolved all `--tests`, `--release`, and `diag` warnings and clippy lints.
- **Cutscene frame-time stability (`9f235d31`):** Added lazy `BUFFER_VIEWS_EPOCH` invalidation (`VICTORY_BUFFER_VIEWS_LAZY_INVAL`) so newly streamed `Shadow::new` buffers stop wiping cached descriptor views (without pinning `None` lookups), scaled `VICTORY_AHEAD_WORKERS` (`2..=4`), and capped steady-state in-world PSO wait budgets (`16 ms` cold / `32 ms` cached after 60 world warmup frames, keeping `500 ms` during menus/loading and `10 s` for screen passes & bakes). Cut 2×150 s `--release` `frame_ms_p95` **`64.7 / 59.5 → 53.0 / 59.3 ms`** (**`-9.6%`**) and `frame_ms_p99` **`72.7 / 103.5 → 59.9 / 81.0 ms`** (**`-20.0%`**) with `prep_p95` **`18.3 / 17.7 ms`** and **0 device losses**.
- **`View::Placed` ghosting fix & aliased-page bindless texture notification (`41685b68`, `8203a5f9`):** Fixed a regression in `readable_texture_cached` where `View::Placed(..)` views (placed render targets and temporal history buffers) returned early before `placed_texture` / `ensure_state_copy` and stopped pinning `Some(None)` texture lookups, completely eliminating cross-cut ghosting across 312 visually verified frames (`verify-placed-fix`, `diag` `p50=33.9 ms`, `0` device losses). Also propagated `watch.rs` writes (`kernel_writing`, `title_memory_changed`, `wrote`, `wrote_batch`) to aliased physical-page VAs (`VICTORY_ALIAS_TEXTURE_NOTIFY`).

---

## Measured PGO Progression

150 s automated opening-scene benchmark, `VICTORY_THIN_STATS` off, `VICTORY_FRAME_INTERVAL_US=1000`, `VICTORY_CTA_SWIZZLE=m8`, `VICTORY_LDS_LAYOUT=xor32`, `VICTORY_SPECIALIZE=1`, **0 device losses**, **0 PGO hash mismatches**:

### Series S Profile (DLSS Quality)

| Metric | PGO-v15 (`31a55d81`) | PGO-v17 (`bd90078d`) | PGO-v18 (`48f9aafd`) | PGO-v19 (`4ace84ab`) | PGO-v20 (`004d56c7`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Overall `frame_ms_p50` | `27.6 ms` | `27.7 ms` | `29.5 ms` | `29.0 ms` | `32.1 ms` (10 in-game) |
| Overall `frame_ms_p95` | — | — | — | `2,757.7 ms` | **`54.7 ms`** |
| In-game median | — | — | — | `39.20 ms` (7 samples) | **`39.00 ms` (`25.6 FPS`, 10 samples)** |
| `victory-submit` (`prep_med` / `prep_p95`) | `16.90 ms` | `16.40 ms` | `17.10 ms` | **`13.80 ms`** / `23.0 ms` | `15.20 ms` / **`20.4 ms`** |
| `copies_med` | `6.05 ms` | `5.35 ms` | `5.90 ms` | **`4.50 ms`** | `4.80 ms` |
| `heaps_end` | — | — | — | `0.75 ms` | **`0.70 ms`** |
| `VIEWS` / other-thread `Queue` lock wait | — | — | — | — | **`0 ms` / `0 ms`** |
| Compiler warnings / PGO mismatches | **`0` / `0`** | **`0` / `0`** | **`0` / `0`** | **`0` / `0`** | **`0` / `0`** |
| Device losses | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |

### Series X Profile (1440p DLSS Performance)

| Metric | PGO-v11 (`763bcb28`) | PGO-v12 (`551b68c4`) |
| :--- | :---: | :---: |
| `victory-submit` (`prep_med`) | `19.0 ms` | **`17.4 ms`** (min `13.1 ms`) |
| `copies_med` | `6.5 ms` | **`6.0 ms`** |
| Frame `p50 / p95 / p99` | `33.0 / 49.9 / 56.1 ms` | `33.3 / 55.4 / 56.5 ms` |
| Device losses | `0` | `0` |

---

## Active Architectural Roadmap

1. **Write-Watch Guard Optimization (`watch_guarded_all`, `2.94 ms`):** Trim `query_guarded_ranges` and replace per-page `VirtualQuery` (`uncommitted_end`) in `watch::guard()` with a lock-free user-space commit bitmap in `victory-memory`.
2. **PGO-v21 Re-Training:** Re-train PGO over all post-v20 wins (`skip-watch`, `PS specialization`, `async GpuDetiler`, `−20% descriptor tables`, cutscene stability, and `View::Placed` fix).
3. **2-Frame Pipelined `victory-submit` (`LATE_WAIT` v2):** Overlap frame `N+1` CPU prep with frame `N` GPU execution.
