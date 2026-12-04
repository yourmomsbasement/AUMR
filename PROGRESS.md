# AUMR Progress Statement

**Current HEAD:** `bd90078d` (branch `work/victory-memory` / `main`)  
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

### 6. `victory-submit` Critical-Path Batching & Card-Memory Pipeline (`8a861408`, `bd90078d`)
- **`VICTORY_BATCH_GUARD_CLEAN`, `VICTORY_BATCH_TAKE_LANDED`, and zero-alloc `SoftViews::has_soft` (`8a861408`):** Batch-filtered clean guarded intervals under one `GUARDS.lock()` in `query_guarded_ranges`, batched per-run `has_soft` / `ECHO` / `card_changed_runs` in `Shadow::take_landed`, and added a zero-allocation `SoftViews::has_soft` overlap check for `diff_copy_mapped`. Paired A/B cut non-PGO in-game median `35.00 → 33.45 ms` (`-4.4%`) and `prep_med` `17.65 → 16.35 ms` (`-7.4%`).
- **Landing-thread card list pre-reset & fast `send::take` (`bd90078d`):** Pre-reset finished `sync` and `check` D3D12 command lists on the background landing thread (`card_done`), added single-pass short-run extraction and a `< 128 KiB` inline fast path in `send::take`, skipped the redundant `SEND_COPIES` loop when `own.is_some()`, and batched `CARD_PASSES` atomics. Paired A/B cut `send_own_record` `-30.0%` (`0.667 → 0.467 ms`), `card_record_compare` `-26.0%` (`0.327 → 0.242 ms`), `send_copies` `-90.0%`, and hit a new non-PGO in-game best of **`25.20 ms` (`39.7 FPS`)**.

---

## Measured PGO Progression

150 s automated opening-scene benchmark, `VICTORY_THIN_STATS` off, `VICTORY_FRAME_INTERVAL_US=1000`, `VICTORY_CTA_SWIZZLE=m8`, `VICTORY_LDS_LAYOUT=xor32`, `VICTORY_SPECIALIZE=1`, **0 device losses**, **0 PGO hash mismatches**:

### Series S Profile (DLSS Quality)

| Metric | PGO-v12 (`551b68c4`) | PGO-v14 (`92c9b251`) | PGO-v15 (`31a55d81`) | PGO-v16 (`8a861408`) | PGO-v17 (`bd90078d`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Overall `frame_ms_p50` | `28.2 ms` | **`25.7 ms`** | `27.6 ms` | `28.1 ms` | `27.7 ms` |
| In-game best | `27.7 ms` (`36.1 FPS`) | **`25.7 ms` (`38.9 FPS`)** | `26.0 ms` (`38.5 FPS`) | `26.7 ms` (`37.5 FPS`) | `26.5 ms` (`37.7 FPS`) |
| In-game median | `35.7 ms` (`28.0 FPS`) | `36.1 ms` (`27.7 FPS`) | **`33.4 ms` (`29.9 FPS`)** | `34.0 ms` (`29.4 FPS`) | `36.15 ms` (`27.7 FPS`) |
| `victory-submit` (`prep_med`) | `17.1 ms` | `17.95 ms` | `16.90 ms` | `17.35 ms` | **`16.40 ms`** |
| `copies_med` | `6.0 ms` | `5.9 ms` | `6.05 ms` | `5.45 ms` | **`5.35 ms`** |
| Compiler warnings | 22 | **`0`** | **`0`** | **`0`** | **`0`** |
| Device losses | `0` | **`0`** | **`0`** | **`0`** | **`0`** |

### Series X Profile (1440p DLSS Performance)

| Metric | PGO-v11 (`763bcb28`) | PGO-v12 (`551b68c4`) |
| :--- | :---: | :---: |
| `victory-submit` (`prep_med`) | `19.0 ms` | **`17.4 ms`** (min `13.1 ms`) |
| `copies_med` | `6.5 ms` | **`6.0 ms`** |
| Frame `p50 / p95 / p99` | `33.0 / 49.9 / 56.1 ms` | `33.3 / 55.4 / 56.5 ms` |
| Device losses | `0` | `0` |

---

## Active Roadmap (Next Optimization Targets)

1. **`watch_guarded_all` dirty intervals (`2.55 ms` wall clock on `victory-submit`):**
   - Profile whether `VirtualProtect` or `VirtualQuery` (`uncommitted_end`) dominates dirty view guards in `watch::guard()` and coalesce/reduce kernel calls.
2. **`sending the lists` (`1.8–2.1 ms` wall clock on `victory-submit`):**
   - Profile D3D12 `ExecuteCommandLists`, prelude texture-state transitions, and post-send list recycling.
3. **Working-set / VRAM footprint:**
   - Leverage the now-active release-mode Phase 5 reclamation and title-only working-set accounting to trim peak commit while keeping streaming hitch-free.
