# AUMR Progress Statement

**Current HEAD:** `92c9b251` (branch `work/victory-memory` / `main`)  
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

### 4. Warning-Free Workspace & Hot-Path Cleanup (`92c9b251`)
- Fixed all 22 release warnings and 2 diagnostic-profile warnings (`fetch_update` → `try_update`, `drop` on `Copy`, and diagnostic-only dead-code annotations) across `victory-gpu` and `victory-hle` — workspace builds with **0 warnings**.
- Pruned ~170 lines of superseded legacy fallback branches (`!fast_send` in `host/send.rs` and `!one_lookup` in `draw.rs` / `descriptor/host.rs`) to shrink hot-path code size and I-cache footprint.

---

## Measured PGO Progression

150 s automated opening-scene benchmark, `VICTORY_THIN_STATS` off, `VICTORY_FRAME_INTERVAL_US=1000`, `VICTORY_CTA_SWIZZLE=m8`, `VICTORY_LDS_LAYOUT=xor32`, `VICTORY_SPECIALIZE=1`, **0 device losses**, **0 PGO hash mismatches**:

### Series S Profile (DLSS Quality)

| Metric | PGO-v11 (`763bcb28`) | PGO-v12 (`551b68c4`) | PGO-v13 (`bf6b90bc`) | PGO-v14 (`92c9b251`) |
| :--- | :---: | :---: | :---: | :---: |
| Overall `frame_ms_p50` | — | `28.2 ms` | `27.5 ms` | **`25.7 ms`** |
| In-game best | `29.0 ms` (`34.5 FPS`) | `27.7 ms` (`36.1 FPS`) | `26.8 ms` (`37.3 FPS`) | **`25.7 ms` (`38.9 FPS`)** |
| In-game median | `39.0 ms` (`25.6 FPS`) | **`35.7 ms` (`28.0 FPS`)** | `37.05 ms` (`27.0 FPS`) | `36.1 ms` (`27.7 FPS`) |
| `victory-submit` (`prep_med`) | `21.5 ms` | **`17.1 ms`** (min `14.1 ms`) | `19.9 ms` (min `15.1 ms`) | `17.95 ms` (min `15.8 ms`) |
| `copies_med` | — | `6.0 ms` | `7.1 ms` | **`5.9 ms`** |
| Compiler warnings | 22 | 22 | 22 | **`0`** |
| Device losses | `0` | `0` | `0` | **`0`** |

### Series X Profile (1440p DLSS Performance)

| Metric | PGO-v11 (`763bcb28`) | PGO-v12 (`551b68c4`) |
| :--- | :---: | :---: |
| `victory-submit` (`prep_med`) | `19.0 ms` | **`17.4 ms`** (min `13.1 ms`) |
| `copies_med` | `6.5 ms` | **`6.0 ms`** |
| Frame `p50 / p95 / p99` | `33.0 / 49.9 / 56.1 ms` | `33.3 / 55.4 / 56.5 ms` |
| Device losses | `0` | `0` |

---

## Active Roadmap (Next Optimization Targets)

1. **`listed: lookup` (`20–26 ms` across threads) & `listed: keep` (`8–10 ms` across threads):**
   - Investigate frequent `LIST_VIEWS_EPOCH` invalidations from `HostTexture::drop` / eviction wiping all 8,192 cached thread-local texture views across worker threads.
   - Batch per-list `keep_resource` retention and eliminate redundant `views.made` + `views.buf_made` double-probing.
2. **Submission coalescing (`VICTORY_JOIN_PARTS`) & `refresh_front`:**
   - Reduce per-frame submission count (~17.4/frame) to amortize the Windows `GetWriteWatch` + `VirtualProtect` VAD-lock floor (~4.9 ms/frame) and D3D12 `ExecuteCommandLists` overhead.
3. **Working-set / VRAM footprint:**
   - Further trim peak working set (~23.8 GB) while keeping streaming hitch-free.
