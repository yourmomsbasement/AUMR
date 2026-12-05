# AUMR

A Windows / Direct3D 12 compatibility layer and performance-engineered runtime for running a user-supplied Xbox Series title natively on PC, tuned for **NVIDIA GeForce RTX** GPUs.

> **Asset & IP Policy:** This repository contains **no game files, binaries, shaders, or proprietary assets**. You must supply your own legally obtained copy of the title at runtime. This project is not affiliated with or endorsed by any game developer, publisher, console manufacturer, or GPU vendor. See [docs/asset-policy.md](docs/asset-policy.md).

---

## Highlights

- **Low-latency `victory-submit` pipeline:** Lock-free work stealing in `refresh_front`, single-pass AVX2 `take_landed`, lock-free `card_dirty` and `merge_under_writes`, bitset/index-interned `card_take_steps`, and deduplicated GPU compare/sync recording.
- **Fast multi-threaded descriptor binding:** Shared-read `RwLock` texture host-copy lookup (`hosted_pair`), `AddressHash` state tracking, persistent thread-local `ListViews` with lazy invalidation, and direct-table view caching (`DirectReady` / `FreshTable`).
- **Shader translation & NVIDIA RTX tuning:** Wave64 double-buffered exchange, opt-in CTA Group-ID swizzling (`VICTORY_CTA_SWIZZLE=m8`), bijective XOR LDS bank-conflict layouts (`VICTORY_LDS_LAYOUT=xor32`), guarded runtime constant specialization (`VICTORY_SPECIALIZE=1`), and optional NVIDIA DLSS / Streamline integration.
- **Strict visual correctness & safety:** Every optimization carries an explicit `=0` off-switch for A/B verification and is gated by unit tests, zero-device-loss runs, and automated + visual frame capture checks.

See [PROGRESS.md](PROGRESS.md) for detailed benchmark tables, recent engineering milestones, and the active optimization roadmap.

---

## Performance Benchmarks

Measured on **AMD Ryzen 7 9800X3D** (8 physical Zen 5 cores, SMT off) · **NVIDIA GeForce RTX 5070 Ti** (16 GB VRAM, ReBAR) · **Windows 11**, automated 150 s opening-scene benchmark (`VICTORY_FRAME_INTERVAL_US=1000`, `VICTORY_CTA_SWIZZLE=m8`, `VICTORY_LDS_LAYOUT=xor32`, `VICTORY_SPECIALIZE=1`), **0 device losses**, **0 compiler warnings**.

### PGO Progression (Series S Profile, DLSS Quality)

| Metric | PGO-v15 | PGO-v18 | PGO-v19 (`4ace84ab`) | PGO-v20 (`004d56c7`) |
| :--- | :---: | :---: | :---: | :---: |
| `victory-submit` (`prep_med` / `prep_p95`) | `16.90 ms` | `17.10 ms` | **`13.80 ms`** / `23.0 ms` | `15.20 ms` / **`20.4 ms`** |
| Buffer/texture `copies_med` | `6.05 ms` | `5.90 ms` | **`4.50 ms`** | `4.80 ms` |
| Overall `frame_ms_p95` | — | — | `2,757.7 ms` | **`54.7 ms`** |
| In-game median | — | — | `39.20 ms` (7 samples) | **`39.00 ms` (`25.6 FPS`, 10 samples)** |
| `VIEWS` / other-thread `Queue` lock wait | — | — | — | **`0 ms` / `0 ms`** |
| Device losses / warnings | `0` / `0` | `0` / `0` | `0` / `0` | **`0` / `0`** |

### Recent Subsystem Wins (Non-PGO `--release` / `diag` A/B)

| Optimization | Commit | Key Measured Impact |
| :--- | :---: | :--- |
| 64 KiB `BLOCK_MAX_WRITE` + `parallel_fast >= 16` | `92a01166` | `victory-submit` `19.70 → 18.45 ms`, `steps` `7.70 → 7.25 ms`, `p50` `30.3 → 27.8 ms` |
| 19-slot `CachedNulls` + `sync_heaps` fast-skip | `34956533` | `sync_heaps` deferred pass **`-70%`** (`1.64–2.09 → 0.41–0.64 ms`), tail wait **`-42%`**, 10-sample in-game med **`44.20 → 38.35 ms`** (`+15.5%` FPS) |
| Lock-free `VIEWS` SeqLock + `SHAPE_CHUNKS` | `7a6d63f7` | `VIEWS` lock stalls **`1,249 ms → 0 ms`** (`-100%`), **`p99` `72.4 → 56.1 ms`** (`-22.5%`), texture pass **+16% slots in 15% less time** |
| Decoupled `PendingQueue` + batched `TELL` + `MADE_DUE` guards | `4ed4b716`, `004d56c7` | `TextureQueue` lock acquisitions **`96,827 → 949–1,344`** (`-98.7%`), other-thread wait **`355 → 0 ms`**, `telling` **`253 → 66–131 ms`**, `heaps_end` **`0.50–0.60 ms`** |
| Skip `GetWriteWatch` on `PROTECTED` views (`VICTORY_SKIP_KNOWN_VIEW_WATCH`) | `da685f31` | Refused `GetWriteWatch` syscalls/frame **`200–205 → 0–4`** (`-98.5%`), total `GetWriteWatch` time **`2.4–2.9 → 1.7–2.0 ms`** (`-30%`) |
| Async pooled `GpuDetiler` (`MAX_DETILE_FLIGHTS=16` + GPU queue waits) | `d40ab636` | **2,500+ textures (`2,252+ MB`)** detiled with **`cpu_waits = 0`** (closes #1), `prep_p95` **`18.6 → 18.0 ms`** |
| `Weak<HostTexture>` `CachedTexCopy` + `RwLock` `HOST_WRITTEN`/`TARGETS_AT` | `6baee1d2` | All-thread `descriptor tables` **`-20%`** (`93.9–96.4 → 74.6–78.1 ms`), `entries: readiness` **`-40%`**, `tables: direct entries` **`-34%`**, `T_HIT_CHECK` **`-42%`** |

> Full PGO tables (including Series X 1440p) and verification details are tracked in [PROGRESS.md](PROGRESS.md).

---

## Requirements

- **OS:** Windows 10 or Windows 11 (64-bit)
- **GPU:** NVIDIA GeForce RTX GPU with a recent driver (Direct3D 12 + Shader Model 6.x)
- **RAM:** 32 GB recommended
- **Storage:** SSD
- **Build tools (building from source):** [Rust](https://rustup.rs) (MSVC toolchain) and Visual Studio Build Tools with *Desktop development with C++*

---

## Quick Start

### Building from source

```powershell
git clone https://github.com/yourmomsbasement/AUMR.git
cd AUMR
cargo build --release -p victory --bin victory
```

The compiled binary is written to `target\release\victory.exe`.

### Running

Place `victory.exe` next to your own dump's main executable, or pass the path explicitly:

```powershell
.\target\release\victory.exe play --series-s <path-to-guest-executable>
```

Optional NVIDIA RTX shader tuning flags:

```powershell
.\target\release\victory.exe play --series-s --fps 1000 `
  --set VICTORY_CTA_SWIZZLE=m8 `
  --set VICTORY_LDS_LAYOUT=xor32 `
  --set VICTORY_SPECIALIZE=1
```

### In-App Controls

- **F1** — Toggle settings overlay (upscaling, frame cap, runtime options)
- **F3** — Toggle live performance & memory telemetry overlay

All caches, logs, and settings are stored under `%LOCALAPPDATA%\victory` — nothing is written into your dump folder.

---

## Profile-Guided Optimization (PGO) Build

For maximum CPU throughput on the submission and command-list recording threads:

1. **Instrumented build:**
   ```powershell
   $env:RUSTFLAGS = '-Cprofile-generate=.\pgo-data'
   $env:CARGO_TARGET_DIR = '.\target-pgo-gen'
   cargo build --release -p victory --bin victory
   ```
2. **Collect profiles:** Run a representative 150 s workload with `target-pgo-gen\release\victory.exe` and exit cleanly via window close so `.profraw` files flush.
3. **Merge profiles** (using the active Rust toolchain's `llvm-profdata.exe`):
   ```powershell
   $sr = (rustc --print sysroot).Trim()
   $lp = Get-ChildItem -Path $sr -Recurse -Filter llvm-profdata.exe | Select-Object -First 1 -ExpandProperty FullName
   & $lp merge -o .\pgo-data\merged.profdata .\pgo-data\*.profraw
   ```
4. **Final PGO release build:**
   ```powershell
   Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
   $env:RUSTFLAGS = '-Cprofile-use=.\pgo-data\merged.profdata'
   cargo build --release -p victory --bin victory
   ```

---

## Key Runtime Switches

All recent performance paths default **ON** and can be toggled individually with `=0` for diagnostics or A/B testing:

| Switch | Area | Purpose |
| :--- | :--- | :--- |
| `VICTORY_FAST_CARD_DIRTY=0` | `victory-submit` | Disable lock-free `card_dirty` collection & raised worker threshold |
| `VICTORY_FAST_MERGE_UNDER=0` | `victory-submit` | Disable fast `stale_pages_in` scan & batched lock-free `card_changed_runs` |
| `VICTORY_FAST_CARD_TAKE=0` | `victory-submit` | Disable compact `fills`, shadow-index `Op`s, and bitset `Taken` lookups |
| `VICTORY_FAST_READABLE_TEX=0` | Descriptor binding | Disable single-lookup `hosted_pair` + `ensure_state_copy` in `readable_texture` |
| `VICTORY_FAST_DIRECT_TABLE=0` | Descriptor binding | Disable direct-table texture view & pure-buffer UAV caching |
| `VICTORY_CACHED_NULL_VIEWS=0` | Descriptor binding | Disable 19-slot pre-built null CBV/SRV/UAV descriptor cache |
| `VICTORY_GPU_DETILE=0` | Texture uploads | Disable async-compute GPU 2D texture detiler on ReBAR GPUs |
| `VICTORY_WC_BAR=0` | Memory / ReBAR | Disable `D3D12_HEAP_TYPE_GPU_UPLOAD` write-combined BAR tier |
| `VICTORY_SHADER_SPOOL=0` | Memory | Disable zero-RAM temporary disk spool for translated shader containers |
| `VICTORY_TILED_POOL=1` | Memory (opt-in) | Enable D3D12 Reserved Resource 64 KiB physical-page buffer pool |
| `VICTORY_THIN_STATS=1` | Profiling | Enable detailed per-phase CPU timing breakdown in logs |
| `VICTORY_GPU_PASS_PROFILE=1` | Profiling | Enable sampled per-pipeline GPU pass timing |

---

## Credits & Upstream Lineage

AUMR builds upon the open-source compatibility layer ecosystem, including [Marvisak/VIctory](https://github.com/Marvisak/VIctory), [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA), [fxceless/victory-fork](https://github.com/fxceless/victory-fork), and many community contributors whose work on Direct3D 12 translation, memory mirroring, and shader lowering made this codebase possible.

---

## License

See [LICENSE](LICENSE).
