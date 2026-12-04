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
| `VICTORY_THIN_STATS=1` | Profiling | Enable detailed per-phase CPU timing breakdown in logs |
| `VICTORY_GPU_PASS_PROFILE=1` | Profiling | Enable sampled per-pipeline GPU pass timing |

---

## Credits & Upstream Lineage

AUMR builds upon the open-source compatibility layer ecosystem, including [Marvisak/VIctory](https://github.com/Marvisak/VIctory), [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA), [fxceless/victory-fork](https://github.com/fxceless/victory-fork), and many community contributors whose work on Direct3D 12 translation, memory mirroring, and shader lowering made this codebase possible.

---

## License

See [LICENSE](LICENSE).
