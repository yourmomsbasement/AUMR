# Unsafe invariants in `victory-memory`

All `unsafe` code in `victory-memory` is confined to `crates/victory-memory/src/os.rs`
under `#[cfg(windows)]`. The `ledger`, `state`, and `policy` modules are pure Rust
with `#![forbid(unsafe_code)]` at module level (crate-level `unsafe` is only used in `os`).

## Rules

1. Every `unsafe` block must carry a `// SAFETY:` comment stating the exact Win32 preconditions.
2. Process queries (`K32GetProcessMemoryInfo`, `GlobalMemoryStatusEx`) pass a zero-initialized
   struct with `cb` / `dwLength` set to `size_of::<T>() as u32` and query `GetCurrentProcess()`.
   Job Object queries (`QueryInformationJobObject`) pass a `null` job handle (querying the
   current process's job) and a zero-initialized `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` struct.
3. Working-set residency queries (`K32QueryWorkingSetEx`) pass a caller-owned buffer of
   `PSAPI_WORKING_SET_EX_INFORMATION` entries (two `usize` words each on x86-64) whose
   byte length fits in `u32` and matches `entries.len() * size_of::<[usize; 2]>()`.
   Only bit 0 (`Valid`) of the returned attributes word is read to determine residency.
4. Future Phase 5 VEH restore code (not yet present) will forbid heap allocation,
   mutex acquisition, GPU submission, and fence waits, and will abort on re-entry.
