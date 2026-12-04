# Unsafe invariants in `victory-memory`

The crate denies `unsafe_op_in_unsafe_fn` and Clippy's
`undocumented_unsafe_blocks`. Unsafe code belongs only in the Windows `os`
module. The ledger, topology, policy, restore table, compression, page state,
and replacement guards use safe Rust.

## OS queries

Win32 queries receive initialized structures with the correct byte size and
process pseudo-handle. Working-set probes use two `usize` words per
`PSAPI_WORKING_SET_EX_INFORMATION` on x64; only the `Valid` bit is inspected.
The zero sweeper checks all sixteen 4 KiB subpages of each 64 KiB candidate,
batching 512 entries per syscall. Failed queries are skipped.

Process/host/job samples are published through `PressureController` at most
once per 32 ms. Allocation failure invalidates the cache and enters Critical
pressure with hysteresis. Job headroom currently assumes this process is the
only significant consumer of its job; multi-process aggregate job accounting
is not implemented.

## One exception router

Production installs only `victory-gpu::watch::on_write`. Its ordering is:
safe-copy exit check, `try_handle_restore_fault`, soft/lazy mapping, write guard.
The test-only router in `os::tests` is not compiled into production.

`try_handle_restore_fault` requires a valid Windows exception record, passed
by the VEH dispatcher. It probes the existing table without creating it and
without reserving a compression scratch buffer. It must not allocate, acquire
ledger/topology/GPU locks, submit GPU work, or wait on fences. Recursive restore
is fatal. A concurrent handler may spin on a finite WRITING/RESTORING operation.
Unrelated faults return `EXCEPTION_CONTINUE_SEARCH`.

A recently restored address is retried only when `VirtualQuery` confirms that
its current protection permits the actual read/write/execute operation. Mere
`MEM_COMMIT` status is insufficient: retrying a real protection violation would
loop forever.

## Reclaim transaction

`reclaim_private_page` requires an aligned, complete, committed private 64 KiB
page, the exclusive topology reclamation guard, and an installed fault router.
The caller must exclude allocation/free/protection changes, kernel I/O and all
GPU-visible/placed memory. The sweeper checks current Win32 region attributes,
topology view/pin exclusions, leases, ownership and policy cooldown.

1. Reserve a generation-tagged WRITING restore slot **before** removing write
   permission. Faulting writers wait on that slot.
2. Set read-only protection, then inspect the stable bytes.
3. Only for an all-zero page, decommit and then publish READY.
4. On refusal/failure, restore the previous protection before releasing WRITING.
5. A handler claims READY once, commits zero-filled memory, restores protection,
   refreshes the cooldown, and recycles the slot.

Live reclamation supports **ZeroOnly**. Nonzero LZ4 pages require caller-provided
quiescence for both snapshot and restore; no production sweeper publishes them.
The `#[inline(never)]` LZ4 population helper owns the 48 KiB scratch frame, so
ordinary guard faults never allocate it. Committing RW before decompression is
not safe with concurrent readers and must not be enabled for live title pages.

The compressed slab uses lazily allocated, stable `OnceLock` blocks and an atomic
free bitmap. It is not a monolithic VirtualAlloc reservation. This preserves the
safe-Rust boundary, commits no payload storage for zero-only use, and recycles
blocks after restore/free. Allocated blocks remain reusable until process exit.

## Kernel I/O, free and GPU lifetimes

`KernelWrite` first materializes views, acquires the topology activity guard and
page leases, then calls `ensure_committed_if_reclaimed`. Those guards span the
kernel call and prevent decommit between restoration and `ReadFile`. The helper
retries a page after a WRITING waiter wakes: WRITING may have become READY,
which still requires restoration before kernel I/O.

Free/decommit and protection changes hold the activity guard. Free first restores
any reclaimed bytes, then purges restore records before Windows can recycle the
address. Restoring first keeps data valid if the OS rejects the free. GPU backing
is released before `VirtualFree`; ledger commit/free changes occur only on OS
success. Freed page metadata is invalidated before subsequent registration.

GPU shadows, private placed buffers and cached slabs own counted reclamation
pins. Overlapping owners cannot unpin one another. Pins outlive their resources;
all their ranges are conservatively excluded, including pending GPU writes.
Section views are excluded independently through the shared topology registry.

## Validation boundary

Portable tests cover slot churn, collisions, commit bitmaps, alias ownership,
leases, exact-byte patches, pressure snapshots and trace parsing. Windows tests
also compile for concurrent zero-page faults. They still need execution on
Windows; type-checking does not establish VEH, D3D12 or game correctness.
See [memory-refactor-validation.md](memory-refactor-validation.md).
