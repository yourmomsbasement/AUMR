//! Memory ledger, explicit page-ownership state model, residency sampling,
//! and pressure policies for VIctory-nvidia.
//!
//! All `unsafe` code is isolated to [`os`] under `#[cfg(windows)]`.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod audit;
pub mod compress;
pub mod dmc;
pub mod ledger;
#[cfg(windows)]
pub mod os;
pub mod policy;
pub mod replace;
pub mod restore;
pub mod state;
pub mod topology;

pub use ledger::{
    AllocationRecord, Category, CategorySummary, Ledger, LedgerSnapshot, MemoryTrace, Owner,
    global as ledger,
};
pub use policy::{MemoryPolicy, PressureLevel, PressureTracker};
pub use restore::{RestoreStats, RestoreTable, global_restore_table};
pub use state::{
    FlatPageTable, PageEntry, PageState, PageStateMode, PageStateStats, PageTable,
    ReclaimRejection, ShardedPageTable, global_page_table,
};
