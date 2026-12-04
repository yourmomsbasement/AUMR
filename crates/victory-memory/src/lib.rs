//! Memory ledger, explicit page-ownership state model, residency sampling,
//! and pressure policies for VIctory-nvidia.
//!
//! All `unsafe` code is isolated to [`os`] under `#[cfg(windows)]`.

pub mod activity;
pub mod compress;
pub mod dmc;
pub mod fault;
pub mod ledger;
#[cfg(windows)]
pub mod os;
pub mod policy;
pub mod replace;
pub mod restore;
pub mod scan;
pub mod state;

pub use ledger::{
    AllocationRecord, Category, CategorySummary, Ledger, LedgerSnapshot, MemoryTrace, Owner,
    global as ledger,
};
pub use policy::{MemoryPolicy, PressureLevel, PressureTracker};
pub use restore::{RestoreStats, RestoreTable, global_restore_table};
pub use state::{
    PageEntry, PageState, PageStateMode, PageStateStats, PageTable, ReclaimRejection,
    ShardedPageTable, global_page_table,
};
