//! Exclude cold-page reclamation for the entire lifetime of kernel I/O.
#![forbid(unsafe_code)]
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};
static ACTIVITY: RwLock<()> = RwLock::new(());

/// Acquire before restoring an I/O destination; release only after the syscall
/// or asynchronous operation has completed. Multiple kernel writers may coexist.
pub fn kernel_write() -> RwLockReadGuard<'static, ()> {
    ACTIVITY.read().unwrap_or_else(|e| e.into_inner())
}
/// Sweeps skip a candidate while any kernel operation is using title memory.
/// Do not wait on I/O from the submission thread.
pub fn try_reclaim() -> Option<RwLockWriteGuard<'static, ()>> {
    ACTIVITY.try_write().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kernel_io_excludes_reclaim_until_all_guards_drop() {
        let a = kernel_write();
        let b = kernel_write();
        std::thread::scope(|s| s.spawn(|| assert!(try_reclaim().is_none())).join().unwrap());
        drop(a);
        assert!(try_reclaim().is_none());
        drop(b);
        assert!(try_reclaim().is_some());
    }
}
