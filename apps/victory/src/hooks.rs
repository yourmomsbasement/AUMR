//! Title-code detours placed before the title runs (`victory_game::hooks` + `victory_loader::detour`).

use std::sync::atomic::{AtomicUsize, Ordering};

static VIEW_POOL_FREE: AtomicUsize = AtomicUsize::new(0);

extern "system" fn view_pool_freed(slot: u64) -> u64 {
    victory_hle::slotfree::defer(slot);
    0
}

/// Installs build-matched texture-event detours in the mapped title image at `base`.
/// Must be called after `victory_loader::load` and before title code runs.
pub(crate) fn install_texture_hooks(blake3_hex: &str, base: usize) {
    let Some(hooks) = victory_game::hooks::texture_hooks(blake3_hex) else {
        return;
    };
    if let Some(f) = hooks.view_pool_free {
        // SAFETY: `blake3_hex` matched the build table, `base` is the mapped
        // image, and no title code is executing yet.
        match unsafe {
            victory_loader::detour(
                base + f.rva,
                f.entry,
                f.rip_relative,
                view_pool_freed as *const () as usize,
                &VIEW_POOL_FREE,
            )
        } {
            Ok(()) => {
                victory_hle::slotfree::placed(VIEW_POOL_FREE.load(Ordering::Acquire));
                println!(
                    "hook           desc_view_pool_free at +{:#x} (deferred view-slot return active)",
                    f.rva
                );
            }
            Err(e) => {
                eprintln!("hook           desc_view_pool_free at +{:#x} not placed: {e}", f.rva);
            }
        }
    }
}
