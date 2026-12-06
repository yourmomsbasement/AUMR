//! Title-code detours placed before the title runs (`victory_game::hooks` + `victory_loader::detour`).

use std::sync::atomic::{AtomicUsize, Ordering};

static VIEW_POOL_FREE: AtomicUsize = AtomicUsize::new(0);
static TEX_UNLOCK: AtomicUsize = AtomicUsize::new(0);
static VIDEO_WRITEBACK: AtomicUsize = AtomicUsize::new(0);
static WC_HEAP_ALLOC: AtomicUsize = AtomicUsize::new(0);
static WC_HEAP_FREE: AtomicUsize = AtomicUsize::new(0);
static VIDEO_FIELDS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];
static WINDOW_GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// Enlarged virtual size for the demand-committed write-combined heap (3.75 GiB,
/// fitting u32 offsets on 2 MiB pages; pages are committed only on allocation).
const WC_HEAP_VIRTUAL_SIZE: u64 = 0xF000_0000;

extern "system" fn wc_heap_alloc(allocator: u64, size: u64, align: u64) -> u64 {
    // SAFETY: trampoline matches original 3-argument signature.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_ALLOC.load(Ordering::Acquire)) };
    let at = original(allocator, size, align);
    victory_hle::wcdemand::allocated(allocator as usize, at as usize, size as usize);
    at
}

extern "system" fn wc_heap_free(allocator: u64, at: u64) -> u64 {
    victory_hle::wcdemand::freeing(allocator as usize, at as usize);
    // SAFETY: trampoline matches original 2-argument signature.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_FREE.load(Ordering::Acquire)) };
    original(allocator, at)
}

extern "system" fn view_pool_freed(slot: u64) -> u64 {
    victory_hle::slotfree::defer(slot);
    0
}

extern "system" fn tex_unlocking(lock: *mut u8) -> u64 {
    // SAFETY: trampoline matches original single-argument signature.
    let original: extern "system" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(TEX_UNLOCK.load(Ordering::Acquire)) };
    let mode = if lock.is_null() {
        0
    } else {
        // SAFETY: title passed a live lock descriptor; mode byte sits at +0x3C.
        unsafe { lock.add(0x3C).read() }
    };
    victory_hle::texevents::unlocking(Some(mode));
    let result = original(lock);
    victory_hle::texevents::unlocking(None);
    result
}

extern "system" fn planes_written_back(player: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: trampoline matches original signature.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(VIDEO_WRITEBACK.load(Ordering::Acquire)) };
    let result = original(player, b, c, d);
    let p = player as *const u8;
    if p.is_null() {
        return result;
    }
    let field = |i: usize| VIDEO_FIELDS[i].load(Ordering::Relaxed);
    let [no_textures_at, state_at, playing, set_at, sets_at, set_stride, plane_stride, sets, planes] =
        std::array::from_fn(field);
    // SAFETY: live player pointer with build-matched field offsets.
    let (no_textures, state) = unsafe { (p.add(no_textures_at).read(), p.add(state_at).read()) };
    if no_textures != 0 || usize::from(state) != playing {
        return result;
    }
    // SAFETY: as above.
    let set = unsafe { p.add(set_at).cast::<u32>().read_unaligned() };
    if set as usize >= sets {
        return result;
    }
    let mut present = Vec::with_capacity(planes);
    for plane in 0..planes {
        // SAFETY: as above; each plane entry is `plane_stride` bytes `{ptr: u64, allocate: u32}`.
        let (buffer, allocate) = unsafe {
            let at = p.add(sets_at + set_stride * set as usize + plane_stride * plane);
            (at.cast::<u64>().read_unaligned(), at.add(8).cast::<u32>().read_unaligned())
        };
        if allocate != 0 && buffer != 0 {
            present.push((plane as u32, buffer as usize));
        }
    }
    if !present.is_empty() {
        let win_a = WINDOW_GLOBALS[0].load(Ordering::Relaxed);
        let (window_a, window_size, window_b) = if win_a != 0 {
            // SAFETY: title globals inside the mapped image (8 bytes each).
            let read = |i: usize| unsafe {
                (WINDOW_GLOBALS[i].load(Ordering::Relaxed) as *const usize).read_volatile()
            };
            (read(0), read(1), read(2))
        } else {
            (0, 0, 0)
        };
        victory_hle::texevents::video_written(window_a, window_size, window_b, &present);
    }
    result
}

/// Installs build-matched texture-event detours in the mapped title image at `base`.
/// Must be called after `victory_loader::load` and before title code runs.
pub(crate) fn install_texture_hooks(blake3_hex: &str, base: usize) {
    let Some(hooks) = victory_game::hooks::texture_hooks(blake3_hex) else {
        return;
    };
    if std::env::var_os("VICTORY_ALIGN_CONSTANTS").is_none_or(|v| v != "0")
        && !hooks.constant_alignments.is_empty()
    {
        let patched = hooks
            .constant_alignments
            .iter()
            .filter(|&&rva| {
                // SAFETY: `blake3_hex` matched the build table, `base` is the mapped
                // image, `patch` verifies the 6-byte immediate before writing, and no
                // title code is running yet.
                match unsafe {
                    victory_loader::patch(
                        base + rva,
                        &[0x41, 0xB8, 0x10, 0, 0, 0],
                        &[0x41, 0xB8, 0, 1, 0, 0],
                    )
                } {
                    Ok(()) => true,
                    Err(e) => {
                        eprintln!(
                            "hook           constant alignment at +{rva:#x} not patched: {e}"
                        );
                        false
                    }
                }
            })
            .count();
        println!(
            "hook           constant_alignments patched {patched}/{} sites to 256-byte alignment",
            hooks.constant_alignments.len()
        );
    }
    if let Some(w) = hooks.pager_windows {
        WINDOW_GLOBALS[0].store(base + w.window_a, Ordering::Relaxed);
        WINDOW_GLOBALS[1].store(base + w.window_size, Ordering::Relaxed);
        WINDOW_GLOBALS[2].store(base + w.window_b, Ordering::Relaxed);
    }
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
    if let Some(f) = hooks.tex_unlock {
        // SAFETY: as above.
        match unsafe {
            victory_loader::detour(
                base + f.rva,
                f.entry,
                f.rip_relative,
                tex_unlocking as *const () as usize,
                &TEX_UNLOCK,
            )
        } {
            Ok(()) => {
                println!(
                    "hook           tex_unlock at +{:#x} (CPU texture unlock upload active)",
                    f.rva
                );
            }
            Err(e) => {
                eprintln!("hook           tex_unlock at +{:#x} not placed: {e}", f.rva);
            }
        }
    }
    if let Some(v) = hooks.video_planes {
        let fields = [
            v.no_textures_at,
            v.state_at,
            v.playing,
            v.set_at,
            v.sets_at,
            v.set_stride,
            v.plane_stride,
            v.sets,
            v.planes,
        ];
        for (slot, value) in VIDEO_FIELDS.iter().zip(fields) {
            slot.store(value, Ordering::Relaxed);
        }
        let f = v.writeback;
        // SAFETY: as above.
        match unsafe {
            victory_loader::detour(
                base + f.rva,
                f.entry,
                f.rip_relative,
                planes_written_back as *const () as usize,
                &VIDEO_WRITEBACK,
            )
        } {
            Ok(()) => {
                println!(
                    "hook           video_planes at +{:#x} (video plane upload active)",
                    f.rva
                );
            }
            Err(e) => {
                eprintln!("hook           video_planes at +{:#x} not placed: {e}", f.rva);
            }
        }
    }
    if let Some(wc) = hooks.wc_demand
        && victory_hle::wcdemand::enabled()
    {
        let entries = [
            ("wc_heap_alloc", wc.alloc, wc_heap_alloc as *const () as usize, &WC_HEAP_ALLOC),
            ("wc_heap_free", wc.free, wc_heap_free as *const () as usize, &WC_HEAP_FREE),
        ];
        // Verify both prologues before detouring either.
        // SAFETY: `base` is the mapped title image; entry bytes are readable.
        let mismatch = entries.iter().find(|(_, f, ..)| {
            let bytes =
                unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) };
            bytes != f.entry
        });
        if let Some((name, f, ..)) = mismatch {
            eprintln!("hook           {name} at +{:#x} prologue mismatch; wcdemand disabled", f.rva);
        } else {
            let placed = entries.iter().all(|&(name, f, hook, orig)| {
                // SAFETY: verified prologue bytes before title code runs.
                match unsafe { victory_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, orig) } {
                    Ok(()) => true,
                    Err(e) => {
                        eprintln!("hook           {name} at +{:#x} not placed: {e}", f.rva);
                        false
                    }
                }
            });
            if placed {
                victory_hle::wcdemand::arm(base + wc.allocator);
                let patched = wc
                    .wc_heap
                    .iter()
                    .filter(|&&(rva, size)| {
                        // SAFETY: verified 8-byte size entry in mapped image before title runs.
                        unsafe {
                            victory_loader::patch(
                                base + rva,
                                &size.to_le_bytes(),
                                &WC_HEAP_VIRTUAL_SIZE.to_le_bytes(),
                            )
                        }
                        .is_ok()
                    })
                    .count();
                println!(
                    "hook           wcdemand active (alloc +{:#x}, free +{:#x}, {patched}/{} heap sizes -> {:#x})",
                    wc.alloc.rva,
                    wc.free.rva,
                    wc.wc_heap.len(),
                    WC_HEAP_VIRTUAL_SIZE
                );
            }
        }
    }
}
