//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, texture copies out of one, and constant buffers filled
/// at their place ([`HostList::place_constants`]).
pub(super) static STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// A list's buffer for the constant buffers the card fills at their place
/// ([`HostList::place_constants`]): places of 256 bytes cut front to back,
/// free again when the list is reset (its submissions have run), the buffer
/// kept from recording to recording and doubled when full.
#[derive(Default)]
pub(super) struct Arena {
    buffer: Option<(ID3D12Resource, u64)>,
    used: u64,
    /// The buffer was left readable as constants in this recording (else in
    /// the common state, as at the start of every recording).
    readable: bool,
}

impl Arena {
    /// The least a new buffer holds.
    const LEAST: u64 = 64 << 10;

    /// A place of `bytes` (a multiple of 256): the buffer, the offset in it,
    /// whether the buffer is readable as constants now (else common), and a
    /// buffer it replaced, which the list keeps until it is reset. `make`
    /// makes a buffer of that many bytes.
    pub(super) fn take(
        &mut self,
        bytes: u64,
        make: impl FnOnce(u64) -> Option<ID3D12Resource>,
    ) -> Option<(ID3D12Resource, u64, bool, Option<ID3D12Resource>)> {
        let fits = self.buffer.as_ref().is_some_and(|(_, cap)| self.used + bytes <= *cap);
        let mut replaced = None;
        if !fits {
            let cap = self.buffer.as_ref().map_or(0, |(_, cap)| *cap);
            let new = (cap * 2).max(bytes).max(Self::LEAST).next_power_of_two();
            let made = make(new)?;
            replaced = self.buffer.replace((made, new)).map(|(old, _)| old);
            self.used = 0;
            self.readable = false;
        }
        let (buffer, _) = self.buffer.as_ref()?;
        let at = self.used;
        self.used += bytes;
        let readable = std::mem::replace(&mut self.readable, true);
        Some((buffer.clone(), at, readable, replaced))
    }

    /// The list was reset: every place is free, and the buffer is common.
    pub(super) fn reset(&mut self) {
        self.used = 0;
        self.readable = false;
    }
}

/// Whether a descriptor table's constant buffer behind a copy at its place is
/// filled on the card at its place ([`HostList::place_constants`]; on by
/// default, `VICTORY_CONSTANTS_IN_PLACE=0`: on the CPU at submission).
fn constants_in_place() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CONSTANTS_IN_PLACE").is_none_or(|v| v != "0"))
}

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether the list copies out of upload memory given the source's
    /// bytes at submission (not out of what shaders wrote).
    #[allow(dead_code)]
    pub(super) fn from_upload(&self) -> bool {
        self.from.is_some()
    }

    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if !free && self.from.is_none() {
            return None;
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return None;
        }
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        const VERIFY_CHUNK: usize = 64 << 10;
        let mut there = vec![0u8; self.len.min(VERIFY_CHUNK)];
        let mut dst = self.dst as *const u8;
        for expected in bytes.chunks(VERIFY_CHUNK) {
            let actual = &mut there[..expected.len()];
            if !read_into(dst, actual) || actual != expected {
                return None;
            }
            dst = dst.wrapping_add(expected.len());
        }
        Some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads one of `ranges` on the CPU.
pub(super) fn read_by(runs: &[&HostList], mut ranges: Vec<(usize, usize)>) -> bool {
    join_ranges(&mut ranges, []);
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            &Step::Copy(_, src, len) | &Step::Fill(_, src, len, _) => touches(&ranges, src, src + len),
            Step::Texture(staging) => {
                let (at, len) = staging.memory();
                touches(&ranges, at, at + len)
            }
            &Step::Plane((at, len), _) => touches(&ranges, at, at.saturating_add(len)),
            Step::Host(_, (from, to)) => touches(&ranges, *from, *to),
            Step::Placed(p) => p.from.is_some() && touches(&ranges, p.src, p.src + p.len),
            _ => false,
        })
    })
}

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
pub(super) unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    let enhanced = *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    });
    // SAFETY: the caller's.
    unsafe {
        if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64).filter(|s| s.written() && !s.in_place())
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place()) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        unsafe { wait_for_all(host, &self.list) };
        match (&own, &scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    unsafe {
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        wait_for_all(host, &self.list);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64) };
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        unsafe { wait_for_all(host, &self.list) };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        let from = scratch.map(|s| s.2 as usize);
        deferred.forward.placed(dst, src, len, from.is_some());
        deferred.has_placed = true;
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from,
        }));
        deferred.title_written();
        self.changed_something();
        true
    }

    /// For a descriptor table's constant buffer over `[at, at + len)` of title
    /// memory that a copy at its place earlier in the list wrote: a buffer of
    /// the list's that the card fills here, at this place of the list, out of
    /// the host copy of those bytes, and its address; the slot shows that
    /// instead of upload memory filled on the CPU at submission
    /// (`VICTORY_CONSTANTS_IN_PLACE=0`: filled at submission, as before).
    ///
    /// The title copies a few hundred bytes into its ring of constants and a
    /// draw behind the copy in the same list reads them. Filled on the CPU, the
    /// fill had to wait for the flights in the air, which may write the copy's
    /// source (always, run gameplay-forward-why, 2026-11-29: 0.44 such fills a
    /// frame, the submission stood about 27 ms each time). On the card, behind
    /// the copy and behind the flights, the bytes are those the console's card
    /// reads at the draw, and nothing waits. (A view of the host copy itself
    /// would do without the copy, but constant buffers begin at multiples of
    /// 256 bytes and the ring's entries do not.)
    pub(crate) fn place_constants(&self, at: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        if !on() || !constants_in_place() || len == 0 || !self.deferred().forward.covers(at, len) {
            return None;
        }
        let host = host()?;
        let from = crate::shadow::peek(at as u64, len as u64).filter(|s| !s.in_place())?;
        // A place in the list's own buffer (one of its own each time before:
        // 8.8 a frame, each new memory waited for, run constants-in-place).
        let (buffer, offset, readable) = {
            let mut arena = self.constants.lock().unwrap_or_else(|e| e.into_inner());
            let Some(place) = arena.take((len as u64).next_multiple_of(256), |bytes| {
                let made = host.uav_buffer(bytes)?;
                name(&made, || "constant buffers filled at their place".into());
                Some(made)
            }) else {
                return None;
            };
            if let Some(old) = place.3 {
                // Lists recorded so far still read it until the list is reset.
                self.keep(&old);
            }
            (place.0, place.1, place.2)
        };
        // What the title's CPU wrote of it goes first (as for any read of it).
        from.refresh(self, at as u64, len as u64);
        // SAFETY: an open list; live buffers (the list holds both), the range
        // inside each.
        unsafe {
            wait_for_all(host, &self.list);
            if readable {
                // Earlier places were read as constants above; the barrier is
                // also behind those draws.
                self.list.ResourceBarrier(&[transition(
                    &buffer,
                    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
            self.list.CopyBufferRegion(&buffer, offset, &from.buffer, from.offset(at as u64), len as u64);
            self.list.ResourceBarrier(&[transition(
                &buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            )]);
        }
        self.keep(&buffer);
        STATS[4].fetch_add(1, Ordering::Relaxed);
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + offset;
        Some((buffer, gpu))
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            wait_for_all(host, &self.list);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            wait_for_all(host, &self.list);
        }
        Some(between)
    }

    /// A buffer on the card for this recording alone.
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let buffer = host.uav_buffer(len.next_multiple_of(1 << 16))?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}


/// A fill of a list's upload memory that lies inside the destination of a
/// copy at its place earlier in the same list reads the copy's source instead
/// (`VICTORY_FORWARD_FILLS=0`: the destination, as before).
///
/// The title copies a few hundred bytes into its ring of constants and a draw
/// behind it in the same list reads them as a constant buffer. The ring lies
/// in memory the skinning passes in the air are declared to write, so the
/// fill could not be done now, nor on the card in front of the lists (it
/// stands behind the copy): the submission waited for the flights, about
/// 27 ms each time, 0.18 times a frame (`BEHIND_PLACED`, runs s1-s3 and the
/// log's own detail lines, 2026-11-29: always the same list, the fill exactly
/// the copy's bytes). Yet the copy writes every byte the fill reads, out of
/// upload memory that took its source's bytes at submission: the fill holds
/// those bytes whatever the flights write, and reads them where they are.
///
/// Only where nothing between the copy and the fill may write the fill's
/// bytes or the copy's source on the CPU at submission (a copy or another copy
/// at its place over them, work of ours; not shaders of the list, whose
/// writes neither the fill nor the copy's source sees), within
/// [`FORWARD_BACK`] steps, and only for a copy out of upload memory.
#[cfg(test)]
mod arena_tests {
    use super::Arena;
    use windows::core::Interface;

    /// Places follow one another, the buffer doubles when full (the old one
    /// handed back to be kept), and a reset frees them all.
    #[test]
    fn places_are_cut_front_to_back_and_free_again_at_a_reset() {
        let Some(host) = crate::host::host() else { return };
        let make = |bytes| host.uav_buffer(bytes);
        let mut arena = Arena::default();
        let a = arena.take(256, make).unwrap();
        assert_eq!((a.1, a.2, a.3.is_none()), (0, false, true), "first: at 0, common, nothing replaced");
        let b = arena.take(512, make).unwrap();
        assert_eq!((b.1, b.2), (256, true));
        assert_eq!(a.0.as_raw(), b.0.as_raw(), "the same buffer");
        // Past 64 KiB: a new one of 128 KiB, the old one handed back.
        let c = arena.take(64 << 10, make).unwrap();
        assert_eq!((c.1, c.2), (0, false));
        assert!(c.3.is_some_and(|old| old.as_raw() == a.0.as_raw()));
        // SAFETY: plain query of a live buffer.
        assert_eq!(unsafe { c.0.GetDesc() }.Width, 128 << 10);
        arena.reset();
        let d = arena.take(256, make).unwrap();
        assert_eq!((d.1, d.2, d.3.is_none()), (0, false, true));
        assert_eq!(d.0.as_raw(), c.0.as_raw(), "kept from recording to recording");
    }
}

pub(super) mod forward {
    /// The most copies at their place a list keeps notes of (the oldest go).
    pub(in crate::host) const MOST: usize = 64;

    pub(in crate::host) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_FORWARD_FILLS").is_none_or(|v| v != "0"))
    }

    fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
        a.0 < b.1 && b.0 < a.1
    }

    /// A copy at its place: destination, source, bytes, and whether it copies
    /// out of upload memory given the source's bytes at submission.
    #[derive(Clone, Copy, Debug)]
    struct Note {
        dst: usize,
        src: usize,
        len: usize,
        upload: bool,
    }

    /// The copies at their place a list recorded that a later fill may read
    /// through, kept as its steps are recorded (a backward look over the
    /// steps found none: thousands of refreshes lie between such a copy and
    /// its fill, run gameplay-forward2, 2026-11-29).
    #[derive(Default)]
    pub(in crate::host) struct Notes(Vec<Note>);

    impl Notes {
        /// A copy at its place was recorded. One whose source it writes reads
        /// through no more.
        pub(in crate::host) fn placed(&mut self, dst: usize, src: usize, len: usize, upload: bool) {
            let to = (dst, dst.saturating_add(len));
            self.0.retain(|n| !meet((n.src, n.src.saturating_add(n.len)), to));
            if self.0.len() >= MOST {
                self.0.remove(0);
            }
            self.0.push(Note { dst, src, len, upload });
        }

        /// Title memory `[dst, dst + len)` is written on the CPU at submission
        /// (a copy): a copy whose destination or source it touches reads
        /// through no more.
        pub(in crate::host) fn written(&mut self, dst: usize, len: usize) {
            let w = (dst, dst.saturating_add(len));
            self.0.retain(|n| !meet((n.dst, n.dst.saturating_add(n.len)), w) && !meet((n.src, n.src.saturating_add(n.len)), w));
        }

        /// Work that may write any title memory was recorded.
        pub(in crate::host) fn clear(&mut self) {
            self.0.clear();
        }

        /// Whether the latest copy at its place over `[at, at + len)` covers
        /// all of it (out of upload memory or out of what shaders wrote).
        pub(in crate::host) fn covers(&self, at: usize, len: usize) -> bool {
            let range = (at, at.saturating_add(len));
            len > 0
                && self
                    .0
                    .iter()
                    .rev()
                    .find(|n| meet((n.dst, n.dst.saturating_add(n.len)), range))
                    .is_some_and(|n| n.dst <= range.0 && range.1 <= n.dst + n.len)
        }

        /// Where a fill of `[src, src + len)` recorded now reads: the source
        /// of the latest copy at its place over its bytes if that covers them
        /// all and copies out of upload memory, else `src`.
        pub(in crate::host) fn source(&self, src: usize, len: usize) -> usize {
            let fill = (src, src.saturating_add(len));
            if len == 0 {
                return src;
            }
            match self.0.iter().rev().find(|n| meet((n.dst, n.dst.saturating_add(n.len)), fill)) {
                Some(n) if n.upload && n.dst <= fill.0 && fill.1 <= n.dst + n.len => n.src + (fill.0 - n.dst),
                _ => src,
            }
        }
    }

    /// How a step of a submission looks to [`at_submission`], in the order the
    /// card runs them.
    #[derive(Clone, Copy, Debug)]
    pub(in crate::host) enum Step {
        /// A copy at its place (destination, source, bytes), out of upload
        /// memory or out of what shaders wrote.
        Placed { dst: usize, src: usize, len: usize },
        /// Title memory written on the CPU at submission (a copy).
        Written(usize, usize),
        /// Shaders write this title memory.
        Shaders(usize, usize),
        /// Work of ours that may write any title memory.
        Anything,
        /// A fill of upload memory out of title memory.
        Fill { src: usize, len: usize },
        /// Anything else.
        Other,
    }

    /// The fills of a submission (by their place in `steps`) that read a copy
    /// at its place's source instead of its destination, and that source.
    ///
    /// For a copy out of what shaders wrote too ([`Notes`] takes only those
    /// out of upload memory, and the copies these fills stood behind were
    /// all of the other kind: the title's heap is declared written whole, run
    /// gameplay-forward3, 2026-11-29). Such a copy reads, on the card at its
    /// place, its source's host copy; the fill reads title memory on the CPU
    /// at submission. The two hold the same bytes where no flight in the air
    /// writes the source (`flights`, joined and in order: what lands has
    /// landed) and no shader of this submission ahead of the copy does
    /// (refreshes at submission bring the title's own writes into both). So a
    /// fill the flights stop (it reads what they write) and that lies wholly
    /// in the latest copy over its bytes reads that copy's source, if those
    /// hold, and if nothing on the CPU wrote the source or the destination
    /// after the copy (a copy, another copy at its place over the source,
    /// work of ours).
    /// Why [`at_submission`] left the fills the flights stop alone, since the
    /// last frame line: no copy at its place over them, one that does not
    /// cover them all, a source the flights write, a source shaders ahead of
    /// the copy write; and those it moved.
    pub(in crate::host) static WHY: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

    pub(in crate::host) fn at_submission(steps: &[Step], flights: &[(usize, usize)]) -> Vec<(usize, usize)> {
        use std::sync::atomic::Ordering::Relaxed;
        let touched = |from: usize, to: usize| {
            let at = flights.partition_point(|r| r.1 <= from);
            flights.get(at).is_some_and(|r| r.0 < to)
        };
        // Copies at their place: destination, source, bytes, and how many of
        // the shader writes seen so far stood ahead of it.
        let mut notes: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut shaders: Vec<(usize, usize)> = Vec::new();
        let mut out = Vec::new();
        for (i, step) in steps.iter().enumerate() {
            match *step {
                Step::Placed { dst, src, len } => {
                    let to = (dst, dst.saturating_add(len));
                    notes.retain(|n| !meet((n.1, n.1.saturating_add(n.2)), to));
                    if notes.len() >= MOST {
                        notes.remove(0);
                    }
                    notes.push((dst, src, len, shaders.len()));
                }
                Step::Written(from, to) => {
                    notes.retain(|n| !meet((n.0, n.0 + n.2), (from, to)) && !meet((n.1, n.1 + n.2), (from, to)));
                }
                Step::Shaders(from, to) => shaders.push((from, to)),
                Step::Anything => notes.clear(),
                Step::Other => {}
                Step::Fill { src, len } => {
                    let fill = (src, src.saturating_add(len));
                    if len == 0 || !touched(fill.0, fill.1) {
                        continue;
                    }
                    let Some(&(dst, from, n, ahead)) = notes.iter().rev().find(|n| meet((n.0, n.0 + n.2), fill)) else {
                        WHY[0].fetch_add(1, Relaxed);
                        continue;
                    };
                    if fill.0 < dst || fill.1 > dst + n {
                        WHY[1].fetch_add(1, Relaxed);
                        continue;
                    }
                    let moved = from + (fill.0 - dst);
                    let read = (moved, moved + len);
                    if touched(read.0, read.1) {
                        WHY[2].fetch_add(1, Relaxed);
                        continue;
                    }
                    if shaders[..ahead].iter().any(|&w| meet(w, read)) {
                        WHY[3].fetch_add(1, Relaxed);
                        continue;
                    }
                    WHY[4].fetch_add(1, Relaxed);
                    out.push((i, moved));
                }
            }
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const FLIGHTS: [(usize, usize); 1] = [(0x1000, 0x2000)];

        fn fill(src: usize, len: usize) -> Step {
            Step::Fill { src, len }
        }

        fn copy(dst: usize, src: usize, len: usize) -> Step {
            Step::Placed { dst, src, len }
        }

        #[test]
        fn a_stopped_fill_behind_a_copy_reads_its_source() {
            let steps = [copy(0x1100, 0x9000, 0x100), Step::Other, fill(0x1100, 0x100), fill(0x1140, 0x20)];
            assert_eq!(at_submission(&steps, &FLIGHTS), [(2, 0x9000), (3, 0x9040)]);
        }

        #[test]
        fn a_fill_the_flights_do_not_stop_is_left_alone() {
            // Its bytes are no flight's: it reads them where they are.
            let steps = [copy(0x3100, 0x9000, 0x100), fill(0x3100, 0x100)];
            assert!(at_submission(&steps, &FLIGHTS).is_empty());
        }

        #[test]
        fn a_source_the_flights_or_earlier_shaders_write_is_not_read() {
            // The flights write the source.
            let steps = [copy(0x1100, 0x1800, 0x100), fill(0x1100, 0x100)];
            assert!(at_submission(&steps, &FLIGHTS).is_empty());
            // A shader of the submission ahead of the copy writes it.
            let steps = [Step::Shaders(0x9000, 0x9010), copy(0x1100, 0x9000, 0x100), fill(0x1100, 0x100)];
            assert!(at_submission(&steps, &FLIGHTS).is_empty());
            // One behind the copy does not matter to it.
            let steps = [copy(0x1100, 0x9000, 0x100), Step::Shaders(0x9000, 0x9010), fill(0x1100, 0x100)];
            assert_eq!(at_submission(&steps, &FLIGHTS), [(2, 0x9000)]);
        }

        #[test]
        fn cpu_writes_after_the_copy_stop_it() {
            for between in [Step::Written(0x1180, 0x1190), Step::Written(0x9010, 0x9020), Step::Anything, copy(0x9000, 0x5000, 0x10)] {
                let steps = [copy(0x1100, 0x9000, 0x100), between, fill(0x1100, 0x100)];
                assert!(at_submission(&steps, &FLIGHTS).is_empty(), "{between:?}");
            }
            let steps = [copy(0x1100, 0x9000, 0x100), Step::Written(0x4000, 0x4100), fill(0x1100, 0x100)];
            assert_eq!(at_submission(&steps, &FLIGHTS), [(2, 0x9000)]);
        }

        #[test]
        fn a_fill_not_wholly_in_the_latest_copy_is_left_alone() {
            let steps = [copy(0x1100, 0x9000, 0x80), fill(0x1100, 0x100)];
            assert!(at_submission(&steps, &FLIGHTS).is_empty());
            let steps = [copy(0x1100, 0x9000, 0x100), copy(0x1180, 0xa000, 0x10), fill(0x1100, 0x100)];
            assert!(at_submission(&steps, &FLIGHTS).is_empty());
            let steps = [fill(0x1100, 0x100), copy(0x1100, 0x9000, 0x100)];
            assert!(at_submission(&steps, &FLIGHTS).is_empty(), "the copy behind it");
        }

        fn notes(list: &[(usize, usize, usize, bool)]) -> Notes {
            let mut n = Notes::default();
            for &(dst, src, len, upload) in list {
                n.placed(dst, src, len, upload);
            }
            n
        }

        #[test]
        fn a_fill_inside_a_copy_reads_its_source() {
            let n = notes(&[(0x1000, 0x9000, 0x100, true)]);
            assert_eq!(n.source(0x1000, 0x100), 0x9000);
            assert_eq!(n.source(0x1040, 0x20), 0x9040);
        }

        #[test]
        fn a_fill_not_wholly_inside_reads_where_it_did() {
            let n = notes(&[(0x1000, 0x9000, 0x100, true)]);
            assert_eq!(n.source(0x0ff0, 0x20), 0x0ff0);
            assert_eq!(n.source(0x10f0, 0x20), 0x10f0);
            assert_eq!(Notes::default().source(0x1000, 0x10), 0x1000);
        }

        #[test]
        fn a_copy_out_of_what_shaders_wrote_is_not_read_through() {
            let n = notes(&[(0x1000, 0x9000, 0x100, false)]);
            assert_eq!(n.source(0x1000, 0x100), 0x1000);
        }

        #[test]
        fn writes_after_the_copy_stop_it() {
            // Over the fill's bytes.
            let mut n = notes(&[(0x1000, 0x9000, 0x100, true)]);
            n.written(0x1080, 0x10);
            assert_eq!(n.source(0x1000, 0x100), 0x1000);
            // Over the copy's source.
            let mut n = notes(&[(0x1000, 0x9000, 0x100, true)]);
            n.written(0x9010, 0x10);
            assert_eq!(n.source(0x1000, 0x100), 0x1000);
            // A later copy at its place over the source.
            let n = notes(&[(0x1000, 0x9000, 0x100, true), (0x9000, 0x5000, 0x10, true)]);
            assert_eq!(n.source(0x1000, 0x100), 0x1000);
            // Work of ours.
            let mut n = notes(&[(0x1000, 0x9000, 0x100, true)]);
            n.clear();
            assert_eq!(n.source(0x1000, 0x100), 0x1000);
            // Elsewhere: no matter.
            let mut n = notes(&[(0x1000, 0x9000, 0x100, true)]);
            n.written(0x4000, 0x100);
            assert_eq!(n.source(0x1000, 0x100), 0x9000);
        }

        #[test]
        fn the_latest_copy_over_the_fill_is_the_one_read() {
            let n = notes(&[(0x1000, 0x9000, 0x100, true), (0x1000, 0xa000, 0x100, true)]);
            assert_eq!(n.source(0x1000, 0x100), 0xa000);
            // A later partial one over the fill's bytes: not through either.
            let n = notes(&[(0x1000, 0x9000, 0x100, true), (0x1080, 0xa000, 0x10, true)]);
            assert_eq!(n.source(0x1000, 0x100), 0x1000);
        }

        #[test]
        fn a_range_is_covered_by_the_latest_copy_over_it_whatever_its_source() {
            let n = notes(&[(0x1000, 0x9000, 0x100, false)]);
            assert!(n.covers(0x1000, 0x100) && n.covers(0x1040, 0x10));
            assert!(!n.covers(0x0ff0, 0x20) && !n.covers(0x4000, 0x10) && !n.covers(0x1000, 0));
            let n = notes(&[(0x1000, 0x9000, 0x100, true), (0x1080, 0xa000, 0x10, true)]);
            assert!(!n.covers(0x1000, 0x100), "a later partial copy over it");
            assert!(n.covers(0x1080, 0x10));
        }

        #[test]
        fn only_so_many_are_kept() {
            let mut n = notes(&[(0x1000, 0x9000, 0x100, true)]);
            for i in 0..MOST {
                n.placed(0x100_0000 + i * 0x1000, 0x200_0000 + i * 0x1000, 0x10, true);
            }
            assert_eq!(n.source(0x1000, 0x100), 0x1000, "the oldest went");
        }
    }
}
