//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() { 256 << 20 } else { 768 << 20 }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let _kind = crate::host::waiting_for(crate::host::wait_kind::SEND);
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    total_bytes: u64,
    total_ranges: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 1024;
/// Chunk size for splitting large memcpy moves across worker threads.
const MOVE_CHUNK: usize = 256 << 10;
const FAST_MOVE_CHUNK: usize = 128 << 10;
/// Minimum total bytes before waking the worker pool in `send::take`.
const PARALLEL_BYTES_THRESHOLD: u64 = 128 << 10;
/// Stack-buffer pairs before flushing to write-combining upload memory so
/// writes issue contiguous SIMD bursts instead of 8-byte WC partials.
const WC_PAIR_BUF: usize = 256;

#[inline]
unsafe fn flush_wc_pairs(dst: *mut [u32; 2], buf: &[[u32; 2]], count: usize) -> *mut [u32; 2] {
    if count > 0 {
        // SAFETY: caller guarantees `dst` has room for `count` pairs and does not overlap `buf`.
        unsafe {
            std::ptr::copy_nonoverlapping(buf.as_ptr(), dst, count);
            dst.add(count)
        }
    } else {
        dst
    }
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    let fast_send = crate::toggled!("VICTORY_FAST_CARD_SEND");
    let move_chunk = if fast_send { FAST_MOVE_CHUNK } else { MOVE_CHUNK };
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut fast_chunks: Vec<(usize, usize, usize)> = Vec::with_capacity(dirty.len());
    let mut fast_work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    let mut short_runs_flat: Vec<(usize, usize)> = Vec::new();
    let mut fast_short_work: Vec<(usize, std::ops::Range<usize>, usize)> = Vec::new();
    let mut move_bytes = 0u64;
    let mut move_count = 0u64;
    let mut total_words = 0u64;
    let mut total_ranges = 0u64;
    for (shadow, ranges) in dirty {
        total_ranges += ranges.len() as u64;
        let from = shadow.card_data() as usize;
        let mut runs = Vec::new();
        let mut words = 0usize;
        let short_start = short_runs_flat.len();
        for &(a, b) in ranges {
            let len = b - a;
            if short(&(a, b)) {
                words += len / 4;
                if fast_send {
                    short_runs_flat.push((a, b));
                }
            } else {
                runs.push((a, at, len));
                move_bytes += len as u64;
                move_count += 1;
                let mut off = 0usize;
                while off < len {
                    let n = (len - off).min(move_chunk);
                    fast_chunks.push((from + a + off, at as usize + off, n));
                    off += n;
                }
                at += (len as u64).next_multiple_of(16);
            }
        }
        let pairs_at = at;
        if words > 0 {
            let mut pair_off = pairs_at as usize;
            if fast_send {
                let short_end = short_runs_flat.len();
                let mut pos = short_start;
                while pos < short_end {
                    let end = (pos + RUNS_AT_A_TIME).min(short_end);
                    let cw: usize = short_runs_flat[pos..end].iter().map(|&(a, b)| (b - a) / 4).sum();
                    fast_short_work.push((from, pos..end, pair_off));
                    pair_off += cw * 8;
                    pos = end;
                }
            } else {
                for chunk in ranges.chunks(RUNS_AT_A_TIME) {
                    let cw: usize = chunk.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
                    if cw > 0 {
                        fast_work.push((from, chunk, pair_off));
                        pair_off += cw * 8;
                    }
                }
            }
        }
        total_words += words as u64;
        copies.push(Copy { runs, pairs: (pairs_at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let base = memory.data;
    let n_chunks = fast_chunks.len();
    let n_work = if fast_send { fast_short_work.len() } else { fast_work.len() };
    let total = n_chunks + n_work;
    let total_payload_bytes = move_bytes + total_words * 8;
    if total > 0 {
        let do_item = |i: usize, buf: &mut [[u32; 2]; WC_PAIR_BUF]| {
            if i < n_chunks {
                let (src, dst_off, len) = fast_chunks[i];
                // SAFETY: disjoint ranges of CPU-side shadow and upload memory.
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, (base + dst_off) as *mut u8, len) };
            } else if fast_send {
                let (from, ref range, dst_off) = fast_short_work[i - n_chunks];
                let mut to = (base + dst_off) as *mut [u32; 2];
                let mut buffered = 0usize;
                for &(a, b) in &short_runs_flat[range.clone()] {
                    for offset in (a..b).step_by(4) {
                        // SAFETY: inside the copy's mapping; buffered in L1 then flushed
                        // as contiguous SIMD bursts into WC upload memory.
                        let word = unsafe { ((from + offset) as *const u32).read_unaligned() };
                        buf[buffered] = [offset as u32, word];
                        buffered += 1;
                        if buffered == WC_PAIR_BUF {
                            to = unsafe { flush_wc_pairs(to, buf, buffered) };
                            buffered = 0;
                        }
                    }
                }
                if buffered > 0 {
                    let _ = unsafe { flush_wc_pairs(to, buf, buffered) };
                }
            } else {
                let (from, ranges, dst_off) = fast_work[i - n_chunks];
                let mut to = (base + dst_off) as *mut [u32; 2];
                let mut buffered = 0usize;
                for &(a, b) in ranges.iter().filter(|r| short(r)) {
                    for offset in (a..b).step_by(4) {
                        // SAFETY: inside the copy's mapping; buffered in L1 then flushed
                        // as contiguous SIMD bursts into WC upload memory.
                        let word = unsafe { ((from + offset) as *const u32).read_unaligned() };
                        buf[buffered] = [offset as u32, word];
                        buffered += 1;
                        if buffered == WC_PAIR_BUF {
                            to = unsafe { flush_wc_pairs(to, buf, buffered) };
                            buffered = 0;
                        }
                    }
                }
                if buffered > 0 {
                    let _ = unsafe { flush_wc_pairs(to, buf, buffered) };
                }
            }
        };
        if fast_send && (total <= 1 || total_payload_bytes < PARALLEL_BYTES_THRESHOLD) {
            let mut buf = [[0u32; 2]; WC_PAIR_BUF];
            for i in 0..total {
                do_item(i, &mut buf);
            }
        } else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let max_workers = if fast_send { 8 } else { 6 };
            let n_workers = total.min(max_workers);
            crate::land::each_under(n_workers, &|_w| {
                let mut buf = [[0u32; 2]; WC_PAIR_BUF];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= total {
                        break;
                    }
                    do_item(i, &mut buf);
                }
            });
        }
    }
    STATS[0].fetch_add(move_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(move_count, Ordering::Relaxed);
    STATS[2].fetch_add(total_words, Ordering::Relaxed);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own {
        memory,
        copies,
        total_bytes: move_bytes + total_words * 4,
        total_ranges,
    })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, &self.memory.buffer, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.memory.buffer.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// Total bytes and ranges accounted for by this send.
    #[inline]
    pub(super) fn stats(&self) -> (u64, u64) {
        (self.total_bytes, self.total_ranges)
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}
