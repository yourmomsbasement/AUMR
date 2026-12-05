//! Sparse timestamps on the existing direct queue. The query and its read-back
//! follow the same lifetime as the command list or the completed card plan.
//! Reading results adds no fence, submission or wait.
use super::*;
use std::sync::atomic::AtomicU64;

const KINDS: [&str; 5] = [
    "card copies",
    "card hash",
    "card compare",
    "card steps",
    "indirect clamp",
];
static CALLS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static SEQUENCE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static RESULTS: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
static POOL: Mutex<Vec<Pair>> = Mutex::new(Vec::new());

struct Pair {
    heap: ID3D12QueryHeap,
    buffer: ID3D12Resource,
    frequency: u64,
}

pub(crate) struct Sample {
    pair: Option<Pair>,
    kind: usize,
}

impl Pair {
    fn new(host: &Host) -> Option<Self> {
        let mut heap = None;
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: 2,
            NodeMask: 0,
        };
        // SAFETY: live direct queue and device, a valid query description.
        let frequency = unsafe {
            host.device.CreateQueryHeap(&desc, &mut heap).ok()?;
            host.queue.GetTimestampFrequency().ok()?
        };
        (frequency != 0).then_some(())?;
        Some(Self {
            heap: heap?,
            buffer: host.read_back_buffer(16)?.resource,
            frequency,
        })
    }

    fn ticks(&self, clear: bool) -> Option<[u64; 2]> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: this buffer is CPU accessible and contains two timestamp
        // values. It is only read after the owning list or plan retires.
        unsafe {
            self.buffer.Map(0, None, Some(&mut ptr)).ok()?;
            let p = ptr.cast::<[u64; 2]>();
            let ticks = if clear {
                p.write([0; 2]);
                Some([0; 2])
            } else {
                Some(p.read())
            };
            self.buffer.Unmap(0, None);
            ticks
        }
    }
}

pub(crate) fn begin(kind: usize, list: &ID3D12GraphicsCommandList) -> Option<Sample> {
    if !crate::draw::phase::on() {
        return None;
    }
    CALLS[kind].fetch_add(1, Ordering::Relaxed);
    // Scramble the counter so a repeating pattern of small and large passes
    // does not always sample the same pass of the frame.
    let i = SEQUENCE[kind].fetch_add(1, Ordering::Relaxed);
    if i.wrapping_mul(0x9e3779b97f4a7c15) >> 58 != 0 {
        return None;
    }
    let free = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let pair = free.or_else(|| Pair::new(host()?))?;
    pair.ticks(true)?;
    // SAFETY: an open list and a fresh pair kept by the caller until retirement.
    unsafe {
        list.EndQuery(&pair.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    Some(Sample {
        pair: Some(pair),
        kind,
    })
}

impl Sample {
    pub(crate) fn end(&self, list: &ID3D12GraphicsCommandList) {
        if let Some(p) = &self.pair {
            // SAFETY: the first query is earlier on this same open list.
            unsafe {
                list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                list.ResolveQueryData(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &p.buffer, 0);
            }
        }
    }
}

impl Drop for Sample {
    fn drop(&mut self) {
        if let Some(p) = self.pair.take() {
            if let Some([a, b]) = p.ticks(false)
                && a != 0
                && b >= a
            {
                let ns = (u128::from(b - a) * 1_000_000_000 / u128::from(p.frequency)) as u64;
                RESULTS[self.kind][0].fetch_add(ns, Ordering::Relaxed);
                RESULTS[self.kind][1].fetch_add(1, Ordering::Relaxed);
            }
            POOL.lock().unwrap_or_else(|e| e.into_inner()).push(p);
        }
    }
}

pub(super) fn report(frames: f64) {
    if pass_profile_on() {
        report_passes(frames);
    }
    if !crate::draw::phase::on() {
        return;
    }
    for (i, kind) in KINDS.iter().enumerate() {
        let calls = CALLS[i].swap(0, Ordering::Relaxed) as f64 / frames;
        let ns = RESULTS[i][0].swap(0, Ordering::Relaxed);
        let samples = RESULTS[i][1].swap(0, Ordering::Relaxed);
        tracing::info!(
            "GPU pass samples per frame: {kind}; {calls:.3} calls/frame, {ns} ns in {samples} retired samples"
        );
    }
}

/// Sampled per-pipeline GPU profiler (`VICTORY_GPU_PASS_PROFILE=1`, off by default).
/// Samples 1 in 16 `HostList`s using pooled 512-slot timestamp query heaps and
/// resolves on retirement (`Drop`) so it runs safely in async release builds.
const TAPE_SLOTS: u32 = 512;
const PASS_STRIDE_SHIFT: u32 = 4; // 1 in 16 lists
const PASS_SCALE: f64 = (1u64 << PASS_STRIDE_SHIFT) as f64;

static PASS_SEQ: AtomicU64 = AtomicU64::new(0);
static PASS_RETIRED: AtomicU64 = AtomicU64::new(0);
static TAPE_POOL: Mutex<Vec<Tape>> = Mutex::new(Vec::new());
static PASS_TOTALS: OnceLock<Mutex<std::collections::HashMap<String, (u64, u64)>>> = OnceLock::new();

pub(crate) fn pass_profile_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_PASS_PROFILE").is_some_and(|v| v != "0" && !v.is_empty()))
}

struct Tape {
    heap: ID3D12QueryHeap,
    buffer: ID3D12Resource,
    frequency: u64,
}

impl Tape {
    fn new(host: &Host) -> Option<Self> {
        let mut heap = None;
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: TAPE_SLOTS,
            NodeMask: 0,
        };
        // SAFETY: live device and direct queue.
        let frequency = unsafe {
            host.device.CreateQueryHeap(&desc, &mut heap).ok()?;
            host.queue.GetTimestampFrequency().ok()?
        };
        (frequency != 0).then_some(())?;
        Some(Self {
            heap: heap?,
            buffer: host.read_back_buffer(u64::from(TAPE_SLOTS) * 8)?.resource,
            frequency,
        })
    }

    fn clear_header(&self, count: usize) {
        let mut ptr = std::ptr::null_mut();
        let bytes = count.min(TAPE_SLOTS as usize) * 8;
        // SAFETY: CPU-mapped readback buffer, only touched while idle.
        unsafe {
            if self.buffer.Map(0, None, Some(&mut ptr)).is_ok() {
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes);
                self.buffer.Unmap(0, None);
            }
        }
    }

    fn read_ticks(&self, count: usize) -> Option<Vec<u64>> {
        let mut ptr = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: count * 8 };
        // SAFETY: readback buffer resolved by a retired command list.
        unsafe {
            self.buffer.Map(0, Some(&range), Some(&mut ptr)).ok()?;
            let out = std::slice::from_raw_parts(ptr.cast::<u64>(), count).to_vec();
            self.buffer.Unmap(0, None);
            Some(out)
        }
    }
}

pub(crate) struct PassTape {
    tape: Option<Tape>,
    names: Vec<String>,
    resolved: bool,
}

impl PassTape {
    pub(crate) fn maybe_start() -> Option<Self> {
        let i = PASS_SEQ.fetch_add(1, Ordering::Relaxed);
        if i.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - PASS_STRIDE_SHIFT) != 0 {
            return None;
        }
        let free = TAPE_POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let tape = free.or_else(|| Tape::new(host()?))?;
        Some(Self {
            tape: Some(tape),
            names: Vec::with_capacity(32),
            resolved: false,
        })
    }

    pub(crate) fn mark(&mut self, list: &ID3D12GraphicsCommandList, name: &str) {
        if self.resolved || self.names.len() >= (TAPE_SLOTS as usize - 1) {
            return;
        }
        if self.names.last().is_some_and(|prev| prev == name) {
            return;
        }
        let Some(tape) = &self.tape else {
            return;
        };
        let slot = self.names.len() as u32;
        self.names.push(name.to_owned());
        // SAFETY: open command list and live timestamp query heap.
        unsafe {
            list.EndQuery(&tape.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot);
        }
    }

    pub(crate) fn close(&mut self, list: &ID3D12GraphicsCommandList) {
        if self.resolved || self.names.is_empty() {
            return;
        }
        let Some(tape) = &self.tape else {
            return;
        };
        let count = self.names.len() as u32;
        tape.clear_header(count as usize + 1);
        // SAFETY: open command list with `0..count` already stamped.
        unsafe {
            list.EndQuery(&tape.heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
            list.ResolveQueryData(&tape.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, &tape.buffer, 0);
        }
        self.resolved = true;
    }
}

impl Drop for PassTape {
    fn drop(&mut self) {
        if let Some(tape) = self.tape.take() {
            if self.resolved && !self.names.is_empty() {
                if let Some(ticks) = tape.read_ticks(self.names.len() + 1) {
                    let map = PASS_TOTALS.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
                    let mut totals = map.lock().unwrap_or_else(|e| e.into_inner());
                    let freq = u128::from(tape.frequency);
                    for (k, name) in self.names.iter().enumerate() {
                        let (a, b) = (ticks[k], ticks[k + 1]);
                        if a != 0 && b >= a {
                            let ns = (u128::from(b - a) * 1_000_000_000 / freq) as u64;
                            let entry = totals.entry(name.clone()).or_insert((0, 0));
                            entry.0 += ns;
                            entry.1 += 1;
                        }
                    }
                    PASS_RETIRED.fetch_add(1, Ordering::Relaxed);
                }
            }
            TAPE_POOL.lock().unwrap_or_else(|e| e.into_inner()).push(tape);
        }
    }
}

fn report_passes(frames: f64) {
    let retired = PASS_RETIRED.swap(0, Ordering::Relaxed);
    let Some(map) = PASS_TOTALS.get() else {
        return;
    };
    let taken = std::mem::take(&mut *map.lock().unwrap_or_else(|e| e.into_inner()));
    if taken.is_empty() {
        return;
    }
    let mut rows: Vec<(f64, f64, String)> = taken
        .into_iter()
        .map(|(name, (ns, segs))| {
            let ms_per_frame = (ns as f64 * 1e-6 * PASS_SCALE) / frames;
            let segs_per_frame = (segs as f64 * PASS_SCALE) / frames;
            (ms_per_frame, segs_per_frame, name)
        })
        .collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let total_ms: f64 = rows.iter().map(|r| r.0).sum();
    let (mut compute_ms, mut mesh_ms, mut vertex_ms, mut other_ms) = (0.0, 0.0, 0.0, 0.0);
    for (ms, _, name) in &rows {
        if name.starts_with("[compute ") {
            compute_ms += *ms;
        } else if name.starts_with("[mesh ") {
            mesh_ms += *ms;
        } else if name.starts_with("[vertex ") {
            vertex_ms += *ms;
        } else {
            other_ms += *ms;
        }
    }
    tracing::info!(
        "GPU pass profile (VICTORY_GPU_PASS_PROFILE=1, 1/{} lists, {} retired): {:.2} ms/frame across {} pipelines (compute {:.2}, mesh {:.2}, vertex {:.2}, other {:.2})",
        1u64 << PASS_STRIDE_SHIFT,
        retired,
        total_ms,
        rows.len(),
        compute_ms,
        mesh_ms,
        vertex_ms,
        other_ms
    );
    for (ms, segs, name) in rows.into_iter().take(30) {
        if ms < 0.05 {
            break;
        }
        let sym = name
            .split(|c: char| !c.is_ascii_hexdigit())
            .find(|tok| tok.len() == 16)
            .and_then(crate::pipeline::debug_name_for_hash);
        match sym {
            Some(s) => tracing::info!("  GPU pass: {ms:6.2} ms/frame ({segs:5.1} segs/frame): {name} [{s}]"),
            None => tracing::info!("  GPU pass: {ms:6.2} ms/frame ({segs:5.1} segs/frame): {name}"),
        }
    }
}
