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
            buffer: host.read_back_buffer(16)?,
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
