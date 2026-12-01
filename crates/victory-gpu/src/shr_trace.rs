//! Prison diagnostic. Rank recurring GPU changes in ranges the relay actually
//! reconciled. Each sample is a changed aligned word in a successfully merged
//! span. The store count describes the span, not that individual word.
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock, atomic::{AtomicU8, AtomicUsize, Ordering}};

static PHASE: AtomicU8 = AtomicU8::new(0);
pub(crate) static CAPTURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static WORDS: Mutex<BTreeMap<usize, (u64,u64)>> = Mutex::new(BTreeMap::new());
static WATCH: [AtomicUsize;4] = [const { AtomicUsize::new(0) };4];
static EDGES: Mutex<BTreeMap<(usize,&'static str,usize,u64,u64),(String,u64)>> = Mutex::new(BTreeMap::new());

/// Record only declared buffer ranges overlapping the same virtual words or
/// aliases selected by the sampler. An overlapping UAV can have many writers.
pub(crate) fn gpu_use(kind:&'static str, address:u64, len:u64, pipeline:usize) {
    if PHASE.load(Ordering::Relaxed) != 3 { return; }
    for word in &WATCH {
        let word = word.load(Ordering::Relaxed);
        if word == 0 || (word as u64).saturating_add(4) <= address || word as u64 >= address.saturating_add(len) { continue; }
        let mut edges = EDGES.lock().unwrap();
        let key=(word,kind,pipeline,address,len);
        if edges.len() >= 8192 && !edges.contains_key(&key) {continue;}
        let e=edges.entry(key).or_insert_with(|| {
            let stages=if pipeline <= 1 {None} else {crate::pipeline::host_pipeline(pipeline as crate::object::This)};
            (stages.map(|p|p.stages.iter().map(|s|s.shader.hash.to_string()).collect::<Vec<_>>().join("+")).unwrap_or_default(),0)
        });
        e.1+=1;
    }
}

pub(crate) fn collecting() -> bool { PHASE.load(Ordering::Relaxed) == 1 }
pub(crate) fn watch(words:&[usize;4]) {
    for (slot,address) in WATCH.iter().zip(words) {slot.store(*address,Ordering::Relaxed);}
}

/// Both buffers must be valid for len bytes and stable during this scan.
pub(crate) unsafe fn changed_word(title: usize, now: *const u8, held: *const u8, len: usize) -> Option<usize> {
    let first = title.wrapping_neg() & 3;
    for offset in (first..len.saturating_sub(3)).step_by(4) {
        // SAFETY: a complete word is inside both owned buffers. Their alignment may differ.
        if unsafe { now.add(offset).cast::<u32>().read_unaligned() != held.add(offset).cast::<u32>().read_unaligned() } {
            return Some(title + offset);
        }
    }
    None
}

pub(crate) fn record(word: usize, dwords: u64) {
    let mut words = WORDS.lock().unwrap();
    if !collecting() || (words.len() >= 65536 && !words.contains_key(&word)) { return; }
    let count = words.entry(word).or_default();
    count.0 += 1;
    count.1 += dwords;
}

pub(crate) fn frame() {
    static START: OnceLock<Option<u64>> = OnceLock::new();
    let Some(start) = *START.get_or_init(|| std::env::var("VICTORY_SHR_SAMPLE_MS").ok()?.parse().ok()) else { return; };
    let phase = PHASE.load(Ordering::Relaxed);
    if phase == 4 { return; }
    let ms = crate::host::now_ms();
    if phase >= 2 {
        if phase == 3 && ms > start.saturating_add(25000) && PHASE.compare_exchange(3,4,Ordering::Relaxed,Ordering::Relaxed).is_ok() {
            for ((word,kind,pipeline,address,len),(shaders,uses)) in std::mem::take(&mut *EDGES.lock().unwrap()) {
                tracing::info!(word=format_args!("{word:#x}"),kind,range=format_args!("{address:#x}+{len:#x}"),pipeline,shaders,uses,"SHR GPU range");
            }
        }
        return;
    }
    if ms < start { return; }
    if ms < start.saturating_add(3000) {
        if phase == 0 && PHASE.compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            tracing::info!(ms, "SHR relay sample began");
        }
        return;
    }
    if PHASE.swap(2, Ordering::Relaxed) >= 2 { return; }
    let mut ranked: Vec<_> = std::mem::take(&mut *WORDS.lock().unwrap()).into_iter().collect();
    ranked.sort_unstable_by_key(|&(word, counts)| (std::cmp::Reverse(counts),word));
    tracing::info!(ms, words=ranked.len(), frame=crate::queue::presented(), "SHR relay sample ended");
    CAPTURE.store(crate::queue::presented()+1,Ordering::Relaxed);
    let mut watch = Vec::new();
    // Cover different allocations instead of spending every hardware slot on
    // adjacent pages of the single most frequently changing resource.
    let mut buckets=std::collections::BTreeSet::new();
    for low in [true,false] {
    let mut selected=0;
    for &(word,(observations,span_dwords)) in &ranked {
        if (word <= u32::MAX as usize) != low || !buckets.insert(word >> 19) {continue;}
        let cover = crate::inplace::cover(word, 4);
        let physical = if let crate::inplace::Cover::Run(section,offset) = cover { Some((section,offset)) } else { None };
        let aliases: Vec<_> = crate::inplace::pages_of(word & !65535).iter().map(|p|p+(word & 65535)).collect();
        if !watch.contains(&word) {
            watch.push(word);
            if let Some(alias) = aliases.iter().find(|a| **a != word && !watch.contains(a)) { watch.push(*alias); }
        }
        tracing::info!(word=format_args!("{word:#x}"), observations, span_dwords, ?physical, aliases=format_args!("{aliases:x?}"), "SHR relay word");
        selected+=1;
        if selected>=20 {break;}
    }
    }
    PHASE.store(3,Ordering::Relaxed);
    crate::queue::sample_shr_accesses(watch);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sample_requires_a_complete_changed_guest_word() {
        let zero=[0u8;12];
        let mut new=zero;
        new[0]=1; // address 1 is only part of a word
        new[7]=2; // address 8 begins a full word when len >= 11
        let sample=|len| unsafe { changed_word(1,new.as_ptr(),zero.as_ptr(),len) };
        assert_eq!(sample(10),None);
        assert_eq!(sample(11),Some(8));
        assert_eq!(unsafe {changed_word(1,zero.as_ptr(),zero.as_ptr(),12)},None);
    }
}
