//! Streamed mip-level handles held directly on the GPU (`VICTORY_MIPS`).
//!
//! Replaces the title's mip-streaming memory ranges with opaque 64-bit handles
//! (bit 62 set, 16-bit non-zero generation, 24-bit slot index). DirectStorage
//! reads land in transient heap buffers, are detiled into a 32 MiB bump upload
//! arena when complete, and are uploaded + GPU-copied into per-change host
//! textures ahead of submitted command lists (`Host::mips_send`).
//!
//! Descriptor slots referencing a mip handle resolve directly from the handle's
//! active `Hosted` GPU texture — bypassing the page-polling texture queue so
//! streamed world textures (walls, clothing, props, characters) never flicker
//! black or blank to neutral stand-ins during mip-level transitions.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::AddressHash;

/// Bit 62 marks every mip handle; no virtual address has this bit set.
pub const HANDLE: u64 = 1 << 62;

/// Bits of a handle's slot index and generation above it.
const INDEX_BITS: u32 = 24;
const GENERATION_BITS: u32 = 16;

/// Low 40 bits carried inside descriptor records (`crate::descriptor`).
pub(crate) const RECORD_BITS: u32 = INDEX_BITS + GENERATION_BITS;
const RECORD_MASK: u64 = (1 << RECORD_BITS) - 1;

/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;
/// 32 MiB bump-allocated upload arena for small/medium mip uploads.
const ARENA_BYTES: u64 = 32 * 1024 * 1024;
/// Uploads larger than 8 MiB receive a dedicated upload buffer.
const OWN_UPLOAD_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum kept-texture cache entries before LRU eviction.
const MAX_KEPT_TEXTURES: usize = 2048;

/// Whether the streamed mip-handle system is enabled (`VICTORY_MIPS`, default on).
#[inline]
pub fn enabled() -> bool {
    crate::toggled!("VICTORY_MIPS")
}

/// Returns `true` if `value` carries the mip-handle tag bit.
#[inline]
pub const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

/// Returns `true` if `value` is a loaded-texture handle (reserved for Phase B).
#[inline]
pub const fn is_loaded(_value: u64) -> bool {
    false
}

#[inline]
fn handle_of(index: u32, generation: u16) -> u64 {
    HANDLE | (u64::from(generation) << INDEX_BITS) | u64::from(index)
}

#[inline]
fn parts(value: u64) -> Option<(u32, u16)> {
    if !is_handle(value) || value & !(HANDLE | RECORD_MASK) != 0 {
        return None;
    }
    let gen_val = ((value >> INDEX_BITS) & ((1 << GENERATION_BITS) - 1)) as u16;
    if gen_val == 0 {
        return None;
    }
    Some(((value & ((1 << INDEX_BITS) - 1)) as u32, gen_val))
}

/// Encodes `value` into the 40-bit descriptor-record payload.
#[inline]
pub(crate) fn to_record(value: u64) -> u64 {
    match parts(value) {
        Some(_) => value & RECORD_MASK,
        None => value & ((1 << INDEX_BITS) - 1),
    }
}

/// Reconstructs a full mip handle from its 40-bit descriptor-record payload.
#[inline]
pub(crate) fn from_record(bits: u64) -> u64 {
    HANDLE | (bits & RECORD_MASK)
}

/// What kind of mip range a handle represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Whole level set read into a fresh range from offset 0.
    Whole,
    /// In-place texture memory whose resident mip floor changes over time.
    InPlace,
}

/// Content identity of a streamed mip texture (file path hash + texinfo index).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub path: u32,
    pub index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Name {
    path: u32,
    index: u32,
    first: u32,
}

/// Parameters describing a mip range handed out to title code.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    pub texinfo: usize,
    pub class: u64,
    pub desc: [u32; 14],
    pub first: u32,
    pub size: u64,
    pub cpu_read: bool,
    pub shifted: bool,
    pub content: Option<Content>,
}

/// Plain linear image of level 0 kept for the title's single CPU-read mip texture.
#[derive(Clone)]
pub struct CpuImage {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_bytes: u32,
    pub rows: u32,
    pub bytes: Arc<[u8]>,
}

/// Destination classification for DirectStorage reads.
pub enum Destination {
    /// Normal title memory (use standard path).
    Title,
    /// Transient mip-handle read buffer (pin `Hold` until completion).
    Buffer(Hold),
    /// Raw mip handle passed as a destination address (invalid; refuse).
    Refused,
}

/// Keeps a transient heap read buffer alive from DirectStorage enqueue to completion.
pub struct Hold {
    memory: Arc<Memory>,
    from: usize,
    len: usize,
}

struct Memory {
    at: *mut u8,
    len: usize,
}

// SAFETY: plain heap allocation written by storage workers at disjoint ranges
// and read once all bytes have landed.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

impl Memory {
    fn zeroed(len: usize) -> Arc<Memory> {
        let len = len.max(1);
        let at = Box::into_raw(vec![0u8; len].into_boxed_slice()).cast::<u8>();
        Arc::new(Memory { at, len })
    }

    unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: allocation is live for `&self`; caller guarantees writes finished.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: allocated by `Memory::zeroed` with exact length `self.len`.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.at, self.len)) });
    }
}

/// Console layout and host texture shape for `(desc_key, first_level)`.
pub(crate) struct Shape {
    layout: victory_formats::texture::Layout,
    base: u32,
    held: u32,
    desc: [u32; 14],
    host_desc: D3D12_RESOURCE_DESC,
}

impl Shape {
    pub(crate) fn layout(&self) -> &victory_formats::texture::Layout {
        &self.layout
    }

    pub(crate) fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }
}

fn unaligned_blocks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(host) = crate::host::host() else {
            return false;
        };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        // SAFETY: plain feature query into a correctly sized struct.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS8,
                (&raw mut o).cast(),
                size_of_val(&o) as u32,
            )
        };
        ok.is_ok() && o.UnalignedBlockTexturesSupported.as_bool()
    })
}

fn placed_desc_from(key: &[u32; 14], base: u32, mips: u32) -> [u32; 14] {
    let mut d = *key;
    if base == 0 {
        return d;
    }
    let width = ((u64::from(d[5]) << 32) | u64::from(d[4])).checked_shr(base).unwrap_or(0).max(1);
    d[4] = width as u32;
    d[5] = (width >> 32) as u32;
    d[6] = d[6].checked_shr(base).unwrap_or(0).max(1);
    let depth_or_array = (d[7] & 0xFFFF) as u16;
    let new_depth = if d[0] == 4 {
        // TEXTURE_3D: halve depth too.
        depth_or_array.checked_shr(base).unwrap_or(0).max(1)
    } else {
        depth_or_array
    };
    let new_mips = mips.saturating_sub(base).max(1) as u16;
    d[7] = u32::from(new_depth) | (u32::from(new_mips) << 16);
    d
}

static SHAPES: Mutex<Option<HashMap<([u32; 14], u32), Option<Arc<Shape>>>>> = Mutex::new(None);

fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    {
        let guard = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = guard.as_ref()
            && let Some(cached) = map.get(&(*key, first))
        {
            return cached.clone();
        }
    }
    let made = make_shape(key, first).map(Arc::new);
    let mut guard = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(HashMap::new).insert((*key, first), made.clone());
    made
}

fn make_shape(key: &[u32; 14], first: u32) -> Option<Shape> {
    let layout = crate::resource::placed_layout(key)?;
    let mips = layout.desc.mips;
    if layout.desc.swizzle.xor() || mips == 0 {
        return None;
    }
    let held = if first > 0 && first < mips { first } else { 0 };
    let block = layout.desc.block.max(1);
    let top = |n: u32| (n >> held).max(1);
    let unaligned = block > 1 && (top(layout.desc.width) % block != 0 || top(layout.desc.height) % block != 0);
    let base = if held > 0 && unaligned && !unaligned_blocks() { 0 } else { held };
    let desc = placed_desc_from(key, base, mips);
    let host_desc = crate::resource::placed_host_desc(&desc)?;
    Some(Shape {
        layout,
        base,
        held,
        desc,
        host_desc,
    })
}

/// A GPU-resident texture backing one mip-handle level set.
pub(crate) struct Hosted {
    title: [u32; 14],
    desc: D3D12_RESOURCE_DESC,
    base: u32,
    held: u32,
    made: OnceLock<Option<ID3D12Resource>>,
    ready: AtomicBool,
    sent: AtomicU64,
}

// SAFETY: D3D12 resources are free-threaded; `OnceLock` and atomics synchronize access.
unsafe impl Send for Hosted {}
unsafe impl Sync for Hosted {}

impl Hosted {
    fn for_shape(shape: &Shape) -> Arc<Self> {
        Arc::new(Self {
            title: shape.desc,
            desc: shape.host_desc,
            base: shape.base,
            held: shape.held,
            made: OnceLock::new(),
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
        })
    }

    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    pub(crate) fn base(&self) -> u32 {
        self.base
    }

    pub(crate) fn held(&self) -> u32 {
        self.held
    }

    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    pub(crate) fn sent(&self) -> u64 {
        self.sent.load(Ordering::Acquire)
    }

    /// Returns `true` if this texture's upload submission was queued and every
    /// GPU submission begun before it has already finished (so overwriting a
    /// live shader-visible descriptor slot with this texture cannot race with
    /// an earlier in-flight command list).
    pub(crate) fn copied_before_any_reader(&self) -> bool {
        let s = self.sent.load(Ordering::Acquire);
        s > 0 && crate::host::submissions().1 >= s.saturating_sub(1)
    }

    pub(crate) fn mark_drained(&self, submission: u64) {
        self.ready.store(true, Ordering::Release);
        let _ = self.sent.compare_exchange(0, submission, Ordering::AcqRel, Ordering::Relaxed);
    }

    pub(crate) fn texture(&self) -> Option<&ID3D12Resource> {
        self.made
            .get_or_init(|| crate::resource::placed_host_texture(&self.title))
            .as_ref()
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        if let Some(Some(tex)) = self.made.take() {
            crate::host::retire_resource(tex);
        }
    }
}

/// Bump-allocated upload arena for detiled mip levels.
struct UploadArena {
    resource: ID3D12Resource,
    mapped: *mut u8,
    cursor: u64,
    size: u64,
}

// SAFETY: D3D12 upload buffer + persistent CPU mapping, synchronized by `ARENA` mutex.
unsafe impl Send for UploadArena {}

static ARENA: Mutex<Option<UploadArena>> = Mutex::new(None);

fn create_upload_buffer(bytes: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let host = crate::host::host()?;
    let size = bytes.max(PLACEMENT).next_multiple_of(PLACEMENT);
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: plain upload-heap buffer creation on our device.
    unsafe {
        host.device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut resource,
            )
            .ok()?;
    }
    let resource = resource?;
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let empty_read = D3D12_RANGE { Begin: 0, End: 0 };
    // SAFETY: persistently mapping an upload buffer for CPU writes.
    unsafe {
        resource.Map(0, Some(&empty_read), Some(&mut ptr)).ok()?;
    }
    Some((resource, ptr.cast::<u8>()))
}

/// Allocates `len` bytes (512-byte aligned) in upload memory, returning
/// `(buffer, offset_in_buffer, write_ptr)`.
fn upload_memory(len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
    let aligned_len = len.max(1).next_multiple_of(PLACEMENT);
    if aligned_len > OWN_UPLOAD_BYTES {
        let (res, ptr) = create_upload_buffer(aligned_len)?;
        return Some((res, 0, ptr));
    }
    let mut guard = ARENA.lock().unwrap_or_else(|e| e.into_inner());
    let needs_new = match guard.as_ref() {
        Some(a) => a.cursor.next_multiple_of(PLACEMENT) + aligned_len > a.size,
        None => true,
    };
    if needs_new {
        // Drop lock while creating the new 32 MiB upload buffer.
        drop(guard);
        let (res, ptr) = create_upload_buffer(ARENA_BYTES)?;
        guard = ARENA.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = guard.replace(UploadArena {
            resource: res,
            mapped: ptr,
            cursor: 0,
            size: ARENA_BYTES,
        }) {
            crate::host::retire_resource(old.resource);
        }
    }
    let arena = guard.as_mut()?;
    let at = arena.cursor.next_multiple_of(PLACEMENT);
    arena.cursor = at + aligned_len;
    // SAFETY: `at + aligned_len <= arena.size`.
    let ptr = unsafe { arena.mapped.add(at as usize) };
    Some((arena.resource.clone(), at, ptr))
}

/// GPU operations queued for `Host::mips_send` ahead of submitted lists.
pub(crate) enum Op {
    Upload {
        into: Arc<Hosted>,
        buffer: ID3D12Resource,
        copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    },
    Copy {
        from: Arc<Hosted>,
        into: Arc<Hosted>,
        subresources: Vec<(u32, u32)>,
    },
    Shows {
        handle: u64,
        hosted: Arc<Hosted>,
    },
}

// SAFETY: D3D12 resources and `Arc<Hosted>` are free-threaded.
unsafe impl Send for Op {}

static OPS: Mutex<Vec<Op>> = Mutex::new(Vec::new());
static HAS_OPS: AtomicBool = AtomicBool::new(false);

static MIP_FLIPS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static HAS_MIP_FLIPS: AtomicBool = AtomicBool::new(false);

/// Defers remaking shader-visible descriptor slot `slot` until GPU submission
/// `wait` has finished, so earlier in-flight lists never sample a newly-copied
/// mip-handle texture before its `CopyTextureRegion` executes.
pub(crate) fn defer_flip(wait: u64, slot: u64) {
    if slot == 0 {
        return;
    }
    let mut q = MIP_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    q.push((wait, slot));
    HAS_MIP_FLIPS.store(true, Ordering::Release);
}

/// Drains all deferred mip-handle slot flips whose `wait` fence has completed.
pub(crate) fn take_ready_flips(finished: u64) -> Vec<u64> {
    if !HAS_MIP_FLIPS.load(Ordering::Acquire) {
        return Vec::new();
    }
    let mut q = MIP_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    let mut ready = Vec::new();
    let mut i = 0;
    while i < q.len() {
        if q[i].0 <= finished {
            ready.push(q.swap_remove(i).1);
        } else {
            i += 1;
        }
    }
    if q.is_empty() {
        HAS_MIP_FLIPS.store(false, Ordering::Release);
    }
    ready
}

fn queue_ops(ops: impl IntoIterator<Item = Op>) {
    let mut q = OPS.lock().unwrap_or_else(|e| e.into_inner());
    q.extend(ops);
    if !q.is_empty() {
        HAS_OPS.store(true, Ordering::Release);
    }
}

/// Drains all queued mip-handle GPU operations for `Host::mips_send`.
pub(crate) fn take() -> Vec<Op> {
    if !HAS_OPS.load(Ordering::Acquire) {
        return Vec::new();
    }
    let mut q = OPS.lock().unwrap_or_else(|e| e.into_inner());
    HAS_OPS.store(false, Ordering::Release);
    std::mem::take(&mut *q)
}

/// Kept-texture cache indexed by `(file_path_hash, texinfo_index, first_level)`.
#[derive(Default)]
struct Store {
    entries: HashMap<Name, StoreEntry>,
    lru: VecDeque<Name>,
}

struct StoreEntry {
    key: [u32; 14],
    hosted: Arc<Hosted>,
    users: u32,
}

impl Store {
    fn find(&mut self, name: Name, key: &[u32; 14]) -> Option<Arc<Hosted>> {
        let entry = self.entries.get_mut(&name)?;
        if entry.key != *key {
            return None;
        }
        entry.users += 1;
        Some(entry.hosted.clone())
    }

    fn insert(&mut self, name: Name, key: [u32; 14], hosted: Arc<Hosted>) -> bool {
        if self.entries.contains_key(&name) {
            return false;
        }
        self.entries.insert(
            name,
            StoreEntry {
                key,
                hosted,
                users: 1,
            },
        );
        true
    }

    fn release_user(&mut self, name: Name) {
        let mut became_idle = false;
        if let Some(entry) = self.entries.get_mut(&name) {
            entry.users = entry.users.saturating_sub(1);
            if entry.users == 0 {
                became_idle = true;
            }
        }
        if became_idle {
            self.lru.push_back(name);
            while self.entries.len() > MAX_KEPT_TEXTURES {
                let Some(oldest) = self.lru.pop_front() else {
                    break;
                };
                if self.entries.get(&oldest).is_some_and(|e| e.users == 0) {
                    self.entries.remove(&oldest);
                }
            }
        }
    }
}

struct Change {
    id: u64,
    first: u32,
    new: (u32, u32),
    shape: Option<Arc<Shape>>,
    hosted: Option<Arc<Hosted>>,
    open: u32,
    issued: bool,
    done: BTreeSet<(u32, u32)>,
    name: Option<Name>,
    found: bool,
}

struct Record {
    range: Range,
    key: [u32; 14],
    shown: Option<(u32, Arc<Shape>, Arc<Hosted>)>,
    shown_name: Option<Name>,
    shown_whole: bool,
    target: u32,
    changes: VecDeque<Change>,
    next_change: u64,
    cpu_slices: BTreeMap<u32, Vec<u8>>,
    cpu_image: Option<CpuImage>,
}

struct Buffer {
    handle: u64,
    change: Option<u64>,
    offset: u64,
    memory: Arc<Memory>,
    landed: BTreeMap<usize, usize>,
    covered: usize,
    failed: bool,
}

struct Slot {
    generation: u16,
    record: Option<Record>,
}

#[derive(Default)]
struct Mips {
    slots: Vec<Slot>,
    free: VecDeque<u32>,
    buffers: BTreeMap<usize, Buffer>,
    store: Store,
}

static MIPS: Mutex<Option<Mips>> = Mutex::new(None);
static BUFFERS: AtomicU64 = AtomicU64::new(0);

fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    let mut g = MIPS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Mips::default))
}

/// Active GPU texture registry for mip handles, read by `descriptor/host.rs`
/// and updated by `Host::mips_send`.
#[derive(Default)]
struct ShownRegistry {
    /// `mip_handle -> (active_hosted, descriptor_slots_showing_it)`.
    entries: HashMap<u64, (Option<Arc<Hosted>>, HashSet<u64, std::hash::BuildHasherDefault<AddressHash>>), std::hash::BuildHasherDefault<AddressHash>>,
    /// Reverse index: `descriptor_slot -> mip_handle` so overwritten slots clean up.
    slot_to_handle: HashMap<u64, u64, std::hash::BuildHasherDefault<AddressHash>>,
}

static SHOWN: RwLock<Option<ShownRegistry>> = RwLock::new(None);

fn with_shown_write<R>(f: impl FnOnce(&mut ShownRegistry) -> R) -> R {
    let mut g = SHOWN.write().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(ShownRegistry::default))
}

/// Looks up the active `Hosted` GPU texture for `mip_handle`.
pub(crate) fn lookup(mip_handle: u64) -> Option<Arc<Hosted>> {
    let g = SHOWN.read().unwrap_or_else(|e| e.into_inner());
    let reg = g.as_ref()?;
    reg.entries.get(&mip_handle)?.0.clone()
}

/// Registers that descriptor slot `slot_handle` is viewing `mip_handle`, so
/// `Host::mips_send` remakes the slot when `mip_handle` swaps to a new texture.
pub(crate) fn register_slot(mip_handle: u64, slot_handle: u64) {
    if slot_handle == 0 || !is_handle(mip_handle) {
        return;
    }
    with_shown_write(|reg| {
        if let Some(old_mip) = reg.slot_to_handle.insert(slot_handle, mip_handle)
            && old_mip != mip_handle
            && let Some((_, slots)) = reg.entries.get_mut(&old_mip)
        {
            slots.remove(&slot_handle);
        }
        reg.entries
            .entry(mip_handle)
            .or_insert_with(|| (None, Default::default()))
            .1
            .insert(slot_handle);
    });
}

/// Unregisters a descriptor slot when it is overwritten with a non-mip view.
pub(crate) fn unregister_slot(slot_handle: u64) {
    if slot_handle == 0 {
        return;
    }
    let has_entry = {
        let g = SHOWN.read().unwrap_or_else(|e| e.into_inner());
        g.as_ref().is_some_and(|r| r.slot_to_handle.contains_key(&slot_handle))
    };
    if !has_entry {
        return;
    }
    with_shown_write(|reg| {
        if let Some(old_mip) = reg.slot_to_handle.remove(&slot_handle)
            && let Some((_, slots)) = reg.entries.get_mut(&old_mip)
        {
            slots.remove(&slot_handle);
        }
    });
}

/// Called by `Host::mips_send` after `Op::Shows` has its GPU copies queued.
/// Promotes `hosted` as the active texture for `mip_handle` and returns all
/// descriptor slots currently showing `mip_handle` so they are remade.
pub(crate) fn mark_shown(mip_handle: u64, hosted: Arc<Hosted>) -> Vec<u64> {
    with_shown_write(|reg| {
        let entry = reg
            .entries
            .entry(mip_handle)
            .or_insert_with(|| (None, Default::default()));
        entry.0 = Some(hosted);
        entry.1.iter().copied().collect()
    })
}

fn unshow_handle(mip_handle: u64) {
    with_shown_write(|reg| {
        if let Some((_, slots)) = reg.entries.remove(&mip_handle) {
            for s in slots {
                if reg.slot_to_handle.get(&s) == Some(&mip_handle) {
                    reg.slot_to_handle.remove(&s);
                }
            }
        }
    });
}

static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const STAT_HANDED: usize = 0;
const STAT_STORE_HITS: usize = 1;
const STAT_UPLOADS: usize = 2;
const STAT_COPIES: usize = 3;
const STAT_SHOWS: usize = 4;
const STAT_NOT_READ_BYTES: usize = 5;

fn record_in(slots: &mut [Slot], handle: u64) -> Option<&mut Record> {
    let (index, generation) = parts(handle)?;
    let slot = slots.get_mut(index as usize)?;
    if slot.generation != generation {
        return None;
    }
    slot.record.as_mut()
}

fn open_change(store: &mut Store, r: &mut Record, first: u32, new: (u32, u32)) {
    let shape = handle_shape(&r.key, first);
    let name = r
        .range
        .content
        .filter(|_| !r.range.cpu_read)
        .map(|c| Name {
            path: c.path,
            index: c.index,
            first,
        });
    let found_hosted = match (&shape, name) {
        (Some(_), Some(n)) => store.find(n, &r.key),
        _ => None,
    };
    let (hosted, found) = match found_hosted {
        Some(h) => {
            STATS[STAT_STORE_HITS].fetch_add(1, Ordering::Relaxed);
            (Some(h), true)
        }
        None => (shape.as_deref().map(Hosted::for_shape), false),
    };
    let id = r.next_change;
    r.next_change += 1;
    r.target = first;
    r.changes.push_back(Change {
        id,
        first,
        new,
        shape,
        hosted,
        open: 0,
        issued: false,
        done: BTreeSet::new(),
        name,
        found,
    });
}

fn levels_of(r: &Record) -> u32 {
    handle_shape(&r.key, 0).map_or(0, |s| s.layout().desc.mips)
}

fn let_go(store: &mut Store, r: &Record) {
    if let Some(name) = r.shown_name {
        store.release_user(name);
    }
    for ch in &r.changes {
        if ch.found
            && let Some(name) = ch.name
        {
            store.release_user(name);
        }
    }
}

/// Hands out a new mip handle for `range`. Never returns 0.
pub fn hand_out(range: &Range) -> u64 {
    STATS[STAT_HANDED].fetch_add(1, Ordering::Relaxed);
    let key = crate::resource::placed_desc_key(&range.desc);
    let mut record = Record {
        range: *range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        target: range.first,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
    };
    let mips = levels_of(&record);
    with_mips(|m| {
        open_change(&mut m.store, &mut record, range.first, (range.first, mips.max(range.first)));
        let index = match m.free.pop_front() {
            Some(i) => i,
            None if m.slots.len() < (1 << INDEX_BITS) => {
                m.slots.push(Slot {
                    generation: 1,
                    record: None,
                });
                m.slots.len() as u32 - 1
            }
            None => {
                let_go(&mut m.store, &record);
                return HANDLE;
            }
        };
        let slot = &mut m.slots[index as usize];
        slot.record = Some(record);
        handle_of(index, slot.generation)
    })
}

/// Opens a new level-set change on an existing `Kind::InPlace` handle.
pub fn set_levels(handle: u64, first: u32) {
    with_mips(|m| {
        let Some(r) = record_in(&mut m.slots, handle) else {
            return;
        };
        let new = if first < r.target { (first, r.target) } else { (first, first) };
        open_change(&mut m.store, r, first, new);
    });
}

/// Returns `true` if the latest open change on `handle` needs disk reads
/// (returns `false` when answered from the kept-texture cache).
pub fn wants_reads(handle: u64) -> bool {
    with_mips(|m| {
        let Some(r) = record_in(&mut m.slots, handle) else {
            return true;
        };
        r.changes.back().is_none_or(|c| !c.found)
    })
}

/// Records bytes saved from disk reads by the kept-texture cache.
pub fn not_read(bytes: u64) {
    STATS[STAT_NOT_READ_BYTES].fetch_add(bytes, Ordering::Relaxed);
}

/// Allocates a transient heap buffer for a DirectStorage read into `handle`
/// at `offset` (`len` bytes) and returns its CPU address.
pub fn read_into(handle: u64, offset: u64, len: u64) -> u64 {
    let mem = Memory::zeroed(len as usize);
    let addr = mem.at as usize;
    with_mips(|m| {
        let change = record_in(&mut m.slots, handle).and_then(|r| {
            let ch = r.changes.back_mut()?;
            ch.open += 1;
            Some(ch.id)
        });
        m.buffers.insert(
            addr,
            Buffer {
                handle,
                change,
                offset,
                memory: mem,
                landed: BTreeMap::new(),
                covered: 0,
                failed: false,
            },
        );
        BUFFERS.fetch_add(1, Ordering::Release);
    });
    addr as u64
}

/// Marks the latest open change on `handle` as having all its reads issued.
/// Completes the change immediately if it has no pending reads (e.g. drop or cache hit).
pub fn issued(handle: u64) {
    let ops = with_mips(|m| {
        let Some(r) = record_in(&mut m.slots, handle) else {
            return Vec::new();
        };
        if let Some(ch) = r.changes.back_mut() {
            ch.issued = true;
        }
        advance(handle, &mut m.store, r)
    });
    if !ops.is_empty() {
        queue_ops(ops);
    }
}

/// Returns `true` if `handle` still has uncompleted changes or pending reads.
pub fn reads_pending(handle: u64) -> bool {
    with_mips(|m| {
        let Some(r) = record_in(&mut m.slots, handle) else {
            return false;
        };
        !r.changes.is_empty()
    })
}

/// Releases `handle` and recycles its slot index with an incremented generation.
pub fn release(handle: u64) {
    let released = with_mips(|m| {
        let Some((index, generation)) = parts(handle) else {
            return false;
        };
        let Some(slot) = m.slots.get_mut(index as usize) else {
            return false;
        };
        if slot.generation != generation {
            return false;
        }
        let Some(rec) = slot.record.take() else {
            return false;
        };
        let_go(&mut m.store, &rec);
        slot.generation = slot.generation.wrapping_add(1).max(1);
        m.free.push_back(index);
        true
    });
    if released {
        unshow_handle(handle);
    }
}

/// Returns the plain CPU image of level 0 for a `cpu_read` mip handle, once ready.
pub fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips(|m| record_in(&mut m.slots, handle)?.cpu_image.clone())
}

/// Called by the replaced title view writers (`write_view`, `rewrite_view`) to
/// publish a mip-handle SRV record directly into `slot`.
pub fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64) {
    if resource.is_null() || desc.is_null() || slot == 0 {
        return;
    }
    // SAFETY: title passed live 14-word resource desc and 16-word view desc.
    let (r, d) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    view_of(&r, &d, slot, false);
}

/// Writes a mip-handle SRV record into `slot` and registers `slot` against the
/// mip handle so future mip swaps remake it automatically.
pub(crate) fn view_of(resource: &[u32; 14], desc: &[u32; 16], slot: u64, _from_api: bool) {
    let mip_handle = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
    if !is_handle(mip_handle) || slot == 0 {
        return;
    }
    register_slot(mip_handle, slot);
    crate::descriptor::write_mip_view(slot, resource, desc);
}

/// Classifies a DirectStorage read destination `(at, len)`.
pub fn destination(at: u64, len: u64) -> Destination {
    if is_handle(at) {
        return Destination::Refused;
    }
    if BUFFERS.load(Ordering::Acquire) == 0 || len == 0 {
        return Destination::Title;
    }
    let addr = at as usize;
    let size = len as usize;
    with_mips(|m| {
        if let Some((&base, buf)) = m.buffers.range(..=addr).next_back() {
            let from = addr - base;
            if from < buf.memory.len && from.saturating_add(size) <= buf.memory.len {
                return Destination::Buffer(Hold {
                    memory: buf.memory.clone(),
                    from,
                    len: size,
                });
            }
        }
        Destination::Title
    })
}

fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, end: usize) -> usize {
    let mut start = from;
    let mut finish = end;
    let mut removed = 0usize;
    let mut to_remove = Vec::new();
    if let Some((&k, &v)) = landed.range(..=start).next_back()
        && v >= start
    {
        start = start.min(k);
        finish = finish.max(v);
        removed += v - k;
        to_remove.push(k);
    }
    for (&k, &v) in landed.range(from..=finish) {
        if k > finish {
            break;
        }
        if !to_remove.contains(&k) {
            finish = finish.max(v);
            removed += v - k;
            to_remove.push(k);
        }
    }
    for k in to_remove {
        landed.remove(&k);
    }
    landed.insert(start, finish);
    (finish - start).saturating_sub(removed)
}

/// Called by DirectStorage workers when a request finishes, BEFORE signalling
/// the title's `StatusArray`. When all bytes of a transient buffer have landed,
/// detiles its complete mip levels into upload memory outside the `MIPS` lock
/// and queues GPU ops.
pub fn landed(dest: Destination, ok: bool) {
    let Destination::Buffer(hold) = dest else {
        return;
    };
    let base = hold.memory.at as usize;
    let job = with_mips(|m| {
        let Some(buf) = m.buffers.get_mut(&base) else {
            return None;
        };
        if !ok {
            buf.failed = true;
        }
        let added = cover(&mut buf.landed, hold.from, hold.from + hold.len);
        buf.covered += added;
        if buf.covered < buf.memory.len {
            return None;
        }
        let buf = m.buffers.remove(&base)?;
        BUFFERS.fetch_sub(1, Ordering::Release);
        let change_id = buf.change?;
        let r = record_in(&mut m.slots, buf.handle)?;
        let ch = r.changes.iter().find(|c| c.id == change_id)?;
        let shape = ch.shape.clone()?;
        let hosted = ch.hosted.clone()?;
        let image = if r.range.shifted && r.range.kind == Kind::Whole && ch.first > 0 {
            shifted_layout(&r.key, ch.first).map(|l| (l, ch.first))
        } else {
            None
        };
        Some((
            buf.handle,
            change_id,
            buf.offset,
            buf.memory,
            buf.failed,
            shape,
            hosted,
            ch.new,
            r.range.cpu_read,
            image,
        ))
    });

    let Some((handle, change_id, offset, memory, failed, shape, hosted, new, cpu_read, image)) = job
    else {
        return;
    };

    // Detile outside the `MIPS` lock so storage workers run in parallel!
    let detiled = if failed {
        Detiled {
            upload: None,
            done: Vec::new(),
            cpu: Vec::new(),
        }
    } else {
        // SAFETY: every byte of `memory` has landed before `buffers.remove`.
        let bytes = unsafe { memory.bytes() };
        detile(&shape, &hosted, new, offset, bytes, cpu_read, image.as_ref())
    };
    drop(memory);

    let ops = with_mips(|m| {
        let mut ops = Vec::new();
        if let Some(u) = detiled.upload {
            STATS[STAT_UPLOADS].fetch_add(1, Ordering::Relaxed);
            ops.push(u);
        }
        let Some(r) = record_in(&mut m.slots, handle) else {
            return ops;
        };
        if cpu_read && !detiled.cpu.is_empty() {
            for (slice, data) in detiled.cpu {
                r.cpu_slices.insert(slice, data);
            }
            try_finish_cpu_image(r, &shape);
        }
        if let Some(ch) = r.changes.iter_mut().find(|c| c.id == change_id) {
            ch.open = ch.open.saturating_sub(1);
            for piece in detiled.done {
                ch.done.insert(piece);
            }
        }
        ops.extend(advance(handle, &mut m.store, r));
        ops
    });
    if !ops.is_empty() {
        queue_ops(ops);
    }
}

fn try_finish_cpu_image(r: &mut Record, shape: &Shape) {
    if r.cpu_image.is_some() {
        return;
    }
    let layout = shape.layout();
    let slices = if layout.desc.dimension == victory_formats::texture::Dimension::Tex3d {
        1
    } else {
        layout.slices
    };
    if r.cpu_slices.len() < slices as usize {
        return;
    }
    let Some((f, rows, row_bytes, _)) = footprint(shape.host_desc_ref(), 0) else {
        return;
    };
    let mut all = Vec::with_capacity(slices as usize * rows as usize * row_bytes as usize);
    for s in 0..slices {
        if let Some(slice_bytes) = r.cpu_slices.get(&s) {
            all.extend_from_slice(slice_bytes);
        }
    }
    r.cpu_slices.clear();
    r.cpu_image = Some(CpuImage {
        width: f.Footprint.Width,
        height: f.Footprint.Height,
        depth: if layout.desc.dimension == victory_formats::texture::Dimension::Tex3d {
            f.Footprint.Depth
        } else {
            slices
        },
        row_bytes: row_bytes as u32,
        rows,
        bytes: all.into(),
    });
}

impl Shape {
    fn host_desc_ref(&self) -> &D3D12_RESOURCE_DESC {
        &self.host_desc
    }
}

fn advance(handle: u64, store: &mut Store, r: &mut Record) -> Vec<Op> {
    let mut ops = Vec::new();
    while let Some(front) = r.changes.front() {
        if !front.issued || front.open != 0 {
            break;
        }
        let ch = r.changes.pop_front().expect("checked front");
        complete(handle, store, r, ch, &mut ops);
    }
    ops
}

fn complete(handle: u64, store: &mut Store, r: &mut Record, ch: Change, ops: &mut Vec<Op>) {
    let (Some(shape), Some(hosted)) = (ch.shape, ch.hosted) else {
        return;
    };
    let mips = shape.layout().desc.mips;
    let slices = if shape.layout().desc.dimension == victory_formats::texture::Dimension::Tex3d {
        1
    } else {
        shape.layout().slices
    };

    let mut whole_change = ch.found;
    if !ch.found {
        // Copy kept mips from the previously shown texture into the new change's texture.
        let mut copied_kept = true;
        if let Some((old_first, old_shape, old_hosted)) = r.shown.as_ref() {
            let keep_from = ch.first.max(*old_first).max(ch.new.1);
            if keep_from < mips {
                let mut subresources = Vec::new();
                for level in keep_from..mips {
                    for slice in 0..slices {
                        if let (Some(src), Some(dst)) = (
                            subresource(old_shape, old_hosted, level, slice),
                            subresource(&shape, &hosted, level, slice),
                        ) {
                            subresources.push((src, dst));
                        } else {
                            copied_kept = false;
                        }
                    }
                }
                if !subresources.is_empty() {
                    STATS[STAT_COPIES].fetch_add(1, Ordering::Relaxed);
                    ops.push(Op::Copy {
                        from: old_hosted.clone(),
                        into: hosted.clone(),
                        subresources,
                    });
                }
            }
            if !r.shown_whole {
                copied_kept = false;
            }
        } else if ch.new.1 < mips {
            copied_kept = false;
        }
        let expected_new = (ch.new.1.saturating_sub(ch.new.0)) as usize * slices as usize;
        whole_change = copied_kept && ch.done.len() >= expected_new;
    }

    // Release old shown texture's store user count.
    if let Some(old_name) = r.shown_name.take() {
        store.release_user(old_name);
    }

    // Index complete newly-built textures in the kept-texture cache.
    if ch.found {
        r.shown_name = ch.name;
    } else if whole_change
        && let Some(name) = ch.name
        && store.insert(name, r.key, hosted.clone())
    {
        r.shown_name = Some(name);
    }

    r.shown = Some((ch.first, shape, hosted.clone()));
    r.shown_whole = whole_change;

    STATS[STAT_SHOWS].fetch_add(1, Ordering::Relaxed);
    ops.push(Op::Shows { handle, hosted });
}

struct Detiled {
    upload: Option<Op>,
    done: Vec<(u32, u32)>,
    cpu: Vec<(u32, Vec<u8>)>,
}

fn shifted_layout(key: &[u32; 14], first: u32) -> Option<victory_formats::texture::Layout> {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    crate::resource::placed_layout(&k)
}

fn place(layout: &victory_formats::texture::Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

fn subresource(shape: &Shape, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
    let (base, held) = shape.levels();
    if level < held.max(base) {
        return None;
    }
    let d = hosted.desc();
    let mips = u32::from(d.MipLevels).max(1);
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize).max(1)
    };
    (level - base < mips && slice < slices).then_some(slice * mips + level - base)
}

fn footprint(d: &D3D12_RESOURCE_DESC, sub: u32) -> Option<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64)> {
    let host = crate::host::host()?;
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut bytes) = (0u32, 0u64, 0u64);
    // SAFETY: plain output pointers for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            d,
            sub,
            1,
            0,
            Some(&mut fp),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut bytes),
        );
    }
    (bytes != u64::MAX && bytes > 0).then_some((fp, rows, row_bytes, bytes))
}

fn relocated(
    layout: &victory_formats::texture::Layout,
    slice: u32,
    offset: u64,
    len: u64,
    pieces: &[(u32, u32)],
    shift: u32,
) -> victory_formats::texture::Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        m.offset = if pieces.contains(&(level as u32 + shift, slice)) {
            place(layout, level as u32, slice).0 - offset
        } else {
            0
        };
    }
    r
}

fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    image: Option<&(victory_formats::texture::Layout, u32)>,
) -> Detiled {
    let mut out = Detiled {
        upload: None,
        done: Vec::new(),
        cpu: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((l, s)) => (l, *s),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == victory_formats::texture::Dimension::Tex3d;
    let len = bytes.len() as u64;
    let end = offset + len;
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        return out;
    }
    let slices = if three_d { 1 } else { layout.slices };
    let mut pieces = Vec::new();
    for level in new.0.max(shift)..new.1.min(layout.desc.mips + shift) {
        for slice in 0..slices {
            if whole {
                pieces.push((level, slice));
                continue;
            }
            let (a, b) = place(layout, level - shift, slice);
            if a >= offset && b <= end {
                pieces.push((level, slice));
            }
        }
    }
    if pieces.is_empty() {
        return out;
    }
    let mut parts = Vec::with_capacity(pieces.len());
    let mut total = 0u64;
    for &(level, slice) in &pieces {
        let Some(sub) = subresource(shape, hosted, level, slice) else {
            continue;
        };
        let Some((mut fp, rows, row_bytes, n)) = footprint(hosted.desc(), sub) else {
            continue;
        };
        total = total.next_multiple_of(PLACEMENT);
        fp.Offset = total;
        total += n;
        parts.push((level, slice, sub, fp, rows, row_bytes, n));
    }
    if parts.is_empty() {
        return out;
    }
    let Some((buffer, at, data)) = upload_memory(total) else {
        return out;
    };
    let mut copies = Vec::with_capacity(parts.len());
    let unique_slices: BTreeSet<u32> = parts.iter().map(|p| p.1).collect();
    for slice in unique_slices {
        let (r, in_layout) = if whole {
            (layout.clone(), slice)
        } else {
            (relocated(layout, slice, offset, len, &pieces, shift), 0)
        };
        for &(level, s, sub, mut fp, rows, row_bytes, n) in parts.iter().filter(|p| p.1 == slice) {
            let pitch = fp.Footprint.RowPitch as usize;
            let dst_len = n as usize;
            // SAFETY: `data` has `total` writable bytes and `fp.Offset + n <= total`.
            let dst = unsafe { std::slice::from_raw_parts_mut(data.add(fp.Offset as usize), dst_len) };
            if r.detile(bytes, level - shift, in_layout, dst, pitch, pitch * rows as usize).is_err() {
                continue;
            }
            if cpu && level == 0 {
                let mut plain = Vec::with_capacity(rows as usize * row_bytes as usize * fp.Footprint.Depth as usize);
                for row in 0..(fp.Footprint.Depth as usize * rows as usize) {
                    let row_start = row * pitch;
                    plain.extend_from_slice(&dst[row_start..row_start + row_bytes as usize]);
                }
                out.cpu.push((s, plain));
            }
            fp.Offset += at;
            copies.push((sub, fp));
            out.done.push((level, s));
        }
    }
    if !copies.is_empty() {
        out.upload = Some(Op::Upload {
            into: hosted.clone(),
            buffer,
            copies,
        });
    }
    out
}

/// Logs periodic mip-handle streaming statistics.
pub(crate) fn log_summary_if_due() {
    let shows = STATS[STAT_SHOWS].load(Ordering::Relaxed);
    static LAST_LOGGED: AtomicU64 = AtomicU64::new(0);
    let last = LAST_LOGGED.load(Ordering::Relaxed);
    if shows > 0 && (last == 0 || shows >= last + 2000)
        && LAST_LOGGED.compare_exchange(last, shows, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        tracing::info!(
            handed = STATS[STAT_HANDED].load(Ordering::Relaxed),
            store_hits = STATS[STAT_STORE_HITS].load(Ordering::Relaxed),
            uploads = STATS[STAT_UPLOADS].load(Ordering::Relaxed),
            copies = STATS[STAT_COPIES].load(Ordering::Relaxed),
            shows,
            saved_mb = STATS[STAT_NOT_READ_BYTES].load(Ordering::Relaxed) / (1024 * 1024),
            "mips: streamed mip-handle summary"
        );
    }
}
