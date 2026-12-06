//! Whole-function replacements for streamed mip-handle management
//! (`victory_game::mips` + `victory_loader::replace` + `victory_hle::mips`).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use victory_game::hooks::Function;
use victory_hle::mips::{self as layer, Kind, Range};

struct At {
    m: &'static victory_game::mips::Mips,
    base: usize,
}

static AT: OnceLock<At> = OnceLock::new();

fn at() -> &'static At {
    AT.get().expect("mips table initialized before replacements run")
}

const TEXINFO_MASK: u64 = 0x1FFF_FFFF_FFFF_FFF8;

unsafe fn get<T: Copy>(addr: usize) -> T {
    // SAFETY: caller guarantees `addr` is readable for `T`.
    unsafe { (addr as *const T).read_unaligned() }
}

unsafe fn put<T>(addr: usize, value: T) {
    // SAFETY: caller guarantees `addr` is writable for `T`.
    unsafe { (addr as *mut T).write_unaligned(value) }
}

#[repr(C, align(16))]
struct Block<const N: usize>([u8; N]);

impl<const N: usize> Block<N> {
    fn new() -> Self {
        Self([0; N])
    }
    fn at(&self) -> usize {
        self.0.as_ptr() as usize
    }
    fn at_mut(&mut self) -> usize {
        self.0.as_mut_ptr() as usize
    }
    fn u16(&mut self, offset: usize, value: u16) {
        self.0[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn u32(&mut self, offset: usize, value: u32) {
        self.0[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn u64(&mut self, offset: usize, value: u64) {
        self.0[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn f32(&mut self, offset: usize, value: f32) {
        self.u32(offset, value.to_bits());
    }
    fn get_u16(&self, offset: usize) -> u16 {
        u16::from_le_bytes(self.0[offset..offset + 2].try_into().expect("two bytes"))
    }
    fn get32(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.0[offset..offset + 4].try_into().expect("four bytes"))
    }
    fn get64(&self, offset: usize) -> u64 {
        u64::from_le_bytes(self.0[offset..offset + 8].try_into().expect("eight bytes"))
    }
    unsafe fn copy16(&mut self, offset: usize, from: usize) {
        // SAFETY: caller guarantees `from` is readable for 16 bytes.
        let bytes: [u8; 16] = unsafe { get(from) };
        self.0[offset..offset + 16].copy_from_slice(&bytes);
    }
}

impl At {
    fn f(&self, rva: usize) -> usize {
        self.base + rva
    }
    fn g(&self, rva: usize) -> usize {
        self.base + rva
    }
    unsafe fn call0(&self, rva: usize) -> u64 {
        // SAFETY: matches target signature.
        let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f()
    }
    unsafe fn call1(&self, rva: usize, a: u64) -> u64 {
        // SAFETY: matches target signature.
        let f: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a)
    }
    unsafe fn call2(&self, rva: usize, a: u64, b: u64) -> u64 {
        // SAFETY: matches target signature.
        let f: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a, b)
    }
    unsafe fn call3(&self, rva: usize, a: u64, b: u64, c: u64) -> u64 {
        // SAFETY: matches target signature.
        let f: extern "system" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a, b, c)
    }
    unsafe fn call4(&self, rva: usize, a: u64, b: u64, c: u64, d: u64) -> u64 {
        // SAFETY: matches target signature.
        let f: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(self.f(rva)) };
        f(a, b, c, d)
    }

    fn pool_release(&self, bytes: u64) {
        // SAFETY: title pool release helper.
        unsafe { self.call1(self.m.calls.pool_release, bytes) };
    }
    fn round_size(&self, bytes: u32) -> u32 {
        // SAFETY: title mip size rounding helper.
        unsafe { self.call1(self.m.calls.round_size, u64::from(bytes)) as u32 }
    }
    fn name_hash(&self, texinfo: usize) -> u64 {
        // SAFETY: title texinfo hash helper.
        unsafe { self.call1(self.m.calls.name_hash, texinfo as u64) }
    }
    fn read(&self, texinfo: usize, entry: u32, extra: u32, destination: *mut u8, size: u32) {
        let c = &self.m.calls;
        // SAFETY: title file offset, file object, and stream read helpers.
        unsafe {
            let offset = self.call2(c.file_offset, texinfo as u64, u64::from(entry)).wrapping_add(u64::from(extra));
            let file = self.call1(c.file_object, u64::from(get::<u8>(texinfo + 4)));
            let f: extern "system" fn(u64, u64, u64, u64, u64) -> u64 = std::mem::transmute(self.f(c.read));
            f(file, offset, destination as u64, 0, u64::from(size));
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn read_for(&self, handle: u64, wants: bool, texinfo: usize, entry: u32, extra: u32, offset: u32, size: u32) {
        if wants {
            let dst = layer::read_into(handle, u64::from(offset), u64::from(size)) as *mut u8;
            self.read(texinfo, entry, extra, dst, size);
        } else {
            layer::not_read(u64::from(size));
        }
    }
    fn take_storage(&self, texture: u64, from: u64) {
        // SAFETY: title storage transfer helper.
        unsafe { self.call2(self.m.calls.take_storage, texture, from) };
    }
    fn release_ref(&self, texture: u64) {
        // SAFETY: title texture ref-release helper.
        unsafe { self.call1(self.m.calls.release_ref, texture) };
    }
    fn set_min_mip(&self, texture: u64, first: u32) {
        // SAFETY: title texture SRV min-mip helper.
        unsafe { self.call3(self.m.calls.set_min_mip, texture, 2, u64::from(first)) };
    }
    fn slot_set_min_mip(&self, texinfo: usize, first: u32) {
        // SAFETY: title slot SRV min-mip helper.
        unsafe { self.call2(self.m.calls.slot_set_min_mip, u64::from(get::<u16>(texinfo + 6)), u64::from(first)) };
    }
    fn create_texture(&self, owner: u64, class: Class, address: u64, view_size: u64) -> u64 {
        let mut placement = Block::<48>::new();
        placement.u64(0x10, address);
        placement.u64(0x18, view_size);
        let clear = Block::<16>::new();
        // SAFETY: title 10-argument texture creation thunk.
        unsafe {
            let f: extern "system" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 =
                std::mem::transmute(self.f(self.m.calls.create_texture));
            f(owner, class.desc() as u64, 1, 2, placement.at() as u64, 8, 0, clear.at() as u64, 0, 0)
        }
    }
    fn d3d_desc(&self, out: &mut Block<56>, desc: usize, bind: u16) {
        // SAFETY: converts title texture description into 56-byte console resource desc.
        unsafe { self.call4(self.m.calls.d3d_desc, out.at_mut() as u64, desc as u64, u64::from(bind), 1) };
    }
    fn tracked(&self, texture: usize) -> bool {
        // SAFETY: title texture header + global threshold.
        unsafe { get::<u16>(texture + 0x12).wrapping_sub(1) < get::<u16>(self.g(self.m.globals.tracked)) }
    }
    fn class(&self, texinfo: usize) -> Class {
        // SAFETY: title texinfo class key.
        let key = unsafe { get::<u32>(texinfo) };
        Class(self.g(self.m.globals.classes) + 56 * (key as usize & 0xFFF))
    }
    fn content(&self, texinfo: usize) -> Option<layer::Content> {
        // SAFETY: title texinfo file index and global file-record table.
        unsafe {
            let file = get::<usize>(self.g(self.m.globals.files) + 8 * usize::from(get::<u8>(texinfo + 4)));
            if file == 0 {
                return None;
            }
            let first = get::<usize>(file);
            let index = texinfo.checked_sub(first)? & 0x7_FFFF_FFF8;
            Some(layer::Content {
                path: get::<u32>(file + 36),
                index: (index / 8) as u32,
            })
        }
    }
    fn slot(&self, texinfo: usize) -> Slot {
        // SAFETY: title slot pointer global + texinfo slot index.
        unsafe { Slot(get::<usize>(self.g(self.m.globals.slots)) + 16 * usize::from(get::<u16>(texinfo + 6))) }
    }
}

#[derive(Clone, Copy)]
struct Class(usize);

impl Class {
    fn word(self, offset: usize) -> u16 {
        // SAFETY: inside class table entry.
        unsafe { get(self.0 + offset) }
    }
    fn key(self) -> u32 {
        // SAFETY: inside class table entry.
        unsafe { get(self.0) }
    }
    fn d1(self) -> u32 {
        // SAFETY: inside class table entry.
        unsafe { get(self.0 + 4) }
    }
    fn n(self) -> u32 {
        (self.d1() >> 24) & 7
    }
    fn late_view(self) -> bool {
        self.d1() & 0x800_0000 != 0
    }
    fn entries(self) -> u32 {
        (self.d1() & 7) + u32::from(self.key() >= 0x1000_0000)
    }
    fn first(self, k: u32) -> u32 {
        self.entries().wrapping_sub(k)
    }
    fn offset(self, entry: u32) -> u16 {
        self.word(24 + 2 * entry as usize)
    }
    fn pages(self, entry: u32) -> u16 {
        self.word(32 + 2 * entry as usize)
    }
    fn slices(self) -> u16 {
        self.word(40)
    }
    fn stride(self) -> u16 {
        self.word(42)
    }
    fn size(self) -> u32 {
        // SAFETY: inside class table entry.
        unsafe { get(self.0 + 44) }
    }
    fn base(self) -> u16 {
        self.word(48)
    }
    fn desc(self) -> usize {
        self.0 + 8
    }
}

#[derive(Clone, Copy)]
struct Slot(usize);

impl Slot {
    fn texture(self) -> u64 {
        // SAFETY: title slot record.
        unsafe { get(self.0) }
    }
    fn set_texture(self, texture: u64) {
        // SAFETY: title slot record.
        unsafe { put(self.0, texture) }
    }
    fn dword8(self) -> u32 {
        // SAFETY: title slot record.
        unsafe { get(self.0 + 8) }
    }
    fn pending(self) -> &'static AtomicU8 {
        // SAFETY: title atomic pending counter byte at +11.
        unsafe { &*((self.0 + 11) as *const AtomicU8) }
    }
    fn requested(self) -> u8 {
        // SAFETY: title slot record.
        unsafe { get(self.0 + 12) }
    }
    fn set_requested(self, levels: u32) {
        // SAFETY: title slot record.
        unsafe { put(self.0 + 12, levels as u8) }
    }
    fn resident(self) -> u8 {
        // SAFETY: title slot record.
        unsafe { get(self.0 + 14) }
    }
    fn set_resident(self, levels: u32) {
        // SAFETY: title slot record.
        unsafe { put(self.0 + 14, levels as u8) }
    }
    fn shown(self, class: Class) -> u32 {
        let levels = self.requested().min(self.resident());
        if levels != 0 { class.first(u32::from(levels)) } else { 15 }
    }
}

#[derive(Clone, Copy)]
struct Entry(usize);

impl Entry {
    fn levels(self) -> u64 {
        // SAFETY: title job entry.
        unsafe { get(self.0) }
    }
    fn texinfo(self) -> usize {
        (self.levels() & TEXINFO_MASK) as usize
    }
    fn cur(self) -> u32 {
        (self.levels() & 7) as u32
    }
    fn wanted(self) -> u32 {
        (self.levels() >> 61) as u32
    }
    fn memory(self) -> u64 {
        // SAFETY: title job entry.
        unsafe { get(self.0 + 8) }
    }
    fn set_memory(self, memory: u64) {
        // SAFETY: title job entry.
        unsafe { put(self.0 + 8, memory) }
    }
}

fn memory(texture: u64) -> u64 {
    // SAFETY: title texture memory field at +0x18.
    unsafe { get(texture as usize + 0x18) }
}

fn set_memory(texture: u64, value: u64) {
    // SAFETY: title texture memory field at +0x18.
    unsafe { put(texture as usize + 0x18, value) }
}

#[derive(Clone, Copy)]
enum Warn {
    NotHandle,
    SmallCount,
    AddressOfHandle,
    ViewOfHandle,
    Reader,
    ReaderImage,
}

static WARNED: [AtomicBool; 6] = [const { AtomicBool::new(false) }; 6];

fn warn(kind: Warn, what: impl FnOnce() -> String) {
    if !WARNED[kind as usize].swap(true, Ordering::Relaxed) {
        eprintln!("mips: {}", what());
    }
}

fn unreached(tag: &str) -> ! {
    eprintln!("mips: unreachable branch hit ({tag}); aborting");
    std::process::abort()
}

static SMALL: LazyLock<Mutex<HashMap<u64, u32>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static CPU_READ: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

fn small(size: u32) -> bool {
    size as u16 != 0
}

fn hand_out(t: &At, kind: Kind, texinfo: usize, class: Class, first: u32, size: u32, hash: u64) -> u64 {
    let mut desc = Block::<56>::new();
    t.d3d_desc(&mut desc, class.desc(), 8);
    let cpu_read = hash == t.m.globals.readback_hash;
    let d = class.desc();
    // SAFETY: class entry texture description fields.
    let (array, dim, levels, flags12, flags13) =
        unsafe { (get::<u16>(d + 4), get::<u8>(d + 6), get::<u8>(d + 0xA), get::<u8>(d + 0xC), get::<i8>(d + 0xD)) };
    let shifted = kind == Kind::Whole
        && dim == 2
        && array < 7
        && flags13 >= 0
        && flags12 & 0x10 == 0
        && first != u32::from(levels).wrapping_sub(1);
    let range = Range {
        kind,
        texinfo,
        // SAFETY: class entry key qword.
        class: unsafe { get(class.0) },
        desc: std::array::from_fn(|i| desc.get32(4 * i)),
        first,
        size: u64::from(size),
        cpu_read,
        shifted,
        content: t.content(texinfo),
    };
    let handle = layer::hand_out(&range);
    if cpu_read {
        CPU_READ.lock().unwrap_or_else(|e| e.into_inner()).insert(handle);
    }
    handle
}

fn hand_out_whole(t: &At, texinfo: usize, class: Class, first: u32, size: u32, hash: u64, counter: &mut i32) -> u64 {
    let handle = hand_out(t, Kind::Whole, texinfo, class, first, size, hash);
    if small(size) {
        SMALL.lock().unwrap_or_else(|e| e.into_inner()).insert(handle, size);
        *counter = counter.wrapping_add(size as i32);
    }
    handle
}

fn release_whole(handle: u64, size: u32) -> Option<u32> {
    if !layer::is_handle(handle) {
        warn(Warn::NotHandle, || format!("whole range given back is no handle ({handle:#x})"));
        return None;
    }
    let counted = SMALL.lock().unwrap_or_else(|e| e.into_inner()).remove(&handle);
    CPU_READ.lock().unwrap_or_else(|e| e.into_inner()).remove(&handle);
    layer::release(handle);
    match counted {
        Some(bytes) if bytes != size => {
            warn(Warn::SmallCount, || format!("small handle size mismatch ({size:#x} vs {bytes:#x})"));
            Some(bytes)
        }
        Some(bytes) => Some(bytes),
        None if small(size) => {
            warn(Warn::SmallCount, || format!("small handle not counted ({size:#x})"));
            Some(size)
        }
        None => None,
    }
}

fn release_in_place(handle: u64) {
    if !layer::is_handle(handle) {
        warn(Warn::NotHandle, || format!("in-place range given back is no handle ({handle:#x})"));
        return;
    }
    CPU_READ.lock().unwrap_or_else(|e| e.into_inner()).remove(&handle);
    layer::release(handle);
}

fn set_levels(handle: u64, first: u32) {
    if layer::is_handle(handle) {
        layer::set_levels(handle, first);
    } else {
        warn(Warn::NotHandle, || format!("in-place texture memory is no handle ({handle:#x})"));
    }
}

extern "system" fn residency_update(job: u64) -> u64 {
    let t = at();
    let job = job as usize;
    let mut counter: i32 = 0;
    // SAFETY: job struct, ring buffer, and global lists under title lock.
    unsafe {
        let (read_at, write_at) = (get::<u32>(job + 0x68), get::<u32>(job + 0x6C));
        if write_at != read_at {
            let ring = get::<usize>(job + 0x60);
            let (capacity, entries) = (get::<u32>(ring + 0x10), get::<usize>(ring));
            let mut i = read_at;
            loop {
                let entry = Entry(entries + 16 * i as usize);
                let levels = entry.levels();
                if (levels & 7) as u8 > (levels >> 61) as u8 {
                    let texinfo = entry.texinfo();
                    if levels < (1 << 61) || u64::from(t.class(texinfo).n()) < (levels >> 61) {
                        drop_levels(t, texinfo, entry, &mut counter);
                    }
                }
                i += 1;
                if i == capacity {
                    i = 0;
                }
                if write_at == i {
                    break;
                }
            }
        }
        let out = get::<i32>(job + 0x7C);
        if out < 0 {
            t.pool_release(out.wrapping_mul(-65536) as i64 as u64);
        }
        let mut i = get::<u32>(job + 0x68);
        let write_at = get::<u32>(job + 0x6C);
        if write_at != i {
            let ring = get::<usize>(job + 0x60);
            let (capacity, entries) = (get::<u32>(ring + 0x10), get::<usize>(ring));
            loop {
                let entry = Entry(entries + 16 * i as usize);
                let texinfo = entry.texinfo();
                let class = t.class(texinfo);
                let (cur, w, n) = (entry.cur(), entry.wanted(), class.n());
                if cur >= w {
                    if w >= 1 && n >= w {
                        let first = class.first(w);
                        let bytes = u32::from(class.pages(first)) << 12;
                        let size = t.round_size(bytes);
                        let handle = hand_out_whole(t, texinfo, class, first, size, t.name_hash(texinfo), &mut counter);
                        entry.set_memory(handle);
                        t.read_for(handle, layer::wants_reads(handle), texinfo, first, 0, 0, bytes);
                        layer::issued(handle);
                        t.slot(texinfo).set_requested(entry.wanted());
                    }
                } else {
                    if cur == 0 {
                        let texture = if n >= w {
                            let size = t.round_size(u32::from(class.pages(class.first(w))) << 12);
                            fresh_range(t, texinfo, class.first(w), size, class.size(), &mut counter)
                        } else {
                            let hash = t.name_hash(texinfo);
                            let handle = hand_out(t, Kind::InPlace, texinfo, class, class.first(w), class.size(), hash);
                            let view = u64::from(class.size().wrapping_sub(u32::from(class.base())));
                            t.create_texture(hash, class, handle, view)
                        };
                        if texture == 0 {
                            unreached("create_texture returned null");
                        }
                        entry.set_memory(texture);
                    } else if n >= w {
                        let size = t.round_size(u32::from(class.pages(class.first(w))) << 12);
                        let handle = hand_out_whole(t, texinfo, class, class.first(w), size, t.name_hash(texinfo), &mut counter);
                        entry.set_memory(handle);
                    } else if n >= cur {
                        let hash = t.name_hash(texinfo);
                        let handle = hand_out(t, Kind::InPlace, texinfo, class, class.first(w), class.size(), hash);
                        entry.set_memory(handle);
                    }
                    commit_levels(t, entry.texinfo(), entry);
                }
                i += 1;
                if i == capacity {
                    i = 0;
                }
                if write_at == i {
                    break;
                }
            }
        }
        let pages_in = get::<i32>(job + 0x78);
        t.pool_release((i64::from(pages_in.wrapping_shl(16))).wrapping_sub(i64::from(counter)) as u64);
        put::<u64>(job + 0x58, u64::MAX);
        let pending = t.g(t.m.globals.jobs_pending);
        put::<usize>(pending, get::<usize>(get::<usize>(pending)));
        put::<usize>(job, 0);
        let reading = t.g(t.m.globals.jobs_reading);
        let tail = t.g(t.m.globals.jobs_reading_tail);
        let last = if get::<usize>(reading) != 0 { get::<usize>(tail) } else { reading };
        put::<usize>(last, job);
        put::<usize>(tail, job);
        let seq = t.call0(t.m.calls.issued_seq);
        put::<u64>(job + 0x58, seq);
        seq
    }
}

fn fresh_range(t: &At, texinfo: usize, first: u32, size: u32, view: u32, counter: &mut i32) -> u64 {
    let class = t.class(texinfo);
    let hash = t.name_hash(texinfo);
    let handle = hand_out_whole(t, texinfo, class, first, size, hash, counter);
    let view = if view != 0 { view } else { size };
    t.create_texture(hash, class, handle, u64::from(view))
}

fn slot_takes(t: &At, slot: Slot, mem: u64) {
    if slot.texture() != 0 {
        t.take_storage(slot.texture(), mem);
    } else {
        slot.set_texture(mem);
        slot.set_resident(0);
    }
}

fn commit_levels(t: &At, texinfo: usize, entry: Entry) {
    let slot = t.slot(texinfo);
    let (cur, w) = (entry.cur(), entry.wanted());
    if cur == 0 && w == 0 {
        slot.set_texture(entry.memory());
        slot.set_resident(0);
        return;
    }
    let class = t.class(texinfo);
    let n = class.n();
    if n >= w {
        let mem = entry.memory();
        let handle = if mem == 0 {
            memory(slot.texture())
        } else if cur != 0 {
            mem
        } else {
            let handle = memory(mem);
            slot_takes(t, slot, mem);
            handle
        };
        let first = class.first(entry.wanted());
        let bytes = u32::from(class.pages(first)) << 12;
        t.read_for(handle, layer::wants_reads(handle), texinfo, first, 0, 0, bytes);
        layer::issued(handle);
        return;
    }
    let (handle, held) = if cur == 0 {
        slot_takes(t, slot, entry.memory());
        (memory(slot.texture()), 0)
    } else if n < cur {
        let handle = memory(slot.texture());
        set_levels(handle, class.first(w));
        (handle, cur)
    } else {
        (entry.memory(), 0)
    };
    let wants = layer::wants_reads(handle);
    let next = class.first(held + 1);
    let start = if held == 0 { 0 } else { class.offset(next) };
    let slices = class.slices();
    if slices != 0 {
        let to = u32::from(class.offset(next)) << 12;
        let last = class.first(w);
        let bytes = u32::from(class.pages(last).wrapping_add(class.offset(last)).wrapping_sub(start)) << 12;
        if slices == 1 {
            t.read_for(handle, wants, texinfo, next, 0, to, bytes);
            layer::issued(handle);
            return;
        }
    }
    if (held as u8) < (w as u8) {
        let mut k = held;
        loop {
            k += 1;
            let level_at = class.first(k);
            // SAFETY: title level-bytes helper.
            let level = unsafe { t.call2(t.m.calls.level_bytes, u64::from(get::<u32>(texinfo)), u64::from(level_at)) } as u32;
            if slices != 0 {
                let part = level & 0xFFF_0000;
                let mut from = 0u32;
                for slice in 0..u32::from(slices) {
                    let to = u32::from(class.offset(level_at)).wrapping_add(slice.wrapping_mul(u32::from(class.stride()))) << 12;
                    t.read_for(handle, wants, texinfo, level_at, from, to, part);
                    from = from.wrapping_add(part);
                }
            }
            if k == w {
                break;
            }
        }
    }
    layer::issued(handle);
}

fn drop_levels(t: &At, texinfo: usize, entry: Entry, counter: &mut i32) {
    let slot = t.slot(texinfo);
    let (cur, w) = (entry.cur(), entry.wanted());
    if cur == 0 && w == 0 {
        if slot.dword8() == 0 && slot.texture() != 0 {
            t.release_ref(slot.texture());
            slot.set_texture(0);
            slot.set_resident(0);
        }
        return;
    }
    let class = t.class(texinfo);
    let n = class.n();
    let keep = if n >= cur {
        if w != 0 {
            unreached("whole set dropped to nonzero levels");
        }
        let size = t.round_size(u32::from(class.pages(class.first(cur))) << 12);
        let texture = slot.texture();
        if let Some(bytes) = release_whole(memory(texture), size) {
            *counter = counter.wrapping_sub(bytes as i32);
        }
        set_memory(texture, 0);
        entry.memory() != 0 || slot.dword8() != 0
    } else if w == 0 {
        let (dword8, mem) = (slot.dword8(), entry.memory());
        free_texture_va(slot.texture());
        mem != 0 || dword8 != 0
    } else {
        let handle = memory(slot.texture());
        set_levels(handle, class.first(w));
        layer::issued(handle);
        if u32::from(slot.resident()) > w {
            slot.set_resident(w);
        }
        return;
    };
    if keep {
        t.take_storage(slot.texture(), 0);
        t.set_min_mip(slot.texture(), 0);
    } else {
        t.release_ref(slot.texture());
        slot.set_texture(0);
    }
    slot.set_resident(0);
}

fn free_texture_va(texture: u64) {
    let handle = memory(texture);
    if handle != 0 {
        release_in_place(handle);
        set_memory(texture, 0);
    }
}

extern "system" fn release_levels(texinfo: u64, entry: u64) -> u64 {
    let t = at();
    let (texinfo, entry) = (texinfo as usize, Entry(entry as usize));
    let cur = entry.cur();
    if cur == 0 {
        return 0;
    }
    let w = entry.wanted();
    let slot = t.slot(texinfo);
    let class = t.class(texinfo);
    let n = class.n();
    if n >= cur {
        slot.set_requested(w);
        slot.pending().fetch_sub(1, Ordering::SeqCst);
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
            let first = slot.shown(class);
            if class.late_view() {
                t.set_min_mip(slot.texture(), first);
            } else {
                t.slot_set_min_mip(texinfo, first);
            }
        }
        let size = t.round_size(u32::from(class.pages(class.first(entry.cur()))) << 12);
        if let Some(bytes) = release_whole(entry.memory(), size).or((!small(size)).then_some(size))
            && bytes != 0
        {
            t.pool_release(u64::from(bytes));
        }
    } else if n >= w {
        slot.set_requested(w);
        slot.pending().fetch_sub(1, Ordering::SeqCst);
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
            t.slot_set_min_mip(texinfo, slot.shown(class));
        }
        let level_at = class.first(entry.cur());
        let bytes = ((u32::from(class.offset(level_at)) + u32::from(class.pages(level_at))) << 12)
            .wrapping_add(0xFFFF)
            & 0x3FFF_0000;
        release_in_place(entry.memory());
        t.pool_release(u64::from(bytes));
    }
    0
}

extern "system" fn release_ready(key: u64, levels: u64, old: u64) -> u64 {
    let t = at();
    let cur = (levels & 7) as u32;
    if cur == 0 {
        return 1;
    }
    let class = Class(t.g(t.m.globals.classes) + 56 * (key as usize & 0xFFF));
    let n = class.n();
    if n < cur && u64::from(n) < (levels >> 61) {
        return 1;
    }
    if !layer::is_handle(old) {
        warn(Warn::NotHandle, || format!("releasing job old memory is no handle ({old:#x})"));
        return 1;
    }
    u64::from(!layer::reads_pending(old))
}

extern "system" fn drop_ready(texinfo: u64, levels: u64) -> u64 {
    let t = at();
    let texinfo = texinfo as usize;
    let (cur, w) = ((levels & 7) as u32, (levels >> 61) as u32);
    if cur == 0 && w == 0 {
        return 1;
    }
    let class = t.class(texinfo);
    if class.n() < cur {
        if class.slices() == 0 {
            return 1;
        }
    } else if w != 0 {
        return 1;
    }
    let handle = memory(t.slot(texinfo).texture());
    if !layer::is_handle(handle) {
        warn(Warn::NotHandle, || format!("dropping texture memory is no handle ({handle:#x})"));
        return 1;
    }
    u64::from(!layer::reads_pending(handle))
}

extern "system" fn swap_in(texinfo: u64, entry: u64) -> u64 {
    let (texinfo, entry) = (texinfo as usize, Entry(entry as usize));
    let t = at();
    let slot = t.slot(texinfo);
    let texture = slot.texture();
    if texture == 0 {
        return 0;
    }
    let (cur, w) = (entry.cur(), entry.wanted());
    let class = t.class(texinfo);
    let n = class.n();
    if cur != 0 && (n >= cur || n >= w) {
        let old = memory(texture);
        let pitch = if n >= cur {
            let bytes = if n >= w {
                u32::from(class.pages(class.first(w))) << 12
            } else {
                class.size().wrapping_sub(u32::from(class.base()))
            };
            bytes >> 10
        } else {
            4 * u32::from(class.pages(class.first(w)))
        };
        set_memory(texture, entry.memory());
        // SAFETY: title texture header fields at +8 and +0xC.
        unsafe {
            let addr = texture as usize;
            put::<u16>(addr + 0xC, (get::<u16>(addr + 0xC) & 0xF000) | 0x400);
            put::<u32>(addr + 8, pitch);
        }
        entry.set_memory(old);
        slot.pending().fetch_add(1, Ordering::SeqCst);
    } else {
        if slot.pending().load(Ordering::SeqCst) == 0 {
            slot.set_resident(entry.wanted());
        }
        entry.set_memory(0);
        slot.set_requested(entry.wanted());
    }
    if !class.late_view() || entry.memory() == 0 {
        t.set_min_mip(slot.texture(), slot.shown(class));
    }
    0
}

extern "system" fn slot_free_memory(texinfo: u64, at_texture: u64) -> u64 {
    let t = at();
    let texinfo = texinfo as usize;
    // SAFETY: slot texture pointer.
    let texture = unsafe { get::<u64>(at_texture as usize) };
    if memory(texture) != 0 {
        let class = t.class(texinfo);
        // SAFETY: texinfo slot index.
        let index = unsafe { get::<u16>(texinfo + 6) };
        let slot = t.slot(texinfo);
        let requested = u32::from(slot.requested());
        let in_place = if requested != 0 { class.n() < requested } else { class.n() == 0 };
        if in_place {
            free_texture_va(texture);
        } else {
            // SAFETY: title requested-bytes helper.
            let bytes = unsafe { t.call2(t.m.calls.requested_bytes, u64::from(get::<u32>(texinfo)), u64::from(index)) } as u32;
            let size = t.round_size(bytes);
            let owner = slot.texture();
            let given = release_whole(memory(owner), size).or((!small(size)).then_some(size));
            set_memory(owner, 0);
            if let Some(bytes) = given
                && bytes != 0
            {
                t.pool_release(u64::from(bytes));
            }
        }
    }
    // SAFETY: clear slot texture pointer and return slot to free list.
    unsafe {
        put::<u64>(at_texture as usize, 0);
        t.call1(t.m.calls.push_free, texinfo as u64);
    }
    texture
}

fn texture_address(texture: usize) -> u64 {
    // SAFETY: title texture object + optional D3D12 resource vtable +0x58.
    unsafe {
        let resource = get::<usize>(texture + 0x20);
        if resource != 0 {
            let address: extern "system" fn(usize) -> u64 = std::mem::transmute(get::<usize>(get::<usize>(resource) + 0x58));
            address(resource)
        } else {
            get(texture + 0x18)
        }
    }
}

extern "system" fn gpu_address(texture: u64) -> u64 {
    let address = texture_address(texture as usize);
    if layer::is_handle(address) && !layer::is_loaded(address) {
        warn(Warn::AddressOfHandle, || {
            format!("gpu_address asked of texture {texture:#x} with mip handle {address:#x}")
        });
    }
    address
}

fn placed_view(t: &At, texture: usize, resource: &Block<56>, view: &Block<64>, slot: u64) -> u64 {
    if layer::is_handle(texture_address(texture)) {
        // SAFETY: live blocks and view slot.
        unsafe {
            layer::view(resource.at() as *const [u32; 14], view.at() as *const [u32; 16], slot);
            t.call2(t.m.calls.publish_record, slot, 0)
        }
    } else {
        // SAFETY: title placed SRV creation helper.
        unsafe { t.call3(t.m.calls.create_placed_srv, resource.at() as u64, view.at() as u64, slot) }
    }
}

fn view_words(t: &At, texture: usize, srv: &Block<40>) -> Block<64> {
    let mut view = Block::<64>::new();
    // SAFETY: title view-desc conversion helper.
    unsafe { t.call2(t.m.calls.view_desc, view.at_mut() as u64, srv.at() as u64) };
    view.u64(0x28, texture_address(texture));
    // SAFETY: texture flags byte +0x45.
    let flags = unsafe { get::<u8>(texture + 0x45) };
    view.u32(0x3C, if flags & 0x40 != 0 { 0xFFFF_FFFC } else { 3 });
    view
}

extern "system" fn write_view(view: u64, texture: u64, params: u64) -> u64 {
    let t = at();
    let (view, tex, p) = (view as usize, texture as usize, params as usize);
    let mut slot = 0u64;
    // SAFETY: allocate view-pool slot and store in view +0x18.
    unsafe {
        t.call1(t.m.calls.view_alloc, &mut slot as *mut u64 as u64);
        put::<u64>(view + 0x18, slot);
    }
    let pb = |o: usize| unsafe { get::<u8>(p + o) };
    let tb = |o: usize| unsafe { get::<u8>(tex + o) };
    let p32 = |o: usize| unsafe { get::<u32>(p + o) };
    let p64 = |o: usize| unsafe { get::<u64>(p + o) };
    let mut srv = Block::<40>::new();
    let texture_format = u32::from(tb(0x3F));
    let mut format = if pb(0x1A) != 0 { u32::from(pb(0x1A)) } else { texture_format };
    let mapping = p32(0);
    srv.u32(8, if mapping == 2 { 0x1688 } else { (mapping & 0xFFFF_EFFF) ^ 0x1924 });
    let c = u32::from(pb(0x18));
    match texture_format {
        0x37 => {
            if c != 1 {
                return 0;
            }
            format = 0x38;
        }
        0x76 => {
            if c.wrapping_sub(1) as u8 > 1 {
                return 0;
            }
            format = 0x77 + u32::from(c == 2);
        }
        0x14 => {
            if c.wrapping_sub(1) as u8 > 1 {
                return 0;
            }
            format = 0x15 + u32::from(c == 2);
        }
        0x28 => {
            if c != 1 {
                return 0;
            }
            format = 0x29;
        }
        _ => {
            if c != 0 && !(c == 1 && texture_format == 0x38) {
                return 0;
            }
        }
    }
    srv.u32(0, format);
    let f14 = p32(0x14) as f32;
    // SAFETY: title texture descriptor header fields.
    let (array, dim, msaa, flags13) = unsafe { (get::<u16>(tex + 0x3C), tb(0x3E), tb(0x41), get::<i8>(tex + 0x45)) };
    let kind = match pb(0x19) {
        0 => match dim {
            1 if msaa != 0 => if array > 1 || flags13 < 0 { 7 } else { 6 },
            1 => if array > 1 || flags13 < 0 { 5 } else { 4 },
            0 => if array > 1 || flags13 < 0 { 3 } else { 2 },
            2 => if array > 6 || flags13 < 0 { 10 } else { 9 },
            3 => 8,
            _ => return 0,
        },
        1 | 12 => return 0,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 6,
        6 => 5,
        7 => 7,
        8 => 9,
        9 => 10,
        10 | 11 => 8,
        _ => 0,
    };
    match kind {
        4 => {
            srv.u32(4, 4);
            srv.f32(0x1C, f14);
            srv.u64(0x10, p64(4));
            srv.u32(0x18, u32::from(format == 0x16 || format == 0x78));
        }
        2 | 9 | 8 => {
            srv.u32(4, kind);
            srv.u64(0x10, p64(4));
            srv.f32(0x18, f14);
        }
        5 => {
            srv.u32(4, 5);
            // SAFETY: parameters 16 bytes at +4.
            unsafe { srv.copy16(0x10, p + 4) };
            srv.f32(0x24, f14);
        }
        10 => {
            srv.u32(4, 10);
            srv.u64(0x10, p64(4));
            srv.u32(0x18, p32(0xC).wrapping_mul(6));
            srv.u32(0x1C, p32(0x10));
            srv.f32(0x20, f14);
        }
        3 => {
            srv.u32(4, 3);
            // SAFETY: parameters 16 bytes at +4.
            unsafe { srv.copy16(0x10, p + 4) };
            srv.f32(0x20, f14);
        }
        6 => {
            srv.u32(4, 6);
            srv.u32(0x10, 0);
        }
        7 => {
            srv.u32(4, 7);
            srv.u64(0x10, p64(0xC));
        }
        _ => {}
    }
    let alias = if pb(0x1B) == 1 { u32::from(tb(0x4B)) } else { 0 };
    if alias != 0 {
        srv.u32(0, alias);
    } else if t.tracked(tex) {
        // SAFETY: title tracked-resource SRV helper.
        unsafe { t.call3(t.m.calls.create_srv, get::<u64>(tex + 0x20), srv.at() as u64, slot) };
        return 1;
    }
    let words = view_words(t, tex, &srv);
    let mut resource = Block::<56>::new();
    if alias != 0 {
        // SAFETY: title resource vtable +0x50 GetDesc.
        unsafe {
            let object = get::<usize>(tex + 0x20);
            if layer::is_handle(get::<u64>(tex + 0x18)) {
                warn(Warn::ViewOfHandle, || format!("alias-format view of handle texture {tex:#x}"));
            }
            let describe: extern "system" fn(usize, usize) -> u64 =
                std::mem::transmute(get::<usize>(get::<usize>(object) + 0x50));
            describe(object, resource.at_mut());
        }
        resource.u32(0x20, alias);
        resource.0[0x30] &= 0xFA;
    } else {
        // SAFETY: title texture bind flags +0xE.
        t.d3d_desc(&mut resource, tex + 0x38, unsafe { get::<u16>(tex + 0xE) });
    }
    placed_view(t, tex, &resource, &words, slot);
    1
}

extern "system" fn rewrite_view(view: u64, first: u64, mode: u64) -> u64 {
    let t = at();
    let view = view as usize;
    // SAFETY: title view + texture fields.
    let tex = unsafe { get::<usize>(view + 8) };
    let slot = unsafe { get::<u64>(view + 0x18) };
    let tb = |o: usize| unsafe { get::<u8>(tex + o) };
    let format = u32::from(tb(0x3F));
    let levels = u32::from(tb(0x42));
    let mut first = first as u32;
    if first == 15 {
        first = levels.wrapping_sub(1);
    }
    let mut srv = Block::<40>::new();
    srv.u32(0, format);
    let mode = mode as u32;
    srv.u32(8, if mode == 2 { 0x1688 } else { (mode & 0xFFFF_EFFF) ^ 0x1924 });
    // SAFETY: title texture fields.
    let (array, dim, flags12, flags13) = unsafe { (get::<u16>(tex + 0x3C), tb(0x3E), tb(0x44), get::<i8>(tex + 0x45)) };
    let mut shifted = false;
    if (dim < 2 && array >= 2) || (dim == 2 && array >= 7) || flags13 < 0 {
        srv.u32(4, 5);
        srv.u32(0x10, first);
        srv.u32(0x14, levels.wrapping_sub(first));
        srv.u32(0x18, 0);
        srv.u32(0x1C, if dim == 3 { 1 } else { u32::from(array) });
        srv.u32(0x20, u32::from(format == 0x16));
        srv.u32(0x24, 0);
    } else if dim == 2 {
        srv.u32(4, 9);
        srv.u32(0x10, first);
        srv.u32(0x14, levels.wrapping_sub(first));
        srv.u32(0x18, 0);
        // SAFETY: texture object and memory fields.
        let handle = unsafe { get::<usize>(tex + 0x20) == 0 && layer::is_handle(get::<u64>(tex + 0x18)) };
        shifted = flags12 & 0x10 == 0 && !t.tracked(tex) && first != levels.wrapping_sub(1) && !handle;
    } else if dim == 3 && array >= 2 {
        srv.u32(4, 8);
        srv.u32(0x10, first);
        srv.u32(0x14, levels.wrapping_sub(first));
        srv.u32(0x18, 0);
    } else {
        srv.u32(4, 4);
        srv.u32(0x10, first);
        srv.u32(0x14, levels.wrapping_sub(first));
        srv.u32(0x18, u32::from(format == 0x16));
        srv.u32(0x1C, 0);
    }
    if !shifted && t.tracked(tex) {
        // SAFETY: title tracked-resource SRV helper.
        return unsafe { t.call3(t.m.calls.create_srv, get::<u64>(tex + 0x20), srv.at() as u64, slot) };
    }
    if shifted {
        srv.u32(0x10, 0);
    }
    let words = view_words(t, tex, &srv);
    let mut resource = Block::<56>::new();
    // SAFETY: texture bind flags +0xE.
    t.d3d_desc(&mut resource, tex + 0x38, unsafe { get::<u16>(tex + 0xE) });
    if shifted {
        let shift = first & 0x3F;
        resource.u64(0x10, resource.get64(0x10) >> shift);
        resource.u32(0x18, resource.get32(0x18) >> (first & 0x1F));
        resource.u16(0x1E, resource.get_u16(0x1E).wrapping_sub(first as u16));
    }
    placed_view(t, tex, &resource, &words, slot)
}

static NO_IMAGE: AtomicU64 = AtomicU64::new(0);

fn tls_ready(t: &At) -> usize {
    let array: usize;
    // SAFETY: reads TEB static TLS array pointer.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    // SAFETY: reads title's redirected static TLS block using the OS TLS index
    // captured by `victory-loader` before `_tls_index` was zeroed.
    unsafe {
        let idx = victory_loader::title_tls_index() as usize;
        let block = get::<usize>(array + 8 * idx);
        if get::<u8>(block + 8) == 0 {
            t.call0(t.m.calls.tls_init);
        }
        block
    }
}

extern "system" fn readback_once() -> u64 {
    let t = at();
    let g = &t.m.globals;
    // SAFETY: title globals, dictionary, texture, and readback item.
    unsafe {
        if get::<u8>(t.g(g.readback_done)) != 0 {
            return 0;
        }
        let dictionary = u64::from(get::<u32>(t.g(g.readback_dict)));
        if t.call1(t.m.calls.dict_ready, dictionary) as u8 == 0 {
            return 0;
        }
        let texture = t.call2(t.m.calls.texture_by_hash, dictionary, g.readback_hash);
        put::<u64>(t.g(g.readback_texture), texture);
        if texture == 0 {
            return 0;
        }
        let handle = memory(texture);
        if !layer::is_handle(handle) {
            warn(Warn::Reader, || format!("CPU reader texture memory is no handle ({handle:#x})"));
            return 0;
        }
        let Some(image) = layer::cpu_image(handle) else {
            NO_IMAGE.fetch_add(1, Ordering::Relaxed);
            return 0;
        };
        let item = t.call1(t.m.calls.readback_item, texture) as usize;
        put::<u64>(t.g(g.readback_item), item as u64);
        if item == 0 {
            return 0;
        }
        let tls_block = tls_ready(t);
        let (width, height) = (u32::from(get::<u16>(item + 8)), u32::from(get::<u16>(item + 0xA)));
        let depth = if get::<u8>(item + 0xE) == 3 { u32::from(get::<u16>(item + 0xC)).max(1) } else { 1 };
        let format = get::<u8>(item + 0xF);
        let blocks = format.wrapping_sub(70) < 15 || format.wrapping_sub(94) < 6 || format.wrapping_sub(121) < 4;
        let layout: Option<(u32, u32, u64, u64)> = if blocks {
            let block = (2 * t.call1(t.m.calls.bits_per_element, u64::from(format)) as u32) & 0x1FFF_FFFE;
            let (wide, high) = (((width + 3) & !3) >> 2, ((height + 3) & !3) >> 2);
            let row = block.wrapping_mul(wide);
            Some((row, high, u64::from(row), u64::from(row) * u64::from(high)))
        } else {
            let object = get::<usize>(item + 0x38);
            if object != 0 && get::<usize>(get::<usize>(object) + 24) == t.f(t.m.calls.linear_offset) {
                let row = get::<u32>(object + 48).wrapping_mul(width);
                Some((row, height, u64::from(get::<u32>(object + 32)), u64::from(get::<u32>(object + 36))))
            } else {
                None
            }
        };
        let fits = image.width == width && image.height == height && image.depth == depth;
        let Some((row, rows, pitch, slice)) = layout.filter(|_| fits) else {
            warn(Warn::ReaderImage, || {
                format!(
                    "CPU reader image ({}x{}x{}) does not fit item ({width}x{height}x{depth}, format {format})",
                    image.width, image.height, image.depth
                )
            });
            finish_readback(t, item);
            return 0;
        };
        let copy = u64::from(image.row_bytes.min(row));
        let length = slice * u64::from(depth - 1) + pitch * u64::from(rows.max(1) - 1) + u64::from(row);
        let mut plain = vec![0u8; length as usize];
        for z in 0..u64::from(depth) {
            for y in 0..u64::from(rows.min(image.rows)) {
                let from = ((z * u64::from(image.rows) + y) * u64::from(image.row_bytes)) as usize;
                let to = (slice * z + pitch * y) as usize;
                if let Some(bytes) = image.bytes.get(from..from + copy as usize) {
                    plain[to..to + copy as usize].copy_from_slice(bytes);
                }
            }
        }
        put::<u64>(item + 0x18, plain.as_ptr() as u64);
        put::<u8>(item + 0x4A, 1);
        put::<u8>(get::<usize>(tls_block + 0x12A8) + 0x121A4, 1);
        let texel: extern "system" fn(usize, usize, u64, u64, u64, u64, u64, u64, u64) -> u64 =
            std::mem::transmute(get::<usize>(get::<usize>(item)));
        let table = t.g(g.readback_table);
        let mut out = Block::<16>::new();
        let mut row_start = 0i32;
        for x in 0..width {
            for y in 0..height {
                texel(item, out.at_mut(), u64::from(x), u64::from(y), 0, 0, 0, 2, 0);
                let index = row_start.wrapping_add(y as i32) as i64;
                put::<[u8; 16]>((table as i64 + 16 * index) as usize, out.0);
            }
            row_start = row_start.wrapping_add(height as i32);
        }
        drop(plain);
        finish_readback(t, item);
    }
    0
}

fn finish_readback(t: &At, item: usize) {
    let g = &t.m.globals;
    let _ = tls_ready(t);
    // SAFETY: free readback item and mark done.
    unsafe {
        t.call1(t.m.calls.item_free_dest, item as u64);
        t.call1(t.m.calls.item_free, item as u64);
        put::<u64>(t.g(g.readback_item), 0);
        put::<u8>(t.g(g.readback_done), 1);
    }
}

/// Replaces the 10 streamed mip-handling functions in the mapped image at `base`
/// atomically (all verified before any jump is written). Gated by `VICTORY_MIPS`
/// (default on; `=0` disables).
pub(crate) fn install(blake3_hex: &str, base: usize) {
    if !victory_hle::mips::enabled() {
        return;
    }
    let Some(m) = victory_game::mips::mips(blake3_hex) else {
        return;
    };
    let replacements: [(&str, &Function, usize); 10] = [
        ("residency_update", &m.residency_update, residency_update as *const () as usize),
        ("release_levels", &m.release_levels, release_levels as *const () as usize),
        ("release_ready", &m.release_ready, release_ready as *const () as usize),
        ("drop_ready", &m.drop_ready, drop_ready as *const () as usize),
        ("swap_in", &m.swap_in, swap_in as *const () as usize),
        ("slot_free_memory", &m.slot_free_memory, slot_free_memory as *const () as usize),
        ("gpu_address", &m.gpu_address, gpu_address as *const () as usize),
        ("write_view", &m.write_view, write_view as *const () as usize),
        ("rewrite_view", &m.rewrite_view, rewrite_view as *const () as usize),
        ("readback_once", &m.readback_once, readback_once as *const () as usize),
    ];
    // Verify all 10 prologues before patching any of them.
    for &(name, f, _) in &replacements {
        // SAFETY: `base` is the mapped title image; entry bytes lie inside it.
        let actual = unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) };
        if actual != f.entry {
            eprintln!("hook           mips skipped: {name} at +{:#x} entry bytes did not match", f.rva);
            return;
        }
    }
    let _ = AT.set(At { m, base });
    for &(name, f, hook) in &replacements {
        // SAFETY: verified above; no title code is executing yet.
        if let Err(e) = unsafe { victory_loader::replace(base + f.rva, f.entry, hook) } {
            panic!("mips: failed to replace {name} at +{:#x} after verification: {e}", f.rva);
        }
    }
    println!(
        "hook           mips ({} streamed mip-handle replacements active)",
        replacements.len()
    );
}
