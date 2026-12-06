//! Per-build function offsets and prologue bytes for title hooks.
//!
//! Strictly follows `docs/asset-policy.md`: build BLAKE3 identities, per-build
//! RVAs, prologue verification bytes, and struct field offsets only.

/// A function in the title image located by RVA and verified by its entry bytes.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    /// Offset from the mapped image base.
    pub rva: usize,
    /// Leading whole instructions displaced by a detour (>= 5 bytes).
    pub entry: &'static [u8],
    /// Offsets within `entry` of 32-bit RIP-relative displacements.
    pub rip_relative: &'static [usize],
}

/// Video frame plane write-back hook metadata.
#[derive(Debug, Clone, Copy)]
pub struct VideoPlanes {
    pub writeback: Function,
    pub no_textures_at: usize,
    pub state_at: usize,
    pub playing: usize,
    pub set_at: usize,
    pub sets_at: usize,
    pub set_stride: usize,
    pub plane_stride: usize,
    pub sets: usize,
    pub planes: usize,
}

/// Pager virtual-window globals (window A, window size, window B).
#[derive(Debug, Clone, Copy)]
pub struct PagerWindows {
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
}

/// Demand-committed write-combined heap hook metadata.
#[derive(Debug, Clone, Copy)]
pub struct WcHeapDemand {
    /// `(rva, console_size)` entries in the title's heap-size table to enlarge.
    pub wc_heap: [(usize, u64); 2],
    /// Global address of the write-combined heap allocator object.
    pub allocator: usize,
    /// `xmem_extheap_alloc_vfn(allocator, size, align)`
    pub alloc: Function,
    /// `xmem_extheap_free_vfn(allocator, address)`
    pub free: Function,
}

/// Texture-event hook table for a single executable build.
#[derive(Debug, Clone, Copy)]
pub struct TextureHooks {
    pub blake3: &'static str,
    /// Descriptor view-pool free function (`desc_view_pool_free(slot)`).
    pub view_pool_free: Option<Function>,
    /// Texture CPU-lock unlock function (`tex_unlock(lock)`).
    pub tex_unlock: Option<Function>,
    /// Video frame plane write-back function and struct offsets.
    pub video_planes: Option<VideoPlanes>,
    /// Pager window globals for translating window-B addresses.
    pub pager_windows: Option<PagerWindows>,
    /// Demand-committed write-combined heap hooks and capacity table.
    pub wc_demand: Option<WcHeapDemand>,
    /// Transient constant-buffer allocation alignment immediates (16 -> 256 bytes).
    pub constant_alignments: &'static [usize],
}

const TEXTURE_HOOKS: &[TextureHooks] = &[TextureHooks {
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    view_pool_free: Some(Function {
        rva: 0x4FB_0580,
        entry: &[0x48, 0x89, 0xC8, 0x48, 0x2B, 0x05, 0x5E, 0x6F, 0x63, 0x02],
        rip_relative: &[6],
    }),
    tex_unlock: Some(Function {
        rva: 0x4E8_ABE0,
        entry: &[0x49, 0x89, 0xC8, 0x48, 0x8B, 0x49, 0x10],
        rip_relative: &[],
    }),
    video_planes: Some(VideoPlanes {
        writeback: Function {
            rva: 0x532_F140,
            entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20],
            rip_relative: &[],
        },
        no_textures_at: 408,
        state_at: 452,
        playing: 9,
        set_at: 108,
        sets_at: 112,
        set_stride: 80,
        plane_stride: 16,
        sets: 3,
        planes: 5,
    }),
    pager_windows: Some(PagerWindows {
        window_a: 0x9E1_DAC0,
        window_size: 0x9E1_DAC8,
        window_b: 0x9E1_DAD0,
    }),
    wc_demand: Some(WcHeapDemand {
        wc_heap: [(0x618_6268, 0x4FD0_0000), (0x618_62B8, 0x8970_0000)],
        allocator: 0x71C_2808,
        alloc: Function {
            rva: 0x221_A620,
            entry: &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
            rip_relative: &[],
        },
        free: Function {
            rva: 0x53E_A000,
            entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20],
            rip_relative: &[],
        },
    }),
    constant_alignments: &[
        0x4D9_F530,
        0x4EE_CCD0,
        0x3_78DD,
        0x4_C11D,
        0x248_D6ED,
        0x248_D79D,
    ],
}];

/// Looks up the texture-event hook table for the executable with `blake3_hex`.
pub fn texture_hooks(blake3_hex: &str) -> Option<&'static TextureHooks> {
    TEXTURE_HOOKS
        .iter()
        .find(|h| h.blake3.eq_ignore_ascii_case(blake3_hex))
}
