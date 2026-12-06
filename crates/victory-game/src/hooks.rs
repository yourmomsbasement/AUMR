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

/// Graphics-heap write-event detours and layout offsets (`victory_gpu::heapfeed`).
#[derive(Debug, Clone, Copy)]
pub struct HeapEvents {
    pub writeback: Function,
    pub flip: Function,
    pub enqueue_lists: Function,
    pub enqueue_batch: Function,
    pub discard_batch: Function,
    pub kick: Function,
    pub kick_async: Function,
    pub end_phase_submit: Function,
    pub material_create: Function,
    pub material_set_param: Function,
    pub material_copy_param: Function,
    pub material_set_texture: Function,
    pub material_rebuild_textures: Function,
    pub material_bind: Function,
    pub record_rebuild: Function,
    pub drawpacket_build: Function,
    pub view_finish: Function,
    pub view_items: ViewItems,
    pub frame_heaps: FrameHeapGlobals,
    pub transient: TransientPages,
    pub materials: MaterialInstances,
    pub record_pool: RecordPool,
    pub draw_record_at: usize,
    pub draw_record: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct ViewItems {
    pub view_at: usize,
    pub lists: usize,
    pub list_stride: usize,
    pub count_at: usize,
    pub entries_at: usize,
    pub entry: usize,
    pub entry_entity_at: usize,
    pub skip_at: usize,
    pub skip_bit: u8,
    pub item_count_at: usize,
    pub items_at: usize,
    pub items_most: usize,
    pub item_key_at: usize,
    pub view_shift: u32,
    pub sub_shift: u32,
    pub sub_mask: u32,
    pub lod_lists_at: usize,
    pub lods: usize,
    pub list_entry: usize,
    pub record_count_at: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct FrameHeapGlobals {
    pub base: usize,
    pub state: usize,
    pub buffers: usize,
    pub buffer_stride: usize,
    pub buffer_slots: usize,
    pub sizes: usize,
    pub counts: usize,
    pub written_back: [usize; 3],
    pub cards: [usize; 1],
    pub gpupool: usize,
    pub gpupool_size: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct TransientPages {
    pub pool_base: usize,
    pub pool_size: usize,
    pub page_count: usize,
    pub page_size: usize,
    pub batch_entries_at: usize,
    pub entry_next_at: usize,
    pub entry_freed_at: usize,
    pub page_next_at: usize,
    pub page_memory_at: usize,
    pub entry_taken_at: usize,
    pub page_next_taken_at: usize,
    pub page_at: usize,
    pub cursor_at: usize,
    pub left_at: usize,
    pub trim: usize,
    pub context_cmdbuf_at: usize,
    pub submit_flag_at: usize,
    pub submit_flag: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct MaterialInstances {
    pub handles_at: usize,
    pub handle: usize,
    pub stamp_at: usize,
    pub block_count_at: usize,
    pub block_sizes_at: usize,
    pub params_at: usize,
    pub param_stride: usize,
    pub param_block_at: usize,
    pub param_kind_at: usize,
    pub param_constant: u8,
    pub table_slots_at: usize,
    pub table_slot: usize,
    pub view_index_base: usize,
    pub bind_root_at: usize,
    pub bind_view_at: usize,
    pub bind_textures_at: usize,
    pub no_root_constant: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct RecordPool {
    pub rebuild_at: usize,
    pub index_mask: u64,
    pub pool: usize,
    pub records_at: usize,
    pub stride_at: usize,
    pub record: usize,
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
    /// Graphics-heap write-event detours for `victory_gpu::heapfeed`.
    pub heap_events: Option<HeapEvents>,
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
    heap_events: Some(HeapEvents {
        writeback: Function {
            rva: 0x4E4_B670,
            entry: &[0x48, 0x8D, 0x44, 0x0A, 0xFF],
            rip_relative: &[],
        },
        flip: Function {
            rva: 0x267_84B0,
            entry: &[0x0F, 0xB6, 0x05, 0x4D, 0x5E, 0x13, 0x05],
            rip_relative: &[3],
        },
        enqueue_lists: Function {
            rva: 0x2A_42D0,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            rip_relative: &[],
        },
        enqueue_batch: Function {
            rva: 0x60_7530,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            rip_relative: &[],
        },
        discard_batch: Function {
            rva: 0x1F_6130,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            rip_relative: &[],
        },
        kick: Function {
            rva: 0x5_7300,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
            rip_relative: &[],
        },
        kick_async: Function {
            rva: 0x9_4460,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
            rip_relative: &[],
        },
        end_phase_submit: Function {
            rva: 0x6_0780,
            entry: &[0x56, 0x53, 0x48, 0x83, 0xEC, 0x28],
            rip_relative: &[],
        },
        material_create: Function {
            rva: 0x4F9_66A0,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            rip_relative: &[],
        },
        material_set_param: Function {
            rva: 0x4F9_6890,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            rip_relative: &[],
        },
        material_copy_param: Function {
            rva: 0x128_08C0,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
            rip_relative: &[],
        },
        material_set_texture: Function {
            rva: 0x4F6_69B0,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
            rip_relative: &[],
        },
        material_rebuild_textures: Function {
            rva: 0x249_A790,
            entry: &[0x55, 0x41, 0x57, 0x41, 0x56],
            rip_relative: &[],
        },
        material_bind: Function {
            rva: 0x4DA_8BD0,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            rip_relative: &[],
        },
        record_rebuild: Function {
            rva: 0x4F3_F640,
            entry: &[0x41, 0x56, 0x56, 0x57, 0x53],
            rip_relative: &[],
        },
        drawpacket_build: Function {
            rva: 0x35A_3B80,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            rip_relative: &[],
        },
        view_finish: Function {
            rva: 0x3_1890,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            rip_relative: &[],
        },
        view_items: ViewItems {
            view_at: 0x184,
            lists: 0x856_3F08,
            list_stride: 16,
            count_at: 4,
            entries_at: 8,
            entry: 24,
            entry_entity_at: 8,
            skip_at: 0x33C,
            skip_bit: 4,
            item_count_at: 0x2B0,
            items_at: 0x160,
            items_most: 23,
            item_key_at: 0xA0,
            view_shift: 25,
            sub_shift: 23,
            sub_mask: 3,
            lod_lists_at: 0x28,
            lods: 4,
            list_entry: 4,
            record_count_at: 32,
        },
        frame_heaps: FrameHeapGlobals {
            base: 0x77A_E310,
            state: 0x77A_E340,
            buffers: 0x77A_E1D0,
            buffer_stride: 0x18,
            buffer_slots: 3,
            sizes: 0x77A_E260,
            counts: 0x77A_E280,
            written_back: [1, 2, 3],
            cards: [4],
            gpupool: 0x77A_E390,
            gpupool_size: 0x77A_E398,
        },
        transient: TransientPages {
            pool_base: 0x75D_F1B8,
            pool_size: 0x75D_F1D0,
            page_count: 0x75D_F1C8,
            page_size: 0x75D_F1CC,
            batch_entries_at: 0x58,
            entry_next_at: 0x70,
            entry_freed_at: 0x68,
            page_next_at: 0x38,
            page_memory_at: 0x10,
            entry_taken_at: 0x60,
            page_next_taken_at: 0x30,
            page_at: 0x88,
            cursor_at: 0x90,
            left_at: 0x98,
            trim: 0x80,
            context_cmdbuf_at: 0x1_2780,
            submit_flag_at: 0xC,
            submit_flag: 1,
        },
        materials: MaterialInstances {
            handles_at: 0x30,
            handle: 16,
            stamp_at: 8,
            block_count_at: 0,
            block_sizes_at: 24,
            params_at: 80,
            param_stride: 16,
            param_block_at: 8,
            param_kind_at: 12,
            param_constant: 3,
            table_slots_at: 3325,
            table_slot: 4,
            view_index_base: 0xA94_3AA8,
            bind_root_at: 0,
            bind_view_at: 1,
            bind_textures_at: 2,
            no_root_constant: 0xFF,
        },
        record_pool: RecordPool {
            rebuild_at: 16,
            index_mask: 0x3F_FFFF,
            pool: 0x8F2_37C8,
            records_at: 16,
            stride_at: 32,
            record: 48,
        },
        draw_record_at: 0x60,
        draw_record: 92,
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
