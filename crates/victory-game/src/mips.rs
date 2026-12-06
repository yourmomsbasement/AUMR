//! Per-build function RVAs, entry verification bytes, helper call RVAs, and
//! global offsets for streamed mip-handle and loaded-texture replacement
//! (`apps/victory/src/mips.rs`).
//!
//! Per `docs/asset-policy.md`, only build BLAKE3 hashes, RVAs, and short entry
//! verification byte slices are stored here.

use crate::hooks::Function;

/// A direct 5-byte `CALL rel32` site in title code: RVA and expected bytes.
#[derive(Debug, Clone, Copy)]
pub struct CallSite {
    pub rva: usize,
    pub bytes: [u8; 5],
}

/// Where a CPU sampler view fill obtains its texture pointer.
#[derive(Debug, Clone, Copy)]
pub enum ViewTexture {
    Global(usize),
    Getter { call: usize, thrice: bool },
}

/// Which entry of `view_layouts` a CPU sampler view fill selects.
#[derive(Debug, Clone, Copy)]
pub enum ViewLayout {
    Fixed(usize),
    ByHeight { height: u16, at: usize, otherwise: usize },
}

/// Descriptor for one of the eight CPU sampler view fill functions.
#[derive(Debug, Clone, Copy)]
pub struct ViewFill {
    pub function: Function,
    pub view: usize,
    pub texture: ViewTexture,
    pub layout: ViewLayout,
}

/// Replaced mip-streaming and loaded-texture functions for one exact build.
#[derive(Debug, Clone, Copy)]
pub struct Mips {
    /// BLAKE3 hex digest of the executable.
    pub blake3: &'static str,
    pub residency_update: Function,
    pub release_levels: Function,
    pub release_ready: Function,
    pub drop_ready: Function,
    pub swap_in: Function,
    pub slot_free_memory: Function,
    pub gpu_address: Function,
    pub write_view: Function,
    pub rewrite_view: Function,
    pub readback_once: Function,
    pub init_loaded: Function,
    pub release: Function,
    pub fills: [ViewFill; 8],
    pub bc_level0: Function,
    pub wind_levels: Function,
    pub rows_from_memory: Function,
    pub ramp_address: CallSite,
    pub ramp_layout: CallSite,
    pub calls: Calls,
    pub globals: Globals,
}

/// Title helper functions invoked by the replacements, by RVA.
#[derive(Debug, Clone, Copy)]
pub struct Calls {
    pub pool_release: usize,
    pub round_size: usize,
    pub file_offset: usize,
    pub file_object: usize,
    pub read: usize,
    pub issued_seq: usize,
    pub create_texture: usize,
    pub name_hash: usize,
    pub take_storage: usize,
    pub release_ref: usize,
    pub set_min_mip: usize,
    pub slot_set_min_mip: usize,
    pub level_bytes: usize,
    pub requested_bytes: usize,
    pub push_free: usize,
    pub d3d_desc: usize,
    pub view_alloc: usize,
    pub create_srv: usize,
    pub view_desc: usize,
    pub create_placed_srv: usize,
    pub publish_record: usize,
    pub dict_ready: usize,
    pub texture_by_hash: usize,
    pub readback_item: usize,
    pub item_free_dest: usize,
    pub item_free: usize,
    pub bits_per_element: usize,
    pub linear_offset: usize,
    pub tls_init: usize,
    pub place_base: usize,
    pub needs_state_track: usize,
    pub alloc_state_track: usize,
    pub plain_size: usize,
    pub create_resource: usize,
    pub view_init: usize,
    pub view_params_clamp: usize,
    pub cpu_address_of: usize,
    pub release_parts: usize,
    pub readback_sync_level: usize,
    pub new16: usize,
    pub item_free_source: usize,
    pub array_reserve: usize,
    pub row_pitch: usize,
    pub slice_pitch: usize,
    pub level_extent: usize,
    pub level_depth: usize,
    pub archetype_drawable: usize,
    pub alloc_aligned: usize,
    pub free: usize,
}

/// Title globals read or written by the replacements, by RVA.
#[derive(Debug, Clone, Copy)]
pub struct Globals {
    pub classes: usize,
    pub slots: usize,
    pub jobs_pending: usize,
    pub jobs_reading: usize,
    pub jobs_reading_tail: usize,
    pub tracked: usize,
    pub readback_done: usize,
    pub readback_dict: usize,
    pub readback_texture: usize,
    pub readback_item: usize,
    pub readback_table: usize,
    pub readback_hash: u64,
    pub tls_index: usize,
    pub loaded_vtable: usize,
    pub view_params_all: usize,
    pub virtual_free: usize,
    pub view_layouts: usize,
    pub layout_vtable: usize,
    pub default_view: usize,
    pub files: usize,
}

const MIPS: &[Mips] = &[Mips {
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    residency_update: Function {
        rva: 0x12_2CE0,
        entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
        rip_relative: &[],
    },
    release_levels: Function {
        rva: 0x12_1C70,
        entry: &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
        rip_relative: &[],
    },
    release_ready: Function {
        rva: 0x4FD_2620,
        entry: &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x4C, 0x89, 0xC6],
        rip_relative: &[],
    },
    drop_ready: Function {
        rva: 0x4FD_26E0,
        entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
        rip_relative: &[],
    },
    swap_in: Function {
        rva: 0x43C_4BF0,
        entry: &[0x56, 0x57, 0x55, 0x53, 0x0F, 0xB7, 0x41, 0x06],
        rip_relative: &[],
    },
    slot_free_memory: Function {
        rva: 0x516_B5D0,
        entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53],
        rip_relative: &[],
    },
    gpu_address: Function {
        rva: 0x4EC_C8F0,
        entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xC8],
        rip_relative: &[],
    },
    write_view: Function {
        rva: 0x501_F530,
        entry: &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
        rip_relative: &[],
    },
    rewrite_view: Function {
        rva: 0x4EC_C510,
        entry: &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
        rip_relative: &[],
    },
    readback_once: Function {
        rva: 0x12_3730,
        entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53],
        rip_relative: &[],
    },
    init_loaded: Function {
        rva: 0x32_5090,
        entry: &[0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x78],
        rip_relative: &[],
    },
    release: Function {
        rva: 0x4FB_0460,
        entry: &[0x56, 0x48, 0x83, 0xEC, 0x40],
        rip_relative: &[],
    },
    fills: [
        ViewFill {
            function: Function {
                rva: 0xB_4670,
                entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0x94, 0xBD, 0xE1, 0x07, 0x00],
                rip_relative: &[],
            },
            view: 0x7ED_0408,
            texture: ViewTexture::Global(0x7C8_4470),
            layout: ViewLayout::Fixed(8),
        },
        ViewFill {
            function: Function {
                rva: 0xB_46E0,
                entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
                rip_relative: &[],
            },
            view: 0x7EC_8948,
            texture: ViewTexture::Getter { call: 0x5CD_6EE0, thrice: true },
            layout: ViewLayout::Fixed(0),
        },
        ViewFill {
            function: Function {
                rva: 0xB_4760,
                entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
                rip_relative: &[],
            },
            view: 0x7ED_03C8,
            texture: ViewTexture::Getter { call: 0x504_3E10, thrice: true },
            layout: ViewLayout::Fixed(2),
        },
        ViewFill {
            function: Function {
                rva: 0x1F_2960,
                entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
                rip_relative: &[],
            },
            view: 0x7EC_EB48,
            texture: ViewTexture::Getter { call: 0x504_3D40, thrice: true },
            layout: ViewLayout::Fixed(3),
        },
        ViewFill {
            function: Function {
                rva: 0x2D_EC90,
                entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0x94, 0x17, 0xBF, 0x07, 0x00],
                rip_relative: &[],
            },
            view: 0x7ED_0428,
            texture: ViewTexture::Global(0x7C8_4480),
            layout: ViewLayout::Fixed(9),
        },
        ViewFill {
            function: Function {
                rva: 0x2E7_8200,
                entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0xC4, 0x1F, 0x05, 0x05, 0x00],
                rip_relative: &[],
            },
            view: 0x7EC_A1C8,
            texture: ViewTexture::Getter { call: 0x504_3D70, thrice: false },
            layout: ViewLayout::ByHeight { height: 2112, at: 0, otherwise: 5 },
        },
        ViewFill {
            function: Function {
                rva: 0x2E7_82A0,
                entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0xA4, 0x37, 0x05, 0x05, 0x00],
                rip_relative: &[],
            },
            view: 0x7EC_BA48,
            texture: ViewTexture::Getter { call: 0x504_3CE0, thrice: false },
            layout: ViewLayout::ByHeight { height: 2112, at: 1, otherwise: 6 },
        },
        ViewFill {
            function: Function {
                rva: 0x2E7_8340,
                entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0xA4, 0x80, 0x05, 0x05, 0x00],
                rip_relative: &[],
            },
            view: 0x7ED_03E8,
            texture: ViewTexture::Getter { call: 0x504_3D10, thrice: false },
            layout: ViewLayout::ByHeight { height: 1056, at: 4, otherwise: 7 },
        },
    ],
    bc_level0: Function {
        rva: 0x56E_1990,
        entry: &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28],
        rip_relative: &[],
    },
    wind_levels: Function {
        rva: 0x97_82F0,
        entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
        rip_relative: &[],
    },
    rows_from_memory: Function {
        rva: 0x404_D770,
        entry: &[0x55, 0x41, 0x57, 0x41, 0x56],
        rip_relative: &[],
    },
    ramp_address: CallSite {
        rva: 0x77_A75D,
        bytes: [0xE8, 0xDE, 0x81, 0x85, 0x04],
    },
    ramp_layout: CallSite {
        rva: 0x77_A876,
        bytes: [0xE8, 0x45, 0xF3, 0x1F, 0x00],
    },
    calls: Calls {
        pool_release: 0x221_C130,
        round_size: 0x4FD_2840,
        file_offset: 0x4ED_31E0,
        file_object: 0x55C_4FE0,
        read: 0x19_41B0,
        issued_seq: 0x19_40C0,
        create_texture: 0x520_4E60,
        name_hash: 0x50E_2130,
        take_storage: 0x545_4CA0,
        release_ref: 0x4FB_0380,
        set_min_mip: 0x555_EB70,
        slot_set_min_mip: 0x4EC_C4F0,
        level_bytes: 0x3BD_D2C0,
        requested_bytes: 0x43C_5080,
        push_free: 0x516_B6B0,
        d3d_desc: 0x4EC_C7F0,
        view_alloc: 0x6_DE60,
        create_srv: 0x16_4EE0,
        view_desc: 0x4EC_C890,
        create_placed_srv: 0x4EC_C800,
        publish_record: 0x4EC_C830,
        dict_ready: 0x4E3_EE00,
        texture_by_hash: 0x2E_7220,
        readback_item: 0x5CA_C460,
        item_free_dest: 0x1F7_9130,
        item_free: 0x18E_F680,
        bits_per_element: 0x4D9_F3C0,
        linear_offset: 0x248_4B50,
        tls_init: 0x55D_B994,
        place_base: 0x4EC_5580,
        needs_state_track: 0x4EC_5500,
        alloc_state_track: 0x48_D790,
        plain_size: 0x97_9820,
        create_resource: 0x193_DE10,
        view_init: 0x4EC_5540,
        view_params_clamp: 0x54D_BDA0,
        cpu_address_of: 0x4FD_2940,
        release_parts: 0x4FB_0540,
        readback_sync_level: 0x97_9590,
        new16: 0x4F9_7130,
        item_free_source: 0x97_9E00,
        array_reserve: 0x579_1040,
        row_pitch: 0x16F_7250,
        slice_pitch: 0x16F_7280,
        level_extent: 0x515_1F10,
        level_depth: 0x97_9900,
        archetype_drawable: 0x4E9_1330,
        alloc_aligned: 0x4D9_C140,
        free: 0x4D9_C130,
    },
    globals: Globals {
        classes: 0x9C3_E1D0,
        slots: 0x9C3_E108,
        jobs_pending: 0x9C3_D808,
        jobs_reading: 0x9C3_D818,
        jobs_reading_tail: 0x9C3_D820,
        tracked: 0xA94_3AB8,
        readback_done: 0x8D4_2B44,
        readback_dict: 0x8D4_2B40,
        readback_texture: 0x8D4_2B48,
        readback_item: 0x8D4_2B50,
        readback_table: 0x8D4_2B60,
        readback_hash: 0xC4A9_C59F_29BB_24DD,
        tls_index: 0x6E0_8B2C,
        loaded_vtable: 0x61E_0370,
        view_params_all: 0x615_C120,
        virtual_free: 0x679_3A70,
        view_layouts: 0x7EC_88A0,
        layout_vtable: 0x61E_CEF0,
        default_view: 0x999_E9E0,
        files: 0x929_CF20,
    },
}];

/// Returns the mip-streaming replacement table for `blake3_hex`, if known.
pub fn mips(blake3_hex: &str) -> Option<&'static Mips> {
    MIPS.iter().find(|m| m.blake3.eq_ignore_ascii_case(blake3_hex))
}
