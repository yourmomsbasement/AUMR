//! Per-build function RVAs, entry verification bytes, helper call targets, and
//! global offsets for streamed mip-handle replacement (`apps/victory/src/mips.rs`).
//!
//! Strictly follows `docs/asset-policy.md`: build BLAKE3 identities, RVAs,
//! entry verification bytes, and field offsets only.

use crate::hooks::Function;

/// Replaced mip-streaming functions and their helper call/global tables.
#[derive(Debug, Clone, Copy)]
pub struct Mips {
    /// BLAKE3 hex digest of the executable build.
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
    pub calls: Calls,
    pub globals: Globals,
}

/// Title helper functions invoked by the mip-handle replacements (RVAs).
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
}

/// Title global variables read by the mip-handle replacements (RVAs).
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
        files: 0x929_CF20,
    },
}];

/// Returns the mip-streaming hook table for `blake3_hex`, if supported.
pub fn mips(blake3_hex: &str) -> Option<&'static Mips> {
    MIPS.iter().find(|m| m.blake3.eq_ignore_ascii_case(blake3_hex))
}
