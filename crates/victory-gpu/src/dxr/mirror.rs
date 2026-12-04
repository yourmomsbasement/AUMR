//! GPU-side RDNA2 BVH4 → PC DXR 1.1 hardware BLAS cache and TLAS mirror.
//!
//! Eliminates CPU readbacks for hardware raytracing:
//! 1. `EXTRACT_TRIANGLES_HLSL`: decodes 64-byte RDNA2 triangle nodes in VRAM
//!    directly into a tightly packed `float3` vertex buffer (marking unused
//!    triangle slots with quiet NaN so DXR hardware omits them with zero
//!    atomic compaction overhead) and builds a cached hardware BLAS.
//! 2. `CONVERT_INSTANCES_HLSL`: translates 128-byte RDNA2 TLAS instances in
//!    VRAM into 64-byte `D3D12_RAYTRACING_INSTANCE_DESC` structs using a
//!    GPU-resident open-addressed BLAS lookup table (`title_addr_256 -> blas_va`),
//!    setting `InstanceMask = 0` for any uncached BLAS, then builds a hardware
//!    TLAS on the GPU.
//!
//! Enabled via `VICTORY_DXR_MIRROR=1` or `VICTORY_DXR_TRACE=1` (off by default
//! so non-RT runs incur zero overhead).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::{Interface, s};

use crate::host::{HostList, host, transition};

/// Whether the GPU BLAS/TLAS mirror is active (`VICTORY_DXR_MIRROR=1` or
/// `VICTORY_DXR_TRACE=1`, provided host hardware supports DXR 1.1).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_DXR_MIRROR").is_some_and(|v| v == "1")
            || std::env::var_os("VICTORY_DXR_TRACE").is_some_and(|v| v == "1");
        asked && super::supported()
    })
}

/// Latest valid hardware TLAS GPU virtual address (points to the mirrored
/// scene TLAS once built, or a valid empty hardware TLAS as a safe fallback).
static CURRENT_TLAS_VA: AtomicU64 = AtomicU64::new(0);
/// Title virtual address of the scene TLAS currently mirrored in `CURRENT_TLAS_VA`
/// (`0` if only the empty fallback TLAS has been built so far).
static CURRENT_TLAS_TITLE_ADDR: AtomicU64 = AtomicU64::new(0);

/// Returns the title virtual address (`0` if unbuilt) corresponding to `CURRENT_TLAS_VA`.
pub(crate) fn current_tlas_title_addr() -> u64 {
    CURRENT_TLAS_TITLE_ADDR.load(Ordering::Acquire)
}

/// Returns the current hardware TLAS GPUVA for `SLOT_TLAS` root binding,
/// lazily creating an empty valid hardware TLAS if none has been built yet.
pub(crate) fn current_tlas_va(list: &HostList) -> Option<u64> {
    let va = CURRENT_TLAS_VA.load(Ordering::Acquire);
    if va != 0 {
        return Some(va);
    }
    if !super::supported() {
        return None;
    }
    let device = &host()?.device;
    let mut guard = lock_mirror(lock_site::EMPTY_TLAS);
    let mirror = guard.get_or_init(device)?;
    let empty_va = mirror.ensure_empty_tlas(list)?;
    CURRENT_TLAS_VA.store(empty_va, Ordering::Release);
    Some(empty_va)
}

/// GPU compute shader (`cs_5_1`) that decodes `leaf_count` 64-byte RDNA2
/// triangle nodes into `4 * leaf_count` triangles (36 bytes each) in `out_verts`.
///
/// Modes (`flags`):
/// - `flags & 1 == 0`: direct mode — `src_byte_offset` points directly to the
///   first 64-byte triangle node.
/// - `flags & 1 != 0`: header-driven mode — `src_byte_offset` points to the
///   64-byte RDNA2 BLAS header in VRAM (`dword 0` version 6 + bottom-level
///   mark `0x8000` + unpacked `!0x0100`, `dword 1` size in 64B nodes,
///   `dword 13` leaf-nodes byte offset). Invalid/packed headers emit quiet NaN.
///
/// Unused or invalid triangle slots write quiet NaN (`0x7FC00000`) to `v0.x`,
/// which the DXR 1.1 specification guarantees hardware BLAS builders ignore.
const EXTRACT_TRIANGLES_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=5, b0), SRV(t0), UAV(u0)"
cbuffer Params : register(b0) {
    uint src_byte_offset;
    uint leaf_count;
    uint max_triangles;
    uint flags;
    uint avail_bytes;
};
ByteAddressBuffer bvh : register(t0);
RWByteAddressBuffer out_verts : register(u0);

static const uint TRI_VERTS[4][3] = {
    { 0, 1, 2 },
    { 1, 3, 2 },
    { 2, 3, 4 },
    { 2, 4, 0 }
};

void write_inactive(uint tri_idx) {
    uint dst = tri_idx * 36u;
    out_verts.Store(dst, 0x7FC00000u);
    out_verts.Store(dst + 4u, 0u);
    out_verts.Store(dst + 8u, 0u);
}

void write_inactive_node(uint node_idx) {
    [unroll]
    for (uint k = 0; k < 4; k++) {
        uint tri_idx = node_idx * 4u + k;
        if (tri_idx < max_triangles) {
            write_inactive(tri_idx);
        }
    }
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint node_idx = tid.x;
    if (node_idx >= leaf_count) {
        return;
    }
    uint base_off = src_byte_offset;
    uint end_off = src_byte_offset + avail_bytes;
    if ((flags & 1u) != 0u) {
        if (avail_bytes < 128u) {
            write_inactive_node(node_idx);
            return;
        }
        uint d0 = bvh.Load(src_byte_offset);
        uint d1 = bvh.Load(src_byte_offset + 4u);
        uint leaf_off = bvh.Load(src_byte_offset + 52u);
        uint version = d0 & 0xFFFFu;
        uint marks = d0 >> 16u;
        bool valid_blas = (version == 6u) && ((marks & 0x8000u) != 0u) && ((marks & 0x0100u) == 0u);
        uint total_bytes = min((d1 + 1u) * 64u, avail_bytes);
        if (!valid_blas || leaf_off < 64u || leaf_off >= total_bytes) {
            write_inactive_node(node_idx);
            return;
        }
        uint actual_leaves = (total_bytes - leaf_off) / 64u;
        if (node_idx >= actual_leaves) {
            write_inactive_node(node_idx);
            return;
        }
        base_off = src_byte_offset + leaf_off;
    }
    uint node_off = base_off + node_idx * 64u;
    if (node_off + 64u > end_off) {
        write_inactive_node(node_idx);
        return;
    }
    uint id_dword = bvh.Load(node_off + 60u);

    uint3 v[5];
    [unroll]
    for (uint vi = 0; vi < 5; vi++) {
        v[vi] = bvh.Load3(node_off + vi * 12u);
    }

    [unroll]
    for (uint k = 0; k < 4; k++) {
        uint tri_idx = node_idx * 4u + k;
        if (tri_idx >= max_triangles) {
            break;
        }
        uint tri_id = (id_dword >> (k * 8u)) & 0xFFu;
        uint i = tri_id & 3u;
        uint j = (tri_id >> 2u) & 3u;
        uint first = (3u - i - j) & 3u;
        // Valid triangle slots have distinct vertices (i, j, first) in {0, 1, 2}.
        if (i == j || i > 2u || j > 2u || first > 2u) {
            write_inactive(tri_idx);
            continue;
        }
        uint3 p0 = v[TRI_VERTS[k][first]];
        uint3 p1 = v[TRI_VERTS[k][i]];
        uint3 p2 = v[TRI_VERTS[k][j]];
        // Reject NaN/Inf vertices so hardware BLAS bounds stay finite.
        bool finite =
            ((p0.x & 0x7F800000u) != 0x7F800000u) && ((p0.y & 0x7F800000u) != 0x7F800000u) && ((p0.z & 0x7F800000u) != 0x7F800000u) &&
            ((p1.x & 0x7F800000u) != 0x7F800000u) && ((p1.y & 0x7F800000u) != 0x7F800000u) && ((p1.z & 0x7F800000u) != 0x7F800000u) &&
            ((p2.x & 0x7F800000u) != 0x7F800000u) && ((p2.y & 0x7F800000u) != 0x7F800000u) && ((p2.z & 0x7F800000u) != 0x7F800000u);
        if (!finite) {
            write_inactive(tri_idx);
            continue;
        }
        uint dst = tri_idx * 36u;
        out_verts.Store3(dst, p0);
        out_verts.Store3(dst + 12u, p1);
        out_verts.Store3(dst + 24u, p2);
    }
}
"#;

/// GPU compute shader (`cs_5_1`) that converts 128-byte RDNA2 TLAS instances
/// into 64-byte `D3D12_RAYTRACING_INSTANCE_DESC` structs using a GPU open-
/// addressed BLAS table `[key_addr_256, pad, va_lo, va_hi]`.
///
/// Modes (`flags`):
/// - `flags & 1 == 0`: direct mode — `src_byte_offset` points directly to the
///   128-byte instance array.
/// - `flags & 1 != 0`: header-driven mode — `src_byte_offset` points to the
///   64-byte RDNA2 TLAS header in VRAM (`dword 0` version 6 + top-level
///   `!(marks & 0x8000)`, `dword 3` instance count, `dword 13` instance array
///   byte offset). Out-of-range or invalid headers emit `InstanceMask = 0`.
const CONVERT_INSTANCES_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=5, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer Params : register(b0) {
    uint src_byte_offset;
    uint instance_count;
    uint table_mask;
    uint flags;
    uint avail_bytes;
};
ByteAddressBuffer rdna_instances : register(t0);
ByteAddressBuffer blas_table : register(t1);
RWByteAddressBuffer out_descs : register(u0);

void write_disabled_instance(uint dst) {
    uint4 z = uint4(0u, 0u, 0u, 0u);
    out_descs.Store4(dst, z);
    out_descs.Store4(dst + 16u, z);
    out_descs.Store4(dst + 32u, z);
    out_descs.Store4(dst + 48u, z);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= instance_count) {
        return;
    }
    uint base_off = src_byte_offset;
    uint end_off = src_byte_offset + avail_bytes;
    uint dst = idx * 64u;
    if ((flags & 1u) != 0u) {
        if (avail_bytes < 192u) {
            write_disabled_instance(dst);
            return;
        }
        uint d0 = rdna_instances.Load(src_byte_offset);
        uint actual_count = rdna_instances.Load(src_byte_offset + 12u);
        uint inst_off = rdna_instances.Load(src_byte_offset + 52u);
        uint version = d0 & 0xFFFFu;
        uint marks = d0 >> 16u;
        bool valid_tlas = (version == 6u) && ((marks & 0x8000u) == 0u) && (inst_off >= 64u);
        if (!valid_tlas || idx >= actual_count) {
            write_disabled_instance(dst);
            return;
        }
        base_off = src_byte_offset + inst_off;
    }
    uint src = base_off + idx * 128u;
    if (src + 128u > end_off) {
        write_disabled_instance(dst);
        return;
    }

    // Dwords 0..11: 3x4 affine transform (identical layout to D3D12).
    uint4 r0 = rdna_instances.Load4(src);
    uint4 r1 = rdna_instances.Load4(src + 16u);
    uint4 r2 = rdna_instances.Load4(src + 32u);
    uint4 meta = rdna_instances.Load4(src + 48u);
    // meta.x = InstanceID (24b) | InstanceMask (8b)
    // meta.y = HitGroupContribution (24b) | Flags (8b)
    // meta.z = root_pointer
    // meta.w = blas_addr_256 (title BLAS address >> 8)
    uint key = meta.w;
    uint va_lo = 0u;
    uint va_hi = 0u;
    bool found = false;
    if (key != 0u) {
        uint slot = (key * 2654435761u) & table_mask;
        for (uint probe = 0u; probe < 32u; probe++) {
            uint4 entry = blas_table.Load4(((slot + probe) & table_mask) * 16u);
            if (entry.x == key) {
                va_lo = entry.z;
                va_hi = entry.w;
                found = (va_lo != 0u || va_hi != 0u);
                break;
            }
            if (entry.x == 0u) {
                break;
            }
        }
    }

    uint id_and_mask = found ? meta.x : (meta.x & 0x00FFFFFFu);
    // Pack the RDNA2 TLAS instance node index (64-byte units from TLAS start)
    // into `InstanceContributionToHitGroupIndex` (low 24 bits of dword 13)
    // while preserving only the 4 standard PC DXR instance flags in bits 24..27
    // (stripping Xbox-only `TAPU4`/`TAPU16` rebraid bits 30..31 from `d3d12_xs.h`).
    // Lowered closest-hit RayQuery shaders reconstruct the exact RDNA2
    // instance node pointer as `(CommittedInstanceContributionToHitGroupIndex() << 3) | 6`.
    uint inst_node_64 = ((base_off - src_byte_offset) + idx * 128u) >> 6u;
    uint contrib_and_flags = (meta.y & 0x0F000000u) | (inst_node_64 & 0x00FFFFFFu);
    // If an RDNA2 instance had mask 0 despite a valid BLAS, keep mask 0 (disabled).
    out_descs.Store4(dst, r0);
    out_descs.Store4(dst + 16u, r1);
    out_descs.Store4(dst + 32u, r2);
    out_descs.Store4(dst + 48u, uint4(id_and_mask, contrib_and_flags, va_lo, va_hi));
}
"#;

/// Size of the GPU open-addressed BLAS lookup table (power of two; 16384 slots
/// = 256 KiB, keeping load factor <= 62.5% for up to `MAX_CACHED_BLAS` entries).
const TABLE_SLOTS: usize = 16384;
const TABLE_MASK: u32 = (TABLE_SLOTS - 1) as u32;
const TABLE_BYTES: u64 = (TABLE_SLOTS * 16) as u64;
/// Number of ring-buffered upload slices for `table_buf` so CPU updates never
/// overwrite a table slice still being read by in-flight `CONVERT_INSTANCES` dispatches.
const TABLE_RING: usize = 8;
/// Number of ring-buffered hardware TLAS buffers so in-flight reflection/GI
/// traces never race with subsequent TLAS rebuilds under `VICTORY_LATE_WAIT=3`
/// (four before; eight with BLASes held for [`BLAS_HOLD_BUILDS`]).
const TLAS_RING: usize = 8;

/// TLAS builds a BLAS let go of is held for before it is retired (the list
/// of the build that lets it go keeps it until that build has run). A trace
/// names the slot `CURRENT_TLAS_VA` had when its list was translated, and on
/// the card it may run before that slot's build (then it reads what the slot
/// held a ring before) or after later builds: either way the TLAS it reads
/// was built at most two rings of builds before, and every BLAS that names
/// is still alive.
const BLAS_HOLD_BUILDS: u64 = 2 * TLAS_RING as u64;

/// The most instances a title TLAS is mirrored with (`mirror_tlas_from_header`).
const MOST_INSTANCES: u32 = 8_192;

/// Whether the scene TLAS is one buffer rebuilt in place, behind all work
/// ahead of each build, and BLASes let go of wait for the next build (off
/// unless `VICTORY_TLAS_IN_PLACE=1`; else a ring of [`TLAS_RING`], BLASes held
/// for [`BLAS_HOLD_BUILDS`]).
///
/// In place broke ray-traced shadows (runs tlas-table and the A/B runs of
/// 2026-11-29): the barrier ahead of a build orders the work of its own list
/// only, and a trace in another list read the TLAS while it was rebuilt.
///
/// A trace binds the TLAS `CURRENT_TLAS_VA` names when its list is
/// translated, and lists are translated on several threads in an order of
/// their own, not the card's. With the ring a trace could name a slot that a
/// build behind it on the card had not made yet (the TLAS of four builds
/// before, over BLASes let go of since), or one whose BLASes were retired
/// while it still ran: shader page faults, and the device hung in one run of
/// five (runs of 2026-11-28/29; the two captured stopped at a BLAS compaction
/// copy and at an indirect dispatch of a shader tracing rays). In place, a
/// trace reads what the last build ahead of it on the card made, as on the
/// console, and every BLAS that TLAS names is alive until the next build has
/// run.
fn tlas_in_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TLAS_IN_PLACE").is_some_and(|v| v == "1"))
}

/// Hard upper bound on cached BLAS count so the 16384-slot open-addressed lookup
/// table stays at `<= 62.5%` load factor and holds full scene working sets
/// without prematurely evicting active reflection geometry.
const MAX_CACHED_BLAS: usize = 10240;

/// Per-frame byte ceiling for newly allocated uncompacted BLASes so world
/// stream-in never spikes VRAM/RAM or stalls a single frame.
const MAX_BLAS_BUILD_BYTES_PER_FRAME: u64 = 16 << 20;

/// Maximum GPU BLAS compactions recorded per frame.
const MAX_COMPACTIONS_PER_FRAME: usize = 16;

/// Leaf-node extraction ceilings (4 triangles per RDNA2 leaf node).
/// Packed static BLASes carry exact unpacked byte length from the RDNA2 header;
/// dynamic/unverified candidates only know buffer remaining bytes, so cap them
/// more tightly before GPU compaction shrinks them to exact size.
const MAX_LEAVES_PACKED: u32 = 16_384;
const MAX_LEAVES_DYNAMIC: u32 = 4_096;

/// Ring size for async `POSTBUILD_INFO_COMPACTED_SIZE` GPU readbacks (2 KiB).
const POSTBUILD_SLOTS: usize = 256;
const POSTBUILD_BYTES: u64 = (POSTBUILD_SLOTS * 8) as u64;

/// Minimum frames elapsed after a BLAS build before reading its async
/// compacted-size readback slot (zero CPU wait / zero GPU stall).
const COMPACT_READY_FRAMES: u64 = 4;

/// Hard cap on total cached hardware BLAS GPU bytes (`VICTORY_DXR_BLAS_BUDGET_MB`;
/// defaults to 256 MiB on `<= 32 GiB` RAM hosts, 512 MiB otherwise; min 16 MiB).
fn configured_blas_budget_bytes() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let default_mb: u64 = if crate::residency::limited_host_ram() { 256 } else { 512 };
        let mb = std::env::var("VICTORY_DXR_BLAS_BUDGET_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(default_mb)
            .max(16);
        mb << 20
    })
}

/// Maximum new hardware BLAS builds per frame (`VICTORY_DXR_BLAS_PER_FRAME`;
/// defaults to 8, clamped to `1..=64`).
fn max_blas_per_frame() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_DXR_BLAS_PER_FRAME")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, 64)
    })
}

fn compile_cs(source: &str, name: &windows::core::PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut code = None;
    let mut errors = None;
    // SAFETY: static HLSL source string and entry-point literals.
    let hr = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            *name,
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = hr {
        if let Some(err) = errors {
            // SAFETY: valid D3D error blob.
            let msg = unsafe {
                let ptr = err.GetBufferPointer().cast::<u8>();
                let len = err.GetBufferSize();
                String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).into_owned()
            };
            tracing::warn!(shader = ?name, error = %msg, "DXR mirror compute shader compile failed");
        }
        return Err(e);
    }
    code.ok_or_else(windows::core::Error::empty)
}

fn make_compute_pass(
    device: &ID3D12Device,
    source: &str,
    name: windows::core::PCSTR,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let blob = compile_cs(source, &name)?;
    // SAFETY: valid compiled DXBC blob containing an embedded root signature.
    unsafe {
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok((root, pso))
    }
}

fn make_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let hp = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let rd = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256).next_multiple_of(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut out = None;
    // SAFETY: valid D3D12 buffer creation parameters.
    unsafe {
        device.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, None, &mut out)?;
    }
    out.ok_or_else(windows::core::Error::empty)
}

/// Whether BLAS buffers (built and compacted) are placed in blocks of the
/// card's memory (`crate::pool::acceleration_buffer`, with
/// `VICTORY_CARD_POOL=1`; `VICTORY_BLAS_POOL=0`: a committed buffer each).
///
/// A committed buffer each was some 16 a frame, made under the mirror's
/// lock: the translating threads stood 6% of their time in its making and
/// 5% more behind the lock (run trim-idle 2026-11-29).
fn blas_pool_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BLAS_POOL").is_none_or(|v| v != "0"))
}

/// A buffer of `size` bytes for a BLAS: placed ([`blas_pool_on`]) or
/// committed.
fn blas_buffer(device: &ID3D12Device, size: u64) -> windows::core::Result<ID3D12Resource> {
    if blas_pool_on()
        && let Some(host) = host()
        && let Some(placed) = crate::pool::acceleration_buffer(host, size.max(256).next_multiple_of(256))
    {
        return Ok(placed);
    }
    make_buffer(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        size,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    )
}

fn uav_barrier(resource: Option<&ID3D12Resource>) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: caller owns `resource` (when Some) for the barrier call duration.
                pResource: unsafe {
                    match resource {
                        Some(r) => std::mem::transmute_copy(r),
                        None => std::mem::ManuallyDrop::new(None),
                    }
                },
            }),
        },
    }
}

/// One cached hardware DXR BLAS built from an RDNA2 bottom-level structure.
pub(crate) struct BlasEntry {
    /// Kept alive so `blas_va` remains valid on the GPU until retired.
    pub(crate) blas: ID3D12Resource,
    pub(crate) blas_va: u64,
    pub(crate) header_hash: u64,
    pub(crate) max_triangles: u32,
    pub(crate) size_bytes: u64,
    pub(crate) last_used_frame: u64,
    pub(crate) compacted: bool,
    /// Its last change (built, rebuilt, compacted) is not published yet
    /// ([`publish_on`]).
    waiting: Option<Waiting>,
}

/// A change of a BLAS entry whose list has not been submitted yet: until it
/// is, TLAS builds of other recordings show what the entry showed before.
struct Waiting {
    /// Published by the list's submission (`PUBLISHED`).
    ticket: u64,
    /// The recording that made the change (`HostList::epoch`): its own TLAS
    /// builds come after the change in its list, and show it.
    epoch: u64,
    /// What the entry showed before (the buffer kept alive, its address);
    /// `None`: nothing, it is new.
    shown: Option<(ID3D12Resource, u64)>,
}

/// Tickets of BLAS changes whose lists were submitted (`Waiting`), taken by
/// the mirror at its next TLAS build.
static PUBLISHED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Whether a new, rebuilt or compacted BLAS shows in other recordings' TLAS
/// builds only once the list that made it is submitted (`VICTORY_BLAS_PUBLISH=0`:
/// at once, as before).
///
/// Lists are translated on several threads in an order of their own, not the
/// card's: a TLAS built in a list submitted ahead of the one that built or
/// compacted a BLAS named a BLAS the card had not filled yet, and the rays
/// that walked it could run until the driver gave up (the device hung about
/// one run in five, 22 of 96 runs of 2026-11-29; the hangs captured stopped
/// at a compaction copy and at a dispatch tracing rays). A list translated
/// after another's submission is submitted after it.
fn publish_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BLAS_PUBLISH").is_none_or(|v| v != "0"))
}

/// Pending async `POSTBUILD_INFO_COMPACTED_SIZE` readback for a newly built BLAS.
struct PendingCompact {
    key: u32,
    orig_va: u64,
    orig_size: u64,
    submitted_frame: u64,
    min_finished_sub: u64,
}

/// GPU-side DXR BLAS cache + TLAS mirror coordinator.
pub(crate) struct Mirror {
    device: ID3D12Device,
    device5: ID3D12Device5,
    is_global: bool,
    extract_root: ID3D12RootSignature,
    extract_pso: ID3D12PipelineState,
    convert_root: ID3D12RootSignature,
    convert_pso: ID3D12PipelineState,
    /// Cached hardware BLASes keyed by `title_blas_addr >> 8` (256-byte units).
    blas_cache: HashMap<u32, BlasEntry>,
    /// Total GPU bytes currently owned by `blas_cache` entries.
    blas_bytes_total: u64,
    /// Hard memory budget for `blas_bytes_total`.
    blas_budget_bytes: u64,
    /// Current frame number (from `tick` / tests) for LRU tracking and compaction.
    current_frame: u64,
    /// True when host VRAM or system RAM is under pressure.
    vram_pressured: bool,
    /// Mapped upload ring buffer holding `TABLE_RING` open-addressed BLAS lookup tables.
    table_buf: ID3D12Resource,
    table_ptr: usize,
    table_va: u64,
    table_slot: usize,
    table_dirty: bool,
    /// The recording the table in use was made for, while entries wait
    /// ([`Waiting`]; 0: for all).
    table_epoch: u64,
    /// Entries with a change waiting, and the next ticket.
    unpublished: usize,
    next_ticket: u64,
    /// The table built in ordinary memory, then copied whole into the upload
    /// slot ([`Mirror::sync_table`]).
    table_cpu: Vec<u32>,
    /// GPU UAV + mapped readback ring for async BLAS compacted-size queries.
    postbuild_gpu: ID3D12Resource,
    postbuild_gpu_va: u64,
    postbuild_rb: ID3D12Resource,
    postbuild_rb_ptr: usize,
    postbuild_slots: Vec<Option<PendingCompact>>,
    pending_compact_count: usize,
    /// Growable pooled vertex buffer for GPU triangle extraction.
    extract_vb: Option<(ID3D12Resource, u64)>,
    /// Growable pooled scratch buffer for BLAS/TLAS builds.
    scratch: Option<(ID3D12Resource, u64)>,
    /// Growable pooled UAV buffer for converted 64-byte DXR instance descs.
    instance_descs: Option<(ID3D12Resource, u64)>,
    /// Ring-buffered hardware TLAS outputs so in-flight reads stay valid
    /// (with [`tlas_in_place`]: slot 0 alone, rebuilt in place).
    tlas: [Option<(ID3D12Resource, u64)>; TLAS_RING],
    tlas_flip: usize,
    /// BLASes let go of (replaced, compacted, evicted) since the last TLAS
    /// build: the TLAS traces read until the next build names them.
    retired_blas: std::collections::VecDeque<(u64, ID3D12Resource)>,
    /// Bytes for a TLAS of [`MOST_INSTANCES`] instances (0: not asked yet).
    tlas_most: u64,
    /// Valid zero-instance hardware TLAS used before the first scene TLAS arrives.
    empty_tlas: Option<(ID3D12Resource, u64)>,
    /// Telemetry counters.
    blas_built: u64,
    blas_evicted: u64,
    blas_compacted: u64,
    blas_compacted_saved: u64,
    blas_skipped_budget: u64,
    tlas_built: u64,
    /// TLAS builds since the start, never reset (`tlas_built` is, at each
    /// report): the clock BLASes let go of wait by ([`BLAS_HOLD_BUILDS`]).
    builds_ever: u64,
    tlas_instances_total: u64,
    last_report: Option<(std::time::Instant, u64)>,
}

// SAFETY: D3D12 interfaces are free-threaded; access is serialized by `MIRROR`.
unsafe impl Send for Mirror {}

enum MirrorState {
    Uninit,
    Ready(Mirror),
    Failed,
}

impl MirrorState {
    fn get_or_init(&mut self, device: &ID3D12Device) -> Option<&mut Mirror> {
        match self {
            MirrorState::Ready(m) => Some(m),
            MirrorState::Failed => None,
            MirrorState::Uninit => match Mirror::new(device) {
                Ok(mut m) => {
                    m.is_global = true;
                    tracing::info!(
                        tier = super::tier().0,
                        budget_mb = m.blas_budget_bytes >> 20,
                        max_per_frame = max_blas_per_frame(),
                        "DXR hardware mirror initialized (VICTORY_DXR_MIRROR)"
                    );
                    *self = MirrorState::Ready(m);
                    match self {
                        MirrorState::Ready(m) => Some(m),
                        _ => unreachable!(),
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "DXR hardware mirror init failed; disabling mirror for this run"
                    );
                    *self = MirrorState::Failed;
                    None
                }
            },
        }
    }

    fn as_mut(&mut self) -> Option<&mut Mirror> {
        match self {
            MirrorState::Ready(m) => Some(m),
            _ => None,
        }
    }
}

static MIRROR: Mutex<MirrorState> = Mutex::new(MirrorState::Uninit);

/// Whether the BLAS lookup table is built in ordinary memory and copied whole
/// into its upload slot (`VICTORY_MIRROR_TABLE_IN_MEMORY=0`: built in the
/// slot, as before).
fn table_in_memory() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_TABLE_IN_MEMORY").is_none_or(|v| v != "0"))
}

/// Where [`MIRROR`] is taken, for [`LOCK_STATS`].
mod lock_site {
    pub(super) const EMPTY_TLAS: usize = 0;
    pub(super) const EVICT: usize = 1;
    pub(super) const TICK: usize = 2;
    pub(super) const BLAS_BUILD: usize = 3;
    pub(super) const TLAS_BUILD: usize = 4;
    pub(super) const FRAME_UPKEEP: usize = 5;
    pub(super) const NAMES: [&str; 6] =
        ["the empty TLAS", "a BLAS evicted", "the frame's tick", "a BLAS build", "the TLAS build", "the frame's touches and compaction"];
}

/// Since the last report, per [`lock_site`]: times [`MIRROR`] was taken,
/// nanoseconds waited for it, nanoseconds held.
static LOCK_STATS: [[AtomicU64; 3]; 6] = [const { [const { AtomicU64::new(0) }; 3] }; 6];

/// [`MIRROR`], taken at `site` and timed: how long it was waited for, and
/// (when let go) how long it was held.
struct Held {
    guard: std::sync::MutexGuard<'static, MirrorState>,
    site: usize,
    since: std::time::Instant,
}

fn lock_mirror(site: usize) -> Held {
    let asked = std::time::Instant::now();
    let guard = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    let since = std::time::Instant::now();
    LOCK_STATS[site][0].fetch_add(1, Ordering::Relaxed);
    LOCK_STATS[site][1].fetch_add((since - asked).as_nanos() as u64, Ordering::Relaxed);
    Held { guard, site, since }
}

impl std::ops::Deref for Held {
    type Target = MirrorState;
    fn deref(&self) -> &MirrorState {
        &self.guard
    }
}

impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut MirrorState {
        &mut self.guard
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        LOCK_STATS[self.site][2].fetch_add(self.since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

impl Mirror {
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self, String> {
        let device5: ID3D12Device5 = device
            .cast()
            .map_err(|e| format!("ID3D12Device5 cast failed: {e}"))?;
        let (extract_root, extract_pso) = make_compute_pass(device, EXTRACT_TRIANGLES_HLSL, s!("dxr_extract_rdna2"))
            .map_err(|e| format!("extract compute pass failed: {e}"))?;
        let (convert_root, convert_pso) = make_compute_pass(device, CONVERT_INSTANCES_HLSL, s!("dxr_convert_instances"))
            .map_err(|e| format!("convert compute pass failed: {e}"))?;
        let table_ring_bytes = TABLE_BYTES * (TABLE_RING as u64);
        let table_buf = make_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            table_ring_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .map_err(|e| format!("BLAS lookup table buffer failed: {e}"))?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: persistently mapped upload ring buffer for the table's lifetime.
        let table_va = unsafe {
            table_buf
                .Map(0, None, Some(&mut ptr))
                .map_err(|e| format!("BLAS lookup table Map failed: {e}"))?;
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, table_ring_bytes as usize);
            table_buf.GetGPUVirtualAddress()
        };
        let postbuild_gpu = make_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            POSTBUILD_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .map_err(|e| format!("postbuild GPU buffer failed: {e}"))?;
        // SAFETY: live resource.
        let postbuild_gpu_va = unsafe { postbuild_gpu.GetGPUVirtualAddress() };
        let postbuild_rb = make_buffer(
            device,
            D3D12_HEAP_TYPE_READBACK,
            POSTBUILD_BYTES,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .map_err(|e| format!("postbuild readback buffer failed: {e}"))?;
        let mut rb_ptr = std::ptr::null_mut();
        // SAFETY: persistently mapped readback buffer for async compacted-size reads.
        unsafe {
            postbuild_rb
                .Map(0, None, Some(&mut rb_ptr))
                .map_err(|e| format!("postbuild readback Map failed: {e}"))?;
        }
        Ok(Self {
            device: device.clone(),
            device5,
            is_global: false,
            extract_root,
            extract_pso,
            convert_root,
            convert_pso,
            blas_cache: HashMap::new(),
            blas_bytes_total: 0,
            blas_budget_bytes: configured_blas_budget_bytes(),
            current_frame: 0,
            vram_pressured: false,
            table_buf,
            table_ptr: ptr as usize,
            table_va,
            table_slot: 0,
            table_dirty: false,
            table_epoch: 0,
            unpublished: 0,
            next_ticket: 1,
            table_cpu: Vec::new(),
            postbuild_gpu,
            postbuild_gpu_va,
            postbuild_rb,
            postbuild_rb_ptr: rb_ptr as usize,
            postbuild_slots: (0..POSTBUILD_SLOTS).map(|_| None).collect(),
            pending_compact_count: 0,
            extract_vb: None,
            scratch: None,
            instance_descs: None,
            tlas: std::array::from_fn(|_| None),
            tlas_flip: 0,
            retired_blas: std::collections::VecDeque::new(),
            tlas_most: 0,
            empty_tlas: None,
            blas_built: 0,
            blas_evicted: 0,
            blas_compacted: 0,
            blas_compacted_saved: 0,
            blas_skipped_budget: 0,
            tlas_built: 0,
            builds_ever: 0,
            tlas_instances_total: 0,
            last_report: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn set_blas_budget_bytes(&mut self, bytes: u64) {
        self.blas_budget_bytes = bytes;
    }

    fn note_global_cached(&self, key: u32, present: bool) {
        if !self.is_global {
            return;
        }
        let mut guard = CACHED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        let set = guard.get_or_insert_with(HashSet::new);
        if present {
            set.insert(key);
        } else {
            set.remove(&key);
        }
    }

    /// A BLAS no entry names any more. With [`tlas_in_place`] it waits for the
    /// next TLAS build, whose list keeps it until that build has run: the TLAS
    /// traces read until then (in place, whichever list recorded them) may
    /// name it. Retired at once before, while traces translated before or
    /// after the TLAS that named it still ran.
    ///
    /// With the ring it waits for [`BLAS_HOLD_BUILDS`] builds.
    fn retire_blas(&mut self, blas: ID3D12Resource) {
        self.retired_blas.push_back((self.builds_ever, blas));
    }

    /// A change of an entry recorded into `list`: what waits for its
    /// submission ([`Waiting`]), `shown` (what the entry showed before) kept
    /// until then. Without [`publish_on`], `shown` goes at once.
    fn stage(&mut self, list: &HostList, shown: Option<(ID3D12Resource, u64)>) -> Option<Waiting> {
        if !publish_on() {
            if let Some((blas, _)) = shown {
                self.retire_blas(blas);
            }
            return None;
        }
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        list.defer_host(move || PUBLISHED.lock().unwrap_or_else(|e| e.into_inner()).push(ticket));
        self.unpublished += 1;
        self.table_dirty = true;
        Some(Waiting { ticket, epoch: list.epoch(), shown })
    }

    /// The changes whose lists were submitted are shown from now on, and what
    /// they replaced is let go.
    fn apply_published(&mut self) {
        let tickets: std::collections::HashSet<u64> =
            std::mem::take(&mut *PUBLISHED.lock().unwrap_or_else(|e| e.into_inner())).into_iter().collect();
        if tickets.is_empty() || self.unpublished == 0 {
            return;
        }
        let mut done = Vec::new();
        for entry in self.blas_cache.values_mut() {
            if entry.waiting.as_ref().is_some_and(|w| tickets.contains(&w.ticket))
                && let Some(w) = entry.waiting.take()
            {
                done.extend(w.shown.map(|(blas, _)| blas));
                self.unpublished = self.unpublished.saturating_sub(1);
            }
        }
        for blas in done {
            self.retire_blas(blas);
        }
        self.table_dirty = true;
    }

    /// Removes `key` from the BLAS cache, updates `blas_bytes_total`, and
    /// safely retires its GPU resource so in-flight TLASes never page-fault.
    fn remove_entry(&mut self, key: u32) -> bool {
        let Some(old) = self.blas_cache.remove(&key) else {
            return false;
        };
        self.blas_bytes_total = self.blas_bytes_total.saturating_sub(old.size_bytes);
        self.retire_blas(old.blas);
        if let Some(w) = old.waiting {
            self.unpublished = self.unpublished.saturating_sub(1);
            if let Some((blas, _)) = w.shown {
                self.retire_blas(blas);
            }
        }
        self.note_global_cached(key, false);
        self.table_dirty = true;
        self.blas_evicted += 1;
        true
    }

    /// Effective BLAS memory ceiling: halves the configured budget (down to a
    /// 64 MiB floor) while VRAM is genuinely pressured, never starving at 0 MB.
    fn effective_blas_budget(&self) -> u64 {
        if self.vram_pressured {
            (self.blas_budget_bytes / 2)
                .max(64 << 20)
                .min(self.blas_budget_bytes)
        } else {
            self.blas_budget_bytes
        }
    }

    /// Evicts least-recently-used BLAS entries until `incoming_bytes` fits
    /// within `effective_blas_budget()` and `blas_cache.len() < MAX_CACHED_BLAS`.
    /// Never evicts `protected_key` or BLASes actively referenced on the
    /// current frame (returns `false` instead of thrashing live-frame BLASes).
    fn evict_for_budget(&mut self, incoming_bytes: u64, protected_key: Option<u32>) -> bool {
        let budget = self.effective_blas_budget();
        let existing_bytes = protected_key
            .and_then(|k| self.blas_cache.get(&k))
            .map_or(0, |e| e.size_bytes);
        let replacing = protected_key.is_some_and(|k| self.blas_cache.contains_key(&k));
        if incoming_bytes > budget {
            return false;
        }
        loop {
            let projected_bytes = self
                .blas_bytes_total
                .saturating_sub(existing_bytes)
                .saturating_add(incoming_bytes);
            let projected_len = self.blas_cache.len() + usize::from(!replacing);
            if projected_bytes <= budget && projected_len <= MAX_CACHED_BLAS {
                return true;
            }
            // Pick oldest `last_used_frame` (tie-break by largest `size_bytes`),
            // never evicting `protected_key` or entries touched on the live frame.
            let victim = self
                .blas_cache
                .iter()
                .filter(|&(&k, e)| {
                    Some(k) != protected_key
                        && (self.current_frame == 0 || e.last_used_frame < self.current_frame)
                })
                .min_by(|(_, a), (_, b)| {
                    a.last_used_frame
                        .cmp(&b.last_used_frame)
                        .then_with(|| b.size_bytes.cmp(&a.size_bytes))
                })
                .map(|(&k, _)| k);
            let Some(victim_key) = victim else {
                return false;
            };
            self.remove_entry(victim_key);
        }
    }

    /// Proactively trims cold BLASes (unused for `>= 30` frames) when VRAM or
    /// system RAM is under pressure so the DXR cache never spills host memory.
    fn trim_under_pressure(&mut self) {
        let target = (self.blas_budget_bytes / 2).max(64 << 20);
        if self.blas_bytes_total <= target {
            return;
        }
        let cold_cutoff = self.current_frame.saturating_sub(30);
        while self.blas_bytes_total > target {
            let victim = self
                .blas_cache
                .iter()
                .filter(|(_, e)| e.last_used_frame <= cold_cutoff)
                .min_by(|(_, a), (_, b)| {
                    a.last_used_frame
                        .cmp(&b.last_used_frame)
                        .then_with(|| b.size_bytes.cmp(&a.size_bytes))
                })
                .map(|(&k, _)| k);
            let Some(victim_key) = victim else {
                break;
            };
            self.remove_entry(victim_key);
        }
    }

    fn alloc_postbuild_slot(&self) -> Option<usize> {
        self.postbuild_slots.iter().position(|s| s.is_none())
    }

    /// Completes any ready async `POSTBUILD_INFO_COMPACTED_SIZE` readbacks and
    /// records GPU `CopyRaytracingAccelerationStructure(..., MODE_COMPACT)`
    /// calls to shrink oversized BLAS buffers (or evict empty 0-byte BLASes).
    /// Returns the number of compaction copies recorded onto `list`.
    pub(crate) fn compact_ready(&mut self, list: &HostList, force_ready: bool) -> usize {
        if self.pending_compact_count == 0 {
            return 0;
        }
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return 0;
        };
        let (_, finished_sub) = crate::host::submissions();
        // (A build whose list was submitted is shown before it is compacted.)
        self.apply_published();
        let mut compacted_now = 0usize;
        for slot_idx in 0..self.postbuild_slots.len() {
            if compacted_now >= MAX_COMPACTIONS_PER_FRAME {
                break;
            }
            let ready = match self.postbuild_slots[slot_idx] {
                Some(ref p) => {
                    force_ready
                        || (self.current_frame >= p.submitted_frame.saturating_add(COMPACT_READY_FRAMES)
                            && finished_sub >= p.min_finished_sub)
                }
                None => false,
            };
            if !ready {
                continue;
            }
            let p = self.postbuild_slots[slot_idx].take().unwrap();
            self.pending_compact_count = self.pending_compact_count.saturating_sub(1);
            // SAFETY: persistently mapped `POSTBUILD_BYTES` readback buffer; GPU copy
            // completed before `finished_sub >= p.min_finished_sub` (or `force_ready`).
            let compacted_size = unsafe {
                let ptr = (self.postbuild_rb_ptr as *const u64).add(slot_idx);
                std::ptr::read_volatile(ptr)
            };
            let matches_entry = self
                .blas_cache
                .get(&p.key)
                .is_some_and(|e| e.blas_va == p.orig_va && !e.compacted);
            if !matches_entry {
                continue;
            }
            if compacted_size == 0 {
                // Empty/invalid BLAS — evict to reclaim 100% of its buffer.
                self.remove_entry(p.key);
                continue;
            }
            let dst_bytes = compacted_size.max(256).next_multiple_of(256);
            // Compact whenever it saves at least 4 KiB or >= 12.5%.
            let worth_it = dst_bytes < p.orig_size
                && (p.orig_size.saturating_sub(dst_bytes) >= 4096 || dst_bytes.saturating_mul(8) <= p.orig_size.saturating_mul(7));
            if !worth_it {
                if let Some(entry) = self.blas_cache.get_mut(&p.key) {
                    entry.compacted = true;
                }
                continue;
            }
            let Ok(compact_buf) = blas_buffer(&self.device, dst_bytes) else {
                continue;
            };
            // SAFETY: live resource.
            let compact_va = unsafe { compact_buf.GetGPUVirtualAddress() };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| "dxr_compact [dxr blas_compact]".to_owned());
            // SAFETY: open list4; source and destination are in RAYTRACING_ACCELERATION_STRUCTURE.
            unsafe {
                list4.CopyRaytracingAccelerationStructure(
                    compact_va,
                    p.orig_va,
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
                );
                list.list.ResourceBarrier(&[uav_barrier(Some(&compact_buf))]);
            }
            if let Some(entry) = self.blas_cache.get_mut(&p.key) {
                list.keep(&entry.blas);
                list.keep(&compact_buf);
                let old_blas = std::mem::replace(&mut entry.blas, compact_buf);
                let old_va = std::mem::replace(&mut entry.blas_va, compact_va);
                let old_size = entry.size_bytes;
                entry.size_bytes = dst_bytes;
                entry.compacted = true;
                let before = entry.waiting.take();
                let saved = old_size.saturating_sub(dst_bytes);
                self.blas_bytes_total = self.blas_bytes_total.saturating_sub(saved);
                self.blas_compacted += 1;
                self.blas_compacted_saved += saved;
                self.table_dirty = true;
                // The uncompacted one stays shown until this list is
                // submitted (if its own build is not published yet either,
                // what was shown before it stays, and it goes now).
                let shown = match before {
                    Some(w) => {
                        self.unpublished = self.unpublished.saturating_sub(1);
                        self.retire_blas(old_blas);
                        w.shown
                    }
                    None => Some((old_blas, old_va)),
                };
                let waiting = self.stage(list, shown);
                if let Some(entry) = self.blas_cache.get_mut(&p.key) {
                    entry.waiting = waiting;
                }
                compacted_now += 1;
            }
        }
        compacted_now
    }

    fn ensure_scratch(&mut self, bytes: u64) -> windows::core::Result<(ID3D12Resource, u64)> {
        let need = bytes.max(64 << 10).next_power_of_two();
        if let Some((ref buf, cap)) = self.scratch
            && cap >= need
        {
            // SAFETY: live resource.
            return Ok((buf.clone(), unsafe { buf.GetGPUVirtualAddress() }));
        }
        let buf = make_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            need,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        // SAFETY: live resource.
        let va = unsafe { buf.GetGPUVirtualAddress() };
        if let Some((old, _)) = self.scratch.replace((buf.clone(), need)) {
            crate::host::retire_resource(old);
        }
        Ok((buf, va))
    }

    fn ensure_extract_vb(&mut self, bytes: u64) -> windows::core::Result<(ID3D12Resource, u64)> {
        let need = bytes.max(64 << 10).next_power_of_two();
        if let Some((ref buf, cap)) = self.extract_vb
            && cap >= need
        {
            // SAFETY: live resource.
            return Ok((buf.clone(), unsafe { buf.GetGPUVirtualAddress() }));
        }
        let buf = make_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            need,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        // SAFETY: live resource.
        let va = unsafe { buf.GetGPUVirtualAddress() };
        if let Some((old, _)) = self.extract_vb.replace((buf.clone(), need)) {
            crate::host::retire_resource(old);
        }
        Ok((buf, va))
    }

    fn ensure_instance_descs(&mut self, bytes: u64) -> windows::core::Result<(ID3D12Resource, u64)> {
        let need = bytes.max(4096).next_power_of_two();
        if let Some((ref buf, cap)) = self.instance_descs
            && cap >= need
        {
            // SAFETY: live resource.
            return Ok((buf.clone(), unsafe { buf.GetGPUVirtualAddress() }));
        }
        let buf = make_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            need,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        // SAFETY: live resource.
        let va = unsafe { buf.GetGPUVirtualAddress() };
        if let Some((old, _)) = self.instance_descs.replace((buf.clone(), need)) {
            crate::host::retire_resource(old);
        }
        Ok((buf, va))
    }

    fn sync_table(&mut self, epoch: u64) -> u64 {
        // While changes wait, the table differs by recording (its own changes
        // show in it).
        let for_epoch = if self.unpublished > 0 { epoch } else { 0 };
        if self.table_epoch != for_epoch {
            self.table_dirty = true;
        }
        if self.table_dirty {
            self.table_epoch = for_epoch;
            self.table_slot = (self.table_slot + 1) % TABLE_RING;
            let slice_off = self.table_slot * (TABLE_BYTES as usize);
            // Built in ordinary memory and copied whole: the upload slot is
            // write-combined, and the probes below read what they wrote, a
            // read of the bus each (about 8,500 BLASes: some 6 ms of every
            // TLAS build, under the mirror's lock, run mirror-lock 2026-11-29).
            // (`VICTORY_MIRROR_TABLE_IN_MEMORY=0`: in the upload slot itself,
            // as before.)
            let in_memory = table_in_memory();
            let mut cpu = std::mem::take(&mut self.table_cpu);
            cpu.clear();
            cpu.resize(if in_memory { TABLE_SLOTS * 4 } else { 0 }, 0);
            // SAFETY: persistently mapped `TABLE_BYTES * TABLE_RING` upload
            // buffer under mutex; the slot holds `TABLE_SLOTS * 4` words.
            let direct = unsafe { std::slice::from_raw_parts_mut((self.table_ptr + slice_off) as *mut u32, TABLE_SLOTS * 4) };
            if !in_memory {
                direct.fill(0);
            }
            let table: &mut [u32] = if in_memory { &mut cpu } else { direct };
            for (&key, entry) in &self.blas_cache {
                if key == 0 {
                    continue;
                }
                let blas_va = match &entry.waiting {
                    None => entry.blas_va,
                    Some(w) if w.epoch == epoch => entry.blas_va,
                    Some(w) => match w.shown {
                        Some((_, va)) => va,
                        None => continue,
                    },
                };
                let start = (key.wrapping_mul(2_654_435_761)) & TABLE_MASK;
                for probe in 0..32u32 {
                    let slot = ((start + probe) & TABLE_MASK) as usize;
                    let base = slot * 4;
                    if table[base] == 0 {
                        table[base] = key;
                        table[base + 1] = 0;
                        table[base + 2] = blas_va as u32;
                        table[base + 3] = (blas_va >> 32) as u32;
                        break;
                    }
                }
            }
            if in_memory {
                // SAFETY: as above.
                unsafe {
                    std::ptr::copy_nonoverlapping(cpu.as_ptr(), (self.table_ptr + slice_off) as *mut u32, TABLE_SLOTS * 4);
                }
            }
            self.table_cpu = cpu;
            self.table_dirty = false;
        }
        self.table_va + (self.table_slot as u64) * TABLE_BYTES
    }

    /// Builds a valid empty hardware TLAS once so shaders can always bind a
    /// non-null `SLOT_TLAS` SRV before the scene's first TLAS arrives.
    pub(crate) fn ensure_empty_tlas(&mut self, list: &HostList) -> Option<u64> {
        if let Some((_, va)) = self.empty_tlas {
            return Some(va);
        }
        let list4: ID3D12GraphicsCommandList4 = list.list.cast().ok()?;
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid prebuild query.
        unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let tlas = make_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )
        .ok()?;
        let (scratch, scratch_va) = self.ensure_scratch(info.ScratchDataSizeInBytes).ok()?;
        // SAFETY: live resource.
        let va = unsafe { tlas.GetGPUVirtualAddress() };
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: va,
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_va,
        };
        // SAFETY: open command list4; resources live and kept on list.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(&desc, None);
            list.list.ResourceBarrier(&[uav_barrier(Some(&tlas))]);
        }
        list.keep(&tlas);
        list.keep(&scratch);
        self.empty_tlas = Some((tlas, va));
        Some(va)
    }

    /// Extracts triangles on the GPU from `leaf_count` 64-byte RDNA2 triangle
    /// nodes in `src_buffer` at `src_byte_offset` (or from a 64-byte RDNA2
    /// BLAS header when `from_header` is true) and builds (or updates) a
    /// cached hardware DXR BLAS keyed by `title_blas_addr >> 8`.
    #[cfg(test)]
    pub(crate) fn build_blas_from_gpu(
        &mut self,
        list: &HostList,
        title_blas_addr: u64,
        header_hash: u64,
        src_buffer: &ID3D12Resource,
        src_byte_offset: u32,
        leaf_count: u32,
        from_header: bool,
    ) -> windows::core::Result<u64> {
        self.build_blas_inner(
            list,
            title_blas_addr,
            header_hash,
            src_buffer,
            src_byte_offset,
            leaf_count,
            from_header,
            false,
        )
        .map(|(va, _)| va)
    }

    /// Internal BLAS builder returning `(blas_va, newly_allocated_bytes)`.
    #[allow(clippy::too_many_arguments)]
    fn build_blas_inner(
        &mut self,
        list: &HostList,
        title_blas_addr: u64,
        header_hash: u64,
        src_buffer: &ID3D12Resource,
        src_byte_offset: u32,
        leaf_count: u32,
        from_header: bool,
        force_rebuild: bool,
    ) -> windows::core::Result<(u64, u64)> {
        let key = (title_blas_addr >> 8) as u32;
        if let Some(existing) = self.blas_cache.get_mut(&key) {
            existing.last_used_frame = self.current_frame;
            let same_static = existing.header_hash != 0 && existing.header_hash == header_hash;
            let keep_dynamic = header_hash == 0 && !force_rebuild;
            if same_static || keep_dynamic {
                return Ok((existing.blas_va, 0));
            }
        }
        if leaf_count == 0 {
            return Err(windows::core::Error::empty());
        }
        let list4: ID3D12GraphicsCommandList4 = list.list.cast()?;
        let max_triangles = leaf_count.saturating_mul(4);
        let vertex_count = max_triangles.saturating_mul(3);
        let vb_bytes = u64::from(vertex_count) * 12;

        // Query prebuild size FIRST so we enforce the BLAS memory budget and
        // LRU eviction before recording any GPU work or allocating buffers.
        let prebuild_geom = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: vertex_count,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: 0,
                        StrideInBytes: 12,
                    },
                },
            },
        };
        let build_flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
            | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
        let prebuild_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: build_flags,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: &prebuild_geom,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid prebuild query.
        unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&prebuild_inputs, &mut info) };
        let alloc_bytes = info.ResultDataMaxSizeInBytes.max(256).next_multiple_of(256);

        if !self.evict_for_budget(alloc_bytes, Some(key)) {
            self.blas_skipped_budget += 1;
            return Err(windows::core::Error::empty());
        }

        let (vb, vb_va) = self.ensure_extract_vb(vb_bytes)?;
        let (scratch, scratch_va) = self.ensure_scratch(info.ScratchDataSizeInBytes)?;
        let blas = blas_buffer(&self.device, alloc_bytes)?;
        // SAFETY: live resource.
        let blas_va = unsafe { blas.GetGPUVirtualAddress() };

        // SAFETY: live buffer.
        let src_va = unsafe { src_buffer.GetGPUVirtualAddress() };
        let src_avail = unsafe { src_buffer.GetDesc().Width }
            .saturating_sub(u64::from(src_byte_offset))
            .min(u32::MAX as u64) as u32;
        let params = [src_byte_offset, leaf_count, max_triangles, u32::from(from_header), src_avail];

        // 1. Run GPU triangle extraction compute pass: RDNA2 64B nodes -> float3 VB.
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("dxr_blas [dxr extract_and_build] leaves={leaf_count}"));
        // SAFETY: open list; root sig, PSO, SRV and UAV are valid.
        unsafe {
            if from_header {
                list.list.ResourceBarrier(&[uav_barrier(None)]);
            }
            list.list.ResourceBarrier(&[transition(
                &vb,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.list.SetComputeRootSignature(&self.extract_root);
            list.list.SetPipelineState(&self.extract_pso);
            list.list.SetComputeRoot32BitConstants(0, 5, params.as_ptr().cast(), 0);
            list.list.SetComputeRootShaderResourceView(1, src_va);
            list.list.SetComputeRootUnorderedAccessView(2, vb_va);
            list.list.Dispatch(leaf_count.div_ceil(64), 1, 1);
            list.list.ResourceBarrier(&[transition(
                &vb,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }

        // 2. Build hardware DXR BLAS with ALLOW_COMPACTION and optional async compacted-size readback.
        let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: vertex_count,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: vb_va,
                        StrideInBytes: 12,
                    },
                },
            },
        };
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: build_flags,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: &geom },
        };
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: blas_va,
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_va,
        };
        let postbuild_slot = self.alloc_postbuild_slot();
        // SAFETY: open list4; VB is in NON_PIXEL_SHADER_RESOURCE, scratch and postbuild_gpu in UAV.
        unsafe {
            if let Some(slot_idx) = postbuild_slot {
                let slot_off = (slot_idx as u64) * 8;
                let pb = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                    DestBuffer: self.postbuild_gpu_va + slot_off,
                    InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                }];
                list4.BuildRaytracingAccelerationStructure(&build, Some(&pb));
                list.list.ResourceBarrier(&[
                    uav_barrier(Some(&blas)),
                    transition(
                        &self.postbuild_gpu,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    ),
                    transition(
                        &vb,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    ),
                ]);
                list.list
                    .CopyBufferRegion(&self.postbuild_rb, slot_off, &self.postbuild_gpu, slot_off, 8);
                list.list.ResourceBarrier(&[transition(
                    &self.postbuild_gpu,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            } else {
                list4.BuildRaytracingAccelerationStructure(&build, None);
                list.list.ResourceBarrier(&[
                    uav_barrier(Some(&blas)),
                    transition(
                        &vb,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    ),
                ]);
            }
        }
        list.keep(src_buffer);
        list.keep(&vb);
        list.keep(&scratch);
        list.keep(&blas);
        if let Some(slot_idx) = postbuild_slot {
            list.keep(&self.postbuild_gpu);
            list.keep(&self.postbuild_rb);
            let (started, _) = crate::host::submissions();
            let min_finished_sub = started.saturating_add(crate::queue::queued()).saturating_add(1);
            self.postbuild_slots[slot_idx] = Some(PendingCompact {
                key,
                orig_va: blas_va,
                orig_size: alloc_bytes,
                submitted_frame: self.current_frame,
                min_finished_sub,
            });
            self.pending_compact_count += 1;
        }

        // What the entry showed so far stays shown until this list is
        // submitted (a BLAS it never showed goes now).
        let shown = match self.blas_cache.remove(&key) {
            None => None,
            Some(old) => {
                self.blas_bytes_total = self.blas_bytes_total.saturating_sub(old.size_bytes);
                match old.waiting {
                    Some(w) => {
                        self.unpublished = self.unpublished.saturating_sub(1);
                        self.retire_blas(old.blas);
                        w.shown
                    }
                    None => Some((old.blas, old.blas_va)),
                }
            }
        };
        let waiting = self.stage(list, shown);
        self.blas_cache.insert(
            key,
            BlasEntry {
                blas,
                blas_va,
                header_hash,
                max_triangles,
                size_bytes: alloc_bytes,
                last_used_frame: self.current_frame,
                compacted: false,
                waiting,
            },
        );
        self.blas_bytes_total = self.blas_bytes_total.saturating_add(alloc_bytes);
        self.note_global_cached(key, true);
        self.table_dirty = true;
        self.blas_built += 1;
        Ok((blas_va, alloc_bytes))
    }

    /// Converts `instance_count` 128-byte RDNA2 TLAS instances in `src_buffer`
    /// at `src_byte_offset` (or reads count/offset from a 64-byte RDNA2 TLAS
    /// header when `from_header` is true) into 64-byte
    /// `D3D12_RAYTRACING_INSTANCE_DESC` structs on the GPU, builds the
    /// hardware TLAS, and publishes its GPUVA.
    pub(crate) fn build_tlas_from_gpu(
        &mut self,
        list: &HostList,
        src_buffer: &ID3D12Resource,
        src_byte_offset: u32,
        instance_count: u32,
        from_header: bool,
    ) -> windows::core::Result<u64> {
        if instance_count == 0 {
            return self.ensure_empty_tlas(list).ok_or_else(windows::core::Error::empty);
        }
        self.apply_published();
        let table_va = self.sync_table(list.epoch());
        let list4: ID3D12GraphicsCommandList4 = list.list.cast()?;
        let desc_bytes = u64::from(instance_count) * 64;
        let (descs, descs_va) = self.ensure_instance_descs(desc_bytes)?;
        // SAFETY: live source buffer.
        let src_va = unsafe { src_buffer.GetGPUVirtualAddress() };
        let src_avail = unsafe { src_buffer.GetDesc().Width }
            .saturating_sub(u64::from(src_byte_offset))
            .min(u32::MAX as u64) as u32;
        let params = [src_byte_offset, instance_count, TABLE_MASK, u32::from(from_header), src_avail];

        // 1. Convert 128B RDNA2 instances -> 64B DXR instance descs on the GPU.
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("dxr_tlas [dxr convert_and_build] instances={instance_count}"));
        // SAFETY: open list; root sig, PSO, SRVs, UAV are valid.
        unsafe {
            if from_header {
                list.list.ResourceBarrier(&[uav_barrier(None)]);
            }
            list.list.ResourceBarrier(&[transition(
                &descs,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.list.SetComputeRootSignature(&self.convert_root);
            list.list.SetPipelineState(&self.convert_pso);
            list.list.SetComputeRoot32BitConstants(0, 5, params.as_ptr().cast(), 0);
            list.list.SetComputeRootShaderResourceView(1, src_va);
            list.list.SetComputeRootShaderResourceView(2, table_va);
            list.list.SetComputeRootUnorderedAccessView(3, descs_va);
            list.list.Dispatch(instance_count.div_ceil(64), 1, 1);
            list.list.ResourceBarrier(&[transition(
                &descs,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }

        // 2. Build hardware DXR TLAS into the next ping-pong slot.
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: instance_count,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: descs_va },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid prebuild query.
        unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };

        let in_place = tlas_in_place();
        let slot = if in_place { 0 } else { self.tlas_flip };
        self.tlas_flip = (self.tlas_flip + 1) % TLAS_RING;
        let mut need = info.ResultDataMaxSizeInBytes.max(64 << 10).next_power_of_two();
        {
            // Big enough for the most instances a title TLAS is read with, so
            // that a slot's buffer stays (a new one would leave lists
            // translated before naming the old, retired at once).
            if self.tlas_most == 0 {
                let most = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                    NumDescs: MOST_INSTANCES,
                    ..inputs
                };
                let mut most_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                // SAFETY: valid prebuild query.
                unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&most, &mut most_info) };
                self.tlas_most = most_info.ResultDataMaxSizeInBytes.max(64 << 10).next_power_of_two();
            }
            need = need.max(self.tlas_most);
        }
        let (tlas, tlas_va) = match self.tlas[slot] {
            Some((ref buf, cap)) if cap >= need => {
                // SAFETY: live resource.
                (buf.clone(), unsafe { buf.GetGPUVirtualAddress() })
            }
            _ => {
                let buf = make_buffer(
                    &self.device,
                    D3D12_HEAP_TYPE_DEFAULT,
                    need,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                )?;
                // SAFETY: live resource.
                let va = unsafe { buf.GetGPUVirtualAddress() };
                if let Some((old, _)) = self.tlas[slot].replace((buf.clone(), need)) {
                    crate::host::retire_resource(old);
                }
                (buf, va)
            }
        };
        let (scratch, scratch_va) = self.ensure_scratch(info.ScratchDataSizeInBytes)?;
        if in_place {
            // Not over a TLAS that traces ahead of this build still read.
            crate::host::barrier_all(&list.list);
        }
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: tlas_va,
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_va,
        };
        // SAFETY: open list4; instance descs in NON_PIXEL_SHADER_RESOURCE, scratch in UAV.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(&build, None);
            list.list.ResourceBarrier(&[
                uav_barrier(Some(&tlas)),
                transition(
                    &descs,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            ]);
        }
        list.keep(src_buffer);
        list.keep(&self.table_buf);
        list.keep(&descs);
        list.keep(&scratch);
        list.keep(&tlas);
        // BLASes let go of since the last build: until this one has run, the
        // TLAS that traces ahead of it read may name them.
        let hold = if in_place { 0 } else { BLAS_HOLD_BUILDS };
        while self.retired_blas.front().is_some_and(|(at, _)| at + hold <= self.builds_ever) {
            if let Some((_, blas)) = self.retired_blas.pop_front() {
                list.keep(&blas);
                crate::host::retire_resource(blas);
            }
        }

        self.tlas_built += 1;
        self.builds_ever += 1;
        self.tlas_instances_total += u64::from(instance_count);
        CURRENT_TLAS_VA.store(tlas_va, Ordering::Release);
        Ok(tlas_va)
    }

    pub(crate) fn evict(&mut self, title_blas_addr: u64) {
        let key = (title_blas_addr >> 8) as u32;
        self.remove_entry(key);
    }

    fn touch_keys(&mut self, keys: impl IntoIterator<Item = u32>) {
        let frame = self.current_frame;
        for key in keys {
            if let Some(entry) = self.blas_cache.get_mut(&key) {
                entry.last_used_frame = frame;
            }
        }
    }

    fn report(&mut self, frame: u64) {
        let now = std::time::Instant::now();
        let (since, prev_frame) = *self.last_report.get_or_insert((now, frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = frame.saturating_sub(prev_frame).max(1) as f64;
        let tris: u64 = self.blas_cache.values().map(|e| u64::from(e.max_triangles)).sum();
        let live_compacted = self.blas_cache.values().filter(|e| e.compacted).count();
        let (rt_shaders, rt_sites, rt_loops) = victory_shader::emit::rayquery::analyzed_counts();
        let (lowered_shaders, lowered_loops) = victory_shader::emit::rayquery::lowered_counts();
        let pending_blas = PENDING_COUNT.load(Ordering::Relaxed);
        let locate_misses = LOCATE_MISSES.swap(0, Ordering::Relaxed);
        {
            let rows: Vec<String> = LOCK_STATS
                .iter()
                .enumerate()
                .map(|(i, st)| (i, st.each_ref().map(|a| a.swap(0, Ordering::Relaxed))))
                .filter(|(_, st)| st[0] > 0)
                .map(|(i, [n, wait, hold])| {
                    format!(
                        "{} {:.1} times, waited {:.2} ms, held {:.2} ms",
                        lock_site::NAMES[i],
                        n as f64 / frames,
                        wait as f64 / 1e6 / frames,
                        hold as f64 / 1e6 / frames
                    )
                })
                .collect();
            tracing::info!("the DXR mirror's lock per frame, by where it is taken: {}", rows.join("; "));
            // SAFETY: plain queries of live buffers.
            let held: u64 = self.retired_blas.iter().map(|(_, b)| unsafe { b.GetDesc() }.Width).sum();
            tracing::info!(
                "the DXR mirror holds {} BLASes let go of ({:.1} MB), the oldest let go at TLAS build {} (now {})",
                self.retired_blas.len(),
                held as f64 / (1024.0 * 1024.0),
                self.retired_blas.front().map_or(0, |(at, _)| *at),
                self.builds_ever
            );
        }
        tracing::info!(
            "DXR hardware mirror (VICTORY_DXR_MIRROR): {} cached BLASes ({:.1}/{:.0} MB, {} compacted, saved {:.1} MB, {} max tris), {:.1} BLAS builds/frame, {} pending, {} evicted, {} budget-skipped, {:.1} TLAS builds/frame ({:.0} instances/build), {} locate misses; analyzed {} trace shaders ({} sites, {} canonical loops), lowered {} shaders ({} RayQuery loops)",
            self.blas_cache.len(),
            self.blas_bytes_total as f64 / (1024.0 * 1024.0),
            self.blas_budget_bytes as f64 / (1024.0 * 1024.0),
            live_compacted,
            self.blas_compacted_saved as f64 / (1024.0 * 1024.0),
            tris,
            self.blas_built as f64 / frames,
            pending_blas,
            self.blas_evicted,
            self.blas_skipped_budget,
            self.tlas_built as f64 / frames,
            if self.tlas_built > 0 {
                self.tlas_instances_total as f64 / self.tlas_built as f64
            } else {
                0.0
            },
            locate_misses,
            rt_shaders,
            rt_sites,
            rt_loops,
            lowered_shaders,
            lowered_loops
        );
        self.blas_built = 0;
        self.blas_evicted = 0;
        self.blas_skipped_budget = 0;
        self.tlas_built = 0;
        self.tlas_instances_total = 0;
        self.last_report = Some((now, frame));
    }
}

/// Evicts a streamed-out static BLAS from the hardware DXR cache (called from
/// `memory.rs::Memory::gone`).
pub(crate) fn evict_blas(title_blas_addr: u64) {
    if !on() {
        return;
    }
    if let Some(set) = STATIC_PACKED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.remove(&title_blas_addr);
    }
    if let Some(set) = TLAS_REFERENCED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.remove(&title_blas_addr);
    }
    if let Some(m) = lock_mirror(lock_site::EVICT).as_mut() {
        m.evict(title_blas_addr);
    }
}

/// Periodic telemetry & memory-pressure tick from `memory.rs` once per frame.
/// Eagerly initializes the mirror on the first tick when `VICTORY_DXR_MIRROR=1`
/// or `VICTORY_DXR_TRACE=1`, updates `current_frame`, checks VRAM/RAM pressure,
/// and trims cold BLASes if needed so the cache never exhausts host memory.
pub(crate) fn tick(frame: u64) {
    if !on() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut pressured = false;
    if let Some([own_budget, own_usage, _shared_budget, shared_usage]) = host.video_memory() {
        // The texture pool intentionally fills up to `VICTORY_TEXTURE_ROOM_PERCENT` (~86%),
        // so only halve the DXR BLAS budget on genuine VRAM exhaustion (>= 95% local) or
        // heavy shared-memory spill (>= 4 GiB).
        let local_high = own_budget > 0 && own_usage.saturating_mul(100) >= own_budget.saturating_mul(95);
        let shared_high = shared_usage >= (4u64 << 30);
        pressured = local_high || shared_high;
    }
    let mut guard = lock_mirror(lock_site::TICK);
    if let Some(m) = guard.get_or_init(&host.device) {
        m.current_frame = frame;
        m.vram_pressured = pressured;
        if pressured {
            m.trim_under_pressure();
        }
        m.report(frame);
    }
}

/// Mirrors a rehydrated RDNA2 BLAS stored in `src_buffer` (header-driven) into
/// the GPU BLAS cache, returning `(blas_va, newly_allocated_bytes)`.
fn mirror_blas_from_header_sized(
    list: &HostList,
    title_blas_addr: u64,
    header_hash: u64,
    src_buffer: &ID3D12Resource,
    header_byte_offset: u32,
    max_bytes: u32,
    force_rebuild: bool,
) -> Option<(u64, u64)> {
    if !on() || max_bytes < 128 {
        return None;
    }
    let leaf_cap = if header_hash != 0 {
        MAX_LEAVES_PACKED
    } else {
        MAX_LEAVES_DYNAMIC
    };
    let max_leaves = ((max_bytes - 64) / 64).min(leaf_cap);
    let host = host()?;
    let mut guard = lock_mirror(lock_site::BLAS_BUILD);
    let mirror = guard.get_or_init(&host.device)?;
    mirror
        .build_blas_inner(
            list,
            title_blas_addr,
            header_hash,
            src_buffer,
            header_byte_offset,
            max_leaves,
            true,
            force_rebuild,
        )
        .ok()
}

/// Mirrors a header-driven RDNA2 TLAS stored in `src_buffer` into the hardware
/// DXR TLAS and updates `CURRENT_TLAS_VA`.
pub(crate) fn mirror_tlas_from_header(
    list: &HostList,
    src_buffer: &ID3D12Resource,
    header_byte_offset: u32,
    max_bytes: u32,
) -> Option<u64> {
    if !on() || max_bytes < 192 {
        return None;
    }
    let max_instances = ((max_bytes - 64) / 128).min(8_192);
    let host = host()?;
    let mut guard = lock_mirror(lock_site::TLAS_BUILD);
    let mirror = guard.get_or_init(&host.device)?;
    mirror
        .build_tlas_from_gpu(list, src_buffer, header_byte_offset, max_instances, true)
        .ok()
}

/// Monotonic epoch bumped on every BVH builder dispatch so `prepare_for_trace`
/// mirrors the TLAS at most once per builder wave (and costs two atomic loads
/// on all subsequent trace dispatches in the same frame).
static BUILDER_EPOCH: AtomicU64 = AtomicU64::new(0);
static MIRRORED_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Latest title TLAS address observed from trace shaders' `USER_VIEW_ADDRESS`.
static KNOWN_TLAS: AtomicU64 = AtomicU64::new(0);
/// Primary (Near) TLAS address observed from single-TLAS trace shaders (e.g.
/// `ShadowTrace`). Multi-TLAS `_WithFar` shaders read both Near and Far TLASes,
/// so preferring `PRIMARY_TLAS` keeps `SLOT_TLAS` pinned to Near without thrashing.
static PRIMARY_TLAS: AtomicU64 = AtomicU64::new(0);
/// Count of `memory::locate` misses since the last 10-second telemetry report.
static LOCATE_MISSES: AtomicU64 = AtomicU64::new(0);
/// Whether we already seeded `PENDING_BLAS` from `memory::packed_snapshot()`.
static SEEDED_PACKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Last frame in which `prepare_for_trace` ran its per-frame maintenance/build pass.
static LAST_PREPARE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Bounded O(1)-deduplicated FIFO queue of candidate title BLAS addresses.
#[derive(Default)]
struct PendingQueue {
    order: VecDeque<u64>,
    set: HashSet<u64>,
}

impl PendingQueue {
    fn push(&mut self, addr: u64) {
        if self.order.len() < 4096 && self.set.insert(addr) {
            self.order.push_back(addr);
        }
    }

    fn push_front(&mut self, addr: u64) {
        if self.set.insert(addr) {
            if self.order.len() >= 4096
                && let Some(evicted) = self.order.pop_back()
            {
                self.set.remove(&evicted);
            }
            self.order.push_front(addr);
        }
    }

    fn pop_batch(&mut self, max_items: usize) -> Vec<u64> {
        let take = self.order.len().min(max_items);
        let mut out = Vec::with_capacity(take);
        for _ in 0..take {
            if let Some(addr) = self.order.pop_front() {
                self.set.remove(&addr);
                out.push(addr);
            }
        }
        out
    }

    fn len(&self) -> usize {
        self.order.len()
    }
}

static PENDING_BLAS: Mutex<Option<PendingQueue>> = Mutex::new(None);
/// Fast count of pending candidates to avoid locking `PENDING_BLAS` on hot frames.
static PENDING_COUNT: AtomicU64 = AtomicU64::new(0);
/// Verified static packed BLAS addresses from `memory.rs::Memory::land`.
static STATIC_PACKED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// BLAS addresses actively referenced by TLAS instance uploads (`named_in_upload`).
static TLAS_REFERENCED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// Mirror of `Mirror::blas_cache` keys (leaf lock so `note_tlas_blas` skips
/// re-enqueueing already-cached BLASes without acquiring `MIRROR`).
static CACHED_KEYS: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
/// Keys touched by `named_in_upload` since the last `prepare_for_trace`.
static TOUCHED_KEYS: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
/// Live dynamic BLAS keys written by `on_builder_dispatch` since last build.
static DIRTY_DYNAMIC_KEYS: Mutex<Option<HashSet<u32>>> = Mutex::new(None);

fn enqueue_pending(addr: u64) {
    let mut guard = PENDING_BLAS.lock().unwrap_or_else(|e| e.into_inner());
    let q = guard.get_or_insert_with(PendingQueue::default);
    q.push(addr);
    PENDING_COUNT.store(q.len() as u64, Ordering::Relaxed);
}

fn enqueue_pending_front(addr: u64) {
    let mut guard = PENDING_BLAS.lock().unwrap_or_else(|e| e.into_inner());
    let q = guard.get_or_insert_with(PendingQueue::default);
    q.push_front(addr);
    PENDING_COUNT.store(q.len() as u64, Ordering::Relaxed);
}

fn is_valid_blas_addr(addr: u64) -> bool {
    addr >= (1u64 << 32) && (addr & 0xFF) == 0 && addr != KNOWN_TLAS.load(Ordering::Relaxed)
}

/// Records a verified static packed BLAS address (from `memory.rs::Memory::land`
/// or `packed_snapshot`) and enqueues it for hardware BLAS extraction.
pub(crate) fn note_packed_blas(addr: u64) {
    if !on() || !is_valid_blas_addr(addr) {
        return;
    }
    {
        let mut guard = STATIC_PACKED.lock().unwrap_or_else(|e| e.into_inner());
        let set = guard.get_or_insert_with(HashSet::new);
        if set.len() < 16_384 {
            set.insert(addr);
        }
    }
    enqueue_pending(addr);
}

/// Records a BLAS address referenced in a TLAS instance upload block (from
/// `memory.rs::named_in_upload`). Already-cached BLASes only update their LRU
/// timestamp and are NOT re-enqueued; uncached ones are queued for build.
/// [`note_tlas_blas`] for each of `addrs`, each lock taken once.
pub(crate) fn note_tlas_blases(addrs: &[u64]) {
    if !on() {
        return;
    }
    let valid: Vec<u64> = addrs.iter().copied().filter(|&a| is_valid_blas_addr(a)).collect();
    if valid.is_empty() {
        return;
    }
    {
        let mut guard = TLAS_REFERENCED.lock().unwrap_or_else(|e| e.into_inner());
        let set = guard.get_or_insert_with(HashSet::new);
        for &addr in &valid {
            if set.len() >= 16_384 {
                set.clear();
            }
            set.insert(addr);
        }
    }
    let (cached, pending): (Vec<u64>, Vec<u64>) = {
        let guard = CACHED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        valid.iter().partition(|&&a| guard.as_ref().is_some_and(|s| s.contains(&((a >> 8) as u32))))
    };
    if !cached.is_empty() {
        let mut guard = TOUCHED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        let touched = guard.get_or_insert_with(HashSet::new);
        for addr in cached {
            if touched.len() < 4096 {
                touched.insert((addr >> 8) as u32);
            }
        }
    }
    for addr in pending {
        enqueue_pending_front(addr);
    }
}

#[allow(dead_code)]
pub(crate) fn note_tlas_blas(addr: u64) {
    if !on() || !is_valid_blas_addr(addr) {
        return;
    }
    {
        let mut guard = TLAS_REFERENCED.lock().unwrap_or_else(|e| e.into_inner());
        let set = guard.get_or_insert_with(HashSet::new);
        if set.len() >= 16_384 {
            set.clear();
        }
        set.insert(addr);
    }
    let key = (addr >> 8) as u32;
    let already_cached = CACHED_KEYS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&key));
    if already_cached {
        let mut guard = TOUCHED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
        let touched = guard.get_or_insert_with(HashSet::new);
        if touched.len() < 4096 {
            touched.insert(key);
        }
    } else {
        enqueue_pending_front(addr);
    }
}

/// Returns whether `on_builder_dispatch` should mark `addr` as a dirty dynamic
/// BLAS: ONLY if `addr` is actively referenced by the TLAS (`TLAS_REFERENCED`)
/// and is NOT an immutable static packed BLAS (`STATIC_PACKED`). Arbitrary
/// builder scratch/work-queue UAVs are rejected so they never pollute the cache.
fn is_known_dynamic_blas(addr: u64) -> bool {
    let referenced = TLAS_REFERENCED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&addr));
    if !referenced {
        return false;
    }
    let is_static = STATIC_PACKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&addr));
    !is_static
}

/// Logs each distinct builder or trace pipeline signature once (fast-path
/// skips formatting once seen).
fn log_pipeline_once(role: &'static str, pipeline_name: &str, written_views: &[u64], read_views: &[u64], threads: [u32; 3]) {
    static SEEN_NAMES: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let mut guard = SEEN_NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let seen = guard.get_or_insert_with(HashSet::new);
    if !seen.contains(pipeline_name) {
        seen.insert(pipeline_name.to_owned());
        let fmt_addrs = |xs: &[u64]| -> Vec<String> {
            xs.iter().take(6).map(|a| format!("{a:#x}")).collect()
        };
        tracing::info!(
            role,
            pipeline = pipeline_name,
            ?threads,
            written = ?fmt_addrs(written_views),
            read = ?fmt_addrs(read_views),
            "DXR mirror saw BVH dispatch"
        );
    }
}

/// Observes a BVH builder compute dispatch (`is_builder == true`): bumps
/// `BUILDER_EPOCH` and marks any written address that is already known as a
/// TLAS-referenced dynamic BLAS for refresh. Builder scratch buffers, radix-
/// sort intermediates, and work queues are ignored so they never bloat VRAM.
pub(crate) fn on_builder_dispatch(
    pipeline_name: &str,
    written_views: &[u64],
    read_views: &[u64],
    threads: [u32; 3],
) {
    if !on() {
        return;
    }
    log_pipeline_once("builder", pipeline_name, written_views, read_views, threads);
    let primary = PRIMARY_TLAS.load(Ordering::Relaxed);
    if primary == 0 || written_views.iter().any(|&a| a == primary) {
        BUILDER_EPOCH.fetch_add(1, Ordering::Release);
    }
    for &addr in written_views {
        if !is_valid_blas_addr(addr) || !is_known_dynamic_blas(addr) {
            continue;
        }
        let key = (addr >> 8) as u32;
        {
            let mut guard = DIRTY_DYNAMIC_KEYS.lock().unwrap_or_else(|e| e.into_inner());
            let set = guard.get_or_insert_with(HashSet::new);
            if set.len() < 2048 {
                set.insert(key);
            }
        }
        enqueue_pending_front(addr);
    }
}

/// Runs before a raytracing compute shader binds `SLOT_TLAS` and dispatches:
/// 1. Records the shader's exact TLAS title address(es) from `USER_VIEW_ADDRESS`.
/// 2. Applies LRU touch timestamps and compacts any ready async BLASes.
/// 3. Mirrors up to `max_blas_per_frame()` / `MAX_BLAS_BUILD_BYTES_PER_FRAME`
///    pending BLASes into the budgeted GPU BLAS cache, then rebuilds the
///    hardware DXR TLAS from the live RDNA2 TLAS header in VRAM, publishing
///    `CURRENT_TLAS_VA` immediately before `SLOT_TLAS` is bound.
/// Returns `true` if GPU compute commands were recorded onto `list` (caller
/// must invalidate cached compute root signature / PSO state).
pub(crate) fn prepare_for_trace(
    list: &HostList,
    pipeline_name: &str,
    tlas_addrs: &[u64],
    threads: [u32; 3],
) -> bool {
    if !on() {
        return false;
    }
    log_pipeline_once("trace", pipeline_name, &[], tlas_addrs, threads);
    let valid_tlas: Vec<u64> = tlas_addrs
        .iter()
        .copied()
        .filter(|&a| a >= (1u64 << 32) && (a & 0xFF) == 0)
        .collect();
    if valid_tlas.len() == 1 {
        PRIMARY_TLAS.store(valid_tlas[0], Ordering::Relaxed);
    }
    let primary = PRIMARY_TLAS.load(Ordering::Relaxed);
    let tlas_addr = if primary != 0 && valid_tlas.contains(&primary) {
        Some(primary)
    } else if primary != 0 && valid_tlas.len() > 1 {
        // Multi-TLAS dispatch before seeing `primary`: keep pinned primary rather than thrashing.
        Some(primary)
    } else {
        valid_tlas.first().copied()
    };
    if let Some(addr) = tlas_addr {
        KNOWN_TLAS.store(addr, Ordering::Relaxed);
    }
    if !SEEDED_PACKED.swap(true, Ordering::AcqRel) {
        for addr in crate::memory::packed_snapshot() {
            note_packed_blas(addr);
        }
    }
    let epoch = BUILDER_EPOCH.load(Ordering::Acquire);
    let prev = MIRRORED_EPOCH.load(Ordering::Acquire);
    let frame = crate::frame::current();
    let new_frame = LAST_PREPARE_FRAME.load(Ordering::Relaxed) != frame;
    let has_pending = PENDING_COUNT.load(Ordering::Relaxed) > 0;
    if epoch == prev && !new_frame {
        return false;
    }
    LAST_PREPARE_FRAME.store(frame, Ordering::Relaxed);

    let mut touched = false;

    // 1. Apply LRU touches and drain ready async BLAS compactions once per frame.
    if new_frame {
        let touched_keys: Vec<u32> = {
            let mut guard = TOUCHED_KEYS.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_mut().map_or_else(Vec::new, |s| s.drain().collect())
        };
        if let Some(host) = host() {
            let mut guard = lock_mirror(lock_site::FRAME_UPKEEP);
            if let Some(m) = guard.get_or_init(&host.device) {
                m.current_frame = frame;
                if !touched_keys.is_empty() {
                    m.touch_keys(touched_keys);
                }
                if m.compact_ready(list, false) > 0 {
                    touched = true;
                }
            }
        }
    }

    // 2. Build up to `max_blas_per_frame()` new/dirty BLASes within per-frame byte cap.
    // Scan past unmapped/unlocated candidates (`locate` misses) so they never starve
    // ready BLAS builds when entering new areas.
    let known_tlas = tlas_addr.unwrap_or_else(|| KNOWN_TLAS.load(Ordering::Relaxed));
    if new_frame && has_pending {
        let per_frame_cap = max_blas_per_frame();
        let scan_cap = per_frame_cap.saturating_mul(16).max(64);
        let batch: Vec<u64> = {
            let mut guard = PENDING_BLAS.lock().unwrap_or_else(|e| e.into_inner());
            let q = guard.get_or_insert_with(PendingQueue::default);
            let out = q.pop_batch(scan_cap);
            PENDING_COUNT.store(q.len() as u64, Ordering::Relaxed);
            out
        };
        let mut built_count: usize = 0;
        let mut built_bytes: u64 = 0;
        let mut deferred_idx: Option<usize> = None;
        for (idx, &addr) in batch.iter().enumerate() {
            if addr == known_tlas {
                continue;
            }
            if built_count >= per_frame_cap || built_bytes >= MAX_BLAS_BUILD_BYTES_PER_FRAME {
                deferred_idx = Some(idx);
                break;
            }
            let key = (addr >> 8) as u32;
            let force_rebuild = DIRTY_DYNAMIC_KEYS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .is_some_and(|s| s.remove(&key));
            let Some((buf, byte_off, avail_bytes, header_hash)) = crate::memory::locate(addr) else {
                LOCATE_MISSES.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            if let Some((_, alloc_bytes)) =
                mirror_blas_from_header_sized(list, addr, header_hash, &buf, byte_off, avail_bytes, force_rebuild)
            {
                if alloc_bytes > 0 {
                    touched = true;
                    built_count += 1;
                    built_bytes = built_bytes.saturating_add(alloc_bytes);
                }
            }
        }
        // Push any items deferred by the per-frame build/byte cap back to the front
        // of the queue so they build smoothly on the next frame.
        if let Some(start) = deferred_idx {
            let mut guard = PENDING_BLAS.lock().unwrap_or_else(|e| e.into_inner());
            let q = guard.get_or_insert_with(PendingQueue::default);
            for &addr in batch[start..].iter().rev() {
                q.push_front(addr);
            }
            PENDING_COUNT.store(q.len() as u64, Ordering::Relaxed);
        }
    }

    // 3. Rebuild hardware TLAS when the builder ran or BLAS VAs/cache changed.
    if (epoch != prev || touched) && known_tlas != 0 {
        if let Some((buf, byte_off, avail_bytes, _)) = crate::memory::locate(known_tlas) {
            if mirror_tlas_from_header(list, &buf, byte_off, avail_bytes).is_some() {
                CURRENT_TLAS_TITLE_ADDR.store(known_tlas, Ordering::Release);
                touched = true;
                MIRRORED_EPOCH.store(epoch, Ordering::Release);
            }
        } else {
            LOCATE_MISSES.fetch_add(1, Ordering::Relaxed);
        }
    } else if epoch != prev {
        MIRRORED_EPOCH.store(epoch, Ordering::Release);
    }
    touched
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies GPU RDNA2 triangle extraction + cached hardware BLAS build +
    /// GPU 128-byte RDNA2 instance conversion + hardware TLAS build end-to-end
    /// on the host GPU with zero D3D12 validation errors.
    #[test]
    fn gpu_rdna2_blas_and_tlas_mirror_builds_cleanly() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::super::supported() {
            return;
        }
        let mut mirror = Mirror::new(&host.device).expect("Mirror pipelines must compile");

        // 1. Upload one 64-byte RDNA2 triangle node with 2 valid triangles.
        let mut node = [0u8; 64];
        let verts: [[f32; 3]; 5] = [
            [-1.0, -1.0, 2.0],
            [1.0, -1.0, 2.0],
            [-1.0, 1.0, 2.0],
            [1.0, 1.0, 2.0],
            [2.0, 0.0, 2.0],
        ];
        for (vi, v) in verts.iter().enumerate() {
            for (c, &f) in v.iter().enumerate() {
                let off = vi * 12 + c * 4;
                node[off..off + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        // id_byte: i=1, j=2 => first=0 for triangles 0 and 1; slots 2 and 3 empty (0).
        let id_byte = 1u32 | (2u32 << 2);
        let id_dword = id_byte | (id_byte << 8);
        node[60..64].copy_from_slice(&id_dword.to_le_bytes());

        let (bvh_buf, bvh_ptr) = host.upload_buffer(256).expect("bvh upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(node.as_ptr(), bvh_ptr, 64) };

        // 2. Upload two 128-byte RDNA2 instances: one pointing to our BLAS, one uncached (should get mask=0).
        let title_blas_addr: u64 = 0x1_2345_6700;
        let blas_key = (title_blas_addr >> 8) as u32;
        let mut instances = [0u8; 256];
        let write_inst = |dst: &mut [u8], tx: f32, id_mask: u32, key: u32| {
            let mat: [f32; 12] = [
                1.0, 0.0, 0.0, tx,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
            ];
            for (i, &f) in mat.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
            dst[48..52].copy_from_slice(&id_mask.to_le_bytes());
            dst[52..56].copy_from_slice(&0u32.to_le_bytes());
            dst[56..60].copy_from_slice(&0x4000_0005u32.to_le_bytes());
            dst[60..64].copy_from_slice(&key.to_le_bytes());
        };
        write_inst(&mut instances[0..128], 0.0, (0xFF << 24) | 42, blas_key);
        write_inst(&mut instances[128..256], 5.0, (0xFF << 24) | 99, 0x0000_BEEF);

        let (inst_buf, inst_ptr) = host.upload_buffer(256).expect("inst upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(instances.as_ptr(), inst_ptr, 256) };

        let list = host.new_list().expect("host list");
        let blas_va = mirror
            .build_blas_from_gpu(&list, title_blas_addr, 0xABCD, &bvh_buf, 0, 1, false)
            .expect("GPU BLAS build");
        assert_ne!(blas_va, 0);
        // Second call with same hash hits cache immediately without rebuilding.
        assert_eq!(
            mirror.build_blas_from_gpu(&list, title_blas_addr, 0xABCD, &bvh_buf, 0, 1, false).unwrap(),
            blas_va
        );
        assert_eq!(mirror.blas_built, 1);

        let tlas_va = mirror
            .build_tlas_from_gpu(&list, &inst_buf, 0, 2, false)
            .expect("GPU TLAS build");
        assert_ne!(tlas_va, 0);

        // Read back converted 64-byte DXR instance descriptors to verify GPU lookup.
        let (readback, rb_ptr) = host.shared_buffer(256).expect("readback");
        let descs = mirror.instance_descs.as_ref().unwrap().0.clone();
        // SAFETY: open list; descs is back in COMMON after build_tlas_from_gpu.
        unsafe {
            list.list.ResourceBarrier(&[transition(
                &descs,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.list.CopyBufferRegion(&readback, 0, &descs, 0, 128);
            list.list.ResourceBarrier(&[transition(
                &descs,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }

        list.close();
        host.execute(&[&list]);
        // SAFETY: execution completed; readback mapped.
        unsafe {
            assert!(host.device.GetDeviceRemovedReason().is_ok());
            let words = std::slice::from_raw_parts(rb_ptr.cast::<u32>(), 32);
            // Instance 0: cached BLAS found -> mask 0xFF, id 42, AccelerationStructure == blas_va.
            assert_eq!(words[12], (0xFF << 24) | 42);
            let got_va = u64::from(words[14]) | (u64::from(words[15]) << 32);
            assert_eq!(got_va, blas_va);
            // Instance 1: uncached BLAS -> mask cleared to 0, VA == 0.
            assert_eq!(words[16 + 12], 99);
            assert_eq!(words[16 + 14], 0);
            assert_eq!(words[16 + 15], 0);
        }

        // Eviction removes entry and marks table dirty.
        mirror.evict(title_blas_addr);
        assert!(mirror.blas_cache.is_empty());
        assert!(mirror.table_dirty);
    }

    /// A BLAS built in one recording is left out of another recording's TLAS
    /// until its list is submitted (`publish_on`), and shown after.
    #[test]
    fn a_blas_shows_in_other_recordings_only_once_its_list_is_submitted() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::super::supported() || !publish_on() {
            return;
        }
        let mut mirror = Mirror::new(&host.device).expect("Mirror pipelines must compile");

        // 1. Upload one 64-byte RDNA2 triangle node with 2 valid triangles.
        let mut node = [0u8; 64];
        let verts: [[f32; 3]; 5] = [
            [-1.0, -1.0, 2.0],
            [1.0, -1.0, 2.0],
            [-1.0, 1.0, 2.0],
            [1.0, 1.0, 2.0],
            [2.0, 0.0, 2.0],
        ];
        for (vi, v) in verts.iter().enumerate() {
            for (c, &f) in v.iter().enumerate() {
                let off = vi * 12 + c * 4;
                node[off..off + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        // id_byte: i=1, j=2 => first=0 for triangles 0 and 1; slots 2 and 3 empty (0).
        let id_byte = 1u32 | (2u32 << 2);
        let id_dword = id_byte | (id_byte << 8);
        node[60..64].copy_from_slice(&id_dword.to_le_bytes());

        let (bvh_buf, bvh_ptr) = host.upload_buffer(256).expect("bvh upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(node.as_ptr(), bvh_ptr, 64) };

        // 2. Upload two 128-byte RDNA2 instances: one pointing to our BLAS, one uncached (should get mask=0).
        let title_blas_addr: u64 = 0x1_2345_6700;
        let blas_key = (title_blas_addr >> 8) as u32;
        let mut instances = [0u8; 256];
        let write_inst = |dst: &mut [u8], tx: f32, id_mask: u32, key: u32| {
            let mat: [f32; 12] = [
                1.0, 0.0, 0.0, tx,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
            ];
            for (i, &f) in mat.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
            dst[48..52].copy_from_slice(&id_mask.to_le_bytes());
            dst[52..56].copy_from_slice(&0u32.to_le_bytes());
            dst[56..60].copy_from_slice(&0x4000_0005u32.to_le_bytes());
            dst[60..64].copy_from_slice(&key.to_le_bytes());
        };
        write_inst(&mut instances[0..128], 0.0, (0xFF << 24) | 42, blas_key);
        write_inst(&mut instances[128..256], 5.0, (0xFF << 24) | 99, 0x0000_BEEF);

        let (inst_buf, inst_ptr) = host.upload_buffer(256).expect("inst upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(instances.as_ptr(), inst_ptr, 256) };

        // Instance 0 as a TLAS built in `list` sees it: (mask and id, its VA).
        let seen = |mirror: &mut Mirror, list: &HostList| -> (u32, u64) {
            mirror.build_tlas_from_gpu(list, &inst_buf, 0, 2, false).expect("GPU TLAS build");
            let (readback, rb_ptr) = host.shared_buffer(256).expect("readback");
            let descs = mirror.instance_descs.as_ref().unwrap().0.clone();
            // SAFETY: open list; descs is back in COMMON after the build.
            unsafe {
                list.list.ResourceBarrier(&[transition(&descs, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.list.CopyBufferRegion(&readback, 0, &descs, 0, 128);
                list.list.ResourceBarrier(&[transition(&descs, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            }
            list.close();
            host.execute(&[list]);
            // SAFETY: execution completed; readback mapped.
            unsafe {
                let words = std::slice::from_raw_parts(rb_ptr.cast::<u32>(), 32);
                (words[12], u64::from(words[14]) | (u64::from(words[15]) << 32))
            }
        };
        let _ = blas_key;
        let built = host.new_list().expect("host list");
        let blas_va = mirror
            .build_blas_from_gpu(&built, title_blas_addr, 0xABCD, &bvh_buf, 0, 1, false)
            .expect("GPU BLAS build");
        built.close();
        // Another recording, before the BLAS's list is submitted: not there.
        let before = host.new_list().expect("host list");
        assert_eq!(seen(&mut mirror, &before), (42, 0), "left out until its list is submitted");
        // Submitted: there.
        host.execute(&[&built]);
        let after = host.new_list().expect("host list");
        assert_eq!(seen(&mut mirror, &after), ((0xFF << 24) | 42, blas_va));
        assert_eq!(mirror.unpublished, 0);
    }

    /// End-to-end live RTX RT-Core test:
    /// 1. Decodes a 64-byte RDNA2 triangle node + 128-byte RDNA2 instance on
    ///    the GPU via `Mirror` into a hardware DXR BLAS + TLAS.
    /// 2. Compiles our `victory-shader`-emitted SM 6.6 `RayQuery` compute
    ///    shader (zero external compiler) into a live D3D12 PSO.
    /// 3. Dispatches a hitting ray and a missing ray on hardware RT Cores via
    ///    `SLOT_TLAS` (`t251, space1`) and verifies exact `status`, `t`,
    ///    `instance_id`, and `primitive_index`.
    #[test]
    fn end_to_end_victory_shader_rayquery_hits_mirrored_rdna2_triangle() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::super::supported() {
            return;
        }
        let mut mirror = Mirror::new(&host.device).expect("Mirror pipelines must compile");

        // Build one 64-byte RDNA2 triangle node at z = 2.0.
        let mut node = [0u8; 64];
        let verts: [[f32; 3]; 5] = [
            [-1.0, -1.0, 2.0],
            [1.0, -1.0, 2.0],
            [-1.0, 1.0, 2.0],
            [1.0, 1.0, 2.0],
            [2.0, 0.0, 2.0],
        ];
        for (vi, v) in verts.iter().enumerate() {
            for (c, &f) in v.iter().enumerate() {
                let off = vi * 12 + c * 4;
                node[off..off + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        let id_byte = 1u32 | (2u32 << 2);
        let id_dword = id_byte | (id_byte << 8);
        node[60..64].copy_from_slice(&id_dword.to_le_bytes());

        let (bvh_buf, bvh_ptr) = host.upload_buffer(256).expect("bvh upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(node.as_ptr(), bvh_ptr, 64) };

        let title_blas_addr: u64 = 0x2_0000_1000;
        let blas_key = (title_blas_addr >> 8) as u32;
        let mut instance = [0u8; 128];
        let mat: [f32; 12] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ];
        for (i, &f) in mat.iter().enumerate() {
            instance[i * 4..i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
        }
        instance[48..52].copy_from_slice(&((0xFFu32 << 24) | 42).to_le_bytes());
        instance[60..64].copy_from_slice(&blas_key.to_le_bytes());

        let (inst_buf, inst_ptr) = host.upload_buffer(256).expect("inst upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(instance.as_ptr(), inst_ptr, 128) };

        // Create root signature matching `victory_shader::emit::rayquery::build_probe_shader`:
        // param 0 = SRV(t0, space1), param 1 = SRV(t251, space1) [SLOT_TLAS], param 2 = UAV(u0, space1).
        let root_params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 0,
                        RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: u32::from(victory_shader::emit::SLOT_TLAS),
                        RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 0,
                        RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: root_params.len() as u32,
            pParameters: root_params.as_ptr(),
            ..Default::default()
        };
        let mut rs_blob = None;
        // SAFETY: valid root signature description.
        unsafe {
            D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None)
                .expect("serialize RayQuery root sig");
        }
        let rs_blob = rs_blob.unwrap();
        let dxil = victory_shader::emit::rayquery::build_probe_shader();
        // SAFETY: serialized root sig blob and validator-clean SM 6.6 RayQuery DXIL.
        let (root_sig, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let rs_bytes = std::slice::from_raw_parts(rs_blob.GetBufferPointer().cast::<u8>(), rs_blob.GetBufferSize());
            let rs: ID3D12RootSignature = host.device.CreateRootSignature(0, rs_bytes).expect("create root sig");
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&rs),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: dxil.as_ptr().cast(),
                        BytecodeLength: dxil.len(),
                    },
                    ..Default::default()
                })
                .expect("create SM 6.6 RayQuery PSO");
            (rs, pso)
        };

        let run_ray = |mirror: &mut Mirror, ray: [f32; 8]| -> [u32; 8] {
            let (ray_buf, ray_ptr) = host.upload_buffer(256).expect("ray upload");
            let (out_buf, out_ptr) = host.shared_buffer(256).expect("out shared");
            // SAFETY: mapped 256-byte buffers.
            unsafe {
                std::ptr::copy_nonoverlapping(ray.as_ptr().cast::<u8>(), ray_ptr, 32);
                std::ptr::write_bytes(out_ptr, 0, 32);
            }
            let list = host.new_list().expect("host list");
            mirror
                .build_blas_from_gpu(&list, title_blas_addr, 0x7777, &bvh_buf, 0, 1, false)
                .expect("GPU BLAS build");
            let tlas_va = mirror
                .build_tlas_from_gpu(&list, &inst_buf, 0, 1, false)
                .expect("GPU TLAS build");
            // SAFETY: open list; TLAS barrier completed in `build_tlas_from_gpu`.
            unsafe {
                list.list.SetComputeRootSignature(&root_sig);
                list.list.SetPipelineState(&pso);
                list.list.SetComputeRootShaderResourceView(0, ray_buf.GetGPUVirtualAddress());
                list.list.SetComputeRootShaderResourceView(1, tlas_va);
                list.list.SetComputeRootUnorderedAccessView(2, out_buf.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
            }
            list.keep(&ray_buf);
            list.keep(&out_buf);
            list.close();
            host.execute(&[&list]);
            // SAFETY: GPU execution finished; readback mapped.
            unsafe {
                assert!(host.device.GetDeviceRemovedReason().is_ok());
                let mut res = [0u32; 8];
                std::ptr::copy_nonoverlapping(out_ptr.cast::<u32>(), res.as_mut_ptr(), 8);
                res
            }
        };

        // Ray 1: aims straight through triangle 0 [(-1,-1,2), (1,-1,2), (-1,1,2)] at (-0.25, -0.25, 2.0).
        let hit = run_ray(&mut mirror, [-0.25, -0.25, 0.0, 0.001, 0.0, 0.0, 1.0, 100.0]);
        assert_eq!(hit[0], 1, "expected COMMITTED_TRIANGLE_HIT (1), got {hit:?}");
        let hit_t = f32::from_bits(hit[1]);
        assert!((hit_t - 2.0).abs() < 1e-4, "expected t=2.0, got {hit_t}");
        assert_eq!(hit[4], 42, "expected instance_id=42");
        assert_eq!(hit[5], 0, "expected primitive_index=0");

        // Ray 2: misses completely.
        let miss = run_ray(&mut mirror, [10.0, 10.0, 0.0, 0.001, 0.0, 0.0, 1.0, 100.0]);
        assert_eq!(miss[0], 0, "expected COMMITTED_NOTHING (0), got {miss:?}");
    }

    /// Verifies header-driven GPU mirroring (`from_header = true`): both the
    /// RDNA2 BLAS leaf offset/size and the RDNA2 TLAS instance count/offset
    /// are read directly from 64-byte RDNA2 headers in VRAM with zero CPU
    /// parsing, and then traced by our SM 6.6 `RayQuery` shader on RTX RT Cores.
    #[test]
    fn header_driven_rdna2_blas_and_tlas_rayquery_hits_triangle() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::super::supported() {
            return;
        }
        let mut mirror = Mirror::new(&host.device).expect("Mirror pipelines must compile");

        // RDNA2 BLAS buffer: 64-byte header + 64-byte box node (skipped) + 64-byte triangle node at offset 128.
        let mut blas_mem = [0u8; 256];
        let blas_d0: u32 = 6 | (0x8002 << 16); // version 6, bottom-level (0x8000) + rehydrated (0x2), unpacked
        let blas_d1: u32 = 2; // (2 + 1) * 64 = 192 bytes total (header + box + 1 leaf node)
        let blas_leaf_off: u32 = 128;
        blas_mem[0..4].copy_from_slice(&blas_d0.to_le_bytes());
        blas_mem[4..8].copy_from_slice(&blas_d1.to_le_bytes());
        blas_mem[52..56].copy_from_slice(&blas_leaf_off.to_le_bytes());

        let verts: [[f32; 3]; 5] = [
            [-1.0, -1.0, 3.0],
            [1.0, -1.0, 3.0],
            [-1.0, 1.0, 3.0],
            [1.0, 1.0, 3.0],
            [2.0, 0.0, 3.0],
        ];
        for (vi, v) in verts.iter().enumerate() {
            for (c, &f) in v.iter().enumerate() {
                let off = 128 + vi * 12 + c * 4;
                blas_mem[off..off + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        let id_byte = 1u32 | (2u32 << 2);
        blas_mem[128 + 60..128 + 64].copy_from_slice(&id_byte.to_le_bytes());

        let (blas_src, blas_ptr) = host.upload_buffer(256).expect("blas upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(blas_mem.as_ptr(), blas_ptr, 256) };

        // RDNA2 TLAS buffer: 64-byte header + 128-byte instance at offset 64.
        let title_blas_addr: u64 = 0x3_0000_2000;
        let blas_key = (title_blas_addr >> 8) as u32;
        let mut tlas_mem = [0u8; 256];
        let tlas_d0: u32 = 6; // version 6, top-level (bit 0x8000 clear)
        let tlas_inst_count: u32 = 1;
        let tlas_inst_off: u32 = 64;
        tlas_mem[0..4].copy_from_slice(&tlas_d0.to_le_bytes());
        tlas_mem[12..16].copy_from_slice(&tlas_inst_count.to_le_bytes());
        tlas_mem[52..56].copy_from_slice(&tlas_inst_off.to_le_bytes());
        let mat: [f32; 12] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ];
        for (i, &f) in mat.iter().enumerate() {
            tlas_mem[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
        }
        tlas_mem[64 + 48..64 + 52].copy_from_slice(&((0xFFu32 << 24) | 77).to_le_bytes());
        tlas_mem[64 + 60..64 + 64].copy_from_slice(&blas_key.to_le_bytes());

        let (tlas_src, tlas_ptr) = host.upload_buffer(256).expect("tlas upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(tlas_mem.as_ptr(), tlas_ptr, 256) };

        // Build via header-driven GPU passes (passing over-provisioned counts 4 and 4 to verify header clamping).
        let list = host.new_list().expect("host list");
        let blas_va = mirror
            .build_blas_from_gpu(&list, title_blas_addr, 0x9999, &blas_src, 0, 4, true)
            .expect("header-driven BLAS build");
        assert_ne!(blas_va, 0);
        let tlas_va = mirror
            .build_tlas_from_gpu(&list, &tlas_src, 0, 4, true)
            .expect("header-driven TLAS build");
        assert_ne!(tlas_va, 0);

        // Compile & dispatch our SM 6.6 RayQuery probe against the header-driven TLAS.
        let root_params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 0,
                        RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: u32::from(victory_shader::emit::SLOT_TLAS),
                        RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 0,
                        RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: root_params.len() as u32,
            pParameters: root_params.as_ptr(),
            ..Default::default()
        };
        let mut rs_blob = None;
        // SAFETY: valid root signature description.
        unsafe {
            D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None)
                .expect("serialize root sig");
        }
        let rs_blob = rs_blob.unwrap();
        let dxil = victory_shader::emit::rayquery::build_probe_shader();
        // SAFETY: valid root sig + DXIL.
        let (root_sig, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let rs_bytes = std::slice::from_raw_parts(rs_blob.GetBufferPointer().cast::<u8>(), rs_blob.GetBufferSize());
            let rs: ID3D12RootSignature = host.device.CreateRootSignature(0, rs_bytes).expect("root sig");
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&rs),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: dxil.as_ptr().cast(),
                        BytecodeLength: dxil.len(),
                    },
                    ..Default::default()
                })
                .expect("RayQuery PSO");
            (rs, pso)
        };
        let (ray_buf, ray_ptr) = host.upload_buffer(256).expect("ray upload");
        let (out_buf, out_ptr) = host.shared_buffer(256).expect("out shared");
        let ray: [f32; 8] = [-0.25, -0.25, 0.0, 0.001, 0.0, 0.0, 1.0, 100.0];
        // SAFETY: mapped 256-byte buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(ray.as_ptr().cast::<u8>(), ray_ptr, 32);
            std::ptr::write_bytes(out_ptr, 0, 32);
            list.list.SetComputeRootSignature(&root_sig);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootShaderResourceView(0, ray_buf.GetGPUVirtualAddress());
            list.list.SetComputeRootShaderResourceView(1, tlas_va);
            list.list.SetComputeRootUnorderedAccessView(2, out_buf.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
        }
        list.keep(&ray_buf);
        list.keep(&out_buf);
        list.close();
        host.execute(&[&list]);
        // SAFETY: execution finished; readback mapped.
        unsafe {
            assert!(host.device.GetDeviceRemovedReason().is_ok());
            let words = std::slice::from_raw_parts(out_ptr.cast::<u32>(), 8);
            assert_eq!(words[0], 1, "expected COMMITTED_TRIANGLE_HIT (1), got {words:?}");
            let t = f32::from_bits(words[1]);
            assert!((t - 3.0).abs() < 1e-4, "expected t=3.0, got {t}");
            assert_eq!(words[4], 77, "expected instance_id=77 from header-driven TLAS");
            assert_eq!(words[5], 0, "expected primitive_index=0");
        }
    }

    /// Verifies that the BLAS cache strictly enforces its byte budget via LRU
    /// eviction, keeps recently touched entries, retires evicted buffers
    /// safely, and never exceeds `blas_budget_bytes`.
    #[test]
    fn blas_budget_and_lru_eviction_caps_memory() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::super::supported() {
            return;
        }
        let mut mirror = Mirror::new(&host.device).expect("Mirror pipelines must compile");

        // Build one valid 64-byte RDNA2 triangle node.
        let mut node = [0u8; 64];
        let verts: [[f32; 3]; 3] = [[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [-1.0, 1.0, 2.0]];
        for (vi, v) in verts.iter().enumerate() {
            for (c, &f) in v.iter().enumerate() {
                let off = vi * 12 + c * 4;
                node[off..off + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        let id_byte = 1u32 | (2u32 << 2);
        node[60..64].copy_from_slice(&id_byte.to_le_bytes());
        let (bvh_buf, bvh_ptr) = host.upload_buffer(256).expect("bvh upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(node.as_ptr(), bvh_ptr, 64) };

        let addr_a: u64 = 0x4_0000_1000;
        let addr_b: u64 = 0x4_0000_2000;
        let addr_c: u64 = 0x4_0000_3000;
        let key_a = (addr_a >> 8) as u32;
        let key_b = (addr_b >> 8) as u32;
        let key_c = (addr_c >> 8) as u32;

        // Build A on frame 1 to measure exact single-BLAS allocation size.
        let list = host.new_list().expect("host list");
        mirror.current_frame = 1;
        mirror
            .build_blas_from_gpu(&list, addr_a, 0xA1, &bvh_buf, 0, 256, false)
            .expect("BLAS A");
        let single_size = mirror.blas_bytes_total;
        assert!(single_size > 0);

        // Cap budget to exactly 2 BLASes so building a 3rd MUST evict LRU.
        mirror.set_blas_budget_bytes(single_size * 2);

        mirror.current_frame = 2;
        mirror
            .build_blas_from_gpu(&list, addr_b, 0xB2, &bvh_buf, 0, 256, false)
            .expect("BLAS B");
        assert_eq!(mirror.blas_cache.len(), 2);
        assert_eq!(mirror.blas_bytes_total, single_size * 2);

        // Touch A on frame 3 so B (frame 2) becomes the least-recently-used entry.
        mirror.current_frame = 3;
        mirror.touch_keys([key_a]);

        // Build C on frame 4 -> must evict B and keep A + C within budget.
        mirror.current_frame = 4;
        mirror
            .build_blas_from_gpu(&list, addr_c, 0xC3, &bvh_buf, 0, 256, false)
            .expect("BLAS C");
        assert!(mirror.blas_bytes_total <= mirror.blas_budget_bytes);
        assert_eq!(mirror.blas_cache.len(), 2);
        assert!(mirror.blas_cache.contains_key(&key_a), "touched BLAS A must stay cached");
        assert!(!mirror.blas_cache.contains_key(&key_b), "oldest BLAS B must be evicted");
        assert!(mirror.blas_cache.contains_key(&key_c), "new BLAS C must be cached");
        assert_eq!(mirror.blas_evicted, 1);

        list.close();
        host.execute(&[&list]);
        // SAFETY: live device.
        unsafe { assert!(host.device.GetDeviceRemovedReason().is_ok()) };
    }

    /// Verifies async GPU BLAS compaction (`ALLOW_COMPACTION` +
    /// `POSTBUILD_INFO_COMPACTED_SIZE` + `CopyRaytracingAccelerationStructure`)
    /// shrinks an over-provisioned BLAS on live RTX hardware and that SM 6.6
    /// `RayQuery` still traces the compacted BLAS with exact hit coordinates.
    #[test]
    fn async_blas_compaction_shrinks_blas_and_rayquery_still_hits() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::super::supported() {
            return;
        }
        let mut mirror = Mirror::new(&host.device).expect("Mirror pipelines must compile");

        // Header-driven BLAS with 1 valid triangle node, but built with an
        // over-provisioned `leaf_count = 1024` (4,096 max tris -> mostly NaN).
        let mut blas_mem = [0u8; 256];
        let blas_d0: u32 = 6 | (0x8002 << 16);
        let blas_d1: u32 = 2; // 192 bytes total (header + box + 1 leaf)
        let blas_leaf_off: u32 = 128;
        blas_mem[0..4].copy_from_slice(&blas_d0.to_le_bytes());
        blas_mem[4..8].copy_from_slice(&blas_d1.to_le_bytes());
        blas_mem[52..56].copy_from_slice(&blas_leaf_off.to_le_bytes());
        let verts: [[f32; 3]; 3] = [[-1.0, -1.0, 3.0], [1.0, -1.0, 3.0], [-1.0, 1.0, 3.0]];
        for (vi, v) in verts.iter().enumerate() {
            for (c, &f) in v.iter().enumerate() {
                let off = 128 + vi * 12 + c * 4;
                blas_mem[off..off + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        let id_byte = 1u32 | (2u32 << 2);
        blas_mem[128 + 60..128 + 64].copy_from_slice(&id_byte.to_le_bytes());
        let (blas_src, blas_ptr) = host.upload_buffer(256).expect("blas upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(blas_mem.as_ptr(), blas_ptr, 256) };

        let title_blas_addr: u64 = 0x5_0000_4000;
        let blas_key = (title_blas_addr >> 8) as u32;

        // Pass 1: build oversized uncompacted BLAS + record postbuild compacted-size copy.
        let list1 = host.new_list().expect("list1");
        let orig_va = mirror
            .build_blas_from_gpu(&list1, title_blas_addr, 0x5555, &blas_src, 0, 1024, true)
            .expect("over-provisioned BLAS build");
        let orig_size = mirror.blas_cache[&blas_key].size_bytes;
        assert!(orig_size >= 64 * 1024, "expected large uncompacted BLAS for 4096 max tris, got {orig_size}");
        list1.close();
        host.execute(&[&list1]);

        // Pass 2: compact using the async readback slot, build TLAS, and trace via RayQuery.
        let list2 = host.new_list().expect("list2");
        let compacted_now = mirror.compact_ready(&list2, true);
        assert_eq!(compacted_now, 1, "expected 1 BLAS compaction");
        let entry = &mirror.blas_cache[&blas_key];
        assert!(entry.compacted, "entry must be marked compacted");
        assert_ne!(entry.blas_va, orig_va, "compacted BLAS must use smaller buffer VA");
        assert!(
            entry.size_bytes < orig_size / 2,
            "expected >50% size reduction from compaction: orig={orig_size}, compacted={}",
            entry.size_bytes
        );
        assert_eq!(mirror.blas_bytes_total, entry.size_bytes);
        assert!(mirror.blas_compacted_saved >= orig_size - entry.size_bytes);

        // Build TLAS referencing the compacted BLAS and verify RayQuery hit.
        let mut tlas_mem = [0u8; 256];
        tlas_mem[0..4].copy_from_slice(&6u32.to_le_bytes());
        tlas_mem[12..16].copy_from_slice(&1u32.to_le_bytes());
        tlas_mem[52..56].copy_from_slice(&64u32.to_le_bytes());
        let mat: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for (i, &f) in mat.iter().enumerate() {
            tlas_mem[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
        }
        tlas_mem[64 + 48..64 + 52].copy_from_slice(&((0xFFu32 << 24) | 88).to_le_bytes());
        tlas_mem[64 + 60..64 + 64].copy_from_slice(&blas_key.to_le_bytes());
        let (tlas_src, tlas_ptr) = host.upload_buffer(256).expect("tlas upload");
        // SAFETY: mapped 256-byte upload buffer.
        unsafe { std::ptr::copy_nonoverlapping(tlas_mem.as_ptr(), tlas_ptr, 256) };

        let tlas_va = mirror
            .build_tlas_from_gpu(&list2, &tlas_src, 0, 1, true)
            .expect("TLAS build after compaction");

        let root_params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 0,
                        RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: u32::from(victory_shader::emit::SLOT_TLAS),
                        RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 0,
                        RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: root_params.len() as u32,
            pParameters: root_params.as_ptr(),
            ..Default::default()
        };
        let mut rs_blob = None;
        // SAFETY: valid root signature description.
        unsafe {
            D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None)
                .expect("serialize root sig");
        }
        let rs_blob = rs_blob.unwrap();
        let dxil = victory_shader::emit::rayquery::build_probe_shader();
        // SAFETY: valid root sig + DXIL.
        let (root_sig, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let rs_bytes = std::slice::from_raw_parts(rs_blob.GetBufferPointer().cast::<u8>(), rs_blob.GetBufferSize());
            let rs: ID3D12RootSignature = host.device.CreateRootSignature(0, rs_bytes).expect("root sig");
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&rs),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: dxil.as_ptr().cast(),
                        BytecodeLength: dxil.len(),
                    },
                    ..Default::default()
                })
                .expect("RayQuery PSO");
            (rs, pso)
        };
        let (ray_buf, ray_ptr) = host.upload_buffer(256).expect("ray upload");
        let (out_buf, out_ptr) = host.shared_buffer(256).expect("out shared");
        let ray: [f32; 8] = [-0.25, -0.25, 0.0, 0.001, 0.0, 0.0, 1.0, 100.0];
        // SAFETY: mapped 256-byte buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(ray.as_ptr().cast::<u8>(), ray_ptr, 32);
            std::ptr::write_bytes(out_ptr, 0, 32);
            list2.list.SetComputeRootSignature(&root_sig);
            list2.list.SetPipelineState(&pso);
            list2.list.SetComputeRootShaderResourceView(0, ray_buf.GetGPUVirtualAddress());
            list2.list.SetComputeRootShaderResourceView(1, tlas_va);
            list2.list.SetComputeRootUnorderedAccessView(2, out_buf.GetGPUVirtualAddress());
            list2.list.Dispatch(1, 1, 1);
        }
        list2.keep(&ray_buf);
        list2.keep(&out_buf);
        list2.close();
        host.execute(&[&list2]);
        // SAFETY: execution finished; readback mapped.
        unsafe {
            assert!(host.device.GetDeviceRemovedReason().is_ok());
            let words = std::slice::from_raw_parts(out_ptr.cast::<u32>(), 8);
            assert_eq!(words[0], 1, "compacted BLAS must still produce COMMITTED_TRIANGLE_HIT (1), got {words:?}");
            let t = f32::from_bits(words[1]);
            assert!((t - 3.0).abs() < 1e-4, "expected t=3.0 after compaction, got {t}");
            assert_eq!(words[4], 88, "expected instance_id=88");
            assert_eq!(
                words[7], 1,
                "expected inst_contrib == inst_node_64 (64 >> 6 == 1), got {words:?}"
            );
        }
    }

    /// Verifies that builder UAV filtering rejects unknown scratch/work-queue
    /// addresses and immutable static packed BLASes while allowing live
    /// TLAS-referenced dynamic BLASes.
    #[test]
    fn builder_filter_rejects_scratch_and_static_accepts_dynamic() {
        let scratch: u64 = 0xE_6252_0100;
        let dyn_blas: u64 = 0xD_7000_0200;
        let static_blas: u64 = 0xD_8000_0300;
        {
            let mut tr = TLAS_REFERENCED.lock().unwrap_or_else(|e| e.into_inner());
            let set = tr.get_or_insert_with(HashSet::new);
            set.remove(&scratch);
            set.insert(dyn_blas);
            set.insert(static_blas);
        }
        {
            let mut sp = STATIC_PACKED.lock().unwrap_or_else(|e| e.into_inner());
            let set = sp.get_or_insert_with(HashSet::new);
            set.remove(&dyn_blas);
            set.insert(static_blas);
        }
        assert!(!is_known_dynamic_blas(scratch), "scratch UAV must be rejected");
        assert!(!is_known_dynamic_blas(static_blas), "static packed BLAS must not rebuild on builder UAV");
        assert!(is_known_dynamic_blas(dyn_blas), "TLAS-referenced dynamic BLAS must be accepted");
    }
}
