//! Hardware DXR 1.1 raytracing support (`ID3D12Device5` /
//! `ID3D12GraphicsCommandList4`) and RDNA2 BVH4 → PC DXR BLAS/TLAS bridge.
//!
//! Provides:
//! 1. Cached host `D3D12_RAYTRACING_TIER` detection (`VICTORY_DXR=0` disables).
//! 2. Direct D3D12.X → PC DXR 1.1 acceleration-structure API forwarding
//!    (`prebuild_info`, `build_as`, `copy_as`, `emit_postbuild_info`).
//! 3. `extract_rdna2_bvh4` + `HardwareBvh::build_from_rdna2`, which extracts
//!    watertight triangles directly from AMD GFX10.3/RDNA2 BVH4 nodes
//!    (`victory_shader::bvh`) and builds native hardware PC BLAS + TLAS
//!    acceleration structures for RT-Core execution (`RayQuery` / `TraceRay`).

use std::collections::HashSet;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32_FLOAT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use crate::host::{HostList, host};

pub(crate) mod mirror;

/// Host hardware raytracing tier (`OPTIONS5`), cached once.
#[allow(dead_code)]
pub(crate) fn tier() -> D3D12_RAYTRACING_TIER {
    static TIER: OnceLock<D3D12_RAYTRACING_TIER> = OnceLock::new();
    *TIER.get_or_init(|| {
        if std::env::var_os("VICTORY_DXR").is_some_and(|v| v == "0") {
            return D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
        }
        let Some(host) = host() else {
            return D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
        };
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: plain feature query into our struct.
        let ok = unsafe {
            host.device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS5,
                    (&raw mut o5).cast(),
                    size_of_val(&o5) as u32,
                )
                .is_ok()
        };
        let tier = if ok {
            o5.RaytracingTier
        } else {
            D3D12_RAYTRACING_TIER_NOT_SUPPORTED
        };
        tracing::info!(tier = tier.0, "host DXR raytracing tier");
        tier
    })
}

/// Whether the host GPU supports DXR 1.1 (inline `RayQuery` + hardware BLAS/TLAS).
#[allow(dead_code)]
pub(crate) fn supported() -> bool {
    tier().0 >= D3D12_RAYTRACING_TIER_1_1.0
}

/// Queries `ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo`.
#[allow(dead_code)]
pub(crate) fn prebuild_info(
    desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    out: *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
) -> bool {
    if desc.is_null() || out.is_null() || tier() == D3D12_RAYTRACING_TIER_NOT_SUPPORTED {
        return false;
    }
    let Some(host) = host() else {
        return false;
    };
    let Ok(device5) = host.device.cast::<ID3D12Device5>() else {
        return false;
    };
    // SAFETY: validated non-null pointers from caller; live device5.
    unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(desc, out) };
    true
}

/// Forwards `BuildRaytracingAccelerationStructure` onto `ID3D12GraphicsCommandList4`.
#[allow(dead_code)]
pub(crate) fn build_as(
    list: &HostList,
    desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    postbuild: Option<&[D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC]>,
) -> bool {
    if desc.is_null() || tier() == D3D12_RAYTRACING_TIER_NOT_SUPPORTED {
        return false;
    }
    let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
        return false;
    };
    // SAFETY: open command list4 and validated non-null build descriptor.
    unsafe { list4.BuildRaytracingAccelerationStructure(desc, postbuild) };
    true
}

/// Forwards `CopyRaytracingAccelerationStructure` onto `ID3D12GraphicsCommandList4`.
#[allow(dead_code)]
pub(crate) fn copy_as(
    list: &HostList,
    dst: u64,
    src: u64,
    mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
) -> bool {
    if tier() == D3D12_RAYTRACING_TIER_NOT_SUPPORTED {
        return false;
    }
    let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
        return false;
    };
    // SAFETY: open command list4.
    unsafe { list4.CopyRaytracingAccelerationStructure(dst, src, mode) };
    true
}

/// Forwards `EmitRaytracingAccelerationStructurePostbuildInfo` onto `ID3D12GraphicsCommandList4`.
#[allow(dead_code)]
pub(crate) fn emit_postbuild_info(
    list: &HostList,
    desc: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    sources: &[u64],
) -> bool {
    if desc.is_null() || sources.is_empty() || tier() == D3D12_RAYTRACING_TIER_NOT_SUPPORTED {
        return false;
    }
    let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
        return false;
    };
    // SAFETY: open command list4 and non-null postbuild info desc.
    unsafe { list4.EmitRaytracingAccelerationStructurePostbuildInfo(desc, sources) };
    true
}

/// Extracted triangle vertex list from an RDNA2 BVH4 structure.
#[derive(Debug, Default)]
pub(crate) struct ExtractedTriangles {
    /// Tightly packed triangle vertices (`3 * triangle_count` vertices).
    pub(crate) vertices: Vec<[f32; 3]>,
    /// RDNA2 node pointer for each extracted triangle (maps DXR `PrimitiveIndex`
    /// back to the console BVH triangle node + index).
    #[allow(dead_code)]
    pub(crate) node_pointers: Vec<u32>,
}

/// Walks an AMD RDNA2/GFX10.3 BVH4 structure stored in `memory` (starting at
/// `root_pointer`, using the exact node layout documented in
/// `victory_shader::bvh`) and extracts all watertight triangles for hardware
/// DXR BLAS construction.
#[allow(dead_code)]
pub(crate) fn extract_rdna2_bvh4(memory: &[u8], root_pointer: u32) -> ExtractedTriangles {
    use victory_shader::bvh::{NONE, TRIANGLE_VERTICES};

    let mut out = ExtractedTriangles::default();
    let mut stack = vec![root_pointer];
    let mut visited = HashSet::new();

    let read_u32 = |off: usize| -> Option<u32> {
        let bytes: [u8; 4] = memory.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let read_f32 = |off: usize| -> Option<f32> { read_u32(off).map(f32::from_bits) };

    while let Some(ptr) = stack.pop() {
        if ptr == NONE || !visited.insert(ptr) {
            continue;
        }
        let kind = ptr & 7;
        let byte_off = ((ptr >> 3) as usize) << 6;
        match kind {
            // Triangle node: up to 4 triangles packed into 5 vertices (bytes 0..59)
            // plus the vertex-mapping id dword at byte 60.
            0..=3 => {
                if byte_off + 64 > memory.len() {
                    continue;
                }
                let Some(id_dword) = read_u32(byte_off + 60) else {
                    continue;
                };
                let tri_id = (id_dword >> (kind * 8)) & 0xFF;
                let i = tri_id & 3;
                let j = (tri_id >> 2) & 3;
                let first = (3u32.wrapping_sub(i).wrapping_sub(j)) & 3;
                let verts_idx = TRIANGLE_VERTICES[kind as usize];
                let mut tri = [[0.0f32; 3]; 3];
                let mut ok = true;
                for (slot, &which) in [first, i, j].iter().enumerate() {
                    let Some(&node_v) = verts_idx.get(which as usize) else {
                        ok = false;
                        break;
                    };
                    let v_off = byte_off + node_v as usize * 12;
                    match (read_f32(v_off), read_f32(v_off + 4), read_f32(v_off + 8)) {
                        (Some(x), Some(y), Some(z))
                            if x.is_finite() && y.is_finite() && z.is_finite() =>
                        {
                            tri[slot] = [x, y, z];
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    out.vertices.extend_from_slice(&tri);
                    out.node_pointers.push(ptr);
                }
            }
            // Box node (kind 4: 64-byte FP16 boxes; kind 5: 128-byte FP32 boxes).
            // First 16 bytes hold the 4 child node pointers.
            4 | 5 => {
                let node_size = if kind == 5 { 128 } else { 64 };
                if byte_off + node_size > memory.len() {
                    continue;
                }
                for child_idx in (0..4).rev() {
                    if let Some(child) = read_u32(byte_off + child_idx * 4)
                        && child != NONE
                    {
                        stack.push(child);
                    }
                }
            }
            // Instance / procedural nodes (kinds 6, 7): skip in BLAS extraction.
            _ => {}
        }
    }
    out
}

/// Hardware PC DXR 1.1 acceleration structure pair (BLAS + TLAS) built from
/// extracted RDNA2 BVH4 geometry.
#[allow(dead_code)]
pub(crate) struct HardwareBvh {
    pub(crate) blas: ID3D12Resource,
    pub(crate) tlas: ID3D12Resource,
    pub(crate) blas_va: u64,
    pub(crate) tlas_va: u64,
    pub(crate) triangle_count: u32,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HardwareBvh {}
// SAFETY: as above.
unsafe impl Sync for HardwareBvh {}

impl HardwareBvh {
    /// Builds a hardware PC DXR BLAS + single-instance TLAS from `triangles`
    /// on `list` (`ID3D12GraphicsCommandList4`). Keeps intermediate upload and
    /// scratch buffers alive on `list` until reset.
    #[allow(dead_code)]
    pub(crate) fn build(
        device: &ID3D12Device,
        list: &HostList,
        triangles: &ExtractedTriangles,
    ) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let list4: ID3D12GraphicsCommandList4 = list.list.cast()?;
        let vertex_count = triangles.vertices.len() as u32;
        if vertex_count < 3 {
            return Err(windows::core::Error::empty());
        }
        let make_buf = |heap_type, size: u64, flags, state| -> windows::core::Result<ID3D12Resource> {
            let hp = D3D12_HEAP_PROPERTIES {
                Type: heap_type,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut r = None;
            // SAFETY: valid buffer creation parameters.
            unsafe {
                device.CreateCommittedResource(
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &rd,
                    state,
                    None,
                    &mut r,
                )?;
            }
            r.ok_or_else(windows::core::Error::empty)
        };

        let vb_bytes = (triangles.vertices.len() * size_of::<[f32; 3]>()) as u64;
        let vb = make_buf(
            D3D12_HEAP_TYPE_UPLOAD,
            vb_bytes,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        // SAFETY: mapping upload buffer of `vb_bytes`.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            vb.Map(0, None, Some(&mut ptr))?;
            std::ptr::copy_nonoverlapping(
                triangles.vertices.as_ptr().cast::<u8>(),
                ptr.cast::<u8>(),
                vb_bytes as usize,
            );
            vb.Unmap(0, None);
        }

        // SAFETY: live upload buffer.
        let vb_va = unsafe { vb.GetGPUVirtualAddress() };
        let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: vertex_count,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: vb_va,
                        StrideInBytes: size_of::<[f32; 3]>() as u64,
                    },
                },
            },
        };
        let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: &geom,
            },
        };
        let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid prebuild query.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_info) };

        let blas = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            blas_info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        // SAFETY: live resource.
        let blas_va = unsafe { blas.GetGPUVirtualAddress() };

        // Single identity-transform instance pointing to our BLAS.
        let mut instance = D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
            ],
            _bitfield1: 0xFF00_0000, // InstanceID = 0, InstanceMask = 0xFF
            _bitfield2: 0,
            AccelerationStructure: blas_va,
        };
        let inst_buf = make_buf(
            D3D12_HEAP_TYPE_UPLOAD,
            size_of::<D3D12_RAYTRACING_INSTANCE_DESC>() as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        // SAFETY: copy single instance desc into upload buffer.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            inst_buf.Map(0, None, Some(&mut ptr))?;
            std::ptr::copy_nonoverlapping(
                (&raw const instance).cast::<u8>(),
                ptr.cast::<u8>(),
                size_of::<D3D12_RAYTRACING_INSTANCE_DESC>(),
            );
            inst_buf.Unmap(0, None);
        }
        let _ = &mut instance;
        // SAFETY: live upload buffer.
        let inst_va = unsafe { inst_buf.GetGPUVirtualAddress() };

        let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: inst_va,
            },
        };
        let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid prebuild query.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut tlas_info) };

        let tlas = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            tlas_info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        // SAFETY: live resource.
        let tlas_va = unsafe { tlas.GetGPUVirtualAddress() };

        let scratch_bytes = blas_info
            .ScratchDataSizeInBytes
            .max(tlas_info.ScratchDataSizeInBytes);
        let scratch = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            scratch_bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        // SAFETY: live scratch buffer.
        let scratch_va = unsafe { scratch.GetGPUVirtualAddress() };

        let blas_build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: blas_va,
            Inputs: blas_inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_va,
        };
        let tlas_build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: tlas_va,
            Inputs: tlas_inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_va,
        };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(&blas) },
                }),
            },
        };

        // SAFETY: open list4; all buffers live and kept on `list` until reset.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(&blas_build, None);
            list.list.ResourceBarrier(&[uav_barrier]);
            list4.BuildRaytracingAccelerationStructure(&tlas_build, None);
        }
        list.keep(&vb);
        list.keep(&inst_buf);
        list.keep(&scratch);
        list.keep(&blas);
        list.keep(&tlas);
    
        Ok(Self {
            blas,
            tlas,
            blas_va,
            tlas_va,
            triangle_count: vertex_count / 3,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encodes a minimal valid RDNA2 BVH4 tree: a 128-byte FP32 box node at
    /// offset 0 pointing to two triangles in a 64-byte triangle node at offset 128.
    fn sample_rdna2_bvh4() -> Vec<u8> {
        let mut mem = vec![0u8; 256];
        // Box node at byte 0 (kind = 5): two triangle children (kind 0 and 1 at byte 128 = ptr (2 << 3) | k).
        let tri0_ptr = (2u32 << 3) | 0;
        let tri1_ptr = (2u32 << 3) | 1;
        let none = victory_shader::bvh::NONE;
        for (i, w) in [tri0_ptr, tri1_ptr, none, none].iter().enumerate() {
            mem[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        // Triangle node at byte 128: 5 vertices (v0..v4) + id dword at byte 128+60.
        let verts: [[f32; 3]; 5] = [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [2.0, 0.0, 1.0],
        ];
        for (vi, v) in verts.iter().enumerate() {
            for (c, &f) in v.iter().enumerate() {
                let off = 128 + vi * 12 + c * 4;
                mem[off..off + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        // id dword: i=1, j=2 => first=0 for both triangle 0 and triangle 1.
        let id_byte = 1u32 | (2u32 << 2);
        let id_dword = id_byte | (id_byte << 8);
        mem[128 + 60..128 + 64].copy_from_slice(&id_dword.to_le_bytes());
        mem
    }

    #[test]
    fn rdna2_bvh4_extraction_matches_reference_triangles() {
        let mem = sample_rdna2_bvh4();
        let extracted = extract_rdna2_bvh4(&mem, 5); // root at offset 0, kind 5
        assert_eq!(extracted.vertices.len(), 6, "two triangles = 6 vertices");
        assert_eq!(extracted.node_pointers, [16, 17]);
        // Triangle 0 uses TRIANGLE_VERTICES[0] = [0, 1, 2].
        assert_eq!(extracted.vertices[0], [0.0, 0.0, 1.0]);
        assert_eq!(extracted.vertices[1], [1.0, 0.0, 1.0]);
        assert_eq!(extracted.vertices[2], [0.0, 1.0, 1.0]);
        // Triangle 1 uses TRIANGLE_VERTICES[1] = [1, 3, 2].
        assert_eq!(extracted.vertices[3], [1.0, 0.0, 1.0]);
        assert_eq!(extracted.vertices[4], [1.0, 1.0, 1.0]);
        assert_eq!(extracted.vertices[5], [0.0, 1.0, 1.0]);
    }

    #[test]
    fn host_dxr_builds_hardware_blas_and_tlas_from_rdna2_bvh4() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if tier() == D3D12_RAYTRACING_TIER_NOT_SUPPORTED {
            return;
        }
        let mem = sample_rdna2_bvh4();
        let extracted = extract_rdna2_bvh4(&mem, 5);
        let list = host.new_list().expect("host list");
        let built = HardwareBvh::build(&host.device, &list, &extracted).expect("DXR BLAS/TLAS build");
        assert_eq!(built.triangle_count, 2);
        assert_ne!(built.blas_va, 0);
        assert_ne!(built.tlas_va, 0);
        list.close();
        host.execute(&[&list]);
        // SAFETY: plain device removal check after GPU execution.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
