//! Phase 7e SHR-L1 compute kernel library: precompiled DXIL pipelines loaded
//! from `crates/victory-gpu/kernels/*.dxil` (rebuilt via `build-kernels.ps1`).

use windows::Win32::Graphics::Direct3D12::*;

pub(crate) const REDUCE_ANY_U32_DXIL: &[u8] = include_bytes!("../kernels/reduce_any_u32.dxil");
pub(crate) const REDUCE_SUM_U32_DXIL: &[u8] = include_bytes!("../kernels/reduce_sum_u32.dxil");
pub(crate) const COMPACT_VISIBILITY_DXIL: &[u8] =
    include_bytes!("../kernels/compact_visibility.dxil");
pub(crate) const APPLY_PATCHES_DXIL: &[u8] =
    include_bytes!("../kernels/apply_patches.dxil");
pub(crate) const DETILE_2D_DXIL: &[u8] =
    include_bytes!("../kernels/detile_2d.dxil");

/// Maximum workgroups per dimension allowed by D3D12 (prevents dispatch truncation).
pub(crate) const MAX_GROUPS_X: u32 = 65_535;
pub(crate) const GROUP_SIZE: u32 = 256;

/// Precompiled compute PSO + its embedded root signature.
#[allow(dead_code)]
pub(crate) struct CompiledKernel {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}

impl CompiledKernel {
    #[allow(dead_code)]
    pub(crate) fn new(device: &ID3D12Device, dxil: &[u8]) -> windows::core::Result<Self> {
        // SAFETY: `dxil` is a validated `cs_6_0` shader with an embedded `[RootSignature]`.
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, dxil)? };
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            },
            ..Default::default()
        };
        // SAFETY: `desc` points to `dxil` and `root` which outlive the call.
        let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&desc)? };
        let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
        Ok(Self { root, pso })
    }
}

/// Precompiled Phase 7e SHR-L1 kernel set + GPU compute texture detiler.
#[allow(dead_code)]
pub(crate) struct KernelLibrary {
    pub(crate) reduce_any_u32: CompiledKernel,
    pub(crate) reduce_sum_u32: CompiledKernel,
    pub(crate) compact_visibility: CompiledKernel,
    pub(crate) apply_patches: CompiledKernel,
    pub(crate) detile_2d: CompiledKernel,
}

impl KernelLibrary {
    #[allow(dead_code)]
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        Ok(Self {
            reduce_any_u32: CompiledKernel::new(device, REDUCE_ANY_U32_DXIL)?,
            reduce_sum_u32: CompiledKernel::new(device, REDUCE_SUM_U32_DXIL)?,
            compact_visibility: CompiledKernel::new(device, COMPACT_VISIBILITY_DXIL)?,
            apply_patches: CompiledKernel::new(device, APPLY_PATCHES_DXIL)?,
            detile_2d: CompiledKernel::new(device, DETILE_2D_DXIL)?,
        })
    }
}

/// Root-constant parameters for `detile_2d.dxil` (12 × u32, matching `cbuffer DetileParams`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct Detile2dParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) block_w: u32,
    pub(crate) block_h: u32,
    pub(crate) pitch_blocks: u32,
    pub(crate) block_log2: u32,
    pub(crate) tail_x: u32,
    pub(crate) tail_y: u32,
    pub(crate) mip_base: u32,
    pub(crate) dst_row_pitch: u32,
    pub(crate) element_bytes: u32,
    pub(crate) z_pat: u32,
}

impl Detile2dParams {
    /// Builds `Detile2dParams` and threadgroup dispatch `(gx, gy)` for a 2D / 2D-array
    /// subresource `(mip, slice)` of `layout`, or `None` if unsupported (e.g. linear,
    /// thick 3D, or MSAA).
    #[allow(dead_code)]
    pub(crate) fn for_subresource(
        layout: &victory_formats::texture::Layout,
        mip: u32,
        slice: u32,
        dst_row_pitch: u32,
    ) -> Option<(Self, u32, u32)> {
        if layout.thick
            || layout.desc.dimension == victory_formats::texture::Dimension::Tex3d
            || layout.desc.samples != 1
            || layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR
            || !layout.addressable()
        {
            return None;
        }
        let m = layout.mips.get(mip as usize)?;
        let (pat_x, pat_y, pat_z) = layout.pattern();
        if pat_x.is_empty() || pat_y.is_empty() {
            return None;
        }
        let elem = layout.desc.element_bytes;
        if !matches!(elem, 1 | 2 | 4 | 8 | 16) {
            return None;
        }
        let mip_base_u64 = u64::from(slice)
            .checked_mul(layout.slice_size)?
            .checked_add(m.offset)?;
        let mip_base = u32::try_from(mip_base_u64).ok()?;
        let [block_w, block_h, _] = layout.block;
        let pitch_blocks = m.pitch / block_w;
        let block_log2 = layout.alignment.trailing_zeros();
        let (tail_x, tail_y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
        let z_pat = pat_z.first().copied().unwrap_or(0);
        let threads_x = match elem {
            1 => m.width.div_ceil(4),
            2 => m.width.div_ceil(2),
            _ => m.width,
        };
        let gx = threads_x.div_ceil(16).max(1);
        let gy = m.height.div_ceil(16).max(1);
        Some((
            Self {
                width: m.width,
                height: m.height,
                block_w,
                block_h,
                pitch_blocks,
                block_log2,
                tail_x,
                tail_y,
                mip_base,
                dst_row_pitch,
                element_bytes: elem,
                z_pat,
            },
            gx,
            gy,
        ))
    }
}

/// Compute safe dispatch group count and stride-threads for grid-stride kernels.
#[allow(dead_code)]
pub(crate) fn grid_stride_dispatch(elements: u32) -> (u32, u32) {
    if elements == 0 {
        return (1, GROUP_SIZE);
    }
    let groups = elements.div_ceil(GROUP_SIZE).min(MAX_GROUPS_X);
    (groups, groups.saturating_mul(GROUP_SIZE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct ObjectRecord {
        index_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct DrawIndexedArgs {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    }

    fn make_buffer(
        device: &ID3D12Device,
        heap_type: D3D12_HEAP_TYPE,
        bytes: u64,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: standard committed buffer creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
                .unwrap();
        }
        res.unwrap()
    }

    fn write_upload<T: Copy>(res: &ID3D12Resource, data: &[T]) {
        if data.is_empty() {
            return;
        }
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: upload heap buffer is CPU-mappable for writing.
        unsafe {
            res.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), ptr.cast::<u8>(), std::mem::size_of_val(data));
            res.Unmap(0, None);
        }
    }

    fn read_readback<T: Copy + Default>(res: &ID3D12Resource, count: usize) -> Vec<T> {
        let mut out = vec![T::default(); count];
        if count == 0 {
            return out;
        }
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: readback heap buffer is CPU-mappable for reading after fence completion.
        unsafe {
            res.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(out.as_slice()));
            res.Unmap(0, None);
        }
        out
    }

    struct TestGpu {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        alloc: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        event: windows::Win32::Foundation::HANDLE,
        fence_val: u64,
        lib: KernelLibrary,
    }

    impl TestGpu {
        fn new() -> Option<Self> {
            let host = crate::host::host()?;
            let device = host.device.clone();
            let lib = KernelLibrary::new(&device).unwrap();
            // SAFETY: standalone D3D12 test queue/list/fence.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .unwrap();
                let alloc: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                list.Close().unwrap();
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                let event = CreateEventW(None, false, false, None).unwrap();
                Some(Self { device, queue, alloc, list, fence, event, fence_val: 0, lib })
            }
        }

        fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList, &KernelLibrary)) {
            // SAFETY: allocator/list are idle between synchronous test submissions.
            unsafe {
                self.alloc.Reset().unwrap();
                self.list.Reset(&self.alloc, None).unwrap();
                record(&self.list, &self.lib);
                self.list.Close().unwrap();
                self.queue
                    .ExecuteCommandLists(&[Some(self.list.cast::<ID3D12CommandList>().unwrap())]);
                self.fence_val += 1;
                self.queue.Signal(&self.fence, self.fence_val).unwrap();
                self.fence.SetEventOnCompletion(self.fence_val, self.event).unwrap();
                WaitForSingleObject(self.event, INFINITE);
            }
        }
    }

    impl Drop for TestGpu {
        fn drop(&mut self) {
            // SAFETY: owned Win32 event handle.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }

    #[test]
    fn gpu_diff_reduce_any_and_sum_u32() {
        let Some(mut gpu) = TestGpu::new() else { return };
        let sizes = [0usize, 1, 255, 256, 257, 4096, 65_536, 262_144];
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let next = |s: &mut u64| -> u32 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s as u32
        };

        for &n in &sizes {
            let mut cases: Vec<Vec<u32>> = vec![vec![0u32; n]];
            if n > 0 {
                let mut last_only = vec![0u32; n];
                last_only[n - 1] = 1;
                cases.push(last_only);
                cases.push((0..n).map(|_| next(&mut rng)).collect());
            }
            for input in cases {
                let bytes = (n * 4).max(4) as u64;
                let up_in = make_buffer(
                    &gpu.device,
                    D3D12_HEAP_TYPE_UPLOAD,
                    bytes,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                write_upload(&up_in, &input);
                let up_zero = make_buffer(
                    &gpu.device,
                    D3D12_HEAP_TYPE_UPLOAD,
                    256,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                write_upload(&up_zero, &[0u32; 4]);
                let dev_out = make_buffer(
                    &gpu.device,
                    D3D12_HEAP_TYPE_DEFAULT,
                    256,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let rb_out = make_buffer(
                    &gpu.device,
                    D3D12_HEAP_TYPE_READBACK,
                    256,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );

                // 1) reduce_any_u32
                let (groups, stride) = grid_stride_dispatch(n as u32);
                gpu.run(|list, lib| unsafe {
                    list.CopyBufferRegion(&dev_out, 0, &up_zero, 0, 4);
                    let to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_out.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            }),
                        },
                    };
                    list.ResourceBarrier(&[to_uav]);
                    list.SetComputeRootSignature(&lib.reduce_any_u32.root);
                    list.SetPipelineState(&lib.reduce_any_u32.pso);
                    list.SetComputeRoot32BitConstant(0, n as u32, 0);
                    list.SetComputeRoot32BitConstant(0, stride, 1);
                    list.SetComputeRootShaderResourceView(1, up_in.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(2, dev_out.GetGPUVirtualAddress());
                    list.Dispatch(groups, 1, 1);
                    let to_src = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_out.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            }),
                        },
                    };
                    list.ResourceBarrier(&[to_src]);
                    list.CopyBufferRegion(&rb_out, 0, &dev_out, 0, 4);
                });
                let gpu_any = read_readback::<u32>(&rb_out, 1)[0];
                let cpu_any = u32::from(input.iter().any(|&v| v != 0));
                assert_eq!(gpu_any, cpu_any, "reduce_any_u32 mismatch for n={n}");

                // 2) reduce_sum_u32
                let dev_sum = make_buffer(
                    &gpu.device,
                    D3D12_HEAP_TYPE_DEFAULT,
                    256,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                gpu.run(|list, lib| unsafe {
                    list.CopyBufferRegion(&dev_sum, 0, &up_zero, 0, 4);
                    let to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_sum.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            }),
                        },
                    };
                    list.ResourceBarrier(&[to_uav]);
                    list.SetComputeRootSignature(&lib.reduce_sum_u32.root);
                    list.SetPipelineState(&lib.reduce_sum_u32.pso);
                    list.SetComputeRoot32BitConstant(0, n as u32, 0);
                    list.SetComputeRoot32BitConstant(0, stride, 1);
                    list.SetComputeRootShaderResourceView(1, up_in.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(2, dev_sum.GetGPUVirtualAddress());
                    list.Dispatch(groups, 1, 1);
                    let to_src = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_sum.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            }),
                        },
                    };
                    list.ResourceBarrier(&[to_src]);
                    list.CopyBufferRegion(&rb_out, 0, &dev_sum, 0, 4);
                });
                let gpu_sum = read_readback::<u32>(&rb_out, 1)[0];
                let cpu_sum = input.iter().fold(0u32, |acc, &v| acc.wrapping_add(v));
                assert_eq!(gpu_sum, cpu_sum, "reduce_sum_u32 mismatch for n={n}");
            }
        }
    }

    #[test]
    fn gpu_diff_compact_visibility_preserves_order_and_untouched_tail() {
        let Some(mut gpu) = TestGpu::new() else { return };
        let sentinel = DrawIndexedArgs {
            index_count: 0xDEAD_BEEF,
            instance_count: 0xCAFE_BABE,
            first_index: 0x1122_3344,
            base_vertex: -777,
            first_instance: 0x5566_7788,
        };

        for &n in &[0usize, 1, 255, 257, 4096, 16_384] {
            for &pct in &[0u32, 1, 50, 100] {
                let vis: Vec<u32> = (0..n)
                    .map(|i| u32::from(((i as u32).wrapping_mul(37) % 100) < pct))
                    .collect();
                let objs: Vec<ObjectRecord> = (0..n)
                    .map(|i| ObjectRecord {
                        index_count: 36 + (i as u32 % 12),
                        first_index: (i as u32) * 3,
                        base_vertex: (i as i32) - 500, // negative signed base_vertex
                        first_instance: 100 + (i as u32),
                    })
                    .collect();
                let groups = (n as u32).div_ceil(GROUP_SIZE).max(1);
                let mut block_offsets = vec![0u32; groups as usize];
                let mut running = 0u32;
                for g in 0..groups as usize {
                    block_offsets[g] = running;
                    let start = g * GROUP_SIZE as usize;
                    let end = (start + GROUP_SIZE as usize).min(n);
                    running += vis[start..end].iter().filter(|&&v| v != 0).count() as u32;
                }

                // CPU reference oracle
                let mut cpu_cmds: Vec<DrawIndexedArgs> = Vec::new();
                for i in 0..n {
                    if vis[i] != 0 {
                        cpu_cmds.push(DrawIndexedArgs {
                            index_count: objs[i].index_count,
                            instance_count: 1,
                            first_index: objs[i].first_index,
                            base_vertex: objs[i].base_vertex,
                            first_instance: objs[i].first_instance,
                        });
                    }
                }
                let cap = n + 32; // extra sentinel tail
                let sentinel_init = vec![sentinel; cap];

                let up_vis = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, (n * 4).max(4) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
                let up_obj = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, (n * 16).max(16) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
                let up_off = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, (groups as u64 * 4).max(4), D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
                let up_cmds = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, (cap * 20) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
                write_upload(&up_vis, &vis);
                write_upload(&up_obj, &objs);
                write_upload(&up_off, &block_offsets);
                write_upload(&up_cmds, &sentinel_init);

                let dev_cmds = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, (cap * 20) as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                let dev_cnt = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                let rb_cmds = make_buffer(&gpu.device, D3D12_HEAP_TYPE_READBACK, (cap * 20) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
                let rb_cnt = make_buffer(&gpu.device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

                gpu.run(|list, lib| unsafe {
                    list.CopyBufferRegion(&dev_cmds, 0, &up_cmds, 0, (cap * 20) as u64);
                    let to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_cmds.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            }),
                        },
                    };
                    list.ResourceBarrier(&[to_uav]);
                    list.SetComputeRootSignature(&lib.compact_visibility.root);
                    list.SetPipelineState(&lib.compact_visibility.pso);
                    list.SetComputeRoot32BitConstant(0, n as u32, 0);
                    list.SetComputeRoot32BitConstant(0, cap as u32, 1);
                    list.SetComputeRootShaderResourceView(1, up_vis.GetGPUVirtualAddress());
                    list.SetComputeRootShaderResourceView(2, up_obj.GetGPUVirtualAddress());
                    list.SetComputeRootShaderResourceView(3, up_off.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(4, dev_cmds.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(5, dev_cnt.GetGPUVirtualAddress());
                    list.Dispatch(groups, 1, 1);
                    let barriers = [
                        D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(Some(dev_cmds.clone())),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                }),
                            },
                        },
                        D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(Some(dev_cnt.clone())),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                }),
                            },
                        },
                    ];
                    list.ResourceBarrier(&barriers);
                    list.CopyBufferRegion(&rb_cmds, 0, &dev_cmds, 0, (cap * 20) as u64);
                    list.CopyBufferRegion(&rb_cnt, 0, &dev_cnt, 0, 4);
                });

                let gpu_cnt = read_readback::<u32>(&rb_cnt, 1)[0] as usize;
                assert_eq!(gpu_cnt, cpu_cmds.len(), "count mismatch n={n} pct={pct}");
                let gpu_cmds = read_readback::<DrawIndexedArgs>(&rb_cmds, cap);
                assert_eq!(&gpu_cmds[..gpu_cnt], cpu_cmds.as_slice(), "order/payload mismatch n={n} pct={pct}");
                // Untouched tail check (Phase 7f requirement): every sentinel past gpu_cnt must be intact!
                assert!(
                    gpu_cmds[gpu_cnt..].iter().all(|&c| c == sentinel),
                    "untouched tail corrupted for n={n} pct={pct}"
                );
            }
        }
    }

    /// Phase 7h stand-in GPU island test + benchmark:
    /// - Runs the two-function island (`compact_visibility` + `reduce_any_u32`) on GPU
    ///   with ZERO intermediate GPU->CPU readback and validates a D3D12
    ///   `ExecuteIndirect` command signature with GPU count buffer.
    /// - Verifies a later CPU readback matches the CPU oracle bit-for-bit.
    /// - Benchmarks CPU round-trip (readback + CPU island + upload) vs GPU island
    ///   across 1,024 / 16,384 / 65,536 / 262,144 / 1,048,576 elements.
    #[test]
    fn gpu_phase7h_island_zero_readback_and_benchmark() {
        let Some(mut gpu) = TestGpu::new() else {
            eprintln!("skipping GPU Phase 7h test: no D3D12 adapter");
            return;
        };

        // Create a real D3D12 ExecuteIndirect command signature for DrawIndexedArgs
        // (proving the GPU-written command buffer + count buffer match D3D12 ABI).
        let arg_desc = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
            ..Default::default()
        };
        let sig_desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: std::mem::size_of::<DrawIndexedArgs>() as u32,
            NumArgumentDescs: 1,
            pArgumentDescs: &arg_desc,
            NodeMask: 0,
        };
        let mut cmd_sig: Option<ID3D12CommandSignature> = None;
        unsafe {
            gpu.device
                .CreateCommandSignature(&sig_desc, None, &mut cmd_sig)
                .expect("CreateCommandSignature(DRAW_INDEXED)");
        }
        assert!(cmd_sig.is_some());

        let mut any_gpu_faster = false;
        for &n in &[1_024usize, 16_384, 65_536, 262_144, 1_048_576] {
            let pct = 50u32;
            let vis: Vec<u32> = (0..n)
                .map(|i| u32::from(((i as u32).wrapping_mul(37) % 100) < pct))
                .collect();
            let objs: Vec<ObjectRecord> = (0..n)
                .map(|i| ObjectRecord {
                    index_count: 36 + (i as u32 % 12),
                    first_index: (i as u32) * 3,
                    base_vertex: (i as i32) - 500,
                    first_instance: 100 + (i as u32),
                })
                .collect();
            let groups = (n as u32).div_ceil(GROUP_SIZE).max(1);
            let mut block_offsets = vec![0u32; groups as usize];
            let mut running = 0u32;
            for g in 0..groups as usize {
                block_offsets[g] = running;
                let start = g * GROUP_SIZE as usize;
                let end = (start + GROUP_SIZE as usize).min(n);
                running += vis[start..end].iter().filter(|&&v| v != 0).count() as u32;
            }
            let expected_count = running as usize;
            let expected_any = u32::from(expected_count > 0);

            // Upload GPU-resident source buffers (representing prior GPU pass output).
            let up_vis = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, (n * 4) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_obj = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, (n * 16) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_off = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, (groups as u64 * 4).max(4), D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            write_upload(&up_vis, &vis);
            write_upload(&up_obj, &objs);
            write_upload(&up_off, &block_offsets);

            let dev_vis = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, (n * 4) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let dev_obj = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, (n * 16) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let dev_off = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, (groups as u64 * 4).max(4), D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let dev_cmds = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, (n * 20) as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let dev_cnt = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let dev_any = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            // Seed default heap inputs once (before timing).
            gpu.run(|list, _| unsafe {
                list.CopyBufferRegion(&dev_vis, 0, &up_vis, 0, (n * 4) as u64);
                list.CopyBufferRegion(&dev_obj, 0, &up_obj, 0, (n * 16) as u64);
                list.CopyBufferRegion(&dev_off, 0, &up_off, 0, (groups as u64 * 4).max(4));
                let to_srv = [
                    D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_vis.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            }),
                        },
                    },
                    D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_obj.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            }),
                        },
                    },
                    D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_off.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            }),
                        },
                    },
                ];
                list.ResourceBarrier(&to_srv);
            });

            // 1) Measure GPU-resident island (0 bytes intermediate readback; only 4 bytes `any` readback).
            let rb_any = make_buffer(&gpu.device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let up_zero = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            write_upload(&up_zero, &[0u32]);
            let t_gpu = std::time::Instant::now();
            gpu.run(|list, lib| unsafe {
                // Zero dev_any before reduce_any_u32
                let b0 = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(dev_any.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                        }),
                    },
                };
                list.ResourceBarrier(&[b0]);
                list.CopyBufferRegion(&dev_any, 0, &up_zero, 0, 4);
                let b1 = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(dev_any.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                            StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        }),
                    },
                };
                list.ResourceBarrier(&[b1]);

                // Function 1: compact_visibility (GPU-only output in dev_cmds + dev_cnt)
                list.SetComputeRootSignature(&lib.compact_visibility.root);
                list.SetPipelineState(&lib.compact_visibility.pso);
                list.SetComputeRoot32BitConstant(0, n as u32, 0);
                list.SetComputeRoot32BitConstant(0, n as u32, 1);
                list.SetComputeRootShaderResourceView(1, dev_vis.GetGPUVirtualAddress());
                list.SetComputeRootShaderResourceView(2, dev_obj.GetGPUVirtualAddress());
                list.SetComputeRootShaderResourceView(3, dev_off.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(4, dev_cmds.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(5, dev_cnt.GetGPUVirtualAddress());
                list.Dispatch(groups, 1, 1);

                // Function 2: reduce_any_u32 -> 4-byte GPU->CPU result
                let (any_g, any_stride) = grid_stride_dispatch(n as u32);
                list.SetComputeRootSignature(&lib.reduce_any_u32.root);
                list.SetPipelineState(&lib.reduce_any_u32.pso);
                list.SetComputeRoot32BitConstant(0, n as u32, 0);
                list.SetComputeRoot32BitConstant(0, any_stride, 1);
                list.SetComputeRootShaderResourceView(1, dev_vis.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(2, dev_any.GetGPUVirtualAddress());
                list.Dispatch(any_g, 1, 1);

                let b_any = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(dev_any.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        }),
                    },
                };
                list.ResourceBarrier(&[b_any]);
                list.CopyBufferRegion(&rb_any, 0, &dev_any, 0, 4);
            });
            let gpu_any = read_readback::<u32>(&rb_any, 1)[0];
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(gpu_any, expected_any);

            // 2) Measure CPU round-trip baseline (GPU->CPU readback of vis + CPU compact + CPU->GPU upload of cmds).
            let rb_vis = make_buffer(&gpu.device, D3D12_HEAP_TYPE_READBACK, (n * 4) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let up_cpu_cmds = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, (n * 20) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            let dev_cpu_cmds = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, (n * 20) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let t_cpu = std::time::Instant::now();
            gpu.run(|list, _| unsafe {
                let to_src = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(dev_vis.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        }),
                    },
                };
                list.ResourceBarrier(&[to_src]);
                list.CopyBufferRegion(&rb_vis, 0, &dev_vis, 0, (n * 4) as u64);
            });
            let cpu_vis = read_readback::<u32>(&rb_vis, n);
            let mut cpu_cmds = Vec::with_capacity(expected_count);
            for i in 0..n {
                if cpu_vis[i] != 0 {
                    cpu_cmds.push(DrawIndexedArgs {
                        index_count: objs[i].index_count,
                        instance_count: 1,
                        first_index: objs[i].first_index,
                        base_vertex: objs[i].base_vertex,
                        first_instance: objs[i].first_instance,
                    });
                }
            }
            write_upload(&up_cpu_cmds, &cpu_cmds);
            gpu.run(|list, _| unsafe {
                list.CopyBufferRegion(&dev_cpu_cmds, 0, &up_cpu_cmds, 0, (cpu_cmds.len() * 20) as u64);
            });
            let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
            if gpu_ms < cpu_ms {
                any_gpu_faster = true;
            }
            eprintln!(
                "[Phase 7h] n={n:>7} active=50%: GPU island={gpu_ms:6.3} ms (4 B readback) vs CPU round-trip={cpu_ms:6.3} ms ({} KiB readback + {} KiB upload)",
                (n * 4) / 1024,
                (cpu_cmds.len() * 20) / 1024,
            );

            // 3) Later CPU readback of GPU-authoritative output must match CPU oracle bit-for-bit.
            let rb_cmds = make_buffer(&gpu.device, D3D12_HEAP_TYPE_READBACK, (n * 20) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_cnt = make_buffer(&gpu.device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            gpu.run(|list, _| unsafe {
                let to_src = [
                    D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_cmds.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            }),
                        },
                    },
                    D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_cnt.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            }),
                        },
                    },
                ];
                list.ResourceBarrier(&to_src);
                list.CopyBufferRegion(&rb_cmds, 0, &dev_cmds, 0, (n * 20) as u64);
                list.CopyBufferRegion(&rb_cnt, 0, &dev_cnt, 0, 4);
            });
            let late_cnt = read_readback::<u32>(&rb_cnt, 1)[0] as usize;
            assert_eq!(late_cnt, cpu_cmds.len());
            let late_cmds = read_readback::<DrawIndexedArgs>(&rb_cmds, late_cnt);
            assert_eq!(late_cmds, cpu_cmds);
        }
        assert!(any_gpu_faster, "expected GPU island to beat CPU round-trip on at least one workload size");
    }

    /// Phase 4 DMC live GPU differential test for `apply_patches.hlsl`:
    /// verifies aligned, unaligned, sub-dword (1-3 byte), and generation-ordered
    /// overlapping CPU partial-write patches applied directly onto a GPU buffer.
    #[test]
    fn gpu_diff_apply_patches_aligned_unaligned_and_overlapping() {
        let Some(mut gpu) = TestGpu::new() else {
            eprintln!("skipping GPU apply_patches test: no D3D12 adapter");
            return;
        };

        let dst_size = 4096usize;
        let initial: Vec<u8> = (0..dst_size).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let mut cpu_dst = initial.clone();

        // Pack diverse patches into one small upload ring buffer:
        // (dst_offset, payload)
        let patches: Vec<(usize, Vec<u8>)> = vec![
            (0, vec![0xAA; 16]),                           // aligned 16-byte SIMD store
            (1, vec![0x11, 0x22]),                         // unaligned 2-byte interior word
            (3, vec![0x33, 0x44, 0x55, 0x66, 0x77]),       // unaligned crossing 2 words
            (64, (0..257).map(|i| (i ^ 0x5A) as u8).collect()), // non-multiple-of-4 bulk
            (70, vec![0xFE, 0xED, 0xFA, 0xCE, 0x99]),      // overlapping later generation
            (dst_size - 3, vec![0xDE, 0xAD, 0xBE]),        // exact tail boundary
        ];

        let mut ring = Vec::<u8>::new();
        let mut descs = Vec::<(u32, u32, u32)>::new();
        for (dst_off, bytes) in &patches {
            let data_off = ring.len() as u32;
            ring.extend_from_slice(bytes);
            descs.push((*dst_off as u32, data_off, bytes.len() as u32));
            cpu_dst[*dst_off..*dst_off + bytes.len()].copy_from_slice(bytes);
        }
        // Pad ring to 4-byte multiple for ByteAddressBuffer reads.
        while ring.len() % 4 != 0 {
            ring.push(0);
        }

        let up_init = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, dst_size as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let up_ring = make_buffer(&gpu.device, D3D12_HEAP_TYPE_UPLOAD, ring.len().max(256) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        write_upload(&up_init, &initial);
        write_upload(&up_ring, &ring);

        let dev_dst = make_buffer(&gpu.device, D3D12_HEAP_TYPE_DEFAULT, dst_size as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        let rb_dst = make_buffer(&gpu.device, D3D12_HEAP_TYPE_READBACK, dst_size as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        gpu.run(|list, lib| unsafe {
            list.CopyBufferRegion(&dev_dst, 0, &up_init, 0, dst_size as u64);
            let to_uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(dev_dst.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            };
            list.ResourceBarrier(&[to_uav]);

            list.SetComputeRootSignature(&lib.apply_patches.root);
            list.SetPipelineState(&lib.apply_patches.pso);
            list.SetComputeRootShaderResourceView(1, up_ring.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, dev_dst.GetGPUVirtualAddress());

            for &(dst_off, data_off, len) in &descs {
                list.SetComputeRoot32BitConstant(0, dst_off, 0);
                list.SetComputeRoot32BitConstant(0, data_off, 1);
                list.SetComputeRoot32BitConstant(0, len, 2);
                list.SetComputeRoot32BitConstant(0, dst_size as u32, 3);
                let words = ((dst_off + len - 1) >> 2) - (dst_off >> 2) + 1;
                let (groups, _) = grid_stride_dispatch(words);
                list.Dispatch(groups, 1, 1);
                // UAV barrier preserves generation ordering across overlapping patches.
                let uav = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(dev_dst.clone())),
                        }),
                    },
                };
                list.ResourceBarrier(&[uav]);
            }

            let to_src = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(dev_dst.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            list.ResourceBarrier(&[to_src]);
            list.CopyBufferRegion(&rb_dst, 0, &dev_dst, 0, dst_size as u64);
        });

        let gpu_dst = read_readback::<u8>(&rb_dst, dst_size);
        assert_eq!(gpu_dst, cpu_dst, "GPU apply_patches output diverged from CPU reference");
    }

    #[test]
    fn gpu_detile_2d_matches_cpu_reference_across_element_sizes_and_mips() {
        let Some(mut gpu) = TestGpu::new() else {
            return;
        };
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

        // Test all 5 element sizes: R8 (1B), R16 (2B), RGBA8 (4B), BC1 (8B), BC7 (16B)
        // across both SW_64KB_S and SW_64KB_D including mip-0 and mip-tail levels.
        for &(elem_bytes, swizzle, w, h, mips) in &[
            (16u32, Swizzle::SW_64KB_S, 128u32, 96u32, 6u32),
            (8u32, Swizzle::SW_64KB_D, 128u32, 128u32, 6u32),
            (4u32, Swizzle::SW_64KB_S, 160u32, 96u32, 6u32),
            (2u32, Swizzle::SW_64KB_S, 130u32, 65u32, 5u32),
            (1u32, Swizzle::SW_64KB_S, 131u32, 67u32, 5u32),
        ] {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth: 2,
                mips,
                samples: 1,
                element_bytes: elem_bytes,
                block: 1,
                swizzle,
            })
            .expect("valid layout");

            // Deterministic pseudo-random tiled source bytes.
            let mut tiled = vec![0u8; layout.size as usize];
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(elem_bytes);
            for b in &mut tiled {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (seed >> 56) as u8;
            }

            let (pat_x, pat_y, _) = layout.pattern();
            let mut pat_xy: Vec<u32> = Vec::with_capacity(pat_x.len() + pat_y.len());
            pat_xy.extend_from_slice(pat_x);
            pat_xy.extend_from_slice(pat_y);

            let up_tiled = make_buffer(
                &gpu.device,
                D3D12_HEAP_TYPE_UPLOAD,
                tiled.len().max(256) as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let up_pat = make_buffer(
                &gpu.device,
                D3D12_HEAP_TYPE_UPLOAD,
                (pat_xy.len() * 4).max(256) as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            write_upload(&up_tiled, &tiled);
            write_upload(&up_pat, &pat_xy);

            // Verify both slice 0 (mip 0 + tail mip) and slice 1 (mip 0).
            for &(slice, mip) in &[(0u32, 0u32), (0u32, mips - 1), (1u32, 0u32)] {
                let m = &layout.mips[mip as usize];
                let row_pitch = (m.width * elem_bytes).next_multiple_of(256);
                let dst_bytes = (row_pitch * m.height) as usize;

                let mut cpu_linear = vec![0u8; dst_bytes];
                layout
                    .detile(&tiled, mip, slice, &mut cpu_linear, row_pitch as usize, dst_bytes)
                    .expect("cpu detile");

                let (params, gx, gy) =
                    Detile2dParams::for_subresource(&layout, mip, slice, row_pitch)
                        .expect("detile params");

                let dev_dst = make_buffer(
                    &gpu.device,
                    D3D12_HEAP_TYPE_DEFAULT,
                    dst_bytes.max(256) as u64,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let rb_dst = make_buffer(
                    &gpu.device,
                    D3D12_HEAP_TYPE_READBACK,
                    dst_bytes.max(256) as u64,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );

                gpu.run(|list, lib| unsafe {
                    list.SetComputeRootSignature(&lib.detile_2d.root);
                    list.SetPipelineState(&lib.detile_2d.pso);
                    list.SetComputeRoot32BitConstants(
                        0,
                        12,
                        (&raw const params).cast(),
                        0,
                    );
                    list.SetComputeRootShaderResourceView(1, up_tiled.GetGPUVirtualAddress());
                    list.SetComputeRootShaderResourceView(2, up_pat.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(3, dev_dst.GetGPUVirtualAddress());
                    list.Dispatch(gx, gy, 1);

                    let to_src = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(dev_dst.clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                            }),
                        },
                    };
                    list.ResourceBarrier(&[to_src]);
                    list.CopyBufferRegion(&rb_dst, 0, &dev_dst, 0, dst_bytes as u64);
                });

                let gpu_linear = read_readback::<u8>(&rb_dst, dst_bytes);
                let active_row = (m.width * elem_bytes) as usize;
                for y in 0..m.height as usize {
                    let row_start = y * row_pitch as usize;
                    assert_eq!(
                        &gpu_linear[row_start..row_start + active_row],
                        &cpu_linear[row_start..row_start + active_row],
                        "GPU detile_2d diverged on elem={elem_bytes} slice={slice} mip={mip} row={y}"
                    );
                }
            }
        }
    }
}
