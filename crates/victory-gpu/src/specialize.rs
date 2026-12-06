//! Phase 3 — Guarded Runtime Specialization (`VICTORY_SPECIALIZE=1`, OFF by default).
//!
//! Observes CPU-known `RootType::Constants` dwords on compute dispatches (zero CPU
//! readbacks). When one or more constant dwords remain invariant across
//! `OBSERVE_DISPATCHES` dispatches of a compute pipeline, a background worker
//! re-translates the shader with those constants folded through `victory-shader`'s
//! SSA optimizer (`FOLD` + `FACTS` + `prune` + `DEAD`), builds a specialized
//! `ID3D12PipelineState` sharing the generic pipeline's `ID3D12RootSignature`, and
//! publishes it behind a fast per-dispatch guard. Any dispatch whose constants differ
//! falls back transparently to the generic pipeline.

#![cfg(windows)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, mpsc};

use victory_shader::RootType;
use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;
use crate::pipeline::host::HostPipeline;

/// Dispatches observed before deciding which `RootType::Constants` dwords are stable.
const OBSERVE_DISPATCHES: u32 = 64;
/// Maximum number of `RootType::Constants` dwords tracked per pipeline.
const MAX_TRACKED_CONSTS: usize = 32;

/// Whether Phase 3 guarded runtime specialization is enabled (`VICTORY_SPECIALIZE=1`).
/// Strictly OFF by default.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPECIALIZE").is_some_and(|v| v == "1"))
}

/// Whether graphics pixel-shader specialization is enabled alongside compute
/// specialization (`VICTORY_SPECIALIZE_PS=0` disables; ON by default when
/// `VICTORY_SPECIALIZE=1`).
pub(crate) fn ps_on() -> bool {
    on() && crate::toggled!("VICTORY_SPECIALIZE_PS")
}

/// Whether persistent disk caching of specialized DXIL + guard keys is enabled
/// (`VICTORY_SPECIALIZE_CACHE=0` disables; ON by default when `VICTORY_SPECIALIZE=1`).
fn cache_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPECIALIZE_CACHE").is_none_or(|v| v != "0"))
}

const SPEC_MAGIC: &[u8; 4] = b"VSP1";

struct CachedSpec {
    total_consts: usize,
    overrides: Vec<(u8, u32, u32)>,
    dxil: Vec<u8>,
}

fn encode_spec(
    translation: &[u8; 32],
    total_consts: usize,
    overrides: &[(u8, u32, u32)],
    dxil: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 32 + 4 + 4 + overrides.len() * 9 + 4 + dxil.len());
    out.extend_from_slice(SPEC_MAGIC);
    out.extend_from_slice(translation);
    out.extend_from_slice(&(total_consts as u32).to_le_bytes());
    out.extend_from_slice(&(overrides.len() as u32).to_le_bytes());
    for &(slot, dword, val) in overrides {
        out.push(slot);
        out.extend_from_slice(&dword.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    out.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
    out.extend_from_slice(dxil);
    out
}

fn decode_spec(bytes: &[u8], expected_translation: &[u8; 32]) -> Option<CachedSpec> {
    if bytes.len() < 4 + 32 + 8 + 4 || &bytes[0..4] != SPEC_MAGIC {
        return None;
    }
    if &bytes[4..36] != expected_translation {
        return None;
    }
    let total_consts = u32::from_le_bytes(bytes[36..40].try_into().ok()?) as usize;
    let count = u32::from_le_bytes(bytes[40..44].try_into().ok()?) as usize;
    if count == 0 || count > MAX_TRACKED_CONSTS {
        return None;
    }
    let mut pos = 44usize;
    let overrides_end = pos.checked_add(count.checked_mul(9)?)?;
    if overrides_end.checked_add(4)? > bytes.len() {
        return None;
    }
    let mut overrides = Vec::with_capacity(count);
    for _ in 0..count {
        let slot = bytes[pos];
        let dword = u32::from_le_bytes(bytes[pos + 1..pos + 5].try_into().ok()?);
        let val = u32::from_le_bytes(bytes[pos + 5..pos + 9].try_into().ok()?);
        overrides.push((slot, dword, val));
        pos += 9;
    }
    let dxil_len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().ok()?) as usize;
    pos += 4;
    if dxil_len == 0 || pos.checked_add(dxil_len)? != bytes.len() {
        return None;
    }
    Some(CachedSpec {
        total_consts,
        overrides,
        dxil: bytes[pos..pos + dxil_len].to_vec(),
    })
}

fn spec_cache_path(shader_hash: &str) -> Option<std::path::PathBuf> {
    if !cache_on() {
        return None;
    }
    let dir = crate::pipeline::library::folder()?.join("specialize");
    Some(dir.join(format!("{shader_hash}.spec")))
}

fn load_cached_spec(shader_hash: &str) -> Option<CachedSpec> {
    let path = spec_cache_path(shader_hash)?;
    let bytes = std::fs::read(&path).ok()?;
    let translation = crate::shader_cache::translation();
    decode_spec(&bytes, &translation)
}

fn save_cached_spec(
    shader_hash: &str,
    total_consts: usize,
    overrides: &[(u8, u32, u32)],
    dxil: &[u8],
) {
    let Some(path) = spec_cache_path(shader_hash) else {
        return;
    };
    if let Some(parent) = path.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let translation = crate::shader_cache::translation();
    let data = encode_spec(&translation, total_consts, overrides, dxil);
    let tmp = path.with_extension(format!("spec.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &data).is_ok() {
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

pub(crate) struct SpecializedPso {
    /// `(root_slot, dword, expected_value)` checked on every dispatch.
    guard: Vec<(u8, u32, u32)>,
    pso: ID3D12PipelineState,
}

const SPEC_DISABLED: u8 = 1;
const SPEC_READY: u8 = 2;

enum SlotState {
    Observing {
        /// Tracked `(slot, dword)` pairs read by this compute shader.
        keys: Vec<(u8, u32)>,
        /// Observed values from the first dispatch.
        values: Vec<u32>,
        /// Bit `i` is 1 while `keys[i]` has matched `values[i]` on every dispatch so far.
        stable_mask: u32,
        count: u32,
    },
    Compiling,
    Ready(Arc<SpecializedPso>),
    Disabled,
}

struct CompileJob {
    pipeline_id: usize,
    shader_hash: String,
    name: String,
    container: Option<Vec<u8>>,
    cached_dxil: Option<Vec<u8>>,
    root: ID3D12RootSignature,
    root_blob: Vec<u8>,
    generic_dxil_len: usize,
    generic_cbvs: Vec<u8>,
    generic_srvs: Vec<u8>,
    generic_uavs: Vec<u8>,
    generic_samplers: usize,
    overrides: Vec<(u8, u32, u32)>,
    total_consts: usize,
    /// `Some((vs_dxil, graphics_desc))` for pixel-shader specialization; `None` for compute.
    graphics: Option<(Vec<u8>, Arc<crate::pipeline::host::GraphicsSpecDesc>)>,
}

static SLOTS: OnceLock<RwLock<HashMap<usize, Arc<Mutex<SlotState>>>>> = OnceLock::new();
static WORKER: OnceLock<mpsc::SyncSender<CompileJob>> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static COMPILED: AtomicU64 = AtomicU64::new(0);
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);

fn slots() -> &'static RwLock<HashMap<usize, Arc<Mutex<SlotState>>>> {
    SLOTS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn worker() -> &'static mpsc::SyncSender<CompileJob> {
    WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<CompileJob>(64);
        let _ = std::thread::Builder::new()
            .name("victory-specialize".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    run_compile_job(job);
                }
            });
        tx
    })
}

fn set_slot_state(pipeline_id: usize, state: SlotState) {
    let slot = slots()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pipeline_id)
        .cloned();
    if let Some(slot) = slot {
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = state;
    }
}

fn run_compile_job(job: CompileJob) {
    let from_cache = job.cached_dxil.is_some();
    let dxil = if let Some(cached) = job.cached_dxil {
        cached
    } else {
        let Some(container) = job.container.as_deref() else {
            set_slot_state(job.pipeline_id, SlotState::Disabled);
            return;
        };
        let Ok(spec) = victory_shader::emit::translate_specialized(container, &job.overrides) else {
            set_slot_state(job.pipeline_id, SlotState::Disabled);
            return;
        };
        // Profitability gate: only keep the specialized variant if constant folding /
        // branch pruning / DCE shrank the emitted DXIL by at least 5% (avoids extra
        // PSO switches for trivial 4-byte constant substitutions).
        if spec.dxil.len() * 100 > job.generic_dxil_len * 95 {
            set_slot_state(job.pipeline_id, SlotState::Disabled);
            return;
        }
        // Root-signature compatibility check: specialized shader's bindings must be a
        // subset of the generic pipeline's root signature.
        let subset = spec.root_cbvs.iter().all(|s| job.generic_cbvs.contains(s))
            && spec.root_srvs.iter().all(|s| job.generic_srvs.contains(s))
            && spec.root_uavs.iter().all(|s| job.generic_uavs.contains(s))
            && spec.samplers.len() <= job.generic_samplers;
        if !subset {
            set_slot_state(job.pipeline_id, SlotState::Disabled);
            return;
        }
        spec.dxil
    };
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: `job.root` is a valid live ID3D12RootSignature.
    if unsafe { job.root.GetDevice(&mut device) }.is_err() {
        set_slot_state(job.pipeline_id, SlotState::Disabled);
        return;
    }
    let Some(device) = device else {
        set_slot_state(job.pipeline_id, SlotState::Disabled);
        return;
    };
    let pso_res: windows::core::Result<ID3D12PipelineState> = if let Some((vs_dxil, gspec)) = job.graphics {
        let inputs: Vec<D3D12_INPUT_ELEMENT_DESC> = gspec
            .input_descs
            .iter()
            .map(|(name, sem_idx, fmt, slot, off, class, step)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                SemanticIndex: *sem_idx,
                Format: *fmt,
                InputSlot: *slot,
                AlignedByteOffset: *off,
                InputSlotClass: *class,
                InstanceDataStepRate: *step,
            })
            .collect();
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(job.root.clone())),
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs_dxil.as_ptr().cast(),
                BytecodeLength: vs_dxil.len(),
            },
            PS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            },
            BlendState: gspec.blend,
            SampleMask: gspec.sample_mask,
            RasterizerState: gspec.rasterizer,
            DepthStencilState: gspec.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: inputs.as_ptr(),
                NumElements: inputs.len() as u32,
            },
            IBStripCutValue: gspec.strip_cut,
            PrimitiveTopologyType: gspec.topology,
            NumRenderTargets: gspec.num_render_targets,
            RTVFormats: gspec.rtv_formats,
            DSVFormat: gspec.dsv_format,
            SampleDesc: gspec.samples,
            ..Default::default()
        };
        let res = if !job.root_blob.is_empty() && cache_on() {
            let lib_name = crate::pipeline::library::name(
                "graphics-ps-spec",
                &job.root_blob,
                &[&vs_dxil, &dxil],
                &gspec.state_key,
            );
            crate::pipeline::library::pipeline(
                &lib_name,
                // SAFETY: `desc` points to live `vs_dxil`, `dxil`, `inputs`, and `job.root`.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, &desc) },
                // SAFETY: `desc` points to live `vs_dxil`, `dxil`, `inputs`, and `job.root`.
                || unsafe { device.CreateGraphicsPipelineState(&desc) },
            )
        } else {
            // SAFETY: `desc` points to live `vs_dxil`, `dxil`, `inputs`, and `job.root`.
            unsafe { device.CreateGraphicsPipelineState(&desc) }
        };
        let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
        res
    } else {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(job.root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            },
            ..Default::default()
        };
        let res = if !job.root_blob.is_empty() && cache_on() {
            let lib_name = crate::pipeline::library::name("compute-spec", &job.root_blob, &[&dxil], "");
            crate::pipeline::library::pipeline(
                &lib_name,
                // SAFETY: `desc` points to live `dxil` and `job.root`.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: `desc` points to live `dxil` and `job.root`.
                || unsafe { device.CreateComputePipelineState(&desc) },
            )
        } else {
            // SAFETY: `desc` points to live `dxil` and `job.root`.
            unsafe { device.CreateComputePipelineState(&desc) }
        };
        let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
        res
    };
    match pso_res {
        Ok(pso) => {
            if !from_cache {
                save_cached_spec(&job.shader_hash, job.total_consts, &job.overrides, &dxil);
            } else {
                CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            }
            let saved_pct = 100.0
                * (job.generic_dxil_len.saturating_sub(dxil.len()) as f64)
                / (job.generic_dxil_len.max(1) as f64);
            let n = COMPILED.fetch_add(1, Ordering::Relaxed) + 1;
            let src = if from_cache { "cached" } else { "compiled" };
            tracing::info!(
                "specialize #{n} ({src}): {} ({}/{} consts): DXIL {} -> {} bytes (-{saved_pct:.1}%)",
                job.name,
                job.overrides.len(),
                job.total_consts,
                job.generic_dxil_len,
                dxil.len(),
            );
            set_slot_state(
                job.pipeline_id,
                SlotState::Ready(Arc::new(SpecializedPso {
                    guard: job.overrides,
                    pso,
                })),
            );
        }
        Err(_) => {
            set_slot_state(job.pipeline_id, SlotState::Disabled);
        }
    }
}

fn bind_spec(
    spec: &SpecializedPso,
    list: &HostList,
    host_pipeline: &mut usize,
    read_const: impl Fn(u8, u32) -> Option<u32>,
) -> bool {
    let matched = spec
        .guard
        .iter()
        .all(|&(s, d, expected)| read_const(s, d) == Some(expected));
    if matched {
        let pso_key = windows::core::Interface::as_raw(&spec.pso) as usize;
        if *host_pipeline != pso_key {
            // SAFETY: `list.list` is open and `spec.pso` shares `p.root`.
            unsafe { list.list.SetPipelineState(&spec.pso) };
            *host_pipeline = pso_key;
        }
        let h = HITS.fetch_add(1, Ordering::Relaxed) + 1;
        if h == 1000 || h % 25000 == 0 {
            tracing::info!(
                "specialize stats: compiled={} cache_hits={} hits={} fallbacks={}",
                COMPILED.load(Ordering::Relaxed),
                CACHE_HITS.load(Ordering::Relaxed),
                h,
                FALLBACKS.load(Ordering::Relaxed),
            );
        }
        true
    } else {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        false
    }
}

/// Observes `RootType::Constants` for compute pipeline `p` and, if a validated
/// specialized PSO is ready whose guard matches `read_const`, binds it on `list`
/// (skipping redundant `SetPipelineState` when `host_pipeline` already holds it)
/// and updates `host_pipeline`.
pub(crate) fn maybe_bind(
    pipeline_id: usize,
    list: &HostList,
    p: &HostPipeline,
    host_pipeline: &mut usize,
    read_const: impl Fn(u8, u32) -> Option<u32>,
) -> bool {
    if !on() {
        return false;
    }
    match p.spec_fast.load(Ordering::Acquire) {
        SPEC_DISABLED => return false,
        SPEC_READY => {
            if let Some(spec) = p.spec_ready.get() {
                return bind_spec(spec, list, host_pipeline, read_const);
            }
        }
        _ => {}
    }
    let stage = if p.compute {
        p.stages.first()
    } else if ps_on() && p.graphics_spec.is_some() {
        p.stages.get(1)
    } else {
        None
    };
    let Some(stage) = stage else {
        p.spec_fast.store(SPEC_DISABLED, Ordering::Relaxed);
        return false;
    };
    let graphics_info = || -> Option<(Vec<u8>, Arc<crate::pipeline::host::GraphicsSpecDesc>)> {
        let gspec = p.graphics_spec.as_ref()?.clone();
        let vs_dxil = p.stages.first()?.translated().host.dxil.clone();
        Some((vs_dxil, gspec))
    };
    let slot = {
        let map = slots().read().unwrap_or_else(|e| e.into_inner());
        map.get(&pipeline_id).cloned()
    };
    let slot = match slot {
        Some(s) => s,
        None => {
            let t = stage.translated();
            let mut cached_job: Option<CompileJob> = None;
            let cached = load_cached_spec(&stage.shader.hash).filter(|c| {
                c.overrides
                    .iter()
                    .all(|&(s, d, expected)| read_const(s, d) == Some(expected))
            });
            let initial = if let Some(cached) = cached {
                cached_job = Some(CompileJob {
                    pipeline_id,
                    shader_hash: stage.shader.hash.clone(),
                    name: p.name.clone(),
                    container: None,
                    cached_dxil: Some(cached.dxil),
                    root: p.root.clone(),
                    root_blob: p.root_blob.clone(),
                    generic_dxil_len: t.host.dxil.len(),
                    generic_cbvs: Vec::new(),
                    generic_srvs: Vec::new(),
                    generic_uavs: Vec::new(),
                    generic_samplers: 0,
                    overrides: cached.overrides,
                    total_consts: cached.total_consts,
                    graphics: graphics_info(),
                });
                SlotState::Compiling
            } else {
                let mut keys: Vec<(u8, u32)> = t
                    .host
                    .user_data
                    .iter()
                    .filter(|u| u.root == RootType::Constants)
                    .map(|u| (u.slot, u.dword))
                    .collect();
                keys.sort_unstable();
                keys.dedup();
                if keys.is_empty() || keys.len() > MAX_TRACKED_CONSTS {
                    SlotState::Disabled
                } else {
                    let values: Vec<u32> = keys
                        .iter()
                        .map(|&(s, d)| read_const(s, d).unwrap_or(0))
                        .collect();
                    let stable_mask = if keys.len() == 32 {
                        u32::MAX
                    } else {
                        (1u32 << keys.len()) - 1
                    };
                    SlotState::Observing {
                        keys,
                        values,
                        stable_mask,
                        count: 1,
                    }
                }
            };
            let arc = Arc::new(Mutex::new(initial));
            let inserted = {
                let mut map = slots().write().unwrap_or_else(|e| e.into_inner());
                let existed = map.contains_key(&pipeline_id);
                let slot = map.entry(pipeline_id).or_insert_with(|| arc.clone()).clone();
                (!existed, slot)
            };
            if inserted.0 {
                if let Some(job) = cached_job {
                    if worker().try_send(job).is_err() {
                        *inserted.1.lock().unwrap_or_else(|e| e.into_inner()) = SlotState::Disabled;
                    }
                }
            }
            inserted.1
        }
    };

    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    match &mut *guard {
        SlotState::Disabled => {
            p.spec_fast.store(SPEC_DISABLED, Ordering::Relaxed);
            false
        }
        SlotState::Compiling => false,
        SlotState::Ready(spec) => {
            let spec = spec.clone();
            drop(guard);
            let _ = p.spec_ready.set(spec.clone());
            p.spec_fast.store(SPEC_READY, Ordering::Release);
            bind_spec(&spec, list, host_pipeline, read_const)
        }
        SlotState::Observing {
            keys,
            values,
            stable_mask,
            count,
        } => {
            for (idx, &(s, d)) in keys.iter().enumerate() {
                if (*stable_mask & (1u32 << idx)) != 0 {
                    if read_const(s, d) != Some(values[idx]) {
                        *stable_mask &= !(1u32 << idx);
                    }
                }
            }
            *count += 1;
            if *stable_mask == 0 {
                *guard = SlotState::Disabled;
                p.spec_fast.store(SPEC_DISABLED, Ordering::Relaxed);
                return false;
            }
            if *count >= OBSERVE_DISPATCHES {
                let overrides: Vec<(u8, u32, u32)> = keys
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| (*stable_mask & (1u32 << idx)) != 0)
                    .map(|(idx, &(s, d))| (s, d, values[idx]))
                    .collect();
                let total_consts = keys.len();
                let t = stage.translated();
                let job = CompileJob {
                    pipeline_id,
                    shader_hash: stage.shader.hash.clone(),
                    name: p.name.clone(),
                    container: Some(stage.shader.container_bytes().into_owned()),
                    cached_dxil: None,
                    root: p.root.clone(),
                    root_blob: p.root_blob.clone(),
                    generic_dxil_len: t.host.dxil.len(),
                    generic_cbvs: t.host.root_cbvs.clone(),
                    generic_srvs: t.host.root_srvs.clone(),
                    generic_uavs: t.host.root_uavs.clone(),
                    generic_samplers: t.host.samplers.len(),
                    overrides,
                    total_consts,
                    graphics: graphics_info(),
                };
                if worker().try_send(job).is_ok() {
                    *guard = SlotState::Compiling;
                } else {
                    *guard = SlotState::Disabled;
                    p.spec_fast.store(SPEC_DISABLED, Ordering::Relaxed);
                }
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_cache_roundtrip_and_translation_invalidation() {
        let trans = [0xABu8; 32];
        let overrides = vec![(0u8, 1u32, 42u32), (2u8, 7u32, 0xDEAD_BEEFu32)];
        let dxil = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let encoded = encode_spec(&trans, 5, &overrides, &dxil);
        let decoded = decode_spec(&encoded, &trans).expect("valid decode");
        assert_eq!(decoded.total_consts, 5);
        assert_eq!(decoded.overrides, overrides);
        assert_eq!(decoded.dxil, dxil);

        let wrong_trans = [0xCDu8; 32];
        assert!(decode_spec(&encoded, &wrong_trans).is_none());
        assert!(decode_spec(&encoded[..10], &trans).is_none());
    }
}
