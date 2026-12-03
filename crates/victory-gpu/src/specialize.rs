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

struct SpecializedPso {
    /// `(root_slot, dword, expected_value)` checked on every dispatch.
    guard: Vec<(u8, u32, u32)>,
    pso: ID3D12PipelineState,
}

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
    name: String,
    container: Vec<u8>,
    root: ID3D12RootSignature,
    generic_dxil_len: usize,
    generic_cbvs: Vec<u8>,
    generic_srvs: Vec<u8>,
    generic_uavs: Vec<u8>,
    generic_samplers: usize,
    overrides: Vec<(u8, u32, u32)>,
    total_consts: usize,
}

static SLOTS: OnceLock<RwLock<HashMap<usize, Arc<Mutex<SlotState>>>>> = OnceLock::new();
static WORKER: OnceLock<mpsc::SyncSender<CompileJob>> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static COMPILED: AtomicU64 = AtomicU64::new(0);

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
    let Ok(spec) = victory_shader::emit::translate_specialized(&job.container, &job.overrides) else {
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
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(job.root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: spec.dxil.as_ptr().cast(),
            BytecodeLength: spec.dxil.len(),
        },
        ..Default::default()
    };
    // SAFETY: `desc` points to live `spec.dxil` and `job.root`.
    let pso_res: windows::core::Result<ID3D12PipelineState> =
        unsafe { device.CreateComputePipelineState(&desc) };
    let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
    match pso_res {
        Ok(pso) => {
            let saved_pct = 100.0
                * (job.generic_dxil_len.saturating_sub(spec.dxil.len()) as f64)
                / (job.generic_dxil_len.max(1) as f64);
            let n = COMPILED.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                "specialize #{n}: {} ({}/{} consts): DXIL {} -> {} bytes (-{saved_pct:.1}%)",
                job.name,
                job.overrides.len(),
                job.total_consts,
                job.generic_dxil_len,
                spec.dxil.len(),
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
    if !on() || !p.compute {
        return false;
    }
    let Some(stage) = p.stages.first() else {
        return false;
    };
    let slot = {
        let map = slots().read().unwrap_or_else(|e| e.into_inner());
        map.get(&pipeline_id).cloned()
    };
    let slot = match slot {
        Some(s) => s,
        None => {
            let t = stage.translated();
            let mut keys: Vec<(u8, u32)> = t
                .host
                .user_data
                .iter()
                .filter(|u| u.root == RootType::Constants)
                .map(|u| (u.slot, u.dword))
                .collect();
            keys.sort_unstable();
            keys.dedup();
            let initial = if keys.is_empty() || keys.len() > MAX_TRACKED_CONSTS {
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
            };
            let arc = Arc::new(Mutex::new(initial));
            let mut map = slots().write().unwrap_or_else(|e| e.into_inner());
            map.entry(pipeline_id).or_insert_with(|| arc.clone()).clone()
        }
    };

    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    match &mut *guard {
        SlotState::Disabled | SlotState::Compiling => false,
        SlotState::Ready(spec) => {
            let matched = spec
                .guard
                .iter()
                .all(|&(s, d, expected)| read_const(s, d) == Some(expected));
            if matched {
                let pso = spec.pso.clone();
                let pso_key = windows::core::Interface::as_raw(&pso) as usize;
                drop(guard);
                if *host_pipeline != pso_key {
                    // SAFETY: `list.list` is open and `pso` shares `p.root`.
                    unsafe { list.list.SetPipelineState(&pso) };
                    *host_pipeline = pso_key;
                }
                let h = HITS.fetch_add(1, Ordering::Relaxed) + 1;
                if h == 1000 || h % 25000 == 0 {
                    tracing::info!(
                        "specialize stats: compiled={} hits={} fallbacks={}",
                        COMPILED.load(Ordering::Relaxed),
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
                    name: p.name.clone(),
                    container: stage.shader.container.clone(),
                    root: p.root.clone(),
                    generic_dxil_len: t.host.dxil.len(),
                    generic_cbvs: t.host.root_cbvs.clone(),
                    generic_srvs: t.host.root_srvs.clone(),
                    generic_uavs: t.host.root_uavs.clone(),
                    generic_samplers: t.host.samplers.len(),
                    overrides,
                    total_consts,
                };
                if worker().try_send(job).is_ok() {
                    *guard = SlotState::Compiling;
                } else {
                    *guard = SlotState::Disabled;
                }
            }
            false
        }
    }
}
