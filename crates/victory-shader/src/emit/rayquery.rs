//! SM 6.6 DXIL inline `RayQuery` codegen (`VICTORY_DXR_TRACE=1`) and RDNA2
//! BVH traversal-loop analysis for hardware RTX RT-Core acceleration.
//!
//! Emits validator-clean DXIL Tier 1.1 inline ray queries against the host's
//! `RaytracingAccelerationStructure` root SRV (`t<SLOT_TLAS>`, `space1`),
//! verified against Microsoft DXC's SM 6.6 bitcode conventions:
//!
//! - `dx.op.allocateRayQuery` (`178`)
//! - `dx.op.rayQuery_TraceRayInline` (`179`)
//! - `dx.op.rayQuery_Proceed.i1` (`180`)
//! - `dx.op.rayQuery_StateScalar.i32` (`184` CommittedStatus, `208` InstanceID, `210` PrimitiveIndex)
//! - `dx.op.rayQuery_StateScalar.f32` (`200` CommittedRayT)
//! - `dx.op.rayQuery_StateScalar.i1` (`192` CommittedTriangleFrontFace)
//! - `dx.op.rayQuery_StateVector.f32` (`194` CommittedTriangleBarycentrics)

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use super::bitcode::{Attr, Cast, Term, V};
use super::shader::Shader;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Block, EXEC, Inst, M0, Program, Reg, VCC, Value};
use crate::resource::{BvhNodes, Resources};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// Counters of BVH traversal shaders analyzed when `VICTORY_DXR_TRACE=1`:
/// `[shaders, intersect_sites, canonical_loop_shaders]`.
static ANALYZED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Counters of shaders and individual BVH loops actually lowered to hardware
/// DXR 1.1 `RayQuery`: `[lowered_shaders, lowered_loops]`.
static LOWERED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Records an analyzed traversal shader into global counters.
pub(crate) fn note_analyzed(summary: &TraversalSummary) {
    ANALYZED[0].fetch_add(1, Ordering::Relaxed);
    ANALYZED[1].fetch_add(summary.intersect_sites as u64, Ordering::Relaxed);
    if summary.in_loop {
        ANALYZED[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// Records a shader whose BVH traversal loop(s) were lowered to `RayQuery`.
pub(crate) fn note_lowered(loops: usize) {
    if loops > 0 {
        LOWERED[0].fetch_add(1, Ordering::Relaxed);
        LOWERED[1].fetch_add(loops as u64, Ordering::Relaxed);
    }
}

/// Returns `(shaders, intersect_sites, canonical_loop_shaders)` seen so far.
pub fn analyzed_counts() -> (u64, u64, u64) {
    (
        ANALYZED[0].load(Ordering::Relaxed),
        ANALYZED[1].load(Ordering::Relaxed),
        ANALYZED[2].load(Ordering::Relaxed),
    )
}

/// Returns `(lowered_shaders, lowered_loops)` rewritten to hardware `RayQuery`.
pub fn lowered_counts() -> (u64, u64) {
    (
        LOWERED[0].load(Ordering::Relaxed),
        LOWERED[1].load(Ordering::Relaxed),
    )
}

/// DXIL `RAY_FLAG_FORCE_OPAQUE` (hardware resolves closest opaque triangle
/// inside `Proceed()` without shader any-hit intervention).
pub const RAY_FLAG_FORCE_OPAQUE: u32 = 0x01;
/// DXIL `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH` (fast shadow/occlusion rays).
pub const RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
/// DXIL `RAY_FLAG_CULL_BACK_FACING_TRIANGLES`.
pub const RAY_FLAG_CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
/// DXIL `RAY_FLAG_CULL_FRONT_FACING_TRIANGLES`.
pub const RAY_FLAG_CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;

#[cfg(test)]
thread_local! {
    /// Per-thread override for `dxr_trace_enabled()` in unit tests.
    pub(crate) static DXR_TRACE_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether hardware DXR 1.1 `RayQuery` traversal lowering/analysis is enabled
/// (`VICTORY_DXR_TRACE=1`; off by default).
pub fn dxr_trace_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = DXR_TRACE_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DXR_TRACE").is_some_and(|v| v == "1"))
}

/// Whether closest-hit VBuffer / ScreenProbe `bvh64` traversal loops also lower
/// to runtime-TLAS-guarded hardware DXR 1.1 `RayQuery` (`VICTORY_DXR_TRACE_CLOSEST`,
/// default ON whenever `VICTORY_DXR_TRACE=1`; set `=0` to restrict to pure shadow loops).
pub fn dxr_trace_closest_enabled() -> bool {
    if !dxr_trace_enabled() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DXR_TRACE_CLOSEST").is_none_or(|v| v != "0"))
}

/// SSA values extracted from a completed inline `RayQuery`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RayQueryHit {
    /// `0` = `COMMITTED_NOTHING`, `1` = `COMMITTED_TRIANGLE_HIT`.
    pub status: V,
    /// Committed hit distance `t` (`f32`).
    pub t: V,
    /// Committed triangle barycentric `u` (`f32`).
    pub bary_u: V,
    /// Committed triangle barycentric `v` (`f32`).
    pub bary_v: V,
    /// Committed `InstanceID` (`i32`, 24-bit user ID from `D3D12_RAYTRACING_INSTANCE_DESC`).
    pub instance_id: V,
    /// Committed `InstanceContributionToHitGroupIndex` (`i32`, 24-bit RDNA2 TLAS node index in 64B units).
    pub inst_contrib: V,
    /// Committed `PrimitiveIndex` (`i32`).
    pub primitive_index: V,
    /// Committed triangle front-face flag (`i1`).
    pub front_face: V,
}

/// Emits a complete SM 6.6 inline `RayQuery` trace starting in `block`,
/// terminating `block` with a branch into the `Proceed()` loop and returning
/// `(after_block, RayQueryHit)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_trace(
    s: &mut Shader,
    block: usize,
    tlas: V,
    const_ray_flags: u32,
    ray_flags: V,
    instance_mask: V,
    origin: [V; 3],
    tmin: V,
    direction: [V; 3],
    tmax: V,
) -> (usize, RayQueryHit) {
    let const_flags = s.m.i32(const_ray_flags);
    let rq = s.op(block, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[const_flags]);

    s.op(
        block,
        "rayQuery_TraceRayInline",
        Attr::NoUnwind,
        s.t.void,
        179,
        &[
            rq,
            tlas,
            ray_flags,
            instance_mask,
            origin[0],
            origin[1],
            origin[2],
            tmin,
            direction[0],
            direction[1],
            direction[2],
            tmax,
        ],
    );

    let loop_block = s.m.new_block();
    let after_block = s.m.new_block();
    s.m.terminate(block, Term::Br(loop_block));

    let more = s.op(loop_block, "rayQuery_Proceed.i1", Attr::NoUnwind, s.t.i1, 180, &[rq]);
    s.m.terminate(loop_block, Term::CondBr(more, loop_block, after_block));

    let status = s.op(after_block, "rayQuery_StateScalar.i32", Attr::ReadOnly, s.t.i32, 184, &[rq]);
    let t = s.op(after_block, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 200, &[rq]);
    let c0 = s.m.i8(0);
    let c1 = s.m.i8(1);
    let bary_u = s.op(after_block, "rayQuery_StateVector.f32", Attr::ReadOnly, s.t.f32, 194, &[rq, c0]);
    let bary_v = s.op(after_block, "rayQuery_StateVector.f32", Attr::ReadOnly, s.t.f32, 194, &[rq, c1]);
    let instance_id = s.op(after_block, "rayQuery_StateScalar.i32", Attr::ReadOnly, s.t.i32, 208, &[rq]);
    let inst_contrib = s.op(after_block, "rayQuery_StateScalar.i32", Attr::ReadOnly, s.t.i32, 214, &[rq]);
    let primitive_index = s.op(after_block, "rayQuery_StateScalar.i32", Attr::ReadOnly, s.t.i32, 210, &[rq]);
    let front_face = s.op(after_block, "rayQuery_StateScalar.i1", Attr::ReadOnly, s.t.i1, 192, &[rq]);

    (
        after_block,
        RayQueryHit {
            status,
            t,
            bary_u,
            bary_v,
            instance_id,
            inst_contrib,
            primitive_index,
            front_face,
        },
    )
}

/// Source of `RayQuery` `TMin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TminSource {
    /// Constant `0.0f`.
    Zero,
    /// Loop-invariant SSA float register (`Value`).
    Val(Value),
}

/// Source of `RayQuery` 8-bit `InstanceInclusionMask`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MaskSource {
    /// Constant 8-bit mask (e.g. `0x40` or `0xFF`).
    Const(u32),
    /// Loop-invariant SSA integer register (`Value`).
    Val(Value),
}

/// Which `RayQuery` output feeds a live-out SSA value of the replaced loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RayQueryOut {
    /// Committed hit status (`0` = miss, `1` = triangle hit — non-zero with bit 2 = 0).
    HitStatus,
    /// Committed hit distance `t` (`select(status != 0, hit.t, tmax)`).
    CommittedT,
    /// Committed triangle barycentric `u` (`select(status != 0, hit.bary_u, pre_or_0)`).
    BaryU(Option<Value>),
    /// Committed triangle barycentric `v` (`select(status != 0, hit.bary_v, pre_or_0)`).
    BaryV(Option<Value>),
    /// RDNA2 committed front-face code (`0xfe` = front, `0xff` = back; `pre_or_0` on miss).
    FrontFaceCode(Option<Value>),
    /// RDNA2 TLAS instance node pointer (`(inst_contrib << 3) | 6`; `pre_or_0` on miss).
    InstanceNodePtr(Option<Value>),
    /// RDNA2 BLAS triangle node pointer reconstructed from `(leaf_off, primitive_index)`; `pre_or_0` on miss.
    TriangleNodePtr(Option<Value>),
    /// Auxiliary non-opaque-only tracker unchanged from preheader under `RAY_FLAG_FORCE_OPAQUE`.
    PreheaderVal(Value),
    /// Value only referenced by dead outer SSA phis, or watchdog timeout flag (`0`).
    DeadZero,
}

/// Verified RDNA2 BVH traversal loop eligible for hardware DXR 1.1 `RayQuery`.
#[derive(Debug, Clone)]
pub(crate) struct RayQueryLoop {
    pub preheader: usize,
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub loop_blocks: HashSet<usize>,
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub tmax: Value,
    pub tmin: TminSource,
    pub instance_mask: MaskSource,
    pub const_ray_flags: u32,
    pub tlas_base_256: Option<Value>,
    /// When `true`, emit a runtime wave-uniform check (`loop_tlas_256 == USER_TLAS_BASE_256 != 0`)
    /// so hardware `RayQuery` runs on the mirrored Near TLAS while any unmirrored
    /// Far/auxiliary TLAS falls back cleanly to the original software loop.
    pub guard_tlas: bool,
    pub live_outs: Vec<(Value, RayQueryOut)>,
}

#[derive(Clone, Copy, Debug)]
enum DefSite {
    Phi(usize, usize),
    Inst(usize, usize),
    Input,
}

fn def_block(def: DefSite) -> Option<usize> {
    match def {
        DefSite::Phi(b, _) | DefSite::Inst(b, _) => Some(b),
        DefSite::Input => None,
    }
}

fn is_outside(v: Value, loop_blocks: &HashSet<usize>, defs: &HashMap<Value, DefSite>) -> bool {
    defs.get(&v)
        .and_then(|&d| def_block(d))
        .is_none_or(|b| !loop_blocks.contains(&b))
}

/// Returns whether `(reg, _)` in `inst.reads` is ONLY an implicit old-VGPR
/// preservation read (`ir.rs`) — i.e., `inst` writes `reg` and never reads `reg`
/// as an actual source operand.
fn is_old_vgpr_carry_read(inst: &Inst, reg: Reg) -> bool {
    if !matches!(reg, Reg::V(_)) {
        return false;
    }
    if !inst.writes.iter().any(|(wr, _)| *wr == reg) {
        return false;
    }
    // Check if `reg` actually appears as a source operand in `inst.fields`.
    let Reg::V(r) = reg else { return false };
    let op_reads_v = |op: &Operand| match *op {
        Operand::Vector { reg: base, dwords } => r >= base && r < base + dwords,
        _ => false,
    };
    let used_as_src = match &inst.fields {
        Fields::Valu(v) => v.src.iter().any(op_reads_v),
        Fields::Vintrp { src, .. } => op_reads_v(src),
        Fields::Ds { addr, data, .. } => addr.as_ref().is_some_and(op_reads_v) || data.iter().any(op_reads_v),
        Fields::Buffer { addr, data, .. } => {
            op_reads_v(addr)
                || (inst.name().contains("store") || inst.name().contains("atomic"))
                    && data.as_ref().is_some_and(op_reads_v)
        }
        Fields::Image { addr, data, .. } => {
            addr.iter().any(op_reads_v)
                || (inst.name().contains("store") || inst.name().contains("atomic")) && op_reads_v(data)
        }
        Fields::Flat { addr, data, .. } => {
            addr.as_ref().is_some_and(op_reads_v)
                || (inst.name().contains("store") || inst.name().contains("atomic"))
                    && data.as_ref().is_some_and(op_reads_v)
        }
        _ => true,
    };
    !used_as_src
}

/// Returns whether `(reg, _)` in `inst.reads` is ONLY an implicit old-VGPR
/// preservation read (`ir.rs`) that `lower.rs` ignores because `guard` is `None`.
fn is_dead_old_vgpr_read(inst: &Inst, reg: Reg, guard: Option<Bool>) -> bool {
    guard.is_none() && is_old_vgpr_carry_read(inst, reg)
}

fn operand_reg(op: &Operand) -> Option<Reg> {
    match *op {
        Operand::Vector { reg, .. } => Some(Reg::V(reg)),
        Operand::Scalar { code, .. } => Some(Reg::S(code)),
        _ => None,
    }
}

fn operand_imm_i32(op: &Operand) -> Option<i32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(i32::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some(192 - i32::from(c)),
        Operand::Literal(n) => Some(n as i32),
        _ => None,
    }
}

fn read_src_val(inst: &Inst, op: &Operand) -> Option<Value> {
    inst.read(operand_reg(op)?)
}

/// Mask SSA value of a `v_cndmask_b32` instruction (VOP3 puts it in `src[2]`;
/// VOP2 reads `VCC` implicitly).
fn cndmask_cond_val(inst: &Inst) -> Option<Value> {
    inst_src(inst, 2)
        .and_then(|o| read_src_val(inst, o))
        .or_else(|| inst.read(Reg::S(VCC)))
}

fn is_zero_const(v: Value, defs: &HashMap<Value, DefSite>, p: &Program) -> bool {
    let mut cur = v;
    for _ in 0..8 {
        match defs.get(&cur) {
            Some(&DefSite::Inst(b, i)) => {
                let inst = &p.blocks[b].insts[i];
                let name = inst.name();
                if matches!(name, "v_mov_b32" | "s_mov_b32") {
                    if let Some(src) = inst_src(inst, 0) {
                        if operand_imm_i32(src) == Some(0) {
                            return true;
                        }
                        if let Some(next) = read_src_val(inst, src) {
                            cur = next;
                            continue;
                        }
                    }
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

fn inst_src(inst: &Inst, idx: usize) -> Option<&Operand> {
    match &inst.fields {
        Fields::Valu(v) => v.src.get(idx),
        Fields::Sop { src, .. } => src.get(idx),
        _ => None,
    }
}

fn inst_dst_val(inst: &Inst) -> Option<Value> {
    inst.writes
        .iter()
        .find(|(r, _)| matches!(r, Reg::V(_) | Reg::S(_)))
        .map(|(_, v)| *v)
}

/// Peels `v_mov_b32` / `v_cndmask_b32` / loop-header `Phi` inside `loop_blocks`
/// back to the loop-invariant preheader `Value` (and optionally returns the
/// header phi `Value` it passed through).
fn resolve_preheader_val(
    start: Value,
    header: usize,
    preheader_pred_idx: usize,
    loop_blocks: &HashSet<usize>,
    defs: &HashMap<Value, DefSite>,
    p: &Program,
) -> Option<(Value, Option<Value>)> {
    let mut cur = start;
    let mut seen_phi = None;
    let mut visited = HashSet::new();
    for _ in 0..24 {
        if !visited.insert(cur) {
            return None;
        }
        if is_outside(cur, loop_blocks, defs) {
            return Some((cur, seen_phi));
        }
        match *defs.get(&cur)? {
            DefSite::Phi(b, pi) if b == header => {
                seen_phi = Some(cur);
                cur = *p.blocks[b].phis[pi].args.get(preheader_pred_idx)?;
            }
            DefSite::Phi(b, pi) => {
                // Inside-loop merge phi: follow an arg from the header or an earlier value.
                let phi = &p.blocks[b].phis[pi];
                let next = phi
                    .args
                    .iter()
                    .copied()
                    .find(|&a| a != cur && !visited.contains(&a))?;
                cur = next;
            }
            DefSite::Inst(b, i) => {
                let inst = &p.blocks[b].insts[i];
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" => {
                        cur = read_src_val(inst, inst_src(inst, 0)?)?;
                    }
                    "v_cndmask_b32" => {
                        // In Xbox DXC's RayQuery loop, world-space ray reset is
                        // `v_cndmask_b32 cur, cur_phi, world_val, returning_to_tlas`.
                        // Prefer an operand already outside the loop (direct world value),
                        // otherwise follow the header-phi operand.
                        let a0 = read_src_val(inst, inst_src(inst, 0)?);
                        let a1 = read_src_val(inst, inst_src(inst, 1)?);
                        match (a0, a1) {
                            (Some(v0), _) if is_outside(v0, loop_blocks, defs) => {
                                // Still capture seen_phi if the other side is a header phi.
                                if seen_phi.is_none()
                                    && let Some(v1) = a1
                                    && matches!(defs.get(&v1), Some(&DefSite::Phi(hb, _)) if hb == header)
                                {
                                    seen_phi = Some(v1);
                                }
                                return Some((v0, seen_phi));
                            }
                            (_, Some(v1)) if is_outside(v1, loop_blocks, defs) => {
                                if seen_phi.is_none()
                                    && let Some(v0) = a0
                                    && matches!(defs.get(&v0), Some(&DefSite::Phi(hb, _)) if hb == header)
                                {
                                    seen_phi = Some(v0);
                                }
                                return Some((v1, seen_phi));
                            }
                            (Some(v0), _) => cur = v0,
                            (_, Some(v1)) => cur = v1,
                            (None, None) => return None,
                        }
                    }
                    _ => return None,
                }
            }
            DefSite::Input => return Some((cur, seen_phi)),
        }
    }
    None
}

/// Checks if a `Bool` (from `Structured`) references any `Atom` whose `Value`
/// is defined inside `loop_blocks`.
fn bool_uses_loop(b: Bool, st: &Structured, loop_blocks: &HashSet<usize>, defs: &HashMap<Value, DefSite>) -> bool {
    for atom in st.bools.support(b) {
        let v = match atom {
            Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::Opaque(v) => v,
            Atom::Constant(_) => continue,
        };
        if !is_outside(v, loop_blocks, defs) {
            return true;
        }
    }
    false
}

/// Returns whether `root_val` (defined inside `loop_blocks`) reaches any real
/// instruction read outside `loop_blocks` (ignoring dead outer SSA phis,
/// unguarded/guarded old-VGPR overwrite carries, skipped bodies of other lowered
/// loops, dead `global_load_dwordx4` metadata header phis of other BVH loops,
/// and blocks whose lane reach condition is BDD-disjoint from `loop_reach`).
#[allow(clippy::too_many_arguments)]
fn has_live_use_outside(
    root_val: Value,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
    other_rq_inputs: &HashSet<Value>,
    dead_outer_phis: &HashSet<Value>,
    loop_reach: Bool,
    p: &Program,
    st: &Structured,
) -> bool {
    let mut work: VecDeque<(Value, Vec<Bool>)> = VecDeque::new();
    // Track shortest/least-restricted exclusion set seen per Value.
    let mut seen: HashMap<Value, Vec<Vec<Bool>>> = HashMap::new();
    work.push_back((root_val, Vec::new()));
    seen.insert(root_val, vec![Vec::new()]);

    while let Some((v, excl)) = work.pop_front() {
        if other_rq_inputs.contains(&v) {
            return true;
        }
        for (bi, block) in p.blocks.iter().enumerate() {
            if loop_blocks.contains(&bi) || other_skipped.contains(&bi) {
                continue;
            }
            if st.bools.disjoint_minus(loop_reach, st.reach[bi], &excl) {
                continue;
            }
            for phi in &block.phis {
                if dead_outer_phis.contains(&phi.value) || !phi.args.contains(&v) {
                    continue;
                }
                if let Some(masks) = st.phi_masks.get(&phi.value) {
                    let any_live_edge = phi
                        .args
                        .iter()
                        .enumerate()
                        .any(|(ai, &a)| {
                            a == v
                                && masks
                                    .get(ai)
                                    .is_none_or(|&m| !st.bools.disjoint_minus(loop_reach, m, &excl))
                        });
                    if !any_live_edge {
                        continue;
                    }
                }
                let entry = seen.entry(phi.value).or_default();
                if !entry.iter().any(|prev| prev.iter().all(|e| excl.contains(e))) && entry.len() < 4 {
                    entry.push(excl.clone());
                    work.push_back((phi.value, excl.clone()));
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                let guard = st.guards[bi][ii];
                let eff_guard = guard.unwrap_or(st.reach[bi]);
                if st.bools.disjoint_minus(loop_reach, eff_guard, &excl) {
                    continue;
                }
                for &(reg, rv) in &inst.reads {
                    if rv != v {
                        continue;
                    }
                    if is_old_vgpr_carry_read(inst, reg) {
                        // Overwritten for all remaining loop lanes -> dead; otherwise only
                        // carried through to the written SSA value for lanes outside `g`.
                        let Some(g) = guard else {
                            continue;
                        };
                        let mut next_excl = excl.clone();
                        if !next_excl.contains(&g) && next_excl.len() < 6 {
                            next_excl.push(g);
                        }
                        if st.bools.disjoint_minus(loop_reach, Bool::TRUE, &next_excl) {
                            continue;
                        }
                        if let Some(&(_, wv)) = inst.writes.iter().find(|&&(wr, _)| wr == reg) {
                            let entry = seen.entry(wv).or_default();
                            if !entry.iter().any(|prev| prev.iter().all(|e| next_excl.contains(e)))
                                && entry.len() < 4
                            {
                                entry.push(next_excl.clone());
                                work.push_back((wv, next_excl));
                            }
                        }
                        continue;
                    }
                    return true;
                }
            }
        }
    }
    false
}

/// Verifies that every use of `val` outside `loop_blocks` only inspects hit
/// status (`== 0`, `!= 0`, `(x & 4) < 4`, copies) and NEVER dereferences it as
/// an RDNA2 node pointer.
fn only_status_uses_outside(
    root_val: Value,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
    loop_reach: Bool,
    p: &Program,
    st: &Structured,
) -> bool {
    let mut work = VecDeque::new();
    let mut seen = HashSet::new();
    work.push_back(root_val);
    seen.insert(root_val);

    while let Some(v) = work.pop_front() {
        for (bi, block) in p.blocks.iter().enumerate() {
            if loop_blocks.contains(&bi) || other_skipped.contains(&bi) {
                continue;
            }
            if st.bools.disjoint(loop_reach, st.reach[bi]) {
                continue;
            }
            for phi in &block.phis {
                if phi.args.contains(&v) && seen.insert(phi.value) {
                    work.push_back(phi.value);
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                let guard = st.guards[bi][ii];
                if let Some(g) = guard
                    && st.bools.disjoint(loop_reach, g)
                {
                    continue;
                }
                let live_read = inst
                    .reads
                    .iter()
                    .any(|&(reg, rv)| rv == v && !is_dead_old_vgpr_read(inst, reg, guard));
                if !live_read {
                    continue;
                }
                let name = inst.name();
                match name {
                    "v_mov_b32" | "s_mov_b32" => {
                        if inst_src(inst, 0).and_then(|o| read_src_val(inst, o)) == Some(v)
                            && let Some(d) = inst_dst_val(inst)
                            && seen.insert(d)
                        {
                            work.push_back(d);
                        }
                    }
                    "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmpx_ne_u32" => {
                        // Must compare against 0 (hit vs miss).
                        let s0 = inst_src(inst, 0);
                        let s1 = inst_src(inst, 1);
                        let cmp_zero = s0.and_then(operand_imm_i32) == Some(0)
                            || s1.and_then(operand_imm_i32) == Some(0);
                        if !cmp_zero {
                            return false;
                        }
                    }
                    "v_and_b32" => {
                        // Xbox DXC's `CommittedStatus()` decodes bit 2 (`x & 4`) to
                        // distinguish triangle hit (bit 2 == 0) vs procedural (bit 2 != 0).
                        let s0 = inst_src(inst, 0);
                        let s1 = inst_src(inst, 1);
                        let mask_four = s0.and_then(operand_imm_i32) == Some(4)
                            || s1.and_then(operand_imm_i32) == Some(4);
                        if !mask_four {
                            return false;
                        }
                    }
                    "v_cndmask_b32" => {
                        let is_src = inst_src(inst, 0).and_then(|o| read_src_val(inst, o)) == Some(v)
                            || inst_src(inst, 1).and_then(|o| read_src_val(inst, o)) == Some(v);
                        if !is_src {
                            return false;
                        }
                        if let Some(d) = inst_dst_val(inst)
                            && seen.insert(d)
                        {
                            work.push_back(d);
                        }
                    }
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Collects all `Value`s defined inside `loop_blocks` that carry the same
/// loop-state variable (via `v_mov_b32`, `v_cndmask_b32`, and in-loop `Phi`s)
/// starting from `seeds` (a header phi and its triangle-hit update).
fn collect_value_chain(
    seeds: &[Value],
    loop_blocks: &HashSet<usize>,
    p: &Program,
) -> HashSet<Value> {
    let mut set: HashSet<Value> = seeds.iter().copied().collect();
    let mut changed = true;
    while changed {
        changed = false;
        for &bi in loop_blocks {
            let block = &p.blocks[bi];
            for phi in &block.phis {
                if !set.contains(&phi.value)
                    && !phi.args.is_empty()
                    && phi.args.iter().any(|a| set.contains(a))
                    && phi.args.iter().all(|a| set.contains(a) || !p.blocks[bi].phis.is_empty())
                {
                    // Only propagate if every arg in the phi is either already in `set`
                    // or is the same register's preheader value (handled via header phi).
                    if phi.args.iter().all(|a| set.contains(a)) {
                        set.insert(phi.value);
                        changed = true;
                    }
                }
            }
            for inst in &block.insts {
                let Some(d) = inst_dst_val(inst) else {
                    continue;
                };
                if set.contains(&d) {
                    continue;
                }
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" => {
                        if let Some(s) = inst_src(inst, 0).and_then(|o| read_src_val(inst, o))
                            && set.contains(&s)
                        {
                            set.insert(d);
                            changed = true;
                        }
                    }
                    "v_cndmask_b32" => {
                        let a0 = inst_src(inst, 0).and_then(|o| read_src_val(inst, o));
                        let a1 = inst_src(inst, 1).and_then(|o| read_src_val(inst, o));
                        if a0.is_some_and(|v| set.contains(&v)) && a1.is_some_and(|v| set.contains(&v)) {
                            set.insert(d);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    set
}

/// Recognizes Xbox DXC's software-traversal timeout watchdog flag
/// (`v_cndmask_b32 dst, 0, -1, cmp(...)` fed by `s_cmpk_gt_u32 iter, 0xfffe` or
/// `s_cmp_le_u32/s_cmp_gt_u32 limit, iter` after an `s_add_i32 iter, iter, 1`).
/// Hardware `RayQuery` never hits the software watchdog, so this live-out is
/// always `0` (`RayQueryOut::DeadZero`).
fn is_watchdog_flag(
    v: Value,
    loop_blocks: &HashSet<usize>,
    defs: &HashMap<Value, DefSite>,
    p: &Program,
) -> bool {
    let mut work = VecDeque::new();
    let mut seen = HashSet::new();
    work.push_back(v);
    seen.insert(v);
    let mut saw_watchdog = false;
    while let Some(cur) = work.pop_front() {
        if is_outside(cur, loop_blocks, defs) {
            if is_zero_const(cur, defs, p) {
                continue;
            }
            return false;
        }
        let Some(&def) = defs.get(&cur) else {
            return false;
        };
        match def {
            DefSite::Phi(bi, pi) => {
                for &a in &p.blocks[bi].phis[pi].args {
                    if seen.insert(a) {
                        work.push_back(a);
                    }
                }
            }
            DefSite::Inst(bi, ii) => {
                let inst = &p.blocks[bi].insts[ii];
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" => {
                        if inst_src(inst, 0).and_then(operand_imm_i32) == Some(0) {
                            continue;
                        }
                        let Some(next) = inst_src(inst, 0).and_then(|o| read_src_val(inst, o)) else {
                            return false;
                        };
                        if seen.insert(next) {
                            work.push_back(next);
                        }
                    }
                    "v_cndmask_b32" => {
                        let is_0_neg1 = inst_src(inst, 0).and_then(operand_imm_i32) == Some(0)
                            && inst_src(inst, 1).and_then(operand_imm_i32) == Some(-1);
                        if !is_0_neg1 {
                            return false;
                        }
                        let has_cmp = p.blocks[bi].insts[..ii].iter().rev().take(16).any(|prev| {
                            (prev.name() == "s_cmpk_gt_u32"
                                && matches!(prev.fields, Fields::Sop { imm: Some(0xfffe), .. }))
                                || matches!(
                                    prev.name(),
                                    "s_cmp_le_u32" | "s_cmp_gt_u32" | "s_cmp_ge_u32" | "s_cmp_lt_u32"
                                )
                        });
                        if has_cmp {
                            saw_watchdog = true;
                        } else {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            DefSite::Input => return false,
        }
    }
    saw_watchdog
}

/// Recognizes Xbox DXC's per-loop iteration counter (`s_add_i32 s_iter, s_iter_phi, 1`
/// copied to a VGPR via `v_mov_b32`) when its ONLY live uses outside the loop are
/// unsigned timeout checks (`limit <= iter` or `limit < iter`). Hardware `RayQuery`
/// never times out, so returning `0` (`RayQueryOut::DeadZero`) is exact.
#[allow(clippy::too_many_arguments)]
fn is_watchdog_iter_counter(
    root_val: Value,
    header: usize,
    preheader_pred_idx: usize,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
    other_rq_inputs: &HashSet<Value>,
    loop_reach: Bool,
    defs: &HashMap<Value, DefSite>,
    p: &Program,
    st: &Structured,
) -> bool {
    // 1. Verify `root_val` is `v_mov_b32(s_add_i32(iter_phi, 1))` (or direct `s_add_i32`),
    //    where `iter_phi` is a header phi initialized to 0 (or any constant outside the loop).
    let mut cur = root_val;
    if let Some(&DefSite::Inst(bi, ii)) = defs.get(&cur)
        && matches!(p.blocks[bi].insts[ii].name(), "v_mov_b32" | "s_mov_b32")
    {
        let Some(src) = inst_src(&p.blocks[bi].insts[ii], 0).and_then(|o| read_src_val(&p.blocks[bi].insts[ii], o)) else {
            return false;
        };
        cur = src;
    }
    let Some(&DefSite::Inst(ab, ai)) = defs.get(&cur) else {
        return false;
    };
    let add_inst = &p.blocks[ab].insts[ai];
    if !matches!(add_inst.name(), "s_add_i32" | "s_add_u32") {
        return false;
    }
    let a0 = inst_src(add_inst, 0);
    let a1 = inst_src(add_inst, 1);
    let iter_phi_val = if a1.and_then(operand_imm_i32) == Some(1) {
        a0.and_then(|o| read_src_val(add_inst, o))
    } else if a0.and_then(operand_imm_i32) == Some(1) {
        a1.and_then(|o| read_src_val(add_inst, o))
    } else {
        None
    };
    let Some(iter_phi_val) = iter_phi_val else {
        return false;
    };
    let Some(&DefSite::Phi(hb, pi)) = defs.get(&iter_phi_val) else {
        return false;
    };
    if hb != header {
        return false;
    }
    let phi = &p.blocks[hb].phis[pi];
    let Some(&pre_arg) = phi.args.get(preheader_pred_idx) else {
        return false;
    };
    if !is_zero_const(pre_arg, defs, p) {
        return false;
    }

    // 2. Verify every external real use of `root_val` is ONLY a timeout compare
    //    (`v_cmp_le_u32 limit, iter` / `v_cmp_lt_u32 limit, iter` / `v_cmp_ge_u32 iter, limit` / `v_cmp_gt_u32 iter, limit`).
    let mut work = VecDeque::new();
    let mut seen = HashSet::new();
    work.push_back(root_val);
    seen.insert(root_val);
    let mut saw_cmp = false;
    while let Some(v) = work.pop_front() {
        if other_rq_inputs.contains(&v) {
            return false;
        }
        for (bi, block) in p.blocks.iter().enumerate() {
            if loop_blocks.contains(&bi) || other_skipped.contains(&bi) {
                continue;
            }
            if st.bools.disjoint(loop_reach, st.reach[bi]) {
                continue;
            }
            for phi in &block.phis {
                if phi.args.contains(&v) && seen.insert(phi.value) {
                    work.push_back(phi.value);
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                let guard = st.guards[bi][ii];
                if let Some(g) = guard
                    && st.bools.disjoint(loop_reach, g)
                {
                    continue;
                }
                for &(reg, rv) in &inst.reads {
                    if rv != v {
                        continue;
                    }
                    if is_old_vgpr_carry_read(inst, reg) {
                        if !guard.is_none_or(|g| st.bools.entails(loop_reach, g))
                            && let Some(&(_, wv)) = inst.writes.iter().find(|&&(wr, _)| wr == reg)
                            && seen.insert(wv)
                        {
                            work.push_back(wv);
                        }
                        continue;
                    }
                    let is_timeout_cmp = match inst.name() {
                        "v_cmp_le_u32" | "v_cmp_lt_u32" => {
                            inst_src(inst, 1).and_then(|o| read_src_val(inst, o)) == Some(v)
                        }
                        "v_cmp_ge_u32" | "v_cmp_gt_u32" => {
                            inst_src(inst, 0).and_then(|o| read_src_val(inst, o)) == Some(v)
                        }
                        _ => false,
                    };
                    if is_timeout_cmp {
                        saw_cmp = true;
                    } else {
                        return false;
                    }
                }
            }
        }
    }
    saw_cmp
}

/// Traces `bvh_inst`'s 64-bit node pointer low dword (`v_add_co_u32(v_lshlrev_b64(5, [base256:0]), cur_node)`)
/// back to `(tlas_base_256_in_preheader, cur_node_ptr_at_bvh)`.
fn extract_bvh_tlas_and_node(
    addr_lo: Value,
    header: usize,
    preheader_pred_idx: usize,
    loop_blocks: &HashSet<usize>,
    defs: &HashMap<Value, DefSite>,
    p: &Program,
) -> (Option<Value>, Option<Value>) {
    let Some(&DefSite::Inst(ab, ai)) = defs.get(&addr_lo) else {
        return (None, None);
    };
    let add_inst = &p.blocks[ab].insts[ai];
    if !matches!(add_inst.name(), "v_add_co_u32" | "v_add_nc_u32") {
        return (None, None);
    }
    let a0 = inst_src(add_inst, 0).and_then(|o| read_src_val(add_inst, o));
    let a1 = inst_src(add_inst, 1).and_then(|o| read_src_val(add_inst, o));
    let check_shift = |v: Value| -> Option<Value> {
        let &DefSite::Inst(sb, si) = defs.get(&v)? else {
            return None;
        };
        let sh = &p.blocks[sb].insts[si];
        if sh.name() != "v_lshlrev_b64" {
            return None;
        }
        if inst_src(sh, 0).and_then(operand_imm_i32) != Some(5) {
            return None;
        }
        let base_lo = inst_src(sh, 1).and_then(|o| read_src_val(sh, o))?;
        let (pre_base, _) =
            resolve_preheader_val(base_lo, header, preheader_pred_idx, loop_blocks, defs, p)?;
        Some(pre_base)
    };
    if let Some(v0) = a0
        && let Some(tb) = check_shift(v0)
    {
        return (Some(tb), a1);
    }
    if let Some(v1) = a1
        && let Some(tb) = check_shift(v1)
    {
        return (Some(tb), a0);
    }
    (None, None)
}

/// Finds blocks strictly inside the non-opaque any-hit branch (`v_and_or_b32 _, meta, 1, _`
/// followed by `v_cmpx_ne_u32 exec, 1, _` and `s_cbranch_execz join`) within `loop_blocks`.
fn find_anyhit_blocks(
    loop_blocks: &HashSet<usize>,
    p: &Program,
    st: &Structured,
) -> HashSet<usize> {
    let mut out = HashSet::new();
    for &bi in loop_blocks {
        let insts = &p.blocks[bi].insts;
        let has_opaque_test = insts.windows(2).any(|w| {
            w[0].name() == "v_and_or_b32"
                && inst_src(&w[0], 1).and_then(operand_imm_i32) == Some(1)
                && w[1].name() == "v_cmpx_ne_u32"
                && inst_src(&w[1], 0).and_then(operand_imm_i32) == Some(1)
        }) || (insts
            .iter()
            .any(|i| i.name() == "v_and_or_b32" && inst_src(i, 1).and_then(operand_imm_i32) == Some(1))
            && insts
                .iter()
                .any(|i| i.name() == "v_cmpx_ne_u32" && inst_src(i, 0).and_then(operand_imm_i32) == Some(1)));
        if !has_opaque_test {
            continue;
        }
        // In Xbox DXC's structured CFG, `bi` ends with `s_cbranch_execz join`
        // (`taken = join`, `not_taken = anyhit_entry`). Every block reachable
        // from `anyhit_entry` without passing through `join` is inside the
        // non-opaque any-hit body.
        let LaneExit::Branch { taken, not_taken, .. } = st.exits[bi] else {
            continue;
        };
        let (join, entry) = (taken, not_taken);
        if !loop_blocks.contains(&entry) || entry == join {
            continue;
        }
        let mut q = VecDeque::new();
        if out.insert(entry) {
            q.push_back(entry);
        }
        while let Some(cur) = q.pop_front() {
            let succs: Vec<usize> = match st.exits[cur] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch { taken: t, not_taken: f, .. } => vec![t, f],
                LaneExit::End | LaneExit::Indirect => vec![],
            };
            for s in succs {
                if s != join && loop_blocks.contains(&s) && out.insert(s) {
                    q.push_back(s);
                }
            }
        }
    }
    out
}

/// Classifies a closest-hit live-out `Value` by walking backwards through
/// in-loop `Phi`, `v_mov_b32`, `s_mov_b32`, and `v_cndmask_b32` nodes until
/// reaching preheader values or terminal hit expressions.
#[allow(clippy::too_many_arguments)]
fn classify_closest_live_out(
    v: Value,
    header: usize,
    preheader_pred_idx: usize,
    loop_blocks: &HashSet<usize>,
    anyhit_blocks: &HashSet<usize>,
    defs: &HashMap<Value, DefSite>,
    p: &Program,
    t_hit: Value,
    bary_u_hit: Option<Value>,
    bary_v_hit: Option<Value>,
    ff_hit: Option<Value>,
    cur_inst: &HashSet<Value>,
    cur_tri: &HashSet<Value>,
    has_anyhit_loads: bool,
) -> Option<RayQueryOut> {
    let mut work = VecDeque::new();
    let mut seen = HashSet::new();
    let mut preheaders: Vec<Value> = Vec::new();
    let mut leaves: Vec<(Value, usize)> = Vec::new();
    let mut saw_t = false;
    let mut saw_u = false;
    let mut saw_v = false;
    let mut saw_ff = false;
    let mut saw_inst = false;
    let mut saw_tri = false;

    work.push_back(v);
    seen.insert(v);
    while let Some(cur) = work.pop_front() {
        if cur == t_hit {
            saw_t = true;
            continue;
        }
        if Some(cur) == bary_u_hit {
            saw_u = true;
            continue;
        }
        if Some(cur) == bary_v_hit {
            saw_v = true;
            continue;
        }
        if Some(cur) == ff_hit {
            saw_ff = true;
            continue;
        }
        if cur_inst.contains(&cur) {
            saw_inst = true;
            continue;
        }
        if cur_tri.contains(&cur) {
            saw_tri = true;
            continue;
        }
        if is_outside(cur, loop_blocks, defs) {
            if !preheaders.contains(&cur) {
                preheaders.push(cur);
            }
            continue;
        }
        let &def = defs.get(&cur)?;
        match def {
            DefSite::Phi(bi, pi) if bi == header => {
                let pre = *p.blocks[bi].phis[pi].args.get(preheader_pred_idx)?;
                if !preheaders.contains(&pre) {
                    preheaders.push(pre);
                }
                for (ai, &a) in p.blocks[bi].phis[pi].args.iter().enumerate() {
                    if ai != preheader_pred_idx && seen.insert(a) {
                        work.push_back(a);
                    }
                }
            }
            DefSite::Phi(bi, pi) => {
                for &a in &p.blocks[bi].phis[pi].args {
                    if seen.insert(a) {
                        work.push_back(a);
                    }
                }
            }
            DefSite::Inst(bi, ii) => {
                if anyhit_blocks.contains(&bi) {
                    leaves.push((cur, bi));
                    continue;
                }
                let inst = &p.blocks[bi].insts[ii];
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" => {
                        if let Some(s) = inst_src(inst, 0).and_then(|o| read_src_val(inst, o)) {
                            if seen.insert(s) {
                                work.push_back(s);
                            }
                        } else {
                            leaves.push((cur, bi));
                        }
                    }
                    "v_cndmask_b32" => {
                        let a0 = inst_src(inst, 0).and_then(|o| read_src_val(inst, o));
                        let a1 = inst_src(inst, 1).and_then(|o| read_src_val(inst, o));
                        if a0.is_none() && a1.is_none() {
                            leaves.push((cur, bi));
                        } else {
                            if let Some(x) = a0
                                && seen.insert(x)
                            {
                                work.push_back(x);
                            }
                            if let Some(x) = a1
                                && seen.insert(x)
                            {
                                work.push_back(x);
                            }
                        }
                    }
                    _ => {
                        leaves.push((cur, bi));
                    }
                }
            }
            DefSite::Input => {
                if !preheaders.contains(&cur) {
                    preheaders.push(cur);
                }
            }
        }
    }

    let kinds = u8::from(saw_t)
        + u8::from(saw_u)
        + u8::from(saw_v)
        + u8::from(saw_ff)
        + u8::from(saw_inst)
        + u8::from(saw_tri);
    let non_anyhit_leaves = leaves.iter().any(|&(_, bi)| !anyhit_blocks.contains(&bi));
    if non_anyhit_leaves {
        return None;
    }
    if kinds == 1 {
        if saw_t {
            return Some(RayQueryOut::CommittedT);
        }
        if preheaders.len() <= 1 {
            let pre = preheaders.first().copied();
            if saw_u {
                return Some(RayQueryOut::BaryU(pre));
            }
            if saw_v {
                return Some(RayQueryOut::BaryV(pre));
            }
            if saw_ff {
                return Some(RayQueryOut::FrontFaceCode(pre));
            }
            if saw_inst {
                return Some(RayQueryOut::InstanceNodePtr(pre));
            }
            if saw_tri {
                return Some(RayQueryOut::TriangleNodePtr(pre));
            }
        }
        return None;
    }
    if kinds == 0 && has_anyhit_loads && !leaves.is_empty() && preheaders.len() == 1 {
        return Some(RayQueryOut::PreheaderVal(preheaders[0]));
    }
    None
}

/// Detects pure-opaque RDNA2 BVH traversal loops in `p` that can be soundly
/// replaced by a single SM 6.6 DXR 1.1 inline `RayQuery`.
///
/// Any loop with inline any-hit logic (`buffer_load*`, `image_*`), external
/// stores, unsupported live-out values (such as raw RDNA2 instance/triangle
/// node pointers dereferenced after the loop), or ambiguous ray parameters is
/// rejected and falls back cleanly to software `intersect.rs` traversal.
pub(crate) fn detect_rayquery_loops(
    p: &Program,
    st: &Structured,
    res: &Resources,
) -> Vec<RayQueryLoop> {
    if res.bvh.is_empty() {
        return Vec::new();
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; p.blocks.len()];
    for (idx, &b) in order.iter().enumerate() {
        rpo[b] = idx;
    }

    // Build Value -> DefSite map.
    let mut defs: HashMap<Value, DefSite> = HashMap::new();
    for &(_, v) in &p.inputs {
        defs.insert(v, DefSite::Input);
    }
    for (bi, block) in p.blocks.iter().enumerate() {
        for (pi, phi) in block.phis.iter().enumerate() {
            defs.insert(phi.value, DefSite::Phi(bi, pi));
        }
        for (ii, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, DefSite::Inst(bi, ii));
            }
        }
    }

    // Pre-scan all natural BVH loops for dead `global_load_dwordx4` (addr | 48)
    // metadata header phis: in Xbox DXC's RDNA2 BVH loop, `if (kind != 4)` loads
    // `v[m0..m3]` and only `if (kind == 6)` / `if (kind < 4)` reads them, so the
    // loop header phi for `v[m0..m3]` is never live on loop entry.
    let mut dead_bvh_meta_phis: HashSet<Value> = HashSet::new();
    for &bh in &order {
        let b_preds: Vec<usize> = p.blocks[bh]
            .preds
            .iter()
            .copied()
            .filter(|&q| rpo[q] != usize::MAX && rpo[bh] <= rpo[q])
            .collect();
        if b_preds.is_empty() {
            continue;
        }
        let mut lb = HashSet::new();
        lb.insert(bh);
        let mut q = VecDeque::new();
        for bp in b_preds {
            if lb.insert(bp) {
                q.push_back(bp);
            }
        }
        while let Some(cur) = q.pop_front() {
            for &pred in &p.blocks[cur].preds {
                if rpo[pred] != usize::MAX && lb.insert(pred) {
                    q.push_back(pred);
                }
            }
        }
        let mut has_bvh64 = false;
        let mut meta_regs: HashSet<Reg> = HashSet::new();
        for &bi in &lb {
            for inst in &p.blocks[bi].insts {
                if inst.name() == "image_bvh64_intersect_ray" {
                    has_bvh64 = true;
                } else if inst.name() == "global_load_dwordx4" {
                    let is_off48 = inst.reads.iter().any(|(_, rv)| {
                        matches!(defs.get(rv), Some(&DefSite::Inst(ob, oi)) if {
                            let oi_inst = &p.blocks[ob].insts[oi];
                            oi_inst.name() == "v_or_b32"
                                && (inst_src(oi_inst, 0).and_then(operand_imm_i32) == Some(48)
                                    || inst_src(oi_inst, 1).and_then(operand_imm_i32) == Some(48))
                        })
                    });
                    if is_off48 {
                        for &(r, _) in &inst.writes {
                            if matches!(r, Reg::V(_)) {
                                meta_regs.insert(r);
                            }
                        }
                    }
                }
            }
        }
        if !has_bvh64 || meta_regs.is_empty() {
            continue;
        }
        for phi in &p.blocks[bh].phis {
            if !meta_regs.contains(&phi.reg) {
                continue;
            }
            // Confirm `phi.value` is never directly consumed by an instruction in `lb`
            // (it only feeds the `kind != 4` merge phi where the `global_load_dwordx4` overwrites it).
            let direct_inst_read = lb.iter().any(|&bi| {
                p.blocks[bi].insts.iter().enumerate().any(|(ii, inst)| {
                    let g = st.guards[bi][ii];
                    inst.reads
                        .iter()
                        .any(|&(r, rv)| rv == phi.value && !is_dead_old_vgpr_read(inst, r, g))
                })
            });
            if !direct_inst_read {
                dead_bvh_meta_phis.insert(phi.value);
            }
        }
    }

    let mut out: Vec<RayQueryLoop> = Vec::new();
    let mut claimed: HashSet<usize> = HashSet::new();
    let mut claimed_inputs: HashSet<Value> = HashSet::new();

    // Fixed-point loop: lowering a later loop (e.g. Loop 3) eliminates its
    // scratch-register header phis, proving an earlier loop's (e.g. Loop 1's)
    // scratch VGPR live-outs are dead.
    loop {
        let before_len = out.len();
        // Process in reverse RPO so downstream loops resolve before upstream loops.
        for &header in order.iter().rev() {
        if claimed.contains(&header) {
            continue;
        }
        let back_preds: Vec<usize> = p.blocks[header]
            .preds
            .iter()
            .copied()
            .filter(|&q| rpo[q] != usize::MAX && rpo[header] <= rpo[q])
            .collect();
        if back_preds.is_empty() {
            continue;
        }
        let fwd_preds: Vec<(usize, usize)> = p.blocks[header]
            .preds
            .iter()
            .enumerate()
            .filter(|&(_, &q)| rpo[q] != usize::MAX && rpo[q] < rpo[header])
            .map(|(pi, &q)| (pi, q))
            .collect();
        if fwd_preds.len() != 1 {
            continue;
        }
        let (preheader_pred_idx, preheader) = fwd_preds[0];

        // Natural loop body via reverse BFS from back-edge predecessors.
        let mut loop_blocks = HashSet::new();
        loop_blocks.insert(header);
        let mut q = VecDeque::new();
        for bp in back_preds {
            if loop_blocks.insert(bp) {
                q.push_back(bp);
            }
        }
        while let Some(cur) = q.pop_front() {
            for &pred in &p.blocks[cur].preds {
                if rpo[pred] != usize::MAX && loop_blocks.insert(pred) {
                    q.push_back(pred);
                }
            }
        }

        // Must be disjoint from already-claimed loops and single-entry at `header`.
        if loop_blocks.iter().any(|b| claimed.contains(b)) {
            continue;
        }
        let single_entry = loop_blocks.iter().all(|&b| {
            b == header || p.blocks[b].preds.iter().all(|pred| loop_blocks.contains(pred))
        });
        if !single_entry {
            continue;
        }

        // Must have a single exiting edge `(latch -> exit)` leaving `loop_blocks`.
        let mut exit_edges = Vec::new();
        for &b in &loop_blocks {
            let succs: Vec<usize> = match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
                LaneExit::End | LaneExit::Indirect => vec![],
            };
            for s in succs {
                if !loop_blocks.contains(&s) {
                    exit_edges.push((b, s));
                }
            }
        }
        if exit_edges.len() != 1 {
            continue;
        }
        let (latch, exit) = exit_edges[0];
        if rpo[exit] == usize::MAX {
            continue;
        }

        // Inspect instructions inside `loop_blocks`:
        // - exactly one `image_bvh64_intersect_ray` with `BvhNodes::Memory`
        // - zero external stores, atomics, barriers, or 32-bit `image_bvh_intersect_ray`
        // - read-only `buffer_load*`/`tbuffer_load*`/`image_load*`/`image_sample*` are
        //   permitted only when closest-hit lowering is enabled (runtime TLAS-guarded).
        let mut bvh_site: Option<(usize, usize)> = None;
        let mut has_anyhit_loads = false;
        let mut valid_body = true;
        for &bi in &loop_blocks {
            for (ii, inst) in p.blocks[bi].insts.iter().enumerate() {
                let name = inst.name();
                if name == "image_bvh64_intersect_ray" {
                    if bvh_site.is_some() {
                        valid_body = false;
                        break;
                    }
                    let is_mem = res
                        .bvh
                        .iter()
                        .any(|&(site, kind)| site == (bi, ii) && matches!(kind, BvhNodes::Memory { .. }));
                    if !is_mem {
                        valid_body = false;
                        break;
                    }
                    bvh_site = Some((bi, ii));
                } else if name == "image_bvh_intersect_ray"
                    || name.starts_with("global_store")
                    || name.starts_with("flat_store")
                    || name.starts_with("buffer_store")
                    || name.starts_with("tbuffer_store")
                    || name.starts_with("image_store")
                    || name.contains("_atomic")
                    || name == "s_barrier"
                {
                    valid_body = false;
                    break;
                } else if name.starts_with("buffer_")
                    || name.starts_with("tbuffer_")
                    || name.starts_with("image_")
                {
                    if !dxr_trace_closest_enabled() {
                        valid_body = false;
                        break;
                    }
                    has_anyhit_loads = true;
                }
            }
            if !valid_body {
                break;
            }
        }
        let Some((bvh_b, bvh_i)) = bvh_site else {
            continue;
        };
        if !valid_body {
            continue;
        }

        // Extract the 12 VGPR operands of `image_bvh64_intersect_ray`.
        let bvh_inst = &p.blocks[bvh_b].insts[bvh_i];
        let Fields::Image { data, addr, .. } = &bvh_inst.fields else {
            continue;
        };
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != 12 {
            continue;
        }
        let Operand::Vector { reg: dst_reg, .. } = *data else {
            continue;
        };
        let Some(bvh_num) = bvh_inst.write(Reg::V(dst_reg)) else {
            continue;
        };
        let Some(bvh_denom) = bvh_inst.write(Reg::V(dst_reg + 1)) else {
            continue;
        };
        let bvh_u_num = bvh_inst.write(Reg::V(dst_reg + 2));
        let bvh_v_num = bvh_inst.write(Reg::V(dst_reg + 3));
        let (tlas_base_256, cur_node_at_bvh) = bvh_inst
            .read(Reg::V(regs[0]))
            .map(|lo| extract_bvh_tlas_and_node(lo, header, preheader_pred_idx, &loop_blocks, &defs, p))
            .unwrap_or((None, None));
        let Some(extent_at_bvh) = bvh_inst.read(Reg::V(regs[2])) else {
            continue;
        };

        // Trace ray extent (tmax), origin[0..3], direction[0..3] back to preheader.
        let Some((tmax, extent_phi)) = resolve_preheader_val(
            extent_at_bvh,
            header,
            preheader_pred_idx,
            &loop_blocks,
            &defs,
            p,
        ) else {
            continue;
        };
        let mut origin = [Value(0); 3];
        let mut direction = [Value(0); 3];
        let mut ray_ok = true;
        for k in 0..3 {
            let Some(ov) = bvh_inst.read(Reg::V(regs[3 + k])) else {
                ray_ok = false;
                break;
            };
            let Some((pre_o, _)) =
                resolve_preheader_val(ov, header, preheader_pred_idx, &loop_blocks, &defs, p)
            else {
                ray_ok = false;
                break;
            };
            origin[k] = pre_o;

            let Some(dv) = bvh_inst.read(Reg::V(regs[6 + k])) else {
                ray_ok = false;
                break;
            };
            let Some((pre_d, _)) =
                resolve_preheader_val(dv, header, preheader_pred_idx, &loop_blocks, &defs, p)
            else {
                ray_ok = false;
                break;
            };
            direction[k] = pre_d;
        }
        if !ray_ok {
            continue;
        }

        // Find the triangle-hit block: `inv_denom = v_rcp_f32(bvh_denom)`, `t_hit = v_mul*_f32(inv_denom, bvh_num)`.
        let mut tri_info: Option<(usize, Value, Value)> = None;
        for &bi in &loop_blocks {
            let mut inv_denom = None;
            for inst in &p.blocks[bi].insts {
                if inst.name() == "v_rcp_f32"
                    && inst_src(inst, 0).and_then(|o| read_src_val(inst, o)) == Some(bvh_denom)
                {
                    inv_denom = inst_dst_val(inst);
                } else if matches!(inst.name(), "v_mul_legacy_f32" | "v_mul_f32")
                    && let Some(inv_d) = inv_denom
                {
                    let a0 = inst_src(inst, 0).and_then(|o| read_src_val(inst, o));
                    let a1 = inst_src(inst, 1).and_then(|o| read_src_val(inst, o));
                    if (a0 == Some(inv_d) && a1 == Some(bvh_num))
                        || (a1 == Some(inv_d) && a0 == Some(bvh_num))
                    {
                        tri_info = inst_dst_val(inst).map(|t_val| (bi, inv_d, t_val));
                        break;
                    }
                }
            }
            if tri_info.is_some() {
                break;
            }
        }
        let Some((tri_b, inv_denom, t_hit)) = tri_info else {
            continue;
        };

        // Inside `tri_b`, extract `tmin` and (for pure-opaque single-block loops) `reject_mask`, `t_upd`, `hit_phi`, `hit_upd`.
        let mut tmin: Option<TminSource> = None;
        let mut reject_mask: Option<Value> = None;
        let mut t_upd: Option<Value> = None;
        for inst in &p.blocks[tri_b].insts {
            match inst.name() {
                "v_cmp_gt_f32" => {
                    let s0 = inst_src(inst, 0);
                    let s1 = inst_src(inst, 1);
                    if s1.and_then(|o| read_src_val(inst, o)) == Some(t_hit) {
                        if s0.and_then(operand_imm_i32) == Some(0) {
                            tmin = Some(TminSource::Zero);
                        } else if let Some(v) = s0.and_then(|o| read_src_val(inst, o))
                            && is_outside(v, &loop_blocks, &defs)
                        {
                            tmin = Some(TminSource::Val(v));
                        }
                    }
                }
                "v_cmp_lt_f32" => {
                    let s0 = inst_src(inst, 0);
                    let s1 = inst_src(inst, 1);
                    if s0.and_then(|o| read_src_val(inst, o)) == Some(t_hit) {
                        if s1.and_then(operand_imm_i32) == Some(0) {
                            tmin = Some(TminSource::Zero);
                        } else if let Some(v) = s1.and_then(|o| read_src_val(inst, o))
                            && is_outside(v, &loop_blocks, &defs)
                        {
                            tmin = Some(TminSource::Val(v));
                        }
                    }
                }
                "v_cndmask_b32" => {
                    let a0 = inst_src(inst, 0).and_then(|o| read_src_val(inst, o));
                    let a1 = inst_src(inst, 1).and_then(|o| read_src_val(inst, o));
                    if a0 == Some(t_hit) && a1 == Some(extent_at_bvh) {
                        t_upd = inst_dst_val(inst);
                        reject_mask = cndmask_cond_val(inst);
                    }
                }
                _ => {}
            }
        }
        let Some(tmin) = tmin else {
            continue;
        };

        let mut accept_first_hit = false;
        let mut hit_phi: Option<Value> = None;
        let mut hit_upd: Option<Value> = None;
        if let Some(rm) = reject_mask {
            for inst in &p.blocks[tri_b].insts {
                if inst.name() != "v_cndmask_b32" {
                    continue;
                }
                if cndmask_cond_val(inst) != Some(rm) {
                    continue;
                }
                if inst_dst_val(inst) == t_upd {
                    continue;
                }
                let s0 = inst_src(inst, 0);
                let s1 = inst_src(inst, 1);
                // `v_cndmask_b32 state, 0, 3, reject_mask` -> accept first hit and stop loop!
                if s0.and_then(operand_imm_i32) == Some(0) && s1.and_then(operand_imm_i32) == Some(3) {
                    accept_first_hit = true;
                    continue;
                }
                // `v_cndmask_b32 hit_node, cur_tri_ptr, hit_node_phi, reject_mask`
                if let Some(old_hit) = s1.and_then(|o| read_src_val(inst, o))
                    && let Some((pre_hit, Some(hp))) = resolve_preheader_val(
                        old_hit,
                        header,
                        preheader_pred_idx,
                        &loop_blocks,
                        &defs,
                        p,
                    )
                    && is_zero_const(pre_hit, &defs, p)
                {
                    hit_phi = Some(hp);
                    hit_upd = inst_dst_val(inst);
                }
            }
        }
        let pure_shadow_shape = t_upd.is_some() && hit_phi.is_some() && hit_upd.is_some() && !has_anyhit_loads;
        if !pure_shadow_shape && !dxr_trace_closest_enabled() {
            continue;
        }

        // For closest-hit loops, extract `bary_u_hit`, `bary_v_hit`, `ff_hit`, `cur_inst`, `cur_tri`.
        let mut bary_u_hit: Option<Value> = None;
        let mut bary_v_hit: Option<Value> = None;
        let mut ff_hit: Option<Value> = None;
        let mut cur_inst_seeds: Vec<Value> = Vec::new();
        let mut cur_tri_seeds: Vec<Value> = Vec::new();
        for &bi in &loop_blocks {
            let insts = &p.blocks[bi].insts;
            let mut eq6_cond: Option<Value> = None;
            let mut mov_fe: HashSet<Value> = HashSet::new();
            for (ii, inst) in insts.iter().enumerate() {
                match inst.name() {
                    "v_mul_legacy_f32" | "v_mul_f32" => {
                        let a0 = inst_src(inst, 0).and_then(|o| read_src_val(inst, o));
                        let a1 = inst_src(inst, 1).and_then(|o| read_src_val(inst, o));
                        if let Some(bu) = bvh_u_num
                            && ((a0 == Some(inv_denom) && a1 == Some(bu))
                                || (a1 == Some(inv_denom) && a0 == Some(bu)))
                        {
                            bary_u_hit = inst_dst_val(inst);
                        }
                        if let Some(bv) = bvh_v_num
                            && ((a0 == Some(inv_denom) && a1 == Some(bv))
                                || (a1 == Some(inv_denom) && a0 == Some(bv)))
                        {
                            bary_v_hit = inst_dst_val(inst);
                        }
                    }
                    "v_mov_b32" => {
                        if inst_src(inst, 0).and_then(operand_imm_i32) == Some(0xfe)
                            && let Some(d) = inst_dst_val(inst)
                        {
                            mov_fe.insert(d);
                        }
                    }
                    "v_cmp_eq_u32" => {
                        if inst_src(inst, 0).and_then(operand_imm_i32) == Some(6)
                            || inst_src(inst, 1).and_then(operand_imm_i32) == Some(6)
                        {
                            eq6_cond = inst.writes.first().map(|(_, v)| *v);
                        }
                    }
                    "v_cndmask_b32" => {
                        let s0 = inst_src(inst, 0);
                        let s1 = inst_src(inst, 1);
                        let is_ff_sel = s0.and_then(operand_imm_i32) == Some(0xff)
                            && (s1.and_then(operand_imm_i32) == Some(0xfe)
                                || s1.and_then(|o| read_src_val(inst, o)).is_some_and(|v| mov_fe.contains(&v)));
                        if is_ff_sel && let Some(sel_v) = inst_dst_val(inst) {
                            let mut fv = sel_v;
                            for later in &insts[ii + 1..] {
                                if later.name() == "v_xor_b32"
                                    && (inst_src(later, 0).and_then(|o| read_src_val(later, o)) == Some(sel_v)
                                        || inst_src(later, 1).and_then(|o| read_src_val(later, o)) == Some(sel_v))
                                    && let Some(xv) = inst_dst_val(later)
                                {
                                    fv = xv;
                                    break;
                                }
                            }
                            ff_hit = Some(fv);
                        }
                        if let Some(cond) = eq6_cond
                            && cndmask_cond_val(inst) == Some(cond)
                            && let Some(node_v) = cur_node_at_bvh
                            && let Some(dst) = inst_dst_val(inst)
                        {
                            if s1.and_then(|o| read_src_val(inst, o)) == Some(node_v) {
                                cur_inst_seeds.push(dst);
                            } else if s0.and_then(|o| read_src_val(inst, o)) == Some(node_v) {
                                cur_tri_seeds.push(dst);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Also propagate `cur_inst` / `cur_tri` through their in-loop `Phi`s (e.g.
        // merging across the `kind != 4` branch before entering `tri_b`).
        let mut cur_inst_set: HashSet<Value> = cur_inst_seeds.iter().copied().collect();
        let mut cur_tri_set: HashSet<Value> = cur_tri_seeds.iter().copied().collect();
        let mut pt_changed = true;
        while pt_changed {
            pt_changed = false;
            for &bi in &loop_blocks {
                for phi in &p.blocks[bi].phis {
                    if bi == header {
                        continue;
                    }
                    if !cur_inst_set.contains(&phi.value) && phi.args.iter().any(|a| cur_inst_set.contains(a)) {
                        cur_inst_set.insert(phi.value);
                        pt_changed = true;
                    }
                    if !cur_tri_set.contains(&phi.value) && phi.args.iter().any(|a| cur_tri_set.contains(a)) {
                        cur_tri_set.insert(phi.value);
                        pt_changed = true;
                    }
                }
            }
        }

        // Extract 8-bit `instance_mask` from instance block (`meta.x >> shift`, where `meta.x`
        // came from `global_load_dwordx4` at `addr | 48`).
        let mut inst_meta_x: HashSet<Value> = HashSet::new();
        for &bi in &loop_blocks {
            for inst in &p.blocks[bi].insts {
                if inst.name() == "global_load_dwordx4" {
                    // Check if address low dword was `v_or_b32 _, 48, _`.
                    let is_off48 = inst.reads.iter().any(|(_, rv)| {
                        matches!(defs.get(rv), Some(&DefSite::Inst(ob, oi)) if {
                            let oi_inst = &p.blocks[ob].insts[oi];
                            oi_inst.name() == "v_or_b32"
                                && (inst_src(oi_inst, 0).and_then(operand_imm_i32) == Some(48)
                                    || inst_src(oi_inst, 1).and_then(operand_imm_i32) == Some(48))
                        })
                    });
                    if is_off48 && let Some(v0) = inst.writes.first().map(|(_, v)| *v) {
                        inst_meta_x.insert(v0);
                    }
                }
            }
        }
        // Propagate `inst_meta_x` across in-loop merge phis (since the load at
        // `kind != 4` merges before the `kind == 6` instance block reads `v19`).
        let mut meta_changed = true;
        while meta_changed {
            meta_changed = false;
            for &bi in &loop_blocks {
                for phi in &p.blocks[bi].phis {
                    if !inst_meta_x.contains(&phi.value)
                        && phi.args.iter().any(|a| inst_meta_x.contains(a))
                    {
                        inst_meta_x.insert(phi.value);
                        meta_changed = true;
                    }
                }
            }
        }
        let mut instance_mask: Option<MaskSource> = None;
        for &bi in &loop_blocks {
            let block = &p.blocks[bi];
            for (ii, inst) in block.insts.iter().enumerate() {
                if inst.name() == "v_lshrrev_b32"
                    && let Some(shift) = inst_src(inst, 0).and_then(operand_imm_i32)
                    && (24..=31).contains(&shift)
                    && let Some(src_v) = inst_src(inst, 1).and_then(|o| read_src_val(inst, o))
                    && inst_meta_x.contains(&src_v)
                    && let Some(shifted_v) = inst_dst_val(inst)
                {
                    if shift > 24 {
                        // Single-bit test: `(meta.x >> shift) & 1` -> `1 << (shift - 24)`.
                        instance_mask = Some(MaskSource::Const(1u32 << (shift - 24)));
                    } else {
                        // `(meta.x >> 24) & mask`: find subsequent `v_and_b32` reading `shifted_v`.
                        for later in &block.insts[ii + 1..] {
                            if later.name() == "v_and_b32" {
                                let a0 = inst_src(later, 0);
                                let a1 = inst_src(later, 1);
                                let other = if a0.and_then(|o| read_src_val(later, o)) == Some(shifted_v) {
                                    a1
                                } else if a1.and_then(|o| read_src_val(later, o)) == Some(shifted_v) {
                                    a0
                                } else {
                                    None
                                };
                                if let Some(op) = other {
                                    if let Some(imm) = operand_imm_i32(op) {
                                        instance_mask = Some(MaskSource::Const((imm as u32) & 0xFF));
                                    } else if let Some(mv) = read_src_val(later, op)
                                        && is_outside(mv, &loop_blocks, &defs)
                                    {
                                        instance_mask = Some(MaskSource::Val(mv));
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    break;
                }
                // `v_and_b32 dst, lit(0xXX000000), meta.x` -> upper-byte mask `0xXX`,
                // OR `v_and_b32 dst, s_lshl_b32(mask, 24), meta.x` -> dynamic mask `MaskSource::Val(mask)`.
                if inst.name() == "v_and_b32" {
                    let a0 = inst_src(inst, 0);
                    let a1 = inst_src(inst, 1);
                    let other_op = if a1.and_then(|o| read_src_val(inst, o)).is_some_and(|v| inst_meta_x.contains(&v)) {
                        a0
                    } else if a0.and_then(|o| read_src_val(inst, o)).is_some_and(|v| inst_meta_x.contains(&v)) {
                        a1
                    } else {
                        None
                    };
                    if let Some(op) = other_op {
                        if let Some(m) = operand_imm_i32(op).map(|x| x as u32)
                            && (m & 0x00FF_FFFF) == 0
                            && (m >> 24) != 0
                        {
                            instance_mask = Some(MaskSource::Const(m >> 24));
                            break;
                        }
                        if let Some(sv) = read_src_val(inst, op)
                            && let Some(&DefSite::Inst(sb, si)) = defs.get(&sv)
                        {
                            let sinst = &p.blocks[sb].insts[si];
                            let dyn_mask = if sinst.name() == "s_lshl_b32"
                                && inst_src(sinst, 1).and_then(operand_imm_i32) == Some(24)
                            {
                                inst_src(sinst, 0).and_then(|o| read_src_val(sinst, o))
                            } else if sinst.name() == "v_lshlrev_b32"
                                && inst_src(sinst, 0).and_then(operand_imm_i32) == Some(24)
                            {
                                inst_src(sinst, 1).and_then(|o| read_src_val(sinst, o))
                            } else {
                                None
                            };
                            if let Some(mv) = dyn_mask
                                && is_outside(mv, &loop_blocks, &defs)
                            {
                                instance_mask = Some(MaskSource::Val(mv));
                                break;
                            }
                        }
                    }
                }
                // `v_cmp_lt_u32 thresh, meta.x` where `thresh` is a contiguous low-bit mask
                // `(1 << k) - 1` with `24 <= k <= 31` (e.g. `0x00FFFFFF` -> `0xFF`,
                // `0x3FFFFFFF` -> `0xC0`, `0x7FFFFFFF` -> `0x80`).
                if matches!(inst.name(), "v_cmp_lt_u32" | "v_cmp_gt_u32") {
                    let (imm_op, val_op) = if inst.name() == "v_cmp_lt_u32" {
                        (inst_src(inst, 0), inst_src(inst, 1))
                    } else {
                        (inst_src(inst, 1), inst_src(inst, 0))
                    };
                    if let Some(thresh) = imm_op.and_then(operand_imm_i32).map(|x| x as u32)
                        && val_op.and_then(|o| read_src_val(inst, o)).is_some_and(|v| inst_meta_x.contains(&v))
                        && thresh >= 0x00FF_FFFF
                        && thresh != u32::MAX
                        && (thresh + 1).is_power_of_two()
                    {
                        let mask = (!thresh) >> 24;
                        if mask != 0 {
                            instance_mask = Some(MaskSource::Const(mask));
                            break;
                        }
                    }
                }
            }
            if instance_mask.is_some() {
                break;
            }
        }
        let Some(instance_mask) = instance_mask else {
            continue;
        };

        // Extract face-culling flags from Xbox DXC's `v_mul_i32_i24 dst, cull_mode, sign`
        // (`0` = none, `1` = cull back-facing, `-1` = cull front-facing), where `sign`
        // comes from the preceding `v_mul_i32_i24 sign, x, (x & 1)` (the scheduler may
        // interleave `v_and_b32` or `v_mov_b32` between the two `v_mul_i32_i24` ops).
        let mut cull_flags: Option<u32> = None;
        for &bi in &loop_blocks {
            let insts = &p.blocks[bi].insts;
            for ii in 1..insts.len() {
                if insts[ii].name() == "v_mul_i32_i24"
                    && let Some(imm) = inst_src(&insts[ii], 0).and_then(operand_imm_i32)
                    && matches!(imm, -1 | 0 | 1)
                    && let Some(sign_v) = inst_src(&insts[ii], 1).and_then(|o| read_src_val(&insts[ii], o))
                    && matches!(
                        defs.get(&sign_v),
                        Some(&DefSite::Inst(sb, si)) if p.blocks[sb].insts[si].name() == "v_mul_i32_i24"
                    )
                {
                    cull_flags = match imm {
                        0 => Some(0),
                        1 => Some(RAY_FLAG_CULL_BACK_FACING_TRIANGLES),
                        -1 => Some(RAY_FLAG_CULL_FRONT_FACING_TRIANGLES),
                        _ => None,
                    };
                    if cull_flags.is_some() {
                        break;
                    }
                }
            }
            if cull_flags.is_some() {
                break;
            }
        }
        let Some(cull_flags) = cull_flags else {
            continue;
        };

        // Collect all in-loop SSA values belonging to `hit_node` and `committed_t` (for pure-opaque shadow loops).
        let hit_chain = match (hit_phi, hit_upd) {
            (Some(hp), Some(hu)) => collect_value_chain(&[hp, hu], &loop_blocks, p),
            _ => HashSet::new(),
        };
        let mut t_seeds = Vec::new();
        if let Some(tu) = t_upd {
            t_seeds.push(tu);
        }
        if let Some(ep) = extent_phi {
            t_seeds.push(ep);
        }
        let t_chain = collect_value_chain(&t_seeds, &loop_blocks, p);
        let anyhit_blocks = if has_anyhit_loads || !pure_shadow_shape {
            find_anyhit_blocks(&loop_blocks, p, st)
        } else {
            HashSet::new()
        };

        // Verify NO `Structured` lane-mask bool outside `loop_blocks` depends on a value defined inside `loop_blocks`.
        let mut masks_clean = true;
        for (bi, block) in p.blocks.iter().enumerate() {
            if loop_blocks.contains(&bi) || rpo[bi] == usize::MAX {
                continue;
            }
            if let LaneExit::Branch { when, .. } = st.exits[bi]
                && bool_uses_loop(when, st, &loop_blocks, &defs)
            {
                masks_clean = false;
                break;
            }
            for guard in &st.guards[bi] {
                if let Some(g) = *guard
                    && bool_uses_loop(g, st, &loop_blocks, &defs)
                {
                    masks_clean = false;
                    break;
                }
            }
            for phi in &block.phis {
                if let Some(args) = st.phi_masks.get(&phi.value)
                    && args.iter().any(|&a| bool_uses_loop(a, st, &loop_blocks, &defs))
                {
                    masks_clean = false;
                    break;
                }
            }
            if !masks_clean {
                break;
            }
        }
        if !masks_clean {
            continue;
        }

        // Collect EVERY data `Value` defined in `loop_blocks` and read outside `loop_blocks`.
        let mut live_out_vals: Vec<Value> = Vec::new();
        let mut live_out_seen: HashSet<Value> = HashSet::new();
        for (bi, block) in p.blocks.iter().enumerate() {
            if loop_blocks.contains(&bi) || rpo[bi] == usize::MAX {
                continue;
            }
            for phi in &block.phis {
                if matches!(phi.reg, Reg::Scc | Reg::S(EXEC) | Reg::S(127) | Reg::S(VCC) | Reg::S(107) | Reg::S(M0)) {
                    continue;
                }
                for &a in &phi.args {
                    if !is_outside(a, &loop_blocks, &defs) && live_out_seen.insert(a) {
                        live_out_vals.push(a);
                    }
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                let guard = st.guards[bi][ii];
                for &(reg, rv) in &inst.reads {
                    if matches!(reg, Reg::Scc | Reg::S(EXEC) | Reg::S(127) | Reg::S(VCC) | Reg::S(107) | Reg::S(M0)) {
                        continue;
                    }
                    if is_dead_old_vgpr_read(inst, reg, guard) {
                        continue;
                    }
                    if !is_outside(rv, &loop_blocks, &defs) && live_out_seen.insert(rv) {
                        live_out_vals.push(rv);
                    }
                }
            }
        }

        let loop_reach = st.reach[header];
        let mut live_outs = Vec::new();
        let mut has_real_live_out = false;
        let mut needs_closest_guard = has_anyhit_loads;
        let mut all_live_outs_supported = true;
        for v in live_out_vals {
            if !has_live_use_outside(
                v,
                &loop_blocks,
                &claimed,
                &claimed_inputs,
                &dead_bvh_meta_phis,
                loop_reach,
                p,
                st,
            ) || is_watchdog_flag(v, &loop_blocks, &defs, p)
                || is_watchdog_iter_counter(
                    v,
                    header,
                    preheader_pred_idx,
                    &loop_blocks,
                    &claimed,
                    &claimed_inputs,
                    loop_reach,
                    &defs,
                    p,
                    st,
                )
            {
                live_outs.push((v, RayQueryOut::DeadZero));
            } else if pure_shadow_shape
                && hit_chain.contains(&v)
                && only_status_uses_outside(v, &loop_blocks, &claimed, loop_reach, p, st)
            {
                live_outs.push((v, RayQueryOut::HitStatus));
                has_real_live_out = true;
            } else if pure_shadow_shape && t_chain.contains(&v) {
                live_outs.push((v, RayQueryOut::CommittedT));
                has_real_live_out = true;
            } else if dxr_trace_closest_enabled()
                && let Some(kind) = classify_closest_live_out(
                    v,
                    header,
                    preheader_pred_idx,
                    &loop_blocks,
                    &anyhit_blocks,
                    &defs,
                    p,
                    t_hit,
                    bary_u_hit,
                    bary_v_hit,
                    ff_hit,
                    &cur_inst_set,
                    &cur_tri_set,
                    has_anyhit_loads,
                )
            {
                if !matches!(kind, RayQueryOut::HitStatus | RayQueryOut::DeadZero) {
                    needs_closest_guard = true;
                }
                if !matches!(kind, RayQueryOut::PreheaderVal(_) | RayQueryOut::DeadZero) {
                    has_real_live_out = true;
                }
                live_outs.push((v, kind));
            } else {
                all_live_outs_supported = false;
                break;
            }
        }
        if !all_live_outs_supported || !has_real_live_out {
            continue;
        }
        if needs_closest_guard && tlas_base_256.is_none() {
            continue;
        }

        let const_ray_flags = RAY_FLAG_FORCE_OPAQUE
            | cull_flags
            | if accept_first_hit {
                RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH
            } else {
                0
            };

        claimed.extend(&loop_blocks);
        claimed_inputs.extend(origin);
        claimed_inputs.extend(direction);
        claimed_inputs.insert(tmax);
        if let Some(tb) = tlas_base_256 {
            claimed_inputs.insert(tb);
        }
        if let TminSource::Val(v) = tmin {
            claimed_inputs.insert(v);
        }
        if let MaskSource::Val(v) = instance_mask {
            claimed_inputs.insert(v);
        }
        for &(_, kind) in &live_outs {
            match kind {
                RayQueryOut::BaryU(Some(pre))
                | RayQueryOut::BaryV(Some(pre))
                | RayQueryOut::FrontFaceCode(Some(pre))
                | RayQueryOut::InstanceNodePtr(Some(pre))
                | RayQueryOut::TriangleNodePtr(Some(pre))
                | RayQueryOut::PreheaderVal(pre) => {
                    claimed_inputs.insert(pre);
                }
                _ => {}
            }
        }
        out.push(RayQueryLoop {
            preheader,
            header,
            latch,
            exit,
            loop_blocks,
            origin,
            direction,
            tmax,
            tmin,
            instance_mask,
            const_ray_flags,
            tlas_base_256,
            guard_tlas: needs_closest_guard,
            live_outs,
        });
        }
        if out.len() == before_len {
            break;
        }
    }

    out
}

/// Summary of an RDNA2 BVH traversal loop detected in a translated shader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraversalSummary {
    /// Number of `image_bvh*_intersect_ray` sites in the program.
    pub intersect_sites: usize,
    /// Number of sites that use 64-bit node pointers (`image_bvh64_intersect_ray`).
    pub wide_sites: usize,
    /// True if every BVH site lies inside a loop (canonical stack traversal).
    pub in_loop: bool,
}

/// Inspects a decoded `NativeProgram` for RDNA2 BVH traversal sites so the
/// host and translator can identify hardware-`RayQuery`-eligible trace shaders.
pub fn analyze_bvh_traversal(blocks: &[Block]) -> Option<TraversalSummary> {
    let mut intersect_sites = 0usize;
    let mut wide_sites = 0usize;
    let mut in_loop = true;

    for (bi, block) in blocks.iter().enumerate() {
        let mut block_has_bvh = false;
        for inst in &block.insts {
            let name = inst.name();
            if name == "image_bvh64_intersect_ray" {
                intersect_sites += 1;
                wide_sites += 1;
                block_has_bvh = true;
            } else if name == "image_bvh_intersect_ray" {
                intersect_sites += 1;
                block_has_bvh = true;
            }
        }
        if block_has_bvh {
            // Back-edge check: either this block or an enclosing header has a
            // predecessor at or after this block.
            let has_backedge = blocks[..=bi]
                .iter()
                .any(|b| b.preds.iter().any(|&pred| pred >= bi));
            if !has_backedge {
                in_loop = false;
            }
        }
    }

    (intersect_sites > 0).then_some(TraversalSummary {
        intersect_sites,
        wide_sites,
        in_loop,
    })
}

/// Emits a standalone SM 6.6 DXIL compute shader (`[numthreads(1, 1, 1)]`)
/// that reads one 32-byte ray `(ox, oy, oz, tmin, dx, dy, dz, tmax)` from
/// root SRV `t0, space1`, traces it on hardware RT Cores via `RayQuery`
/// against `t<SLOT_TLAS>, space1`, and writes 8 dwords to root UAV `u0, space1`:
/// `[status, bits(t), bits(u), bits(v), instance_id, primitive_index, front_face, 0]`.
///
/// Used by end-to-end live RTX hardware tests across `victory-shader` and `victory-gpu`.
pub fn build_probe_shader() -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let entry = s.entry;
    let tlas = s.root_tlas_handle();
    let rays = s.root_srv_handle(0);
    let out = s.root_uav_handle(0);

    let undef_i32 = s.m.undef(s.t.i32);
    let zero = s.m.i32(0);
    let off16 = s.m.i32(16);
    let mask_xyzw = s.m.i8(15);
    let align4 = s.m.i32(4);

    // Load ray words 0..3 = (ox, oy, oz, tmin) and 4..7 = (dx, dy, dz, tmax).
    let r0 = s.op(
        entry,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[rays, zero, undef_i32, mask_xyzw, align4],
    );
    let r1 = s.op(
        entry,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[rays, off16, undef_i32, mask_xyzw, align4],
    );
    let ox = s.m.extract(entry, r0, 0);
    let oy = s.m.extract(entry, r0, 1);
    let oz = s.m.extract(entry, r0, 2);
    let tmin = s.m.extract(entry, r0, 3);
    let dx = s.m.extract(entry, r1, 0);
    let dy = s.m.extract(entry, r1, 1);
    let dz = s.m.extract(entry, r1, 2);
    let tmax = s.m.extract(entry, r1, 3);

    let ray_flags = s.m.i32(0);
    let instance_mask = s.m.i32(0xFF);
    let (after, hit) = emit_inline_trace(
        &mut s,
        entry,
        tlas,
        RAY_FLAG_FORCE_OPAQUE,
        ray_flags,
        instance_mask,
        [ox, oy, oz],
        tmin,
        [dx, dy, dz],
        tmax,
    );

    let t_bits = s.m.cast(after, Cast::Bitcast, hit.t, s.t.i32);
    let u_bits = s.m.cast(after, Cast::Bitcast, hit.bary_u, s.t.i32);
    let v_bits = s.m.cast(after, Cast::Bitcast, hit.bary_v, s.t.i32);
    let ff_i32 = s.m.cast(after, Cast::ZExt, hit.front_face, s.t.i32);

    s.op(
        after,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[out, zero, undef_i32, hit.status, t_bits, u_bits, v_bits, mask_xyzw, align4],
    );
    s.op(
        after,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[
            out,
            off16,
            undef_i32,
            hit.instance_id,
            hit.primitive_index,
            ff_i32,
            hit.inst_contrib,
            mask_xyzw,
            align4,
        ],
    );
    s.m.terminate(after, Term::Ret);
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rayquery_probe_shader_passes_dxil_validator() {
        let mut dxil = build_probe_shader();
        assert!(dxil.starts_with(b"DXBC"));
        #[cfg(windows)]
        {
            if let Ok(mut v) = crate::emit::validator::Validator::load(None)
                && let Err(err) = v.validate(&mut dxil)
            {
                panic!("SM 6.6 RayQuery DXIL failed official dxil.dll validation: {err}");
            }
        }
    }

    /// Runs `VICTORY_DXR_TRACE=1` end-to-end on real game RT shadow shaders
    /// (when `D:\Leonida\work\shaders\dxbc` is present), verifying loop
    /// detection, `SLOT_TLAS` emission, `dxil.dll` validation, and full-corpus
    /// lowering safety across every RT shader in the directory.
    #[test]
    fn real_shadow_trace_shaders_lower_to_valid_rayquery_dxil() {
        let dir = std::path::Path::new(r"D:\Leonida\work\shaders\dxbc");
        if !dir.is_dir() {
            return;
        }
        let cases = [
            ("Findirect_light_probes_CS_IrradianceCache_ShadowTrace_ad5ad774_Wrapped.dxbc", 1usize),
            ("Nindirect_light_probes_CS_IrradianceCache_ShadowTrace_WithFar_ad5ad774_Wrapped.dxbc", 2usize),
            ("5sr_tracing_CS_RaytraceShadows_Mixed_22f3acbc_Wrapped.dxbc", 3usize),
            ("7shadowmask_CS_TraceShadowRays_Fullres_f554d195_Wrapped.dxbc", 1usize),
            (";indirect_diffuse_lighting_CS_PPR_Raytrace_20903719_Wrapped.dxbc", 3usize),
            ("Vsr_tracing_CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar_ca043b62_Wrapped.dxbc", 6usize),
            ("pindirect_diffuse_lighting_CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar_43a82a92_Wrapped.dxbc", 3usize),
            ("Eindirect_light_probes_CS_GatherAlphaVBuffer_WithFar_e491b82f_Wrapped.dxbc", 1usize),
        ];
        #[cfg(windows)]
        let mut validator = crate::emit::validator::Validator::load(None).ok();
        DXR_TRACE_FOR_TESTS.with(|c| c.set(Some(true)));
        for (name, expected_loops) in cases {
            let path = dir.join(name);
            let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
            let before = lowered_counts();
            let mut host_shader = crate::emit::translate(&bytes)
                .unwrap_or_else(|e| panic!("translate {name} with RayQuery failed: {e}"));
            let after = lowered_counts();
            let loops = (after.1 - before.1) as usize;
            assert_eq!(
                loops, expected_loops,
                "{name}: expected {expected_loops} RayQuery loops lowered, got {loops}"
            );
            assert!(
                host_shader.root_srvs.contains(&crate::emit::SLOT_TLAS),
                "{name}: expected SLOT_TLAS in root_srvs, got {:?}",
                host_shader.root_srvs
            );
            #[cfg(windows)]
            if let Some(v) = validator.as_mut()
                && let Err(err) = v.validate(&mut host_shader.dxil)
            {
                panic!("{name}: lowered RayQuery DXIL failed dxil.dll validation: {err}");
            }
        }
        // Verify wave-cooperative RT shaders safely keep software traversal
        // and still translate + validate cleanly.
        let fallback_cases = [
            "6sr_tracing_CS_RaytraceShadows_Shared_9fc54f22_Wrapped.dxbc",
        ];
        for name in fallback_cases {
            let path = dir.join(name);
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let before = lowered_counts();
            let mut hs = crate::emit::translate(&bytes)
                .unwrap_or_else(|e| panic!("fallback translate {name} failed: {e}"));
            let after = lowered_counts();
            assert_eq!(
                after.1, before.1,
                "{name} has wave-shared traversal and should safely keep software traversal"
            );
            #[cfg(windows)]
            if let Some(v) = validator.as_mut()
                && let Err(err) = v.validate(&mut hs.dxil)
            {
                panic!("{name}: fallback DXIL failed dxil.dll validation: {err}");
            }
        }
        DXR_TRACE_FOR_TESTS.with(|c| c.set(None));
    }

    #[test]
    #[ignore]
    fn audit_rt_corpus_lowering() {
        let dir = std::path::Path::new(r"D:\Leonida\work\shaders\dxbc");
        if !dir.is_dir() {
            return;
        }
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                let s = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                s.contains("Raytrace")
                    || s.contains("ShadowTrace")
                    || s.contains("TraceRays")
                    || s.contains("PPR_Ray")
                    || s.contains("TraceShadow")
                    || s.contains("RTShadow")
                    || s.contains("CollisionRaytraced")
                    || s.contains("DeferredFallback_BVH")
            })
            .collect();
        entries.sort();
        DXR_TRACE_FOR_TESTS.with(|c| c.set(Some(true)));
        for path in entries {
            let name = path.file_name().unwrap().to_str().unwrap();
            let Ok(bytes) = std::fs::read(&path) else { continue };
            let Ok(c) = crate::dxbc::Container::parse(&bytes) else { continue };
            let Some(dxil) = c.part(crate::dxbc::FourCC::DXIL).or_else(|| c.part(crate::dxbc::FourCC::ACCC)) else { continue };
            let Ok(progs) = crate::native_programs(dxil.data) else { continue };
            let Some(native) = progs.into_iter().find(|p| p.stage == crate::native::HwStage::Cs) else { continue };
            let Ok(ir) = crate::spill::build(&native) else { continue };
            let Some(sum) = analyze_bvh_traversal(&ir.blocks) else { continue };
            let Ok(st) = crate::structure::structure(&ir) else { continue };
            let Ok(res) = crate::resource::track(&ir, &native.layout, native.stage, Some(&st)) else { continue };
            let loops = detect_rayquery_loops(&ir, &st, &res);
            let b32 = sum.intersect_sites - sum.wide_sites;
            // Count per-loop loads vs pure-opaque loops.
            let mut buf_in_shader = 0usize;
            for b in &ir.blocks {
                for inst in &b.insts {
                    let n = inst.name();
                    if n.starts_with("buffer_load") || n.starts_with("image_load") || n.starts_with("image_sample") {
                        buf_in_shader += 1;
                    }
                }
            }
            println!(
                "{:<95} bvh64={:<2} bvh32={:<2} lowered={:<2} total_loads={}",
                name, sum.wide_sites, b32, loops.len(), buf_in_shader
            );
        }
        DXR_TRACE_FOR_TESTS.with(|c| c.set(None));
    }
}
