//! Phase 7 (SHR-L1): Static CPU-to-GPU replacement registry, strict ABI/build
//! guards, validation modes (`VICTORY_REPLACE`), and Phase 7a readback candidate
//! ranking.
//!
//! Pure Rust (`#![forbid(unsafe_code)]`). Never installs or dispatches a
//! replacement unless every guard passes.

#![forbid(unsafe_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Phase 7f validation mode controlled by `VICTORY_REPLACE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReplaceMode {
    /// `VICTORY_REPLACE=0` (default): originals only, no replacements active.
    #[default]
    Reference,
    /// `VICTORY_REPLACE=strict`: validated replacements, always `Sync` completion.
    Strict,
    /// `VICTORY_REPLACE=diff`: runs both CPU and GPU on isolated copies, compares, uses CPU result.
    Differential,
    /// `VICTORY_REPLACE=1`: validated replacements, `GpuOnly` allowed in islands.
    Performance,
}

impl ReplaceMode {
    pub fn from_env() -> Self {
        static MODE: OnceLock<ReplaceMode> = OnceLock::new();
        *MODE.get_or_init(|| {
            match std::env::var("VICTORY_REPLACE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "strict" => Self::Strict,
                "diff" | "differential" => Self::Differential,
                "1" | "on" | "perf" | "performance" => Self::Performance,
                _ => Self::Reference,
            }
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Strict => "strict",
            Self::Differential => "differential",
            Self::Performance => "performance",
        }
    }
}

/// Whether the replacement is a single reduction/function or a multi-stage island.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplacementKind {
    Single,
    Island,
}

/// Allowed completion modes (Phase 7d: `Deferred` is explicitly disallowed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionMode {
    Sync,
    GpuOnly,
}

/// Declarative contract for one build-specific static replacement entry.
#[derive(Clone, Debug)]
pub struct ReplacementEntry {
    pub id: String,
    pub module: String,
    /// Required exact build identity (e.g. `blake3:...`).
    pub build: String,
    pub rva: u64,
    /// Optional masked hex prologue bytes (`"48 89 5C 24 ?? 57"`).
    pub signature: Option<CompiledSignature>,
    pub kind: ReplacementKind,
    pub min_elements: u32,
    /// Required host D3D12 capabilities (e.g. `ExecuteIndirectCount`).
    pub requires: HostFeatureMask,
    pub completion: CompletionMode,
    pub enabled: bool,
    pub validation_version: u32,
    pub unmodelled_side_effects: bool,
}

/// Runtime context checked before installing or dispatching a replacement.
#[derive(Clone, Debug)]
pub struct CallGuardContext<'a> {
    pub mode: ReplaceMode,
    pub module: &'a str,
    pub build: &'a str,
    pub rva: u64,
    pub prologue_bytes: &'a [u8],
    pub supported_features: HostFeatureMask,
    pub elements: u32,
}

/// Reason a replacement was refused or fell back to the original CPU path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GuardFailure {
    ModeDisabled,
    EntryDisabled,
    BuildMismatch,
    ModuleMismatch,
    RvaMismatch,
    SignatureMismatch,
    MissingFeature(HostFeatureMask),
    BelowMinElements { elements: u32, min: u32 },
    UnmodelledSideEffects,
    GpuOnlyDisallowedInStrictMode,
    GpuOnlyRequiresIsland,
}

/// Signature parsed once while registering an entry, never on dispatch.
#[derive(Clone, Debug)]
pub struct CompiledSignature {
    bytes: [u8; 32],
    mask: u32,
    len: u8,
}
impl CompiledSignature {
    pub fn parse(pattern: &str) -> Result<Self, &'static str> {
        let mut out = Self {
            bytes: [0; 32],
            mask: 0,
            len: 0,
        };
        for token in pattern.split_ascii_whitespace() {
            let i = out.len as usize;
            if i == 32 {
                return Err("signature exceeds 32 bytes");
            }
            if token != "?" && token != "??" {
                if token.len() != 2 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err("expected a byte or wildcard");
                }
                out.bytes[i] =
                    u8::from_str_radix(token, 16).map_err(|_| "invalid signature byte")?;
                out.mask |= 1 << i;
            }
            out.len += 1;
        }
        if out.len == 0 {
            return Err("empty signature");
        }
        Ok(out)
    }
    pub fn matches(&self, bytes: &[u8]) -> bool {
        bytes.len() >= self.len as usize
            && (0..self.len as usize)
                .all(|i| self.mask & (1 << i) == 0 || bytes[i] == self.bytes[i])
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostFeatureMask(pub u32);
impl HostFeatureMask {
    pub const EXECUTE_INDIRECT_COUNT: Self = Self(1);
    pub const WAVE64: Self = Self(2);
    pub const ROV: Self = Self(4);
    pub fn contains(self, required: Self) -> bool {
        self.0 & required.0 == required.0
    }
    /// Configuration boundary: unknown features reject registration rather than
    /// accidentally weakening a guard.
    pub fn parse(names: &[&str]) -> Result<Self, &'static str> {
        let mut bits = 0;
        for name in names {
            bits |= match *name {
                "ExecuteIndirectCount" => Self::EXECUTE_INDIRECT_COUNT.0,
                "Wave64" => Self::WAVE64.0,
                "ROV" => Self::ROV.0,
                _ => return Err("unknown host feature"),
            };
        }
        Ok(Self(bits))
    }
}

/// Check every Phase 7c/7d guard before hooking or dispatching `entry`.
/// Any failure means fall back cleanly to the original CPU routine before side effects.
pub fn verify_guards(
    entry: &ReplacementEntry,
    ctx: &CallGuardContext<'_>,
) -> Result<CompletionMode, GuardFailure> {
    if ctx.mode == ReplaceMode::Reference {
        return Err(GuardFailure::ModeDisabled);
    }
    if !entry.enabled {
        return Err(GuardFailure::EntryDisabled);
    }
    if entry.build.is_empty() || entry.build != ctx.build {
        return Err(GuardFailure::BuildMismatch);
    }
    if entry.module != ctx.module {
        return Err(GuardFailure::ModuleMismatch);
    }
    if entry.rva != ctx.rva {
        return Err(GuardFailure::RvaMismatch);
    }
    if entry.unmodelled_side_effects {
        return Err(GuardFailure::UnmodelledSideEffects);
    }
    if let Some(sig) = &entry.signature
        && !sig.matches(ctx.prologue_bytes)
    {
        return Err(GuardFailure::SignatureMismatch);
    }
    if !ctx.supported_features.contains(entry.requires) {
        return Err(GuardFailure::MissingFeature(HostFeatureMask(
            entry.requires.0 & !ctx.supported_features.0,
        )));
    }
    if ctx.elements == 0 || ctx.elements < entry.min_elements {
        return Err(GuardFailure::BelowMinElements {
            elements: ctx.elements,
            min: entry.min_elements,
        });
    }
    let effective_completion = match (ctx.mode, entry.completion, entry.kind) {
        (ReplaceMode::Strict | ReplaceMode::Differential, CompletionMode::GpuOnly, _) => {
            return Err(GuardFailure::GpuOnlyDisallowedInStrictMode);
        }
        (_, CompletionMode::GpuOnly, ReplacementKind::Single) => {
            return Err(GuardFailure::GpuOnlyRequiresIsland);
        }
        (_, c, _) => c,
    };
    Ok(effective_completion)
}

/// Per-entry runtime statistics (for `victory memreport --replacements` and F3 REPL page).
#[derive(Debug, Default)]
pub struct ReplacementStats {
    pub calls: AtomicU64,
    pub gpu_taken: AtomicU64,
    pub cpu_fallback: AtomicU64,
    pub readback_bytes_avoided: AtomicU64,
    pub saved_ns: AtomicU64,
}

impl ReplacementStats {
    pub fn record_gpu(&self, bytes_avoided: u64, saved_ns: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.gpu_taken.fetch_add(1, Ordering::Relaxed);
        self.readback_bytes_avoided
            .fetch_add(bytes_avoided, Ordering::Relaxed);
        self.saved_ns.fetch_add(saved_ns, Ordering::Relaxed);
    }

    pub fn record_fallback(&self) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.cpu_fallback.fetch_add(1, Ordering::Relaxed);
    }
}

/// Phase 7a candidate priority tier (Section 7a ranking table).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CandidatePriority {
    Reject = 0,
    Low = 1,
    Moderate = 2,
    High = 3,
    VeryHigh = 4,
}

impl CandidatePriority {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VeryHigh => "VERY HIGH",
            Self::High => "HIGH",
            Self::Moderate => "MODERATE",
            Self::Low => "LOW",
            Self::Reject => "REJECT",
        }
    }
}

/// Observed readback hotspot evaluated by `victory memreport --candidates`.
#[derive(Clone, Debug)]
pub struct ReadbackCandidate {
    pub location: String,
    pub bytes_per_frame: u64,
    pub syncs_per_frame: u32,
    pub input_in_vram: bool,
    pub output_gpu_only: bool,
    pub small_cpu_return: bool,
    pub has_os_or_locks: bool,
    pub complex_pointers_or_float_sensitive: bool,
}

impl ReadbackCandidate {
    pub fn classify(&self) -> CandidatePriority {
        if self.has_os_or_locks {
            return CandidatePriority::Reject;
        }
        if self.input_in_vram && self.output_gpu_only && self.syncs_per_frame >= 1 {
            return CandidatePriority::VeryHigh;
        }
        if self.bytes_per_frame >= 64 * 1024 && !self.complex_pointers_or_float_sensitive {
            return CandidatePriority::High;
        }
        if self.small_cpu_return {
            return CandidatePriority::Moderate;
        }
        CandidatePriority::Low
    }
}

/// Sort candidates highest-priority first, then by bytes/frame descending.
pub fn rank_candidates(candidates: &mut [ReadbackCandidate]) {
    candidates.sort_by(|a, b| {
        b.classify()
            .cmp(&a.classify())
            .then_with(|| b.bytes_per_frame.cmp(&a.bytes_per_frame))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry() -> ReplacementEntry {
        ReplacementEntry {
            id: "visibility_island_001".into(),
            module: "game_scarlett_master.exe".into(),
            build: "blake3:deadbeef".into(),
            rva: 0x4da33f0,
            signature: Some(CompiledSignature::parse("48 89 5C 24 ?? 57").unwrap()),
            kind: ReplacementKind::Island,
            min_elements: 4096,
            requires: HostFeatureMask::EXECUTE_INDIRECT_COUNT,
            completion: CompletionMode::GpuOnly,
            enabled: true,
            validation_version: 1,
            unmodelled_side_effects: false,
        }
    }

    #[test]
    fn guards_reject_mismatches_and_accept_valid_calls() {
        let entry = sample_entry();
        let feats = HostFeatureMask::EXECUTE_INDIRECT_COUNT;
        let good_bytes = [0x48, 0x89, 0x5C, 0x24, 0x08, 0x57, 0x90];
        let mut ctx = CallGuardContext {
            mode: ReplaceMode::Performance,
            module: "game_scarlett_master.exe",
            build: "blake3:deadbeef",
            rva: 0x4da33f0,
            prologue_bytes: &good_bytes,
            supported_features: feats,
            elements: 8192,
        };
        assert_eq!(verify_guards(&entry, &ctx), Ok(CompletionMode::GpuOnly));

        // Reference mode turns everything off.
        ctx.mode = ReplaceMode::Reference;
        assert_eq!(verify_guards(&entry, &ctx), Err(GuardFailure::ModeDisabled));

        // Strict mode forbids GpuOnly.
        ctx.mode = ReplaceMode::Strict;
        assert_eq!(
            verify_guards(&entry, &ctx),
            Err(GuardFailure::GpuOnlyDisallowedInStrictMode)
        );

        // Build mismatch refuses to hook.
        ctx.mode = ReplaceMode::Performance;
        ctx.build = "blake3:otherbuild";
        assert_eq!(
            verify_guards(&entry, &ctx),
            Err(GuardFailure::BuildMismatch)
        );
        ctx.build = "blake3:deadbeef";

        // Wrong signature refuses to hook.
        let bad_bytes = [0x48, 0x89, 0x5C, 0x24, 0x08, 0x56];
        ctx.prologue_bytes = &bad_bytes;
        assert_eq!(
            verify_guards(&entry, &ctx),
            Err(GuardFailure::SignatureMismatch)
        );
        ctx.prologue_bytes = &good_bytes;

        // Zero or below min_elements falls back to CPU.
        ctx.elements = 0;
        assert_eq!(
            verify_guards(&entry, &ctx),
            Err(GuardFailure::BelowMinElements {
                elements: 0,
                min: 4096
            })
        );

        // Missing D3D12 feature falls back.
        let no_feats = HostFeatureMask::default();
        ctx.elements = 8192;
        ctx.supported_features = no_feats;
        assert_eq!(
            verify_guards(&entry, &ctx),
            Err(GuardFailure::MissingFeature(
                HostFeatureMask::EXECUTE_INDIRECT_COUNT
            ))
        );
    }

    #[test]
    fn candidate_ranking_orders_by_priority_and_volume() {
        let mut list = vec![
            ReadbackCandidate {
                location: "locked_helper".into(),
                bytes_per_frame: 10 << 20,
                syncs_per_frame: 5,
                input_in_vram: true,
                output_gpu_only: true,
                small_cpu_return: false,
                has_os_or_locks: true,
                complex_pointers_or_float_sensitive: false,
            },
            ReadbackCandidate {
                location: "any_reduction".into(),
                bytes_per_frame: 4096,
                syncs_per_frame: 1,
                input_in_vram: true,
                output_gpu_only: false,
                small_cpu_return: true,
                has_os_or_locks: false,
                complex_pointers_or_float_sensitive: false,
            },
            ReadbackCandidate {
                location: "visibility_island".into(),
                bytes_per_frame: 256 * 1024,
                syncs_per_frame: 2,
                input_in_vram: true,
                output_gpu_only: true,
                small_cpu_return: false,
                has_os_or_locks: false,
                complex_pointers_or_float_sensitive: false,
            },
        ];
        rank_candidates(&mut list);
        assert_eq!(list[0].location, "visibility_island");
        assert_eq!(list[0].classify(), CandidatePriority::VeryHigh);
        assert_eq!(list[1].location, "any_reduction");
        assert_eq!(list[1].classify(), CandidatePriority::Moderate);
        assert_eq!(list[2].location, "locked_helper");
        assert_eq!(list[2].classify(), CandidatePriority::Reject);
    }
}

#[cfg(test)]
mod compiled_tests {
    use super::*;
    #[test]
    fn malformed_or_overlong_signatures_and_unknown_features_fail_closed() {
        for pattern in ["", "GG", "123", "+1", "0", "?0"] {
            assert!(CompiledSignature::parse(pattern).is_err());
        }
        assert!(CompiledSignature::parse(&["AA"; 33].join(" ")).is_err());
        let sig = CompiledSignature::parse("AA ?? 10").unwrap();
        assert!(sig.matches(&[0xaa, 0xff, 0x10]));
        assert!(!sig.matches(&[0xaa, 0xff]));
        assert!(!sig.matches(&[0xaa, 0xff, 0x11]));
        assert!(HostFeatureMask::parse(&["Unknown"]).is_err());
    }
}
