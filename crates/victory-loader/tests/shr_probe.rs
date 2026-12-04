//! Phase 7h (SHR-L1) stand-in title proof of concept:
//! Builds `tests/fixtures/hle-probe`, loads it through `victory-loader`,
//! identifies `probe_any_u32`, `probe_compact_visibility`, and
//! `probe_visibility_island` by exact blake3 build hash + RVA + prologue
//! signature, exercises all Phase 7c/7f guards, and differentially validates
//! the compiled x86-64 guest routines against Rust oracles.
#![cfg(windows)]

use victory_memory::replace::{CompiledSignature, HostFeatureMask};
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;

use victory_loader::{ImportResolver, Provenance, Resolution, UnimplementedPolicy, prepare};
use victory_memory::replace::{
    CallGuardContext, CompletionMode, GuardFailure, ReplaceMode, ReplacementEntry, ReplacementKind,
    verify_guards,
};
use victory_pe::ImportSymbol;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProbeObjectRecord {
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProbeDrawIndexedArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn build_probe() -> PathBuf {
    let manifest = workspace_root().join("tests/fixtures/hle-probe/Cargo.toml");
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("hle-probe-shr");
    let status = Command::new(env!("CARGO"))
        .args(["build", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target)
        .status()
        .expect("running cargo");
    assert!(status.success(), "building hle-probe failed");
    target.join("debug").join("hle_probe.dll")
}

struct HostOnlyResolver;
impl ImportResolver for HostOnlyResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let ImportSymbol::Name { name, .. } = symbol else {
            return Resolution::Missing;
        };
        let Ok(c_dll) = CString::new(dll) else { return Resolution::Missing };
        let Ok(c_name) = CString::new(name.as_str()) else { return Resolution::Missing };
        // SAFETY: NUL-terminated strings; standard system DLL lookup.
        let addr = unsafe {
            let m = LoadLibraryA(c_dll.as_ptr().cast());
            if m.is_null() {
                None
            } else {
                GetProcAddress(m, c_name.as_ptr().cast()).map(|f| f as *const () as usize)
            }
        };
        addr.map(|address| Resolution::Found { address, provenance: Provenance::Host })
            .unwrap_or(Resolution::Missing)
    }
}

#[test]
fn shr_probe_rva_guards_and_differential_validation() {
    let dll_path = build_probe();
    let original = std::fs::read(&dll_path).unwrap();
    let build_hash = format!("blake3:{}", blake3::hash(&original).to_hex());

    let prepared = prepare(&original).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let image = victory_loader::load(&prepared, dir.path()).unwrap();
    let _bound = image
        .bind_imports(&HostOnlyResolver, UnimplementedPolicy::Trap)
        .unwrap();

    let base = image.base();
    let any_addr = image.export("probe_any_u32").expect("probe_any_u32 export");
    let compact_addr = image
        .export("probe_compact_visibility")
        .expect("probe_compact_visibility export");
    let island_addr = image
        .export("probe_visibility_island")
        .expect("probe_visibility_island export");

    let island_rva = (island_addr - base) as u64;
    // Read actual x86-64 prologue bytes from the loaded image and build a masked signature.
    // SAFETY: `island_addr` is a valid exported code address in `image`.
    let prologue: &[u8] = unsafe { std::slice::from_raw_parts(island_addr as *const u8, 8) };
    let sig = format!(
        "{:02X} {:02X} ?? {:02X} {:02X} {:02X}",
        prologue[0], prologue[1], prologue[3], prologue[4], prologue[5]
    );

    let entry = ReplacementEntry {
        id: "probe_visibility_island_001".into(),
        module: "hle_probe.dll".into(),
        build: build_hash.clone(),
        rva: island_rva,
        signature: Some(CompiledSignature::parse(&sig).unwrap()),
        kind: ReplacementKind::Island,
        min_elements: 1024,
        requires: HostFeatureMask::EXECUTE_INDIRECT_COUNT,
        completion: CompletionMode::GpuOnly,
        enabled: true,
        validation_version: 1,
        unmodelled_side_effects: false,
    };

    let feats = HostFeatureMask::EXECUTE_INDIRECT_COUNT;
    let ctx = CallGuardContext {
        mode: ReplaceMode::Performance,
        module: "hle_probe.dll",
        build: &build_hash,
        rva: island_rva,
        prologue_bytes: prologue,
        supported_features: feats,
        elements: 4096,
    };
    assert_eq!(verify_guards(&entry, &ctx), Ok(CompletionMode::GpuOnly));

    // Guard check: tampered build hash or wrong prologue refuses to hook.
    let mut bad_build = ctx.clone();
    bad_build.build = "blake3:0000000000000000";
    assert_eq!(verify_guards(&entry, &bad_build), Err(GuardFailure::BuildMismatch));
    let mut bad_sig_bytes = prologue.to_vec();
    bad_sig_bytes[0] ^= 0xFF;
    let mut bad_sig = ctx.clone();
    bad_sig.prologue_bytes = &bad_sig_bytes;
    assert_eq!(verify_guards(&entry, &bad_sig), Err(GuardFailure::SignatureMismatch));

    // Execute the compiled x86-64 guest routines and verify against Rust oracles.
    // SAFETY: exported signatures match `tests/fixtures/hle-probe/src/lib.rs`.
    let guest_any: extern "system" fn(*const u32, u32) -> u32 =
        unsafe { std::mem::transmute(any_addr) };
    let guest_compact: extern "system" fn(
        *const u32,
        *const ProbeObjectRecord,
        u32,
        *mut ProbeDrawIndexedArgs,
        u32,
        *mut u32,
    ) = unsafe { std::mem::transmute(compact_addr) };
    let guest_island: extern "system" fn(
        *const u32,
        *const ProbeObjectRecord,
        u32,
        *mut ProbeDrawIndexedArgs,
        u32,
        *mut u32,
    ) -> u32 = unsafe { std::mem::transmute(island_addr) };

    let sentinel = ProbeDrawIndexedArgs {
        index_count: 0xDEAD_BEEF,
        instance_count: 0xCAFE_BABE,
        first_index: 0x1122_3344,
        base_vertex: -999,
        first_instance: 0x5566_7788,
    };

    for &n in &[0usize, 1, 255, 257, 1024, 16_384] {
        for &pct in &[0u32, 1, 50, 100] {
            let flags: Vec<u32> = (0..n)
                .map(|i| u32::from(((i as u32).wrapping_mul(37) % 100) < pct))
                .collect();
            let objs: Vec<ProbeObjectRecord> = (0..n)
                .map(|i| ProbeObjectRecord {
                    index_count: 36 + (i as u32 % 12),
                    first_index: (i as u32) * 3,
                    base_vertex: (i as i32) - 500,
                    first_instance: 100 + (i as u32),
                })
                .collect();
            let expected_any = u32::from(flags.iter().any(|&v| v != 0));
            let expected_cmds: Vec<ProbeDrawIndexedArgs> = flags
                .iter()
                .zip(&objs)
                .filter(|&(&f, _)| f != 0)
                .map(|(_, o)| ProbeDrawIndexedArgs {
                    index_count: o.index_count,
                    instance_count: 1,
                    first_index: o.first_index,
                    base_vertex: o.base_vertex,
                    first_instance: o.first_instance,
                })
                .collect();

            assert_eq!(guest_any(flags.as_ptr(), n as u32), expected_any);

            let cap = n + 16;
            let mut out_a = vec![sentinel; cap];
            let mut cnt_a = u32::MAX;
            guest_compact(
                flags.as_ptr(),
                objs.as_ptr(),
                n as u32,
                out_a.as_mut_ptr(),
                cap as u32,
                &mut cnt_a,
            );
            assert_eq!(cnt_a as usize, expected_cmds.len());
            assert_eq!(&out_a[..cnt_a as usize], expected_cmds.as_slice());
            assert!(out_a[cnt_a as usize..].iter().all(|&c| c == sentinel));

            let mut out_b = vec![sentinel; cap];
            let mut cnt_b = u32::MAX;
            let ret = guest_island(
                flags.as_ptr(),
                objs.as_ptr(),
                n as u32,
                out_b.as_mut_ptr(),
                cap as u32,
                &mut cnt_b,
            );
            assert_eq!(ret, expected_any);
            assert_eq!(cnt_b as usize, expected_cmds.len());
            assert_eq!(&out_b[..cnt_b as usize], expected_cmds.as_slice());
            assert!(out_b[cnt_b as usize..].iter().all(|&c| c == sentinel));
        }
    }
}

#[test]
fn shr_probe_stripped_build_rva_only_hook() {
    let manifest = workspace_root().join("tests/fixtures/hle-probe/Cargo.toml");
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("hle-probe-shr-stripped");
    let status = Command::new(env!("CARGO"))
        .env("RUSTFLAGS", "-C strip=symbols")
        .args(["build", "--release", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target)
        .status()
        .expect("running cargo stripped");
    assert!(status.success(), "building stripped hle-probe failed");
    let dll_path = target.join("release").join("hle_probe.dll");
    let original = std::fs::read(&dll_path).unwrap();
    let build_hash = format!("blake3:{}", blake3::hash(&original).to_hex());

    let prepared = prepare(&original).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let image = victory_loader::load(&prepared, dir.path()).unwrap();
    let _bound = image
        .bind_imports(&HostOnlyResolver, UnimplementedPolicy::Trap)
        .unwrap();

    // Capture the RVA once (as offline analysis does), then resolve strictly via `base + rva`.
    let base = image.base();
    let island_rva = (image.export("probe_visibility_island").expect("export") - base) as u64;
    let hooked_addr = base + island_rva as usize;
    let prologue: &[u8] = unsafe { std::slice::from_raw_parts(hooked_addr as *const u8, 8) };
    let sig = format!(
        "{:02X} {:02X} {:02X} ?? {:02X} {:02X}",
        prologue[0], prologue[1], prologue[2], prologue[4], prologue[5]
    );

    let entry = ReplacementEntry {
        id: "probe_visibility_island_stripped".into(),
        module: "hle_probe.dll".into(),
        build: build_hash.clone(),
        rva: island_rva,
        signature: Some(CompiledSignature::parse(&sig).unwrap()),
        kind: ReplacementKind::Island,
        min_elements: 1024,
        requires: HostFeatureMask::EXECUTE_INDIRECT_COUNT,
        completion: CompletionMode::GpuOnly,
        enabled: true,
        validation_version: 1,
        unmodelled_side_effects: false,
    };
    let feats = HostFeatureMask::EXECUTE_INDIRECT_COUNT;
    let ctx = CallGuardContext {
        mode: ReplaceMode::Performance,
        module: "hle_probe.dll",
        build: &build_hash,
        rva: island_rva,
        prologue_bytes: prologue,
        supported_features: feats,
        elements: 1024,
    };
    assert_eq!(verify_guards(&entry, &ctx), Ok(CompletionMode::GpuOnly));

    // Missing D3D12 feature must refuse replacement and fall back cleanly.
    let empty_feats = HostFeatureMask::default();
    let mut missing_feat = ctx.clone();
    missing_feat.supported_features = empty_feats;
    assert_eq!(
        verify_guards(&entry, &missing_feat),
        Err(GuardFailure::MissingFeature(HostFeatureMask::EXECUTE_INDIRECT_COUNT))
    );

    // Call strictly through `base + rva` (no symbol name lookup at call time).
    let guest_island: extern "system" fn(
        *const u32,
        *const ProbeObjectRecord,
        u32,
        *mut ProbeDrawIndexedArgs,
        u32,
        *mut u32,
    ) -> u32 = unsafe { std::mem::transmute(hooked_addr) };

    let flags = vec![0u32, 1, 0, 1, 1];
    let objs: Vec<ProbeObjectRecord> = (0..5)
        .map(|i| ProbeObjectRecord {
            index_count: 36 + i,
            first_index: i * 3,
            base_vertex: -(i as i32),
            first_instance: i,
        })
        .collect();
    let mut out = vec![
        ProbeDrawIndexedArgs {
            index_count: 0,
            instance_count: 0,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
        8
    ];
    let mut cnt = 0u32;
    let any = guest_island(
        flags.as_ptr(),
        objs.as_ptr(),
        flags.len() as u32,
        out.as_mut_ptr(),
        out.len() as u32,
        &mut cnt,
    );
    assert_eq!(any, 1);
    assert_eq!(cnt, 3);
    assert_eq!(out[0].index_count, 37);
    assert_eq!(out[1].index_count, 39);
    assert_eq!(out[2].index_count, 40);
}
