//! Fingerprints the shader translator, so that cached translations
//! (`src/shader_cache.rs`) last until the translator itself changes and not
//! only until the next build of anything.

use std::path::{Path, PathBuf};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn main() {
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    build_kernels(&here);
    let crates = here.join("..");
    let root = crates.join("..");
    // The translator, what it is built from, and the form entries are kept in.
    let mut all = vec![
        crates.join("victory-shader/Cargo.toml"),
        here.join("src/shader_cache.rs"),
        root.join("Cargo.lock"),
        root.join("rust-toolchain.toml"),
    ];
    let source = crates.join("victory-shader/src");
    println!("cargo:rerun-if-changed={}", source.display());
    files(&source, &mut all);
    all.sort();
    let mut hash = blake3::Hasher::new();
    for path in &all {
        println!("cargo:rerun-if-changed={}", path.display());
        // Names and line endings as they are in every checkout.
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let bytes: Vec<u8> = std::fs::read(path)
            .unwrap_or_default()
            .into_iter()
            .filter(|&b| b != 13)
            .collect();
        hash.update(name.as_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rustc-env=VICTORY_TRANSLATOR={}",
        hash.finalize().to_hex()
    );
}

/// A fresh checkout must build the kernels instead of requiring ignored binaries.
fn build_kernels(here: &Path) {
    println!("cargo:rerun-if-env-changed=DXC");
    let output = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let compiler = std::env::var_os("DXC").unwrap_or_else(|| "dxc".into());
    for name in [
        "reduce_any_u32",
        "reduce_sum_u32",
        "compact_visibility",
        "apply_patches",
    ] {
        let source = here.join("kernels").join(format!("{name}.hlsl"));
        let cached = source.with_extension("dxil");
        let target = output.join(format!("{name}.dxil"));
        println!("cargo:rerun-if-changed={}", source.display());
        println!("cargo:rerun-if-changed={}", cached.display());
        // Explicit DXC always rebuilds. Existing manually generated assets remain
        // supported for offline Windows SDK setups.
        if std::env::var_os("DXC").is_none() && cached.exists() {
            std::fs::copy(&cached, &target).expect("copy precompiled kernel");
            continue;
        }
        let result = std::process::Command::new(&compiler)
            .args(["-T", "cs_6_0", "-E", "main", "-O3", "-WX", "-Fo"])
            .arg(&target).arg(&source).status()
            .unwrap_or_else(|e| panic!("DXC required to build {name}: {e}. Set DXC to dxc.exe/dxc or run kernels/build-kernels.ps1 first."));
        assert!(
            result.success(),
            "DXC failed compiling {}",
            source.display()
        );
    }
}
