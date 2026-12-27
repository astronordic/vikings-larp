//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`. Only a Windows target has D3D12.
//!
//! Also gives the warm manifest the digest of the code that a pipeline blob's name follows from.
//! Ported from Vodka Continued (`ClemEsBot1/vodka-continued` fc639879, GPL-3.0-or-later).

use std::path::{Path, PathBuf};

/// What `src/pipeline/manifest.rs` keeps its entries for (`PIPELINE_CODE`): an update that leaves
/// these alone keeps the list of the pipelines that are ready, and the start after it is a warm one.
///
/// A name also reads a few constants and format tables of `draw.rs`, `host.rs`, `resource.rs`,
/// `rt.rs` and `rrraw/`, and `pipeline/blobs.rs` hashes it. They are left out on purpose, because
/// almost every update touches those files: the manifest's trial finds such a change, and a wrong
/// entry only costs a warm-up. So is `pipeline/make.rs`: of a name it has only the key, and an
/// entry under another key is not found.
const PIPELINE_CODE: [&str; 15] = [
    "build.rs",
    "src/pipeline.rs",
    "src/pipeline/host.rs",
    "src/pipeline/samplers.rs",
    "src/pipeline/cs_canon.rs",
    "src/pipeline/gfx_canon.rs",
    "src/pipeline/meshtrim.rs",
    "src/pipeline/dual.rs",
    "src/uber_spec.rs",
    "src/uber_builtin.jsonl",
    "src/shader_cache.rs",
    "src/shader_links.rs",
    "src/shader_replace.rs",
    "src/retired_shaders.rs",
    "../larp-shader/src",
];

fn files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_dir() {
        for entry in std::fs::read_dir(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())) {
            files(&entry.unwrap().path(), out);
        }
    } else {
        out.push(path.to_owned());
    }
}

/// Every file with its name, in one order on every PC. A source without its comment lines and with
/// one kind of line ending: a comment alone must not cost anyone a cold start.
fn pipeline_code() -> String {
    let mut hash = blake3::Hasher::new();
    let mut part = |bytes: &[u8]| {
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };
    for input in PIPELINE_CODE {
        println!("cargo:rerun-if-changed={input}");
        let mut found = Vec::new();
        files(Path::new(input), &mut found);
        let mut found: Vec<_> = found.into_iter().map(|p| (p.to_string_lossy().replace('\\', "/"), p)).collect();
        found.sort();
        for (name, path) in found {
            let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
            part(name.as_bytes());
            match std::str::from_utf8(&bytes) {
                Ok(text) => {
                    let code: Vec<&str> = text.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
                    part(code.join("\n").as_bytes());
                }
                Err(_) => part(&bytes),
            }
        }
    }
    hash.finalize().to_hex().to_string()
}

fn main() {
    println!("cargo:rustc-env=LARP_PIPELINE_CODE={}", pipeline_code());
    println!("cargo:rerun-if-changed=d3d12ma");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        // Avoid MSVC 17.10+ constexpr std::mutex ABI break (0xc0000005 in MSVCP140.dll!_Mtx_lock
        // on machines with Visual C++ Redistributable < 14.40).
        .define("_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR", None)
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false);
    // The shim catches what its counts throw (`d3d12ma/shim.cpp`); without
    // `/EHsc` MSVC catches it but runs no destructor on the way, so a lock
    // taken by a guard stays taken. GCC and Clang unwind by default.
    // (LarpCity PR #5691.)
    if build.get_compiler().is_like_msvc() {
        build.flag("/EHsc");
    }
    build.compile("larp_d3d12ma");
    // Keep MSVC's SEH in plain C, separate from the C++ shim's /EHsc.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
    {
        cc::Build::new().file("d3d12ma/seh_guard.c").compile("larp_seh_guard");
    }
    // MinGW needs libuuid.a for D3D12MA's IID_IUnknown (PR #356).
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
        println!("cargo:rustc-link-lib=uuid");
    }
}
