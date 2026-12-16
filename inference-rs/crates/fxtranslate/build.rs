// Compiles the gemmology SIMD shim (src/gemmology_shim.cpp) when the `gemmology`
// feature is on and a kernel is wired for the target. On success it emits
// `--cfg gemmology_simd`; otherwise it falls back to the portable scalar kernel
// *without failing the build*, so the fast default still builds and runs on any
// target. aarch64 uses the i8mm dot-product kernel, x86_64 the AVX2 kernel.
//
// Setting FXTRANSLATE_REQUIRE_SIMD flips that fallback into a hard error: any
// reason we'd otherwise drop to the scalar kernel (unsupported arch, missing
// headers, a failed C++ build, `portable`) becomes a panic. CI sets it so a green
// build proves the SIMD kernel is actually compiled rather than silently absent.
//
// The gemmology/xsimd headers are vendored under vendor/; GEMMOLOGY_DIR /
// XSIMD_INCLUDE_DIR override the include paths.

use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(gemmology_simd)");
    // `fast_gemm` is the single "a `gemm::PreparedB` fast path exists" switch the
    // engine/weights dispatch keys off. It is set by *either* accelerated backend:
    // the native gemmology FFI kernel (`gemmology_simd`, below) or the pure-Rust
    // wasm SIMD128 kernel (wasm32 target built with `+simd128`). Keeping them under
    // one cfg means the call sites don't fork per-backend.
    println!("cargo::rustc-check-cfg=cfg(fast_gemm)");
    println!("cargo::rustc-check-cfg=cfg(fxt_aarch64_dispatch)");
    println!("cargo:rerun-if-env-changed=FXTRANSLATE_REQUIRE_SIMD");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    // The pure-Rust wasm SIMD128 int8 kernel needs no feature and no C++ toolchain:
    // it compiles whenever the wasm32 target is built with `simd128` enabled
    // (`-C target-feature=+simd128`). Detect it here so the plain scalar wasm build
    // keeps the scalar path. `portable` forces scalar everywhere.
    let target_features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let wasm_simd128 = arch == "wasm32"
        && target_features.split(',').any(|f| f == "simd128")
        && std::env::var_os("CARGO_FEATURE_PORTABLE").is_none();
    if wasm_simd128 {
        println!("cargo::rustc-cfg=fast_gemm");
    }

    // When required, falling back to scalar is a build failure, not a warning.
    let require_simd = std::env::var_os("FXTRANSLATE_REQUIRE_SIMD").is_some();
    let bail = |reason: String| {
        if require_simd {
            panic!("fxtranslate: FXTRANSLATE_REQUIRE_SIMD is set but {reason}");
        }
        println!("cargo::warning=fxtranslate: {reason} — using the scalar kernel.");
    };

    // Scalar kernel unless the SIMD kernel is both requested and not opted out.
    if std::env::var_os("CARGO_FEATURE_GEMMOLOGY").is_none() {
        return;
    }
    if std::env::var_os("CARGO_FEATURE_PORTABLE").is_some() {
        bail("`portable` is set, which disables the SIMD kernel (no SIMD, no C++)".into());
        return;
    }

    // Pick the arch-specific xsimd kernel + the `-m` flags to compile it with. The
    // define selects the `Arch` in the shim (see gemmology_shim.cpp). Targets not
    // listed here have no wired kernel and fall back to the scalar path.
    let (arch_define, arch_flag) = match arch.as_str() {
        // Built twice, i8mm and plain NEON, by `build_aarch64` below.
        "aarch64" => ("FXT_GEMM_I8MM", "-march=armv8-a+i8mm"),
        // AVX2 baseline: runs on every x86-64-v2+ CPU. The exact VNNI kernels
        // behind CPUID dispatch are a possible follow-up.
        "x86_64" => ("FXT_GEMM_AVX2", "-mavx2"),
        _ => {
            bail(format!("no SIMD kernel wired for `{arch}` yet"));
            return;
        }
    };

    let vendor = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("vendor");
    let gemmology = std::env::var_os("GEMMOLOGY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| vendor.join("gemmology"));
    let xsimd = std::env::var_os("XSIMD_INCLUDE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| vendor.join("xsimd/include"));

    let header = gemmology.join("gemmology.h");
    if !header.exists() {
        bail(format!(
            "gemmology headers not found at {}",
            header.display()
        ));
        return;
    }

    println!("cargo:rerun-if-changed=src/gemmology_shim.cpp");
    println!("cargo:rerun-if-changed={}", header.display());
    println!("cargo:rerun-if-env-changed=GEMMOLOGY_DIR");
    println!("cargo:rerun-if-env-changed=XSIMD_INCLUDE_DIR");

    if arch == "aarch64" {
        match build_aarch64(&gemmology, &xsimd) {
            Ok(()) => {
                println!("cargo::rustc-cfg=gemmology_simd");
                println!("cargo::rustc-cfg=fast_gemm");
                println!("cargo::rustc-cfg=fxt_aarch64_dispatch");
            }
            Err(e) => bail(e),
        }
        return;
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .flag(arch_flag)
        .define(arch_define, None)
        .opt_level(3)
        .include(&gemmology)
        .include(&xsimd)
        .file("src/gemmology_shim.cpp");
    // Intra-op GEMM parallelism (feature `gemm-threads`): compile the persistent
    // pool in the shim. Off otherwise, so the shim has no threading code at all.
    if std::env::var_os("CARGO_FEATURE_GEMM_THREADS").is_some() {
        build.define("FXT_GEMM_THREADS", None);
    }
    let result = build.try_compile("gemmology_shim");

    match result {
        Ok(()) => {
            println!("cargo::rustc-cfg=gemmology_simd");
            // Native FFI kernel is live: the shared "fast PreparedB exists" switch.
            println!("cargo::rustc-cfg=fast_gemm");
        }
        Err(e) => bail(format!("gemmology C++ build failed ({e})")),
    }
}

/// aarch64: the shim twice, i8mm (`usdot`) and plain NEON, which every aarch64
/// CPU has; gemm.rs picks one at run time by `is_aarch64_feature_detected!`.
/// A single i8mm build dies with SIGILL on the first multiply on CPUs without
/// i8mm (Cortex-A72/A76, so Raspberry Pi 4 and 5, Neoverse N1, Apple M1).
/// The i8mm copy is built for Armv8-A plus i8mm only, which is exactly what
/// the run time check proves. Each copy is compiled with hidden visibility and,
/// on ELF, `objcopy --localize-hidden`, so the linker cannot merge the two
/// copies' identically named inline functions and hand the NEON path a body
/// built with i8mm; only the seven suffixed entry points stay global.
fn build_aarch64(gemmology: &std::path::Path, xsimd: &std::path::Path) -> Result<(), String> {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let elf = !matches!(
        std::env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("macos" | "ios" | "tvos" | "watchos" | "visionos")
    );
    println!("cargo:rerun-if-env-changed=OBJCOPY");
    for (name, define, flag) in [
        ("i8mm", "FXT_GEMM_I8MM", "-march=armv8-a+i8mm"),
        ("neon64", "FXT_GEMM_NEON64", "-march=armv8-a"),
    ] {
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .std("c++17")
            .flag(flag)
            .flag("-fvisibility=hidden")
            .flag("-fvisibility-inlines-hidden")
            .define(define, None)
            .define("FXT_SYM_SUFFIX", format!("_{name}").as_str())
            .opt_level(3)
            .include(gemmology)
            .include(xsimd)
            .out_dir(out_dir.join(format!("shim-{name}")))
            .file("src/gemmology_shim.cpp");
        if std::env::var_os("CARGO_FEATURE_GEMM_THREADS").is_some() {
            build.define("FXT_GEMM_THREADS", None);
        }
        let objs = build
            .try_compile_intermediates()
            .map_err(|e| format!("gemmology C++ build ({name}) failed ({e})"))?;
        if elf {
            for o in &objs {
                // $OBJCOPY, the host's objcopy, then llvm-objcopy (cross builds).
                let tools = std::env::var("OBJCOPY")
                    .into_iter()
                    .chain(["objcopy".into(), "llvm-objcopy".into()]);
                let ok = tools.into_iter().any(|tool: String| {
                    std::process::Command::new(tool)
                        .arg("--localize-hidden")
                        .arg(o)
                        .stderr(std::process::Stdio::null())
                        .status()
                        .is_ok_and(|s| s.success())
                });
                if !ok {
                    return Err(format!(
                        "objcopy --localize-hidden failed on {}",
                        o.display()
                    ));
                }
            }
        }
        let lib = out_dir.join(format!("libgemmology_shim_{name}.a"));
        let _ = std::fs::remove_file(&lib);
        let status = build
            .get_archiver()
            .arg("crs")
            .arg(&lib)
            .args(&objs)
            .status()
            .map_err(|e| format!("ar failed ({e})"))?;
        if !status.success() {
            return Err(format!("ar failed on {}", lib.display()));
        }
        println!("cargo:rustc-link-lib=static=gemmology_shim_{name}");
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    let stdlib = if elf { "stdc++" } else { "c++" };
    println!("cargo:rustc-link-lib=dylib={stdlib}");
    Ok(())
}
