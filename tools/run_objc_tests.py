#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build and run the NativeAdrenoMetalV2 ObjC++ host runtime tests on macOS.

The test binary links:
  * `native-metal-v2-ffi` built with `--features host-mock` (Rust `MockXnuTransport`, NOP-IB submits),
  * the pm4-a740 sources,
  * NativeAdrenoMetalV2.mm compiled with `-DNM_V2_HOST_TEST=1 -DNM_V2_NO_AIR_COMPILER=1`,
  * objc/NativeAdrenoMetalV2/tests/nmv2_objc_runtime_test.mm, and in programs of their own nmv2_screen_surface_test.mm,
    nmv2_atlas_test.mm, nmv2_xr10_test.mm, nmv2_video_test.mm, nmv2_cpu_writes_test.mm, nmv2_own_clean_test.mm, nmv2_surface_wait_test.mm, nmv2_display_clear_test.mm, nmv2_depth_clear_test.mm, nmv2_level_rows_test.mm, nmv2_tile_read_test.mm, nmv2_direct_write_test.mm, nmv2_clear_last_test.mm, nmv2_cut_test.mm, nmv2_compile_log_test.mm, nmv2_exact_groups_test.mm, nmv2_drop_hidden_test.mm, nmv2_drawn_once_test.mm and nmv2_repeats_test.mm
    (these three also need this Mac's own GPU),
against the host SDK's Metal.framework, so no Adreno hardware or kernel extension is needed.
The first line names the commit and says "clean" or what is changed, the last one "SUITE PASSED" or "SUITE FAILED"; a program that dies does not keep the
others from running. With --commit nothing is tested unless the files are exactly that commit.
cpp/pm4-a740/tests/pm4_gen8_descriptors_test.cpp needs nothing but the pm4-a740 sources and runs first.

With --mesa-src/--mesa-build (or NM_MESA_SRC/NM_MESA_BUILD, as for cpp/air-to-nir/tools/run_air_tests.py)
pointing at a host build of the pinned Mesa, cpp/air-to-nir is linked in instead and NM_V2_NO_AIR_COMPILER is not
defined, so the tests guarded by `#if !defined(NM_V2_NO_AIR_COMPILER)` (metallib loading, MTLCompiler requests)
run too. Those need the host's MTLCompiler service, so run them outside a sandbox that blocks it.

Environment:
  CARGO              cargo executable (default: `cargo` on PATH)
  CARGO_TARGET_DIR   reuse a cargo target dir (default: a temporary one)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PM4_SOURCES = (
    "src/ib_writer.cpp",
    "src/emitter.cpp",
    "src/sysmem_3d.cpp",
    "src/gmem_a740.cpp",
    "src/ubwc_a740.cpp",
    "src/descriptors_a740.cpp",
)

AIR_SOURCES = (
    "mtlb_parser.cpp",
    "bitcode_reader.cpp",
    "air_metadata.cpp",
    "air_to_nir.cpp",
    "ir3_pipeline.cpp",
    "air_to_nir_cabi.cpp",
    "air_cache.cpp",
)

MESA_LIBS = (
    "src/freedreno/ir3/libfreedreno_ir3.a",
    "src/freedreno/isa/libir3encode.a",
    "src/freedreno/isa/libir3decode.a",
    "src/freedreno/common/libfreedreno_common.a",
    "src/compiler/nir/libnir.a",
    "src/compiler/isaspec/libisaspec.a",
    "src/compiler/libcompiler.a",
    "src/util/libmesa_util.a",
    "src/c11/impl/libmesa_util_c11.a",
    "src/util/libmesa_util_simd.a",
    "src/util/blake3/libblake3.a",
)


REPO_ROOT = Path(__file__).resolve().parents[1]
FAILED: list[str] = []  # one line per test program that did not pass
RUNS: list[str] = []


def build(cmd: list[str], **kwargs) -> None:
    """A compiler or linker: nothing can be tested without what it makes."""
    subprocess.run(cmd, check=True, **kwargs)


def run(cmd: list[str]) -> None:
    """A test program. One that fails or dies does not keep the others from running, but the suite fails at its end."""
    name = " ".join("/".join(Path(a).parts[-2:] if a.endswith("/backboardd") else Path(a).parts[-1:]) if "/" in a else a for a in cmd if a != "env")
    RUNS.append(name)
    said = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        for line in p.stdout:
            said += line.startswith(b"FAIL")
            sys.stdout.buffer.write(line)
            sys.stdout.flush()
    why = f"died of signal {-p.returncode}, what comes after that in it did not run" if p.returncode < 0 else f"exit code {p.returncode}" if p.returncode else "says FAIL but ends with 0" if said else ""
    if why:
        FAILED.append(f"{name}: {why}, {said} x FAIL")
        print(f"FAIL: {FAILED[-1]}", flush=True)


def tree() -> tuple[str, str]:
    """The commit of the files that are tested, and "clean" or what is changed."""
    def git(*a: str) -> str:
        p = subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True)
        return p.stdout.rstrip("\n") if p.returncode == 0 else ""
    if not git("rev-parse", "--show-toplevel") or Path(git("rev-parse", "--show-toplevel")).resolve() != REPO_ROOT:
        return "", "no git checkout: nobody can tell which commit this is"
    changed = git("status", "--porcelain", "--untracked-files=all").splitlines()
    return git("rev-parse", "HEAD"), "clean" if not changed else f"CHANGED, {len(changed)} files: " + ", ".join(c[3:] for c in changed[:5]) + (" ..." if len(changed) > 5 else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa-src", default=os.environ.get("NM_MESA_SRC", ""))
    ap.add_argument("--mesa-build", default=os.environ.get("NM_MESA_BUILD", ""))
    ap.add_argument("--commit", help="fail unless the files are exactly this commit")
    args = ap.parse_args()
    head, state = tree()
    print(f"SUITE: {head[:12] or 'unknown commit'}, {state}", flush=True)
    if args.commit and (state != "clean" or len(args.commit) < 7 or not head.startswith(args.commit.lower())):
        raise SystemExit(f"SUITE FAILED: these files are not {args.commit}, nothing was tested")
    with_air = bool(args.mesa_src or args.mesa_build)
    if with_air and (not args.mesa_src or not os.path.isfile(os.path.join(args.mesa_build, "src/compiler/nir/libnir.a"))):
        raise SystemExit("--mesa-src and --mesa-build must both point at a host Mesa build (src/compiler/nir/libnir.a)")

    if sys.platform != "darwin":
        print("SKIP: NativeAdrenoMetalV2 ObjC++ host runtime tests need macOS (Metal.framework)")
        return 0

    repo_root = REPO_ROOT
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        env = os.environ.copy()
        cargo_target = Path(env.get("CARGO_TARGET_DIR") or (td_path / "cargo-target"))
        env["CARGO_TARGET_DIR"] = str(cargo_target)
        # Without it a commit needs more stack than the queue threads of the tests have.
        env.setdefault("CARGO_PROFILE_DEV_OPT_LEVEL", "1")

        build(
            [
                env.get("CARGO", "cargo"),
                "build",
                "--manifest-path",
                str(repo_root / "Cargo.toml"),
                "-p",
                "native-metal-v2-ffi",
                "--features",
                "host-mock",
            ],
            env=env,
        )
        ffi_a = cargo_target / "debug/libnative_metal_v2_ffi.a"
        if not ffi_a.is_file():
            raise SystemExit(f"Missing {ffi_a}")

        pm4_dir = repo_root / "cpp/pm4-a740"
        objc_dir = repo_root / "objc/NativeAdrenoMetalV2"
        clang = [
            "xcrun",
            "clang++",
            "-std=c++20",
            "-isysroot",
            sdk,
            "-Wall",
            "-Wextra",
            "-Wno-missing-field-initializers",
            "-Werror",
            "-DNM_V2_HOST_TEST=1",
            *([] if with_air else ["-DNM_V2_NO_AIR_COMPILER=1"]),
            f"-I{repo_root / 'schema/include'}",
            f"-I{pm4_dir / 'include'}",
            f"-I{pm4_dir / 'third_party/mesa-registers/generated'}",
            f"-I{objc_dir}",
            *([f"-I{repo_root / 'cpp/air-to-nir/include'}"] if with_air else []),
        ]
        # What only an iOS build uses is unused here.
        objc_flags = ["-fobjc-arc", "-Wno-deprecated-declarations", "-Wno-unused-function", "-Wno-unused-variable",
                      "-Wno-unused-const-variable", "-Wno-unused-but-set-variable"]

        def compile_all(folder: str, tests: list[str], flags: list[str]) -> list[str]:
            """The driver and these tests, one object each, the tests last."""
            (td_path / folder).mkdir(exist_ok=True)
            srcs = [pm4_dir / s for s in PM4_SOURCES] + [objc_dir / "NativeAdrenoMetalV2.mm"] + [objc_dir / "tests" / t for t in tests]

            def one(src: Path) -> str:
                obj = td_path / folder / (src.stem + ".o")
                build(clang + flags + (objc_flags if src.suffix == ".mm" else []) + ["-c", str(src), "-o", str(obj)])
                return str(obj)

            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                return list(pool.map(one, srcs))

        # Their own processes, and by their name the render server. How passes are drawn depends on the chip, so one is built for the A810.
        *objs, runtime_obj, screen_obj = compile_all("a740", ["nmv2_objc_runtime_test.mm", "nmv2_screen_surface_test.mm"], [])
        *drop_objs, drop_obj, atlas_obj, xr10_obj, repeats_obj, cut_obj, video_obj, cpu_obj, log_obj, groups_obj, wait_obj, display_obj, depth_obj, once_obj, level_obj, tile_obj, direct_obj, last_obj, own_obj = compile_all("a810", ["nmv2_drop_hidden_test.mm", "nmv2_atlas_test.mm", "nmv2_xr10_test.mm", "nmv2_repeats_test.mm", "nmv2_cut_test.mm", "nmv2_video_test.mm", "nmv2_cpu_writes_test.mm", "nmv2_compile_log_test.mm", "nmv2_exact_groups_test.mm", "nmv2_surface_wait_test.mm", "nmv2_display_clear_test.mm", "nmv2_depth_clear_test.mm", "nmv2_drawn_once_test.mm", "nmv2_level_rows_test.mm", "nmv2_tile_read_test.mm", "nmv2_direct_write_test.mm", "nmv2_clear_last_test.mm", "nmv2_own_clean_test.mm"], ["-DNM_PM4_CHIP=A8XX", "-DNM_DEFAULT_CHIP_ID=0x44010000u"])

        words = td_path / "pm4_gen8_descriptors_test"
        build(clang + ["-DNM_PM4_CHIP=A8XX", str(pm4_dir / "tests" / (words.name + ".cpp")),
                     *(str(pm4_dir / "src" / s) for s in ("descriptors_a740.cpp", "ubwc_a740.cpp")), "-o", str(words)])
        run([str(words)])
        mesa_libs: list[str] = []
        if with_air:
            air_dir = repo_root / "cpp/air-to-nir"
            mesa_flags = [
                "xcrun", "clang++", "-std=c++20", "-isysroot", sdk, "-O1", "-g", "-Wall", "-Wextra",
                "-DHAVE_FUNC_ATTRIBUTE_PACKED=1", "-DNM_AIR_HAS_MESA=1", "-DNDEBUG",
                "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
                "-DHAVE_PTHREAD=1", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_STRUCT_TIMESPEC=1",
                f"-I{air_dir / 'include'}", f"-I{air_dir / 'src'}",
            ]
            for sub in ("include", "src", "src/compiler", "src/compiler/nir", "src/freedreno",
                        "src/freedreno/common", "src/freedreno/ir3"):
                mesa_flags += ["-isystem", os.path.join(args.mesa_src, sub)]
            for sub in ("src", "src/compiler", "src/compiler/nir", "src/freedreno/ir3", "src/freedreno/isa"):
                mesa_flags += ["-isystem", os.path.join(args.mesa_build, sub)]

            def compile_air(name: str) -> str:
                obj = td_path / ("air_" + Path(name).stem + ".o")
                build(mesa_flags + ["-c", str(air_dir / "src" / name), "-o", str(obj)])
                return str(obj)

            with concurrent.futures.ThreadPoolExecutor() as pool:
                air_objs = list(pool.map(compile_air, AIR_SOURCES))
            objs += air_objs
            drop_objs += air_objs
            mesa_libs = [os.path.join(args.mesa_build, lib) for lib in MESA_LIBS] + ["-lz"]
            for zdir in ("/opt/homebrew/lib", "/usr/local/lib"):
                if os.path.isfile(os.path.join(zdir, "libzstd.dylib")) or os.path.isfile(os.path.join(zdir, "libzstd.a")):
                    mesa_libs += [f"-L{zdir}", "-lzstd"]
                    break

        for name, test_objs in (("backboardd", [screen_obj, *objs]), ("drop/backboardd", [drop_obj, *drop_objs]), ("display/backboardd", [display_obj, *drop_objs]),
                                ("once/backboardd", [once_obj, *drop_objs]),
                                ("nmv2_atlas_test", [atlas_obj, *drop_objs]),
                                ("nmv2_depth_clear_test", [depth_obj, *drop_objs]),
                                ("nmv2_level_rows_test", [level_obj, *drop_objs]),
                                ("nmv2_clear_last_test", [last_obj, *drop_objs]),
                                ("nmv2_xr10_test", [xr10_obj, *drop_objs]),
                                ("nmv2_video_test", [video_obj, *drop_objs]),
                                ("nmv2_cpu_writes_test", [cpu_obj, *drop_objs]),
                                ("nmv2_own_clean_test", [own_obj, *drop_objs]),
                                ("nmv2_surface_wait_test", [wait_obj, *drop_objs]),
                                ("nmv2_repeats_test", [repeats_obj, *drop_objs]),
                                ("nmv2_cut_test", [cut_obj, *drop_objs]),
                                ("nmv2_compile_log_test", [log_obj, *drop_objs]),
                                ("nmv2_exact_groups_test", [groups_obj, *drop_objs]),
                                ("nmv2_tile_read_test", [tile_obj, *drop_objs]),
                                ("nmv2_direct_write_test", [direct_obj, *drop_objs]),
                                ("nmv2_objc_runtime_test", [runtime_obj, *objs])):
            bin_path = td_path / name
            bin_path.parent.mkdir(exist_ok=True)
            build(
                [
                    "xcrun",
                    "clang++",
                    "-isysroot",
                    sdk,
                    # NativeAdrenoMetalDevice subclasses IOGPU.framework's private IOGPUMetalDevice.
                    f"-F{sdk}/System/Library/PrivateFrameworks",
                    *test_objs,
                    str(ffi_a),
                    *mesa_libs,
                    "-framework",
                    "Foundation",
                    "-framework",
                    "Metal",
                    "-framework",
                    "IOSurface",
                    "-framework",
                    "IOKit",
                    "-framework",
                    "OSLog",
                    "-Wl,-weak_framework,IOGPU",
                    "-o",
                    str(bin_path),
                ]
            )
            if name == "nmv2_repeats_test":
                for mode in ("0", "2"):  # all drawn, and only counted; without the variable they are left out
                    run(["env", f"NATIVE_METAL_DROP_REPEATS={mode}", str(bin_path)])
            if name == "nmv2_cpu_writes_test":
                for mode in ("0", "2"):  # left alone, and only counted; without the variable they are written back
                    run(["env", f"NATIVE_METAL_CLEAN_CPU_WRITES={mode}", str(bin_path)])
            if name == "nmv2_own_clean_test":  # without a variable an older kernel, which does not say what own memory is
                for case in (["NM_MOCK_OWN_WC=1"], ["NM_MOCK_OWN_WC=cached"], ["NM_MOCK_OWN_WC=1", "NM_V2_OWN_CLEAN=1"]):
                    run(["env", *case, str(bin_path)])
            if name == "once/backboardd":  # left alone at 0; on without the variable
                for switch in ("NATIVE_METAL_DRAWN_ONCE=0", "NATIVE_METAL_DRAWN_ONCE=1"):
                    run(["env", switch, "NM_DISABLE_SDS=1", str(bin_path)])
            if name == "nmv2_tile_read_test":  # all in rows at 0; 1 as without the variable; 2, what only the bench asks for
                for mode in ("0", "1", "2"):
                    run(["env", f"NATIVE_METAL_TILES_READ={mode}", str(bin_path)])
            if name == "display/backboardd":
                for mode in ("0", "2"):
                    run(["env", f"NATIVE_METAL_A810_FAST_CLEAR={mode}", str(bin_path)])
            if name == "nmv2_depth_clear_test":
                for mode in ("0", "1"):
                    run(["env", f"NATIVE_METAL_A810_DEPTH_UBWC={mode}", str(bin_path)])
                run(["env", "NATIVE_METAL_A810_DEPTH_UBWC=1", "NATIVE_METAL_A810_FAST_CLEAR=0", str(bin_path)])
            if name == "nmv2_level_rows_test":  # 0: the shortest rows, which only fit a GPU that halves bytes; without the variable as with 1
                for mode in ("0", "1"):
                    run(["env", f"NATIVE_METAL_LEVEL_ROWS={mode}", str(bin_path)])
            if name == "nmv2_clear_last_test":  # without the variable as with 1
                run(["env", "NATIVE_METAL_CLEAR_LAST=0", str(bin_path)])
                run(["env", "NATIVE_METAL_A810_DEPTH_UBWC=0", str(bin_path)])
            if name == "nmv2_video_test":  # pictures made by the compute shader; without the variable they are drawn
                run(["env", "NATIVE_METAL_VIDEO_DRAW=0", str(bin_path)])
            if name == "nmv2_surface_wait_test":
                run(["env", "NATIVE_METAL_SURFACE_WAIT=0", str(bin_path)])
                run(["env", "NATIVE_METAL_SURFACE_WAIT_DEFAULT=0", str(bin_path)])
                compositor = td_path / "wait" / "backboardd"  # which hands nothing over
                compositor.parent.mkdir()
                shutil.copy2(bin_path, compositor)
                run(["env", "NATIVE_METAL_SURFACE_WAIT=1", str(compositor)])
            if name == "nmv2_cut_test":
                for mode in ("0", "2"):  # off, and only measured; without the variable they are cut
                    run(["env", f"NATIVE_METAL_CUT_PASSES={mode}", str(bin_path)])
                compositor = td_path / "cut" / "backboardd"  # which cuts nothing, with and without the variable
                compositor.parent.mkdir()
                shutil.copy2(bin_path, compositor)
                run([str(compositor), "20"])
                run(["env", "NATIVE_METAL_CUT_PASSES=1", str(compositor), "20"])
                run(["env", "NATIVE_METAL_CUT_PASSES_DEFAULT=0", str(bin_path), "20"])
            if name == "nmv2_exact_groups_test":
                run(["env", "NATIVE_METAL_EXACT_GROUPS=0", str(bin_path)])
            if name == "nmv2_direct_write_test":  # without the variable as with 1
                for mode in ("0", "1"):
                    run(["env", f"NATIVE_METAL_DIRECT_WRITE={mode}", str(bin_path)])
            if name == "nmv2_compile_log_test":
                run([str(bin_path), "off"])
            run([str(bin_path)])
    if tree() != (head, state):
        FAILED.append("the files changed while they were tested")
    for line in FAILED:
        print(f"SUITE: {line}")
    print(f"SUITE {'FAILED' if FAILED else 'PASSED'}: {len(RUNS)} runs, {len(FAILED)} not passed, {head[:12] or 'unknown commit'}, {state}", flush=True)
    return 1 if FAILED else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"SUITE FAILED: not everything could be built, so the tests did not run to their end: {e.cmd[0]} ended with {e.returncode}")
