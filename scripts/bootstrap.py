#!/usr/bin/env python3
"""Cross-platform zero-admin bootstrap and launcher for Overtone."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
VENV_DIR = REPO_ROOT / ".venv"


def log(msg: str) -> None:
    print(f"[overtone] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[overtone] Warning: {msg}", file=sys.stderr, flush=True)


def is_windows() -> bool:
    return os.name == "nt"


def is_macos() -> bool:
    return sys.platform == "darwin"


def venv_bin_dir() -> Path:
    return VENV_DIR / ("Scripts" if is_windows() else "bin")


def venv_python() -> Path:
    return venv_bin_dir() / ("python.exe" if is_windows() else "python")


def exe_name(name: str) -> str:
    return f"{name}.exe" if is_windows() and not name.endswith(".exe") else name


def find_existing_file(candidates: List[Path], cmd_name: str) -> Optional[str]:
    for cand in candidates:
        if cand.is_file() and (is_windows() or os.access(cand, os.X_OK)):
            return str(cand)
    found = shutil.which(cmd_name)
    if found:
        return found
    return None


def find_venv_imageio_ffmpeg() -> Optional[str]:
    if not VENV_DIR.is_dir():
        return None
    if is_windows():
        bins = VENV_DIR / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries"
        matches = sorted(bins.glob("ffmpeg-*.exe"), reverse=True) if bins.is_dir() else []
    else:
        matches = []
        lib_dir = VENV_DIR / "lib"
        if lib_dir.is_dir():
            for py_dir in sorted(lib_dir.glob("python*"), reverse=True):
                bins = py_dir / "site-packages" / "imageio_ffmpeg" / "binaries"
                if bins.is_dir():
                    matches.extend(sorted(bins.glob("ffmpeg-*"), reverse=True))
    for hit in matches:
        if hit.is_file() and (is_windows() or os.access(hit, os.X_OK)):
            return str(hit)
    return None


def download_file(url: str, dest: Path, timeout: int = 180) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "overtone-bootstrap/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def make_executable(path: Path) -> None:
    if not is_windows() and path.is_file():
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def ensure_venv() -> Optional[Path]:
    py = venv_python()
    if py.is_file():
        return py
    log("Creating Python virtual environment (.venv)...")
    res = subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)])
    if res.returncode != 0 or not py.is_file():
        warn("Could not create .venv.")
        return None
    return py


def ensure_ytdlp(skip_tools: bool, offline: bool) -> Optional[str]:
    name = exe_name("yt-dlp")
    candidates = [
        TOOLS_DIR / name,
        venv_bin_dir() / name,
    ]
    if not is_windows():
        home = Path.home()
        candidates.extend([
            home / ".local" / "share" / "overtone" / "tools" / name,
            home / "Library" / "Application Support" / "overtone" / "tools" / name,
            Path("/opt/homebrew/bin") / name,
            Path("/usr/local/bin") / name,
            Path("/home/linuxbrew/.linuxbrew/bin") / name,
            home / ".local" / "bin" / name,
            Path("/snap/bin") / name,
            home / ".local" / "share" / "pipx" / "venvs" / "yt-dlp" / "bin" / name,
        ])
    found = find_existing_file(candidates, "yt-dlp")
    if found:
        log(f"yt-dlp found: {found}")
        return found

    if skip_tools or offline:
        warn("yt-dlp not found (skipping download).")
        return None

    asset = "yt-dlp.exe" if is_windows() else ("yt-dlp_macos" if is_macos() else "yt-dlp")
    url = f"https://github.com/yt-dlp/yt-dlp/releases/latest/download/{asset}"
    dest = TOOLS_DIR / name
    log(f"Downloading portable yt-dlp to {dest}...")
    try:
        download_file(url, dest, timeout=120)
        make_executable(dest)
        log(f"Installed yt-dlp: {dest}")
        return str(dest)
    except (urllib.error.URLError, OSError) as exc:
        warn(f"Could not download yt-dlp ({exc}). Continuing without it.")
        return None


def install_imageio_ffmpeg() -> Optional[str]:
    py = ensure_venv()
    if py is None:
        return None
    log("Installing imageio-ffmpeg into .venv as portable ffmpeg fallback...")
    res = subprocess.run([str(py), "-m", "pip", "install", "imageio-ffmpeg"])
    if res.returncode != 0:
        warn("imageio-ffmpeg installation failed.")
        return None
    return find_venv_imageio_ffmpeg()


def try_download_linux_ffmpeg() -> Optional[str]:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        asset = "ffmpeg-master-latest-linux64-gpl.tar.xz"
    elif machine in ("aarch64", "arm64"):
        asset = "ffmpeg-master-latest-linuxarm64-gpl.tar.xz"
    else:
        return None
    url = f"https://github.com/BtbN/FFmpeg-Builds/releases/latest/download/{asset}"
    out_dir = TOOLS_DIR / "ffmpeg" / "bin"
    log("Downloading portable Linux ffmpeg build into tools/ffmpeg/bin/...")
    with tempfile.TemporaryDirectory(prefix="overtone_ff_") as tmp_str:
        tmp_dir = Path(tmp_str)
        archive = tmp_dir / asset
        try:
            download_file(url, archive, timeout=300)
            with tarfile.open(archive, mode="r:*") as tf:
                for member in tf.getmembers():
                    base = Path(member.name).name
                    if base in ("ffmpeg", "ffprobe") and member.isfile():
                        out_dir.mkdir(parents=True, exist_ok=True)
                        target = out_dir / base
                        src = tf.extractfile(member)
                        if src is None:
                            continue
                        with src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        make_executable(target)
            ff = out_dir / "ffmpeg"
            if ff.is_file():
                log(f"Installed ffmpeg: {ff}")
                return str(ff)
        except (urllib.error.URLError, tarfile.TarError, OSError) as exc:
            warn(f"Portable ffmpeg tarball failed ({exc}); trying imageio-ffmpeg fallback.")
    return None


def ensure_ffmpeg(skip_tools: bool, offline: bool) -> Optional[str]:
    name = exe_name("ffmpeg")
    candidates = [
        TOOLS_DIR / "ffmpeg" / "bin" / name,
        TOOLS_DIR / name,
        venv_bin_dir() / name,
    ]
    img_ff = find_venv_imageio_ffmpeg()
    if img_ff:
        candidates.append(Path(img_ff))
    if not is_windows():
        home = Path.home()
        candidates.extend([
            home / ".local" / "share" / "overtone" / "tools" / "ffmpeg" / "bin" / name,
            home / "Library" / "Application Support" / "overtone" / "tools" / "ffmpeg" / "bin" / name,
            Path("/opt/homebrew/bin") / name,
            Path("/usr/local/bin") / name,
            Path("/home/linuxbrew/.linuxbrew/bin") / name,
            home / ".local" / "bin" / name,
            Path("/snap/bin") / name,
        ])
    found = find_existing_file(candidates, "ffmpeg")
    if found:
        log(f"ffmpeg found: {found}")
        return found

    if skip_tools or offline:
        warn("ffmpeg not found (skipping download). WAV & browser-decoded uploads still work.")
        return None

    if sys.platform.startswith("linux"):
        ff = try_download_linux_ffmpeg()
        if ff:
            return ff

    ff = install_imageio_ffmpeg()
    if ff:
        log(f"Installed ffmpeg via imageio-ffmpeg: {ff}")
        return ff

    warn("Could not install ffmpeg. WAV & browser-decoded uploads still work.")
    return None


def find_newest_overtone() -> Optional[Path]:
    name = exe_name("overtone")
    candidates = [
        REPO_ROOT / "build-studio" / "cli" / "Release" / name,
        REPO_ROOT / "build-msvc" / "cli" / "Release" / name,
        REPO_ROOT / "build-portable" / "cli" / "Release" / name,
        REPO_ROOT / "build-linux" / "cli" / name,
        REPO_ROOT / "build" / "cli" / "Release" / name,
        REPO_ROOT / "build" / "cli" / name,
        TOOLS_DIR / "bin" / name,
        REPO_ROOT / name,
    ]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        return None
    return max(existing, key=lambda p: p.stat().st_mtime)


def build_from_source() -> Optional[Path]:
    cmake = shutil.which("cmake")
    if not cmake:
        warn("cmake not found on PATH; cannot build overtone automatically.")
        return None
    build_dir = REPO_ROOT / "build-studio"
    log("Building overtone in build-studio/ (Release)...")
    if not (build_dir / "CMakeCache.txt").is_file():
        cfg = [cmake, "-S", str(REPO_ROOT), "-B", str(build_dir)]
        if shutil.which("ninja"):
            cfg.extend(["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"])
        elif not is_windows():
            cfg.append("-DCMAKE_BUILD_TYPE=Release")
        else:
            cfg.extend(["-A", "x64"])
        if subprocess.run(cfg).returncode != 0:
            warn("CMake configure failed.")
            return None
    bld = [cmake, "--build", str(build_dir), "--target", "overtone"]
    if is_windows():
        bld.extend(["--config", "Release"])
    if subprocess.run(bld).returncode != 0:
        warn("CMake build failed.")
        return None
    return find_newest_overtone()


def ensure_web_dist(offline: bool) -> None:
    dist_index = REPO_ROOT / "web" / "dist" / "index.html"
    web_dir = REPO_ROOT / "web"
    if dist_index.is_file() or not (web_dir / "package.json").is_file():
        return
    npm = shutil.which("npm")
    if not npm:
        warn("npm not found; starting with the embedded web UI.")
        return
    if not (web_dir / "node_modules").is_dir():
        if offline:
            warn("web/dist and web/node_modules missing in offline mode; using embedded UI.")
            return
        log("Installing web UI dependencies (npm --prefix web ci)...")
        if subprocess.run([npm, "--prefix", str(web_dir), "ci"]).returncode != 0:
            warn("npm ci failed; using embedded UI.")
            return
    log("Building web UI (npm --prefix web run build)...")
    if subprocess.run([npm, "--prefix", str(web_dir), "run", "build"]).returncode != 0:
        warn("Web UI build failed; using embedded UI.")


def ensure_captions(with_captions: bool, offline: bool) -> None:
    if not with_captions:
        return
    if offline:
        warn("--with-captions skipped in --offline mode.")
        return
    py = ensure_venv()
    if py is None:
        return
    log("Installing faster-whisper==1.2.1 into .venv...")
    if subprocess.run([str(py), "-m", "pip", "install", "faster-whisper==1.2.1"]).returncode != 0:
        warn("Failed to install faster-whisper.")
        return
    log("Caching tiny.en Whisper model...")
    subprocess.run([
        str(py),
        "-c",
        "from faster_whisper import WhisperModel; "
        "WhisperModel('tiny.en', device='cpu', compute_type='int8')",
    ])


def ensure_onnx(with_onnx: bool, offline: bool, skip_build: bool = False) -> bool:
    if not with_onnx:
        return False
    if offline:
        warn("--with-onnx skipped in --offline mode.")
        return False

    if is_windows():
        setup_ps1 = REPO_ROOT / "scripts" / "setup-onnx.ps1"
        if not setup_ps1.is_file():
            warn("scripts/setup-onnx.ps1 not found; skipping ONNX setup.")
            return False
        shell = shutil.which("powershell") or shutil.which("pwsh")
        if not shell:
            warn("PowerShell not found; skipping ONNX setup.")
            return False
        cmd = [shell, "-ExecutionPolicy", "Bypass", "-File", str(setup_ps1)]
        if skip_build:
            cmd.append("-SkipBuild")
        log("Running scripts/setup-onnx.ps1...")
        res = subprocess.run(cmd)
        if res.returncode != 0:
            warn("ONNX Runtime setup script failed.")
        return False

    ort_version = "1.24.4"
    ort_root = TOOLS_DIR / "onnxruntime"
    ort_inc = ort_root / "include" / "onnxruntime_cxx_api.h"
    ort_lib_dir = ort_root / "lib"
    has_ort_lib = ort_lib_dir.is_dir() and any(
        p.name.startswith("libonnxruntime.")
        for p in ort_lib_dir.iterdir()
        if p.is_file()
    )
    installed_sdk = False

    if not (ort_inc.is_file() and has_ort_lib):
        machine = platform.machine().lower()
        if sys.platform.startswith("linux"):
            if machine in ("x86_64", "amd64"):
                slug = f"onnxruntime-linux-x64-{ort_version}"
            elif machine in ("aarch64", "arm64"):
                slug = f"onnxruntime-linux-aarch64-{ort_version}"
            else:
                warn(f"Unsupported Linux architecture for ONNX Runtime download: {machine}")
                return False
        elif is_macos():
            if machine in ("arm64", "aarch64"):
                slug = f"onnxruntime-osx-arm64-{ort_version}"
            else:
                warn(
                    f"Prebuilt ONNX Runtime {ort_version} archive is unavailable for "
                    f"macOS architecture '{machine}'."
                )
                return False
        else:
            warn(f"Unsupported platform for automatic ONNX Runtime download: {sys.platform}")
            return False

        url = (
            f"https://github.com/microsoft/onnxruntime/releases/download/"
            f"v{ort_version}/{slug}.tgz"
        )
        log(f"Downloading ONNX Runtime {ort_version} ({slug}) into tools/onnxruntime/...")
        with tempfile.TemporaryDirectory(prefix="overtone_ort_") as tmp_str:
            tmp_dir = Path(tmp_str)
            archive = tmp_dir / f"{slug}.tgz"
            try:
                download_file(url, archive, timeout=300)
                ort_root_resolved = ort_root.resolve()
                with tarfile.open(archive, mode="r:gz") as tf:
                    top_prefix = f"{slug}/"
                    for member in tf.getmembers():
                        if not member.name.startswith(top_prefix):
                            continue
                        rel = Path(member.name[len(top_prefix):])
                        if (
                            not rel.parts
                            or rel.is_absolute()
                            or ".." in rel.parts
                            or rel.parts[0] not in ("include", "lib")
                        ):
                            continue
                        target = ort_root / rel
                        if not target.resolve().is_relative_to(ort_root_resolved):
                            continue
                        if member.isdir():
                            target.mkdir(parents=True, exist_ok=True)
                        elif member.issym():
                            if member.linkname.startswith("/") or ".." in Path(member.linkname).parts:
                                continue
                            target.parent.mkdir(parents=True, exist_ok=True)
                            if target.exists() or target.is_symlink():
                                target.unlink()
                            os.symlink(member.linkname, target)
                        elif member.isfile():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            src = tf.extractfile(member)
                            if src is None:
                                continue
                            with src, target.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                log("Installed ONNX Runtime SDK into tools/onnxruntime/")
                installed_sdk = True
            except (urllib.error.URLError, tarfile.TarError, OSError) as exc:
                warn(f"Could not download ONNX Runtime ({exc}).")
                return False
    else:
        log("ONNX Runtime SDK already present at tools/onnxruntime/")

    fetch_script = REPO_ROOT / "ml" / "training" / "fetch_pretrained_onnx.py"
    if not fetch_script.is_file():
        warn("ml/training/fetch_pretrained_onnx.py not found; skipping pretrained models.")
        return installed_sdk

    py = venv_python() if venv_python().is_file() else Path(sys.executable)
    models_dir = REPO_ROOT / "models" / "onnx"
    models_dir.mkdir(parents=True, exist_ok=True)
    for model_name in ("htdemucs_6s_fp16", "basic_pitch"):
        log(f"Fetching pretrained model '{model_name}'...")
        res = subprocess.run([
            str(py), str(fetch_script),
            "--model", model_name,
            "--out-dir", str(models_dir),
        ])
        if res.returncode != 0:
            warn(f"Failed to fetch pretrained model '{model_name}'.")
    return installed_sdk


def resolve_inference_device(
    cli_device: Optional[str],
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Return the effective inference device from CLI flag or environment."""
    if cli_device is not None:
        normalized = cli_device.strip().lower()
        if normalized not in ("auto", "cpu"):
            raise ValueError(
                f"Invalid inference device {cli_device!r}; expected 'auto' or 'cpu'."
            )
        return normalized
    source = os.environ if env is None else env
    existing = source.get("OVERTONE_ONNX_DEVICE")
    if existing is not None and existing.strip():
        return existing.strip().lower()
    return None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bootstrap portable tools and launch Overtone Studio UI."
    )
    parser.add_argument("--port", type=int, default=0, help="Port for overtone serve")
    parser.add_argument(
        "--inference-device",
        type=lambda value: value.strip().lower(),
        choices=("auto", "cpu"),
        help="Try available accelerators or force CPU inference",
    )
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser")
    parser.add_argument("--skip-tools", action="store_true", help="Skip downloading yt-dlp/ffmpeg")
    parser.add_argument("--offline", action="store_true", help="Do not perform network downloads")
    parser.add_argument("--with-captions", action="store_true", help="Install faster-whisper in .venv")
    parser.add_argument(
        "--with-onnx",
        action="store_true",
        help="Download ONNX Runtime SDK into tools/onnxruntime/ and pretrained 6-stem/Basic Pitch models",
    )
    parser.add_argument("--build-from-source", action="store_true", help="Force CMake rebuild")
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]

    os.chdir(REPO_ROOT)

    installed_sdk = ensure_onnx(
        args.with_onnx, args.offline, skip_build=args.build_from_source
    )
    need_rebuild = args.build_from_source or installed_sdk

    exe = build_from_source() if need_rebuild else find_newest_overtone()
    if exe is None and not args.offline:
        exe = build_from_source()
    if exe is None:
        print(
            "[overtone] Error: No overtone binary found.\n"
            "Build it first with cmake (e.g. `cmake --preset linux-release && "
            "cmake --build --preset linux-release`) and re-run.",
            file=sys.stderr,
        )
        return 1

    ensure_web_dist(args.offline)
    ytdlp = ensure_ytdlp(args.skip_tools, args.offline)
    ffmpeg = ensure_ffmpeg(args.skip_tools, args.offline)
    ensure_captions(args.with_captions, args.offline)

    cmd = [str(exe), "serve"]
    if args.port > 0:
        cmd.extend(["--port", str(args.port)])
    if args.no_open:
        cmd.append("--no-open")
    if ytdlp:
        cmd.extend(["--ytdlp-path", ytdlp])
    if ffmpeg:
        cmd.extend(["--ffmpeg-path", ffmpeg])
    cmd.extend(extra)

    if args.inference_device is not None:
        device = resolve_inference_device(args.inference_device, os.environ)
        os.environ["OVERTONE_ONNX_DEVICE"] = device
        if device == "cpu":
            log("Inference device: CPU (forced via --inference-device)")
        else:
            log("Inference device: auto (GPU/CPU detection via --inference-device)")
    else:
        device = resolve_inference_device(None, os.environ)
        if device == "cpu":
            log("Inference device: CPU (forced via OVERTONE_ONNX_DEVICE)")
        elif device == "auto":
            log("Inference device: auto (GPU/CPU detection via OVERTONE_ONNX_DEVICE)")
        elif device is not None:
            log(f"Inference device: {device} (from OVERTONE_ONNX_DEVICE)")
        else:
            log("Inference device: auto (default GPU/CPU detection)")
    log("Launching " + " ".join(cmd))
    if not is_windows():
        os.execv(str(exe), cmd)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
