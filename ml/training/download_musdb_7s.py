"""Download, extract, and manifest helper for MUSDB18-7-WAV.

Dataset: SiSEC18-MUS 7-second excerpts (MUSDB18-7-WAV)
Official URL: https://zenodo.org/records/1256064 (DOI: 10.5281/zenodo.1256064)
Archive: MUSDB18-7-WAV.zip (932.8 MB)
License: STRICTLY NON-COMMERCIAL research and educational use only.
Check the Zenodo record license terms before downloading or redistributing.

Downloads are strictly opt-in via `--download`. Extracted folders preserve the
`<root>/{train,test}/<track>/{mixture,vocals,bass,drums,other}.wav` layout
expected by both `train_separator_onnx.py` and `eval_overtone.py`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence
import urllib.request
import zipfile

ZENODO_RECORD_ID = "1256064"
ZENODO_URL = f"https://zenodo.org/records/{ZENODO_RECORD_ID}"
DOI = f"10.5281/zenodo.{ZENODO_RECORD_ID}"
ARCHIVE_NAME = "MUSDB18-7-WAV.zip"
ARCHIVE_SIZE_LABEL = "932.8 MB"
LICENSE = "Non-commercial research and educational use only"

BASE_STEMS = ("vocals", "bass", "drums", "other")
OPTIONAL_STEMS = ("guitar", "piano")
ALL_STEMS = BASE_STEMS + OPTIONAL_STEMS


def print_notice() -> None:
    print(f"MUSDB18-7-WAV: {ZENODO_URL} (DOI: {DOI})")
    print(f"Archive: {ARCHIVE_NAME} ({ARCHIVE_SIZE_LABEL})")
    print(f"License: {LICENSE}")


def download_archive(raw_dir: pathlib.Path, filename: str = ARCHIVE_NAME) -> pathlib.Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Skipping existing {dest}")
        return dest
    url = f"{ZENODO_URL}/files/{filename}?download=1"
    print(f"Downloading {filename} ({ARCHIVE_SIZE_LABEL}) from {url} ...")

    def _progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0 and blocks % 512 == 0:
            pct = min(100.0, 100.0 * blocks * block_size / float(total))
            print(f"  {filename}: {pct:5.1f}%", end="\r", flush=True)

    urllib.request.urlretrieve(url, str(dest), reporthook=_progress)
    print(f"  {filename}: done ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
    return dest


def extract_archive(archive: pathlib.Path, extract_dir: pathlib.Path) -> pathlib.Path:
    if not archive.exists():
        raise SystemExit(f"Archive not found: {archive} (pass --download to fetch it)")
    extract_dir.mkdir(parents=True, exist_ok=True)
    target_root = extract_dir.resolve()
    print(f"Extracting {archive.name} -> {extract_dir}")
    with zipfile.ZipFile(archive, "r") as zf:
        safe_members = []
        for member in zf.infolist():
            name = member.filename
            if name.startswith("__MACOSX/") or "/__MACOSX/" in name:
                continue
            dest = (target_root / name).resolve()
            try:
                dest.relative_to(target_root)
            except ValueError as exc:
                raise ValueError(
                    f"Unsafe zip member path in {archive.name}: {name}"
                ) from exc
            safe_members.append(member)
        zf.extractall(target_root, members=safe_members)
    return extract_dir


def _has_track_dirs(directory: pathlib.Path) -> bool:
    if not directory.is_dir():
        return False
    return any(
        p.is_dir() and (p / "mixture.wav").exists() for p in directory.iterdir()
    )


def discover_dataset_root(search_root: pathlib.Path) -> pathlib.Path:
    """Locate root directory containing train/test split folders or flat tracks."""
    candidates = [search_root]
    if search_root.is_dir():
        candidates.extend(sorted(p for p in search_root.iterdir() if p.is_dir()))
        for sub in list(candidates[1:]):
            candidates.extend(sorted(p for p in sub.iterdir() if p.is_dir()))

    for cand in candidates:
        if (cand / "train").is_dir() or (cand / "test").is_dir():
            if _has_track_dirs(cand / "train") or _has_track_dirs(cand / "test"):
                return cand
    for cand in candidates:
        if _has_track_dirs(cand):
            return cand
    raise SystemExit(
        f"No MUSDB18 track folders containing mixture.wav found under {search_root}"
    )


def _collect_split_tracks(
    dataset_root: pathlib.Path, split: str
) -> List[tuple[Optional[str], pathlib.Path]]:
    items: List[tuple[Optional[str], pathlib.Path]] = []
    if split == "all":
        split_names = [s for s in ("train", "test") if (dataset_root / s).is_dir()]
    else:
        split_names = [split] if (dataset_root / split).is_dir() else []

    if split_names:
        for s_name in split_names:
            for p in sorted((dataset_root / s_name).iterdir()):
                if p.is_dir() and (p / "mixture.wav").exists():
                    items.append((s_name, p))
        return items

    if _has_track_dirs(dataset_root):
        for p in sorted(dataset_root.iterdir()):
            if p.is_dir() and (p / "mixture.wav").exists():
                items.append((None, p))
        return items

    raise SystemExit(
        f"Requested split '{split}' not found under {dataset_root}"
    )


def write_benchmark_manifest(
    dataset_root: pathlib.Path,
    manifest_path: pathlib.Path,
    *,
    split: str = "test",
    limit: Optional[int] = None,
) -> int:
    tracks = _collect_split_tracks(dataset_root, split)
    if limit is not None:
        tracks = tracks[: max(0, limit)]

    clips: List[Dict[str, Any]] = []
    for s_name, track_dir in tracks:
        mix_path = (track_dir / "mixture.wav").resolve()
        ref_stems = {
            stem: str((track_dir / f"{stem}.wav").resolve())
            for stem in ALL_STEMS
            if (track_dir / f"{stem}.wav").exists()
        }
        if not ref_stems:
            continue
        clip_id = f"{s_name}/{track_dir.name}" if s_name else track_dir.name
        entry: Dict[str, Any] = {
            "id": clip_id,
            "audio": str(mix_path),
            "ref_stems": ref_stems,
        }
        if s_name is not None:
            entry["split"] = s_name
        clips.append(entry)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"clips": clips}, indent=2), encoding="utf-8")
    print(f"Wrote benchmark manifest with {len(clips)} clip(s) to {manifest_path}")
    print(f"Separator training --data-root: {dataset_root.resolve()}")
    return len(clips)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            f"Opt-in downloader/extractor and manifest builder for MUSDB18-7-WAV "
            f"({ZENODO_URL}, {ARCHIVE_SIZE_LABEL}; {LICENSE})."
        )
    )
    p.add_argument(
        "--raw-dir",
        type=pathlib.Path,
        required=True,
        help="Directory holding MUSDB18-7-WAV.zip and extracted dataset.",
    )
    p.add_argument(
        "--extract-dir",
        type=pathlib.Path,
        default=None,
        help="Extraction directory (defaults to <raw-dir>/MUSDB18-7-WAV).",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Opt-in download of MUSDB18-7-WAV.zip (932.8 MB) from Zenodo record 1256064.",
    )
    p.add_argument(
        "--extract",
        action="store_true",
        help="Safely extract MUSDB18-7-WAV.zip with path-traversal checks.",
    )
    p.add_argument(
        "--write-manifest",
        type=pathlib.Path,
        default=None,
        help="Write an eval_overtone.py benchmark manifest JSON to this path.",
    )
    p.add_argument(
        "--split",
        choices=("test", "train", "all"),
        default="test",
        help="Dataset split included in the generated manifest (default: test).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Include at most N tracks in the generated manifest.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    print_notice()
    extract_dir = args.extract_dir or (args.raw_dir / pathlib.Path(ARCHIVE_NAME).stem)
    archive = args.raw_dir / ARCHIVE_NAME

    if not args.download and not args.extract and args.write_manifest is None:
        print("No action requested. Pass --download, --extract, and/or --write-manifest.")
        return 0

    if args.download:
        archive = download_archive(args.raw_dir)
    if args.extract:
        extract_archive(archive, extract_dir)
    if args.write_manifest is not None:
        search_root = extract_dir if extract_dir.exists() else args.raw_dir
        dataset_root = discover_dataset_root(search_root)
        write_benchmark_manifest(
            dataset_root,
            args.write_manifest,
            split=args.split,
            limit=args.limit,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
