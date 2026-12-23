"""Download open-weights pretrained ONNX models for Overtone.

Fetches permissively licensed checkpoints for optional ONNX Runtime execution
(-DOVERTONE_USE_ONNXRUNTIME=ON):
  - basic_pitch: Spotify Basic Pitch nmp.onnx (Apache-2.0, ~230 KB).
  - htdemucs_6s_conv: HTDemucs 6-stem conv-STFT/iSTFT ONNX (MIT, ~235 MB).
  - htdemucs_6s_fp32: HTDemucs 6-stem fp32 ONNX (MIT, ~258 MB).
  - htdemucs_6s_fp16: HTDemucs 6-stem fp16-weights ONNX (MIT, ~136 MB).
  - htdemucs_4s_fp16: HTDemucs 4-stem fp16-weights ONNX (MIT, ~166 MB).
  - htdemucs_ft_conv: Single-graph fused 4-stem specialist HTDemucs bag ONNX
    (MIT, ~811 MB; input mix [1,2,343980] fp32, output sources [1,4,2,343980] fp32).
  - melband_roformer_vocals: Mel-Band RoFormer Kim Vocal 2, FP16 + fused opset-23
    Attention (MIT, ~495 MB; input mix [1,2,352800] fp32, output sources
    [1,2,2,352800] fp16 where index 0=vocals, index 1=accompaniment).
"""

import argparse
import pathlib
import sys
import urllib.request

MODELS = {
    "basic_pitch": {
        "url": (
            "https://raw.githubusercontent.com/spotify/basic-pitch/main/"
            "basic_pitch/saved_models/icassp_2022/nmp.onnx"
        ),
        "filename": "basic_pitch_nmp.onnx",
        "license": "Apache-2.0",
        "approx_size": "~230 KB",
    },
    "htdemucs_6s_conv": {
        "url": (
            "https://huggingface.co/smank/htdemucs-onnx/resolve/main/"
            "htdemucs_6s.onnx"
        ),
        "filename": "htdemucs_6s_conv.onnx",
        "license": "MIT",
        "approx_size": "~235 MB",
    },
    "htdemucs_6s_fp32": {
        "url": (
            "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/"
            "htdemucs_6s.onnx"
        ),
        "filename": "htdemucs_6s.onnx",
        "license": "MIT",
        "approx_size": "~258 MB",
    },
    "htdemucs_6s_fp16": {
        "url": (
            "https://huggingface.co/StemSplitio/htdemucs-6s-onnx/resolve/main/"
            "htdemucs_6s_fp16weights.onnx"
        ),
        "filename": "htdemucs_6s_fp16weights.onnx",
        "license": "MIT",
        "approx_size": "~136 MB",
    },
    "htdemucs_4s_fp16": {
        "url": (
            "https://huggingface.co/StemSplitio/htdemucs-onnx/resolve/main/"
            "htdemucs_fp16weights.onnx"
        ),
        "filename": "htdemucs_fp16weights.onnx",
        "license": "MIT",
        "approx_size": "~166 MB",
    },
    "htdemucs_ft_conv": {
        "url": (
            "https://huggingface.co/smank/htdemucs-onnx/resolve/main/"
            "htdemucs_ft.onnx"
        ),
        "filename": "htdemucs_ft_conv.onnx",
        "license": "MIT",
        "approx_size": "~811 MB",
    },
    "melband_roformer_vocals": {
        "url": (
            "https://huggingface.co/nyatori/mel-band-roformer-vocals-onnx/resolve/main/"
            "melband_roformer_vocals_fp16_fused.onnx"
        ),
        "filename": "melband_roformer_vocals_fp16_fused.onnx",
        "license": "MIT",
        "approx_size": "~495 MB",
    },
}


def download_file(url: str, dst: pathlib.Path) -> None:
  dst.parent.mkdir(parents=True, exist_ok=True)
  tmp = dst.with_suffix(dst.suffix + ".part")
  req = urllib.request.Request(url, headers={"User-Agent": "overtone-fetch/0.5"})
  with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
    total = int(resp.headers.get("Content-Length", "0") or 0)
    done = 0
    while True:
      chunk = resp.read(1024 * 1024)
      if not chunk:
        break
      out.write(chunk)
      done += len(chunk)
      if total > 0:
        pct = 100.0 * done / total
        print(f"\r  {done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.0f}%)",
              end="", flush=True)
  if total > 0:
    print()
  tmp.replace(dst)


def verify_onnx(path: pathlib.Path) -> None:
  try:
    import onnxruntime as ort
  except ImportError:
    print("  (onnxruntime not installed; skipping graph load check)")
    return
  sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  ins = [(i.name, i.shape) for i in sess.get_inputs()]
  outs = [(o.name, o.shape) for o in sess.get_outputs()]
  print(f"  verified inputs={ins} outputs={outs}")


def main() -> int:
  parser = argparse.ArgumentParser(
      description="Download open-weights ONNX checkpoints for Overtone."
  )
  parser.add_argument(
      "--model",
      choices=sorted(MODELS.keys()) + ["all"],
      default="basic_pitch",
      help="Model checkpoint to fetch.",
  )
  parser.add_argument(
      "--out-dir",
      type=pathlib.Path,
      default=pathlib.Path("models/onnx"),
      help="Target directory (gitignored *.onnx).",
  )
  parser.add_argument("--force", action="store_true", help="Re-download existing files.")
  args = parser.parse_args()

  selected = sorted(MODELS.keys()) if args.model == "all" else [args.model]
  for key in selected:
    spec = MODELS[key]
    dst = args.out_dir / spec["filename"]
    print(f"[{key}] {spec['filename']} ({spec['license']}, {spec['approx_size']})")
    if dst.exists() and not args.force:
      print(f"  already exists: {dst}")
    else:
      download_file(spec["url"], dst)
    print(f"  saved: {dst} ({dst.stat().st_size:,} bytes)")
    verify_onnx(dst)
  return 0


if __name__ == "__main__":
  sys.exit(main())
