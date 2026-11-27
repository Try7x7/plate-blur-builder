# plate-blur-builder

Model weight downloader, fixed-shape ONNX exporter, and PyTorch-vs-ONNX parity verifier for the VideoBlur (`plate-blur-prod`) pipeline.

> This repository is intentionally separated from `plate-blur-prod` so heavy training/export dependencies (`torch`, `ultralytics`, `onnx`, `onnxslim`) never enter the production environment.

## Repository Structure

```text
plate-blur-builder/
├── .github/
│   ├── workflows/
│   │   ├── export.yml          # Automated ONNX export, parity check & Release publish
│   │   └── codeql.yml          # Python & GitHub Actions security analysis
│   ├── SECURITY.md
│   └── dependabot.yml
├── weights.lock                # Pinned upstream weight URLs and SHA256 digests
├── download_weights.py         # Cross-platform pure-Python weight downloader & SHA256 verifier
├── export_and_verify.py        # Fixed-shape ONNX export + PyTorch vs ONNX parity check
├── LICENSE                     # AGPL-3.0
├── THIRD_PARTY_NOTICES.md      # Upstream model & library notices
└── CHANGELOG.md
```

## Quickstart (Local)

Requires Python 3.11 and [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv .venv --python 3.11
uv pip install --python .venv ultralytics onnx onnxslim onnxruntime opencv-python-headless numpy

# 1. Download and verify pinned .pt weights
.venv/Scripts/python download_weights.py        # Windows
# .venv/bin/python download_weights.py          # Linux/macOS

# 2. Export fixed-shape ONNX models to ../plate-blur-prod/models/ and verify parity
.venv/Scripts/python export_and_verify.py
```

Exported models:
- `yolo11s.onnx` — fixed input `[1, 3, 640, 640]`, output `[1, 84, 8400]`
- `plate_v1m.onnx` — fixed input `[1, 3, 960, 960]`, output `[1, 5, 18900]`

Parity requirements:
- `IoU > 0.95` and `|conf_pt - conf_onnx| < 0.02` across all detections.

## Cloud Export (GitHub Actions)

Updating `weights.lock` on `main` or manually triggering **Export and Release ONNX Models** (`export.yml`) runs the full download, export, and parity verification on GitHub Actions and publishes `yolo11s.onnx`, `plate_v1m.onnx`, `SHA256SUMS`, and `verify_report.json` as Release assets.

## License

See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
