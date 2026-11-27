# Changelog

All notable changes to `plate-blur-builder` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] - 2026-11-27

### Added
- Initialized `plate-blur-builder` repository with `.gitignore`, `LICENSE` (AGPL-3.0), and `THIRD_PARTY_NOTICES.md`.
- Added `weights.lock` pinning `plate_v1m.pt` (`dsdtx/video_license_plates_blur` `model-v2.0`) and `yolo11s.pt` (`ultralytics/assets` `v8.3.0`) with SHA256 digests.
- Added `download_weights.py` for atomic weight download and SHA256 verification.
- Added `export_and_verify.py` to export fixed-shape simplified ONNX models (`yolo11s.onnx` at `640x640`, `plate_v1m.onnx` at `960x960`) and verify PyTorch vs ONNX parity (`IoU > 0.95`, `conf_diff < 0.02`).
- Added GitHub Actions workflows (`export.yml`, `codeql.yml`), `dependabot.yml`, and `SECURITY.md` with pinned action commit SHAs.
