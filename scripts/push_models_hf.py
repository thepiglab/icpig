#!/usr/bin/env python3
"""Publish trained ICPig model checkpoints or distilled ONNX exports to Hugging Face Hub.

Portable CLI designed for both local workstations and HPC/SLURM nodes:
  - Sanitizes absolute local paths from uploaded metrics JSON before publishing.
  - Auto-generates a structured Hugging Face Model Card (`README.md`) from `metrics_*.json`.
  - Defaults to private repositories (`--private`, pass `--public` to override).
  - Isolates temporary hub caches under `$ICPIG_TMPDIR` or the system temp directory.

Examples:
  # Upload a single trained run directory
  python scripts/push_models_hf.py \\
      --run-dir ./runs/my_run \\
      --repo-id <your-org>/icpig-my-model \\
      --title "ICPig Chronos-3-Large (48h -> 60m)" \\
      --architecture "Chronos-3-Large + Hybrid DoRA"

  # Upload a batch from a JSON manifest file (list of dicts with run_dir, repo_id, title, ...)
  python scripts/push_models_hf.py --manifest ./publish_manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi


def _configure_cache() -> None:
    tmp_root = Path(os.environ.get("ICPIG_TMPDIR", tempfile.gettempdir())) / "icpig_hf_upload"
    tmp_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_XET_CACHE", str(tmp_root / "xet_cache"))
    os.environ.setdefault("TMPDIR", str(tmp_root))


def _sanitize_metrics(obj: Any) -> Any:
    """Strip absolute filesystem paths from metrics payloads before uploading."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str) and ("/" in v) and any(
                v.endswith(ext) for ext in (".pt", ".pth", ".ckpt", ".onnx", ".json", ".npz")
            ):
                cleaned[k] = Path(v).name
            elif k in ("teacher_ckpt", "store_dir", "out_dir", "ft_extra_store") and isinstance(v, str):
                cleaned[k] = Path(v).name if v else ""
            else:
                cleaned[k] = _sanitize_metrics(v)
        return cleaned
    if isinstance(obj, list):
        return [_sanitize_metrics(x) for x in obj]
    return obj


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def _fmt_pct(v: Any) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v) * 100.0:+.2f}%"
    except (TypeError, ValueError):
        return str(v)


def build_model_card(
    *,
    repo_id: str,
    title: str,
    architecture: str,
    license_name: str,
    metrics: dict[str, Any] | None,
    notes: str = "",
) -> str:
    lines = [
        "---",
        f"license: {license_name}",
        "library_name: pytorch",
        "tags:",
        "  - time-series",
        "  - medical",
        "  - icu",
        "  - intracranial-pressure",
        "  - forecasting",
        "  - icpig",
        "---",
        "",
        f"# {title}",
        "",
        f"- **Repository:** `{repo_id}`",
        f"- **Architecture:** {architecture}",
        "- **Codebase:** [thepiglab/icpig](https://github.com/thepiglab/icpig)",
        "- **Task:** Multivariate probabilistic intracranial pressure (ICP) forecasting and intracranial hypertension (`ICP >= 20 mmHg`) onset risk prediction.",
        "",
    ]
    if notes:
        lines += [notes.strip(), ""]

    if metrics:
        splits = [
            ("val", "MIMIC-III Val"),
            ("test", "MIMIC-III Test"),
            ("test_barcelona", "Barcelona SICU (EU)"),
            ("ext_mimic4", "MIMIC-IV (Zero-Shot)"),
            ("ext_charis", "CHARIS Severe TBI (Zero-Shot)"),
        ]
        present = [(k, label) for k, label in splits if isinstance(metrics.get(k), dict)]
        if present:
            lines += [
                "## Evaluation Summary",
                "",
                "| Split | CRPS ↓ | MAE (mmHg) ↓ | Skill vs. Persistence ↑ | Cov90 | IH ≥ 20 AUROC (30m) ↑ | Onset IH ≥ 20 AUROC ↑ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for sp, label in present:
                m = metrics[sp]
                cov = m.get("cov90_all")
                cov_s = f"{float(cov) * 100.0:.1f}%" if cov is not None else "—"
                lines.append(
                    f"| {label} | {_fmt(m.get('crps_all'))} | {_fmt(m.get('mae_all'))} | "
                    f"{_fmt_pct(m.get('skill_all'))} | {cov_s} | "
                    f"{_fmt(m.get('auroc_ih20_30m'))} | {_fmt(m.get('onset_auroc_ih20_30m'))} |"
                )
            lines.append("")

        if isinstance(metrics.get("onnx"), dict):
            ox = metrics["onnx"]
            lines += [
                "## ONNX Export Metadata",
                "",
                f"- **INT8 Artifact:** `{Path(str(ox.get('int8_onnx', ''))).name}`",
                f"- **INT8 Size:** `{_fmt(ox.get('int8_mb'), 2)} MB`",
                f"- **Single-Thread CPU Latency:** `{_fmt(ox.get('int8_cpu_b1_ms'), 2)} ms`",
                "",
            ]

    lines += [
        "## Intended Use & Disclaimer",
        "",
        "Research artifact only — not a cleared medical device and not intended for clinical decision-making.",
        "",
    ]
    return "\n".join(lines)


def publish_run(
    api: HfApi,
    *,
    run_dir: Path,
    repo_id: str,
    title: str,
    architecture: str,
    license_name: str,
    private: bool,
    notes: str = "",
    dry_run: bool = False,
) -> None:
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    metrics_files = sorted(run_dir.glob("metrics_*.json"))
    metrics_data: dict[str, Any] | None = None
    if metrics_files:
        metrics_data = _sanitize_metrics(json.loads(metrics_files[0].read_text(encoding="utf-8")))

    weights = sorted(
        list(run_dir.glob("*.pt"))
        + list(run_dir.glob("*.safetensors"))
        + list(run_dir.glob("*.onnx"))
    )
    if not weights and not metrics_files:
        raise RuntimeError(f"No model weights or metrics JSON found in {run_dir}")

    card = build_model_card(
        repo_id=repo_id,
        title=title or run_dir.name,
        architecture=architecture,
        license_name=license_name,
        metrics=metrics_data,
        notes=notes,
    )

    if dry_run:
        print(f"[DRY-RUN] Would upload {len(weights)} weight file(s) from {run_dir} -> {repo_id} (private={private})")
        return

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="icpig_hf_stage_") as stage_s:
        stage = Path(stage_s)
        (stage / "README.md").write_text(card, encoding="utf-8")
        if metrics_data is not None and metrics_files:
            (stage / metrics_files[0].name).write_text(
                json.dumps(metrics_data, indent=2) + "\n", encoding="utf-8"
            )
        for wf in weights:
            shutil.copy2(wf, stage / wf.name)

        for f in sorted(stage.iterdir()):
            api.upload_file(
                path_or_fileobj=str(f),
                path_in_repo=f.name,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {f.name}",
            )
    print(f"[OK] Published {run_dir.name} -> https://huggingface.co/{repo_id} (private={private})")


def main() -> None:
    _configure_cache()
    ap = argparse.ArgumentParser(description="Publish ICPig checkpoints/ONNX models to Hugging Face Hub.")
    ap.add_argument("--run-dir", type=Path, help="Single run directory containing checkpoints and metrics_*.json")
    ap.add_argument("--repo-id", type=str, help="Target Hugging Face repo ID (e.g. org/icpig-model)")
    ap.add_argument("--title", type=str, default="", help="Human-readable model card title")
    ap.add_argument("--architecture", type=str, default="ICPig Forecaster", help="Model architecture description")
    ap.add_argument("--license", dest="license_name", type=str, default="apache-2.0")
    ap.add_argument("--notes", type=str, default="")
    ap.add_argument("--manifest", type=Path, help="Optional JSON manifest listing multiple runs to publish")
    ap.add_argument("--public", action="store_true", help="Create public repos instead of private (default: private)")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs without uploading")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        tok_file = Path.home() / ".cache" / "huggingface" / "token"
        if tok_file.exists():
            token = tok_file.read_text(encoding="utf-8").strip()
    api = HfApi(token=token)
    private = not args.public

    if args.manifest:
        entries = json.loads(args.manifest.read_text(encoding="utf-8"))
        for entry in entries:
            publish_run(
                api,
                run_dir=Path(entry["run_dir"]),
                repo_id=entry["repo_id"],
                title=entry.get("title", ""),
                architecture=entry.get("architecture", args.architecture),
                license_name=entry.get("license", args.license_name),
                private=bool(entry.get("private", private)),
                notes=entry.get("notes", ""),
                dry_run=args.dry_run,
            )
    else:
        if not args.run_dir or not args.repo_id:
            ap.error("Provide either --manifest OR both --run-dir and --repo-id.")
        publish_run(
            api,
            run_dir=args.run_dir,
            repo_id=args.repo_id,
            title=args.title,
            architecture=args.architecture,
            license_name=args.license_name,
            private=private,
            notes=args.notes,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
