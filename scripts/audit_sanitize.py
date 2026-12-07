#!/usr/bin/env python3
"""Pre-commit / pre-push sanitization auditor for public repository hygiene.

Checks git-tracked (or staged) files to prevent accidental commits of:
  1. Hardcoded local or cluster filesystem paths (/Users/, /home/, /blue/, /orange/, /gpfs/, etc.)
  2. Non-anonymized SLURM cluster/account/partition/GPU-SKU directives
  3. Specific GPU hardware model names or GPU fleet counts (outside optional `runtimes/` kernels)
  4. API tokens or credentials (HF, GitHub, OpenAI, AWS, private keys)
  5. Oversized binary files (> 5 MB by default)
  6. Optional local private blocklist patterns in `.sanitize_local_patterns` (gitignored)

Usage:
  python scripts/audit_sanitize.py --staged      # audit git-staged files before commit/push
  python scripts/audit_sanitize.py --all         # audit all git-tracked files (or workspace)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "venv", ".claude", "__pycache__"}
BINARY_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".onnx", ".pt", ".pth", ".bin", ".npz", ".parquet"}

# Files under `runtimes/` may document GPU-specific custom kernel targets and speedups.
RUNTIME_EXEMPT_PREFIXES = ("runtimes/",)

GENERIC_RULES: list[tuple[str, re.Pattern[str], bool]] = [
    # (rule_name, regex, allow_in_runtimes)
    (
        "HARDCODED_PATH",
        re.compile(r"(?:^|[\s\"'=(`])(/(?:Users|home|blue|orange|gpfs|work|projects?|apps|scratch/local)/[A-Za-z0-9_.-]+)"),
        False,
    ),
    (
        "SLURM_CONCRETE_ACCOUNT_OR_PART",
        re.compile(r"^#SBATCH\s+--(?:account|partition|qos)=(?!<|\$)[A-Za-z0-9_.-]+", re.MULTILINE),
        False,
    ),
    (
        "SLURM_CONCRETE_GPU_SKU",
        re.compile(r"--gres=gpu:[A-Za-z][A-Za-z0-9_-]*:\d+"),
        False,
    ),
    (
        "GPU_FLEET_COUNT",
        re.compile(r"(?i)\b(?:[2-9]|[1-9]\d+)\s*(?:x\s*)?(?:b200|gb200|h200|h100|a100|l40s?|v100|rtx\s?\d{4}|gpus?)\b"),
        False,
    ),
    (
        "GPU_SKU_MENTION",
        re.compile(r"(?i)\b(?:b200|gb200|h200|h100|a100|l40s?|a6000|rtx\s?6000|rtx6000|blackwell|hopper|dgx|hgx|superpod)\b"),
        True,
    ),
    (
        "SECRET_TOKEN",
        re.compile(r"\b(?:hf_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"),
        False,
    ),
    (
        "PRIVATE_KEY",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
        False,
    ),
]


def _git_files(root: Path, staged: bool) -> list[Path]:
    cmd = ["git", "-C", str(root), "diff", "--cached", "--name-only", "--diff-filter=ACMR"] if staged else [
        "git", "-C", str(root), "ls-files"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return []
    return [root / line.strip() for line in res.stdout.splitlines() if line.strip()]


def _workspace_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file():
            files.append(p)
    return files


def _load_extra_patterns(root: Path, cli_patterns: list[str]) -> list[tuple[str, re.Pattern[str], bool]]:
    extra: list[tuple[str, re.Pattern[str], bool]] = []
    local_file = root / ".sanitize_local_patterns"
    if local_file.is_file():
        for idx, line in enumerate(local_file.read_text(encoding="utf-8").splitlines(), 1):
            s = line.strip()
            if s and not s.startswith("#"):
                extra.append((f"LOCAL_PATTERN_{idx}", re.compile(s, re.IGNORECASE), False))
    for idx, pat in enumerate(cli_patterns, 1):
        extra.append((f"CLI_PATTERN_{idx}", re.compile(pat, re.IGNORECASE), False))
    return extra


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit repository files for sanitization before pushing.")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--staged", action="store_true", help="Audit only git-staged files")
    ap.add_argument("--all", action="store_true", help="Audit all git-tracked files (or workspace if no .git)")
    ap.add_argument("--max-mb", type=float, default=5.0, help="Flag files larger than this threshold in MB")
    ap.add_argument("--extra-pattern", action="append", default=[], help="Additional regex pattern(s) to forbid")
    args = ap.parse_args()

    root = args.root.resolve()
    if args.staged:
        files = _git_files(root, staged=True)
    elif (root / ".git").exists():
        files = _git_files(root, staged=False)
    else:
        files = _workspace_files(root)

    rules = GENERIC_RULES + _load_extra_patterns(root, args.extra_pattern)
    self_rel = Path("scripts/audit_sanitize.py")
    violations: list[str] = []

    for f in files:
        if not f.is_file():
            continue
        rel = f.relative_to(root)
        rel_str = rel.as_posix()

        size_mb = f.stat().st_size / (1024 * 1024)
        if size_mb > args.max_mb:
            violations.append(f"[SIZE>{args.max_mb:.1f}MB] {rel_str}: {size_mb:.2f} MB")

        if f.suffix.lower() in BINARY_EXTS or rel == self_rel:
            continue

        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            violations.append(f"[READ_ERR] {rel_str}: {exc}")
            continue

        in_runtimes = rel_str.startswith(RUNTIME_EXEMPT_PREFIXES)
        for lineno, line in enumerate(text.splitlines(), 1):
            for tag, pat, allow_in_runtimes in rules:
                if allow_in_runtimes and in_runtimes:
                    continue
                if pat.search(line):
                    violations.append(f"[{tag}] {rel_str}:{lineno}: {line.strip()[:120]}")

    if violations:
        print(f"SANITIZATION AUDIT FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        return 1

    print(f"SANITIZATION AUDIT PASSED ({len(files)} file(s) checked, 0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
