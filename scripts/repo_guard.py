#!/usr/bin/env python3
"""Refuse secrets and personal details in this PUBLIC repository (standard library only).

    python scripts/repo_guard.py scan-all       # every tracked file
    python scripts/repo_guard.py pre-commit     # staged files
    python scripts/repo_guard.py scan-history   # every blob in every commit

Built-in rules: private keys, GitHub / Hugging Face / OpenAI-style tokens, AWS keys,
Windows and Unix home-directory paths, private LAN (192.168.x, 10.x) and tailnet
(100.64-127.x) addresses, and `*.ts.net` names. Personal terms (your hostnames, usernames,
emails) go in `.repo_guard_denylist`, one per line; that file is gitignored, so the terms
themselves never reach the repo. Placeholders such as `127.0.0.1`, `10.0.0.1` and
`example.lan` are allowed.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENYLIST = ROOT / ".repo_guard_denylist"
ALLOWED_ADDRESSES = {"10.0.0.1", "10.0.0.2"}
FORBIDDEN_FILES = re.compile(r"(^|/)(tensor\.toml|\.env|.*\.pem|.*\.key|id_rsa.*|id_ed25519.*)$")

RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|gho_[A-Za-z0-9]{30,})\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{28,}\b")),
    ("api_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{28,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\+Users\\+[A-Za-z0-9._-]+", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"/(?:Users|home)/[a-z0-9._-]+/", re.IGNORECASE)),
    ("private_address", re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
                                   r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b")),
    ("tailnet_name", re.compile(r"\b[a-z0-9-]+\.[a-z0-9-]+\.ts\.net\b", re.IGNORECASE)),
)


def denylist() -> list[str]:
    if not DENYLIST.is_file():
        return []
    return [t.strip() for t in DENYLIST.read_text(encoding="utf-8").splitlines() if t.strip() and not t.startswith("#")]


def scan_text(name: str, text: str, terms: list[str]) -> list[str]:
    hits = []
    lowered = [(i + 1, t.lower()) for i, t in enumerate(terms)]
    for n, line in enumerate(text.splitlines(), 1):
        for rule, rx in RULES:
            for m in rx.finditer(line):
                if m.group(0) not in ALLOWED_ADDRESSES:
                    hits.append(f"{name}:{n}: {rule}")
        low = line.lower()
        hits += [f"{name}:{n}: denylisted term #{i}" for i, t in lowered if t in low]  # never echo the term
    return hits


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _scan_paths(paths: list[str]) -> list[str]:
    hits, terms = [], denylist()
    for rel in paths:
        if FORBIDDEN_FILES.search(rel):
            hits.append(f"{rel}: forbidden file")
            continue
        p = ROOT / rel
        if p.is_file():
            try:
                hits += scan_text(rel, p.read_text(encoding="utf-8"), terms)
            except UnicodeDecodeError:
                pass
        hits += scan_text(f"(path) {rel}", rel, terms)
    return hits


def scan_history() -> list[str]:
    hits, terms = [], denylist()
    seen: set[str] = set()
    for line in _git("rev-list", "--all", "--objects").splitlines():
        sha, _, path = line.partition(" ")
        if not path or sha in seen:
            continue
        seen.add(sha)
        if _git("cat-file", "-t", sha).strip() != "blob":
            continue
        if FORBIDDEN_FILES.search(path):
            hits.append(f"{path} ({sha[:8]}): forbidden file in history")
            continue
        blob = subprocess.run(["git", "cat-file", "-p", sha], cwd=ROOT, capture_output=True).stdout
        hits += scan_text(f"{path} ({sha[:8]})", blob.decode("utf-8", "replace"), terms)
    return hits


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "scan-all"
    if cmd == "scan-all":
        hits = _scan_paths(_git("ls-files").splitlines())
    elif cmd == "pre-commit":
        hits = _scan_paths(_git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines())
    elif cmd == "scan-history":
        hits = scan_history()
    else:
        print(__doc__)
        return 2
    for h in hits:
        print(h, file=sys.stderr)
    print(f"repo_guard {cmd}: {'FAIL' if hits else 'ok'} ({len(hits)} finding(s))", file=sys.stderr)
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
