#!/usr/bin/env python3
"""Optional local chat quote extractor for My Friend QA first-run onboarding.

Reads ONLY local plain-text / JSONL chat logs inside a user-approved path,
keeps ONLY user-authored messages (skipping assistant replies & code blocks),
redacts common secrets/credentials/emails/phones/paths BEFORE emitting JSON,
and reports whether enough cross-project taste signal exists.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TEXT_EXTS = {".jsonl", ".md", ".txt"}
MAX_FILES = 15
MAX_QUOTES = 60
MAX_QUOTE_LEN = 240
MIN_QUOTE_LEN = 18

CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
INLINE_CODE_BASE64_RE = re.compile(r"(?:data:image/[^;\s]+;base64,[A-Za-z0-9+/=]+|[A-Za-z0-9+/]{80,}={0,2})")
SECRET_PATTERNS = [
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{15,})\b"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{12,}"), r"\1 [REDACTED_TOKEN]"),
    (re.compile(r"(?i)\b(api[_-]?key|token|password|passwd|secret|bot_token|webhook)\s*[:=]\s*['\"]?[^\s'\"]{6,}['\"]?"), r"\1=[REDACTED]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()]{8,}\d)(?!\w)"), "[REDACTED_PHONE]"),
    (re.compile(r"(?:[A-Za-z]:\\[^\s\"'`<>|]{3,}|/(?:Users|home|var|etc)/[^\s\"'`<>]{3,})"), "[REDACTED_PATH]"),
]


def _sanitize(text: str) -> str:
    text = CODE_BLOCK_RE.sub(" ", text)
    text = INLINE_CODE_BASE64_RE.sub("[BINARY_OR_CODE]", text)
    for pat, repl in SECRET_PATTERNS:
        text = pat.sub(repl, text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_QUOTE_LEN:
        text = text[: MAX_QUOTE_LEN - 3].rstrip() + "..."
    return text


def _extract_user_texts_from_jsonl(path: Path) -> list[str]:
    out: list[str] = []
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return out
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        txt = ""
        # Antigravity transcript.jsonl
        if obj.get("source") in ("USER_EXPLICIT", "USER_INPUT") or obj.get("type") == "USER_INPUT":
            txt = str(obj.get("content") or "")
        # Claude Code / OpenAI / generic JSONL
        elif obj.get("role") == "user" or obj.get("type") == "user":
            content = obj.get("content")
            if isinstance(content, str):
                txt = content
            elif isinstance(content, list):
                txt = " ".join(
                    str(item.get("text") or "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                )
            elif isinstance(obj.get("message"), dict):
                mc = obj["message"].get("content")
                if isinstance(mc, str):
                    txt = mc
        if txt:
            txt = txt.replace("<USER_REQUEST>", " ").replace("</USER_REQUEST>", " ")
            out.append(txt)
    return out


def _extract_from_text(path: Path) -> list[str]:
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    return [p.strip() for p in re.split(r"\n{2,}", raw) if p.strip()][:20]


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract sanitized user quotes from local plain-text/JSONL chat logs.")
    ap.add_argument("--path", required=True, help="File or folder path explicitly chosen by the user")
    args = ap.parse_args()

    target = Path(args.path)
    if not target.exists():
        print(json.dumps({"ok": False, "error": f"Path not found: {target}"}, ensure_ascii=False))
        return 1

    candidates: list[Path] = []
    if target.is_file():
        if target.suffix.lower() in TEXT_EXTS:
            candidates.append(target)
    else:
        for p in target.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
                continue
            low = str(p).lower()
            if "transcript_full.jsonl" in low or "node_modules" in low or ".git" in low:
                continue
            candidates.append(p)
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        candidates = candidates[:MAX_FILES]

    quotes: list[str] = []
    seen: set[str] = set()
    for p in candidates:
        raw_items = _extract_user_texts_from_jsonl(p) if p.suffix.lower() == ".jsonl" else _extract_from_text(p)
        for item in raw_items:
            cleaned = _sanitize(item)
            if len(cleaned) < MIN_QUOTE_LEN or cleaned in seen:
                continue
            seen.add(cleaned)
            quotes.append(cleaned)
            if len(quotes) >= MAX_QUOTES:
                break
        if len(quotes) >= MAX_QUOTES:
            break

    print(json.dumps({
        "ok": True,
        "files_scanned": len(candidates),
        "quotes_count": len(quotes),
        "enough_signal": len(quotes) >= 3,
        "quotes": quotes,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
