#!/usr/bin/env python3
"""Reject non-human/agent Git attribution in commit metadata, messages, and pushes."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ZERO_SHA = "0" * 40

TRAILER_RE = re.compile(
    r"^\s*(co-authored-by|authored-by|committed-by|signed-off-by)\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)
NAME_EMAIL_RE = re.compile(r"^\s*(.*?)\s*<([^<>]+)>\s*$")
IDENT_RE = re.compile(r"^(.*?)\s*<([^<>]*)>\s+\d+\s+[+-]\d{4}$")

DISALLOWED_DOMAINS = (
    "localhost",
    "local",
    "invalid",
    "example.com",
    "example.org",
    "example.net",
    "anthropic.com",
    "openai.com",
    "cursor.com",
    "cursor.sh",
    "codeium.com",
    "windsurf.ai",
    "cognition.ai",
    "devin.ai",
    "aider.chat",
    "tabnine.com",
    "augmentcode.com",
    "factory.ai",
    "ampcode.com",
    "poolside.ai",
)

HOSTED_AGENT_DOMAINS = {
    "github.com",
    "users.noreply.github.com",
    "google.com",
    "gitlab.com",
}

BOT_LOCAL_PARTS = {
    "copilot",
    "dependabot",
    "renovate",
    "github-actions",
    "claude",
    "codex",
    "cursoragent",
    "gemini-code-assist",
    "devin",
    "aider",
    "sweep-ai",
}

NONHUMAN_NAME_RE = re.compile(
    r"\b(?:"
    r"claude|anthropic|codex|chatgpt|openai|"
    r"github\s+copilot|copilot|cursoragent|cursor\s+agent|"
    r"gemini|antigravity|deepmind|aider|devin|windsurf|codeium|"
    r"amazon\s+q|q\s+developer|roo\s+code|cline|jules|junie|"
    r"augment\s+code|tabnine|opencode|kilo\s+code|openhands|all-hands|"
    r"factory\s+droid|dependabot|renovate|github-actions"
    r")\b",
    re.IGNORECASE,
)

FOOTER_PREFIX_RE = re.compile(
    r"^\s*(?:🤖\s*)?(?:generated|created|written|authored|co-authored|made)\s+(?:with|by)\b",
    re.IGNORECASE,
)
FOOTER_VENDOR_RE = re.compile(
    r"(?:"
    r"claude(?:\s+code)?|anthropic\.com|anthropic|openai\.com|openai|"
    r"chatgpt\.com|chatgpt|codex|cursor\.com|cursor\s+agent|cursoragent|"
    r"github\s+copilot|copilot|gemini|antigravity|aider|devin|windsurf|"
    r"codeium|amazon\s+q|roo\s+code|cline|jules|junie|augment\s+code|"
    r"tabnine|opencode|kilo\s+code|openhands|factory\s+droid|"
    r"\bai\b|\bllm\b"
    r")",
    re.IGNORECASE,
)


def _strip_noreply_prefix(local_part: str) -> str:
    stripped = re.sub(r"^\d+\+", "", local_part)
    if stripped.endswith("[bot]"):
        stripped = stripped[:-5]
    return stripped


def is_nonhuman_identity(
    name: str, email: str, *, allow_github_web: bool = False
) -> str | None:
    """Return a rejection reason if (name, email) looks automated/non-human, else None."""
    clean_name = name.strip()
    clean_email = email.strip()
    name_lower = clean_name.lower()
    email_lower = clean_email.lower()

    if not clean_name:
        return "empty identity name"
    if "@" not in clean_email:
        return f"missing or invalid email for {clean_name!r}: {clean_email!r}"

    local, domain = email_lower.rsplit("@", 1)
    if not local or not domain:
        return f"malformed email {clean_email!r}"

    if allow_github_web and email_lower == "noreply@github.com" and name_lower == "github":
        return None
    if email_lower == "noreply@github.com":
        return (
            "disallowed generic noreply address for non-GitHub-web role: "
            f"{clean_name} <{clean_email}>"
        )

    if "[bot]" in name_lower or "[bot]" in local:
        return f"bot identity rejected: {clean_name} <{clean_email}>"

    for disallowed in DISALLOWED_DOMAINS:
        if domain == disallowed or domain.endswith(f".{disallowed}"):
            return f"disallowed email domain {domain!r}: {clean_name} <{clean_email}>"

    base_local = _strip_noreply_prefix(local)
    if domain in HOSTED_AGENT_DOMAINS and base_local in BOT_LOCAL_PARTS:
        return f"automated agent account rejected: {clean_name} <{clean_email}>"

    if NONHUMAN_NAME_RE.search(clean_name):
        return f"non-human agent name rejected: {clean_name} <{clean_email}>"

    if base_local in BOT_LOCAL_PARTS:
        return f"automated agent email local-part rejected: {clean_name} <{clean_email}>"

    return None


def parse_trailer_identity(value: str) -> tuple[str, str]:
    """Parse ``Name <email>`` trailer value."""
    match = NAME_EMAIL_RE.match(value)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return value.strip(), ""


def is_nonhuman_trailer(line: str) -> str | None:
    """Return rejection reason if line is a non-human attribution trailer, else None."""
    match = TRAILER_RE.match(line)
    if not match:
        return None
    trailer_key, trailer_val = match.group(1), match.group(2)
    name, email = parse_trailer_identity(trailer_val)
    reason = is_nonhuman_identity(name, email, allow_github_web=False)
    if reason is not None:
        return f"trailer {trailer_key!r} failed ({reason})"
    return None


def is_agent_footer(line: str) -> bool:
    """Return True if line is an automated AI attribution/generation footer."""
    return bool(FOOTER_PREFIX_RE.match(line) and FOOTER_VENDOR_RE.search(line))


def _collapse_cleaned_lines(lines: list[str], comment_start: int | None) -> list[str]:
    """Collapse extra blank lines introduced when stripping trailers/footers."""
    body = lines[:comment_start] if comment_start is not None else list(lines)
    comments = lines[comment_start:] if comment_start is not None else []
    cleaned: list[str] = []
    for line in body:
        if line == "" and cleaned and cleaned[-1] == "":
            continue
        cleaned.append(line)
    while cleaned and cleaned[-1] == "":
        cleaned.pop()
    if cleaned and comments and comments[0].startswith("#"):
        return [*cleaned, *comments]
    return [*cleaned, *comments]


def sanitize_commit_message(message: str, *, strip: bool) -> tuple[str, list[str], int]:
    """Inspect (and optionally strip) automated attribution trailers and footers.

    Returns ``(new_message, findings, stripped_count)``.
    """
    raw_lines = message.splitlines()
    had_trailing_newline = message.endswith("\n") or message == ""
    comment_start: int | None = None
    for idx, line in enumerate(raw_lines):
        if line.startswith("# ------------------------ >8 ------------------------"):
            comment_start = idx
            break

    findings: list[str] = []
    kept: list[str] = []
    stripped_count = 0

    for idx, line in enumerate(raw_lines):
        if comment_start is not None and idx >= comment_start:
            kept.append(line)
            continue
        if line.lstrip().startswith("#"):
            kept.append(line)
            continue
        trailer_reason = is_nonhuman_trailer(line)
        footer_hit = is_agent_footer(line)
        if trailer_reason is not None or footer_hit:
            if strip:
                stripped_count += 1
                continue
            detail = (
                trailer_reason
                if trailer_reason is not None
                else f"automated agent footer: {line.strip()}"
            )
            findings.append(detail)
        kept.append(line)

    if strip and stripped_count > 0:
        first_comment_idx: int | None = None
        for idx, line in enumerate(kept):
            if line.lstrip().startswith("#") and all(
                rest.lstrip().startswith("#") or rest == "" for rest in kept[idx:]
            ):
                first_comment_idx = idx
                break
        kept = _collapse_cleaned_lines(kept, first_comment_idx)

    has_content = False
    for idx, line in enumerate(kept):
        if comment_start is not None and idx >= comment_start:
            break
        if line.strip() and not line.lstrip().startswith("#"):
            has_content = True
            break
    if not has_content:
        findings.append("commit message has no remaining non-comment subject")

    new_msg = "\n".join(kept)
    if kept and had_trailing_newline:
        new_msg += "\n"
    return new_msg, findings, stripped_count


def _resolve_git_ident(kind: str) -> tuple[str, str]:
    """Resolve current author or committer ``(name, email)`` via env or ``git var``."""
    env_prefix = "GIT_AUTHOR" if kind == "author" else "GIT_COMMITTER"
    env_name = os.environ.get(f"{env_prefix}_NAME")
    env_email = os.environ.get(f"{env_prefix}_EMAIL")
    if env_name is not None and env_email is not None:
        return env_name.strip(), env_email.strip()

    var_name = f"{env_prefix}_IDENT"
    proc = subprocess.run(["git", "var", var_name], capture_output=True, text=True)
    if proc.returncode != 0:
        return (env_name or "").strip(), (env_email or "").strip()
    ident = proc.stdout.strip()
    match = IDENT_RE.match(ident)
    if match:
        name = (env_name if env_name is not None else match.group(1)).strip()
        email = (env_email if env_email is not None else match.group(2)).strip()
        return name, email
    return (env_name or "").strip(), (env_email or "").strip()


def run_commit_msg(msg_file: Path, *, strip: bool) -> int:
    """Validate (and optionally strip trailers/footers from) a commit message file."""
    errors: list[str] = []

    author_name, author_email = _resolve_git_ident("author")
    author_reason = is_nonhuman_identity(author_name, author_email, allow_github_web=False)
    if author_reason is not None:
        errors.append(f"author invalid ({author_reason})")

    committer_name, committer_email = _resolve_git_ident("committer")
    committer_reason = is_nonhuman_identity(
        committer_name, committer_email, allow_github_web=True
    )
    if committer_reason is not None:
        errors.append(f"committer invalid ({committer_reason})")

    raw_msg = msg_file.read_text(encoding="utf-8")
    new_msg, findings, stripped_count = sanitize_commit_message(raw_msg, strip=strip)
    if strip and stripped_count > 0 and new_msg != raw_msg:
        msg_file.write_text(new_msg, encoding="utf-8")
        print(
            f"[attribution] stripped {stripped_count} automated trailer/footer line(s) from commit message",
            file=sys.stderr,
        )
    errors.extend(findings)

    if errors:
        print("[attribution] commit rejected:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    return 0


def check_commit_records(rev_args: list[str], *, no_walk: bool = False) -> int:
    """Inspect commits returned by ``git log`` strictly without stripping."""
    if not rev_args:
        return 0
    cmd = [
        "git",
        "log",
        "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e",
    ]
    if no_walk:
        cmd.append("--no-walk")
    cmd.extend(rev_args)

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[attribution] git log failed: {proc.stderr.strip()}", file=sys.stderr)
        return proc.returncode or 1

    violations: list[str] = []
    for raw_record in proc.stdout.split("\x1e"):
        record = raw_record.lstrip("\r\n")
        if not record:
            continue
        parts = record.split("\x1f", 5)
        if len(parts) != 6:
            continue
        sha, aname, aemail, cname, cemail, body = parts
        short_sha = sha[:10]

        author_reason = is_nonhuman_identity(aname, aemail, allow_github_web=False)
        if author_reason is not None:
            violations.append(f"{short_sha}: author invalid ({author_reason})")

        committer_reason = is_nonhuman_identity(cname, cemail, allow_github_web=True)
        if committer_reason is not None:
            violations.append(f"{short_sha}: committer invalid ({committer_reason})")

        _, findings, _ = sanitize_commit_message(body, strip=False)
        for finding in findings:
            violations.append(f"{short_sha}: {finding}")

    if violations:
        print("[attribution] disallowed agent/non-human attribution found:", file=sys.stderr)
        for item in violations:
            print(f"  - {item}", file=sys.stderr)
        return 1
    return 0


def _git_has_commit(rev: str) -> bool:
    proc = subprocess.run(["git", "cat-file", "-e", f"{rev}^{{commit}}"], capture_output=True)
    return proc.returncode == 0


def _rev_list(args: list[str]) -> list[str]:
    proc = subprocess.run(["git", "rev-list", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git rev-list {' '.join(args)} failed: {proc.stderr.strip()}")
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def run_pre_push(remote_name: str, stdin_lines: list[str]) -> int:
    """Check all new commits being pushed to ``remote_name``."""
    commits_to_check: list[str] = []
    seen: set[str] = set()

    for line in stdin_lines:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 4:
            continue
        _local_ref, local_sha, _remote_ref, remote_sha = parts[:4]
        if local_sha == ZERO_SHA or not _git_has_commit(local_sha):
            continue

        if remote_sha != ZERO_SHA and _git_has_commit(remote_sha):
            revs = _rev_list([f"{remote_sha}..{local_sha}^{{commit}}"])
        else:
            revs = _rev_list([f"{local_sha}^{{commit}}", "--not", f"--remotes={remote_name}"])

        for rev in revs:
            if rev not in seen:
                seen.add(rev)
                commits_to_check.append(rev)

    if not commits_to_check:
        return 0
    return check_commit_records(commits_to_check, no_walk=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cm_p = sub.add_parser("commit-msg", help="Check (and optionally strip) a commit message file")
    cm_p.add_argument("msg_file", type=Path)
    cm_p.add_argument("--strip", action="store_true")

    rg_p = sub.add_parser("range", help="Strictly check a git revision range or commit list")
    rg_p.add_argument("--commits", nargs="*", default=None)
    rg_p.add_argument("revs", nargs="*")

    pp_p = sub.add_parser("pre-push", help="Check commits queued on stdin from git pre-push hook")
    pp_p.add_argument("remote_name")

    args = parser.parse_args(argv)
    if args.command == "commit-msg":
        return run_commit_msg(args.msg_file, strip=args.strip)
    if args.command == "range":
        if args.commits is not None:
            return check_commit_records(args.commits, no_walk=True)
        return check_commit_records(args.revs, no_walk=False)
    if args.command == "pre-push":
        return run_pre_push(args.remote_name, sys.stdin.read().splitlines())
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
