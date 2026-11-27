from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess

from tali.config import Paths


@dataclass(frozen=True)
class WorktreeStatus:
    ok: bool
    conflicted: bool
    message: str | None = None


def resolve_main_repo_root(start: Path) -> Path | None:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return None


def prune_agent_worktrees(main_repo: Path) -> None:
    """Remove stale git worktree metadata and orphaned worktree directories."""
    if not shutil.which("git"):
        return
    subprocess.run(
        ["git", "-C", str(main_repo), "worktree", "prune"],
        capture_output=True,
        text=True,
    )
    # Clean up any leftover directories that git no longer tracks.
    worktrees_root = main_repo.parent / ".tali_worktrees_unused"
    if worktrees_root.exists():
        shutil.rmtree(worktrees_root, ignore_errors=True)


def ensure_agent_worktree(paths: Paths, main_repo: Path) -> tuple[Path, WorktreeStatus]:
    code_dir = paths.code_dir
    if not shutil.which("git"):
        return code_dir, WorktreeStatus(False, False, "Git is required to manage agent worktrees.")
    if code_dir.exists() and not (code_dir / ".git").exists():
        return (
            code_dir,
            WorktreeStatus(
                False,
                False,
                f"Code dir exists but is not a git worktree: {code_dir}",
            ),
        )
    prune_agent_worktrees(main_repo)
    base_ref = _select_base_ref(main_repo)
    if not code_dir.exists():
        cmd = [
            "git",
            "-C",
            str(main_repo),
            "worktree",
            "add",
            "-B",
            _agent_branch(paths.agent_name),
            str(code_dir),
            base_ref,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            message = (result.stderr or result.stdout or "git worktree add failed").strip()
            # If a stale registration blocks creation, prune and retry once.
            if "already registered" in message.lower() or "already exists" in message.lower():
                prune_agent_worktrees(main_repo)
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode == 0:
                    return code_dir, sync_agent_worktree(code_dir, base_ref)
                message = (result.stderr or result.stdout or "git worktree add failed").strip()
            return code_dir, WorktreeStatus(False, False, message)
    return code_dir, sync_agent_worktree(code_dir, base_ref)


def sync_agent_worktree(code_dir: Path, base_ref: str) -> WorktreeStatus:
    if not shutil.which("git"):
        return WorktreeStatus(False, False, "Git is required to sync agent worktrees.")
    warnings: list[str] = []
    fetch = subprocess.run(
        ["git", "-C", str(code_dir), "fetch"],
        capture_output=True,
        text=True,
    )
    if fetch.returncode != 0:
        warnings.append((fetch.stderr or fetch.stdout or "git fetch failed").strip())
    status = subprocess.run(
        ["git", "-C", str(code_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
    )
    if status.returncode != 0:
        message = (status.stderr or status.stdout or "git status failed").strip()
        return WorktreeStatus(False, False, message)
    stash_applied = False
    if status.stdout.strip():
        stash = subprocess.run(
            [
                "git",
                "-C",
                str(code_dir),
                "stash",
                "push",
                "-u",
                "-m",
                "tali auto-stash before sync",
            ],
            capture_output=True,
            text=True,
        )
        if stash.returncode != 0:
            message = (stash.stderr or stash.stdout or "git stash failed").strip()
            return WorktreeStatus(False, False, message)
        stash_applied = True
    merge = subprocess.run(
        ["git", "-C", str(code_dir), "merge", base_ref],
        capture_output=True,
        text=True,
    )
    if merge.returncode == 0:
        if stash_applied:
            pop = subprocess.run(
                ["git", "-C", str(code_dir), "stash", "pop"],
                capture_output=True,
                text=True,
            )
            if pop.returncode != 0:
                conflicts = subprocess.run(
                    ["git", "-C", str(code_dir), "diff", "--name-only", "--diff-filter=U"],
                    capture_output=True,
                    text=True,
                )
                conflicted = bool(conflicts.stdout.strip())
                message = (pop.stderr or pop.stdout or "git stash pop failed").strip()
                message = (
                    message
                    + "\nLocal changes were stashed before sync; resolve and reapply if needed."
                ).strip()
                return WorktreeStatus(False, conflicted, message)
        if warnings:
            return WorktreeStatus(True, False, "\n".join(warnings).strip())
        return WorktreeStatus(True, False, None)
    conflicts = subprocess.run(
        ["git", "-C", str(code_dir), "diff", "--name-only", "--diff-filter=U"],
        capture_output=True,
        text=True,
    )
    conflicted = bool(conflicts.stdout.strip())
    message = (merge.stderr or merge.stdout or "git merge failed").strip()
    if conflicted:
        message = (
            message
            + "\nMerge conflicts detected in agent worktree. Resolve them and rerun."
        ).strip()
    if stash_applied:
        message = (
            message
            + "\nLocal changes were stashed before sync; run `git stash pop` after resolving."
        ).strip()
    if warnings:
        message = "\n".join([*warnings, message]).strip()
    return WorktreeStatus(False, conflicted, message)


def remove_agent_worktree(paths: Paths, main_repo: Path) -> WorktreeStatus:
    code_dir = paths.code_dir
    if not code_dir.exists():
        return WorktreeStatus(True, False, None)
    if not shutil.which("git"):
        return WorktreeStatus(False, False, "Git is required to remove agent worktrees.")
    result = subprocess.run(
        ["git", "-C", str(main_repo), "worktree", "remove", "--force", str(code_dir)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "git worktree remove failed").strip()
        # If removal failed because the worktree is already gone, prune and treat as success.
        if "not a working tree" in message.lower() or "does not exist" in message.lower():
            prune_agent_worktrees(main_repo)
            if not code_dir.exists():
                return WorktreeStatus(True, False, None)
        return WorktreeStatus(False, False, message)
    prune_agent_worktrees(main_repo)
    return WorktreeStatus(True, False, None)


def _select_base_ref(repo: Path) -> str:
    if _ref_exists(repo, "refs/heads/main"):
        return "main"
    if _ref_exists(repo, "refs/remotes/origin/main"):
        return "origin/main"
    if _ref_exists(repo, "refs/remotes/origin/master"):
        return "origin/master"
    if _ref_exists(repo, "refs/heads/master"):
        return "master"
    return "HEAD"


def _ref_exists(repo: Path, ref: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(repo), "show-ref", "--verify", "--quiet", ref],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def _agent_branch(agent_name: str) -> str:
    return f"agent/{agent_name}"
