#!/usr/bin/env python3
"""Run isolated Pi implementation/review attempts for approved tickets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import mkdtemp


LUNA = ("openai-codex/gpt-6-luna", "low")
SOL = ("openai-codex/gpt-6.2-sol", "medium")
IMPLEMENTERS = (LUNA, LUNA, LUNA, SOL)
WORK_LOG = "docs/agents/WORK_LOG.md"


@dataclass(frozen=True)
class Ticket:
    id: str
    issue: str
    spec: str
    brief: str
    checks: list[list[str]]

    @classmethod
    def load(cls, path):
        ticket = cls(**json.loads(path.read_text()))
        if not isinstance(ticket.id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", ticket.id):
            raise ValueError(f"{path}: invalid ticket id")
        if not all(isinstance(v, str) and v.strip() for v in (ticket.issue, ticket.spec, ticket.brief)):
            raise ValueError(f"{path}: issue, spec, and brief are required")
        if not isinstance(ticket.checks, list) or not ticket.checks or not all(
            isinstance(cmd, list) and cmd and all(isinstance(a, str) and a for a in cmd)
            for cmd in ticket.checks
        ):
            raise ValueError(f"{path}: checks must contain non-empty argv arrays")
        return ticket


def git(cwd, *args):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def clean(cwd):
    return not git(cwd, "status", "--porcelain", "--untracked-files=all")


def pi_args(profile):
    model, thinking = profile
    return ["pi", "--approve", "--model", model, "--thinking", thinking]


def run_logged(args, cwd, log, timeout):
    with log.open("x", encoding="utf-8") as out, log.with_suffix(".stderr").open("x", encoding="utf-8") as err:
        return subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=timeout).returncode


def agent(root, cwd, profile, role, payload, log):
    return run_logged(
        [*pi_args(profile), "--print", "--no-session", "--no-extensions", "--no-mcp",
         "--no-prompt-templates", "--prompt-template", str(root / ".pi" / "prompts" / f"{role}.md"),
         f"/{role} " + json.dumps(payload, ensure_ascii=True)],
        cwd, log, timeout=1800,
    )


def verdict(log):
    lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    if not lines:
        return "blocked"
    return {"VERDICT: PASS": "approved", "VERDICT: FAIL": "rejected"}.get(lines[-1].strip(), "blocked")


def attempt(root, folder, ticket, base, profile, feedback, record):
    worker = folder / "implementation"
    review = folder / "review"
    job_branch = f"agent/{ticket.id}/{folder.parent.parent.name}-{folder.name}"
    git(root, "worktree", "add", "-b", job_branch, str(worker), base)
    record["branch"] = job_branch
    assignment = {
        "issue": ticket.issue, "spec": ticket.spec, "brief": ticket.brief,
        "base": base, "checks": ticket.checks, "worktree": str(worker),
        "previous_failure": feedback,
    }
    output = folder / "implementation.log"
    if agent(root, worker, profile, "implementation", assignment, output) != 0:
        return "blocked", "Pi implementation process failed; inspect its logs"
    candidate = git(worker, "rev-parse", "HEAD")
    record["candidate"] = candidate
    if candidate == base or not clean(worker):
        return "rejected", "No committed candidate or implementation left a dirty worktree"
    if git(worker, "branch", "--show-current") != job_branch or git(worker, "merge-base", base, candidate) != base:
        return "rejected", "Candidate is not on its assigned branch descended from the pinned base"
    if not git(worker, "diff", "--name-only", base, candidate):
        return "rejected", "Candidate has no diff against the pinned base"
    if git(worker, "diff", "--name-only", base, candidate, "--", WORK_LOG):
        return "rejected", "Implementer changed the orchestrator-owned work log"

    git(root, "worktree", "add", "--detach", str(review), candidate)
    for index, command in enumerate(ticket.checks, start=1):
        log = folder / f"check-{index}.log"
        status = run_logged(command, review, log, timeout=600)
        record["checks"].append({"argv": command, "exit": status, "log": log.name})
        if git(review, "rev-parse", "HEAD") != candidate or git(review, "status", "--porcelain", "--untracked-files=no"):
            return "blocked", "Acceptance command mutated the candidate checkout"
        if status:
            return "rejected", f"Acceptance command {command!r} exited {status} (see {log})"

    assignment = dict(assignment, candidate=candidate, worktree=str(review), check_results=record["checks"])
    output = folder / "review.log"
    if agent(root, review, SOL, "review", assignment, output) != 0:
        return "blocked", "Pi review process failed; inspect its logs"
    if git(review, "rev-parse", "HEAD") != candidate or git(review, "status", "--porcelain", "--untracked-files=no"):
        return "blocked", "Reviewer mutated the candidate checkout"
    result = verdict(output)
    return result, f"Independent review: {result} (see {output})"


def run_ticket(root, ticket, base, run_dir):
    ticket_dir = run_dir / ticket.id
    ticket_dir.mkdir()
    receipt = {"ticket": ticket.id, "issue": ticket.issue, "spec": ticket.spec, "base": base, "attempts": []}
    feedback = None
    for number, profile in enumerate(IMPLEMENTERS, start=1):
        folder = ticket_dir / f"a{number}"
        folder.mkdir()
        record = {"number": number, "model": profile[0], "thinking": profile[1], "checks": []}
        receipt["attempts"].append(record)
        print(f"{ticket.id}: attempt {number} ({'/'.join(profile)})", flush=True)
        try:
            state, feedback = attempt(root, folder, ticket, base, profile, feedback, record)
        except (OSError, subprocess.SubprocessError) as exc:
            state, feedback = "blocked", str(exc)
        record.update(state=state, reason=feedback)
        receipt["state"] = state
        (folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        if state != "rejected":
            break
    path = ticket_dir / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{ticket.id}: {receipt['state']} — {path}", flush=True)
    return receipt["state"] == "approved"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("orchestrate", help="open a Sol/medium orchestrator session")
    run = commands.add_parser("run", help="verify approved, unblocked ticket manifests in parallel")
    run.add_argument("--base", required=True, help="integration ref or pinned SHA")
    run.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    run.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    root = Path(git(Path(__file__).resolve().parent, "rev-parse", "--show-toplevel"))
    if args.command == "orchestrate":
        os.chdir(root)
        os.execvp("pi", pi_args(SOL))
    try:
        base = git(root, "rev-parse", "--verify", "--end-of-options", f"{args.base}^{{commit}}")
        tickets = [Ticket.load(path) for path in args.manifests]
        if len({ticket.id for ticket in tickets}) != len(tickets):
            raise ValueError("duplicate ticket IDs in a batch")
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    parent = root / ".orchestration" / "runs"
    parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=parent))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda ticket: run_ticket(root, ticket, base, run_dir), tickets))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
