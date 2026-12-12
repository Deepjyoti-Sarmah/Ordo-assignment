import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import agents


class AgentRunnerTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        agents.git(self.root, "init", "-q")
        agents.git(self.root, "config", "user.name", "Test")
        agents.git(self.root, "config", "user.email", "test@example.invalid")
        (self.root / "base.txt").write_text("base\n")
        agents.git(self.root, "add", "base.txt")
        agents.git(self.root, "commit", "-qm", "base")
        self.base = agents.git(self.root, "rev-parse", "HEAD")
        self.run_dir = self.root / ".orchestration" / "run-test"
        self.run_dir.mkdir(parents=True)
        self.ticket = agents.Ticket("123-test", "#123", "spec@base", "A marker", [[sys.executable, "-c", "assert open('result.txt').read() == 'ok\\n'"]])

    def commit_candidate(self, cwd, assignment, text="ok\n"):
        self.assertEqual(agents.git(cwd, "rev-parse", "HEAD"), assignment["base"])
        self.assertFalse((cwd / "result.txt").exists())
        (cwd / "result.txt").write_text(text)
        agents.git(cwd, "add", "result.txt")
        agents.git(cwd, "commit", "-qm", "Add result")

    def result(self):
        return json.loads((self.run_dir / self.ticket.id / "receipt.json").read_text())

    def test_three_review_rejections_trigger_fresh_sol_attempt(self):
        workers, reviewers = [], []

        def fake_agent(root, cwd, profile, role, assignment, log):
            if role == "implementation":
                workers.append((cwd, profile))
                self.commit_candidate(cwd, assignment)
            else:
                reviewers.append(cwd)
                self.assertEqual(agents.git(cwd, "branch", "--show-current"), "")
                self.assertEqual(agents.git(cwd, "rev-parse", "HEAD"), assignment["candidate"])
                self.assertEqual(assignment["check_results"][0]["exit"], 0)
                log.write_text("VERDICT: PASS\n" if len(reviewers) == 4 else "VERDICT: FAIL\n")
            return 0

        with patch.object(agents, "agent", fake_agent):
            self.assertTrue(agents.run_ticket(self.root, self.ticket, self.base, self.run_dir))
        self.assertEqual([profile for _, profile in workers], [agents.LUNA] * 3 + [agents.SOL])
        self.assertEqual(len(set(reviewers + [cwd for cwd, _ in workers])), 8)
        self.assertEqual(self.result()["state"], "approved")
        self.assertEqual(agents.git(self.root, "rev-parse", "HEAD"), self.base)

    def test_failing_acceptance_check_cannot_be_overruled_by_review(self):
        def fake_agent(root, cwd, profile, role, assignment, log):
            self.assertEqual(role, "implementation")
            self.commit_candidate(cwd, assignment, "wrong\n")
            return 0

        with patch.object(agents, "agent", fake_agent):
            self.assertFalse(agents.run_ticket(self.root, self.ticket, self.base, self.run_dir))
        receipt = self.result()
        self.assertEqual(receipt["state"], "rejected")
        self.assertEqual(len(receipt["attempts"]), 4)
        self.assertTrue(all(a["checks"][0]["exit"] != 0 for a in receipt["attempts"]))

    def test_inconclusive_review_blocks_without_retrying(self):
        def fake_agent(root, cwd, profile, role, assignment, log):
            if role == "implementation":
                self.commit_candidate(cwd, assignment)
            else:
                log.write_text("Looks fine, somehow.\n")
            return 0

        with patch.object(agents, "agent", fake_agent):
            self.assertFalse(agents.run_ticket(self.root, self.ticket, self.base, self.run_dir))
        self.assertEqual(self.result()["state"], "blocked")
        self.assertEqual(len(self.result()["attempts"]), 1)

    def test_work_log_guard_allows_append_but_rejects_rewrite(self):
        log = self.root / agents.WORK_LOG
        log.parent.mkdir(parents=True)
        log.write_text("existing\n")
        agents.git(self.root, "add", agents.WORK_LOG)
        agents.git(self.root, "commit", "-qm", "Bootstrap log")
        baseline = agents.git(self.root, "rev-parse", "HEAD")
        guard = Path(__file__).resolve().parents[1] / "scripts" / "check_work_log.py"
        for content, status in (("existing\nnew\n", 0), ("rewritten\nnew\n", 1)):
            log.write_text(content)
            agents.git(self.root, "commit", "-qam", "Update log")
            result = subprocess.run([sys.executable, str(guard), baseline], cwd=self.root, capture_output=True)
            self.assertEqual(result.returncode, status, result.stderr)


if __name__ == "__main__":
    unittest.main()
