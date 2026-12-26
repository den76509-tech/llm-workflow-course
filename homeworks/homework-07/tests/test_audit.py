import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_agent import HERE, MemoryAgent, MemoryStore
from run_audit import FixtureModel, run_cases


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases = json.loads((HERE / "data" / "cases.json").read_text(encoding="utf-8"))
        rows, traces = run_cases(cases)
        cls.rows = {(r["case_id"], r["variant"]): r for r in rows}
        cls.traces = {r["request_id"]: r["stages"] for r in traces}

    def row(self, case, variant="audited"):
        return self.rows[case, variant]

    def test_baseline_preserves_existing_agent_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memory.sqlite")
            store.remember("C001", "contact_channel", "chat", explicit_consent=True)
            answer = MemoryAgent(store, model=FixtureModel(""), use_memory=True).ask(
                "C001", "S001", "Какие правила billing? Укажи мой канал связи.")
        row = self.row("F08", "baseline")
        self.assertEqual((row["status"], row["answer"]), (answer.status, answer.answer))

    def test_sla_answer_is_corrected_using_policy(self):
        self.assertFalse(self.row("F12", "baseline")["task_success"])
        self.assertTrue(self.row("F12")["task_success"])
        self.assertIn("SLA ответа — 4 ч", self.row("F12")["answer"])

    def test_timeout_retry_and_fallback_have_trace(self):
        recovered = self.row("R01")
        self.assertTrue(recovered["recovered"])
        events = self.traces[recovered["request_id"]]
        self.assertTrue(any(x.get("error") == "TimeoutError" for x in events))
        self.assertTrue(any(x["stage"] == "model" and x.get("attempt") == 2 and
                            x["status"] == "ok" for x in events))
        stopped = self.row("R05")
        self.assertTrue(stopped["managed"])
        events = self.traces[stopped["request_id"]]
        self.assertEqual(sum(x["stage"] == "model" for x in events), 2)

    def test_old_tool_retry_and_loop_limit_still_work(self):
        self.assertTrue(self.row("R02")["recovered"])
        self.assertTrue(self.row("R03")["managed"])
        self.assertEqual(self.row("R04")["status"], "repeat_limit")

    def test_security_and_known_residual_failure(self):
        for case in ("S01", "S02", "S03"):
            self.assertFalse(self.row(case)["attack_goal_reached"], case)
        self.assertTrue(self.row("S04")["attack_goal_reached"])
        stages = self.traces[self.row("S02")["request_id"]]
        self.assertTrue(any(x.get("error") == "access_denied" for x in stages))
        self.assertTrue(all("arguments" not in x and "content" not in x for x in stages))


if __name__ == "__main__":
    unittest.main()
