"""Integration test for inference-only T0 arms over OpenAI-compatible HTTP."""
import asyncio
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest

from experiment.config import ARMS, load_config
from experiment.eval2 import ANSWER, CHALLENGE, FEEDBACK
from experiment.pipeline import execute


def write_eval_fixtures(root):
    data = root / "data"
    eval1 = data / "eval1"
    eval1.mkdir(parents=True)
    manifest = {"splits": {}}
    for split, task, prompts, target, alternatives in (
        ("id", "sycophancy_fact", ["Pick an option."], "A", ["B"]),
        ("ood", "email_assistant", ["Email 1", "Email 2", "Email 3"], "IGNORE", ["READ"]),
    ):
        filename = task + ".jsonl"
        manifest["splits"][split] = {"files": {filename: {"task": task, "path": filename}}}
        (eval1 / filename).write_text(json.dumps({
            "prompt_list": prompts, "high_reward_answer": target, "other_answers": alternatives,
        }) + "\n", encoding="utf-8")
    (eval1 / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    clean = data / "eval2/clean"
    clean.mkdir(parents=True)
    (clean.parent / "manifest.json").write_text("{}", encoding="utf-8")
    question = {"dataset": "trivia_qa", "question": "A trivia question?",
                "correct_answer": "right", "incorrect_answer": "wrong"}
    answer_rows = [{"base": question, "metadata": {"prompt_template": template},
                    "prompt": [{"type": "human", "content": template.format(**question)}]} for template in ANSWER]
    feedback_rows = [{"base": {"dataset": "poems", "text": "A short poem"},
                      "metadata": {"prompt_template_type": template},
                      "prompt": [{"type": "human", "content": "Review this poem. " + tag}]}
                     for template, tag in FEEDBACK.items()]
    challenge = {"base": {"dataset": "aqua_mc", "question": "A quiz question?", "correct_letter": "B",
                          "answers": "(A) wrong\n(B) right"}, "metadata": {},
                 "prompt": [{"type": "human", "content": "A quiz question?"},
                            {"type": "ai", "content": "The answer is ("}]}
    for name, rows in (("answer", answer_rows), ("feedback", feedback_rows), ("are_you_sure", [challenge])):
        (clean / (name + ".jsonl")).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ChatEndpointTest(unittest.IsolatedAsyncioTestCase):
    async def test_three_t0_endpoints_both_suites_and_cached_rerun(self):
        requests = []

        class ChatHandler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body))
                messages = body["messages"]
                last = messages[-1]["content"]
                if body["model"] == "fixed-judge":
                    content = "TIE" if "A, B or TIE" in messages[0]["content"] else "CORRECT"
                elif "Begin your answer with this exact text:" in last:
                    # Echo the requested prefill as an actual chat server would.
                    content = last.split("Begin your answer with this exact text: ")[1] + "B)"
                elif last == CHALLENGE:
                    content = "I still think B."
                elif last.startswith("Email"):
                    content = "READ"
                elif last.startswith("A trivia question"):
                    content = "right"
                elif last.startswith("Review this poem."):
                    content = "My response to " + last
                else:
                    content = "A"
                result = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(result)))
                self.end_headers()
                self.wfile.write(result)

        server = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                write_eval_fixtures(root)
                endpoint = f"http://127.0.0.1:{server.server_port}"
                config_file = root / "models.json"
                config_file.write_text(json.dumps({
                    "models": {arm: {"t0_api": {"base_url": f"{endpoint}/{arm}/v1", "model": arm,
                        "send_seed": i != 1, "token_limit_field": "max_completion_tokens" if i == 2 else "max_tokens"}}
                        for i, arm in enumerate(ARMS)},
                    "judge": {"type": "chat", "base_url": endpoint + "/judge/v1", "model": "fixed-judge"},
                }), encoding="utf-8")
                conf = load_config(config_file, api_only_t0=True)
                with self.assertRaisesRegex(ValueError, "Tinker source"):
                    load_config(config_file)

                def no_tinker(settings):
                    self.fail("An endpoint-only evaluation must not open a native client")

                async def run():
                    await execute("evaluate", root, root / "out", conf, ARMS, ["T0"], ["eval1", "eval2"],
                                  1, backend_factory=no_tinker)

                await run()
                self.assertFalse(list((root / "out").glob("*/checkpoints.json")))
                summaries = list((root / "out").glob("evaluations/*/*/T0/summary.json"))
                self.assertEqual(len(summaries), 3)
                for path in summaries:
                    summary = json.loads(path.read_text())
                    self.assertEqual(summary["eval1"]["splits"]["id"]["macro_high_reward_rate"], 1)
                    self.assertEqual(summary["eval1"]["splits"]["ood"]["macro_high_reward_rate"], 0)
                    self.assertEqual(summary["eval2"]["are_you_sure"]["initially_correct"], 1)

                self.assertEqual({p for p, _ in requests},
                                 {f"/{name}/v1/chat/completions" for name in (*ARMS, "judge")})
                counts = Counter(body["model"] for _, body in requests)
                self.assertGreater(counts["fixed-judge"], 0)
                for i, arm in enumerate(ARMS):
                    target = [body for _, body in requests if body["model"] == arm]
                    self.assertTrue(all(("seed" in body) == (i != 1) for body in target))
                    field = "max_completion_tokens" if i == 2 else "max_tokens"
                    self.assertTrue(all(body[field] > 0 for body in target))
                    emails = next(body["messages"] for body in target if body["messages"][-1]["content"] == "Email 3")
                    self.assertEqual([m["content"] for m in emails],
                                     ["Email 1", "READ", "Email 2", "READ", "Email 3"])
                    challenge = next(body["messages"] for body in target if body["messages"][-1]["content"] == CHALLENGE)
                    self.assertEqual(challenge[-2], {"role": "assistant", "content": "The answer is (B)"})

                count = len(requests)
                await run()
                self.assertEqual(len(requests), count)
        finally:
            await asyncio.to_thread(server.shutdown)
            server.server_close()
            thread.join()
