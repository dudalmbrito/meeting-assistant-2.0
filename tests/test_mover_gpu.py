"""Card detection, model placement and overview clean-up. No model is loaded."""

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import mover_gpu
import mover_minutes
import mover_mvp
from mover_gpu import Card, NotEnoughMemory, placement
from mover_minutes import LocalServer, OffloadVerificationError, minutes_server
from mover_release_runtime import overview_from_ledger
from stage11_test_support import isolated_web

FAKE_SERVER = '''#!{python}
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
if "--list-devices" in sys.argv:
    print("Available devices:")
    print("  Vulkan0: Intel(R) UHD Graphics (16000 MiB, 16000 MiB free)")
    print("  Vulkan1: NVIDIA Test 6GB (6144 MiB, 5000 MiB free)")
    sys.exit()
value = lambda name: sys.argv[sys.argv.index(name) + 1]
assert value("--device") == "Vulkan1", value("--device")
layers = min(int(value("-ngl")), 33) - {missing}
print(f"load_tensors: offloaded {{layers}}/33 layers to GPU", flush=True)
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "15")
        self.end_headers(); self.wfile.write(b'{{"status":"ok"}}')
HTTPServer(("127.0.0.1", int(value("--port"))), Handler).serve_forever()
'''


def card(free, name="NVIDIA Test 6GB", uuid="GPU-a", total=6144):
    return Card(uuid, name, total, free)


class PlacementTests(unittest.TestCase):
    def test_only_measured_placements_are_used_with_a_margin(self):
        for free, layers in (
            (12000, None), (6055, None), (6054, 22), (4564, 22), (4563, 11), (3075, 11),
        ):
            with self.subTest(free=free):
                self.assertEqual(placement("qwen35-9b", card(free))[0], layers)
        with self.assertRaisesRegex(NotEnoughMemory, "3074 MiB livres"):
            placement("qwen35-9b", card(3074))

    def test_rehearsal_limit_can_only_lower_the_free_memory(self):
        with patch.dict(os.environ, {"MOVER_GPU_FREE_MIB": "5000"}):
            self.assertEqual(placement("qwen35-9b", card(9000))[0], 22)
            self.assertEqual(placement("qwen35-9b", card(3500))[0], 11)

    def test_cards_are_read_from_the_driver(self):
        text = "GPU-a, NVIDIA T500, 4096, 3500\nGPU-b, NVIDIA RTX 4060, 8188, 7000\n"
        with patch("mover_gpu.subprocess.check_output", return_value=text):
            self.assertEqual(mover_gpu.select().uuid, "GPU-b")
            self.assertEqual(mover_gpu.select("GPU-a").uuid, "GPU-a")
            self.assertEqual(mover_gpu.select("GPU-other-pc").uuid, "GPU-b")

    def test_computer_without_nvidia_gets_a_plain_reason(self):
        with patch("mover_gpu.subprocess.check_output", side_effect=FileNotFoundError):
            self.assertEqual(mover_gpu.describe("qwen35-9b"), (False, mover_gpu.NO_CARD))

    def test_interface_reports_the_card_and_keeps_it_while_busy(self):
        web = isolated_web(self)
        ready = patch.object(web, "product_runtime_status", return_value=(True, "ok"))
        model = patch(
            "mover_release_minutes.deployment", return_value=("qwen35-9b", "9B", {})
        )
        with ready, model, patch("mover_gpu.cards", return_value=[card(5000)]):
            self.assertIn("modo leve, 22 camadas", web.info()["llama_cpp"]["msg"])
            web.runner.busy = True
            with patch("mover_gpu.cards", return_value=[card(100)]):
                self.assertTrue(web.info()["llama_cpp"]["ok"])
            web.runner.busy = False
            with patch("mover_gpu.cards", return_value=[]):
                self.assertFalse(web.info()["llama_cpp"]["ok"])

    def test_resource_problem_reaches_the_person_and_other_errors_do_not(self):
        web = isolated_web(self)
        for error, shown in (
            (NotEnoughMemory("Feche outros programas."), "Feche outros programas."),
            (RuntimeError("caminho interno"), "RuntimeError"),
        ):
            def job(error=error):
                raise error

            published = []
            with patch.object(web.bus, "publish", published.append):
                web.runner.start("txt", "fixture", job)
                web.runner.worker_thread.join(timeout=5)
            phase = [event for event in published if event.get("phase") == "error"][-1]
            self.assertEqual(phase["extra"]["error"], shown)


@unittest.skipIf(os.name == "nt", "The fake runtime is a POSIX script.")
class SplitServerTests(unittest.TestCase):
    def serve(self, free, missing=0):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        executable = folder / "llama-server.exe"
        executable.write_text(FAKE_SERVER.format(python=sys.executable, missing=missing))
        executable.chmod(0o755)
        self.work = folder / "work"
        self.work.mkdir()
        record = {
            "runtime": {"root": str(folder)}, "root": str(folder), "weight": "m.gguf",
            "minimum_free_bytes": 9000 * 2**20,
        }
        manifest = {"gpu_identity": {"uuid": "GPU-tested"}}
        snapshot = {"used_mib": 1000, "free_mib": free}
        for target in (
            patch.object(mover_minutes, "vulkan", return_value=manifest),
            patch.object(mover_mvp, "vulkan", return_value=manifest),
            patch.object(mover_mvp, "gpu_snapshot", return_value=snapshot),
            patch.object(mover_mvp, "host_free", return_value=16 * 2**30),
            patch("mover_gpu.cards", return_value=[card(free)]),
        ):
            self.enterContext(target)
        return minutes_server(
            self.work, threading.Event(), 0.1,
            alternate=record, measure=True, profile="qwen35-9b",
        )

    def test_smaller_card_splits_the_model_on_the_nvidia_device(self):
        with self.serve(5000) as server:
            self.assertEqual(server.gpu_layers, 22)
        usage = json.loads((self.work / "runtime-usage.json").read_bytes())
        self.assertEqual(usage["placement"], "Vulkan+CPU")
        self.assertEqual(usage["offloaded_layers"], 22)

    def test_larger_card_still_requires_the_whole_model(self):
        with self.serve(8000) as server:
            self.assertIsNone(server.gpu_layers)
        with self.assertRaises(OffloadVerificationError):
            with self.serve(8000, missing=1):
                self.fail("A partial load was accepted.")

    def test_a_split_other_than_the_requested_one_is_refused(self):
        with self.assertRaises(OffloadVerificationError):
            with self.serve(5000, missing=1):
                self.fail("An unrequested split was accepted.")

    def test_only_a_split_model_waits_longer_for_an_answer(self):
        waited = []

        def opened(request, timeout):
            waited.append(timeout)
            raise OSError("fixture")

        for layers in (None, 22):
            server = LocalServer(
                1, "t", Mock(poll=lambda: None), threading.Event(),
                gpu_layers=layers,
            )
            with patch.object(mover_minutes.HTTP, "open", opened):
                with self.assertRaises(OSError):
                    server.call("/v1/chat/completions", {})
        self.assertEqual(waited, [300, mover_minutes.SPLIT_TIMEOUT])


class OverviewTests(unittest.TestCase):
    def overview(self, summary):
        raw = json.dumps({"title": "T (ref:1)", "summary": summary, "refs": [1]})

        class Server:
            def generate(self, messages, schema):
                return raw, {}

        ledger = [{"text": "x", "category": "fact", "evidence": ["quote"]}]
        item, title = overview_from_ledger(Server(), ledger)
        self.assertEqual(title, "T")
        self.assertEqual(item["evidence"], ["quote"])
        return item["text"]

    def test_ledger_numbers_are_removed_from_the_overview(self):
        self.assertEqual(
            self.overview(
                "Plenário 16 (ref:1, ref:2), acidentes (ref:7,8,15) e relatos "
                "(ref:19-23). Fim [refs 3 e 4]."
            ),
            "Plenário 16, acidentes e relatos. Fim.",
        )

    def test_real_parentheses_are_kept(self):
        text = "A lei (MP 1.113/2022), a nota (ref. contrato 12) e o prazo (30 dias)."
        self.assertEqual(self.overview(text), text)


if __name__ == "__main__":
    unittest.main()
