"""Isolated web application and microphone fixtures for model-free tests."""

import importlib
import os
import tempfile
import threading
import wave
from unittest.mock import patch


def isolated_web(test, folder=None):
    if folder is None:
        folder = test.enterContext(tempfile.TemporaryDirectory())
    with patch.dict(os.environ, {"MOVER_MEETING_DIR": folder}):
        web = importlib.import_module("web")
        bus = web.Bus()
        runner = web.Runner(web.cfg, bus)
        runner.auto_translate = False
    test.enterContext(patch.object(web, "runner", runner))
    test.enterContext(patch.object(web, "bus", bus))
    test.addCleanup(runner.shutdown)
    return web


class FakeRecorder:
    def __init__(self, device=None, callback=None, cfg=None, path=None):
        self.thread = None
        self.stop_ev = threading.Event()
        self.error = None
        self.path = path
        self.started = False

    def start(self):
        self.started = True
        if self.path:
            with wave.open(self.path, "wb") as output:
                output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                output.writeframes(bytes(16000))
        self.thread = threading.Thread(target=self.stop_ev.set)
        self.thread.start()

    def stop(self):
        self.stop_ev.set()
