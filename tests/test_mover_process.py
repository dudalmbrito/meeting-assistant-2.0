import ctypes
import os
import subprocess
import sys
import tempfile
import time
import unittest
from ctypes import wintypes
from pathlib import Path


@unittest.skipUnless(os.name == "nt", "Windows Job Object regression")
class WorkerJobTests(unittest.TestCase):
    def test_worker_exits_if_supervisor_is_terminated(self):
        program = """
import sys
import threading
import time
from pathlib import Path
from mover_mvp import Supervisor

root = Path(sys.argv[1])
with Supervisor(root, threading.Event(), "").process(
    "fixture", [sys.executable, "-c", "import time; time.sleep(30)"], cwd=root
) as (worker, _):
    pending = root / "ready.tmp"
    pending.write_text(str(worker.pid), encoding="ascii")
    pending.replace(root / "ready")
    time.sleep(30)
"""
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
        with tempfile.TemporaryDirectory() as folder:
            child = None
            with subprocess.Popen(
                [sys.executable, "-B", "-c", program, folder],
                cwd=Path(__file__).resolve().parents[1],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            ) as parent:
                try:
                    ready = Path(folder) / "ready"
                    deadline = time.monotonic() + 8
                    while (
                        not ready.is_file()
                        and parent.poll() is None
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.05)
                    self.assertTrue(
                        ready.is_file(), "Supervisor failed to contain its test worker"
                    )
                    child = kernel.OpenProcess(
                        0x00100001, False, int(ready.read_text(encoding="ascii"))
                    )
                    self.assertTrue(child)
                    parent.kill()
                    parent.wait(timeout=8)
                    self.assertEqual(kernel.WaitForSingleObject(child, 8000), 0)
                finally:
                    if parent.poll() is None:
                        parent.kill()
                    if child:
                        if kernel.WaitForSingleObject(child, 0) != 0:
                            kernel.TerminateProcess(child, 1)
                        kernel.CloseHandle(child)
