"""Call capture: the computer sound mixed with the microphone, without devices."""

import asyncio
import json
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

import mover_call_audio as call
from mover_call_audio import CallMixer, SystemAudio
from stage11_test_support import FakeRecorder, isolated_web

RATE = 1000


def ones(seconds, value=1.0):
    return np.full(round(seconds * RATE), value, dtype=np.float32)


class MixerTests(unittest.TestCase):
    def feed(self, mixer, seconds, begin=0.0):
        for step in range(round(seconds * 10)):
            mixer.mic(begin + (step + 1) / 10, ones(0.1, 0.25))

    def test_silent_gaps_keep_the_computer_sound_in_place(self):
        # Loopback delivers nothing while no one speaks on the call.
        mixer = CallMixer(RATE)
        self.feed(mixer, 10)
        mixer.system(1.0, ones(0.5))
        mixer.system(7.0, ones(0.5))
        mic, system = mixer.take(final=True)
        self.assertEqual((len(mic), len(system)), (10_000, 10_000))
        np.testing.assert_array_equal(mic, ones(10, 0.25))
        heard = np.flatnonzero(system)
        self.assertEqual((heard[0], heard[499], heard[500], heard[-1]), (1000, 1499, 7000, 7499))

    def test_jitter_neither_cuts_nor_repeats_samples(self):
        mixer = CallMixer(RATE)
        self.feed(mixer, 2)
        ramp = np.arange(1, 1001, dtype=np.float32)
        for index in range(10):
            late = 0.03 if index % 2 else 0.0
            mixer.system(0.5 + index / 10 + late, ramp[index * 100 : (index + 1) * 100])
        _, system = mixer.take(final=True)
        np.testing.assert_array_equal(system[system > 0], ramp)

    def test_overlap_after_a_reconnection_is_not_added_twice(self):
        mixer = CallMixer(RATE)
        self.feed(mixer, 2)
        mixer.system(0.5, ones(0.5))
        mixer.system(0.8, ones(0.5))
        _, system = mixer.take(final=True)
        self.assertEqual(system.max(), 1.0)
        self.assertEqual(np.count_nonzero(system), 800)

    def test_incremental_reads_equal_one_final_read(self):
        whole, parts = CallMixer(RATE), CallMixer(RATE)
        pieces = []
        for step in range(50):
            for mixer in (whole, parts):
                mixer.mic((step + 1) / 10, ones(0.1, step / 100))
                if step % 7 < 3:
                    mixer.system(step / 10 + 0.013, ones(0.1, 0.5))
            pieces.append(parts.take())
        pieces.append(parts.take(final=True))
        for index, expected in enumerate(whole.take(final=True)):
            np.testing.assert_array_equal(
                np.concatenate([piece[index] for piece in pieces]), expected
            )

    def test_clock_drift_stays_within_the_tolerance(self):
        # A microphone clock 200 ppm slow over 30 minutes drifts by 0.36 s.
        mixer = CallMixer(RATE)
        worst = 0
        for step in range(18_000):
            now = (step + 1) / 10 * 1.0002
            mixer.mic(now, ones(0.1, 0))
            mixer.system(now - 0.1, ones(0.1))
            worst = max(worst, abs(mixer.cursor - mixer.mic_end))
            mixer.take()
        self.assertLessEqual(worst, 0.06 * RATE)

    def test_call_continues_when_the_microphone_disappears(self):
        mixer = CallMixer(RATE)
        self.feed(mixer, 1)
        mixer.system(4.0, ones(0.5))
        mixer.keep_time(2.0)
        self.assertEqual(mixer.mic_end, 1000)
        mixer.keep_time(5.0)
        mic, system = mixer.take(final=True)
        self.assertEqual(len(mic), 5000)
        self.assertEqual(np.count_nonzero(system), 500)


class SystemAudioTests(unittest.TestCase):
    def run_with(self, streams, default=lambda: "a", output="default"):
        heard, opened = [], []

        def open_stream(output, rate):
            opened.append(output)
            stream = streams.pop(0)
            if isinstance(stream, Exception):
                raise stream
            return stream

        from contextlib import nullcontext

        for target in (
            patch.object(call, "_com", nullcontext),
            patch.object(call, "LoopbackStream", open_stream),
            patch.object(call, "default_output", default),
            patch.object(SystemAudio, "RETRY", 0.01),
            patch.object(SystemAudio, "CHECK_DEFAULT", 0.0),
        ):
            self.enterContext(target)
        source = SystemAudio(output, RATE, lambda start, block: heard.append(block))
        self.addCleanup(source.stop)
        return source, heard, opened

    class Stream:
        def __init__(self, device, reads=None):
            self.device, self.reads, self.closed = device, reads or [], False

        def read(self):
            item = self.reads.pop(0) if self.reads else []
            if isinstance(item, Exception):
                raise item
            return item

        def close(self):
            self.closed = True

    def until(self, condition):
        limit = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), limit)
            time.sleep(0.005)

    def test_first_failure_stops_the_recording_before_it_starts(self):
        source, _, _ = self.run_with([call.AudioError("no device")])
        with self.assertLogs(call.log, "ERROR"):
            with self.assertRaisesRegex(OSError, "som do computador"):
                source.start()

    def test_lost_device_is_reopened(self):
        first = self.Stream("a", [[(0, ones(0.1))], call.AudioError("unplugged")])
        second = self.Stream("a", [[(1, ones(0.2))]])
        source, heard, opened = self.run_with(
            [first, call.AudioError("still gone"), second]
        )
        with self.assertLogs(call.log, "WARNING"):
            source.start()
            self.until(lambda: len(heard) == 2)
        self.assertTrue(first.closed and source.connected)
        source.stop()
        self.assertTrue(second.closed)
        self.assertEqual(len(opened), 3)

    def test_follows_the_default_output_only_when_that_was_the_choice(self):
        first, second = self.Stream("a"), self.Stream("b")
        source, _, opened = self.run_with([first, second], default=lambda: "b")
        source.start()
        self.until(lambda: len(opened) == 2)
        self.assertTrue(first.closed)
        source.stop()
        fixed = self.Stream("a")
        source, _, opened = self.run_with([fixed], default=lambda: "b", output="a")
        source.start()
        time.sleep(0.05)
        source.stop()
        self.assertEqual(opened, ["a"])


class CallRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.web = isolated_web(self, self.temp.name)

    def test_both_sources_reach_the_wav_and_the_meter(self):
        output = Path(self.temp.name) / "call.wav"
        recorder = self.web.CallRecorder(0, None, self.web.cfg, str(output))
        recorder.in_sr = RATE
        for step in range(30):
            recorder.q.put(("mic", (step + 1) / 10, ones(0.1, 0.25)))
            if 10 <= step < 25:
                level = 0.5 if step < 20 else 0.9
                recorder.q.put(("system", step / 10, ones(0.1, level)))
        recorder.stop_ev.set()
        with wave.open(str(output), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            recorder._drain(wav)
        with wave.open(str(output), "rb") as wav:
            self.assertEqual((wav.getframerate(), wav.getnframes()), (RATE, 3000))
            pcm = np.frombuffer(wav.readframes(3000), "<i2") / 32767
        for start, level in ((0, 0.25), (1000, 0.75), (2000, 1.0), (2500, 0.25)):
            np.testing.assert_allclose(pcm[start : start + 500], level, atol=1e-3)

    def test_recording_goes_on_while_only_the_call_is_heard(self):
        output = Path(self.temp.name) / "lost-mic.wav"
        recorder = self.web.CallRecorder(0, None, self.web.cfg, str(output))
        recorder.in_sr = RATE
        states = []
        recorder.meter = lambda *_: states.append(dict(recorder.system_state))
        self.enterContext(patch.object(CallMixer, "MIC_TIMEOUT", 0.1))
        self.enterContext(patch.object(CallMixer, "DELAY", 0.1))
        with wave.open(str(output), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            thread = threading.Thread(target=recorder._drain, args=(wav,))
            thread.start()
            recorder.q.put(("mic", time.perf_counter(), ones(0.1, 0.25)))
            for _ in range(100):
                recorder.q.put(("system", time.perf_counter() - 0.01, ones(0.01, 0.5)))
                time.sleep(0.01)
            recorder.stop_ev.set()
            thread.join(5)
        with wave.open(str(output), "rb") as wav:
            self.assertGreater(wav.getnframes(), 800)
        self.assertGreater(max(state["level"] for state in states), 0.4)

    def test_job_marks_the_meeting_as_a_call(self):
        runner = self.web.runner
        runner.cancel.clear()
        created = []

        class Recorder(FakeRecorder):
            def __init__(self, device, callback, cfg, path, output):
                super().__init__(device, callback, cfg, path)
                created.append((device, output))

        with (
            patch.object(self.web, "CallRecorder", Recorder),
            patch.object(self.web.mover, "gpu_slot", side_effect=RuntimeError("busy")),
            self.assertRaisesRegex(RuntimeError, "busy"),
        ):
            runner.job_mic(3, "English", output="speaker")
        self.assertEqual(created, [(3, "speaker")])
        mid = runner.bus.state["id"]
        self.assertTrue(mid.startswith("chamada"))
        self.assertTrue(runner.bus.state["call"])
        self.assertEqual(
            runner.files(mid).preferences()["source"], self.web.CALL_SOURCE
        )
        labels = {row["id"]: row["label"] for row in self.web.recovery_list()}
        self.assertEqual(labels[mid], "Chamada")

    def test_request_validates_the_output(self):
        started = []

        class Request:
            def __init__(self, **body):
                self.body = {"device": 1, "lang": "English", **body}

            async def json(self):
                return json.loads(json.dumps(self.body))

        web = self.web
        self.enterContext(
            patch.object(web.core, "list_input_devices", lambda: ([(1, "Mic")], 1))
        )
        self.enterContext(
            patch.object(web, "list_outputs", lambda: ([("id", "Fone")], "id"))
        )
        self.enterContext(
            patch.object(web.runner, "start", lambda *args: started.append(args))
        )
        for output in (None, "default", "id"):
            asyncio.run(web.job_mic(Request(output=output)))
        self.assertEqual([args[-1] for args in started], [None, "default", "id"])
        self.assertEqual(
            [args[1] for args in started],
            ["microfone", web.CALL_SOURCE, web.CALL_SOURCE],
        )
        for output in ("gone", "", 3, True):
            with self.assertRaises(HTTPException) as rejected:
                asyncio.run(web.job_mic(Request(output=output)))
            self.assertEqual(rejected.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
