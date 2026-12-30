"""Computer sound (WASAPI loopback) and its alignment with the microphone.

Windows can hand an application a copy of whatever a speaker or headset is
playing. That is how a Meet or WeCom call is captured: the others come from the
output device, the operator from the microphone. Only ctypes is used, so nothing
has to be installed.
"""

import ctypes
import logging
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager

import numpy as np

log = logging.getLogger("meeting_assistant")
DEFAULT_OUTPUT = "default"


# --------------------------------------------------------------------------- Alignment
class CallMixer:
    """Put the computer sound on the microphone's timeline and add the two.

    The microphone delivers a continuous stream, so its frame count is the clock
    of the recording. Loopback delivers nothing while the computer is silent, so
    each block is placed by the time it was played, never by arrival order.
    """

    DELAY = 1.0  # seconds held back so that late loopback blocks still fit
    TOLERANCE = 0.05  # smaller offsets are jitter: keep the blocks contiguous
    MIC_TIMEOUT = 2.0  # a microphone this quiet is gone: keep time with silence

    def __init__(self, rate):
        self.rate = rate
        self.blocks = deque()  # (first frame, samples) of the computer sound
        self.mic_blocks = deque()
        self.written = self.mic_end = self.cursor = 0
        self.last_mic = None
        # Lateness only ever delays a block, so the smallest offset of the last
        # ten seconds is the best estimate; the window follows clock drift.
        self.offsets = deque(maxlen=100)

    def mic(self, now, block):
        self.last_mic = now
        self.mic_blocks.append(block)
        self.mic_end += len(block)
        self.offsets.append(now - self.mic_end / self.rate)

    def keep_time(self, now):
        """Stand in for a microphone that stopped delivering audio."""
        if self.last_mic is None or now - self.last_mic < self.MIC_TIMEOUT:
            return
        missing = round((now - min(self.offsets)) * self.rate) - self.mic_end
        if missing > 0:
            self.mic_blocks.append(np.zeros(missing, dtype=np.float32))
            self.mic_end += missing

    def system(self, start, block):
        if not self.offsets:
            return  # played before the recording began
        first = round((start - min(self.offsets)) * self.rate)
        if abs(first - self.cursor) <= self.TOLERANCE * self.rate:
            first = self.cursor
        skip = max(self.cursor, self.written) - first
        if skip > 0:
            block, first = block[skip:], first + skip
        if len(block):
            self.blocks.append((first, block))
            self.cursor = first + len(block)

    def take(self, final=False):
        """Return the finished (microphone, computer) samples, equally long."""
        end = self.mic_end - (0 if final else round(self.DELAY * self.rate))
        size = end - self.written
        if size <= 0:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        mic, system = np.zeros((2, size), dtype=np.float32)
        filled = 0
        while filled < size:
            block = self.mic_blocks.popleft()
            part = block[: size - filled]
            mic[filled : filled + len(part)] = part
            filled += len(part)
            if len(part) < len(block):
                self.mic_blocks.appendleft(block[len(part) :])
        while self.blocks and self.blocks[0][0] < end:
            first, block = self.blocks.popleft()
            part = block[: end - first]
            at = first - self.written
            system[at : at + len(part)] = part
            if len(part) < len(block):
                self.blocks.appendleft((end, block[len(part) :]))
        self.written = end
        return mic, system


# --------------------------------------------------------------------------- WASAPI
class AudioError(OSError):
    pass


class _GUID(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_ubyte * 16)]

    def __init__(self, text):
        super().__init__((ctypes.c_ubyte * 16)(*uuid.UUID(text).bytes_le))


class _PropertyKey(ctypes.Structure):
    _fields_ = [("guid", _GUID), ("pid", ctypes.c_uint32)]


class _WaveFormat(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("tag", ctypes.c_uint16),
        ("channels", ctypes.c_uint16),
        ("rate", ctypes.c_uint32),
        ("bytes_per_second", ctypes.c_uint32),
        ("block_align", ctypes.c_uint16),
        ("bits", ctypes.c_uint16),
        ("extra", ctypes.c_uint16),
    ]


_ENUMERATOR_CLASS = _GUID("BCDE0395-E52F-467C-8E3D-C4579291692E")
_ENUMERATOR = _GUID("A95664D2-9614-4F35-A746-DE8DB63617E6")
_AUDIO_CLIENT = _GUID("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2")
_CAPTURE_CLIENT = _GUID("C8ADBD64-E71E-48A0-A4DE-185C395CD317")
_FRIENDLY_NAME = _PropertyKey(_GUID("A45C254E-DF1C-4EFD-8020-67D146A850E0"), 14)
_CLSCTX_ALL = 23
_RENDER, _CONSOLE, _ACTIVE = 0, 0, 1
_FLOAT = 3
_BUFFER_SILENT, _BUFFER_BAD_TIME = 2, 4
# loopback | convert the format | good resampler | leave no volume entry behind
_STREAM_FLAGS = 0x00020000 | 0x80000000 | 0x08000000 | 0x00080000


def _check(result, action):
    if result < 0:
        raise AudioError(f"{action}: 0x{result & 0xFFFFFFFF:08X}")


def _call(pointer, index, action, *arguments):
    """Call method `index` of a COM object. Arguments are ctypes values."""
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))
    prototype = ctypes.WINFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, *(type(item) for item in arguments)
    )
    _check(prototype(table[0][index])(pointer, *arguments), action)


def _out(value):
    return ctypes.cast(ctypes.byref(value), ctypes.c_void_p)


def _release(pointer):
    if pointer:
        table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(table[0][2])(pointer)
        pointer.value = None


@contextmanager
def _com():
    ole32 = ctypes.windll.ole32
    # Negative: the thread already uses another COM mode, which also works.
    started = ole32.CoInitializeEx(None, 0) >= 0
    try:
        yield
    finally:
        if started:
            ole32.CoUninitialize()


@contextmanager
def _enumerator():
    pointer = ctypes.c_void_p()
    _check(
        ctypes.windll.ole32.CoCreateInstance(
            _out(_ENUMERATOR_CLASS), None, _CLSCTX_ALL, _out(_ENUMERATOR), _out(pointer)
        ),
        "device list",
    )
    try:
        yield pointer
    finally:
        _release(pointer)


def _device_id(device):
    text = ctypes.c_void_p()
    _call(device, 5, "device id", _out(text))
    try:
        return ctypes.wstring_at(text.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(text)


def _device_name(device):
    store = ctypes.c_void_p()
    _call(device, 4, "device properties", ctypes.c_uint32(0), _out(store))
    value = (ctypes.c_uint64 * 3)()  # PROPVARIANT: type in word 0, pointer in word 1
    try:
        _call(store, 5, "device name", _out(_FRIENDLY_NAME), _out(value))
        is_text = value[0] & 0xFFFF == 31 and value[1]
        return ctypes.wstring_at(value[1]) if is_text else "?"
    finally:
        ctypes.windll.ole32.PropVariantClear(_out(value))
        _release(store)


def _default_device(enumerator):
    device = ctypes.c_void_p()
    _call(
        enumerator,
        4,
        "default output",
        ctypes.c_uint32(_RENDER),
        ctypes.c_uint32(_CONSOLE),
        _out(device),
    )
    return device


def default_output():
    """Id of the current Windows output. COM must be running in this thread."""
    with _enumerator() as enumerator:
        device = _default_device(enumerator)
        try:
            return _device_id(device)
        finally:
            _release(device)


def list_outputs():
    """([(id, name)], default id) of the speakers and headsets in use."""
    if sys.platform != "win32":
        return [], None
    found = []
    with _com(), _enumerator() as enumerator:
        collection, count = ctypes.c_void_p(), ctypes.c_uint32()
        _call(
            enumerator,
            3,
            "outputs",
            ctypes.c_uint32(_RENDER),
            ctypes.c_uint32(_ACTIVE),
            _out(collection),
        )
        try:
            _call(collection, 3, "output count", _out(count))
            for index in range(count.value):
                device = ctypes.c_void_p()
                _call(collection, 4, "output", ctypes.c_uint32(index), _out(device))
                try:
                    found.append((_device_id(device), _device_name(device)))
                finally:
                    _release(device)
        finally:
            _release(collection)
        return found, default_output() if found else None


class LoopbackStream:
    """What one output device is playing. Use from a single thread, inside _com."""

    def __init__(self, output, rate):
        self.rate = rate
        self.client, self.capture = ctypes.c_void_p(), ctypes.c_void_p()
        frequency = ctypes.c_int64()
        ctypes.windll.kernel32.QueryPerformanceFrequency(_out(frequency))
        self.frequency = frequency.value
        try:
            self._open(output)
        except BaseException:
            self.close()
            raise

    def _open(self, output):
        device = ctypes.c_void_p()
        with _enumerator() as enumerator:
            if output == DEFAULT_OUTPUT:
                device = _default_device(enumerator)
            else:
                name = ctypes.c_wchar_p(output)
                _call(enumerator, 5, "output", name, _out(device))
        try:
            self.device = _device_id(device)
            _call(
                device,
                3,
                "open output",
                _out(_AUDIO_CLIENT),
                ctypes.c_uint32(_CLSCTX_ALL),
                ctypes.c_void_p(),
                _out(self.client),
            )
        finally:
            _release(device)
        form = _WaveFormat(_FLOAT, 2, self.rate, self.rate * 8, 8, 32, 0)
        _call(
            self.client,
            3,
            "configure loopback",
            ctypes.c_uint32(0),
            ctypes.c_uint32(_STREAM_FLAGS),
            ctypes.c_int64(20_000_000),  # two seconds, in 100 ns units
            ctypes.c_int64(0),
            _out(form),
            ctypes.c_void_p(),
        )
        _call(
            self.client, 14, "loopback", _out(_CAPTURE_CLIENT), _out(self.capture)
        )
        _call(self.client, 10, "start loopback")

    def _age(self, position):
        """Seconds since `position`, a performance counter time in 100 ns units."""
        now = ctypes.c_int64()
        ctypes.windll.kernel32.QueryPerformanceCounter(_out(now))
        return now.value / self.frequency - position / 1e7

    def read(self):
        """[(perf_counter time of the first sample, mono samples)] now available."""
        blocks = []
        while True:
            size = ctypes.c_uint32()
            _call(self.capture, 5, "loopback size", _out(size))
            if not size.value:
                return blocks
            data, flags = ctypes.c_void_p(), ctypes.c_uint32()
            frames, position = ctypes.c_uint64(), ctypes.c_uint64()
            _call(
                self.capture,
                3,
                "loopback data",
                _out(data),
                _out(size),
                _out(flags),
                _out(frames),
                _out(position),
            )
            count = size.value
            if flags.value & _BUFFER_SILENT or not data.value:
                block = np.zeros(count, dtype=np.float32)
            else:
                raw = ctypes.string_at(data.value, count * 8)
                block = np.frombuffer(raw, dtype="<f4").reshape(-1, 2).mean(axis=1)
            _call(self.capture, 4, "loopback release", ctypes.c_uint32(count))
            age = count / self.rate
            if position.value and not flags.value & _BUFFER_BAD_TIME:
                measured = self._age(position.value)
                if 0 <= measured < 10:
                    age = measured
            blocks.append((time.perf_counter() - age, block))

    def close(self):
        if self.capture:
            try:
                _call(self.client, 11, "stop loopback")
            except AudioError:
                pass  # the device may be gone already
        _release(self.capture)
        _release(self.client)


class SystemAudio:
    """Thread that feeds `sink(start, block)` with the computer sound.

    A headset plugged in during the call must not end the capture: the stream is
    reopened, and follows the Windows default output when that was the choice."""

    RETRY = 1.0
    CHECK_DEFAULT = 2.0

    def __init__(self, output, rate, sink):
        self.output, self.rate, self.sink = output, rate, sink
        self.stop_ev, self.ready = threading.Event(), threading.Event()
        self.connected = False
        self.error = None
        self.thread = threading.Thread(
            target=self._run, name="mover-loopback", daemon=True
        )

    def start(self):
        self.thread.start()
        if not self.ready.wait(10):
            self.stop_ev.set()
            raise AudioError("O som do computador não respondeu a tempo.")
        if self.error:
            raise AudioError(
                "Não foi possível capturar o som do computador. "
                "Escolha outra saída de áudio e tente de novo."
            ) from self.error

    def stop(self):
        self.stop_ev.set()
        if self.thread.is_alive():
            self.thread.join(timeout=5)

    def _run(self):
        try:
            with _com():
                self._capture()
        except Exception as exc:
            log.exception("Computer sound capture ended")
            self.error = exc
        finally:
            self.connected = False
            self.ready.set()

    def _capture(self):
        stream, checked = None, 0.0
        try:
            while not self.stop_ev.is_set():
                try:
                    if stream is None:
                        stream = LoopbackStream(self.output, self.rate)
                        self.connected, checked = True, time.monotonic()
                        self.ready.set()
                    for start, block in stream.read():
                        self.sink(start, block)
                    if (
                        self.output == DEFAULT_OUTPUT
                        and time.monotonic() - checked >= self.CHECK_DEFAULT
                    ):
                        checked = time.monotonic()
                        if default_output() != stream.device:
                            log.info("Default output changed; reopening loopback")
                            stream.close()
                            stream = None
                            continue
                except AudioError as exc:
                    if not self.ready.is_set():
                        raise
                    if self.connected:
                        log.warning("Computer sound lost, retrying: %s", exc)
                    self.connected = False
                    if stream is not None:
                        stream.close()
                        stream = None
                    self.stop_ev.wait(self.RETRY)
                    continue
                self.stop_ev.wait(0.02)
            if stream is not None:
                try:
                    for start, block in stream.read():
                        self.sink(start, block)
                except AudioError:
                    pass
        finally:
            if stream is not None:
                stream.close()
