"""Meeting Assistant — transcrição local (faster-whisper) + ata via llama.cpp local.

Modos:
  - Arquivo de áudio (.mp3/.wav/.m4a/.mp4...)  -> transcrição -> ata
  - Microfone em tempo real                     -> transcrição ao vivo -> ata ao parar
  - Transcrição .txt existente                  -> só a ata

Multilíngue: cada trecho de fala tem o idioma detectado separadamente,
restrito aos idiomas da config (padrão pt/en/zh).
"""
import datetime
import gc
import glob
import json
import logging
import os
import queue
import re
import sys
import threading
import traceback
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 16000
FROZEN = getattr(sys, "frozen", False)
APP_DIR = os.path.dirname(sys.executable) if FROZEN else os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(APP_DIR, "meeting_assistant.log")
MIC_PACKAGES = Path(APP_DIR) / ".venv" / "mic-packages"
if MIC_PACKAGES.is_dir():
    sys.path.insert(0, str(MIC_PACKAGES))

# Em builds sem console, stdout/stderr são None e quebram tqdm/huggingface_hub.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(LOG_PATH, "a", encoding="utf-8")

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    encoding="utf-8",
)
log = logging.getLogger("meeting_assistant")


# --------------------------------------------------------------------------- CUDA DLLs (Windows)
def setup_cuda_dlls():
    """Torna visíveis as DLLs de cuBLAS/cuDNN instaladas via pip (nvidia-*-cu12)
    ou empacotadas pelo PyInstaller. Precisa rodar antes de importar ctranslate2."""
    if os.name != "nt":
        return
    bases = []
    if FROZEN:
        bases.append(getattr(sys, "_MEIPASS", APP_DIR))
    else:
        import site

        bases += site.getsitepackages()
        try:
            bases.append(site.getusersitepackages())
        except Exception:
            pass
    for base in bases:
        for d in glob.glob(os.path.join(base, "nvidia", "*", "bin")):
            try:
                os.add_dll_directory(d)
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


setup_cuda_dlls()


# --------------------------------------------------------------------------- Config
DEFAULT_CONFIG = {
    "whisper_model": "large-v3-turbo",
    "device": "auto",  # auto | cuda | cpu
    "compute_type_gpu": "int8_float16",
    "languages": ["pt", "en", "zh"],
    "beam_size": 5,
    "file_max_chunk_s": 25,
    "mic_max_chunk_s": 15,
    "mic_silence_s": 0.7,
    "ata_language": "português",
    "output_dir": "atas",
}


def load_config():
    path = os.path.join(APP_DIR, "config.json")
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception as e:
            log.error("config.json inválido: %s", e)
    else:
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(DEFAULT_CONFIG, f, indent=2, ensure_ascii=False)
        except OSError:
            pass
    return cfg


def resolve_whisper_model(name):
    """Aceita nome (large-v3-turbo), caminho absoluto ou pasta relativa ao exe.
    Se existir models/faster-whisper-<nome>, usa a cópia local (modo offline)."""
    for cand in (
        name,
        os.path.join(APP_DIR, name),
        os.path.join(APP_DIR, "models", name),
        os.path.join(APP_DIR, "models", f"faster-whisper-{name}"),
    ):
        if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "model.bin")):
            return cand
    return name


# --------------------------------------------------------------------------- Utils
def hms(sec):
    sec = int(max(0, sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def to_16k(x, sr):
    if sr == SR:
        return x.astype(np.float32, copy=False)
    ratio = sr / SR
    r = int(round(ratio))
    if abs(ratio - r) < 1e-6:
        n = len(x) // r * r
        return x[:n].reshape(-1, r).mean(axis=1).astype(np.float32)
    n_out = int(len(x) * SR / sr)
    if n_out <= 0:
        return np.zeros(0, np.float32)
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


def stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_name(s):
    return re.sub(r"[^\w\-. ]", "_", s).strip() or "reuniao"


# --------------------------------------------------------------------------- Transcrição
@dataclass
class Seg:
    start: float
    end: float
    lang: str
    text: str

    def line(self):
        return f"[{hms(self.start)}] [{self.lang}] {self.text}"


ZH_PROMPT = "以下是普通话会议的记录，使用简体中文。"


class Transcriber:
    def __init__(self, cfg, status):
        from faster_whisper import WhisperModel

        self.cfg = cfg
        self.langs = [language.strip() for language in cfg["languages"] if language.strip()]
        model_name = resolve_whisper_model(cfg["whisper_model"])
        dev = cfg["device"]
        if dev == "auto":
            tries = [("cuda", cfg["compute_type_gpu"]), ("cpu", "int8")]
        elif dev == "cuda":
            tries = [("cuda", cfg["compute_type_gpu"])]
        else:
            tries = [("cpu", "int8")]
        last = None
        for device, ctype in tries:
            try:
                status(f"Carregando Whisper ({model_name}) em {device}…")
                self.model = WhisperModel(model_name, device=device, compute_type=ctype, local_files_only=True)
                self.device = device
                log.info("Whisper carregado: %s %s %s", model_name, device, ctype)
                return
            except Exception as e:
                last = e
                log.warning("Falha ao carregar em %s: %s", device, e)
        raise RuntimeError(f"Não foi possível carregar o Whisper: {last}")

    def _pick_lang(self, audio):
        if len(self.langs) == 1:
            return self.langs[0]
        try:
            _, _, probs = self.model.detect_language(audio)
        except Exception as e:
            log.warning("detect_language falhou: %s", e)
            return None
        allowed = {language: probability for language, probability in probs if language in self.langs}
        return max(allowed, key=allowed.get) if allowed else None

    def _lang_runs(self, audio):
        """Divide o trecho em blocos de idioma único: detecta o idioma em cada região de fala
        (pausas >= 250 ms) e junta regiões vizinhas do mesmo idioma. Forçar um idioma só num
        trecho com falas em outro faz o Whisper TRADUZIR em vez de transcrever."""
        n = len(audio)
        if len(self.langs) == 1:
            return [(0, n, self.langs[0])]
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        try:
            ts = get_speech_timestamps(audio, VadOptions(
                min_silence_duration_ms=250, speech_pad_ms=100, min_speech_duration_ms=200))
        except Exception as e:
            log.warning("VAD (idiomas) falhou: %s", e)
            ts = []
        if len(ts) <= 1:
            return [(0, n, self._pick_lang(audio))]

        regs = [[t["start"], t["end"], None] for t in ts]
        for r in regs:  # < 1 s: detecção pouco confiável, herda do vizinho
            if r[1] - r[0] >= SR:
                r[2] = self._pick_lang(audio[r[0]:r[1]])
        last = None
        for r in regs:
            last = r[2] = r[2] or last
        last = None
        for r in reversed(regs):
            last = r[2] = r[2] or last
        if regs[0][2] is None:
            return [(0, n, self._pick_lang(audio))]

        runs = []
        for s, e, lang in regs:
            if runs and runs[-1][2] == lang:
                runs[-1][1] = e
            else:
                runs.append([s, e, lang])
        # fronteiras no meio do silêncio entre blocos; primeiro/último cobrem as pontas
        out = []
        for i, (s, e, lang) in enumerate(runs):
            a = 0 if i == 0 else (runs[i - 1][1] + s) // 2
            b = n if i == len(runs) - 1 else (e + runs[i + 1][0]) // 2
            out.append((a, b, lang))
        return out

    def transcribe_chunk(self, audio, offset):
        if len(audio) < int(SR * 0.4):
            return []
        out = []
        for a, b, lang in self._lang_runs(audio):
            out += self._transcribe_run(audio[a:b], offset + a / SR, lang)
        return out

    def _transcribe_run(self, audio, offset, lang):
        if len(audio) < int(SR * 0.4):
            return []
        segs, info = self.model.transcribe(
            audio,
            language=lang,
            beam_size=self.cfg["beam_size"],
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            initial_prompt=ZH_PROMPT if lang == "zh" else None,
        )
        lang = lang or info.language
        out = []
        for s in segs:
            text = s.text.strip()
            if not text:
                continue
            if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
                continue  # provável alucinação em silêncio
            if s.compression_ratio > 2.6:
                continue  # loop de repetição
            out.append(Seg(offset + s.start, offset + s.end, lang, text))
        return out

    def close(self):
        try:
            del self.model
        except AttributeError:
            pass
        gc.collect()


def split_speech(audio, max_s):
    """Agrupa regiões de fala (Silero VAD) em trechos de até max_s.
    Pausa > 1,5 s abre trecho novo (troca de falante/idioma)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(
        audio,
        VadOptions(min_silence_duration_ms=500, speech_pad_ms=200, max_speech_duration_s=max_s),
    )
    chunks, cur = [], None
    max_len, max_gap = int(max_s * SR), int(1.5 * SR)
    for t in ts:
        s, e = t["start"], t["end"]
        if cur and (e - cur[0]) <= max_len and (s - cur[1]) <= max_gap:
            cur[1] = e
        else:
            if cur:
                chunks.append(tuple(cur))
            cur = [s, e]
    if cur:
        chunks.append(tuple(cur))
    return chunks


# --------------------------------------------------------------------------- Microfone
class MicRecorder:
    """Captura do microfone com corte por silêncio (energia adaptativa).
    Cada trecho fechado vai para on_chunk(audio_16k, offset_s); no fim envia None."""

    def __init__(self, device, on_chunk, cfg, wav_path):
        self.device = device
        self.on_chunk = on_chunk
        self.max_s = cfg["mic_max_chunk_s"]
        self.silence_s = cfg["mic_silence_s"]
        self.wav_path = wav_path
        self.q = queue.Queue()
        self.stop_ev = threading.Event()
        self.in_sr = SR
        self.stream = None
        self.thread = None
        self.emitted = 0  # amostras (16 kHz) já enviadas
        self.error = None
        self.stream_lock = threading.Lock()

    def _cb(self, indata, frames, t, status):
        if status:
            log.info("mic status: %s", status)
        self.q.put(indata[:, 0].copy())

    def start(self):
        import sounddevice as sd

        sr = input_sample_rate(sd, self.device)
        self.stream = sd.InputStream(
            device=self.device, channels=1, samplerate=sr, dtype="float32",
            blocksize=sr // 10, callback=self._cb,
        )
        self.in_sr = sr
        try:
            self.stream.start()
        except Exception:
            self.stop()
            raise
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        with self.stream_lock:
            stream, self.stream = self.stream, None
            try:
                if stream is not None:
                    try:
                        stream.stop()
                    finally:
                        stream.close()
            finally:
                self.stop_ev.set()

    def _loop(self):
        try:
            with wave.open(self.wav_path, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SR)
                self._drain(wav)
        except Exception as exc:
            self.error = exc
            log.exception("Erro na captura")
        finally:
            self.on_chunk(None)

    def _drain(self, wav):
        buf, buf_len, buf_peak = [], 0, 0.0
        floor = None  # piso de ruído: cai na hora, sobe devagar (~2x a cada 2 min)
        silent_run = 0.0

        def emit():
            nonlocal buf, buf_len, buf_peak
            if buf:
                audio = np.concatenate(buf)
                if has_speech(audio):  # Silero VAD (CPU): descarta trechos sem fala
                    self.on_chunk((audio, self.emitted / SR))
                self.emitted += len(audio)
            buf, buf_len, buf_peak = [], 0, 0.0

        while not (self.stop_ev.is_set() and self.q.empty()):
            try:
                block = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            block = to_16k(block, self.in_sr)
            if not len(block):
                continue
            wav.writeframes((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
            rms = float(np.sqrt(np.mean(block ** 2)))
            floor = rms if floor is None else min(floor * 1.0005, max(rms, 1e-5))
            thr = max(floor * 2.5, 0.004)
            buf.append(block)
            buf_len += len(block)
            buf_peak = max(buf_peak, rms)
            silent_run = silent_run + len(block) / SR if rms < thr else 0.0
            dur = buf_len / SR
            if buf_peak < thr and dur >= 2.0:
                emit()  # provável silêncio: has_speech() decide
            elif (dur >= 3.0 and silent_run >= self.silence_s) or dur >= self.max_s:
                emit()
        if buf:
            emit()


def has_speech(audio):
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        return bool(get_speech_timestamps(audio, VadOptions(min_speech_duration_ms=250)))
    except Exception as e:
        log.warning("VAD falhou: %s", e)
        return True


def input_sample_rate(sd, device):
    try:
        sd.check_input_settings(device=device, channels=1, dtype="float32", samplerate=SR)
        return SR
    except sd.PortAudioError:
        native = int(sd.query_devices(device, "input")["default_samplerate"])
        sd.check_input_settings(device=device, channels=1, dtype="float32", samplerate=native)
        return native


def list_input_devices():
    """Dispositivos de entrada do host API padrão (evita duplicatas MME/WASAPI/DS)."""
    import sounddevice as sd

    default_in = sd.default.device[0]
    devices = sd.query_devices()
    inputs = {i: device for i, device in enumerate(devices) if device["max_input_channels"] > 0}
    if not inputs:
        return [], None
    if default_in not in inputs:
        host_defaults = [api["default_input_device"] for api in sd.query_hostapis()]
        default_in = next((index for index in host_defaults if index in inputs), next(iter(inputs)))
    hostapi = inputs[default_in]["hostapi"]
    out = [(i, d["name"]) for i, d in inputs.items() if d["hostapi"] == hostapi]
    return out, default_in


LABELS = {
    "português": dict(resumo="Resumo", topicos="Tópicos", decisoes="Decisões",
                      acoes="Ações e responsáveis", resp="Responsável", tarefa="Tarefa",
                      prazo="Prazo", prox="Próximos passos", pend="Pendências", data="Data",
                      fonte="Fonte", dur="Duração", nd="não definido", ni="não identificado"),
    "English": dict(resumo="Summary", topicos="Topics", decisoes="Decisions",
                    acoes="Action items", resp="Owner", tarefa="Task", prazo="Due",
                    prox="Next steps", pend="Open issues", data="Date", fonte="Source",
                    dur="Duration", nd="not defined", ni="not identified"),
    "中文": dict(resumo="摘要", topicos="议题", decisoes="决定", acoes="行动项与负责人",
                resp="负责人", tarefa="任务", prazo="截止日期", prox="下一步", pend="待定事项",
                data="日期", fonte="来源", dur="时长", nd="未定", ni="未识别"),
}


class LLMError(RuntimeError):
    pass


def generate_ata(lines, cfg, lang, status):
    # Keep the legacy desktop minutes entry point on the same local runtime.
    import tempfile
    from pathlib import Path
    from mover_minutes import generate_minutes
    from mover_mvp import gpu_slot, import_rows, source_root

    output = Path(APP_DIR) / cfg["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="ata-", dir=output))
    with gpu_slot(source_root()):
        return generate_minutes(import_rows(lines), lang, work, threading.Event(), status)


def local_minutes_check():
    from mover_mvp import runtime_status
    return runtime_status()


QUOTE_LIMIT = 400


def short_quote(text):
    """Keep the evidence list readable. The full quote stays in the JSON."""
    text = " ".join(text.split())
    if len(text) <= QUOTE_LIMIT:
        return text
    cut = text.rfind(" ", 0, QUOTE_LIMIT)
    return text[: cut if cut > QUOTE_LIMIT // 2 else QUOTE_LIMIT].rstrip() + " …"


def render_md(ata, lang, meta):
    L = LABELS.get(lang, LABELS["português"])
    def esc(value):
        return (value or "").replace("|", "\\|").replace("\n", " ")

    md = [f"# {ata['titulo'] or 'Ata de reunião'}", ""]
    md.append(f"*{L['data']}: {meta['data']} · {L['fonte']}: {meta['fonte']} · {L['dur']}: {meta['duracao']}*")
    extra = {
        "English": ("Partial generation", "Facts", "Risks", "Evidence", "Draft for review"),
        "中文": ("部分生成", "事实", "风险", "证据", "待审核草稿"),
    }.get(lang, ("Geração parcial", "Fatos", "Riscos", "Evidências", "Minuta para revisão"))
    if ata.get("semantic_review_status") == "unreviewed":
        md += ["", f"**{extra[4]}**"]
    if ata.get("generation_status") == "partial":
        md += ["", f"**{extra[0]}**"]
    md += ["", f"## {L['resumo']}", ata["resumo"] or "—", ""]
    for key, label in zip(("fatos", "riscos"), extra[1:3]):
        if ata.get(key):
            md += [f"## {label}", *[f"- {entry}" for entry in ata[key]], ""]
    md.append(f"## {L['topicos']}")
    for t in ata["topicos"] or []:
        md += [f"### {t['titulo']}", t["resumo"], ""]
    if not ata["topicos"]:
        md += ["—", ""]
    md.append(f"## {L['decisoes']}")
    md += [f"- {d}" for d in ata["decisoes"]] or ["—"]
    md += ["", f"## {L['acoes']}"]
    if ata["acoes"]:
        md += [f"| {L['resp']} | {L['tarefa']} | {L['prazo']} |", "|---|---|---|"]
        md += [f"| {esc(a['responsavel']) or L['nd']} | {esc(a['tarefa'])} | {esc(a['prazo']) or L['nd']} |"
               for a in ata["acoes"]]
    else:
        md.append("—")
    md += ["", f"## {L['prox']}"]
    md += [f"- {p}" for p in ata["proximos_passos"]] or ["—"]
    if ata.get("propostas"):
        title = {"English": "Proposals", "中文": "提案"}.get(lang, "Propostas")
        md += ["", f"## {title}"]
        md += [f"- {proposal}" for proposal in ata["propostas"]]
    md += ["", f"## {L['pend']}"]
    md += [f"- {p}" for p in ata["pendencias"]] or ["—"]
    if ata.get("evidence_timestamps"):
        md += ["", f"## {extra[3]}"]
        seen = set()
        for item in ata.get("structured_items", []):
            for cite in item["evidence"]:
                identifier = cite["segment_id"]
                if (identifier, cite["quote"]) in seen:
                    continue
                seen.add((identifier, cite["quote"]))
                bounds = ata["evidence_timestamps"].get(identifier)
                stamp = f" [{bounds[0]:.2f}–{bounds[1]:.2f} s]" if bounds and None not in bounds else ""
                md.append(f"- {identifier}{stamp} — {short_quote(cite['quote'])}")
    return "\n".join(md) + "\n"


# --------------------------------------------------------------------------- GUI
def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    class App:
        def __init__(self, root):
            self.root = root
            self.cfg = load_config()
            self.out_dir = os.path.join(APP_DIR, self.cfg["output_dir"])
            os.makedirs(self.out_dir, exist_ok=True)
            self.ui_q = queue.Queue()
            self.rec = None

            root.title("Meeting Assistant")
            root.geometry("1000x680")
            top = ttk.Frame(root, padding=6)
            top.pack(fill="x")
            self.b_file = ttk.Button(top, text="Abrir áudio…", command=self.on_file)
            self.b_rec = ttk.Button(top, text="● Gravar microfone", command=self.on_rec)
            self.b_stop = ttk.Button(top, text="■ Parar", command=self.on_stop, state="disabled")
            self.b_txt = ttk.Button(top, text="Ata de .txt…", command=self.on_txt)
            for b in (self.b_file, self.b_rec, self.b_stop, self.b_txt):
                b.pack(side="left", padx=3)
            ttk.Label(top, text="  Mic:").pack(side="left")
            self.mic_var = tk.StringVar()
            self.mic_cb = ttk.Combobox(top, textvariable=self.mic_var, width=34, state="readonly")
            self.mic_cb.pack(side="left", padx=3)
            ttk.Label(top, text="  Ata em:").pack(side="left")
            self.lang_var = tk.StringVar(value=self.cfg["ata_language"])
            ttk.Combobox(top, textvariable=self.lang_var, values=list(LABELS), width=10,
                         state="readonly").pack(side="left", padx=3)
            ttk.Button(top, text="Pasta de saída", command=self.open_out).pack(side="right", padx=3)

            self.tabs = ttk.Notebook(root)
            self.tabs.pack(fill="both", expand=True, padx=6)
            self.t_tr = ScrolledText(self.tabs, wrap="word", font=("Consolas", 10))
            self.t_ata = ScrolledText(self.tabs, wrap="word", font=("Segoe UI", 10))
            self.tabs.add(self.t_tr, text="Transcrição")
            self.tabs.add(self.t_ata, text="Ata")

            self.status = tk.StringVar(value="Pronto.")
            ttk.Label(root, textvariable=self.status, anchor="w", padding=6).pack(fill="x")

            self._load_mics()
            threading.Thread(target=lambda: self.set_status(local_minutes_check()[1]), daemon=True).start()
            root.protocol("WM_DELETE_WINDOW", self.on_close)
            root.after(100, self._poll)

        # ---- thread-safe UI
        def set_status(self, msg):
            log.info(msg)
            self.ui_q.put(("status", msg))

        def _poll(self):
            try:
                while True:
                    kind, *args = self.ui_q.get_nowait()
                    if kind == "status":
                        self.status.set(args[0])
                    elif kind == "tr":
                        self.t_tr.insert("end", args[0] + "\n")
                        self.t_tr.see("end")
                    elif kind == "clear":
                        self.t_tr.delete("1.0", "end")
                        self.t_ata.delete("1.0", "end")
                    elif kind == "ata":
                        self.t_ata.delete("1.0", "end")
                        self.t_ata.insert("1.0", args[0])
                        self.tabs.select(self.t_ata)
                    elif kind == "state":
                        self._set_state(args[0])
                    elif kind == "error":
                        messagebox.showerror("Erro", args[0])
                    elif kind == "info":
                        messagebox.showinfo("Meeting Assistant", args[0])
            except queue.Empty:
                pass
            self.root.after(100, self._poll)

        def _set_state(self, st):
            idle = st == "idle"
            for b in (self.b_file, self.b_rec, self.b_txt):
                b.config(state="normal" if idle else "disabled")
            self.b_stop.config(state="normal" if st == "recording" else "disabled")

        def _load_mics(self):
            try:
                devs, default = list_input_devices()
                self.mics = devs
                self.mic_cb["values"] = [f"{i}: {n}" for i, n in devs]
                idx = next((k for k, (i, _) in enumerate(devs) if i == default), 0)
                if devs:
                    self.mic_cb.current(idx)
            except Exception as e:
                self.mics = []
                self.status.set(f"Microfone indisponível: {e}")

        def open_out(self):
            if os.name == "nt":
                os.startfile(self.out_dir)

        # ---- ações
        def on_file(self):
            path = filedialog.askopenfilename(
                title="Áudio da reunião",
                filetypes=[("Áudio/vídeo", "*.mp3 *.wav *.m4a *.mp4 *.ogg *.flac *.aac *.wma *.webm"),
                           ("Todos", "*.*")])
            if path:
                self._run(self._job_file, path)

        def on_txt(self):
            path = filedialog.askopenfilename(title="Transcrição", filetypes=[("Texto", "*.txt")])
            if path:
                self._run(self._job_txt, path)

        def on_rec(self):
            if not self.mics:
                messagebox.showerror("Erro", "Nenhum microfone encontrado.")
                return
            device = int(self.mic_var.get().split(":", 1)[0])
            self._run(self._job_mic, device)

        def on_stop(self):
            if self.rec:
                self.set_status("Parando… processando o restante do áudio.")
                self.rec.stop()
                self.ui_q.put(("state", "busy"))

        def on_close(self):
            if self.rec and not self.rec.stop_ev.is_set():
                if not messagebox.askyesno("Sair", "Gravação em andamento. Sair sem gerar a ata?"):
                    return
                self.rec.stop()
            self.root.destroy()

        def _run(self, fn, arg):
            self.ui_q.put(("clear",))
            self.ui_q.put(("state", "busy"))
            lang = self.lang_var.get()

            def wrapper():
                try:
                    fn(arg, lang)
                except Exception as e:
                    log.error(traceback.format_exc())
                    self.set_status(f"Erro: {e}")
                    self.ui_q.put(("error", f"{e}\n\nDetalhes em {LOG_PATH}"))
                finally:
                    self.rec = None
                    self.ui_q.put(("state", "idle"))

            threading.Thread(target=wrapper, daemon=True).start()

        def _emit(self, seg, f):
            line = seg.line()
            f.write(line + "\n")
            f.flush()
            self.ui_q.put(("tr", line))
            return line

        # ---- jobs
        def _job_file(self, path, lang):
            from faster_whisper import decode_audio

            base = os.path.join(self.out_dir, f"{safe_name(os.path.splitext(os.path.basename(path))[0])}_{stamp()}")
            self.set_status("Decodificando áudio…")
            audio = decode_audio(path, sampling_rate=SR)
            dur = len(audio) / SR
            chunks = split_speech(audio, self.cfg["file_max_chunk_s"])
            tr = Transcriber(self.cfg, self.set_status)
            lines = []
            try:
                with open(base + "_transcricao.txt", "w", encoding="utf-8") as f:
                    for i, (s, e) in enumerate(chunks, 1):
                        self.set_status(f"Transcrevendo ({tr.device}) trecho {i}/{len(chunks)} — "
                                        f"{hms(e / SR)} de {hms(dur)}")
                        for seg in tr.transcribe_chunk(audio[s:e], s / SR):
                            lines.append(self._emit(seg, f))
            finally:
                tr.close()
                del tr
                gc.collect()
            self._finish(lines, lang, base, os.path.basename(path), dur)

        def _job_mic(self, device, lang):
            base = os.path.join(self.out_dir, f"reuniao_{stamp()}")
            tr = Transcriber(self.cfg, self.set_status)
            chunk_q = queue.Queue()
            lines = []
            try:
                self.rec = MicRecorder(device, chunk_q.put, self.cfg, base + "_gravacao.wav")
                self.rec.start()
                self.ui_q.put(("state", "recording"))
                self.set_status(f"Gravando… (Whisper em {tr.device}). Clique em Parar para gerar a ata.")
                with open(base + "_transcricao.txt", "w", encoding="utf-8") as f:
                    while True:
                        item = chunk_q.get()
                        if item is None:
                            break
                        audio, off = item
                        backlog = chunk_q.qsize()
                        if backlog > 2:
                            self.set_status(f"Gravando… (fila de transcrição: {backlog} trechos)")
                        for seg in tr.transcribe_chunk(audio, off):
                            lines.append(self._emit(seg, f))
                dur = self.rec.emitted / SR
            finally:
                if self.rec:
                    self.rec.stop()
                tr.close()
                del tr
                gc.collect()
            self._finish(lines, lang, base, "microfone", dur)

        def _job_txt(self, path, lang):
            with open(path, encoding="utf-8") as f:
                lines = [ln.rstrip("\n") for ln in f if ln.strip()]
            for ln in lines:
                self.ui_q.put(("tr", ln))
            m = re.match(r"\[(\d+):(\d+):(\d+)\]", lines[-1]) if lines else None
            dur = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) if m else 0
            base = os.path.splitext(path)[0].removesuffix("_transcricao") + f"_ata_{stamp()}"
            self._finish(lines, lang, base, os.path.basename(path), dur, save_tr=False)

        def _finish(self, lines, lang, base, fonte, dur, save_tr=True):
            if not lines:
                self.set_status("Nenhuma fala reconhecida.")
                self.ui_q.put(("info", "Nenhuma fala reconhecida no áudio."))
                return
            ok, msg = local_minutes_check()
            if not ok:
                self.set_status(msg)
                self.ui_q.put(("error", f"Transcrição salva em:\n{base}_transcricao.txt\n\n"
                                        f"Ata não gerada: {msg}\nDepois use 'Ata de .txt…'."))
                return
            ata = generate_ata(lines, self.cfg, lang, self.set_status)
            meta = {"data": datetime.datetime.now().strftime("%d/%m/%Y %H:%M"),
                    "fonte": fonte, "duracao": hms(dur)}
            md = render_md(ata, lang, meta)
            with open(base + "_ata.md", "w", encoding="utf-8") as f:
                f.write(md)
            with open(base + "_ata.json", "w", encoding="utf-8") as f:
                json.dump({"meta": meta, **ata}, f, ensure_ascii=False, indent=2)
            self.ui_q.put(("ata", md))
            self.set_status(f"Concluído. Arquivos em {self.out_dir}")

    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista" if os.name == "nt" else "clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
