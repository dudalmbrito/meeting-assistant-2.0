"""Runtime-only helpers extracted unchanged from the tested E11-D transport and preflight."""

import json
import re
import time
from pathlib import Path
from mover_mvp import CONTEXT, HEADROOM, MAX_CALLS, RESERVED, source_root
from mover_minutes import OutputLimit, SYNTHESIS
from mover_representation import digest


CONDITIONS = {
    "E02-B": "EMB01",
    "E06-B": "EMB01",
    "E07": "NLI01",
    "E08-A": "LLM02",
    "E08-B": "LLM03",
    "E08-C": "LLM04",
}


MODELS = {
    "EMB01": ("EMB01-bge-m3", "BAAI/bge-m3", "mit"),
    "NLI01": ("NLI01-mdeberta", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", "mit"),
    "LLM02": ("LLM02", "Qwen/Qwen3.5-4B", "apache-2.0"),
    "LLM03": ("LLM03", "Qwen/Qwen3.5-9B", "apache-2.0"),
    "LLM04": ("LLM04", "mistralai/Ministral-3-8B-Instruct-2512", "apache-2.0"),
}


CONFIG_FILES = {"config.json", "tokenizer_config.json"}


TOKENIZER_FILES = {
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "spm.model",
    "sentencepiece.model",
}


WEIGHTS = ("model.safetensors", "pytorch_model.bin")


ARCH = {"LLM02": {"qwen35"}, "LLM03": {"qwen35"}, "LLM04": {"mistral3", "llama"}}


PENDING = (".incomplete", ".part", ".partial", ".tmp", ".aria2", ".crdownload", ".lock")


def safe_child(root, relative):
    supplied = Path(relative)
    if supplied.is_absolute() or supplied.drive or ".." in supplied.parts:
        raise ValueError(f"Invalid local path {relative!r}")
    current = root
    for name in supplied.parts:
        current = current / name
        if current.is_symlink() or current.is_junction():
            raise ValueError(f"Reparse point in input path: {relative!r}")
    return current


def entries(root):
    for path in root.iterdir():
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Reparse point in artifact directory: {path.name}")
        yield path
        if path.is_dir():
            yield from entries(path)


def model_layout(model_id, names):
    names = set(names)
    if model_id in ARCH:
        matches = [
            name
            for name in names
            if name.lower().endswith(".gguf") and "q4_k_m" in name.lower()
        ]
        if len(matches) != 1:
            raise ValueError("Bind exactly one complete Q4_K_M GGUF.")
        if (
            model_id == "LLM04"
            and matches[0] != "mistralai_Ministral-3-8B-Instruct-2512-Q4_K_M.gguf"
        ):
            raise ValueError("LLM04 requires the corrected filename.")
        return matches[0]
    if not CONFIG_FILES <= names or not names.intersection(TOKENIZER_FILES):
        raise ValueError("Missing bound model config or tokenizer files.")
    for name in WEIGHTS:
        if name in names:
            return name
    raise ValueError(
        "The unsharded model.safetensors or pytorch_model.bin is required."
    )


def load_ready(path, experiment):
    receipt = json.loads(path.read_bytes())
    condition = receipt["conditions"][experiment]
    if (
        receipt["schema"] != "mover-batch02-preflight-v1"
        or not condition["ready"]
        or condition["model"] != CONDITIONS[experiment]
    ):
        raise ValueError("Batch 02 condition has no ready preflight.")
    record = receipt["models"][condition["model"]]
    root = source_root()
    expected = root / "models/batch02" / MODELS[condition["model"]][0]
    if Path(record["root"]) != expected:
        raise ValueError("Preflight is for a different model directory.")
    if model_layout(condition["model"], record["files"]) != record["weight"]:
        raise ValueError("Preflight weight binding mismatch.")
    runtime = record.get("runtime")
    paths = [(expected, record["files"])]
    if runtime:
        runtime_root = safe_child(root, runtime["directory"])
        if str(runtime_root) != runtime["root"] or not runtime_root.is_relative_to(
            root / "tools/batch02"
        ):
            raise ValueError("Preflight runtime path mismatch.")
        paths.append((runtime_root, runtime["files"]))
    for folder, files in paths:
        if any(item.name.lower().endswith(PENDING) for item in entries(folder)):
            raise ValueError("Download marker appeared after preflight.")
        for name, expected_stat in files.items():
            stat = safe_child(folder, name).stat()
            if (stat.st_size, stat.st_mtime_ns) != (
                expected_stat["bytes"],
                expected_stat["mtime_ns"],
            ):
                raise ValueError(f"Artifact changed since preflight: {name}")
    return record


def model_binding(record):
    """Stable identity of a preflighted model and its runtime."""
    runtime = record["runtime"]
    return {
        "weight": record["weight"],
        "weight_sha256": record["files"][record["weight"]]["sha256"],
        "repository": record["publisher"]["repository"],
        "revision": record["publisher"]["revision"],
        "native_template_sha256": record["native_template_sha256"],
        "runtime": "llama.cpp b12464 Vulkan",
        "runtime_revision": runtime["revision"],
        "runtime_files_sha256": digest(
            {name: item["sha256"] for name, item in runtime["files"].items()}
        ),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


class RecordedServer:
    def __init__(self, server, work):
        self.server = server
        self.work = work
        self.stage = "phase02-downstream"
        self.calls = []

    def tokens(self, messages):
        return self.server.tokens(messages)

    def generate(self, messages, schema):
        tokens = self.tokens(messages)
        if tokens > CONTEXT - HEADROOM - RESERVED or len(self.calls) >= MAX_CALLS:
            raise ValueError("Experimental context or call budget exceeded.")
        call = {
            "stage": self.stage,
            "prompt_tokens": tokens,
            "context_fraction": tokens / CONTEXT,
        }
        self.calls.append(call)
        tick = time.monotonic()
        try:
            text, usage = self.server.generate(messages, schema)
            call.update(finish="stop", usage=usage)
            (self.work / f"response-{len(self.calls):03d}.txt").write_text(
                text, encoding="utf-8"
            )
            return text, usage
        except OutputLimit as error:
            call.update(finish="length", usage=error.usage)
            (self.work / f"response-{len(self.calls):03d}.txt").write_text(
                error.content, encoding="utf-8"
            )
            raise
        finally:
            call["wall_seconds"] = time.monotonic() - tick
            write_json(self.work / "calls.json", self.calls)


class SingleContextError(ValueError):
    """The single call failed. Splitting it would change the condition."""


def request_digest(messages, schema, output_cap):
    return digest({"messages": messages, "schema": schema, "max_tokens": output_cap})


class ConditionServer(RecordedServer):
    """Adds the seed and output cap at the transport boundary and records both."""

    def __init__(self, server, work, *, seed, output_cap, single):
        super().__init__(server, work)
        self.seed = seed
        self.output_cap = output_cap
        self.single = single
        self.extractions = 0
        self.cap = RESERVED
        transport = server.call

        def call(path, body=None, timeout=300):
            if path == "/v1/chat/completions":
                body = {**body, "seed": self.seed, "max_tokens": self.cap}
            return transport(path, body, timeout)

        server.call = call

    def generate(self, messages, schema):
        extraction = "items" in schema["properties"]
        self.stage = "extraction" if extraction else "synthesis"
        self.cap = self.output_cap if extraction else RESERVED
        if self.single and extraction:
            self.extractions += 1
            if self.extractions > 1:
                raise SingleContextError("A second extraction would split the context.")
            if self.tokens(messages) > CONTEXT - HEADROOM - self.cap:
                raise SingleContextError("Input exceeds the single-context budget.")
        before = len(self.calls)
        try:
            return super().generate(messages, schema)
        except OutputLimit as error:
            if self.single and extraction:
                raise SingleContextError(
                    "The single call hit its output cap."
                ) from error
            raise
        finally:
            for call in self.calls[before:]:
                call.update(
                    seed=self.seed,
                    max_tokens=self.cap,
                    request_sha256=request_digest(messages, schema, self.cap),
                )
            write_json(self.work / "calls.json", self.calls)


OVERVIEW = (
    "Write a concise overview from the supplied ledger in the same language. Preserve actor and event links "
    "and relative timing. Separate reported events, proposals and confirmed decisions. Describe uncertainty. "
    "Do not resolve contradictory findings, add claims, or treat meeting schedules as action deadlines. "
    "Cite only ledger refs. Aim for at most 160 words."
)


class BudgetServer(ConditionServer):
    def __init__(self, actual, work, seed, cap, expected):
        super().__init__(actual, work, seed=seed, output_cap=cap, single=False)
        self.expected = iter(expected)

    def tokens(self, messages):
        return self.server.tokens(messages)

    def generate(self, messages, schema):
        plan = next(self.expected, None)
        if (
            plan is None
            or request_digest(messages, schema, self.output_cap) != plan["sha256"]
        ):
            raise ValueError("Call is outside the sealed equal-capacity plan.")
        if self.tokens(messages) != plan["prompt_tokens"]:
            raise ValueError(
                "Runtime tokenizer differs from the frozen native token count."
            )
        try:
            return super().generate(messages, schema)
        except OutputLimit as exc:
            raise ValueError(
                "Equal-capacity extraction hit its fixed completion cap."
            ) from exc

    def overview(self, ledger):
        class OverviewOnly:
            def generate(_, messages, schema):
                return ConditionServer.generate(self, messages, schema)

        return overview_from_ledger(OverviewOnly(), ledger)


# The overview sometimes copies ledger numbers into its prose: "(ref:1, ref:2)".
REF_MARK = re.compile(
    r"\s*[(\[（【]\s*refs?\b[\s.:：]*\d(?:[\d\s,;.:：、–-]|refs?\b|\be\b|\band\b|和)*[)\]）】]",
    re.IGNORECASE,
)


def overview_from_ledger(server, ledger):
    data = [
        {"ref": index, "text": item["text"], "category": item["category"]}
        for index, item in enumerate(ledger, 1)
    ]
    messages = [
        {"role": "system", "content": OVERVIEW},
        {
            "role": "user",
            "content": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
        },
    ]
    raw, _ = server.generate(messages, SYNTHESIS)
    result = json.loads(raw)
    refs = result["refs"]
    for key in ("summary", "title"):
        if isinstance(result[key], str):
            result[key] = REF_MARK.sub("", result[key])
    if (
        not isinstance(result["summary"], str)
        or not result["summary"].strip()
        or not isinstance(result["title"], str)
        or not result["title"].strip()
        or not isinstance(refs, list)
        or not refs
        or any(type(ref) is not int or not 1 <= ref <= len(ledger) for ref in refs)
    ):
        raise ValueError("Malformed or unbound overview.")
    return {
        "category": "summary",
        "text": result["summary"],
        "owner": None,
        "deadline": None,
        "evidence": [cite for ref in refs for cite in ledger[ref - 1]["evidence"]],
    }, result["title"]
