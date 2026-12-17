# MOVER local MVP integration

This is a development integration in Leonardo's FastAPI application. Target base `fc7d567` on the local `feature/mover-mvp-integration` branch. The read-only source baseline is MOVER `a350fbf` on `stage/03-speaker-diarization`. The repositories have separate remotes and Git histories. No integration change was made to the research application. The research roadmap and its approval gates still apply to formal research validation.

## Implemented flow

The existing upload, microphone, transcript import, history, regeneration and export routes remain the entry points. The upload pipeline uses separate child processes for M02 and Nemotron, and a managed loopback llama-server for Qwen. A shared exclusive MOVER slot prevents concurrent registered GPU work. Each GPU stage starts after the previous child exits, checks the device-free VRAM, host available RAM and disk, and records device-level behavior before and after. The subprocess supervisor uses a deadline, cancellation, cleanup and private logs. When available, it invokes Windows process-tree termination for a live child; the receipt attests root process exit and sampled telemetry. The in-process API preparation uses Leonardo's existing single-job guard.

Unaffiliated legacy TXT imports retain their literal content with import IDs and no inferred speakers. The authoritative final audio path uses one verified 16 kHz mono PCM16 timeline. Upload containers outside the MOVER parser's native WAV/MP3/M4A set use the existing FFmpeg normalization helper before W04. This compatibility path depends on the local FFmpeg decoder. The sidecar retains original and normalized text, source and PCM hashes, word/segment timestamps, language spans, and flat anonymous labels with abstentions. Raw RTTM, its exact EOF corrections and ASR diagnostics are retained separately. The first-person owner path needs both a literal commitment and a uniquely assigned anonymous speaker. Unknown owners and deadlines are null in JSON.

Microphone capture retains Leonardo's existing recorder and provisional decoder. Provisional decoding is isolated in a child process so the authoritative pass starts after it exits. Windows capture still requires `sounddevice`. The installed MOVER environments lack that dependency. Upload and transcript entry points need no microphone dependency.

Minutes use a compact evidence projection derived from consecutive W04 units. It retains all original source segment IDs, including after map and reduction passes. Qwen's own `/apply-template` and `/tokenize` measure prompt cost with output reservation. The initial context is 8,192 tokens with 1,024 reserved for output plus 64 safety tokens. The map input target is 2,500 tokens, temperature is 0.1, and the current grouped output requires one cited summary and bounds the other categories. The final limit and lexical grounding can omit legitimate information. Syntax/schema failures and length stops fail the job, while unsupported individual fields and claims in structurally valid replies are tracked explicitly. When a quote crosses W04 projection boundaries, only a unique literal match intersecting the cited span can be split into verified fragments. Neither literal evidence nor successful generation establishes correct semantic classification. Validation rejects unsupported spans or leaves unknown fields null. Confirmed decisions, proposals and open questions have separate output categories. The Markdown/JSON compatibility layer preserves the legacy ATA fields, with structured items and the evidence-to-source ID map added to JSON.

## Exact local bindings

| Component | Selected source and runtime |
| --- | --- |
| ASR | `dropbox-dash/faster-whisper-large-v3-turbo` at `0c94664816ec82be77b20e824c8e8675995b0029`, M02 CUDA `int8_float16`. `models/whisper-large-v3-turbo/model.bin` SHA-256 `e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da`. The worker uses the existing trilingual experimental W04 defaults (4 s window, 1 s hop, 0.5 confidence, 1 s context padding, pinned Faster-Whisper VAD, beam 5, temperature zero and word timestamps). Uncertain spans use multilingual decoding. Existing OpenCC t2s normalization keeps source text recoverable. |
| Diarization | NVIDIA Nemotron 3 Diarization Q8_0 at acquisition revision `52a432672732425e4c19765b9fec9b5810e6f4ba`. Runtime index revision `f667ed73aee57d40cc39428eb768b4fd87a0a29e` identifies the same GGUF bytes. `models/stage03/quarantine/L04b/Nemotron-3-Diarization.q8_0.gguf` SHA-256 `08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1`. NeMo-Speech.cpp v0.3.1 Windows Vulkan executable SHA-256 `f2b71b531a9b639ebb80e7e6009769bd363baf0a2905c16afd5019cd3a5d3c29`. Uses the frozen `diarize PCM --model GGUF --device vulkan:0 --format rttm --output RTTM` invocation, estimated speakers, and up to 10 ms audited terminal-frame correction. |
| Intelligence | `Qwen/Qwen3-4B-GGUF` at `bc640142c66e1fdd12af0bd68f40445458f3869b`, `models/stage04/qwen3-4b/Qwen3-4B-Q4_K_M.gguf` SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`. `tools/stage04/llama-b9000-vulkan-x64/llama-server.exe` SHA-256 `eaa37a9f56f53649447113d5aac49d50c61436b9db6b4ad829d3786fad54784c`. Uses loopback, offline mode, one slot, 4 threads, Vulkan0, full layer offload checked from startup logs, no thinking and a structured JSON grammar. The legacy Instruct-2507 model is excluded. |

Artifact paths above are relative to the configured MOVER root. The bridge checks the MOVER frozen L04b selection digest `5fbfdcf9a814530b19956778fd91a388d936b810416e2104617bf8660ab848df` and Stage 04 Vulkan manifest digest `87817477e6ef45fd9de37f30bf9e57289f051fa30e082d95884085ef45194a49`. It verifies the bound runtime assets and checkpoints without acquisition. GPU gates are 2 GiB free for Whisper and Nemotron and 7 GiB for Qwen, plus 8 GiB available host RAM and 5 GiB free disk. Windows host available RAM and device memory are sampled. Device memory is not process VRAM.

The smoke interpreter reported Faster-Whisper 1.2.1, CTranslate2 4.9.0, PyAV 18.1.0, OpenCC 1.4.2, FastAPI 0.115.12 and Uvicorn 0.34.2. The approved short and multilingual WAV tests exercised this environment. Other upload container combinations and microphone hardware are not covered by those receipts.

## Launch and checks

```powershell
# from this repository's folder; MOVER_ROOT may also come from config.json "mover_root"
$env:MOVER_ROOT = (Resolve-Path ..\MeetingAssistant).Path
& "$env:MOVER_ROOT\.venv-diarization\Scripts\python.exe" -B .\web.py
```

The default address is [127.0.0.1:8765](http://127.0.0.1:8765/). `run_web.bat` starts the same web entry point without installing from `requirements.txt`. The 4 GB compatibility note from the original implementation does not apply to these stages.

Model-free tests use the existing Python environment:

```powershell
& "$env:MOVER_ROOT\.venv-diarization\Scripts\python.exe" -B -m unittest discover -s tests -v
```

The bounded runner `smoke_mvp.py` derives exact PCM frame ranges from the already registered development sessions and goes through the FastAPI upload and history routes. It creates an exclusive ignored output directory so prior smoke artifacts remain intact. Use a named, separately authorized condition when extending evidence.


## Development smoke evidence

Earlier build conditions are retained in `atas/_mvp_smoke/`. Two attempts at the same 11.92-second AMI interval stopped on token-cap truncation and invalid owner/deadline fields, respectively. A typed action schema and a compact evidence projection completed the next short attempt. At two minutes and one Portuguese minute, the model first cited literal phrases spanning multiple W04 evidence blocks. The corrected verifier split exact spans against the cited unit and nearby units. The Portuguese run withheld two claims which lacked exact evidence.

| Audio smoke | Audio | Total wall | ASR / diarization / Qwen stage wall | Attributed speakers | Unassigned rows | Accepted items |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| AMI ES2002a short | 11.92 s | 19.59 s | 7.42 / 0.50 / 8.05 s | 1 | 0 of 36 | 3 |
| AMI ES2002a multi, English | 120 s | 66.67 s | 44.95 / 2.22 / 16.12 s | 4 | 21 of 178 | 6 |
| C-ORAL bpubmn05, Portuguese | 60 s | 47.11 s | 25.42 / 1.28 / 16.92 s | 2 | 17 of 131 | 4 |
| AISHELL-4 20200706_L_R001S01C01, Mandarin | 60 s | 43.88 s | 26.88 / 1.30 / 12.08 s | 7 | 5 of 57 | 6 |

All four retained the original and normalized ASR text and the timestamped stage IDs. Multi and Portuguese reported incomplete text assembly (one and four untimed items). Mandarin output included both `pt` and `zh` tags, so these runs do not establish language-ID quality. In these earlier smoke outputs every accepted item was a proposal. No summary or action, owner, or deadline accuracy is inferred from them. This outcome drove the grouped minutes schema, which requires a dedicated cited summary and separately represents each other semantic type.

The maximum sampled device-wide use in these four cases was 2,624 MiB for Whisper, 1,474 MiB for Nemotron and 5,158 MiB for Qwen. The lowest sampled available host RAM was 46,061,232,128 bytes. Whisper's highest sampled process working set among them was 1,599.28 MiB. The teardown receipts confirm child exit, and Qwen returned to 1,233–1,293 MiB of total device use. Nemotron's shortest run was below the 1 s polling interval, so the sampled value can miss its true peak. These are runtime observations on the A2000, with no 4 GB suitability inference.

### Delivered grouped minutes contract

| Case | Result | Wall |
| --- | --- | ---: |
| 11.92 s AMI short upload with grouped schema | End-to-end completed. One cited summary and one question. 36 timestamped units, one anonymous speaker and zero unassigned units. | 18.58 s |
| Portuguese saved transcript | Regeneration completed with a cited summary. ASR and diarization reused. | 7.80 s |
| Mandarin saved transcript | Regeneration completed with a cited summary. ASR and diarization reused. | 7.30 s |
| ES2002a full 21.21 min | ASR and diarization completed. The earlier minutes format hit 1,024 output tokens and was rejected. | 520.55 s including rejected minutes |
| ES2002a full saved transcript, grouped schema | Regeneration completed with a cited summary, two topics and one question. Eight map calls and one reduction call. Two ungrounded intermediate items were withheld. | 66.39 s minutes-only |
| Synthetic TXT, explicit commitment instruction | One cited summary, one action and one unresolved question. The explicit owner and the literal relative deadline were retained. No acoustic processing. | 9.28 s |

On the full meeting, W04 took 469.53 s and Nemotron 20.95 s. The transcript preserved 2,343 available rows including untimed material, with four assigned speaker IDs, 471 unassigned rows and 302 overlap/transition abstentions. The diarizer emitted 374 intervals and one audited terminal-frame correction. W04 reported incomplete assembly. Whisper's observed process working-set peak was 1,649.56 MiB. Device-wide samples peaked at 2,917 MiB in long ASR, 1,408 MiB in long diarization and 5,123 MiB in the successful long minutes pass. The lowest observed available host RAM in that pass was 42,913,873,920 bytes. All model root children exited. The long grouped minutes pass used 21,366 prompt and 2,435 generated tokens in aggregate. These chained receipts are separate measured scopes. No full-length single upload was repeated just to combine them.

The first synthetic TXT pass misclassified a commitment as a decision. A targeted instruction sent the same commitment to the action field and preserved the explicit owner and relative deadline. That corrected response omitted a separate decision from the fixture. This illustrates that schema validity and deterministic citation checks do not establish recall or verified semantic classification. The real development outputs above contain no accepted actions. The final instruction was narrowly verified on the synthetic action fixture. The grouped-schema audio smokes preceded that instruction refinement.

Eleven targeted tests passed for alignment, speech uncertainty, null and relative fields, strict JSON, literal evidence, cutoff budgets, child cleanup, proposal separation and legacy FastAPI import/history/download. JavaScript syntax and the actual Edge upload page with Vulkan status were checked. Ruff passed on the MVP modules and tests. Original input hashes and transcript preservation were verified. No protected references, datasets outside the registered development sample scope, held-out evaluation, external services, installs or model acquisition were used.

## Remaining work

- **Small dependency and device validation.** Authorize access to a compatible Windows x64 `sounddevice` wheel for the chosen isolated interpreter, then test start, stop, cancellation and the final authoritative pass with an actual input device. It was missing from all inspected interpreters. No acoustic microphone run is claimed.
- **Bounded quality work.** In a separately scoped acceptance pass, check simultaneous decision and action coverage, ambiguous speech, trilingual detection and unfamiliar audio containers. The real smokes are mechanics evidence rather than accuracy certification.
- **Deployment and independence.** The A2000 is the only GPU covered here. Older 4 GB packaging, corporate/model rights and the original Stage 03/04 research closure still require their own evidence. Review and merge or push this target branch only after explicit operator approval.

Private metadata receipts, PCM, logs and results remain in the ignored `atas/_mvp_smoke/` tree. Do not copy or upload the contents as part of Git publication.
