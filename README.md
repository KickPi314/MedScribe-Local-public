# MedScribe Local

[![tests](https://github.com/KickPi314/medscribe-local-public/actions/workflows/tests.yml/badge.svg)](https://github.com/KickPi314/medscribe-local-public/actions/workflows/tests.yml)

MedScribe Local reads a pediatrician's handwritten prescription slips and turns them into structured fields (patient ID, date, vitals, complaints, diagnosis, investigations, prescription lines) that a person then checks. I'm building it with a pediatrician in my hometown in India. Everything runs on the clinic's own machine with a local vision model, so patient data never leaves the device.

**Where it's at:** the extraction pipeline and the eval harness work, and there's a terminal UI over them. Matching drug names against the clinic's drug list, a review UI and export are still to be implemented. This is also only one of the two stages we're working on. The other is a Gujarati-to-English speech-to-text transcriber, which is still in its early-early stages and isn't in this repo.

> Quick note: this is the public copy of a private working repo, scrubbed before I put it up. Patient scans, ground truth, model outputs, my build notes and the clinic's letterhead aren't here, apart from two slips in the demo with the patient's and clinic's details blacked out, shared with the doctor's consent. Identifying details in comments and prompt examples (patient names and IDs, real visit dates, the doctor's name and registration numbers) were swapped for placeholders. Every number below was measured in the private repo on real slips.

## What does it do?

It works in stages:

- **OpenCV preprocessing** lifts the blue/purple ballpoint ink off the pink pre-printed letterhead, deskews, applies CLAHE and binarizes.
- **A template segmenter** finds the printed letterhead and cuts each page into 7 fixed regions from config, then splits the prescription block into one crop per line.
- **Qwen3-VL running in Ollama** (`qwen3-vl:4b`) reads each region with a narrow, single-purpose prompt.
- **A strict parser** withholds a value (leaves it empty, with a reason) instead of guessing when the reply is malformed, unparseable or implausible.
- **Two separate passes** read every region with two differently worded prompts and record whether they agree.
- **An eval harness** scores all of this against ground truth the doctor verified, from real scans.

The output is a draft for a person to verify. The tool only transcribes; it doesn't advise, diagnose, correct or interpret anything.

## How does the pipeline work?

```
scan (PDF or image)
  │
  ▼
src/preprocess   separate the ink from the pink letterhead → deskew → CLAHE → binarize
  │              → crop header/footer bands
  ▼
src/segment      template-match the printed letterhead to fix page coordinates, then crop
  │              7 regions: header_strip, date_row, vitals_column, complaints_block,
  │              diagnosis_line, investigations_margin, prescription_block (split into lines)
  ▼
src/extract      one narrow prompt per region → qwen3-vl:4b via Ollama on 127.0.0.1
  │              → strict parser that withholds a value instead of guessing
  │              → each region read twice (pass A / pass B) → per-field agreement
  │              → replies cached by (crop hash, region, model, prompt version)
  ▼
src/eval         exact match, character error rate, two-pass agreement and inference
                 timing against ground truth the doctor verified
```

Every preprocessing step can be switched on or off in config, and each stage can dump its intermediate images to disk so you can look at them by eye (which is how I've found most of the bugs). Region boxes, model name, prompts, sampling options and plausibility ranges all live in `config/*.toml`, not in code, and most values have a comment saying how I measured them or why I picked them.

Phone photos of a slip held in the hand were the hardest case for anchoring. The paper bends, so the letterhead can sit at a different angle from the rest of the page, and a photo's dpi metadata doesn't predict its scale. When the ordinary deskew doesn't give a letterhead frame that checks out, [`src/segment/rotation.py`](src/segment/rotation.py) measures the letterhead's own angle (by matching both anchor templates over a range of rotations), re-runs preprocessing at that angle and anchors the page again. Either way, a frame is only used if two printed landmarks it wasn't built from (the vitals labels and the footer) land where it predicts. Otherwise the page is refused, so no crop of an unknown part of the page reaches the model. `[rotation_recovery]` in `config/segment.toml` documents the method and the alternatives I tried and dropped.

## How well does it work?

Measured on **7 real slips**, which is every slip I have so far. At this size one page moves most numbers by about 14 points, so treat these as a baseline, not a verdict on the approach. `qwen3-vl:4b` on Ollama 0.40.14, pass A (the primary prompt), exact match against ground truth:

| Region | Exact match |
|---|---|
| vitals (weight, temperature, SpO2, heart rate, ...) | **38/42** |
| header (patient ID, name) | 4/14 |
| date | 1/7 |
| diagnosis | 3/14 |
| complaints | 0/7 |
| investigations | 0/7 |
| prescription lines | 5/44 |

- **Two-pass agreement:** 87/247 fields. Both passes can agree on the same wrong value, so agreement is a signal for review, not a confidence score.
- **Speed:** about 1.3 s per model call (median, warm) and about 30 s of model time per page, on an RTX 4060 laptop GPU. The clinic's machine is CPU-only, so it will be several times slower there.
- **Flag precision/recall** (spec §8) is to be implemented. It needs the `flagged` field state that Phase 5 adds.

And don't get me wrong, this is nowhere near done. The vitals work, but the free-text regions, the header, and speed on the clinic's CPU-only machine are all still open problems. On hard handwriting a 4B model swaps in real drug names that aren't on the slip (`amoxil` came back as `amoxicillin`). The scorer counts those as wrong, and catching them is the job of the next phase, which checks drug names against the clinic's own drug list.

## Why is it built this way?

**Withhold, don't guess.** [`src/extract/parse.py`](src/extract/parse.py) re-derives every value from the raw reply. If a value isn't valid JSON, can't be reduced to a number, or falls outside the field's plausible range, it's stored as `null` with a reason, never repaired. One example: the model once read a printed `%` as a digit and gave back an SpO2 of 100.1. Rounding that to 100 would look right and still be made up, so it gets withheld. Lists are all-or-nothing, because three out of four complaints looks exactly like a complete list.

**Two passes, no winner.** [`src/extract/agreement.py`](src/extract/agreement.py) records whether the two readings agree and deliberately has no "final value". Picking between them is the reviewer's job, not the code's.

**Check the labels, not just the model.** Several fields first scored near zero, and it turned out the ground truth was wrong, not the model. The doctor had written patient IDs inside the transcription template's `(e.g. ...)` slot, so they got transcribed as empty. Circled durations had been recorded as missing. And one slip wrote a duration in hours, so the schema went from `duration_days` to `duration` + `duration_unit`, and a missing unit is stored as unknown instead of assumed to be days.

**What an Ollama update broke.** Ollama auto-updated itself (0.32.6 to 0.40.14) and the JSON output broke with zero code changes. The model started writing a hidden reasoning block that ate the whole token budget. An empty-reasoning prefill fixed it, and vitals still scored 38/42 afterwards, but only 40 of 158 raw replies matched the old runtime byte for byte. So I treat the runtime version as part of the experiment. Replies are cached by crop hash, region, model and prompt version, so every number can be replayed and runtime changes show up as diffs.

**Zero network.** The only connection the client makes is to Ollama on loopback (`127.0.0.1`). `config/extract.toml` holds an allowlist of loopback hosts, and loading the config fails if `[ollama].host` is anything else (tested in [`tests/`](tests/)). The Ollama client uses only the standard library (`urllib`), and dependencies are kept to NumPy, OpenCV and PyMuPDF, so the dependency tree stays small enough to actually audit for outbound calls. The model gets downloaded once, during setup, and that's it.

## What's in here?

```
src/preprocess/          Phase 1: ingest (PDF rasterizing via PyMuPDF), preprocessing steps, intermediate dumps
src/segment/             Phase 2: letterhead anchoring (incl. tilted phone photos), region geometry, line splitting
src/extract/             Phases 3-4: Ollama client, prompts, parser, result cache, two-pass agreement
src/eval/                eval harness: fixture format and loader, segmentation, vitals and per-region metrics
src/tui/                 terminal UI over phases 1-4 (python -m src.tui)
config/preprocess.toml   preprocessing steps and parameters
config/segment.toml      anchor templates and region boxes (in letterhead-anchored units)
config/extract.toml      model, Ollama host (loopback only), prompts, sampling, field rules
config/eval.toml         fixture location and scoring rules
tests/                   unit and headless TUI tests on the demo data (no scans, no Ollama)
medscribe-local-spec.md  requirements and architecture
```

## What's done and what's next?

The build follows the phases in [`medscribe-local-spec.md`](medscribe-local-spec.md) §9.

| Phase | Scope | Status |
|---|---|---|
| 1 | Preprocessing pipeline, intermediate-image dump, eval harness skeleton | Done |
| 2 | Region segmentation from a config-driven template | Done |
| 3 | Single-region VLM extraction (vitals), measured against ground truth | Done |
| 4 | Remaining regions and two-pass agreement | Done |
| – | Terminal UI over phases 1-4 | Done (try it with `--demo`, [below](#how-do-i-try-it)) |
| 5 | Formulary, validation and flagging | To be implemented; waiting on the clinic's drug list |
| 6 | Review UI | To be implemented |
| 7 | Export and audit log | To be implemented |
| 8 | Packaging and setup documentation | To be implemented |

## How do I try it?

You need Python 3.12 or newer. You don't need scans, Ollama or a GPU: the demo brings its own pages and cached replies.

Windows PowerShell:

```powershell
git clone https://github.com/KickPi314/MedScribe-Local-public.git
```
```powershell
cd MedScribe-Local-public
```
```powershell
py -3 -m venv .venv
```
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
```powershell
.venv\Scripts\python.exe -m src.tui --demo
```
macOS / Linux:

```bash
git clone https://github.com/KickPi314/MedScribe-Local-public.git
```
```bash
cd MedScribe-Local-public
```
```bash
python3 -m venv .venv
```
```bash
.venv/bin/python -m pip install -r requirements.txt
```
```bash
.venv/bin/python -m src.tui --demo
```
On Windows, use `.venv\Scripts\python.exe` as written, not a bare `python`, which can be a different interpreter without the dependencies.

The demo opens a terminal UI on eight pages, built in a temporary folder that's deleted when you quit. The first two are real slips with the patient's and clinic's details blacked out, shared with the doctor's consent, and the rest are made up, with placeholders like "Synthetic Patient One" for every name, ID and value. Keys: `Enter` opens a page, `i` / `f` / `o` show the slip crop beside its fields, the full page with its region boxes, or open either in your image viewer, `v` shows the raw model replies, `e` runs the eval, `r` opens the run screen, `Esc` goes back, and `q` quits.

The slip images show inline in terminals that can draw images: Windows Terminal 1.22 or newer, iTerm2, kitty, WezTerm and other Sixel terminals. Elsewhere (the macOS Terminal app, VS Code's terminal) the screen says so, and `o` opens the image in your image viewer instead.

## What about patient data?

Real scans and everything made from them are patient data and stay on the clinic's machine. These paths are gitignored and must never be committed:

- `samples/`: the input scans
- `data/fixtures/`: ground truth, which also records source file paths
- `data/dumps/`: preprocessing intermediates
- `data/segments/`: region and line crops
- `data/out/`: model replies, the extraction cache, per-page results and metrics

`config/templates/` is gitignored in this copy too. The private repo's history is not part of this copy, and the tests here use only the demo data (synthetic pages plus the two redacted slips): the test setup fails any test that opens a file under `samples/` or `data/`.

## How is it evaluated?

The eval harness only uses real scans. I don't use synthetic handwriting for evaluation because it overstates accuracy on real documents (spec §8). Other `src.eval` subcommands cover earlier phases: `run` (preprocessing proxy metrics), `segment` (anchor confidence and region sanity) and `channels` (ranks channel-separation methods).

## How I built it

Most of the implementation was written with Claude Code. I made the design decisions, worked with the doctor on the ground truth, and did the failure analysis.
