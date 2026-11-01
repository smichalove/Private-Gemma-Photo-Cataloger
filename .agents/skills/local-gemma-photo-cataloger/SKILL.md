---
name: local-gemma-photo-cataloger
description: >-
  Offline, zero-cloud local Vision-Language Model (VLM) photo cataloging and EXIF/IPTC
  metadata embedding workflow powered by Google Gemma 4 12B IT (PyTorch + BitsAndBytes
  4-bit NF4 and FastAPI/WSL2 backend). Activate this skill when the user wants to catalog
  local photo archives 100% offline with zero API costs, configure 16GB VRAM 4-bit VLM
  quantization with vision-embedder skip modules and LayerNorm monkey-patching, enforce
  deterministic JSON output via assistant prefilling, or embed descriptions into
  EXIF/IPTC tags with Unicode-safe ExifTool argfiles.
version: 1.0.0
tags:
  - photography
  - gemma
  - local-llm
  - vision-language-model
  - offline-ai
  - pytorch
  - bitsandbytes
  - fastapi
  - exiftool
  - iptc-metadata
---

# Local Gemma VLM Photo Cataloger Skill

This skill equips an AI coding agent to build, optimize, and operate a **100% offline, zero-cloud local Vision-Language Model (VLM) photography cataloging pipeline** using **Google Gemma 4 12B IT** (`google/gemma-4-12B-it`), **PyTorch + BitsAndBytes 4-bit NF4 quantization**, a **FastAPI local inference server**, and **ExifTool**.

It is the privacy-first, zero-API-cost companion to cloud batch cataloging—engineered to process tens of thousands of high-resolution local photos (`.jpg`, `.png`, `.heic`, `.webp`) on a single **16GB VRAM consumer GPU** while embedding rich, searchable descriptions directly into each image's EXIF/IPTC headers (`Caption-Abstract`, `Description`, `ImageDescription`).

---

## When to Use This Skill

Activate this skill whenever the user asks to:
1. **Run Offline Local Photo Cataloging (`describe_photos.py`)**: Recursively scan image directories, generate structured JSON descriptions (`primary_subject`, `description`, `composition`, `lighting`, `suggested_tags`) using a local VLM, and save results to `photo_descriptions.json`.
2. **Fit a 12B Multimodal VLM into 16GB VRAM (`wsl_server.py`)**: Configure BitsAndBytes 4-bit NF4 quantization while preserving vision-encoder precision (`llm_int8_skip_modules`), caching pre-quantized checkpoints for fast startup, and applying runtime LayerNorm dtype monkey-patching.
3. **Eliminate VLM Reasoning Latency & Enforce Valid JSON**: Use Assistant Turn Prefilling (`{\n  "primary_subject": "`) to bypass `<|channel>thought` reasoning overhead and guarantee compliant JSON output.
4. **Harden Offline Supply-Chain Security**: Lock Hugging Face `transformers` into strict air-gapped mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) to eliminate startup network checks and remote model drift.
5. **Embed Descriptions into Image EXIF/IPTC Headers (`--embed-exif`)**: Write generated captions in-place using Unicode-safe `exiftool` `-@` argfiles for instant searchability in Lightroom, ACDSee, macOS Spotlight, and Windows Search.
6. **Interactive Multimodal Chat (`chat_repl.py`)**: Query the local VLM server interactively from the terminal with `/image` attachments via the `/analyze` endpoint.

---

## 1. Core Architectural Patterns

### Pattern A: Selective 4-Bit NF4 Quantization & Fast Checkpoint Loading (16GB VRAM)
Uniform 4-bit quantization degrades multimodal vision encoders ("model blindness") or triggers `NotImplementedError` / dtype mismatches when `uint8` pixel tensors enter `LayerNorm`.

When loading `google/gemma-4-12B-it` on a 16GB VRAM GPU:
1. **Exclude Vision, Audio & Head Modules from 4-Bit Quantization**:
   ```python
   import torch
   from transformers import BitsAndBytesConfig

   bnb_config = BitsAndBytesConfig(
       load_in_4bit=True,
       bnb_4bit_quant_type="nf4",
       bnb_4bit_compute_dtype=torch.bfloat16,
       bnb_4bit_use_double_quant=True,
       llm_int8_skip_modules=[
           "lm_head",
           "embed_vision",
           "model.embed_vision",
           "embed_audio",
           "model.embed_audio",
       ],
   )
   ```
2. **Pre-Saved Quantized Checkpoint Caching**:
   On first boot, quantize the base BF16 weights and save the compiled 4-bit checkpoint to disk. On subsequent startups, load the pre-quantized checkpoint directly to cut startup time from ~12 minutes down to **~15–28 seconds**.
3. **Runtime LayerNorm Floating-Point Monkey-Patch**:
   Before running inference, patch the vision embedder / `LayerNorm.forward` so integer/byte image tensors are safely cast to the module's floating-point weight dtype prior to normalization:
   ```python
   _orig_layernorm_forward = torch.nn.LayerNorm.forward

   def _safe_layernorm_forward(self: torch.nn.LayerNorm, input_tensor: torch.Tensor) -> torch.Tensor:
       if not input_tensor.is_floating_point():
           target_dtype = self.weight.dtype if self.weight is not None else torch.bfloat16
           input_tensor = input_tensor.to(dtype=target_dtype)
       return _orig_layernorm_forward(self, input_tensor)

   torch.nn.LayerNorm.forward = _safe_layernorm_forward
   ```

---

### Pattern B: Assistant Turn Prefilling (JSON Steering & Reasoning Bypass)
Multimodal reasoning models natively emit lengthy `<|channel>thought` chains or conversational preambles (`"Here is the JSON..."`) that waste GPU compute and break JSON parsers.

1. **System Role Archival Directives**:
   Place objective cataloging rules inside the `system` role template (`prompt.txt`) to minimize false-positive policy refusals on artistic, portrait, or archival photography.
2. **Assistant Prefix Injection**:
   Append the opening JSON token sequence directly to the formatted prompt after `<start_of_turn>model\n`:
   ```python
   PREFILL_PREFIX: str = '{\n  "primary_subject": "'
   prompt_text: str = processor.apply_chat_template(
       messages, tokenize=False, add_generation_prompt=True
   ) + PREFILL_PREFIX
   ```
3. **JSON Reconstruction**:
   Prepend `PREFILL_PREFIX` back onto the decoded completion before parsing with `json.loads()`.

---

### Pattern C: Strict Offline Mode, Resilient Image I/O & VRAM Hygiene
1. **Enforce Offline Environment Flags Before Importing `transformers`**:
   ```python
   import os
   os.environ["HF_HUB_OFFLINE"] = "1"
   os.environ["TRANSFORMERS_OFFLINE"] = "1"
   os.environ["TQDM_DISABLE"] = "1"
   os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
   ```
2. **High-Res, HEIC & Truncated Image Support**:
   Disable PIL decompression bomb limits for high-resolution upscales (`Image.MAX_IMAGE_PIXELS = None`), tolerate partially truncated files (`ImageFile.LOAD_TRUNCATED_IMAGES = True`), and register HEIC/HEIF support (`pillow_heif.register_heif_opener()`).
3. **Post-Batch VRAM Garbage Collection**:
   Explicitly delete input/output tensors, close `PIL.Image` handles, call `gc.collect()`, and run `torch.cuda.empty_cache()` after every batch to prevent VRAM fragmentation across multi-hour runs.

---

## 2. Step-by-Step Operational Runbook

### Step 1: Start the Local FastAPI VLM Server (`wsl_server.py`)
Run the local inference server inside a Linux/WSL2 Docker environment with GPU passthrough:
```bash
uvicorn wsl_server:app --host 0.0.0.0 --port 8000
```
- **`POST /describe`**: Accepts a batch of Base64-encoded images and returns structured JSON descriptions using Assistant Turn Prefilling.
- **`POST /analyze`**: Accepts optional Base64-encoded images and a custom prompt/temperature for free-form visual Q&A or forensic frame analysis.

---

### Step 2: Execute Batch Photo Cataloging (`describe_photos.py`)
1. **O(1) Deduplication & Skip-List Filtering**:
   - Load existing records from `photo_descriptions.json` into an in-memory lowercase `set` (matching both absolute and relative normalized paths).
   - Automatically exclude failed or `"safety violation"` entries from the skip-set so they are retried on the next run.
   - Sort newly discovered image paths alphabetically for deterministic chronological progress.
2. **Run Parallel Batch Inference**:
   ```bash
   python describe_photos.py \
     --dir "/path/to/photos" \
     --output "photo_descriptions.json" \
     --batch-size 4 \
     --max-workers 8 \
     --embed-exif
   ```
   - **Supported Flags**:
     - `--dir <path>`: Target directory to scan recursively (can be passed multiple times).
     - `--output <path>`: Output JSON database path (default: `photo_descriptions.json`).
     - `--batch-size <N>`: Images per GPU inference batch (`2` = ~13.4 GB VRAM safe baseline; `4` = ~300–360+ photos/hr optimal on 16GB VRAM).
     - `--max-workers <N>`: Background CPU threads (`ThreadPoolExecutor`) for parallel image loading (default: `8`).
     - `--force`: Bypass the skip-cache and re-evaluate already-cataloged images in-place.
     - `--file <path>`: Process or re-evaluate a single specific image file.
     - `--embed-exif`: Write generated descriptions into image EXIF/IPTC metadata via ExifTool.

---

### Step 3: Unicode-Safe ExifTool Metadata Embedding (`--embed-exif`)
To prevent Windows `CP1252` command-line encoding crashes on non-ASCII / Unicode folder and file names:
1. Write ExifTool arguments and target file paths to a temporary UTF-8 argfile (`exif_args_<UUID>.txt`).
2. Invoke `exiftool` via `subprocess.run` using `-charset filename=utf8 -charset iptc=UTF8 -overwrite_original -@ <argfile>`:
   - `-Caption-Abstract=<description>`
   - `-Description=<description>`
   - `-ImageDescription=<description>`
3. Remove the temporary argfile in a `finally` block and clean up any orphaned `_exiftool_tmp` files if a prior write was interrupted.

---

### Step 4: Interactive Multimodal REPL (`chat_repl.py`)
Launch the interactive CLI client to chat with the local VLM server or inspect individual photos:
```bash
python chat_repl.py
```
- Attach local images inline using `/image "/path/to/photo.jpg" <prompt>` to query `http://127.0.0.1:8000/analyze` over a persistent `requests.Session()`.

---

## 3. Code Quality & Security Standards

When writing or modifying code and documentation in this repository:
1. **Public Markdown & Environment Sanitization (Strict Mandate)**: Any public-facing `.md` file (`README.md`, `SKILL.md`, `AGENTS.md`) MUST be strictly sanitized of all local environment and compute fabric details—never include internal hostnames, LAN/Tailscale IPs, multi-node cluster topologies, private branch features, usernames, personal drive paths, or real project/bucket names. Always use generic placeholders (`/path/to/photos`, `<USER>@<HOST>`).
2. **Pre-Commit Secret & Path Sanitization**: Never hardcode credentials, local drive letters, or personal directory paths in code; use CLI arguments or `.env` configuration and verify clean diffs with `gitleaks detect --source=. --verbose`.
3. **Strict Type Annotations**: Annotate all functions, methods, and return types (`List[str]`, `Dict[str, Any]`, `Optional[str]`).
4. **Architectural & Function Docstrings**: Every `.py` file must begin with a module-level architectural docstring, and every class/function must include Google-style `Args`, `Returns`, and `Raises` sections.
5. **Cross-Platform Terminal Safety**: Reconfigure `sys.stdout` / `sys.stderr` to UTF-8 on Windows (`sys.stdout.reconfigure(encoding='utf-8', errors='replace')`) and avoid non-ASCII emojis in logger output.
6. **Pinned Dependencies**: Pin all packages in `requirements.txt` with exact `==` versions for deterministic builds.
