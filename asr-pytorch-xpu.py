#!/usr/bin/env python3
"""
Qwen3-ASR inference with Intel XPU via PyTorch + Intel Extension for PyTorch (IPEX).

Prerequisites:
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
    pip install -r requirements.txt

Usage:
    python asr-pytorch-xpu.py <model_path> <wav_file> [options]

Examples:
    python asr-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav
    python asr-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav --language Chinese
    python asr-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav --timestamps
    python asr-pytorch-xpu.py "Qwen/Qwen3-ASR-1.7B" audio.wav --timestamps \
        --forced-aligner "Qwen/Qwen3-ForcedAligner-0.6B"
"""

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from typing import List, Optional

import numpy as np

import torch

try:
    import intel_extension_for_pytorch as ipex
    _IPEX_AVAILABLE = True
except ImportError:
    _IPEX_AVAILABLE = False

try:
    from qwen_asr import Qwen3ASRModel
except ImportError:
    print("ERROR: qwen-asr not found. Install with: pip install -U qwen-asr")
    sys.exit(1)

try:
    import librosa
except ImportError:
    print("ERROR: librosa not found. Install with: pip install librosa")
    sys.exit(1)


_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

_DEFAULT_FORCED_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"

# Split at sentence-ending punctuation and commas for finer granularity
_SENT_END = re.compile(r"[。！？!?\n，,；;]+")


# ── Sentence-level timestamp grouping ────────────────────────────────────────

def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def _is_kept(ch: str) -> bool:
    """Mirror Qwen3ForceAlignProcessor.is_kept_char()."""
    if ch == "'":
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("N")


def _count_tokens(text: str) -> int:
    """
    Count how many aligner tokens the text produces.

    Mirrors Qwen3ForceAlignProcessor.tokenize_space_lang() +
    split_segment_with_chinese(): CJK chars each become 1 token,
    consecutive non-CJK kept-chars (e.g. "MDRT") become 1 token,
    punctuation is ignored.
    """
    count = 0
    in_latin = False
    for ch in text:
        if _is_cjk(ch):
            if in_latin:
                count += 1  # flush accumulated latin word
                in_latin = False
            count += 1
        elif _is_kept(ch):
            in_latin = True
        else:
            if in_latin:
                count += 1  # flush at punctuation / space boundary
                in_latin = False
    if in_latin:
        count += 1
    return count


def _group_by_sentence(text: str, items: list) -> List[dict]:
    """
    Group per-character timestamp items into sentence-level spans.

    Splits the transcription at 。！？! etc., counts the aligner tokens
    each sentence would produce, then maps consecutive token slices to
    sentence time ranges [first.start_time, last.end_time].

    Robustness: if _count_tokens() drifts from the actual aligner output
    (e.g. due to chunk-boundary effects), leftover tokens are appended to
    the last sentence so no timestamps are silently dropped.
    """
    # Split text into sentences, keeping the delimiter attached
    sentences: List[str] = []
    last = 0
    for m in _SENT_END.finditer(text):
        seg = text[last:m.end()].strip()
        if seg:
            sentences.append(seg)
        last = m.end()
    tail = text[last:].strip()
    if tail:
        sentences.append(tail)
    if not sentences:
        sentences = [text]

    result: List[dict] = []
    ptr = 0
    total = len(items)

    for idx, sent in enumerate(sentences):
        if ptr >= total:
            # No tokens left — remaining sentences have no timestamps
            break
        n = _count_tokens(sent)
        if n == 0:
            continue
        # On the last sentence absorb any leftover tokens caused by
        # _count_tokens() drift so they are never silently discarded.
        if idx == len(sentences) - 1:
            n = total - ptr
        else:
            n = min(n, total - ptr)
        batch = items[ptr : ptr + n]
        ptr += n
        if batch:
            result.append(
                {
                    "text": sent,
                    "start_time": batch[0].start_time,
                    "end_time": batch[-1].end_time,
                }
            )

    # Safety: if sentences ran out but tokens remain, extend the last entry
    if result and ptr < total:
        result[-1]["end_time"] = items[-1].end_time

    return result


# ── XPU helpers ──────────────────────────────────────────────────────────────

def _check_xpu() -> None:
    if not torch.xpu.is_available():
        print(
            "ERROR: Intel XPU not available.\n"
            "  Make sure PyTorch XPU version is installed and a supported\n"
            "  Intel GPU (Arc / Xe) is present and its driver is loaded."
        )
        sys.exit(1)

    count = torch.xpu.device_count()
    print(f"Intel XPU device(s) available: {count}")
    for i in range(count):
        try:
            name = torch.xpu.get_device_properties(i).name
        except Exception:
            name = torch.xpu.get_device_name(i)
        print(f"  xpu:{i}  {name}")


def _apply_ipex(model, dtype: torch.dtype, use_ipex: bool):
    if use_ipex and _IPEX_AVAILABLE:
        model.eval()
        model = ipex.optimize(model, dtype=dtype)
    return model


def _move_to_xpu(model, device: str):
    model = model.to(device)
    try:
        resolved = next(model.parameters()).device
    except StopIteration:
        resolved = torch.device(device)
    return model, resolved


def _build_model(
    model_path: str,
    device: str,
    dtype: torch.dtype,
    batch_size: int,
    max_tokens: int,
    use_ipex: bool,
    forced_aligner_path: Optional[str],
) -> Qwen3ASRModel:
    print(f"\nLoading ASR model: {model_path}")
    print(f"  dtype={dtype}, target device={device}")

    fa_kwargs = None
    if forced_aligner_path:
        fa_kwargs = {"dtype": dtype, "device_map": "cpu"}
        print(f"  Forced aligner: {forced_aligner_path}")

    asr = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=dtype,
        device_map="cpu",
        max_inference_batch_size=batch_size,
        max_new_tokens=max_tokens,
        forced_aligner=forced_aligner_path,
        forced_aligner_kwargs=fa_kwargs,
    )

    print(f"  Moving ASR model to {device}...")
    asr.model, asr.device = _move_to_xpu(asr.model, device)
    asr.model = _apply_ipex(asr.model, dtype, use_ipex)
    try:
        asr.device = next(asr.model.parameters()).device
    except StopIteration:
        pass

    if asr.forced_aligner is not None:
        print(f"  Moving forced aligner to {device}...")
        asr.forced_aligner.model, asr.forced_aligner.device = _move_to_xpu(
            asr.forced_aligner.model, device
        )
        asr.forced_aligner.model = _apply_ipex(
            asr.forced_aligner.model, dtype, use_ipex
        )
        try:
            asr.forced_aligner.device = next(
                asr.forced_aligner.model.parameters()
            ).device
        except StopIteration:
            pass

    if use_ipex and _IPEX_AVAILABLE:
        print("  IPEX optimize applied.")
    elif use_ipex and not _IPEX_AVAILABLE:
        print("  Note: IPEX not installed, running with native XPU ops.")

    print("  Model ready.\n")
    return asr


# ── Output ───────────────────────────────────────────────────────────────────

def _build_full(results) -> list:
    """Full output: language + text, no timestamps."""
    return [{"language": r.language, "text": r.text} for r in results]


def _build_segments(results, time_offset: float = 0.0) -> list:
    """Timestamps-only output: flat list of segment dicts per result.

    time_offset is added to every start/end so that timestamps reflect
    the original file position when --start was used to trim the audio.
    """
    output = []
    for r in results:
        if r.time_stamps is None:
            output.append([])
            continue
        items = list(r.time_stamps)
        sentences = _group_by_sentence(r.text, items) if items else []
        output.append(
            [
                {
                    "start": round(s["start_time"] + time_offset, 3),
                    "end":   round(s["end_time"]   + time_offset, 3),
                    "text":  s["text"],
                }
                for s in sentences
            ]
        )
    # Unwrap single-result case to a plain list
    return output[0] if len(output) == 1 else output


def _save_json(data, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  Saved: {path}")


class _InferenceTimer:
    def __init__(self) -> None:
        self.forced_aligner_calls = 0
        self.forced_aligner_sec = 0.0

    def wrap_forced_aligner(self, forced_aligner) -> Optional[callable]:
        if forced_aligner is None:
            return None

        original_align = forced_aligner.align

        def timed_align(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original_align(*args, **kwargs)
            finally:
                self.forced_aligner_calls += 1
                self.forced_aligner_sec += time.perf_counter() - start

        forced_aligner.align = timed_align
        return original_align

    @staticmethod
    def restore_forced_aligner(forced_aligner, original_align) -> None:
        if forced_aligner is not None and original_align is not None:
            forced_aligner.align = original_align


def _print_timing_summary(
    *,
    total_sec: float,
    transcribe_sec: float,
    output_sec: float,
    timer: _InferenceTimer,
    show_timestamps: bool,
) -> None:
    print("\n===== Timing =====")
    print(f"Total pipeline : {total_sec:.3f}s")
    print(f"Transcribe()   : {transcribe_sec:.3f}s")
    print(f"Output/JSON    : {output_sec:.3f}s")
    if show_timestamps:
        print(f"Forced aligner : {timer.forced_aligner_sec:.3f}s ({timer.forced_aligner_calls} call(s))")


def _print_results(results, show_timestamps: bool) -> None:
    print("\n===== Transcription =====")
    for i, r in enumerate(results):
        prefix = f"[{i}] " if len(results) > 1 else ""
        print(f"{prefix}Language : {r.language!r}")
        print(f"{prefix}Text     : {r.text!r}")

        if not show_timestamps:
            continue

        if r.time_stamps is None:
            print(f"{prefix}Timestamps: (not returned)")
            continue

        items = list(r.time_stamps)
        if not items:
            print(f"{prefix}Timestamps: (empty — silent audio?)")
            continue

        sentences = _group_by_sentence(r.text, items)
        print(f"{prefix}Timestamps ({len(sentences)} sentences):")
        for s in sentences:
            print(
                f"  [{s['start_time']:7.3f}s -> {s['end_time']:7.3f}s]  {s['text']}"
            )


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qwen3-ASR inference with Intel XPU (PyTorch + optional IPEX)"
    )
    parser.add_argument(
        "model_path",
        help="HuggingFace repo ID (e.g. Qwen/Qwen3-ASR-1.7B) or local model directory",
    )
    parser.add_argument("wav_file", help="Path to input audio file")
    parser.add_argument(
        "--device", default="xpu:0",
        help="Intel XPU device string (default: xpu:0)",
    )
    parser.add_argument(
        "--dtype", default="bfloat16", choices=list(_DTYPE_MAP),
        help="Model weight / compute precision (default: bfloat16)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=2048,
        help="Maximum number of new tokens to generate per chunk (default: 2048). "
             "Chinese speech at normal speed produces ~4-5 chars/s; "
             "a 180s chunk needs ~800 tokens minimum.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Max inference batch size (default: 1)",
    )
    parser.add_argument(
        "--language", default=None,
        help="Force output language, e.g. 'Chinese' or 'English'. Auto-detect if omitted.",
    )
    parser.add_argument(
        "--timestamps", action="store_true",
        help="Return sentence-level timestamps via Qwen3ForcedAligner.",
    )
    parser.add_argument(
        "--forced-aligner",
        default=_DEFAULT_FORCED_ALIGNER,
        metavar="PATH",
        help=(
            f"Forced aligner model path or repo ID "
            f"(default: {_DEFAULT_FORCED_ALIGNER}). "
            "Only used when --timestamps is set."
        ),
    )
    parser.add_argument(
        "--chunk-size", type=float, default=60.0, metavar="SEC",
        help="Max audio chunk size in seconds (default: 60). "
             "Smaller = finer timestamp boundaries; larger = fewer model calls.",
    )
    parser.add_argument(
        "--no-ipex", action="store_true",
        help="Skip IPEX optimize() even when IPEX is installed.",
    )
    parser.add_argument(
        "--start", type=float, default=None, metavar="SEC",
        help="Skip audio before this time in seconds. "
             "Timestamps in output are offset to match the original file position.",
    )
    parser.add_argument(
        "--end", type=float, default=None, metavar="SEC",
        help="Stop processing after this time in seconds.",
    )
    parser.add_argument(
        "--output", default=None, metavar="BASE",
        help="Base path for JSON output (without extension). "
             "Always writes <BASE>.full.json; "
             "also writes <BASE>.timestamps.json when --timestamps is set. "
             "Defaults to the audio filename stem.",
    )
    args = parser.parse_args()

    _check_xpu()
    dtype = _DTYPE_MAP[args.dtype]

    print(f"\nLoading audio: {args.wav_file}")
    wav, _ = librosa.load(args.wav_file, sr=16000, mono=True)
    wav = np.asarray(wav, dtype=np.float32)
    sr = 16000
    duration = len(wav) / sr
    print(f"  Total duration: {duration:.2f}s")

    start_sec = args.start if args.start is not None else 0.0
    end_sec   = args.end   if args.end   is not None else duration
    end_sec   = min(end_sec, duration)
    if args.start is not None or args.end is not None:
        wav = wav[int(start_sec * sr) : int(end_sec * sr)]
        print(f"  Processing:     {start_sec:.2f}s → {end_sec:.2f}s  ({end_sec - start_sec:.2f}s)")

    chunk_sec = args.chunk_size
    if args.timestamps and duration > chunk_sec:
        n_chunks = int(np.ceil(duration / chunk_sec))
        print(f"  Will split into ~{n_chunks} chunks of {chunk_sec:.0f}s each.")

    asr = _build_model(
        model_path=args.model_path,
        device=args.device,
        dtype=dtype,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        use_ipex=not args.no_ipex,
        forced_aligner_path=args.forced_aligner if args.timestamps else None,
    )

    # Patch chunk-size constants before transcribe(), then restore.
    import qwen_asr.inference.qwen3_asr as _qwen3_mod
    _orig_asr  = _qwen3_mod.MAX_ASR_INPUT_SECONDS
    _orig_fa   = _qwen3_mod.MAX_FORCE_ALIGN_INPUT_SECONDS
    _qwen3_mod.MAX_ASR_INPUT_SECONDS          = args.chunk_size
    _qwen3_mod.MAX_FORCE_ALIGN_INPUT_SECONDS  = args.chunk_size
    chunk_label = f"{args.chunk_size:.0f}s"
    print(f"Running inference... (chunk size: {chunk_label})")
    timer = _InferenceTimer()
    original_align = timer.wrap_forced_aligner(asr.forced_aligner)
    pipeline_start = time.perf_counter()
    transcribe_start = time.perf_counter()
    try:
        results = asr.transcribe(
            audio=(wav, 16000),
            language=args.language,
            return_time_stamps=args.timestamps,
        )
    finally:
        transcribe_sec = time.perf_counter() - transcribe_start
        _InferenceTimer.restore_forced_aligner(asr.forced_aligner, original_align)
        _qwen3_mod.MAX_ASR_INPUT_SECONDS         = _orig_asr
        _qwen3_mod.MAX_FORCE_ALIGN_INPUT_SECONDS = _orig_fa

    output_start = time.perf_counter()
    _print_results(results, show_timestamps=args.timestamps)

    # JSON output
    stem = os.path.splitext(args.wav_file)[0]
    base = args.output if args.output else stem

    print("\nSaving results...")
    _save_json(_build_full(results), base + ".full.json")
    if args.timestamps:
        _save_json(_build_segments(results, time_offset=start_sec), base + ".timestamps.json")
    output_sec = time.perf_counter() - output_start
    total_sec = time.perf_counter() - pipeline_start
    _print_timing_summary(
        total_sec=total_sec,
        transcribe_sec=transcribe_sec,
        output_sec=output_sec,
        timer=timer,
        show_timestamps=args.timestamps,
    )


if __name__ == "__main__":
    main()
