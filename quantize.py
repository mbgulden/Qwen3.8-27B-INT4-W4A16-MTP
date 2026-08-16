#!/usr/bin/env python3
"""
Production-grade W4A16 (INT4) GPTQ quantization for Qwen3.8-27B.

Optimized for vLLM serving on dual RTX 3090 (Ampere, sm_86) with:
- W4A16 GPTQ (group_size=128, symmetric, desc_act=False for direct Marlin kernel mapping)
- Static FP8 (fp8_e4m3) KV-cache scaling factors baked into the checkpoint
- Sensitivity exclusions: lm_head, mtp (Multi-Token Prediction heads), visual tower kept in BF16

Usage:
    python quantize.py --model-id Qwen/Qwen3.8-27B \\
                       --output-dir ./output \\
                       --num-samples 512 \\
                       --seq-len 2048
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("quantize")


# -----------------------------------------------------------------------------
# Recipe Definition
# -----------------------------------------------------------------------------

# Layer exclusions for Qwen3.8-27B hybrid architecture
# Vision tower + MTP heads + lm_head preserved in BF16 to avoid:
#   - Multimodal accuracy loss
#   - Speculative decoding degradation
#   - Output projection accuracy loss
QWEN35_27B_IGNORE_PATTERNS = [
    "lm_head",       # Output projection: keep in BF16
    "visual",        # Vision encoder tower: keep in BF16
    "mtp",           # Multi-token prediction heads: keep in BF16
]

# W4A16 (INT4 weights, FP16/BF16 activations) with FP8 KV cache
# - group_size=128: standard for Marlin kernel compatibility
# - symmetric=True: simplifies dequantization
# - desc_act=False: avoids reordering, direct Marlin mapping
# - kv_cache_scheme=fp8_e4m3: per-tensor static FP8 KV cache
QUANTIZATION_RECIPE = [
    GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        group_size=128,
        symmetric=True,
        desc_act=False,
        ignore=QWEN35_27B_IGNORE_PATTERNS,
    ),
    QuantizationModifier(
        kv_cache_scheme={
            "num_bits": 8,
            "type": "float",
            "strategy": "tensor",
            "dynamic": False,
            "symmetric": True,
        }
    ),
]


# -----------------------------------------------------------------------------
# Calibration Data Preprocessing
# -----------------------------------------------------------------------------

def get_calibration_dataset(
    dataset_name: str = "HuggingFaceH4/ultrachat_200k",
    num_samples: int = 512,
    seq_len: int = 2048,
    tokenizer: AutoTokenizer = None,
):
    """
    Load and preprocess ultrachat_200k for GPTQ calibration.

    Uses Qwen3.8's native chat template to preserve prompt boundaries
    (<|im_start|>, <|im_end|> tokens) so the calibration distribution
    matches serving-time distribution.
    """
    logger.info("Loading calibration dataset: %s", dataset_name)
    ds = load_dataset(dataset_name, split="train_sft[:%d]" % num_samples)

    def preprocess(example):
        messages = example["messages"]
        # Apply Qwen3.8's native chat template (preserves <|im_start|>, <|im_end|>)
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = ds.map(preprocess, num_proc=4, remove_columns=ds.column_names)

    def tokenize(example):
        encoded = tokenizer(
            example["text"],
            padding=False,
            truncation=True,
            max_length=seq_len,
            return_tensors=None,
        )
        return encoded

    ds = ds.map(tokenize, num_proc=4, remove_columns=["text"])
    return ds


# -----------------------------------------------------------------------------
# Main Pipeline
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantize Qwen3.8-27B to W4A16 with FP8 KV cache for vLLM"
    )
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.8-27B",
                        help="HuggingFace model ID")
    parser.add_argument("--output-dir", type=str, default="./output",
                        help="Output directory for compressed checkpoint")
    parser.add_argument("--num-samples", type=int, default=512,
                        help="Number of calibration samples")
    parser.add_argument("--seq-len", type=int, default=2048,
                        help="Max sequence length for calibration")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Calibration batch size")
    parser.add_argument("--num-gpus", type=int, default=4,
                        help="Number of GPUs for tensor parallel")
    parser.add_argument("--recipe", type=str, default="w4a16_fp8_kv",
                        choices=["w4a16_fp8_kv"],
                        help="Quantization recipe")
    parser.add_argument("--dataset", type=str, default="HuggingFaceH4/ultrachat_200k",
                        help="Calibration dataset")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("Qwen3.8-27B W4A16 Quantization Pipeline")
    logger.info("=" * 70)
    logger.info("Model: %s", args.model_id)
    logger.info("Output: %s", output_dir)
    logger.info("Calibration: %d samples x %d tokens", args.num_samples, args.seq_len)
    logger.info("GPUs: %d", torch.cuda.device_count() if torch.cuda.is_available() else 0)
    logger.info("=" * 70)

    # ------------------------------------------------------------------
    # Step 1: Load tokenizer
    # ------------------------------------------------------------------
    logger.info("Step 1/5: Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)

    # ------------------------------------------------------------------
    # Step 2: Load calibration data
    # ------------------------------------------------------------------
    logger.info("Step 2/5: Loading calibration dataset")
    calibration = get_calibration_dataset(
        dataset_name=args.dataset,
        num_samples=args.num_samples,
        seq_len=args.seq_len,
        tokenizer=tokenizer,
    )

    # ------------------------------------------------------------------
    # Step 3: Load model with multi-GPU offload
    # ------------------------------------------------------------------
    logger.info("Step 3/5: Loading model with device_map='auto'")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",  # Automatic multi-GPU offload
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model.eval()

    # Memory profiling
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            alloc = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            logger.info("GPU %d: %.2f GiB allocated, %.2f GiB reserved", i, alloc, reserved)

    # ------------------------------------------------------------------
    # Step 4: Apply quantization recipe
    # ------------------------------------------------------------------
    logger.info("Step 4/5: Applying W4A16 + FP8 KV-cache quantization")
    logger.info("Excluded layers (kept in BF16): %s", QWEN35_27B_IGNORE_PATTERNS)
    start = time.time()

    oneshot(
        model=model,
        dataset=calibration,
        recipe=QUANTIZATION_RECIPE,
        max_seq_length=args.seq_len,
        num_calibration_samples=args.num_samples,
        batch_size=args.batch_size,
        output_dir=str(output_dir),
        save_compressed=True,
    )

    elapsed = time.time() - start
    logger.info("Quantization completed in %.1f seconds", elapsed)

    # ------------------------------------------------------------------
    # Step 5: Save tokenizer + config
    # ------------------------------------------------------------------
    logger.info("Step 5/5: Saving tokenizer and config")
    tokenizer.save_pretrained(output_dir)

    # Save quantization metadata
    metadata = {
        "model_id": args.model_id,
        "recipe": "W4A16 + FP8 KV-cache",
        "calibration": {
            "dataset": args.dataset,
            "num_samples": args.num_samples,
            "seq_len": args.seq_len,
        },
        "excluded_layers": QWEN35_27B_IGNORE_PATTERNS,
        "group_size": 128,
        "symmetric": True,
        "desc_act": False,
        "kv_cache": {
            "type": "fp8_e4m3",
            "strategy": "tensor",
            "dynamic": False,
        },
        "suitable_for": "vllm>=0.27.1 + Marlin kernel + Ampere (sm_86) or newer",
        "quantization_time_seconds": elapsed,
    }
    with open(output_dir / "quantization_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("=" * 70)
    logger.info("DONE. Output saved to: %s", output_dir)
    logger.info("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
