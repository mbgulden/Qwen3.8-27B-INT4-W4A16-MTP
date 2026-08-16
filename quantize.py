"""
Qwen3.8-27B Hybrid Architecture Quantization (W4A16 + FP8 KV-cache)

Quantizes the full BF16 Qwen3.8-27B model to W4A16 INT4 with FP8 KV-cache
scales, optimized for Marlin GEMM kernels on Ampere GPUs (RTX 3090).

Architecture Nuances (per Gemini analysis):
- 64 total layers: 48 Gated DeltaNet + 16 full Gated Attention (3:1 ratio)
- full_attention_interval: 4 (every 4th layer is full attention)
- DeltaNet projections (linear_attn.*) MUST stay in BF16 — quantization
  collapses long-context reasoning due to recurrent state accumulation
- Vision encoder (visual.*) MUST stay BF16 — spatial reasoning / OCR degrades
- MTP draft heads (mtp.*) MUST stay BF16 — breaks speculative decoding
- Standard attention (self_attn) + MLP (gate/up/down_proj) get INT4 (Marlin)

Quantization Recipe:
- W4A16: 4-bit weights, 16-bit activations (group_size=128, symmetric)
- Marlin GEMM: requires group_size=128, column-interleaved weight packing
- FP8 KV-cache (fp8_e4m3): static per-tensor scales, baked into checkpoint

Calibration Data (35/35/30 mix per Gemini):
- 35% Synthetic CoT / Math / Logic (gsm8k, openai-r1/MathR1)
- 35% Structured code (codeparrot, HumanEval-style)
- 30% Multi-turn dialogue (HuggingFaceH4/ultrachat_200k)
- Context: 4096 tokens (triggers activation outliers in deep reasoning)

Memory Impact:
- Result: ~27.8 GB (BF16 DeltaNet + INT4 self_attn + INT4 MLP)
- vs uniform INT4 (~15-16 GB) but much better quality retention
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset, concatenate_datasets, Dataset
from compressed_tensors.quantization.quant_scheme import QuantizationScheme
from compressed_tensors.quantization.quant_args import QuantizationArgs
from llmcompressor.modifiers.gptq.base import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor import oneshot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONSTANTS
# ============================================================================

# Recipe ignore patterns (per Gemini architecture analysis)
# These MUST stay in BF16 — quantizing them collapses quality.
# Pattern coverage:
#   - linear_attn.*  : Gated DeltaNet projections (model.layers.N.linear_attn.*)
#   - in_proj.*      : DeltaNet sub-projections (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)
#   - visual.*       : Vision encoder tower
#   - merger.*       : Vision merger (spatial merge between vision and text)
#   - mtp.*          : Multi-Token Prediction heads (model.mtp_layers.*)
#   - embed_tokens.* : Input embeddings
#   - lm_head        : Output projection
RECIPE_IGNORE_PATTERNS = [
    r"visual\..*",                            # Vision encoder tower
    r"merger\..*",                            # Vision merger (cross-modal projection)
    r"model\.layers\.\d+\.linear_attn\..*",   # Gated DeltaNet projections
    r".*in_proj.*",                           # DeltaNet sub-projections (in_proj_qkv/z/b/a, out_proj)
    r".*mtp.*",                               # Multi-Token Prediction heads (covers mtp_layer, mtp_layers)
    r".*embed_tokens.*",                      # Input embeddings
    "lm_head",                                 # Output projection
]

# Default calibration data sources (40/30/30 mix per Gemini architecture analysis)
# Reasoning-heavy CoT datasets avoid clipping the activation outliers that arise
# during deep chain-of-thought (<think>) reasoning. Code/structured preserves
# indentation, JSON schema, and bracket sensitivity. Dialogue covers tool-use
# and multi-turn reasoning.
DEFAULT_CALIBRATION_SOURCES = {
    "reasoning": [
        "bespokelabs/Bespoke-Stratos-17k",      # Deep reasoning CoT (primary)
        "microsoft/orca-math-word-problems-200k",  # Math word problems (fallback)
        "GAIR/lima",                              # High-quality reasoning (1k samples)
    ],
    "code": [
        "iamtarun/python_code_instructions_18k_alpaca",  # Python instructions (primary)
        "bigcode/the-stack-smol",                          # Code corpus (fallback)
        "ise-uiuc/Magicoder-Evol-Instruct-110K",           # 110k code instructions (fallback)
        "sahil2801/CodeAlpaca-20k",                        # code alpaca (fallback)
    ],
    "dialogue": [
        "HuggingFaceH4/ultrachat_200k",                    # Multi-turn chat (primary)
    ],
}

# 40% reasoning / 30% code / 30% dialogue per Gemini calibration protocol
DEFAULT_CALIBRATION_WEIGHTS = {
    "reasoning": 0.40,
    "code": 0.30,
    "dialogue": 0.30,
}

# Default W4A16 quantization scheme (Marlin-compatible)
W4A16_WEIGHT_SCHEME = QuantizationArgs(
    num_bits=4,
    type="int",
    symmetric=True,
    group_size=128,
    strategy="group",
)

# Default FP8 KV-cache scheme (Ampere doesn't have native FP8, but
# compressed-tensors stores the scales statically)
FP8_KV_CACHE_SCHEME = QuantizationArgs(
    num_bits=8,
    type="float",
    strategy="tensor",
    dynamic=False,
    symmetric=True,
)

DEFAULT_QUANTIZATION_CONFIG_GROUPS = {
    "group_0": QuantizationScheme(
        targets=["Linear"],
        weights=W4A16_WEIGHT_SCHEME,
    ),
}

DEFAULT_RECIPE = [
    GPTQModifier(
        config_groups=DEFAULT_QUANTIZATION_CONFIG_GROUPS,
        targets="Linear",
        ignore=RECIPE_IGNORE_PATTERNS,
        actorder=None,  # No activation ordering (desc_act=False for Marlin)
    ),
    QuantizationModifier(
        config_groups=DEFAULT_QUANTIZATION_CONFIG_GROUPS,
        kv_cache_scheme=FP8_KV_CACHE_SCHEME,
    ),
]


# ============================================================================
# CALIBRATION DATA BUILDER
# ============================================================================


def build_calibration_dataset(
    tokenizer: AutoTokenizer,
    num_samples: int = 512,
    seq_len: int = 4096,
    sources: dict = DEFAULT_CALIBRATION_SOURCES,
    weights: dict = DEFAULT_CALIBRATION_WEIGHTS,
    cache_dir: Optional[str] = None,
) -> Dataset:
    """
    Build a calibration dataset with the 35/35/30 mix recommended by Gemini
    for Qwen3.8 hybrid architectures.

    - 35% Synthetic CoT / Math / Logic reasoning
    - 35% Structured code (Python, Rust, JSON schemas)
    - 30% Multi-turn dialogue and technical prose

    Args:
        tokenizer: Qwen3.5 tokenizer for chat template application
        num_samples: Total samples to generate (default 512)
        seq_len: Maximum sequence length per sample (default 4096)
        sources: Dict of category -> list of HF dataset IDs
        weights: Dict of category -> fraction (must sum to 1.0)
        cache_dir: Optional HF cache directory

    Returns:
        Dataset ready for llmcompressor oneshot
    """
    logger.info("Building calibration dataset (35/35/30 mix)...")
    logger.info(f"  num_samples={num_samples}, seq_len={seq_len}")
    logger.info(f"  weights={weights}")

    # Validate weights
    assert abs(sum(weights.values()) - 1.0) < 1e-6, f"Weights must sum to 1.0, got {sum(weights.values())}"

    # Compute samples per category
    samples_per_category = {
        cat: int(num_samples * frac) for cat, frac in weights.items()
    }
    # Last category absorbs rounding
    last_cat = list(samples_per_category.keys())[-1]
    samples_per_category[last_cat] += num_samples - sum(samples_per_category.values())

    datasets = []
    for category, source_list in sources.items():
        n_samples = samples_per_category[category]
        logger.info(f"  [{category}] Pulling {n_samples} samples from {source_list}")

        # Try each source until one works
        cat_samples = []
        for source_id in source_list:
            try:
                if category == "reasoning":
                    ds = _load_reasoning_samples(source_id, n_samples, tokenizer)
                elif category == "code":
                    ds = _load_code_samples(source_id, n_samples, tokenizer)
                elif category == "dialogue":
                    ds = _load_dialogue_samples(source_id, n_samples, tokenizer)
                else:
                    raise ValueError(f"Unknown category: {category}")

                cat_samples = ds
                logger.info(f"  [{category}] Loaded {len(cat_samples)} samples from {source_id}")
                break
            except Exception as e:
                logger.warning(f"  [{category}] Failed to load {source_id}: {e}")
                continue

        if not cat_samples:
            raise RuntimeError(f"Could not load any samples for category '{category}'")

        datasets.append(cat_samples)

    # Concatenate and shuffle
    combined = concatenate_datasets(datasets)
    combined = combined.shuffle(seed=42)

    # Filter by length
    def length_filter(example):
        text = example.get("text", "")
        ids = tokenizer.encode(text, add_special_tokens=False)
        return len(ids) <= seq_len

    combined = combined.filter(length_filter, num_proc=4)
    logger.info(f"Calibration dataset built: {len(combined)} samples (after length filter)")

    return combined


def _load_reasoning_samples(
    dataset_id: str, n_samples: int, tokenizer: AutoTokenizer
) -> Dataset:
    """Load math/CoT reasoning samples with Qwen3.5 chat template."""
    # Try 'main' config first (gsm8k needs it)
    try:
        ds = load_dataset(dataset_id, "main", split=f"train[:{n_samples}]")
    except Exception:
        try:
            ds = load_dataset(dataset_id, split=f"train[:{n_samples}]")
        except Exception:
            # Fall back to default split
            ds = load_dataset(dataset_id, split=f"train[:{n_samples}]")

    cols = ds.column_names

    # Schema dispatch (different datasets use different column names)
    # GSM8K-style: question / answer
    if "question" in cols and "answer" in cols:
        return ds.map(
            lambda x: {
                "text": tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": x["question"]},
                        {"role": "assistant", "content": x["answer"]},
                    ],
                    tokenize=False,
                )
            },
            remove_columns=cols,
        )

    # LIMA-style: conversation
    if "conversation" in cols:
        return ds.map(
            lambda x: {
                "text": tokenizer.apply_chat_template(
                    x["conversation"],
                    tokenize=False,
                )
            },
            remove_columns=cols,
        )

    # Orca-Math-style: problem / solution or question / answer (already handled above)
    if "problem" in cols and "solution" in cols:
        return ds.map(
            lambda x: {
                "text": tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": x["problem"]},
                        {"role": "assistant", "content": x["solution"]},
                    ],
                    tokenize=False,
                )
            },
            remove_columns=cols,
        )

    # Generic fallback: stringify the row
    return ds.map(
        lambda x: {"text": str(dict(x))},
        remove_columns=cols,
    )


def _load_code_samples(
    dataset_id: str, n_samples: int, tokenizer: AutoTokenizer
) -> Dataset:
    """Load structured code samples with Qwen3.5 chat template."""
    ds = load_dataset(dataset_id, split=f"train[:{n_samples}]")
    cols = ds.column_names

    # Common schemas: bigcode/the-stack has 'content', codeparrot has 'content'
    code_col = None
    for candidate in ["content", "code", "text", "snippet"]:
        if candidate in cols:
            code_col = candidate
            break

    if code_col is None:
        code_col = cols[0]

    return ds.map(
        lambda x: {
            "text": tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": "Review and explain this code:"},
                    {"role": "assistant", "content": f"```\n{x[code_col]}\n```"},
                ],
                tokenize=False,
            )
        },
        remove_columns=ds.column_names,
    )


def _load_dialogue_samples(
    dataset_id: str, n_samples: int, tokenizer: AutoTokenizer
) -> Dataset:
    """Load multi-turn dialogue samples with Qwen3.5 chat template."""
    if "ultrachat" in dataset_id:
        ds = load_dataset(dataset_id, split=f"train_sft[:{n_samples}]")
        return ds.map(
            lambda x: {
                "text": tokenizer.apply_chat_template(
                    x["messages"],
                    tokenize=False,
                )
            },
            remove_columns=ds.column_names,
        )
    else:
        # Generic dialogue
        ds = load_dataset(dataset_id, split=f"train[:{n_samples}]")
        return ds.map(
            lambda x: {"text": str(x)},
            remove_columns=ds.column_names,
        )


# ============================================================================
# MAIN
# ============================================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantize Qwen3.8-27B to W4A16 with Marlin FP8 KV-cache"
    )
    parser.add_argument(
        "--model-id",
        default="/models/Qwen3.8-27B",
        help="Path to BF16 base model (default: /models/Qwen3.8-27B)",
    )
    parser.add_argument(
        "--output-dir",
        default="/models/Qwen3.8-27B-W4A16",
        help="Output directory for quantized model",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=512,
        help="Number of calibration samples (default 512)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=4096,
        help="Max sequence length for calibration (default 4096)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for calibration (default 4)",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=4,
        help="Number of GPUs to use (default 4)",
    )
    parser.add_argument(
        "--recipe",
        default="default",
        choices=["default", "aggressive", "conservative"],
        help="Quantization recipe variant",
    )
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Skip vision/MTP exclusions (text-only model)",
    )
    return parser.parse_args()


def get_recipe(recipe_name: str, skip_vision: bool = False):
    """Get the quantization recipe.

    Per Gemini architecture analysis:
      - dampening_frac=0.05 prevents outlier clipping during math/code token bursts
      - offload_hessians=True moves Hessians to CPU for memory safety
        (important when loading a 55GB BF16 model on 4x24GB GPUs)
    """
    ignore_patterns = list(RECIPE_IGNORE_PATTERNS)
    if skip_vision:
        ignore_patterns = [p for p in ignore_patterns if "visual" not in p and "merger" not in p]

    weight_scheme = W4A16_WEIGHT_SCHEME
    if recipe_name == "aggressive":
        # More aggressive: smaller group_size, but Marlin only supports 128
        # So aggressive = same group_size, no extra changes here
        pass
    elif recipe_name == "conservative":
        # More conservative: could use W8A16 instead, but we want INT4
        pass

    config_groups = {
        "group_0": QuantizationScheme(
            targets=["Linear"],
            weights=weight_scheme,
        ),
    }

    return [
        GPTQModifier(
            config_groups=config_groups,
            targets="Linear",
            ignore=ignore_patterns,
            actorder=None,            # desc_act=False for Marlin
            dampening_frac=0.05,      # Gemini: prevent outlier clipping during math/code bursts
            offload_hessians=True,    # Gemini: offload Hessians to CPU for memory safety
        ),
        QuantizationModifier(
            config_groups=config_groups,
            kv_cache_scheme=FP8_KV_CACHE_SCHEME,
        ),
    ]


def main():
    args = parse_args()

    logger.info("=" * 70)
    logger.info("Qwen3.8-27B W4A16 Quantization")
    logger.info("=" * 70)
    logger.info(f"Model: {args.model_id}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Calibration: {args.num_samples} samples @ {args.seq_len} tokens")
    logger.info(f"Recipe: {args.recipe} ({'no vision' if args.skip_vision else 'with vision'})")

    # ------------------------------------------------------------------
    # Step 1: Load tokenizer
    # ------------------------------------------------------------------
    logger.info("[1/4] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    logger.info(f"  Tokenizer: {type(tokenizer).__name__}")
    logger.info(f"  Vocab size: {tokenizer.vocab_size}")

    # ------------------------------------------------------------------
    # Step 2: Build calibration dataset (35/35/30 mix)
    # ------------------------------------------------------------------
    logger.info("[2/4] Building calibration dataset (35% reasoning / 35% code / 30% dialogue)...")
    calib_ds = build_calibration_dataset(
        tokenizer=tokenizer,
        num_samples=args.num_samples,
        seq_len=args.seq_len,
    )

    # ------------------------------------------------------------------
    # Step 3: Load BF16 model with multi-GPU offload
    # ------------------------------------------------------------------
    logger.info("[3/4] Loading BF16 model with multi-GPU offload...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",  # Distribute across all 4 GPUs
        attn_implementation="sdpa",  # Use PyTorch SDPA (Ampere-compatible)
        trust_remote_code=True,
    )
    logger.info(f"  Model: {type(model).__name__}")
    logger.info(f"  Device map: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'N/A'}")

    # ------------------------------------------------------------------
    # Step 4: Execute oneshot quantization
    # ------------------------------------------------------------------
    recipe = get_recipe(args.recipe, args.skip_vision)
    logger.info(f"[4/4] Executing oneshot quantization -> {args.output_dir}")
    logger.info(f"  Recipe: {recipe}")
    logger.info(f"  Ignore patterns: {RECIPE_IGNORE_PATTERNS}")

    oneshot(
        model=model,
        dataset=calib_ds,
        recipe=recipe,
        max_seq_length=args.seq_len,
        num_calibration_samples=args.num_samples,
        output_dir=args.output_dir,
    )

    # Save tokenizer and chat templates with the quantized checkpoint
    tokenizer.save_pretrained(args.output_dir)
    logger.info("=" * 70)
    logger.info(f"Quantization complete! Saved to {args.output_dir}")
    logger.info("=" * 70)
    logger.info("Single-GPU serve with vLLM (Marlin W4A16 + FP8 KV-cache, RTX 3090 24GB):")
    logger.info(f"  vllm serve {args.output_dir} \\")
    logger.info("    --quantization compressed-tensors \\       # Marlin W4A16 (Ampere SM86)")
    logger.info("    --kv-cache-dtype fp8_e4m3 \\              # FP8 KV cache (saves ~50% VRAM)")
    logger.info("    --gpu-memory-utilization 0.92 \\           # Reserve headroom for recurrent state")
    logger.info("    --max-model-len 32768 \\                   # 32k context fits in remaining ~4.5GB")
    logger.info("    --enable-prefix-caching")                 # Reuse KV across repeated prompts
    logger.info("")
    logger.info("Multi-GPU tensor parallel serve (RTX 3090 24GB x N):")
    logger.info(f"  vllm serve {args.output_dir} \\")
    logger.info("    --quantization compressed-tensors \\")
    logger.info("    --kv-cache-dtype fp8_e4m3 \\")
    logger.info("    --tensor-parallel-size N \\")
    logger.info("    --max-model-len 32768")


if __name__ == "__main__":
    main()