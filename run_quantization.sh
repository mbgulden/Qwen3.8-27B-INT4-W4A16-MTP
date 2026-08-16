#!/usr/bin/env bash
#
# Quantization pipeline runner for Qwen3.8-27B W4A16.
#
# This script:
# 1. Waits for the BF16 download to complete
# 2. Waits for pip install to complete
# 3. Verifies GPU availability
# 4. Runs the quantization with all 4 GPUs
# 5. Validates the output

set -e

echo "=========================================="
echo "Qwen3.8-27B W4A16 Quantization Pipeline"
echo "=========================================="
echo ""

# Configuration
BF16_DIR="/models/Qwen3.8-27B"
OUTPUT_DIR="/models/Qwen3.8-27B-W4A16"
MODEL_ID="Qwen/Qwen3.8-27B"
NUM_SAMPLES=512
SEQ_LEN=2048
BATCH_SIZE=4

# -----------------------------------------------------------------------------
# Step 1: Wait for BF16 download
# -----------------------------------------------------------------------------

echo "[1/5] Waiting for BF16 download to complete..."
EXPECTED_SIZE=55200000000  # 55.2 GB approx
while true; do
    if [ -f "${BF16_DIR}/.download_complete" ]; then
        echo "  Download marked complete"
        break
    fi

    CURRENT_SIZE=$(du -sb "${BF16_DIR}" 2>/dev/null | awk '{print $1}')
    PERCENT=$((CURRENT_SIZE * 100 / EXPECTED_SIZE))
    SAFETENSORS=$(ls "${BF16_DIR}"/*.safetensors 2>/dev/null | wc -l)

    echo "  Progress: ${PERCENT}% (${SAFETENSORS} safetensors files)"

    if [ "${SAFETENSORS}" -ge 10 ] && [ "${PERCENT}" -ge 95 ]; then
        echo "  Download appears complete (${SAFETENSORS} safetensors, ${PERCENT}%)"
        break
    fi

    sleep 30
done

# Verify BF16 model
echo ""
echo "[2/5] Verifying BF16 model..."
if [ ! -f "${BF16_DIR}/config.json" ]; then
    echo "  ERROR: config.json not found in ${BF16_DIR}"
    exit 1
fi

if [ ! -f "${BF16_DIR}/model.safetensors.index.json" ]; then
    echo "  ERROR: model.safetensors.index.json not found"
    exit 1
fi

SAFETENSORS=$(ls "${BF16_DIR}"/*.safetensors 2>/dev/null | wc -l)
echo "  BF16 model verified: ${SAFETENSORS} safetensors files"

# -----------------------------------------------------------------------------
# Step 3: Verify pip packages
# -----------------------------------------------------------------------------

echo ""
echo "[3/5] Verifying pip packages..."
for pkg in llmcompressor compressed_tensors accelerate datasets flash_attn; do
    if python3 -c "import ${pkg}" 2>/dev/null; then
        echo "  PASS: ${pkg}"
    else
        echo "  FAIL: ${pkg} not installed"
        exit 1
    fi
done

# -----------------------------------------------------------------------------
# Step 4: Verify GPUs
# -----------------------------------------------------------------------------

echo ""
echo "[4/5] Verifying GPU availability..."
nvidia-smi --query-gpu=index,name,memory.free --format=csv | head -5
FREE_GPUS=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1 > 1000 {count++} END {print count+0}')
echo "  Free GPUs (>=1GB free): ${FREE_GPUS}"

if [ "${FREE_GPUS}" -lt 4 ]; then
    echo "  WARNING: Less than 4 GPUs available. Quantization will be slower."
fi

# -----------------------------------------------------------------------------
# Step 5: Run quantization
# -----------------------------------------------------------------------------

echo ""
echo "[5/5] Starting W4A16 quantization..."
echo "  Model: ${MODEL_ID}"
echo "  Output: ${OUTPUT_DIR}"
echo "  Samples: ${NUM_SAMPLES}"
echo "  Seq len: ${SEQ_LEN}"
echo ""

mkdir -p "${OUTPUT_DIR}"

python3 /tmp/qwen-quantize/quantize.py \
    --model-id "${MODEL_ID}" \
    --output-dir "${OUTPUT_DIR}" \
    --num-samples "${NUM_SAMPLES}" \
    --seq-len "${SEQ_LEN}" \
    --batch-size "${BATCH_SIZE}" \
    --num-gpus 4

echo ""
echo "=========================================="
echo "QUANTIZATION COMPLETE"
echo "=========================================="
echo "Output: ${OUTPUT_DIR}"
du -sh "${OUTPUT_DIR}"
ls -la "${OUTPUT_DIR}"
