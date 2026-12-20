#!/usr/bin/env bash
# Baixa os pesos do AuraFace-v1 (glintr100.onnx) e o detector YuNet.
# Equivalente ao download_auraFace_weights.bat. Falha com exit != 0.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/Models"
mkdir -p "${MODEL_DIR}"

AURAFACE_URL="https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx"
YUNET_URL="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

download() {
    local label="$1"
    local url="$2"
    local dest="$3"
    echo "============================================"
    echo "Baixando ${label}..."
    echo "============================================"
    rm -f "${dest}"
    if ! curl -fL --retry 3 --retry-delay 2 -o "${dest}" "${url}"; then
        echo "[ERRO] Falha no download de ${label}." >&2
        rm -f "${dest}"
        return 1
    fi
    if [ ! -s "${dest}" ]; then
        echo "[ERRO] ${label} veio vazio." >&2
        rm -f "${dest}"
        return 1
    fi
    echo "[OK] ${dest}"
}

status=0
download "AuraFace FP32" "${AURAFACE_URL}" "${MODEL_DIR}/glintr100.onnx" || status=1
download "YuNet" "${YUNET_URL}" "${MODEL_DIR}/face_detection_yunet_2023mar.onnx" || status=1

if [ "${status}" -ne 0 ]; then
    echo "[ERRO] Um ou mais downloads falharam. Nada incompleto ficou em ${MODEL_DIR}." >&2
    exit 1
fi

echo "[OK] Modelos em ${MODEL_DIR}"
