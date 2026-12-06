#!/bin/bash
# Bootstrap a FRESH aigate instance (any NVIDIA GPU: 3090 / 4090 / 4090D / A10G)
# into the same environment as the saved image `cellseg-env-v1`.
#
# Usage (as root, after ssh):
#     bash bootstrap.sh
#
# Takes ~10-15 min on a fresh box (pip download dominates).  Idempotent: re-running
# skips what already exists.
set -u
export PATH=/root/miniconda3/bin:$PATH
source /root/miniconda3/etc/profile.d/conda.sh

PIP_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple
REPO=https://codeload.github.com/WZH0120/SAM2-UNet/tar.gz/refs/heads/main
CKPT=https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt

echo "=== [1/5] pip mirror ==="
mkdir -p ~/.pip
printf '[global]\nindex-url = %s\ntrusted-host = pypi.tuna.tsinghua.edu.cn\n' "$PIP_MIRROR" > ~/.pip/pip.conf

echo "=== [2/5] conda env ==="
if ! conda env list | grep -q '^cellseg '; then
  conda create -y -n cellseg python=3.10
fi
conda activate cellseg
python -V

echo "=== [3/5] torch + deps ==="
python -c "import torch" 2>/dev/null || pip install torch==2.5.1 torchvision==0.20.1
pip install timm tifffile scikit-image scipy opencv-python-headless einops \
            hydra-core omegaconf iopath pillow matplotlib pandas openpyxl \
            tqdm tensorboard pyyaml imagecodecs

echo "=== [4/5] code + weights ==="
mkdir -p /root/cellseg/{code,ckpt,cloud}
cd /root/cellseg/code
if [ ! -d SAM2-UNet-main ]; then
  curl -L --retry 3 -o sam2unet.tar.gz "$REPO" && tar xzf sam2unet.tar.gz
fi
if [ ! -s /root/cellseg/ckpt/sam2_hiera_large.pt ]; then
  curl -L --retry 3 -o /root/cellseg/ckpt/sam2_hiera_large.pt.part "$CKPT" \
    && mv /root/cellseg/ckpt/sam2_hiera_large.pt.part /root/cellseg/ckpt/sam2_hiera_large.pt
fi

echo "=== [5/5] device check ==="
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu", p.name, "| sm %d.%d" % (p.major, p.minor), "| %.1f GB" % (p.total_memory / 1e9))
    print("arch list:", torch.cuda.get_arch_list())
PY

echo
echo "done. data is expected at /home/waas/cellseg/data/CellBinDB (data disk, not in the image)."
echo "if it is missing, upload CellBinDB.zip (272 MB) and unzip into that path."
