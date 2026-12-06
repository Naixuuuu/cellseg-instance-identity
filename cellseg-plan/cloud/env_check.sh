set +e
echo "=== host ==="
hostname; uname -a
(head -3 /etc/os-release) 2>/dev/null
echo
echo "=== gpu ==="
nvidia-smi
echo
echo "=== nvcc ==="
command -v nvcc && nvcc --version | tail -2 || echo "nvcc: not found"
echo
echo "=== cpu / mem ==="
echo "nproc=$(nproc)"
free -g | head -2
echo
echo "=== disk ==="
df -hT | grep -Ev 'tmpfs|devtmpfs|overlay'
echo
echo "=== python ==="
command -v -a python python3 2>/dev/null
python3 -V 2>&1
python -V 2>&1
echo "--- /opt ---"; ls /opt 2>/dev/null
echo "--- /root ---"; ls -la /root 2>/dev/null | head -20
echo
echo "=== conda ==="
command -v conda && conda env list 2>/dev/null || echo "conda: not found"
echo
echo "=== torch ==="
python3 - <<'PY' 2>&1
try:
    import torch
    print("torch", torch.__version__, "| cuda", torch.version.cuda,
          "| avail", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("vram %.1f GB | sm %d.%d | %d SMs" % (p.total_memory/1e9, p.major, p.minor, p.multi_processor_count))
except Exception as e:
    print("torch import failed:", repr(e))
PY
echo
echo "=== key pkgs ==="
python3 -m pip list 2>/dev/null | grep -Ei 'torch|numpy|tifffile|scikit-image|scipy|opencv|timm|einops|sam2|hydra' | head -20
echo
echo "=== net egress ==="
for u in https://github.com https://zenodo.org https://pypi.org https://huggingface.co; do
  code=$(curl -sS -m 10 -o /dev/null -w '%{http_code}' "$u" 2>/dev/null)
  echo "$u -> ${code:-fail}"
done
echo
echo "=== /home/waas ==="
df -hT /home/waas 2>/dev/null
ls -la /home/waas 2>/dev/null | head -10
echo
echo "=== misc ==="
command -v git curl wget tmux screen htop rsync unzip 2>/dev/null
