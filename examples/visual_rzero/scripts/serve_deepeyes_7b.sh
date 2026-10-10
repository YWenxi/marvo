# default cache size is 4096 MB
export SGLANG_VLM_CACHE_SIZE_MB=8192

python -m sglang.launch_server --config examples/visual_rzero/configs/serve_deepeyes.yaml