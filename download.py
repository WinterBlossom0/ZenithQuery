import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
hf_token = os.getenv("HF_TOKEN")
if hf_token:
	os.environ["HF_TOKEN"] = hf_token

from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3.5-9B")
print("Done!")