"""Upload one checkpoint folder to HF under path_in_repo, then verify the remote LFS size equals the local file."""
import sys, os
from huggingface_hub import HfApi
ck, repo, name, seed = sys.argv[1:5]
api = HfApi()
api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
api.upload_folder(folder_path=ck, repo_id=repo, repo_type="model", path_in_repo=name,
                  commit_message=f"llull seed {seed}: {name}")
local = os.path.getsize(os.path.join(ck, "model.safetensors"))
info = api.get_paths_info(repo, [f"{name}/model.safetensors"], repo_type="model")
remote = info[0].size if info else -1
print("VERIFY", name, local, remote, flush=True)
sys.exit(0 if remote == local else 1)
