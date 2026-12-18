"""上传到 Hugging Face / ModelScope 的公共函数，数据集（data/publish_dataset.py）与模型（scripts/publish_model.py）共用。

认证：环境变量 HF_TOKEN / MODELSCOPE_API_TOKEN，或事先 `hf auth login` / `modelscope login`。
"""

import os
from pathlib import Path

_HF_URL = {"dataset": "https://huggingface.co/datasets/", "model": "https://huggingface.co/"}
_MS_URL = {"dataset": "https://modelscope.cn/datasets/", "model": "https://modelscope.cn/models/"}


def upload_hf(folder: Path, repo: str, repo_type: str, private: bool, message: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=os.getenv("HF_TOKEN"))
    api.create_repo(repo, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type=repo_type, folder_path=str(folder), commit_message=message)
    url = _HF_URL[repo_type] + repo
    print(f"uploaded to {url}")
    return url


def upload_ms(folder: Path, repo: str, repo_type: str, private: bool, message: str, license_name: str) -> str:
    from modelscope.hub.api import HubApi

    api = HubApi()
    token = os.getenv("MODELSCOPE_API_TOKEN")
    if token:
        api.login(token)
    api.create_repo(repo, repo_type=repo_type, visibility="private" if private else "public",
                    license=license_name, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=str(folder), repo_type=repo_type, commit_message=message)
    url = _MS_URL[repo_type] + repo
    print(f"uploaded to {url}")
    return url
