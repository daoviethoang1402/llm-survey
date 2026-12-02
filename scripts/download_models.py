"""Download every model variant into the paths `registry.yaml` expects.

    python scripts/download_models.py                       # all variants
    python scripts/download_models.py --model qwen3-4b-q4_k_m seallm-v3-1.5b-fp16
    python scripts/download_models.py --list

Files come from Hugging Face, pinned to a commit, so a rebuild fetches exactly the same
weights. A file already present with the expected size is skipped, so the script can be
re-run after an interruption. One failing model does not stop the others; the script
exits 1 with the list of failures. Gated repos (Gemma) need `HF_TOKEN` in the environment
and the license accepted on the model page.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

_HF_FILES = ("config.json", "generation_config.json", "merges.txt", "tokenizer.json",
             "tokenizer_config.json", "vocab.json")

#: registry name → recipe. `files` = repo files downloaded into models/<dir>/.
MODELS: dict[str, dict] = {
    "qwen3-1.7b-fp16": {
        "repo": "Qwen/Qwen3-1.7B", "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "dir": "qwen3-1.7b",
        "files": [*_HF_FILES, "model.safetensors.index.json",
                  "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
    },
    "qwen3-1.7b-q8_0": {
        "repo": "Qwen/Qwen3-1.7B-GGUF", "revision": "90862c4b9d2787eaed51d12237eafdfe7c5f6077",
        "dir": "qwen3-1.7b-gguf", "files": ["Qwen3-1.7B-Q8_0.gguf"],
    },
    "qwen3-4b-awq": {
        "repo": "Qwen/Qwen3-4B-AWQ", "revision": "74d4bd2bd4bff9cafc9345221320bffb08b406a3",
        "dir": "qwen3-4b-awq", "files": [*_HF_FILES, "model.safetensors"],
    },
    "qwen3-4b-q4_k_m": {
        "repo": "Qwen/Qwen3-4B-GGUF", "revision": "bc640142c66e1fdd12af0bd68f40445458f3869b",
        "dir": "qwen3-4b-gguf", "files": ["Qwen3-4B-Q4_K_M.gguf"],
    },
    "qwen3-4b-q8_0": {
        "repo": "Qwen/Qwen3-4B-GGUF", "revision": "bc640142c66e1fdd12af0bd68f40445458f3869b",
        "dir": "qwen3-4b-gguf", "files": ["Qwen3-4B-Q8_0.gguf"],
    },
    "qwen2.5-3b-gptq-int8": {
        "repo": "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8", "revision": "1fed15cb34975bc0bd699e62b95a539bb06eed42",
        "dir": "qwen2.5-3b-gptq-int8", "files": [*_HF_FILES, "model.safetensors"],
    },
    "qwen2.5-3b-awq": {
        "repo": "Qwen/Qwen2.5-3B-Instruct-AWQ", "revision": "3559b226e8ce77211e2c1bd7ddfb7686fec4d6dd",
        "dir": "qwen2.5-3b-awq", "files": [*_HF_FILES, "model.safetensors"],
    },
    "qwen2.5-3b-q4_k_m": {
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF", "revision": "7dabda4d13d513e3e842b20f0d435c732f172cbe",
        "dir": "qwen2.5-3b-gguf", "files": ["qwen2.5-3b-instruct-q4_k_m.gguf"],
    },
    "gemma-3-4b-qat-q4_0": {
        "repo": "google/gemma-3-4b-it-qat-q4_0-gguf", "revision": "15f73f5eee9c28f53afefef5723e29680c2fc78a",
        "dir": "gemma-3-4b-qat-gguf", "files": ["gemma-3-4b-it-q4_0.gguf"], "gated": True,
    },
    "llama-3.2-3b-q4_k_m": {
        "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF", "revision": "5ab33fa94d1d04e903623ae72c95d1696f09f9e8",
        "dir": "llama-3.2-3b-gguf", "files": ["Llama-3.2-3B-Instruct-Q4_K_M.gguf"],
    },
    "llama-3.2-3b-q8_0": {
        "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF", "revision": "5ab33fa94d1d04e903623ae72c95d1696f09f9e8",
        "dir": "llama-3.2-3b-gguf", "files": ["Llama-3.2-3B-Instruct-Q8_0.gguf"],
    },
    "seallm-v3-1.5b-fp16": {
        "repo": "SeaLLMs/SeaLLMs-v3-1.5B-Chat", "revision": "560ccd5b29391001dcd28ae9e5b3ead80ac76114",
        "dir": "seallm-v3-1.5b", "files": [*_HF_FILES, "model.safetensors"],
    },
}


def _request(url: str) -> urllib.request.Request:
    headers = {"User-Agent": "llm-survey-download"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def _sizes(repo: str, revision: str) -> dict[str, int]:
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(_request(url), timeout=60) as response:
        info = json.load(response)
    return {item["rfilename"]: item.get("size") for item in info.get("siblings", [])}


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(_request(url), timeout=60) as response, tmp.open("wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    tmp.replace(dest)


def fetch(name: str, root: Path) -> None:
    recipe = MODELS[name]
    sizes = _sizes(recipe["repo"], recipe["revision"])
    target = root / recipe["dir"]
    target.mkdir(parents=True, exist_ok=True)
    for fname in recipe["files"]:
        if fname not in sizes:
            raise FileNotFoundError(f"{recipe['repo']}@{recipe['revision'][:8]} has no {fname}")
        dest = target / fname
        if dest.is_file() and dest.stat().st_size == sizes[fname]:
            print(f"  skip {dest.relative_to(root)} (complete)")
            continue
        print(f"  get  {dest.relative_to(root)} ({(sizes[fname] or 0) / 1e9:.2f} GB)", flush=True)
        try:
            _download(f"https://huggingface.co/{recipe['repo']}/resolve/{recipe['revision']}/{fname}", dest)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                token = "HF_TOKEN is set" if os.environ.get("HF_TOKEN") else "HF_TOKEN is NOT set"
                raise PermissionError(
                    f"HTTP {exc.code} for gated repo {recipe['repo']} ({token}). Accept the license at "
                    f"https://huggingface.co/{recipe['repo']} with the account of the token, then "
                    "export HF_TOKEN=<read token> (on Kaggle: Add-ons → Secrets) and re-run."
                ) from exc
            raise
        if sizes[fname] is not None and dest.stat().st_size != sizes[fname]:
            raise OSError(f"{dest}: size {dest.stat().st_size} != expected {sizes[fname]}")


def is_downloaded(name: str, root: Path) -> bool:
    """Every file of the recipe is present (offline check: presence only, sizes are verified on download).

    A download in progress or interrupted leaves only a `.part` file, so it counts as not downloaded.
    """
    recipe = MODELS[name]
    return all((root / recipe["dir"] / fname).is_file() for fname in recipe["files"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", metavar="NAME", help="only these registry names")
    parser.add_argument("--list", action="store_true", help="list the variants and their pinned commits")
    parser.add_argument("--output", type=Path, default=MODELS_DIR,
                        help="models folder (default: models/; registry paths expect models/)")
    args = parser.parse_args()
    if args.list:
        for name, recipe in MODELS.items():
            tag = "[downloaded]" if is_downloaded(name, args.output) else "[not downloaded]"
            gated = " (gated)" if recipe.get("gated") else ""
            print(f"{tag:17}{name:24}{recipe['repo']}@{recipe['revision'][:12]}{gated}")
        return 0
    names = args.model or list(MODELS)
    unknown = sorted(set(names) - set(MODELS))
    if unknown:
        parser.error(f"unknown model(s) {unknown}; see --list")
    failed = []
    for name in names:
        print(f"{name}:", flush=True)
        try:
            fetch(name, args.output)
        except Exception as exc:  # noqa: BLE001 - one failure must not stop the others
            print(f"  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed.append(name)
    if failed:
        print(f"\nfailed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
