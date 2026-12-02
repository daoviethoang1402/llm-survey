"""Inference runtimes shared by every model adapter, and the base class of the adapters.

- `llama.cpp` (llama-cpp-python) for GGUF files;
- `transformers` for safetensors checkpoints (fp16, AWQ, GPTQ).

Both decode greedily and never reuse the KV cache of a previous request, so every
request is measured cold (docs/METRIC.md).
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from adapters.base import Generation, ModelUnavailable, weight_files_mb


def _require(path: str) -> Path:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"{target} not found (run scripts/download_models.py)")
    return target


class LlamaCppBackend:
    def __init__(self, config: dict) -> None:
        try:
            import llama_cpp
        except ImportError as exc:
            raise ModelUnavailable("llama-cpp-python is not installed") from exc
        cuda = config.get("provider", "cuda") == "cuda"
        if cuda and not llama_cpp.llama_supports_gpu_offload():
            raise ModelUnavailable("llama-cpp-python was built without GPU support (see README: CUDA wheel)")
        self.path = _require(config["path"])
        self.llm = llama_cpp.Llama(
            model_path=str(self.path),
            n_ctx=int(config.get("n_ctx", 4096)),
            n_gpu_layers=int(config.get("n_gpu_layers", -1)) if cuda else 0,
            n_threads=int(config.get("num_threads", 4)),
            flash_attn=bool(config.get("flash_attn", False)),
            seed=0,
            verbose=False,
        )

    def chat(self, messages: list[dict], max_new_tokens: int, template_kwargs: dict) -> Generation:
        # llama-cpp-python reuses the longest matching prompt prefix of the previous call;
        # resetting first makes every request cold. `template_kwargs` cannot be passed to
        # its chat formatter: model adapters handle that in `prepare()`.
        self.llm.reset()
        started = time.perf_counter()
        ttft_ms = None
        parts: list[str] = []
        stream = self.llm.create_chat_completion(
            messages=messages, max_tokens=max_new_tokens, stream=True,
            temperature=0.0, top_k=1, top_p=1.0, min_p=0.0, repeat_penalty=1.0,
        )
        for chunk in stream:
            piece = chunk["choices"][0]["delta"].get("content")
            if piece:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - started) * 1000.0
                parts.append(piece)
        text = "".join(parts)
        output_tokens = len(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)) if text else 0
        return Generation(text=text, prompt_tokens=max(0, self.llm.n_tokens - output_tokens),
                          output_tokens=output_tokens, ttft_ms=ttft_ms)

    def weights_mb(self) -> float:
        return weight_files_mb(self.path)

    def close(self) -> None:
        self.llm.close()


class _FirstTokenTimer:
    """Minimal `transformers` streamer: records when the first generated token arrives.

    `generate()` calls `put()` once with the prompt ids, then once per new token.
    """

    def __init__(self, started: float) -> None:
        self.started = started
        self.calls = 0
        self.ttft_ms: float | None = None

    def put(self, value) -> None:
        self.calls += 1
        if self.calls == 2:
            self.ttft_ms = (time.perf_counter() - self.started) * 1000.0

    def end(self) -> None:
        pass


class TransformersBackend:
    DTYPES = ("fp16", "bf16", "fp32")

    def __init__(self, config: dict) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ModelUnavailable("torch / transformers are not installed") from exc
        self.torch = torch
        self.path = _require(config["path"])
        self.device = "cuda" if config.get("provider", "cuda") == "cuda" else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ModelUnavailable("provider is cuda but torch sees no GPU")
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[config.get("torch_dtype", "fp16")]
        extra = {}
        if config.get("gptq_backend"):
            # Pin the gptqmodel kernel instead of its auto-selection. `backend` is a GPTQ
            # "loading attribute": transformers overrides only it (and max_input_length)
            # in the checkpoint's quantization_config; `bits` is ignored there.
            from transformers import GPTQConfig

            extra["quantization_config"] = GPTQConfig(bits=4, backend=config["gptq_backend"])
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, dtype=dtype, device_map=self.device, low_cpu_mem_usage=True,  # transformers 5.x: `dtype`
            **extra,
        ).eval()
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

    def chat(self, messages: list[dict], max_new_tokens: int, template_kwargs: dict) -> Generation:
        torch = self.torch
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        started = time.perf_counter()
        timer = _FirstTokenTimer(started)
        with torch.inference_mode():
            out = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, streamer=timer, pad_token_id=self.pad_id,
                do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        new_tokens = out[0, enc["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return Generation(text=text, prompt_tokens=int(enc["input_ids"].shape[1]),
                          output_tokens=int(new_tokens.shape[0]), ttft_ms=timer.ttft_ms)

    def weights_mb(self) -> float:
        return weight_files_mb(self.path)

    def close(self) -> None:
        del self.model
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


BACKENDS = {"llama.cpp": LlamaCppBackend, "transformers": TransformersBackend}


class ChatAdapter:
    """Base of every model adapter. A model adapter overrides only what is specific to it:

    - `chat_template_kwargs`: extra arguments of the model's chat template (transformers only);
    - `prepare(messages)`: rewrite the messages before templating;
    - `postprocess(text)`: clean the raw output (e.g. strip an empty reasoning block).
    """

    needs_ground_truth = False
    chat_template_kwargs: dict = {}

    def load(self, config: dict) -> None:
        self.backend_name = config["backend"]
        self.backend = BACKENDS[self.backend_name](config)

    def prepare(self, messages: list[dict]) -> list[dict]:
        return messages

    def postprocess(self, text: str) -> str:
        return text.strip()

    def generate(self, messages: list[dict], max_new_tokens: int) -> Generation:
        gen = self.backend.chat(self.prepare(messages), max_new_tokens, self.chat_template_kwargs)
        return replace(gen, text=self.postprocess(gen.text))

    def weights_mb(self) -> float | None:
        return self.backend.weights_mb()

    def close(self) -> None:
        self.backend.close()
