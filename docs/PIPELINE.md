# Pipeline khảo sát LLM local — model-agnostic

Metric: [METRIC.md](METRIC.md) là ground truth, tài liệu này không định nghĩa lại. Format dữ liệu:
[DATASET.md](DATASET.md). Kiến trúc code: [CODEBASE.md](CODEBASE.md).

## Yêu cầu

Chọn LLM cho **trợ lý ảo song ngữ (vi + en)** chạy on-device, trả lời câu hỏi về thông tin, thủ tục
và chỉ đường tại nhà hàng, khách sạn, trường học:

| # | Yêu cầu |
|---|---|
| 1 | Chạy được trên **Jetson Orin Nano 8 GB Unified Memory** (~6 GB còn lại cho process sau OS/JetPack) |
| 2 | Trả lời **đúng ngôn ngữ** của câu hỏi, chỉ dựa trên knowledge base (KB) của địa điểm |
| 3 | **Từ chối** khi KB không có thông tin, thay vì bịa |

KB nằm nguyên văn trong system prompt (không có retrieval). Khảo sát **không** tìm "model tốt nhất":
nó trả lời *mỗi model đánh đổi những gì*, nên output là bảng nhiều chiều, không có điểm tổng hợp.
Không có gate loại model: model nào nạp được thì được đo và báo cáo đầy đủ.

**Máy chạy: Kaggle T4.** Số tài nguyên là số của T4, không phải số Orin: dùng để so giữa các model,
không suy ra tuyệt đối cho Orin.

## Nguyên tắc

1. **Harness không biết model.** Không có `if model == ...` ngoài `adapters/`.
2. **Thêm model = thêm 1 mục trong `models` của `registry.yaml`** (+ 1 adapter nếu là model mới). Không sửa dữ liệu, không sửa metric.
3. **Khác biệt của model nằm ở adapter** (chat template, chế độ suy luận); **khác biệt của runtime nằm ở `adapters/backends.py`**.
4. **Cùng prompt, cùng cách decode cho mọi model.** Output được chấm nguyên văn, chỉ bỏ khối suy luận rỗng.
5. **Đo cái quan sát được.** RAM/VRAM đọc từ OS và driver, không lấy từ log của runtime.
6. **Không gộp điểm.**

## Quy trình trên mỗi model

Mỗi model chạy trong **một process riêng**: VmHWM chỉ tăng, và hai model GPU chung process sẽ làm
bẩn số VRAM.

| Bước | Làm gì | Báo cáo |
|---|---|---|
| nạp | `adapter.load(config)`; sampler bộ nhớ ở pha `load` | thời gian nạp (chỉ trong `probe.md`); RAM/VRAM @peakself |
| warm-up | chạy `run.warmup_samples` mẫu đầu (mặc định 3) một lần, không ghi lại. Tắt bằng `--warmup false` | — |
| đo | **1 lượt** toàn dataset, mỗi mẫu một request, batch 1 | chất lượng (toàn bộ + theo `lang` / `venue_type`) và resource footprint |

Sampler chuyển sang pha `gen` ngay khi nạp xong, nên RAM/VRAM @peaksum chỉ tính warm-up + lượt đo
([METRIC.md](METRIC.md)).

`--probe` thay quy trình trên bằng một lần chạy duy nhất trên mẫu `en` đầu và mẫu `vi` đầu, không
warm-up, rồi ghi `probe.md` kèm thời gian ước tính cho lượt đầy đủ. Dùng nó để kiểm mọi model nạp và
trả lời được trước khi chạy thật.

## Kiến trúc

```
   run.py  →  kiểm dataset, đọc + kiểm registry.yaml, mỗi model một process
                              │
   data/manifest.jsonl   context + câu hỏi + đáp án   ← dùng chung cho mọi model (--manifest)
                              │
   HARNESS   nạp → warm-up → 1 lượt đo → chấm → report
                              │  chỉ gọi qua interface adapter (mục dưới)
   ADAPTER   1 file / model: qwen3 · qwen2_5 · gemma3 · llama3_2 · seallm_v3   (đối chứng nằm trong tests/)
                              │
   BACKEND   adapters/backends.py: llama.cpp (GGUF) · transformers (fp16 / AWQ / GPTQ)
                              │
   MODEL     chỉ là dữ liệu trong registry.yaml; tải bằng scripts/download_models.py
```

Model nạp lỗi (thiếu file, hết bộ nhớ, thiếu runtime) thì bị **bỏ qua**: harness chạy tiếp model sau
và ghi lý do vào bảng *Models not measured / failed* của `summary.md`. Không model nào đo được ⇒
`run.py` thoát mã 1.

## Prompt

Một prompt cho mọi model ([harness/prompt.py](../harness/prompt.py)):

- **system**: viết bằng ngôn ngữ của mẫu; yêu cầu chỉ dùng KB, trả lời đúng ngôn ngữ của câu hỏi, ngắn
  (1–3 câu hoặc các bước đánh số), và trả lời **đúng câu từ chối** của `scoring.REFUSALS` khi KB không
  có thông tin; sau đó là KB nguyên văn;
- **user**: câu hỏi.

Chat template của từng model biến hai message này thành chuỗi prompt. Model không có vai trò system
(Gemma 3) tự ghép system vào lượt user đầu.

## Các mô hình

| # | Model | Why | Weight repo (source) | Precision on T4 | Precision on Orin Nano | Approx. size |
|---|---|---|---|---|---|---|
| 1 | Qwen3-1.7B | small, strong multilingual | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (official) | FP16 (cast from BF16) | BF16 | ~4.1 GB (borderline) |
| | | | [Qwen/Qwen3-1.7B-GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) (official) | GGUF Q8_0 | GGUF Q8_0 | ~2.2 GB |
| 2 | Qwen3-4B | best expected quality for its size | [Qwen/Qwen3-4B-AWQ](https://huggingface.co/Qwen/Qwen3-4B-AWQ) (official) | AWQ INT4 | AWQ INT4 | ~2.7 GB |
| | | | [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) (official) | GGUF Q4_K_M, Q8_0 | GGUF Q4_K_M, Q8_0 | ~2.5 / ~4.3 GB |
| 3 | Qwen2.5-3B-Instruct | mature, many official quants | [Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8) (official) | GPTQ INT8 | GPTQ INT8 | ~3.5 GB |
| | | | [Qwen/Qwen2.5-3B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-AWQ) (official) | AWQ INT4 | AWQ INT4 | ~2.1 GB |
| | | | [Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) (official) | GGUF Q4_K_M | GGUF Q4_K_M | ~2.1 GB |
| 4 | Gemma-3-4B-it | good Vietnamese, official QAT build | [google/gemma-3-4b-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-3-4b-it-qat-q4_0-gguf) (official, gated) | GGUF Q4_0 (QAT) | GGUF Q4_0 (QAT) | ~3.2 GB |
| 5 | Llama-3.2-3B-Instruct | common baseline | [bartowski/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) (community; base: [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), gated) | GGUF Q4_K_M, Q8_0 | GGUF Q4_K_M, Q8_0 | ~2.0 / ~3.4 GB |
| 6 | SeaLLMs-v3-1.5B-Chat | tuned for Southeast Asian languages | [SeaLLMs/SeaLLMs-v3-1.5B-Chat](https://huggingface.co/SeaLLMs/SeaLLMs-v3-1.5B-Chat) (official) | FP16 (cast from BF16) | BF16 | ~3.1 GB |

Commit đã pin nằm trong `scripts/download_models.py`. Mỗi biến thể là một mục trong `registry.yaml`:

| `name` trong registry | Adapter | Backend | Precision |
|---|---|---|---|
| `qwen3-1.7b-fp16` | `qwen3` | transformers | `fp16` |
| `qwen3-1.7b-q8_0` | `qwen3` | llama.cpp | `gguf-q8_0` |
| `qwen3-4b-awq` | `qwen3` | transformers | `awq-int4` |
| `qwen3-4b-q4_k_m` · `qwen3-4b-q8_0` | `qwen3` | llama.cpp | `gguf-q4_k_m` · `gguf-q8_0` |
| `qwen2.5-3b-gptq-int8` | `qwen2.5` | transformers | `gptq-int8` |
| `qwen2.5-3b-awq` | `qwen2.5` | transformers | `awq-int4` |
| `qwen2.5-3b-q4_k_m` | `qwen2.5` | llama.cpp | `gguf-q4_k_m` |
| `gemma-3-4b-qat-q4_0` | `gemma3` | llama.cpp | `gguf-q4_0` |
| `llama-3.2-3b-q4_k_m` · `llama-3.2-3b-q8_0` | `llama3.2` | llama.cpp | `gguf-q4_k_m` · `gguf-q8_0` |
| `seallm-v3-1.5b-fp16` | `seallm-v3` | transformers | `fp16` |

Điểm riêng của từng model:

- **Qwen3** chạy ở chế độ không suy luận: `enable_thinking=False` với transformers, `/no_think` cuối
  lượt user với llama.cpp (formatter của nó không nhận tham số template). Khối `<think>…</think>` bị bỏ
  khỏi output trước khi chấm, nhưng vẫn được đếm vào số token sinh ra.
- **fp16 trên T4, bf16 trên Orin.** Checkpoint BF16 được cast sang FP16 vì T4 không có BF16 native.
- **GPTQ INT8** dùng kernel `gptq_torch` (khai `gptq_backend` trong registry): kernel Marlin mà
  gptqmodel tự chọn không biên dịch được trên T4 (sm_75) với CUDA 13. Kernel này chậm hơn kernel fused.
- **Gemma 3** là repo gated (cần `HF_TOKEN` và chấp nhận license); chỉ dùng phần text, không nạp
  vision projector.

## Interface adapter & Registry

**Interface** ([adapters/base.py](../adapters/base.py)). Harness chỉ gọi:

| Thao tác | Vào | Ra |
|---|---|---|
| `load(config)` | `config` của registry + `num_threads`; `path` đã đổi thành đường dẫn tuyệt đối | — (lỗi ⇒ `load_failed`; `ModelUnavailable` ⇒ `unavailable`) |
| `generate(messages, max_new_tokens)` | hai message system + user | `Generation(text, prompt_tokens, output_tokens, ttft_ms)`: **đây là vùng đo latency** |
| `weights_mb()` | — | tổng dung lượng file trọng số |
| `close()` | — | — |

`generate()` phải decode greedy và không dùng lại KV cache của request trước. Adapter chỉ được bỏ khối
suy luận khỏi output, không được sửa gì khác. Output đã bỏ khối đó được lưu ở trường `output` của
`per_sample/`.

Hai adapter đối chứng chỉ dùng trong test, không có trong registry: `oracle` (trả đúng `answer`, hoặc
câu từ chối với mẫu không trả lời được) và `dummy` (trả rỗng). Chỉ chúng đặt `needs_ground_truth = True`
để nhận đáp án.

**Registry**: `registry.yaml` là nơi duy nhất biết về model. Khoá mức gốc: `version`, `run`
(`num_threads`, `warmup_samples`, `max_new_tokens`), `models`. Mỗi model chỉ có `name` + `config`;
**mọi tham số nằm trong `config`**, không có cờ CLI nào ghi đè. Hợp đồng key của từng backend nằm ở
`adapters.BACKENDS` và được kiểm lúc nạp ([harness/registry.py](../harness/registry.py)). Những lỗi
sau làm dừng ngay, trước khi nạp model nào:

- `name` trùng; key lạ hoặc thiếu key bắt buộc;
- `adapter`, `backend` hoặc `provider` lạ;
- `precision` mà backend không chạy được (vd. `awq-int4` trên llama.cpp);
- `precision` khác `torch_dtype` với model không lượng tử hoá (số báo cáo phải là số thật sự chạy);
- `gptq_backend` ở model không phải GPTQ.

| Key trong `config` | Ý nghĩa |
|---|---|
| `adapter` · `backend` · `precision` | model, runtime, và precision báo cáo ở cột `precision` |
| `provider` | `cuda` (mặc định) · `cpu` |
| `path` | file GGUF hoặc thư mục checkpoint, tương đối với gốc repo |
| `n_ctx` · `n_gpu_layers` · `flash_attn` | chỉ llama.cpp |
| `torch_dtype` · `gptq_backend` | chỉ transformers |
| `note` | chú thích cho người đọc |

## Artifact

`python run.py --manifest M --output <dir>` ghi vào `<dir>` (mặc định `report/`). Mỗi thư mục là
**một lần chạy tự chứa**:

| File | Nội dung |
|---|---|
| `summary.md` | 3 bảng: chất lượng toàn bộ · chất lượng theo `lang` / `venue_type` · resource footprint. Kèm bảng model không đo được, ghi chú và cách đọc |
| `quality.csv` | 1 dòng / *(model, nhóm)* với nhóm ∈ {`all`, `lang:*`, `venue_type:*`}: số thô và các tỉ lệ |
| `resource.csv` | 1 dòng / model: trạng thái và mọi cột tài nguyên, kèm `vram_method` |
| `per_sample/<model>.jsonl` | từng mẫu: câu hỏi, đáp án, `output`, điểm, số token, TTFT, latency |
| `fingerprint.json` | máy (GPU, CPU, RAM, OS), Python, git sha, xung nhịp và nhiệt độ GPU, warm-up, `max_new_tokens`, sha256 của manifest và registry |
| `probe.md` | chỉ với `--probe` (thay `summary.md` và hai file CSV): model nào chạy được, thời gian nạp, thời gian ước tính |

## Dữ liệu

Format manifest và bước kiểm dataset (chạy trước khi nạp model nào): [DATASET.md](DATASET.md). Bộ đi
kèm (nguồn, giấy phép, trạng thái kiểm định): [data/README.md](../data/README.md).

## Kiểm soát công bằng

| Hạng mục | Quy tắc |
|---|---|
| Prompt | cùng system prompt theo ngôn ngữ, cùng KB, cùng câu hỏi; chỉ chat template khác nhau |
| Decode | greedy (`do_sample=False`; với llama.cpp `temperature=0`, `top_k=1`, `repeat_penalty=1.0`), cùng `max_new_tokens` (256), cùng `n_ctx` (4096) |
| Cache | mỗi request chạy nguội: llama.cpp `reset()` trước mỗi request (tắt prefix cache), transformers không giữ KV cache giữa các lời gọi |
| Đồng hồ | chỉ bao `adapter.generate()`; chấm điểm nằm ngoài |
| Chấm điểm | cùng một hàm, cùng danh sách câu từ chối cho mọi model ([METRIC.md](METRIC.md)) |
| Đo đạc | mỗi model một process; cùng máy, cùng `num_threads`; warm-up không tính |
| Revision | model pin commit trong `scripts/download_models.py`; dataset pin revision trong `data/prepare_dataset.py`; sha256 của manifest và registry ghi trong `fingerprint.json` |

## Rủi ro

| Rủi ro | Xử lý |
|---|---|
| Số của T4 bị đọc thành số Orin | `fingerprint.json` ghi GPU; chỉ so giữa các model. Orin dùng bf16 thay fp16, và bộ nhớ hợp nhất nên RAM + VRAM cùng một vùng |
| Runtime tự rơi về CPU mà không báo | `cuda_env.py` đặt `LD_LIBRARY_PATH` trước khi nạp CUDA; backend báo `unavailable` nếu llama.cpp không có GPU offload hoặc torch không thấy GPU; model `cuda` có peak VRAM < 100 MB được report ghi chú |
| Vượt ngân sách Orin | report ghi chú khi RAM + VRAM @peaksum > 6000 MB |
| Câu trả lời bị cắt | report ghi chú số câu chạm `max_new_tokens` |
| GPU throttling làm chậm | `fingerprint.json` và `resource.csv` ghi xung nhịp, nhiệt độ; report ghi chú khi xung nhịp < 80% max |
| Dataset chưa được người kiểm | mọi mẫu `pending`: kết quả là sơ bộ; bước kiểm dataset in số mẫu chưa `reviewed` |
| Key-point recall không nhận diễn đạt khác | key point là giá trị ngắn, nguyên văn từ KB; soát `per_sample/` khi recall thấp |
| Model đã thấy dữ liệu nguồn khi train | tên địa điểm và một số dữ kiện là hư cấu, nên đáp án học thuộc sẽ sai với KB; câu không trả lời được và bản tiếng Việt do dự án tự viết |
| GPTQ chưa chắc chạy được trên Jetson (aarch64) | chưa kiểm; các biến thể GGUF và AWQ của cùng model là phương án thay thế |
