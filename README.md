# Khảo sát LLM chạy local trên Jetson Orin Nano 8 GB

Chọn LLM cho **trợ lý ảo song ngữ (vi + en)** chạy on-device, trả lời câu hỏi về thông tin,
thủ tục và chỉ đường tại nhà hàng, khách sạn, trường học. Knowledge base của địa điểm nằm
nguyên văn trong prompt.

Khảo sát **không** tìm "model tốt nhất": nó cho biết *mỗi model đánh đổi những gì*, nên kết quả
là bảng nhiều cột, không có điểm tổng hợp, không có gate loại model. Mỗi model chỉ là một mục
trong `registry.yaml`.

Máy chạy: **Kaggle T4**. Số tài nguyên là số của T4, dùng để so giữa các model, không phải số
tuyệt đối của Orin.

## Tài liệu

| File | Nội dung |
|---|---|
| [docs/METRIC.md](docs/METRIC.md) | metric dùng để chấm và cách tính |
| [data/README.md](data/README.md) | bộ dữ liệu: nguồn, cột manifest, trạng thái kiểm định |

## Các mô hình được khảo sát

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

## Cài đặt (Kaggle: GPU T4 ×1, bật Internet)

```bash
pip install -r requirements.txt
```

`requirements.txt` được pin theo image Kaggle (Python 3.13, torch 2.11.0+cu130, CUDA 13.0). Nó giữ
nguyên torch và transformers có sẵn, và cài llama-cpp-python từ wheel CUDA 13.0. Kernel AWQ/GPTQ
được biên dịch bằng nvcc ở lần nạp đầu tiên, nên lần đó mất vài phút. Hãy chạy `python run.py --probe`
ngay sau khi cài để kiểm tra.

Tải model: cả bộ khoảng **35 GB**, vượt giới hạn 20 GB của `/kaggle/working`. Vì vậy hãy tải vào
`/kaggle/tmp` rồi tạo symlink:

```bash
mkdir -p /kaggle/tmp/models && ln -sfn /kaggle/tmp/models models
export HF_TOKEN=...                                # chỉ cần cho Gemma (repo gated, phải chấp nhận license)
python scripts/download_models.py                  # mọi model (pin commit, chạy lại thì bỏ qua file đã đủ)
python scripts/download_models.py --model qwen3-4b-q4_k_m
python scripts/download_models.py --list
```

## Chạy

```bash
python run.py --list                         # liệt kê model
python run.py --model qwen3-4b-q4_k_m --limit 5 --output /tmp/smoke   # chạy thử nhanh
python run.py                                # mọi model → report/
python run.py --model a b --warmup false --output report-t4
```

| Cờ | Ý nghĩa | Mặc định |
|---|---|---|
| `--model NAME ...` | chỉ chạy các model này | tất cả |
| `--list` | liệt kê model rồi thoát | |
| `--limit N` | chỉ dùng N mẫu đầu (chạy thử) | toàn bộ |
| `--probe` | kiểm tra mọi model có chạy được không: 1 lần trên mẫu en đầu và mẫu vi đầu, không warm-up; ghi `probe.md` kèm thời gian ước tính cho lượt đầy đủ | tắt; report vào `report-probe/` |
| `--warmup true\|false` | chạy `run.warmup_samples` mẫu đầu một lần trước khi đo, không ghi lại | `true` |
| `--manifest` · `--registry` · `--output` · `--threads` | dataset · registry · thư mục report · số thread | `data/manifest.jsonl` · `registry.yaml` · `report/` · `run.num_threads` |

**Không có cờ nào cho tham số của model.** Mọi tham số nằm trong `config` của từng model trong
`registry.yaml`, được kiểm chặt lúc nạp.

Mỗi model chạy trong **một process riêng**, vì VmHWM chỉ tăng và VRAM không được dùng chung giữa
các model. Quy trình của mỗi model: nạp model → warm-up → **một lượt** qua toàn bộ dataset. Đồng
hồ chỉ bao lời gọi `generate()`. Prefix cache bị tắt, nên request nào cũng được đo từ đầu.
Model nạp lỗi thì bị bỏ qua và lý do được ghi vào report.

Kiểm tra (không cần GPU hay model):

```bash
python -m unittest discover -s tests -t .
python data/validate_dataset.py
```

## Kết quả

Mỗi thư mục `--output` là một lần chạy tự chứa:

- `summary.md`: chất lượng trên toàn dataset, chất lượng theo `lang` / `venue_type`, và resource footprint;
- `quality.csv`, `resource.csv`: số đếm thô và các tỉ lệ;
- `per_sample/<model>.jsonl`: output từng mẫu, điểm và thời gian, để soát lại;
- `fingerprint.json`: thông tin máy, xung nhịp và nhiệt độ GPU, hash của dataset và registry.

## Cấu trúc

```
run.py               entry duy nhất
registry.yaml        khai báo model × precision — nguồn duy nhất biết về model
harness/             cli · registry · runner · prompt · report · probe   (không biết backend)
adapters/            mỗi model một adapter: qwen3 · qwen2_5 · gemma3 · llama3_2 · seallm_v3
  backends.py        runtime dùng chung: llama.cpp (GGUF) · transformers (fp16 / AWQ / GPTQ)
scoring.py           hàm chấm (không import gì trong dự án)
scripts/             download_models.py
data/                dataset + tooling
tests/               test + adapter đối chứng (oracle, dummy)
```

Adapter của từng model chỉ chứa phần riêng của model đó. Ví dụ, Qwen3 chạy ở chế độ không suy
luận (`enable_thinking=False`, hoặc `/no_think` với llama.cpp) và bỏ khối `<think>` khỏi output.

## Thêm một model

1. Model đã có adapter: thêm một mục vào `registry.yaml` và một recipe (repo + commit + file) vào
   `scripts/download_models.py`.
2. Model mới: thêm `adapters/<model>.py` (lớp con của `ChatAdapter`, chỉ ghi đè phần riêng của
   model) và một dòng trong `adapters.FACTORIES`.
