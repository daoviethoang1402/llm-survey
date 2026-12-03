# Khảo sát LLM chạy local trên Jetson Orin Nano 8 GB

Chọn LLM cho **trợ lý ảo song ngữ (vi + en)** chạy on-device, trả lời câu hỏi về thông tin,
thủ tục và chỉ đường tại nhà hàng, khách sạn, trường học.

## Tài liệu

| File | Nội dung |
|---|---|
| [docs/PIPELINE.md](docs/PIPELINE.md) | yêu cầu, nguyên tắc, các model được khảo sát, quy trình trên mỗi model, prompt, `registry.yaml`, file kết quả, kiểm soát công bằng, rủi ro |
| [docs/METRIC.md](docs/METRIC.md) | metric dùng để chấm và cách tính |
| [docs/DATASET.md](docs/DATASET.md) | format dữ liệu đầu vào: cột manifest, ràng buộc |
| [docs/CODEBASE.md](docs/CODEBASE.md) | kiến trúc code, vai trò từng file, ranh giới bất biến, cách thêm model |
| [data/README.md](data/README.md) | bộ dữ liệu đi kèm: nguồn, trạng thái kiểm định, cách tạo lại |

## Cài đặt

### Môi trường nhỏ: kiểm dataset và chạy test

Không cần GPU hay model. Python ≥ 3.10, chỉ cần PyYAML:

```bash
pip install pyyaml==6.0.3 pyarrow==23.0.1
```

Kiểm dataset:

```bash
python run.py --manifest data/manifest.jsonl --check_data
```

Chạy test:

```bash
python -m unittest discover -s tests -t .
```

### Môi trường đầy đủ: chạy model (Kaggle: GPU T4 ×1, bật Internet)

```bash
pip install -r requirements.txt
```

`requirements.txt` được pin theo image Kaggle (Python 3.13, torch 2.11.0+cu130, CUDA 13.0). Nó giữ
nguyên torch và transformers có sẵn, và cài llama-cpp-python từ wheel CUDA 13.0. Kernel AWQ/GPTQ
được biên dịch bằng nvcc ở lần nạp đầu tiên, nên lần đó mất vài phút.

## Tải model

Cần môi trường đầy đủ. Model được tải từ Hugging Face, pin commit, vào `models/`. Chạy lại thì file đã
tải đủ được bỏ qua, nên bị ngắt giữa chừng chỉ cần chạy lại lệnh.

**1. (Chỉ trên Kaggle) Đặt `models/` vào `/kaggle/tmp`.** Cả bộ khoảng 35 GB, vượt giới hạn 20 GB
của `/kaggle/working`:

```bash
mkdir -p /kaggle/tmp/models && ln -sfn /kaggle/tmp/models models
```

**2. (Chỉ khi tải Gemma) Đặt token Hugging Face.** Repo Gemma là gated: chấp nhận license trên trang
model trước, rồi dùng một token loại *Read* (trên Kaggle: lưu ở Secrets, đừng ghi vào notebook):

```bash
export HF_TOKEN=...
```

**3. Tải.**

Liệt kê các model và cái nào đã tải
```bash
python scripts/download_models.py --list # xem tên model và commit đã pin
```

Tải tất cả các model:
```bash
python scripts/download_models.py # mọi model (~35 GB)
```

Tải 1 hoặc vài model:
```bash
python scripts/download_models.py --model qwen3-4b-q4_k_m # bao nhiêu model thì liệt kê sau tag --model
```

*Model nào tải lỗi thì script vẫn tải tiếp các model sau, rồi in danh sách model lỗi.*

## Chạy

Cần môi trường đầy đủ và model đã tải. `--manifest` là bắt buộc với mọi lệnh trừ `--list`.

**Chạy mọi model:**
```bash
python run.py --manifest data/manifest.jsonl                                  
```

**Chạy 1 hoặc vài model:**
```bash
python run.py --manifest data/manifest.jsonl --model qwen3-4b-q4_k_m   # bao nhiêu model thì liệt kê sau tag --model
```


**Kiểm tra các model có nạp và trả lời được không:**

Cách 1 - Cờ `--probe`: Mỗi model trả lời 2 mẫu (1 en, 1 vi); `report-probe/probe.md` ghi model nào chạy được và thời gian ước tính cho lượt đầy đủ
```bash
python run.py --manifest data/manifest.jsonl --probe
```

Cách 2: Chạy thử nhanh một model trên 5 mẫu đầu
```bash
python run.py --manifest data/manifest.jsonl --model qwen3-4b-q4_k_m --limit 5 --output /tmp/smoke
```

**Xem danh sách các model:**
```bash
python run.py --list
```



Model nào nạp lỗi thì bị bỏ qua, lý do được ghi vào `summary.md`. Mọi cờ:

| Cờ | Ý nghĩa | Mặc định |
|---|---|---|
| `--manifest` | **bắt buộc** (trừ `--list`): dataset đầu vào, đúng format ở [docs/DATASET.md](docs/DATASET.md) | |
| `--model NAME ...` | chỉ chạy các model này | tất cả |
| `--list` | liệt kê model rồi thoát | |
| `--check_data` | kiểm `--manifest` rồi thoát, không chạy model | |
| `--limit N` | chỉ dùng N mẫu đầu (chạy thử) | toàn bộ |
| `--probe` | 1 lần trên mẫu en đầu và mẫu vi đầu, không warm-up; ghi `probe.md` kèm thời gian ước tính cho lượt đầy đủ | tắt; report vào `report-probe/` |
| `--warmup true\|false` | chạy `run.warmup_samples` mẫu đầu một lần trước khi đo, không ghi lại | `true` |
| `--registry` · `--output` · `--threads` | registry · thư mục report · số thread | `registry.yaml` · `report/` · `run.num_threads` |

Tham số của model không có cờ CLI: chúng nằm trong `registry.yaml`.
