# Code base — kiến trúc và phụ thuộc

Đi kèm [PIPELINE.md](PIPELINE.md) (quy trình), [METRIC.md](METRIC.md) (cách chấm) và
[DATASET.md](DATASET.md) (format dữ liệu). File này trả lời ba câu: *code nằm ở đâu*, *tầng nào gọi
tầng nào*, *ranh giới nào không được vượt*. Docstring và thông báo của code viết bằng tiếng Anh; tài
liệu trong `docs/` giữ tiếng Việt.

## Bốn tầng

```
  ENTRY      run.py                         scripts/download_models.py (độc lập)
                │
  ĐIỀU PHỐI  harness/  cli · dataset · registry · runner · prompt · report · probe    biết *quy trình*, không biết backend
                │
  ADAPTER    adapters/  base · qwen3 · qwen2_5 · gemma3 · llama3_2 · seallm_v3
                │
  BACKEND    adapters/backends.py   llama.cpp · transformers · ChatAdapter (lớp cha của mọi adapter)
                │
  LÁ         scoring.py · cuda_env.py

  DỮ LIỆU    data/  venues/*.yaml → manifest.jsonl
                    prepare_dataset.py   (tooling, ngoài đường đo)
```

Mũi tên chỉ **hướng gọi**, không có cạnh đi ngược lên. `scoring.py` không import gì trong dự án.
Harness chỉ đọc `manifest.jsonl` được truyền bằng `--manifest`, không import gì trong `data/`.

## Vai trò từng file

| File | Trách nhiệm |
|---|---|
| `run.py` | entry: đặt `LD_LIBRARY_PATH` rồi exec lại chính mình, sau đó giao cho `harness.cli` |
| `harness/cli.py` | parse cờ · kiểm dataset · nạp registry · **spawn mỗi model một process** (`--single`, ẩn) · gom kết quả · ghi report · mã thoát. `--probe` chọn mẫu `en` đầu và `vi` đầu |
| `harness/dataset.py` | **kiểm manifest trước khi nạp model** (mọi dataset đúng format): schema, thứ tự cột, `id` trùng, giá trị `lang` / `venue_type`, context rỗng hoặc quá dài. Lỗi thì dừng; điều người kiểm nên xem chỉ là ghi chú |
| `harness/registry.py` | đọc + **validate** `registry.yaml` theo `adapters.BACKENDS`, dựng `ModelSpec[]` |
| `harness/runner.py` | nạp manifest · `ModelSpec` / `RunContext` / `ModelResult` · nạp → warm-up → 1 lượt đo cho một model · chấm từng mẫu · đo resource · ghi chú · trạng thái `ok` / `unavailable` / `load_failed` / `run_failed` |
| `harness/prompt.py` | system prompt en/vi (KB + câu từ chối) và message user |
| `harness/report.py` | `summary.md`, `quality.csv`, `resource.csv`, `per_sample/`, `probe.md` |
| `harness/probe.py` | `peak_rss_mb` (VmHWM), `MemorySampler` (RAM + VRAM cùng một lần đọc, theo pha `load` / `gen`; VRAM per-process hoặc device delta), trạng thái GPU, fingerprint máy |
| `adapters/base.py` | interface `Adapter`, `Generation`, `ModelUnavailable`, đo dung lượng trọng số |
| `adapters/__init__.py` | `FACTORIES` (tên adapter → lớp) · `COMMON_KEYS` · `BACKENDS` (hợp đồng key của `config` và các `precision` chạy được theo backend) |
| `adapters/backends.py` | `LlamaCppBackend`, `TransformersBackend`: nạp, decode greedy, đo TTFT, đếm token; `ChatAdapter`: lớp cha nối adapter với backend |
| `adapters/<model>.py` | chỉ phần riêng của model: tham số chat template, sửa message (`prepare`), làm sạch output (`postprocess`) |
| `scoring.py` | `normalize` · `REFUSALS` · `score_record` (key point, từ chối, ngôn ngữ) · `Aggregate` (micro) · `by_group` · `percentile` |
| `cuda_env.py` | tìm thư viện CUDA của env rồi `execv` lại tiến trình |
| `scripts/download_models.py` | tải model (pin commit Hugging Face) vào đúng đường dẫn của registry |
| `data/prepare_dataset.py` | `fetch` nguồn đã pin revision · `build` YAML của từng địa điểm → `manifest.jsonl` |
| `tests/controls.py` | adapter đối chứng `oracle` / `dummy`, chỉ đăng ký khi chạy test |
| `tests/test_*.py` | hàm chấm · harness + CLI trên adapter đối chứng · sampler bộ nhớ · registry · kiểm dataset |

## Ranh giới bất biến

| Ranh giới | Vì sao | Test chặn |
|---|---|---|
| `scoring.py` không import gì trong dự án | mọi model phải được chấm bằng cùng một hàm, không phụ thuộc harness | `test_scoring_imports_nothing_from_the_project` |
| Key point chỉ tính khi khớp nguyên văn sau chuẩn hoá | chấm xác định, không cần model phụ | `test_paraphrase_is_not_credited`, `test_whole_tokens_only` |
| Mọi model nhận cùng prompt từ `harness/prompt.py` | khác prompt thì không so được | `test_prompt_carries_context_question_and_refusal` |
| `harness/` không có `if model == ...` | thêm model không phải sửa harness | rà soát thủ công |
| `precision` báo cáo phải là precision thật sự chạy, và backend phải chạy được nó | cột `precision` không được nói sai | `test_rejections` |
| Mọi model trong registry có recipe tải | `download_models.py` tải đủ những gì registry cần | `test_every_model_has_a_download_recipe` |
| Chỉ adapter đối chứng đặt `needs_ground_truth = True` | adapter thật không bao giờ được thấy đáp án | đối chứng nằm ngoài `adapters/` |
| RAM và VRAM @peaksum đọc trong cùng một lần lấy mẫu | đỉnh của tổng, không phải tổng các đỉnh | `test_peak_of_sum_not_sum_of_peaks` |
| Dataset lỗi thì không model nào được nạp | không phí GPU-giờ cho một lần chạy sai | `test_errors`, `test_manifest_required` |

## Một lần chạy, theo thứ tự gọi

1. `run.py` → `cuda_env.ensure_process_env(...)`: exec lại chính nó với `LD_LIBRARY_PATH` trỏ vào thư
   viện CUDA của env, **trước** khi bất kỳ thư viện CUDA nào được nạp.
2. `harness.cli.main()`: thiếu `--manifest` (trừ `--list`) thì dừng. `--check_data` thì chỉ chạy
   `dataset.check()` rồi thoát.
3. `registry.load(path, only=--model)`: đọc YAML, validate, dựng `ModelSpec[]`.
4. `dataset.check(manifest)`: có lỗi thì dừng, chưa nạp model nào.
5. `run_isolated()` spawn `python -m harness.cli --single <name> --out <pickle> ...` cho **từng** model.
6. Trong process con: `build_context()` dựng `RunContext` (records, warm-up, `max_new_tokens`, số
   thread) → `run_model()`:
   - `MemorySampler.start()` ở pha `load`;
   - `adapters.create(name)`, rồi `adapter.load(config)`;
   - `sampler.set_phase("gen")`, rồi warm-up;
   - 1 lượt đo: với mỗi mẫu, `build_messages()` → `adapter.generate()` (đồng hồ) → `scoring.score_record()`;
   - `sampler.stop()`, `_resource()`, `_notes()`, `adapter.close()`.
7. Process cha gom `ModelResult`. Model không đo được thì in lý do và chạy tiếp. Sau đó
   `report.write_all()` (hoặc `report.write_probe()` với `--probe`), rồi thoát mã 1 nếu không model
   nào đo được.

## Thêm một model

1. **Model đã có adapter** (vd. một precision khác của Qwen3):
   - thêm một mục vào `models` trong `registry.yaml` (`name` + `config`);
   - thêm một recipe (repo + commit + file + thư mục) vào `MODELS` trong `scripts/download_models.py`.

   Không sửa harness.
2. **Model mới**:
   - viết `adapters/<model>.py`: lớp con của `ChatAdapter`, chỉ ghi đè phần riêng của model
     (`chat_template_kwargs`, `prepare`, `postprocess`); model dùng chat template chuẩn thì lớp rỗng;
   - thêm một dòng vào `FACTORIES` trong `adapters/__init__.py`;
   - rồi làm như bước 1. Không sửa `harness/`.
3. **Runtime mới** (vd. vLLM, ONNX): thêm một lớp backend có `chat`, `weights_mb`, `close` vào
   `adapters/backends.py`, đăng ký trong `BACKENDS` của `backends.py`, và khai hợp đồng key cùng các
   `precision` chạy được trong `BACKENDS` của `adapters/__init__.py`. Backend phải decode greedy và
   không dùng lại cache giữa các request.
4. Kiểm tra:
   ```bash
   python -m unittest discover -s tests -t .
   python scripts/download_models.py --model <name>
   python run.py --manifest data/manifest.jsonl --model <name> --probe
   ```
