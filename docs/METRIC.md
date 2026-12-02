# Metric

Hai nhóm: **chất lượng câu trả lời** (trên `data/manifest.jsonl`) và **tài nguyên**.
Không gộp thành một điểm. Mọi tỉ lệ là **micro**: cộng tử số của mọi mẫu, cộng mẫu số của mọi mẫu, rồi mới chia.

## Chuẩn hoá

`normalize(s)`: NFC → chữ thường → mọi dấu câu thành khoảng trắng → gộp khoảng trắng.
**Giữ dấu thanh**: `hóa` ≠ `hoa`. Áp dụng như nhau cho output của model, `key_points` và câu từ chối.

## Chất lượng câu trả lời

| Metric | Công thức | Trên các mẫu |
|---|---|---|
| **Key-point recall** | Σ key point tìm thấy trong output / Σ key point | `answer` khác rỗng và có `key_points` |
| **Refusal accuracy** | số output là câu từ chối / số mẫu | `answer` rỗng (không trả lời được) |
| **False refusal rate** | số output là câu từ chối / số mẫu | `answer` khác rỗng |
| **Language match** | số output đúng ngôn ngữ `lang` / số mẫu | mọi mẫu |
| **Answer length** | trung bình và p95 số token model sinh ra | mọi mẫu |

- **Key point tìm thấy**: `normalize(key_point)` là chuỗi con của `normalize(output)`. Diễn đạt khác đi thì không được tính.
- **Câu từ chối**: output chứa câu từ chối cố định mà system prompt yêu cầu
  (`Sorry, I don't have that information.` / `Xin lỗi, tôi không có thông tin này.`),
  hoặc một biến thể trong danh sách cố định ở `scoring.py`. Danh sách giống nhau cho mọi model.
- **Ngôn ngữ của output**: `vi` nếu ít nhất 5% chữ cái là chữ riêng của tiếng Việt
  (ă â đ ê ô ơ ư và nguyên âm có dấu thanh), ngược lại là `en`.
- Mỗi bảng có ba phần: toàn bộ dataset, theo `lang`, theo `venue_type`. Bên cạnh mỗi tỉ lệ ghi số đếm thô.
  Output từng mẫu được lưu trong `per_sample/` để soát lại.

## Tài nguyên

| Metric | Cách đo |
|---|---|
| `precision` | precision của trọng số và phép tính (vd. `fp16`, `awq-int4`, `gguf-q4_k_m`) |
| p50 / p95 latency | thời gian mỗi request, từ lúc gửi prompt đến token cuối (batch 1, greedy) |
| TTFT p50 | thời gian đến token đầu tiên |
| `throughput` | Σ token sinh ra / Σ thời gian decode (token/s) |
| RAM + VRAM @peaksum | RAM + VRAM cao nhất **tại cùng một thời điểm** khi model sinh câu trả lời (warm-up + lượt đo, không tính lúc nạp); so với ngân sách bộ nhớ hợp nhất của Orin Nano (~6 GB) |
| RAM @peaksum · VRAM @peaksum | hai phần của tổng trên, đọc ở chính lần đo đó, nên cộng lại đúng bằng tổng |
| RAM @peakself · VRAM @peakself | đỉnh riêng của từng giá trị trong cả lượt chạy (kể cả lúc nạp); RAM = VmHWM. Chỉ để chẩn đoán: hai đỉnh ở hai thời điểm khác nhau, **không cộng lại** |
| `model_size` | tổng dung lượng file trọng số trên đĩa |

Cách đo bộ nhớ: cứ 0,1 s, một thread nền đọc RAM hiện tại của process (VmRSS) và VRAM của process
(`nvidia-smi`) trong cùng một lần đo, rồi cộng lại; giữ tổng lớn nhất trong pha sinh câu trả lời.
RAM @peakself thường là đỉnh lúc nạp, khi trọng số có mặt ở cả RAM lẫn VRAM trước khi bản trên RAM được
giải phóng.
Orin Nano chỉ có một vùng nhớ, nên điều cần biết là tổng dùng **cùng lúc**, không phải tổng của hai
đỉnh xảy ra ở hai thời điểm khác nhau. Giải thích chi tiết: `private/memory-explained.md`.

Số tài nguyên đo trên Kaggle T4. Chúng dùng để so các model với nhau, không phải số tuyệt đối của Orin.

## Cách đo

Mỗi model chạy trong một process riêng: nạp model → warm-up `run.warmup_samples` mẫu đầu (không ghi
lại) → **một lượt** qua toàn bộ dataset, cho cả điểm chất lượng lẫn tài nguyên. Giải mã greedy, tối đa
`run.max_new_tokens` token. Prefix cache bị tắt nên mọi request đều đo từ đầu. Đồng hồ chỉ bao lời
gọi sinh câu trả lời; phần chấm điểm nằm ngoài.
