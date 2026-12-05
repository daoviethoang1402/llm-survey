# Dữ liệu đầu vào

Dataset là một file `manifest.jsonl`, truyền vào bằng `--manifest` (bắt buộc). Muốn nạp dataset nào
cũng được, miễn đúng format dưới đây. Mỗi lần chạy, harness kiểm manifest **trước khi nạp model nào**
([harness/dataset.py](../harness/dataset.py)); có lỗi thì dừng. `--check_data` chỉ kiểm rồi thoát.

Bộ dữ liệu đi kèm (nguồn, trạng thái kiểm định, cách tạo lại) được mô tả ở
[data/README.md](../data/README.md).

## Cột trong `manifest.jsonl`

Mỗi dòng là một câu hỏi. **Các cột bắt buộc đứng đầu, đúng thứ tự**; các cột tuỳ chọn theo sau.
Context lặp lại ở mọi dòng của cùng địa điểm (~2–3 KB mỗi dòng); vì chỉ `build` ghi ra file này nên
các bản lặp không thể lệch nhau.

| Cột | Bắt buộc | Kiểu | Nội dung |
|---|---|---|---|
| `id` | ✅ | chuỗi | `<venue>-<lang>-<nnn>`; cùng `<nnn>` = cùng câu hỏi ở hai ngôn ngữ |
| `lang` | ✅ | chuỗi | `vi` / `en`: ngôn ngữ của câu hỏi và của KB |
| `venue_type` | ✅ | chuỗi | `restaurant` / `hotel` / `school`; `public` cho benchmark công khai không gắn với địa điểm (vd. Wikipedia) |
| `context` | ✅ | chuỗi | KB của địa điểm, đưa nguyên văn vào system prompt |
| `question` | ✅ | chuỗi | câu hỏi của người dùng |
| `answer` | ✅ | chuỗi | câu trả lời tham chiếu; **chuỗi rỗng = không trả lời được** |
| `key_points` | | danh sách chuỗi | các ý mà câu trả lời đúng phải có; viết đúng như trong `answer` |
| `source` | | object | `dataset`, `revision`, `entity` (nếu có), `qa` (doc/row nguồn của câu hỏi, hoặc `llm`) |
| `annotation_status` | | chuỗi | `reviewed` / `pending` |

```json
{"id": "hotel-harborlight-en-001", "lang": "en", "venue_type": "hotel", "context": "...", "question": "What time is check-in?", "answer": "Check-in is from 3 PM.", "key_points": ["3 PM"], "annotation_status": "pending"}
```

## Ràng buộc

| Chặn (lỗi) | Chỉ ghi chú |
|---|---|
| JSON hỏng, thiếu cột bắt buộc, sai thứ tự, cột lạ | câu trả lời được nhưng không có `key_points` |
| `id` trùng | câu không trả lời được nhưng có `key_points` |
| `lang`, `venue_type`, `annotation_status` ngoài tập cho phép | `key_points` không xuất hiện nguyên văn trong `answer` |
| `context` / `question` rỗng; `context` vượt 2048 token (ước lượng 3 ký tự/token) | số mẫu mỗi nhóm, số mẫu chưa `reviewed` |

## Thêm một dataset

1. **Dataset theo đúng format**:
   - tạo một file `.jsonl`, mỗi dòng một câu hỏi, các cột theo bảng ở trên, cột bắt buộc đứng đầu và đúng thứ tự;
   - câu không trả lời được: để `answer` rỗng, không có `key_points`;
   - câu trả lời được: ghi `key_points` đúng nguyên văn như trong `answer` và `context`.

   Không sửa harness.
2. **Thêm địa điểm vào bộ đi kèm**: làm theo mục *Thêm một địa điểm* trong
   [data/README.md](../data/README.md). Không sửa tay `data/manifest.jsonl`.
3. **`venue_type` mới**: thêm giá trị vào `VENUE_TYPES` trong `harness/dataset.py`.
4. **Ngôn ngữ mới**:
   - thêm vào `LANGS` trong `harness/dataset.py`;
   - thêm system prompt vào `SYSTEM` trong `harness/prompt.py`;
   - thêm câu từ chối vào `REFUSALS` (và biến thể vào `REFUSAL_VARIANTS`) trong `scoring.py`;
   - mở rộng cách nhận diện ngôn ngữ của output trong `scoring.py`, rồi cập nhật [METRIC.md](METRIC.md).
5. Kiểm tra:
   ```bash
   python run.py --manifest <file>.jsonl --check_data
   python run.py --manifest <file>.jsonl --probe
   ```
