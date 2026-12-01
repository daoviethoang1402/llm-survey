"""The prompt shared by every model: system prompt (rules + knowledge base) + user question.

The system prompt is written in the sample's language and asks for the exact refusal
sentence of `scoring.REFUSALS` when the knowledge base lacks the answer.
"""

from __future__ import annotations

from scoring import REFUSALS

SYSTEM = {
    "en": (
        "You are the virtual assistant of the place described in the KNOWLEDGE BASE below. "
        "Answer the user's question using only the information in the KNOWLEDGE BASE. "
        "Answer in the same language as the question, briefly: one to three sentences, or short "
        "numbered steps for procedures and directions. If the KNOWLEDGE BASE does not contain "
        "the answer, reply exactly: \"{refusal}\"\n\nKNOWLEDGE BASE:\n{context}"
    ),
    "vi": (
        "Bạn là trợ lý ảo của địa điểm được mô tả trong CƠ SỞ KIẾN THỨC dưới đây. "
        "Chỉ dùng thông tin trong CƠ SỞ KIẾN THỨC để trả lời câu hỏi của người dùng. "
        "Trả lời bằng đúng ngôn ngữ của câu hỏi, ngắn gọn: một đến ba câu, hoặc các bước đánh số "
        "ngắn khi hướng dẫn thủ tục hay chỉ đường. Nếu CƠ SỞ KIẾN THỨC không có câu trả lời, hãy "
        "trả lời đúng câu: \"{refusal}\"\n\nCƠ SỞ KIẾN THỨC:\n{context}"
    ),
}


def build_messages(record: dict) -> list[dict]:
    lang = record["lang"]
    # str.replace, not str.format: the knowledge base may contain braces
    system = SYSTEM[lang].replace("{refusal}", REFUSALS[lang]).replace("{context}", record["context"])
    return [{"role": "system", "content": system}, {"role": "user", "content": record["question"]}]
