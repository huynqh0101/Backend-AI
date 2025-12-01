import json

# Đọc file JSON
with open('ket_qua_thuc_nghiem_rank2.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Lọc các câu hỏi không có kết quả (retrieved_chunks rỗng hoặc toàn bộ content rỗng)
failed_questions = []
for item in data:
    chunks = item.get("retrieved_chunks", [])
    if not chunks or all(c.get("content", "").strip() == "" for c in chunks):
        failed_questions.append(item["question"])

# In ra các câu hỏi
for q in failed_questions:
    print(q)