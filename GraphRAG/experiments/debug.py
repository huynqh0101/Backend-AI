import json

# Đọc file JSON
with open('ket_qua_thuc_nghiem_rank.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Lọc các câu hỏi mà graphrag['hit'] == False
failed_questions = []
for item in data:
    if not item['graphrag']['hit']:
        failed_questions.append(item['question'])

# In ra các câu hỏi
for q in failed_questions:
    print(q)