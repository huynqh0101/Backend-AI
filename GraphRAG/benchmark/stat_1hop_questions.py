import json
from collections import Counter

def load_questions(json_file):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def print_question_stats(data):
    print(f"Tổng số câu hỏi: {len(data)}\n")
    counter = Counter([q.get('question_type', 'UNKNOWN') for q in data])
    print("Thống kê số lượng câu hỏi theo dạng (question_type):")
    for qtype, count in counter.most_common():
        percent = count / len(data) * 100
        print(f"  - {qtype}: {count} ({percent:.2f}%)")

    # Bổ sung kiểm tra trường dữ liệu
    missing_fields = []
    for i, item in enumerate(data):
        if not all(k in item for k in ["question", "answer", "question_type"]):
            missing_fields.append(i)
    if missing_fields:
        print(f"\n❌ Thiếu trường dữ liệu ở các dòng: {missing_fields}")
    else:
        print("\nTất cả dòng đều đủ trường dữ liệu.")

    # Kiểm tra câu hỏi/đáp án rỗng
    empty_q = [i for i, item in enumerate(data) if not item.get("question", "").strip()]
    empty_a = [i for i, item in enumerate(data) if not str(item.get("answer", "")).strip()]
    if empty_q:
        print(f"❌ Câu hỏi rỗng ở dòng: {empty_q}")
    if empty_a:
        print(f"❌ Đáp án rỗng ở dòng: {empty_a}")
    if not empty_q and not empty_a:
        print("Không có câu hỏi/đáp án rỗng.")

    # Kiểm tra trùng lặp câu hỏi
    questions = [item.get("question", "") for item in data]
    dupes = [q for q, c in Counter(questions).items() if c > 1 and q.strip()]
    if dupes:
        print("\nCâu hỏi bị trùng lặp:")
        for q in dupes:
            print(f"   - {q}")
    else:
        print("\nKhông có câu hỏi trùng lặp.")

if __name__ == "__main__":
    questions = load_questions('../../data/benchmark/1hop.json')
    print_question_stats(questions)