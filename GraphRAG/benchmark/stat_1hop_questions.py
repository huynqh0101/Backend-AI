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
        print(f"  - {qtype}: {count}")

if __name__ == "__main__":
    questions = load_questions('../../data/benchmark/1hop.json')
    print_question_stats(questions)