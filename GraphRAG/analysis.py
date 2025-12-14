import json
import os

files = [
    ("2hop_deepseek", r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\results\judge_deepseek_2hop\judge_results2.json"),
    ("2hop_llama", r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\results\judge_llama_llama_2hop\judge_results2.json"),
    ("1hop_deepseek", r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\Result_1hop\judge_deepseek\judge_results_1hop_deepseek.json"),
    ("1hop_llama", r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\Result_1hop\judge_llama\judge_results_1hop_llama.json"),
]

def analyze_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    llm_right_graphrag_wrong = []
    for item in data:
        judgment = item.get("judgment", {})
        winner = str(judgment.get("winner", "")).strip().upper()
        # LLM đúng, GraphRAG sai: LLM là B, GraphRAG là A
        if winner == "B":
            llm_right_graphrag_wrong.append({
                "question": item.get("question", ""),
                "reference_answer": item.get("reference_answer", ""),
                "graphrag_answer": item.get("graphrag_answer", item.get("answer_a", "")),
                "llm_answer": item.get("llm_answer", item.get("answer_b", "")),
                "score_graphrag": judgment.get("score_graphrag", ""),
                "score_llm": judgment.get("score_llm", ""),
                "reason": judgment.get("reason", "")
            })
    return llm_right_graphrag_wrong

def main():
    for name, path in files:
        if not os.path.exists(path):
            print(f"Không tìm thấy file: {path}")
            continue
        wrongs = analyze_file(path)
        print(f"\n{name}: Số câu LLM đúng, GraphRAG sai: {len(wrongs)}")
        out_path = f"llm_right_graphrag_wrong_{name}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(wrongs, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()