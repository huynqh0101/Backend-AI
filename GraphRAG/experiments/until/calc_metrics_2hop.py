import json
import os
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge import Rouge
from nltk.translate.meteor_score import meteor_score

# Đường dẫn các file kết quả cần đánh giá
input_files = [
    r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\results\exp_deepseek\results_2hop.json",
    r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\results\exp_llama\results_2hop.json",
    r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\results\experiment3_2hop_mixed_deepseek\results.json",
    r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\results\experiment3_2hop_mixed_llama\results.json"
]

def calculate_metrics(hypothesis, reference, rouge, smoothing):
    hyp = str(hypothesis).lower().strip()
    ref = str(reference).lower().strip()
    if not hyp or not ref:
        return 0.0, 0.0, 0.0
    hyp_tokens = hyp.split()
    ref_tokens = ref.split()
    try:
        bleu = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothing)
    except:
        bleu = 0.0
    try:
        rouge_score = rouge.get_scores(hyp, ref)[0]["rouge-l"]["f"]
    except:
        rouge_score = 0.0
    try:
        meteor = meteor_score([ref_tokens], hyp_tokens)
    except:
        meteor = 0.0
    return bleu, rouge_score, meteor

def evaluate_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rouge = Rouge()
    smoothing = SmoothingFunction().method1

    bleu_list, rouge_list, meteor_list = [], [], []

    for idx, item in enumerate(data):
        hyp = item.get("generated_answer") or item.get("answer") or ""
        ref = item.get("reference_answer") or item.get("answer") or ""
        bleu, rouge_score, meteor = calculate_metrics(hyp, ref, rouge, smoothing)
        bleu_list.append(bleu)
        rouge_list.append(rouge_score)
        meteor_list.append(meteor)
        # Ghi lại vào item nếu muốn lưu lại từng câu
        item["BLEU"] = bleu
        item["ROUGE"] = rouge_score
        item["METEOR"] = meteor

    avg_bleu = sum(bleu_list) / len(bleu_list) if bleu_list else 0
    avg_rouge = sum(rouge_list) / len(rouge_list) if rouge_list else 0
    avg_meteor = sum(meteor_list) / len(meteor_list) if meteor_list else 0

    print(f"\nFile: {os.path.basename(file_path)}")
    print(f"Trung bình BLEU: {avg_bleu:.4f}")
    print(f"Trung bình ROUGE: {avg_rouge:.4f}")
    print(f"Trung bình METEOR: {avg_meteor:.4f}")

    # Nếu muốn lưu lại file mới có các chỉ số này:
    out_path = file_path.replace(".json", "_scored.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu kết quả từng câu vào: {out_path}")

if __name__ == "__main__":
    for file_path in input_files:
        evaluate_file(file_path)