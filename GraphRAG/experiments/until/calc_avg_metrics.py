import json

input_files = [
    r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\Result_1hop\experiment3_deepseek_generation\results.json",
    r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\Result_1hop\experiment3_llama_generation\results.json",
    r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\Result_1hop\deepseek_zero_shot_v2.json",
    r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\Result_1hop\llama_zero_shot_v2.json",
    r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\results\exp_deepseek\results_2hop_scored.json",
    r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\results\exp_llama\results_2hop_scored.json",
    r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\results\experiment3_2hop_mixed_deepseek\results_scored.json",
    r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\results\experiment3_2hop_mixed_llama\results_scored.json"
]

def calc_metrics(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    bleu_list = []
    rouge_list = []
    meteor_list = []

    for item in data:
        bleu = item.get("BLEU")
        rouge = item.get("ROUGE")
        meteor = item.get("METEOR")
        if bleu is not None:
            bleu_list.append(float(bleu))
        if rouge is not None:
            rouge_list.append(float(rouge))
        if meteor is not None:
            meteor_list.append(float(meteor))

    avg_bleu = sum(bleu_list) / len(bleu_list) if bleu_list else 0
    avg_rouge = sum(rouge_list) / len(rouge_list) if rouge_list else 0
    avg_meteor = sum(meteor_list) / len(meteor_list) if meteor_list else 0

    result = [
        f"File: {file_path}",
        f"Trung bình BLEU: {avg_bleu:.4f}",
        f"Trung bình ROUGE: {avg_rouge:.4f}",
        f"Trung bình METEOR: {avg_meteor:.4f}",
        ""
    ]
    return "\n".join(result)

if __name__ == "__main__":
    log_lines = []
    for file_path in input_files:
        log_lines.append(calc_metrics(file_path))
    with open("avg_metrics_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print("Đã ghi kết quả vào avg_metrics_log.txt")