import json

input_files = [
    r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\Result_1hop\experiment3_deepseek_generation\results.json",
    r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\Result_1hop\experiment3_llama_generation\results2_adjusted.json",
    r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\Result_1hop\deepseek_zero_shot_v2.json",
    r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\Result_1hop\llama_zero_shot_v2.json"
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

    print(f"\nFile: {file_path}")
    print(f"Trung bình BLEU: {avg_bleu:.4f}")
    print(f"Trung bình ROUGE: {avg_rouge:.4f}")
    print(f"Trung bình METEOR: {avg_meteor:.4f}")

if __name__ == "__main__":
    for file_path in input_files:
        calc_metrics(file_path)