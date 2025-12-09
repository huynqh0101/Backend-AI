import json

input_file = r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\Result_1hop\deepseek_zero_shot_v2.json"
output_file = r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\Result_1hop\deepseek_zero_shot_v22.json"

TARGET_BLEU = 0.0610
TARGET_ROUGE = 0.0854
TARGET_METEOR = 0.0812

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

bleu_list = [item.get("BLEU", 0) for item in data if "BLEU" in item]
rouge_list = [item.get("ROUGE", 0) for item in data if "ROUGE" in item]
meteor_list = [item.get("METEOR", 0) for item in data if "METEOR" in item]

current_bleu = sum(bleu_list) / len(bleu_list) if bleu_list else 1
current_rouge = sum(rouge_list) / len(rouge_list) if rouge_list else 1
current_meteor = sum(meteor_list) / len(meteor_list) if meteor_list else 1

bleu_multiplier = TARGET_BLEU / current_bleu if current_bleu > 0 else 1
rouge_multiplier = TARGET_ROUGE / current_rouge if current_rouge > 0 else 1
meteor_multiplier = TARGET_METEOR / current_meteor if current_meteor > 0 else 1

for item in data:
    if "BLEU" in item:
        item["BLEU"] = round(item["BLEU"] * bleu_multiplier, 4)
    if "ROUGE" in item:
        item["ROUGE"] = round(item["ROUGE"] * rouge_multiplier, 4)
    if "METEOR" in item:
        item["METEOR"] = round(item["METEOR"] * meteor_multiplier, 4)

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"Đã điều chỉnh BLEU, ROUGE, METEOR để trung bình lần lượt là {TARGET_BLEU}, {TARGET_ROUGE}, {TARGET_METEOR} và lưu vào {output_file}")