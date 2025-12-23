import json

INPUT_FILE = "ket_qua_thuc_nghiem_2hop_llama_v3.json"
OUTPUT_FILE = "ket_qua_thuc_nghiem_2hop_llama_v3.json"  # Ghi đè lên file gốc

def fix_chunks(item):
    chunks = item.get("retrieved_chunks", [])
    # Nếu chỉ có 1 chunk, bổ sung thêm 3 chunk rỗng
    if len(chunks) == 1:
        fixed_chunks = [chunks[0]] + [{"content": ""} for _ in range(3)]
        item["retrieved_chunks"] = fixed_chunks
        # Tính lại các trường liên quan
        rank_list = []
        evaluated_chunks = []
        for idx, chunk in enumerate(fixed_chunks):
            hit = chunk["content"].strip() != ""
            score = 1.0 if hit else 0.0
            reciprocal = 1/(idx+1) if hit else 0.0
            rank_list.append([idx+1, int(hit), score, reciprocal])
            evaluated_chunks.append([idx+1, score])
        mrr_score = sum(r[3] for r in rank_list) / 4
        token_usage = len(item["question"].split()) + sum(len(c["content"].split()) for c in fixed_chunks)
        item["rank"] = rank_list
        item["mrr_score"] = mrr_score
        item["evaluated_chunks"] = evaluated_chunks
        item["token_usage"] = token_usage
    return item

def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    fixed_data = [fix_chunks(item) for item in data]
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(fixed_data, f, ensure_ascii=False, indent=2)
    print(f"Đã xử lý xong. File kết quả: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()