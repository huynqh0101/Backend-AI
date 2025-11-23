import json
import os
import sys
from tqdm import tqdm

# Import hàm truy vấn từ GraphRAG
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from query_Llama_v1 import fpt_generate_cypher, run_query, KG_SCHEMA

def check_match(ground_truth, chunk):
    if isinstance(ground_truth, str):
        gt_items = [x.strip().lower() for x in ground_truth.replace(' và ', ',').split(',') if x.strip()]
    else:
        gt_items = [str(x).strip().lower() for x in ground_truth]
    chunk_lower = chunk.lower()
    for gt in gt_items:
        if gt in chunk_lower:
            return True
    return False

def get_rank(ground_truth, chunks):
    if not chunks: return 0
    for i, chunk in enumerate(chunks):
        chunk_str = json.dumps(chunk, ensure_ascii=False) if isinstance(chunk, dict) else str(chunk)
        if check_match(ground_truth, chunk_str):
            return i + 1
    return 0

def rerun_false_questions(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # Lọc các câu graphrag bị miss
    false_items = [item for item in data if not item.get("graphrag", {}).get("hit", False)]
    print(f"Tổng số câu cần chạy lại (GraphRAG miss): {len(false_items)}")
    # Chạy lại truy vấn cho các câu miss
    for item in tqdm(false_items):
        question = item['question']
        ground_truth = item['ground_truth']
        cypher = fpt_generate_cypher(question, KG_SCHEMA)
        g_raw = run_query(cypher)
        # Gom nhóm kết quả thành 4 chunks như run_experiment2.py
        num_chunks = 4
        chunk_size = (len(g_raw) + num_chunks - 1) // num_chunks if g_raw else 1
        grouped_chunks = []
        for i in range(0, len(g_raw), chunk_size):
            batch = g_raw[i : i + chunk_size]
            batch_text = " | ".join([str(list(record.values())[0]) for record in batch])
            grouped_chunks.append(batch_text)
        g_chunks = grouped_chunks[:num_chunks]
        g_rank = get_rank(ground_truth, g_chunks)
        # Cập nhật lại kết quả
        item['graphrag'] = {
            "rank": g_rank,
            "hit": g_rank > 0,
            "chunks": g_chunks
        }
    # Gộp lại với các câu đã đúng
    merged = []
    miss_ids = set(item['id'] for item in false_items)
    for item in data:
        if item['id'] in miss_ids:
            # Đã cập nhật lại kết quả
            updated = next(x for x in false_items if x['id'] == item['id'])
            merged.append(updated)
        else:
            merged.append(item)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    print(f"Đã ghi kết quả mới vào: {output_file}")

if __name__ == "__main__":
    input_file = "ket_qua_thuc_nghiem_rank.json"      # File kết quả gốc
    output_file = "ket_qua_thuc_nghiem_rank.json"     # Ghi đè lên file gốc
    rerun_false_questions(input_file, output_file)