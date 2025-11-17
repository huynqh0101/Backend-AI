import os
import json
import time
import google.generativeai as genai
from langchain_community.graphs import Neo4jGraph
from rouge import Rouge
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
import nltk
from neo4j import GraphDatabase

nltk.download("wordnet")

# --- Config ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "AlzaSyDzXNvpMiLV9jbMUo-eZUcCxNXbXp2S4Ao")
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "huy1552004"
DATASET_PATH = "data/benchmark/1hop.json"
RESULTS_PATH = "results/gemini_graph_eval.json"

# --- Init ---
genai.configure(api_key=GOOGLE_API_KEY)
rouge = Rouge()
smoothing_function = SmoothingFunction().method1
#graph = Neo4jGraph(url=NEO4J_URI, username=NEO4J_USER, password=NEO4J_PASSWORD)

driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "huy1552004"))

def get_scores(hypothesis, reference):
    hypothesis_tokens = hypothesis.split()
    reference_tokens = reference.split()
    bleu = sentence_bleu([reference_tokens], hypothesis_tokens, smoothing_function=smoothing_function)
    rouge_score = rouge.get_scores(hypothesis, reference)[0]["rouge-l"]["f"]
    meteor = meteor_score([reference_tokens], hypothesis_tokens)
    return bleu, rouge_score, meteor

def gemini_generate_cypher(question, schema):
    prompt = f"""
Bạn là chuyên gia Neo4j Cypher. Dựa trên schema sau, hãy sinh một Cypher query để trả lời câu hỏi.
Schema:
{schema}

Câu hỏi: {question}

Chỉ trả về Cypher query, không giải thích.
"""
    model = genai.GenerativeModel(model_name="gemini-pro")
    response = model.generate_content([prompt])
    cypher = response.text.strip()
    # Lấy phần Cypher nếu có markdown
    if "```" in cypher:
        cypher = cypher.split("```")[1].replace("cypher", "").strip()
    return cypher

def run_query(cypher, database="dongyi"):
    with driver.session(database=database) as session:
        result = session.run(cypher)
        return [dict(record) for record in result]

def main():
    # Đọc dataset
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    test_set = data.get("test", [])[:20]  # Đánh giá 20 mẫu đầu tiên

    # Lấy schema từ file hoặc hardcode
    schema = """
NODES:
- CÂY_THUỐC {tên_chính, tên_khoa_học, mô_tả, tính_vị_tác_dụng, công_dụng, liều_dùng}
- BÀI_THUỐC {tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý}
- NGUYÊN_LIỆU {tên_nguyên_liệu}
- BỆNH {tên_bệnh, mô_tả}
- TRIỆU_CHỨNG {mô_tả}
- CÔNG_HIỆU {tên_công_hiệu}
RELATIONSHIPS:
- (CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC {tên})
- (NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)
- (BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU {liều_lượng}]->(NGUYÊN_LIỆU)
- (BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
"""

    results = []
    inference_times = []
    for item in test_set:
        question = item.get("question")
        ground_truth = item.get("answers", [""])[0] if "answers" in item else ""
        start_time = time.time()
        cypher = gemini_generate_cypher(question, schema)
        print(f"\nQ: {question}\nCypher: {cypher}")
        query_result = run_query(cypher, database="dongyi")
        end_time = time.time()
        inference_times.append(end_time - start_time)
        # Tổng hợp kết quả thô
        result_text = json.dumps(query_result, ensure_ascii=False)
        bleu, rouge_score, meteor = get_scores(result_text, ground_truth)
        results.append({
            "question": question,
            "cypher": cypher,
            "query_result": query_result,
            "ground_truth": ground_truth,
            "BLEU": bleu,
            "ROUGE": rouge_score,
            "METEOR": meteor
        })

    # Lưu kết quả
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved results to {RESULTS_PATH}")
    print(f"Average inference time: {sum(inference_times)/len(inference_times):.2f}s")

if __name__ == "__main__":
    main()