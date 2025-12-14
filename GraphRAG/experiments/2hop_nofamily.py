import json
import os
import sys
import time
import re
import difflib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ablation.query_no_family_2hop import (
    fpt_generate_cypher, 
    run_query, 
    classify_question_type, 
    KG_SCHEMA
)

# Nếu bạn có llm_generate_answer, fallback_llm_answer riêng cho 2hop thì import ở đây
# Nếu không, bạn có thể dùng lại các hàm trả lời LLM cũ hoặc chỉ trả về raw query_results

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/dongyi_all_questions.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'ablation_study', 'llama-2hop-nofamily')
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, 'checkpoint.json')
DETAILED_LOG_FILE = os.path.join(OUTPUT_DIR, 'detailed_log.json')

MODEL_NAME = "Llama-3.3-70B-Instruct"
API_KEY = "sk-wWvOPiZuiG3tH-aLYlh-8g"

def normalize(text):
    if isinstance(text, list):
        text = ','.join([str(x) for x in text])
    return re.sub(r'[^\w\s,]', '', str(text).strip().lower())

def is_answer_correct(query_results, reference_answer):
    # Lấy tất cả value từ query_results (list các dict)
    if not query_results:
        return False
    # Gom tất cả value thành 1 list
    items = []
    for row in query_results:
        if isinstance(row, dict):
            for v in row.values():
                if isinstance(v, list):
                    items.extend([str(x).strip() for x in v if x])
                elif v:
                    items.append(str(v).strip())
        elif row:
            items.append(str(row).strip())
    # Chuẩn hóa
    gen = normalize(items)
    ref = normalize(reference_answer)
    # So sánh exact hoặc set
    if gen == ref:
        return True
    gen_set = set([x.strip() for x in gen.split(',') if x.strip()])
    ref_set = set([x.strip() for x in ref.split(',') if x.strip()])
    if gen_set and ref_set and gen_set == ref_set:
        return True
    if gen_set and ref_set and ref_set.issubset(gen_set):
        return True
    # Fuzzy match
    ratio = difflib.SequenceMatcher(None, gen, ref).ratio()
    if ratio >= 0.85:
        return True

    # --- BỔ SUNG: So sánh set giá trị thực tách từ reference_answer ---
    gen_set = set([normalize(x) for x in items if x])
    ref_set = set(extract_values_from_answer(reference_answer))
    if gen_set and ref_set and gen_set == ref_set:
        return True
    if gen_set and ref_set and ref_set.issubset(gen_set):
        return True

    return False


class GraphRAG_Experiment3_Advanced:
    
    def __init__(self):
        self.results = []
        self.last_index = -1
        self.detailed_logs = []
        
    def load_checkpoint(self):
        if os.path.exists(CHECKPOINT_FILE):
            try:
                with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                    checkpoint = json.load(f)
                self.results = checkpoint.get('results', [])
                self.last_index = checkpoint.get('last_index', -1)
                
                if os.path.exists(DETAILED_LOG_FILE):
                    with open(DETAILED_LOG_FILE, 'r', encoding='utf-8') as f:
                        self.detailed_logs = json.load(f)
                
                return True
            except:
                return False
        return False
    
    def save_checkpoint(self):
        try:
            checkpoint = {
                'last_index': self.last_index,
                'results': self.results,
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                'total_processed': len(self.results)
            }
            with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
                json.dump(checkpoint, f, ensure_ascii=False, indent=2)
        except:
            pass
    
    def save_detailed_log(self, log_entry):
        try:
            self.detailed_logs.append(log_entry)
            with open(DETAILED_LOG_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.detailed_logs, f, ensure_ascii=False, indent=2)
        except:
            pass
    
    def has_real_data(self, results):
        if not results:
            return False
        for row in results:
            if isinstance(row, dict):
                for v in row.values():
                    if isinstance(v, list) and any(x for x in v):
                        return True
                    elif v not in (None, '', [], {}):
                        return True
            elif row not in (None, '', [], {}):
                return True
        return False
    
    def process_query(self, item, idx):
        question = item.get('question', '')
        reference_answer = item.get('answer', '')
        
        log_entry = {
            'id': idx + 1,
            'question': question,
            'reference_answer': reference_answer,
            'cypher_query': '',
            'query_results': [],
            'generated_answer': '',
            'total_tokens': 0,
            'status': 'processing'
        }
        
        qtype, sub_type = classify_question_type(question)
        log_entry['question_type'] = f"{qtype}_{sub_type}"
        
        # === BƯỚC 1: Sinh Cypher ===
        try:
            cypher = fpt_generate_cypher(question, KG_SCHEMA, qtype, sub_type)
            cypher_tokens = 150
            log_entry['cypher_query'] = cypher
            log_entry['cypher_tokens'] = cypher_tokens
        except Exception:
            cypher = None
            cypher_tokens = 0
        
        # === BƯỚC 2: Thực thi query ===
        if cypher:
            results = run_query(cypher)
            if self.has_real_data(results):
                log_entry['query_results'] = results[:5]
                log_entry['total_results'] = len(results)
            else:
                results = None
        else:
            results = None

        # === BƯỚC 3: Sinh câu trả lời ===
        answer = None
        answer_tokens = 0

        if results:
            # Lấy tất cả value chính, nối lại thành chuỗi
            items = []
            for row in results[:5]:
                if isinstance(row, dict):
                    for v in row.values():
                        if isinstance(v, list):
                            items.extend([str(x).strip() for x in v if x])
                        elif v:
                            items.append(str(v).strip())
                elif row:
                    items.append(str(row).strip())
            answer = ', '.join(items)
            log_entry['generated_answer'] = answer
            log_entry['answer_tokens'] = 0
            log_entry['status'] = 'success'
        else:
            answer = ""
            log_entry['generated_answer'] = answer
            log_entry['answer_tokens'] = 0
            log_entry['status'] = 'fallback'
        
        log_entry['total_tokens'] = cypher_tokens + answer_tokens
        
        self.save_detailed_log(log_entry)
        
        is_correct = is_answer_correct(results[:5] if results else [], reference_answer)
        
        return {
            'id': idx + 1,
            'question': question,
            'reference_answer': reference_answer,
            'query_results': results[:5] if results else [],
            'generated_answer': answer,
            'total_tokens': cypher_tokens + answer_tokens,
            'status': log_entry['status'],
            'is_correct': is_correct
        }
    
    def run(self, data, test_size=None):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        has_checkpoint = self.load_checkpoint()
        
        if test_size:
            data = data[:test_size]
        
        start_idx = self.last_index + 1 if has_checkpoint else 0
        
        if start_idx >= len(data):
            print("✅ Hoàn thành")
            return self.results
        
        print(f"Experiment 3 - Processing {len(data)} queries (from #{start_idx + 1})")
        
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {}
            
            for idx in range(start_idx, len(data)):
                item = data[idx]
                future = executor.submit(self.process_query, item, idx)
                futures[future] = idx
            
            # Progress bar
            with tqdm(total=len(data) - start_idx, desc="Processing", unit="query") as pbar:
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        result = future.result()
                        self.results.append(result)
                        self.last_index = max(self.last_index, idx)
                        
                        if (len(self.results)) % 10 == 0:
                            self.save_checkpoint()
                        
                        pbar.update(1)
                    except Exception as e:
                        print(f"Error at {idx}: {e}")
        
        self.save_final_results()
        return self.results
    
    def save_final_results(self):
        results_file = f"{OUTPUT_DIR}/results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        total_tokens = sum(r['total_tokens'] for r in self.results)
        success_count = sum(1 for r in self.results if r['status'] == 'success')
        fallback_count = sum(1 for r in self.results if r['status'] == 'fallback')
        
        summary = {
            "status": "COMPLETED",
            "total_queries": len(self.results),
            "success_from_kg": success_count,
            "fallback_to_llm": fallback_count,
            "total_answered": success_count + fallback_count,
            "failed": len(self.results) - success_count - fallback_count,
            "total_tokens": total_tokens,
            "avg_tokens_per_query": round(total_tokens / len(self.results), 2) if self.results else 0,
            "test_date": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        summary_file = f"{OUTPUT_DIR}/summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ Done: {len(self.results)} queries")
        print(f"   Success (KG): {success_count} ({success_count/len(self.results)*100:.1f}%)")
        print(f"   Fallback (LLM): {fallback_count} ({fallback_count/len(self.results)*100:.1f}%)")
        print(f"   Total Answered: {success_count + fallback_count}")
        print(f"   Tokens: {total_tokens:,}")
        print(f"   → {results_file}")
        
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)


def extract_values_from_answer(answer):
    # Tách các giá trị thực từ đáp án chuẩn dạng: "Tên khoa học: X. Chữa bệnh: Y, Z"
    import re
    fields = re.split(r'\.\s*', answer)
    values = []
    for field in fields:
        if ':' in field:
            _, val = field.split(':', 1)
            vals = [v.strip() for v in val.split(',') if v.strip()]
            values.extend(vals)
        else:
            vals = [v.strip() for v in field.split(',') if v.strip()]
            values.extend(vals)
    return [normalize(v) for v in values if v]


def main():
    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ File not found: {DATA_BENCHMARK}")
        return
    
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    exp = GraphRAG_Experiment3_Advanced()
    
    exp.run(data)


if __name__ == "__main__":
    main()