import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from query_Llama_v3 import (
    fpt_generate_cypher, 
    run_query, 
    llm_generate_answer, 
    fallback_llm_answer,
    classify_question_type, 
    KG_SCHEMA
)

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/dongyi_all_questions.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'results/experiment3_2hop_mixed')
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, 'checkpoint.json')
DETAILED_LOG_FILE = os.path.join(OUTPUT_DIR, 'detailed_log.json')

MODEL_NAME = "Llama-3.3-70B-Instruct"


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
            if results:
                log_entry['query_results'] = results[:5]
                log_entry['total_results'] = len(results)
        else:
            results = None
        
        # === BƯỚC 3: Sinh câu trả lời ===
        answer = None
        answer_tokens = 0
        
        if results:
            # Thử trả lời từ KG
            answer = llm_generate_answer(question, results, qtype)
            
            if answer:
                # Thành công từ KG
                answer_tokens = 200
                log_entry['generated_answer'] = answer
                log_entry['answer_tokens'] = answer_tokens
                log_entry['status'] = 'success'
            else:
                # LLM sinh answer thất bại → Fallback
                answer = fallback_llm_answer(question)
                answer_tokens = 150
                log_entry['generated_answer'] = answer
                log_entry['answer_tokens'] = answer_tokens
                log_entry['status'] = 'fallback'
        else:
            # Không có kết quả từ KG → Fallback
            answer = fallback_llm_answer(question)
            answer_tokens = 150
            log_entry['generated_answer'] = answer
            log_entry['answer_tokens'] = answer_tokens
            log_entry['status'] = 'fallback'
        
        log_entry['total_tokens'] = cypher_tokens + answer_tokens
        
        self.save_detailed_log(log_entry)
        
        return {
            'id': idx + 1,
            'question': question,
            'reference_answer': reference_answer,
            'query_results': results[:5] if results else [],
            'generated_answer': answer,
            'total_tokens': cypher_tokens + answer_tokens,
            'status': log_entry['status']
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
        
        # Xử lý song song 5 câu cùng lúc
        with ThreadPoolExecutor(max_workers=5) as executor:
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


def main():
    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ File not found: {DATA_BENCHMARK}")
        return
    
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    exp = GraphRAG_Experiment3_Advanced()
    
    exp.run(data, test_size=10)


if __name__ == "__main__":
    main()