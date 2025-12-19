import json
import os
import sys
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# DeepSeek API Configuration
BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = os.getenv("FPT_API_KEY")
MODEL_NAME = "DeepSeek-V3"

# Initialize OpenAI Client
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/dongyi_all_questions.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'results/exp_deepseek')
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, 'checkpoint.json')
DETAILED_LOG_FILE = os.path.join(OUTPUT_DIR, 'detailed_log.json')


def clean_markdown(text):
    """Loại bỏ markdown formatting"""
    if not text:
        return text
    
    # Loại bỏ **bold**
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    
    # Loại bỏ *italic*
    text = re.sub(r'\*([^*]+)\*', r'\1', text)
    
    # Loại bỏ \n
    text = text.replace('\\n', ' ').replace('\n', ' ')
    
    # Loại bỏ nhiều khoảng trắng thành 1
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


class DeepSeek_Experiment3:
    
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
    
    def call_deepseek(self, prompt):
        """Gọi API DeepSeek với retry"""
        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=200,
                    top_p=0.85
                )
                answer = response.choices[0].message.content.strip()
                tokens = response.usage.total_tokens if hasattr(response, 'usage') else 0
                return answer, tokens
            except Exception as e:
                if attempt == 0:
                    time.sleep(2)
                    continue
                return "", 0
    
    def process_query(self, item, idx):
        question = item.get('question', '')
        reference_answer = item.get('answer', '')
        question_type = item.get('question_type', 'unknown')
        
        log_entry = {
            'id': idx + 1,
            'question': question,
            'reference_answer': reference_answer,
            'question_type': question_type,
            'generated_answer': '',
            'total_tokens': 0,
            'status': 'processing',
            'model': MODEL_NAME
        }
        
        # Prompt giống zero_shot_deepseek.py
        prompt = f"""Bạn là chuyên gia y học cổ truyền. Trả lời NGẮN GỌN, ĐÚNG TRỌNG TÂM.

Câu hỏi: {question}
Trả lời (1câu):"""
        
        try:
            start_time = time.time()
            answer, tokens = self.call_deepseek(prompt)
            inference_time = time.time() - start_time
            
            # Làm sạch markdown
            answer = clean_markdown(answer)
            
            log_entry['generated_answer'] = answer
            log_entry['total_tokens'] = tokens
            log_entry['inference_time'] = round(inference_time, 2)
            log_entry['status'] = 'success' if answer else 'failed'
            
        except Exception as e:
            log_entry['status'] = 'error'
            log_entry['error'] = str(e)
            answer = ""
            tokens = 0
        
        self.save_detailed_log(log_entry)
        
        return {
            'id': idx + 1,
            'question': question,
            'reference_answer': reference_answer,
            'question_type': question_type, 
            'generated_answer': answer,
            'total_tokens': tokens,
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
        
        print(f"Processing {len(data)} queries (from #{start_idx + 1})...")
        
        try:
            # Xử lý song song 3 câu cùng lúc
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = {}
                
                for idx in range(start_idx, len(data)):
                    item = data[idx]
                    future = executor.submit(self.process_query, item, idx)
                    futures[future] = idx
                
                # Progress bar - KHÔNG in error ra
                with tqdm(total=len(data) - start_idx, desc="Processing", unit="q") as pbar:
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
                            # Không in error, chỉ ghi vào log
                            pbar.update(1)
                        
                        time.sleep(0.3)
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Stopped by user (Ctrl+C)")
            print(f"Processed: {len(self.results)}/{len(data)} queries")
            self.save_checkpoint()
            print("✅ Checkpoint saved. Run again to continue.")
            return self.results
        
        self.save_final_results()
        return self.results
    
    def save_final_results(self):
        results_file = f"{OUTPUT_DIR}/results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        total_tokens = sum(r['total_tokens'] for r in self.results)
        success_count = sum(1 for r in self.results if r['generated_answer'])
        
        summary = {
            "status": "COMPLETED",
            "model": MODEL_NAME,
            "total_queries": len(self.results),
            "success": success_count,
            "failed": len(self.results) - success_count,
            "total_tokens": total_tokens,
            "avg_tokens_per_query": round(total_tokens / len(self.results), 2) if self.results else 0
        }
        
        summary_file = f"{OUTPUT_DIR}/summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        # Chỉ in summary ngắn gọn
        print(f"\n✅ Completed: {len(self.results)} queries | Success: {success_count} | Tokens: {total_tokens:,}")
        
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)


def main():
    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ File not found: {DATA_BENCHMARK}")
        return
    
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Lọc ra những item có question
    data = [item for item in data if 'question' in item and item.get('question')]
    
    if len(data) == 0:
        print("❌ No questions found!")
        return
    
    print(f"Loaded {len(data)} questions")
    
    exp = DeepSeek_Experiment3()
    exp.run(data)


if __name__ == "__main__":
    main()