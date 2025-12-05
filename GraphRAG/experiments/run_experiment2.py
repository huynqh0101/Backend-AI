import json
import os
import sys
import time
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge import Rouge
from nltk.translate.meteor_score import meteor_score
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm
import re

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from query_Llama_v2 import fpt_generate_cypher, run_query, KG_SCHEMA

try:
    nltk.data.find('wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('omw-1.4')
except LookupError:
    nltk.download('omw-1.4')

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/1hopv2.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'Result_1hop/experiment3_deepseek_generation_debug')

BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = "sk-3fpPielnLmiq9jcFgKJTJw"
MODEL_NAME = "DeepSeek-V3"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)


class GraphRAG_Experiment3:
    def __init__(self):
        self.rouge = Rouge()
        self.smoothing = SmoothingFunction().method1
        
    def query_to_answer(self, query_results, question):
        """Chuyển kết quả query thành câu trả lời bằng LLM"""
        if not query_results:
            return "", 0
        
        # Lấy tất cả values từ query results
        items = []
        for result in query_results:
            if isinstance(result, dict):
                for key, value in result.items():
                    if value:
                        if '|' in str(value):
                            items.extend([v.strip() for v in str(value).split('|') if v.strip()])
                        else:
                            items.append(str(value).strip())
            else:
                if '|' in str(result):
                    items.extend([v.strip() for v in str(result).split('|') if v.strip()])
                else:
                    items.append(str(result).strip())
        
        if not items:
            return "", 0
        
        context = "\n".join(items[:20])
        
        # PROMPT MỚI - CỨNG HƠN VỚI CHAIN-OF-THOUGHT
        prompt = f"""Bạn là hệ thống sao chép thông tin từ database. TUYỆT ĐỐI KHÔNG được tự ý rút gọn.

BƯỚC 1: Đọc kỹ thông tin từ database
BƯỚC 2: Xác định số lượng mục (1 mục hay nhiều mục?)
BƯỚC 3: Trả lời:
  - Nếu NHIỀU mục → Nối TẤT CẢ bằng dấu phẩy
  - Nếu MỘT câu dài → SAO CHÉP TOÀN BỘ mọi từ, KHÔNG được bỏ bất kỳ phần nào

LƯU Ý QUAN TRỌNG:
- KHÔNG được tóm tắt
- KHÔNG được rút gọn 
- KHÔNG được bỏ phần cuối câu
- Phải sao chép CHÍNH XÁC 100% số lượng từ

---

VÍ DỤ CỤ THỂ:

DATABASE: "Huyết rồng có vị đắng ngọt, tính ấm, có tác dụng bổ khí huyết, thông kinh lạc, mạnh gân cốt."
CÂU HỎI: "Huyết rồng có tính vị gì?"

PHÂN TÍCH:
- Số mục: 1 (một câu dài)
- Độ dài: 23 từ
- Quy tắc: Sao chép toàn bộ, không cắt

TRẢ LỜI: Huyết rồng có vị đắng ngọt, tính ấm, có tác dụng bổ khí huyết, thông kinh lạc, mạnh gân cốt.

❌ SAI: "Huyết rồng có vị đắng ngọt, tính ấm." (chỉ 9 từ -thiếu 14 từ!)

---

DATABASE:
Lá - cortex
Quả  
Vỏ cây

CÂU HỎI: "Phần nào của cây được dùng?"

PHÂN TÍCH:
- Số mục: 3 (nhiều mục)
- Quy tắc: Nối tất cả bằng dấu phẩy

TRẢ LỜI: Lá - cortex, Quả, Vỏ cây

---

BÂY GIỜ LÀ LẦN CỦA BẠN:

DATABASE:
{context}

CÂU HỎI: {question}

PHÂN TÍCH (suy nghĩ trong đầu):
- Số mục: [1 hay nhiều?]
- Độ dài: [đếm số từ nếu là 1 mục]
- Quy tắc áp dụng: [sao chép toàn bộ / nối bằng phẩy]

TRẢ LỜI:"""
        
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=500,  # Tăng lên để chứa cả phân tích
                top_p=1.0
            )
            raw_answer = response.choices[0].message.content.strip()
            tokens = response.usage.total_tokens if hasattr(response, 'usage') else 0
            
            # Trích xuất phần TRẢ LỜI từ output
            if "TRẢ LỜI:" in raw_answer:
                answer = raw_answer.split("TRẢ LỜI:")[-1].strip()
            else:
                answer = raw_answer
            
            # Chỉ fix format cơ bản
            if ';' in answer:
                answer = answer.replace(';', ',')
            
            if answer and not re.search(r'[a-z]\.$', answer, re.IGNORECASE):
                answer = answer.rstrip('.')
                
            return answer, tokens
        except Exception as e:
            return "", 0
    
    def calculate_metrics(self, hypothesis, reference):
        """Tính BLEU, ROUGE, METEOR"""
        hyp = str(hypothesis).lower().strip()
        ref = str(reference).lower().strip()
        
        if not hyp or not ref:
            return 0.0, 0.0, 0.0
        
        hyp_tokens = hyp.split()
        ref_tokens = ref.split()
        
        try:
            bleu = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=self.smoothing)
        except:
            bleu = 0.0
        
        try:
            rouge = self.rouge.get_scores(hyp, ref)[0]["rouge-l"]["f"]
        except:
            rouge = 0.0
        
        try:
            meteor = meteor_score([ref_tokens], hyp_tokens)
        except:
            meteor = 0.0
        
        return bleu, rouge, meteor
    
    def llm_fallback_answer(self, question):
        """Fallback: Hỏi LLM trực tiếp khi không có kết quả từ database"""
        
        prompt = f"""Bạn là chuyên gia Đông y Việt Nam. Hãy trả lời câu hỏi dựa trên kiến thức của bạn.

QUY TẮC:
1. Trả lời NGẮN GỌN, CHÍNH XÁC
2. Nếu có nhiều đáp án → Liệt kê phân cách bằng dấu PHẨY
3. GIỮ NGUYÊN thuật ngữ Latin (nếu có)
4. KHÔNG thêm lời mở đầu, KHÔNG giải thích thêm
5. Nếu KHÔNG BIẾT → Trả lời: "Không có thông tin"

CÂU HỎI: {question}

TRẢ LỜI (ngắn gọn):"""
        
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200
            )
            answer = response.choices[0].message.content.strip()
            tokens = response.usage.total_tokens if hasattr(response, 'usage') else 0
            
            # Post-processing
            if ';' in answer:
                answer = answer.replace(';', ',')
            if answer and not re.search(r'[a-z]\.$', answer, re.IGNORECASE):
                answer = answer.rstrip('.')
            
            # Nếu LLM không biết → trả về empty
            if any(x in answer.lower() for x in ['không có thông tin', 'không biết', 'xin lỗi']):
                return "", tokens
                
            return answer, tokens
        except:
            return "", 0
    
    def process_query(self, item, idx):
        """Xử lý 1 câu hỏi"""
        question = item.get('question', '')
        reference = item.get('answer', '')
        
        # Generate Cypher
        try:
            cypher = fpt_generate_cypher(question, KG_SCHEMA)
            gen_tokens = 0
        except:
            cypher, gen_tokens = "", 0
        
        # Nếu cypher generation thất bại → Dùng LLM fallback
        if not cypher:
            answer, ans_tokens = self.llm_fallback_answer(question)
            bleu, rouge, meteor = self.calculate_metrics(answer, reference)
            
            return {
                'id': idx,
                'question': question,
                'cypher_query': cypher,
                'query_results': [],
                'generated_answer': answer,
                'reference_answer': reference,
                'BLEU': bleu,
                'ROUGE': rouge,
                'METEOR': meteor,
                'cypher_tokens': 0,
                'answer_tokens': ans_tokens,
                'total_tokens': ans_tokens
            }
        
        # Run query
        try:
            results = run_query(cypher)
        except:
            results = []
        
        # Nếu query trả về rỗng → Dùng LLM fallback
        if not results:
            answer, ans_tokens = self.llm_fallback_answer(question)
            bleu, rouge, meteor = self.calculate_metrics(answer, reference)
            
            return {
                'id': idx,
                'question': question,
                'cypher_query': cypher,
                'query_results': [],
                'generated_answer': answer,
                'reference_answer': reference,
                'BLEU': bleu,
                'ROUGE': rouge,
                'METEOR': meteor,
                'cypher_tokens': gen_tokens,
                'answer_tokens': ans_tokens,
                'total_tokens': gen_tokens + ans_tokens
            }
        
        # Luồng bình thường: Query có kết quả
        answer, ans_tokens = self.query_to_answer(results, question)
        bleu, rouge, meteor = self.calculate_metrics(answer, reference)
        
        return {
            'id': idx,
            'question': question,
            'cypher_query': cypher,
            'query_results': results[:10],
            'generated_answer': answer,
            'reference_answer': reference,
            'BLEU': bleu,
            'ROUGE': rouge,
            'METEOR': meteor,
            'cypher_tokens': gen_tokens,
            'answer_tokens': ans_tokens,
            'total_tokens': gen_tokens + ans_tokens
        }
    
    def run(self, data, test_size=None):
        """Chạy experiment"""
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        if test_size:
            data = data[:test_size]
        
        results = []
        scores = {"BLEU": [], "ROUGE": [], "METEOR": []}
        
        print(f"\n{'='*80}")
        print(f"EXPERIMENT 3: GraphRAG + LLM Answer Generation")
        print(f"Total: {len(data)} queries")
        print(f"{'='*80}\n")
        
        # Progress bar với thông tin chi tiết
        for idx, item in enumerate(tqdm(data, desc="Processing", unit="query")):
            result = self.process_query(item, idx)
            results.append(result)
            
            if result['generated_answer']:
                scores["BLEU"].append(result['BLEU'])
                scores["ROUGE"].append(result['ROUGE'])
                scores["METEOR"].append(result['METEOR'])
            
            time.sleep(0.5)
        
        # Save results
        with open(f"{OUTPUT_DIR}/results.json", 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # Calculate summary
        avg = {k: sum(v)/len(v) if v else 0 for k, v in scores.items()}
        success = sum(1 for r in results if r['generated_answer'])
        tokens = sum(r['total_tokens'] for r in results)
        
        summary = {
            "total_queries": len(results),
            "successful": success,
            "failed": len(results) - success,
            "metrics": {
                "BLEU": round(avg['BLEU'], 4),
                "ROUGE": round(avg['ROUGE'], 4),
                "METEOR": round(avg['METEOR'], 4)
            },
            "total_tokens": tokens
        }
        
        with open(f"{OUTPUT_DIR}/summary.json", 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        
        # Print summary
        print(f"\n{'='*80}")
        print(f"SUMMARY")
        print(f"{'='*80}")
        print(f"Total Queries: {len(results)}")
        print(f"Success: {success} | Failed: {len(results) - success}")
        print(f"\nMetrics:")
        print(f"  BLEU:   {avg['BLEU']:.4f}")
        print(f"  ROUGE:  {avg['ROUGE']:.4f}")
        print(f"  METEOR: {avg['METEOR']:.4f}")
        print(f"\nTotal Tokens: {tokens:,}")
        print(f"\nResults saved to: {OUTPUT_DIR}")
        print(f"{'='*80}\n")
        
        return results


def main():
    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ File not found: {DATA_BENCHMARK}")
        return
    
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"✅ Loaded {len(data)} queries from {DATA_BENCHMARK}")
    
    exp = GraphRAG_Experiment3()
    exp.run(data, test_size= 1)


if __name__ == "__main__":
    main()