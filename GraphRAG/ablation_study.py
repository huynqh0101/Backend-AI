import json
import pandas as pd
import os
from query_Llama_v1 import KG_SCHEMA, fpt_generate_cypher, run_query, llm_generate_answer, client, MODEL_NAME
import time
from openai import OpenAI

class AblationStudy:
    """
    Nghiên cứu tác động của từng thành phần trong hệ thống GraphRAG
    """
    
    def __init__(self, benchmark_path='../data/benchmark/1hop.json', num_samples=None):
        with open(benchmark_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        if num_samples:
            self.test_questions = [
                {"question": item['question'], "answer": item['answer']} 
                for item in dataset[:num_samples]
            ]
        else:
            self.test_questions = [
                {"question": item['question'], "answer": item['answer']} 
                for item in dataset
            ]
        
        # Khởi tạo DeepSeek client (dùng cùng API key FPT)
        self.eval_client = OpenAI(
            base_url="https://mkp-api.fptcloud.com",
            api_key=os.getenv("FPT_API_KEY")
        )
        self.eval_model = "DeepSeek-V3"
        
        print(f"Đã load {len(self.test_questions)} câu hỏi từ benchmark")
        print(f"Model đánh giá: {self.eval_model}")
    
    def get_configurations(self):
        """Định nghĩa các cấu hình thực nghiệm"""
        return {
            "Full_GraphRAG": {
                "description": "GraphRAG đầy đủ",
                "method": self._full_graphrag
            },
            
            "No_Synonyms": {
                "description": "Không dùng CÒN_GỌI_LÀ relationship",
                "method": self._no_synonyms
            },
            
            "Minimal_KG": {
                "description": "Chỉ dùng CÂY_THUỐC -> ĐIỀU_TRỊ -> BỆNH",
                "method": self._minimal_kg
            },
            
            "LLM_Only": {
                "description": "LLM trả lời trực tiếp không qua KG",
                "method": self._llm_only
            },
            
            "Keyword_Match": {
                "description": "Tìm kiếm đơn giản bằng CONTAINS",
                "method": self._keyword_match
            }
        }
    
    def run_experiment(self, output_dir="experiments/ablation_results"):
        """Chạy thực nghiệm ablation study"""
        
        os.makedirs(output_dir, exist_ok=True)
        configs = self.get_configurations()
        results = []
        
        print(f"\nBẮT ĐẦU ABLATION STUDY")
        print(f"Số cấu hình: {len(configs)}")
        print(f"Số câu hỏi: {len(self.test_questions)}")
        print(f"Output sẽ lưu tại: {output_dir}/")
        print("="*70)
        
        for config_name, config in configs.items():
            print(f"\n{'='*70}")
            print(f"Cấu hình: {config_name}")
            print(f"Mô tả: {config['description']}")
            print("-"*70)
            
            for idx, item in enumerate(self.test_questions):
                question = item['question']
                ground_truth = item['answer']
                
                print(f"\n[{idx+1}/{len(self.test_questions)}] Q: {question}")
                
                # Gọi method khác nhau
                kg_results, cypher, answer = config['method'](question)
                
                # ĐÁNH GIÁ: Dùng DeepSeek-V3 cho LLM_Only
                if config_name == 'LLM_Only':
                    # LLM_Only: Đánh giá bằng DeepSeek-V3 (model KHÁC)
                    is_correct = self._evaluate_with_deepseek(question, ground_truth, answer)
                    time.sleep(0.5)  # Tránh rate limit
                else:
                    # Các config khác: Kiểm tra trong KG results (cách cũ)
                    is_correct = self._check_answer(ground_truth, kg_results)
                
                result_entry = {
                    'config': config_name,
                    'question': question,
                    'ground_truth': ground_truth,
                    'cypher_generated': cypher,
                    'kg_results_count': len(kg_results) if kg_results else 0,
                    'answer': answer,
                    'is_correct': is_correct
                }
                
                results.append(result_entry)
                print(f"Trả lời: {answer[:100]}...")
                print(f"Đúng: {is_correct}")
        
        # Lưu kết quả
        df = pd.DataFrame(results)
        detail_file = os.path.join(output_dir, 'ablation_results_detail.csv')
        df.to_csv(detail_file, index=False, encoding='utf-8-sig')
        print(f"\nĐã lưu kết quả chi tiết: {detail_file}")
        
        json_file = os.path.join(output_dir, 'ablation_results_detail.json')
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Đã lưu kết quả JSON: {json_file}")
        
        return df
    
    # ===== CÁC METHOD THỰC SỰ KHÁC NHAU =====
    
    def _full_graphrag(self, question):
        """GraphRAG đầy đủ với LLM sinh Cypher"""
        cypher = fpt_generate_cypher(question, KG_SCHEMA)
        if not cypher:
            return [], None, "Không thể tạo Cypher query"
        kg_results = run_query(cypher)
        answer = llm_generate_answer(question, kg_results)
        return kg_results, cypher, answer
    
    def _no_synonyms(self, question):
        """Không dùng CÒN_GỌI_LÀ - CHỈ TÌM THEO TÊN_CHÍNH"""
        keywords = self._extract_keywords(question)
        
        cypher = f"""
        MATCH (c:CÂY_THUỐC)
        WHERE toLower(c.tên_chính) CONTAINS toLower("{keywords[0]}")
        OPTIONAL MATCH (c)-[:ĐIỀU_TRỊ]->(b:BỆNH)
        OPTIONAL MATCH (c)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)
        RETURN c.tên_chính, c.công_dụng, b.tên_bệnh, h.tên_họ
        LIMIT 5
        """
        kg_results = run_query(cypher)
        answer = llm_generate_answer(question, kg_results)
        return kg_results, cypher, answer
    
    def _minimal_kg(self, question):
        """Chỉ dùng CÂY_THUỐC -> ĐIỀU_TRỊ -> BỆNH"""
        keywords = self._extract_keywords(question)
        
        cypher = f"""
        MATCH (c:CÂY_THUỐC)
        WHERE toLower(c.tên_chính) CONTAINS toLower("{keywords[0]}")
           OR EXISTS {{
               MATCH (c)-[:CÒN_GỌI_LÀ]->(t:TÊN_KHÁC)
               WHERE toLower(t.tên) CONTAINS toLower("{keywords[0]}")
           }}
        OPTIONAL MATCH (c)-[:ĐIỀU_TRỊ]->(b:BỆNH)
        RETURN c.tên_chính, c.công_dụng, b.tên_bệnh
        LIMIT 5
        """
        kg_results = run_query(cypher)
        answer = llm_generate_answer(question, kg_results)
        return kg_results, cypher, answer
    
    def _keyword_match(self, question):
        """Tìm kiếm đơn giản nhất - chỉ CONTAINS"""
        keywords = self._extract_keywords(question)
        
        cypher = f"""
        MATCH (c:CÂY_THUỐC)
        WHERE toLower(c.tên_chính) CONTAINS toLower("{keywords[0]}")
        RETURN c.tên_chính, c.công_dụng
        LIMIT 3
        """
        kg_results = run_query(cypher)
        answer = llm_generate_answer(question, kg_results)
        return kg_results, cypher, answer
    
    def _llm_only(self, question):
        """LLM trả lời trực tiếp không qua KG"""
        prompt = f"""
Bạn là chuyên gia Đông y. Hãy trả lời câu hỏi sau dựa trên kiến thức của bạn:

Câu hỏi: {question}

Trả lời ngắn gọn, chính xác.
"""
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500
        )
        answer = response.choices[0].message.content.strip()
        return [], None, answer
    
    def _extract_keywords(self, question):
        """Trích xuất từ khóa chính từ câu hỏi"""
        stop_words = ['cây', 'là', 'gì', 'có', 'tác', 'dụng', 'như', 'thế', 'nào', 'còn', 'gọi']
        words = question.lower().split()
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        return keywords if keywords else [question]
    
    # ===== ĐÁNH GIÁ =====
    
    def _evaluate_with_deepseek(self, question, ground_truth, answer):
        """
        Sử dụng DeepSeek-V3 để đánh giá câu trả lời của Llama
        (Model KHÁC để tránh bias)
        """
        if not answer or len(answer.strip()) == 0:
            return False
        
        prompt = f"""Bạn là chuyên gia Đông y. Đánh giá xem câu trả lời có CHÍNH XÁC không.

Câu hỏi: {question}

Đáp án chuẩn: {ground_truth}

Câu trả lời cần đánh giá: {answer}

QUY TẮC ĐÁNH GIÁ:
- Nếu câu trả lời CHỨA đầy đủ thông tin trong đáp án chuẩn → CORRECT
- Nếu thiếu thông tin quan trọng hoặc sai → INCORRECT
- Các thuật ngữ đồng nghĩa được chấp nhận (VD: "Sinh khương" = "Gừng tươi", "Điệp" = "Điệp cá")
- Thông tin thêm (ngoài đáp án chuẩn) vẫn được chấp nhận nếu không sai

CHỈ TRẢ VỀ 1 TỪ: CORRECT hoặc INCORRECT"""
        
        try:
            response = self.eval_client.chat.completions.create(
                model=self.eval_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10
            )
            
            result = response.choices[0].message.content.strip().upper()
            is_correct = "CORRECT" in result
            
            print(f"  DeepSeek đánh giá: {result} → {is_correct}")
            return is_correct
            
        except Exception as e:
            print(f"  Lỗi DeepSeek eval: {e}")
            # Fallback: string matching
            fallback_result = self._check_answer_in_text(ground_truth, answer)
            print(f"  Fallback string matching: {fallback_result}")
            return fallback_result
    
    def _check_answer_in_text(self, ground_truth, answer_text):
        """Kiểm tra xem answer_text có chứa ground_truth không (fallback)"""
        if not answer_text:
            return False
        
        if isinstance(ground_truth, str):
            gt_items = [x.strip().lower() for x in ground_truth.replace(' và ', ',').split(',')]
        else:
            gt_items = [str(x).strip().lower() for x in ground_truth]
        
        answer_lower = answer_text.lower()
        
        for gt in gt_items:
            if len(gt) > 0 and gt in answer_lower:
                return True
        
        return False
    
    def _check_answer(self, ground_truth, kg_results):
        """
        Kiểm tra xem KG results có chứa ground_truth không
        Dùng cho các config có KG
        """
        if not kg_results:
            return False
        
        if isinstance(ground_truth, str):
            gt_items = [x.strip().lower() for x in ground_truth.replace(' và ', ',').split(',')]
        else:
            gt_items = [str(x).strip().lower() for x in ground_truth]
        
        for record in kg_results:
            record_str = str(record).lower()
            if any(gt in record_str for gt in gt_items):
                return True
        
        return False

def analyze_ablation_results(df: pd.DataFrame, output_dir="experiments/ablation_results"):
    """Phân tích kết quả ablation study"""
    
    analysis = df.groupby('config').agg({
        'kg_results_count': ['mean', 'sum'],
        'answer': lambda x: x.str.len().mean(),
        'cypher_generated': lambda x: x.notna().sum(),
        'is_correct': 'sum'
    }).round(2)
    
    analysis.columns = ['Avg_KG_Results', 'Total_KG_Results', 'Avg_Answer_Length', 'Cypher_Success_Count', 'Correct_Answers']
    
    total_questions = df.groupby('config').size()
    analysis['Accuracy_%'] = (analysis['Correct_Answers'] / total_questions * 100).round(2)
    
    success_count = df[df['kg_results_count'] > 0].groupby('config').size()
    analysis['KG_Retrieval_Success_%'] = (success_count / total_questions * 100).fillna(0).round(2)
    
    print("\nPHÂN TÍCH ABLATION STUDY:")
    print(analysis)
    
    summary_file = os.path.join(output_dir, 'ablation_summary.csv')
    analysis.to_csv(summary_file, encoding='utf-8-sig')
    print(f"\nĐã lưu bảng tóm tắt: {summary_file}")
    
    return analysis

if __name__ == "__main__":
    benchmark_path = os.path.join(
        os.path.dirname(__file__), 
        '../data/benchmark/1hop.json'
    )
    
    output_dir = os.path.join(os.path.dirname(__file__), 'experiments/ablation_results')
    
    study = AblationStudy(benchmark_path, num_samples=50)
    results_df = study.run_experiment(output_dir)
    analysis = analyze_ablation_results(results_df, output_dir)
    
    print(f"\nHoàn thành ablation study!")
    print(f"Kết quả lưu tại: {output_dir}/")