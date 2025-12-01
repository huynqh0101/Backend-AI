import os
from openai import OpenAI
from dotenv import load_dotenv
import json
import time

load_dotenv()

class EvaluationSystem:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Từ điển thuật ngữ Đông y đồng nghĩa
        self.terminology_mapping = {
            "sinh khương": ["gừng tươi", "gừng sống"],
            "can khương": ["gừng khô"],
            "bạch truật": ["truật trắng"],
            "hoàng kỳ": ["hoàng kì", "astragalus"],
            # ... thêm các cặp thuật ngữ khác
        }
    
    def evaluate_answer_quality(self, question: str, ground_truth: str, 
                                model_answer: str, model_name: str):
        """
        Đánh giá chất lượng câu trả lời với context về Đông y
        
        Returns:
            dict: {
                'score': float (0-1),
                'category': str ('good', 'acceptable', 'bad'),
                'reasoning': str,
                'cost': float,
                'time': float
            }
        """
        start_time = time.time()
        
        evaluation_prompt = f"""
Bạn là chuyên gia Đông y có nhiều năm kinh nghiệm. Nhiệm vụ: Đánh giá chất lượng câu trả lời.

**QUAN TRỌNG - Kiến thức thuật ngữ Đông y:**
{json.dumps(self.terminology_mapping, ensure_ascii=False, indent=2)}

**QUY TẮC ĐÁNH GIÁ:**

1. **CHÍNH XÁC về thuật ngữ:**
   - Các thuật ngữ đồng nghĩa được coi là ĐÚNG (VD: Sinh khương = Gừng tươi)
   - Sai tên thuốc/bệnh → BAD

2. **ĐỦ THÔNG TIN:**
   - Good: Trả lời đầy đủ, chính xác 100%
   - Acceptable: Đúng nhưng thiếu 1-2 chi tiết phụ HOẶC thừa thông tin không sai
   - Bad: Thiếu thông tin QUAN TRỌNG hoặc sai lệch nghiêm trọng

3. **THỪA THÔNG TIN:**
   - Nếu thông tin thừa ĐÚNG và LIÊN QUAN → Acceptable (không phạt nặng)
   - Nếu thông tin thừa SAI hoặc GÂY HIỂU NHẦM → Bad

4. **THIẾU THÔNG TIN:**
   - Thiếu thông tin PHỤ (VD: liều lượng chi tiết) → Acceptable
   - Thiếu thông tin CHÍNH (VD: bỏ sót nguyên liệu chính) → Bad

**CÂU HỎI:** {question}

**GROUND TRUTH (Đáp án chuẩn):**
{ground_truth}

**CÂU TRÁ LỜI CẦN ĐÁNH GIÁ (từ {model_name}):**
{model_answer}

**YÊU CẦU XUẤT:**
Trả về JSON với format:
{{
    "score": <0.0-1.0>,
    "category": "<good|acceptable|bad>",
    "reasoning": "<Giải thích chi tiết bằng tiếng Việt>",
    "missing_info": ["danh sách thông tin thiếu"],
    "extra_info": ["danh sách thông tin thừa"],
    "terminology_correct": <true|false>
}}
"""
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",  # Hoặc gpt-4-turbo
                messages=[
                    {"role": "system", "content": "Bạn là chuyên gia đánh giá chất lượng trong lĩnh vực Đông y."},
                    {"role": "user", "content": evaluation_prompt}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            
            eval_time = time.time() - start_time
            
            # Tính chi phí (giá tham khảo GPT-4o: $5/1M input, $15/1M output tokens)
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            cost = (input_tokens * 5 / 1_000_000) + (output_tokens * 15 / 1_000_000)
            
            result = json.loads(response.choices[0].message.content)
            result['cost'] = cost
            result['time'] = eval_time
            result['model_evaluated'] = model_name
            
            return result
            
        except Exception as e:
            print(f"❌ Lỗi đánh giá: {e}")
            return None

class ExperimentRunner:
    """Chạy thực nghiệm so sánh các mô hình"""
    
    def __init__(self):
        self.evaluator = EvaluationSystem()
        self.test_cases = []
        
    def load_test_cases(self, filepath: str):
        """
        Load test cases từ file JSON
        Format: [
            {
                "question": "...",
                "ground_truth": "...",
                "category": "cây thuốc|bài thuốc|bệnh|..."
            }
        ]
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            self.test_cases = json.load(f)
    
    def run_comparison(self, models: dict):
        """
        So sánh nhiều mô hình
        
        Args:
            models: {
                'GraphRAG': function,
                'Gemini': function,
                'DeepSeek': function
            }
        
        Returns:
            DataFrame với kết quả chi tiết
        """
        results = []
        
        for idx, test_case in enumerate(self.test_cases):
            print(f"\n{'='*60}")
            print(f"Test case {idx+1}/{len(self.test_cases)}")
            print(f"Q: {test_case['question']}")
            
            case_results = {
                'question': test_case['question'],
                'category': test_case.get('category', 'unknown'),
                'ground_truth': test_case['ground_truth']
            }
            
            for model_name, model_func in models.items():
                print(f"\n⏳ Đang chạy {model_name}...")
                
                start_time = time.time()
                answer = model_func(test_case['question'])
                inference_time = time.time() - start_time
                
                # Đánh giá chất lượng
                eval_result = self.evaluator.evaluate_answer_quality(
                    test_case['question'],
                    test_case['ground_truth'],
                    answer,
                    model_name
                )
                
                if eval_result:
                    case_results[f'{model_name}_answer'] = answer
                    case_results[f'{model_name}_score'] = eval_result['score']
                    case_results[f'{model_name}_category'] = eval_result['category']
                    case_results[f'{model_name}_reasoning'] = eval_result['reasoning']
                    case_results[f'{model_name}_inference_time'] = inference_time
                    case_results[f'{model_name}_eval_time'] = eval_result['time']
                    case_results[f'{model_name}_eval_cost'] = eval_result['cost']
            
            results.append(case_results)
            
        return results
    
    def calculate_win_rate(self, results):
        """Tính win rate giữa các mô hình"""
        import pandas as pd
        
        df = pd.DataFrame(results)
        models = [col.replace('_category', '') for col in df.columns if col.endswith('_category')]
        
        win_rate = {}
        for model in models:
            good = (df[f'{model}_category'] == 'good').sum()
            acceptable = (df[f'{model}_category'] == 'acceptable').sum()
            bad = (df[f'{model}_category'] == 'bad').sum()
            total = len(df)
            
            win_rate[model] = {
                'good': good / total * 100,
                'acceptable': acceptable / total * 100,
                'bad': bad / total * 100,
                'avg_score': df[f'{model}_score'].mean(),
                'avg_inference_time': df[f'{model}_inference_time'].mean(),
                'total_eval_cost': df[f'{model}_eval_cost'].sum()
            }
        
        return pd.DataFrame(win_rate).T

# ===== SỬ DỤNG =====

def main():
    runner = ExperimentRunner()
    runner.load_test_cases('test_cases.json')
    
    # Định nghĩa các mô hình cần so sánh
    models = {
        'GraphRAG': lambda q: query_graphrag(q),  # Hàm của bạn
        'Gemini': lambda q: query_gemini(q),
        'DeepSeek': lambda q: query_deepseek(q)
    }
    
    # Chạy thực nghiệm
    results = runner.run_comparison(models)
    
    # Lưu kết quả
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv('experiment_results.csv', index=False, encoding='utf-8-sig')
    
    # Tính win rate
    win_rate_df = runner.calculate_win_rate(results)
    print("\n📊 WIN RATE:")
    print(win_rate_df)
    win_rate_df.to_csv('win_rate.csv', encoding='utf-8-sig')

if __name__ == "__main__":
    main()