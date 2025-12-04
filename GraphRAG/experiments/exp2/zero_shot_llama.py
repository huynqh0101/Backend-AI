import os
import json
import time
import sys
from openai import OpenAI
from dotenv import load_dotenv
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge import Rouge
from nltk.translate.meteor_score import meteor_score
import nltk
from tqdm import tqdm
import re

# Download required NLTK data
try:
    nltk.data.find('wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('omw-1.4')
except LookupError:
    nltk.download('omw-1.4')

load_dotenv()

# Llama API Configuration
BASE_URL = "https://mkp-api.fptcloud.com"
API_KEY = os.getenv("FPT_API_KEY")
MODEL_NAME = "Llama-3.3-70B-Instruct"

# Khởi tạo OpenAI Client
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)

# Initialize ROUGE scorer
rouge = Rouge()
smoothing_function = SmoothingFunction().method1

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/1hopv2.json')  # ← Dataset mới
OUTPUT_FILE = os.path.join(BASE_DIR, 'results/llama_zero_shot_v2.json')
RESULTS_FILE = os.path.join(BASE_DIR, 'results/llama_zero_shot_v2.txt')

os.makedirs(os.path.join(BASE_DIR, 'results'), exist_ok=True)


def call_model(prompt):
    """Gọi API đơn giản, retry 1 lần nếu lỗi"""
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


def get_scores(hypothesis, reference):
    """Tính BLEU, ROUGE, METEOR với chuẩn hóa"""
    if isinstance(reference, list):
        reference = ' '.join(str(x) for x in reference)
    
    # Chuẩn hóa
    hyp = str(hypothesis).lower().strip()
    ref = str(reference).lower().strip()
    
    # Chuẩn hóa dấu cách xung quanh dấu gạch ngang
    hyp = re.sub(r'\s*-\s*', '-', hyp)
    ref = re.sub(r'\s*-\s*', '-', ref)
    
    # Chuẩn hóa nhiều dấu cách thành 1
    hyp = re.sub(r'\s+', ' ', hyp)
    ref = re.sub(r'\s+', ' ', ref)
    
    if not hyp or not ref:
        return 0.0, 0.0, 0.0
    
    h_tokens = hyp.split()
    r_tokens = ref.split()
    
    try:
        bleu = sentence_bleu([r_tokens], h_tokens, smoothing_function=smoothing_function)
    except:
        bleu = 0.0
    
    try:
        rouge_score = rouge.get_scores(hyp, ref)[0]["rouge-l"]["f"]
    except:
        rouge_score = 0.0
    
    try:
        meteor = meteor_score([r_tokens], h_tokens)
    except:
        meteor = 0.0
    
    return bleu, rouge_score, meteor


def main():
    # Load data
    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ File not found: {DATA_BENCHMARK}")
        return
    
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    print(f"\n{'='*80}")
    print(f"LLAMA 3.3 ZERO-SHOT EXPERIMENT")
    print(f"Dataset: 1hopv2.json")
    print(f"Total queries: {len(dataset)}")
    print(f"{'='*80}\n")
    
    results = []
    total_tokens = 0
    inference_times = []
    bleu_scores = []
    rouge_scores = []
    meteor_scores = []
    
    try:
        for i, item in enumerate(tqdm(dataset, desc="Processing", unit="query")):
            question = item['question']
            ground_truth = item['answer']
            
            # Prompt đơn giản
            prompt = f"""Bạn là chuyên gia y học cổ truyền. Trả lời NGẮN GỌN, ĐÚNG TRỌNG TÂM.

Câu hỏi: {question}
Trả lời (1-2 câu):"""
            
            start = time.time()
            answer, tokens = call_model(prompt)
            elapsed = time.time() - start
            
            bleu = rouge_score = meteor = 0.0
            if answer:
                bleu, rouge_score, meteor = get_scores(answer, ground_truth)
                bleu_scores.append(bleu)
                rouge_scores.append(rouge_score)
                meteor_scores.append(meteor)
                inference_times.append(elapsed)
                total_tokens += tokens
            
            results.append({
                "id": i,
                "question": question,
                "reference_answer": ground_truth,
                "generated_answer": answer,
                "BLEU": bleu,
                "ROUGE": rouge_score,
                "METEOR": meteor,
                "inference_time": elapsed,
                "token_usage": tokens
            })
            
            time.sleep(0.3)
    
    except KeyboardInterrupt:
        print(f"\n\n⚠️ Stopped by user!")
        print(f"Processed: {len(results)}/{len(dataset)} queries")
    
    # Save results
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Calculate stats
    if bleu_scores:
        avg_bleu = sum(bleu_scores) / len(bleu_scores)
        avg_rouge = sum(rouge_scores) / len(rouge_scores)
        avg_meteor = sum(meteor_scores) / len(meteor_scores)
        avg_time = sum(inference_times) / len(inference_times)
        avg_tokens = total_tokens / len(results)
        success = sum(1 for r in results if r['generated_answer'])
        
        summary = {
            "total_queries": len(results),
            "successful": success,
            "metrics": {
                "BLEU": round(avg_bleu, 4),
                "ROUGE": round(avg_rouge, 4),
                "METEOR": round(avg_meteor, 4)
            },
            "total_tokens": total_tokens,
            "avg_tokens": round(avg_tokens, 2),
            "avg_time": round(avg_time, 2)
        }
        
        # Save summary JSON
        with open(OUTPUT_FILE.replace('.json', '_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        
        # Save summary TXT
        with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("LLAMA 3.3 ZERO-SHOT EVALUATION RESULTS\n")
            f.write("="*80 + "\n")
            f.write(f"Total Queries: {len(results)}\n")
            f.write(f"Successful: {success}\n")
            f.write(f"Total Tokens: {total_tokens:,}\n")
            f.write(f"Avg Tokens/Query: {avg_tokens:.2f}\n")
            f.write(f"Avg Time: {avg_time:.2f}s\n\n")
            f.write(f"METRICS:\n")
            f.write(f"  BLEU:   {avg_bleu:.4f}\n")
            f.write(f"  ROUGE:  {avg_rouge:.4f}\n")
            f.write(f"  METEOR: {avg_meteor:.4f}\n")
            f.write("="*80 + "\n")
        
        # Print summary
        print(f"\n{'='*80}")
        print(f"SUMMARY")
        print(f"{'='*80}")
        print(f"Total Queries: {len(results)}")
        print(f"Success: {success}")
        print(f"\nMetrics:")
        print(f"  BLEU:   {avg_bleu:.4f}")
        print(f"  ROUGE:  {avg_rouge:.4f}")
        print(f"  METEOR: {avg_meteor:.4f}")
        print(f"\nTotal Tokens: {total_tokens:,}")
        print(f"Avg Tokens: {avg_tokens:.2f}")
        print(f"Avg Time: {avg_time:.2f}s")
        print(f"\nResults saved to: {OUTPUT_FILE}")
        print(f"{'='*80}\n")


if __name__ == "__main__":
    main()