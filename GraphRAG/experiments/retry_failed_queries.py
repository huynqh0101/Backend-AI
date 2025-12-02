import json
import os
import sys
import time
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from run_experiment3 import GraphRAG_Experiment3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(BASE_DIR, 'results/experiment3_llm_generation/results.json')
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/1hopv2.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'results/experiment3_llm_generation')


def find_failed_queries():
    """Tìm các câu hỏi bị fail (generated_answer rỗng)"""
    if not os.path.exists(RESULTS_FILE):
        print(f"❌ File not found: {RESULTS_FILE}")
        return []
    
    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # Lấy các câu bị fail
    failed = []
    for r in results:
        if not r.get('generated_answer', '').strip():
            failed.append({
                'id': r['id'],
                'question': r['question'],
                'reference_answer': r.get('reference_answer', '')
            })
    
    return failed, results


def retry_failed():
    """Chạy lại các câu bị fail"""
    failed_queries, all_results = find_failed_queries()
    
    if not failed_queries:
        print("✅ Không có câu hỏi nào bị fail!")
        return
    
    print(f"\n{'='*80}")
    print(f"RETRY FAILED QUERIES")
    print(f"Total failed: {len(failed_queries)}/{len(all_results)}")
    print(f"{'='*80}\n")
    
    # Khởi tạo experiment
    exp = GraphRAG_Experiment3()
    
    # Retry từng câu
    retry_results = []
    success_count = 0
    
    for item in tqdm(failed_queries, desc="Retrying", unit="query"):
        result = exp.process_query(item, item['id'])
        retry_results.append(result)
        
        if result['generated_answer']:
            success_count += 1
            # Cập nhật vào all_results
            all_results[item['id']] = result
        
        time.sleep(0.5)
    
    # Lưu kết quả retry riêng
    retry_file = os.path.join(OUTPUT_DIR, 'retry_results.json')
    with open(retry_file, 'w', encoding='utf-8') as f:
        json.dump(retry_results, f, ensure_ascii=False, indent=2)
    
    # Cập nhật file results chính
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    # Tính lại summary
    scores = {"BLEU": [], "ROUGE": [], "METEOR": []}
    for r in all_results:
        if r.get('generated_answer'):
            scores["BLEU"].append(r['BLEU'])
            scores["ROUGE"].append(r['ROUGE'])
            scores["METEOR"].append(r['METEOR'])
    
    avg = {k: sum(v)/len(v) if v else 0 for k, v in scores.items()}
    success = sum(1 for r in all_results if r.get('generated_answer'))
    tokens = sum(r.get('total_tokens', 0) for r in all_results)
    
    summary = {
        "total_queries": len(all_results),
        "successful": success,
        "metrics": {
            "BLEU": round(avg['BLEU'], 4),
            "ROUGE": round(avg['ROUGE'], 4),
            "METEOR": round(avg['METEOR'], 4)
        },
        "total_tokens": tokens,
        "retry_stats": {
            "total_retried": len(failed_queries),
            "retry_success": success_count,
            "retry_fail": len(failed_queries) - success_count
        }
    }
    
    with open(f"{OUTPUT_DIR}/summary.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"RETRY SUMMARY")
    print(f"{'='*80}")
    print(f"Total Retried: {len(failed_queries)}")
    print(f"Retry Success: {success_count}")
    print(f"Still Failed: {len(failed_queries) - success_count}")
    print(f"\n--- OVERALL STATS ---")
    print(f"Total Queries: {len(all_results)}")
    print(f"Success: {success}")
    print(f"\nMetrics:")
    print(f"  BLEU:   {avg['BLEU']:.4f}")
    print(f"  ROUGE:  {avg['ROUGE']:.4f}")
    print(f"  METEOR: {avg['METEOR']:.4f}")
    print(f"\nTotal Tokens: {tokens:,}")
    print(f"\nUpdated results saved to: {RESULTS_FILE}")
    print(f"Retry details saved to: {retry_file}")
    print(f"{'='*80}\n")


def main():
    retry_failed()


if __name__ == "__main__":
    main()