import json
import os
import sys
import time
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from GraphRAG.experiments.exp2.run_experiment2 import GraphRAG_Experiment3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(BASE_DIR, 'results/experiment3_llm_generation/results.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'results/experiment3_llm_generation')


def find_failed_queries():
    """Tìm các câu hỏi bị fail (generated_answer rỗng)"""
    if not os.path.exists(RESULTS_FILE):
        print(f"❌ File not found: {RESULTS_FILE}")
        return [], []
    
    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # Lấy các câu bị fail
    failed = []
    for r in results:
        if not r.get('generated_answer', '').strip():
            failed.append({
                'id': r['id'],
                'question': r['question'],
                'reference_answer': r.get('reference_answer', ''),
                'cypher_query': r.get('cypher_query', ''),
                'query_results': r.get('query_results', [])
            })
    
    return failed, results


def log_failed_details(failed_queries):
    """Log chi tiết các câu fail"""
    print(f"\n{'='*80}")
    print(f"CHI TIẾT {len(failed_queries)} CÂU FAIL")
    print(f"{'='*80}\n")
    
    for idx, item in enumerate(failed_queries, 1):
        print(f"\n{'─'*80}")
        print(f"CÂU {idx}/{len(failed_queries)}")
        print(f"{'─'*80}")
        print(f"ID: {item['id']}")
        print(f"\nCâu hỏi:")
        print(f"  {item['question']}")
        
        print(f"\nĐáp án chuẩn:")
        print(f"  {item['reference_answer']}")
        
        print(f"\nCypher Query:")
        print(f"  {item.get('cypher_query', 'KHÔNG CÓ')}")
        
        print(f"\nKết quả từ KG:")
        query_results = item.get('query_results', [])
        if query_results:
            print(f"  {query_results}")
        else:
            print(f"  ⚠️ RỖNG - KG không trả về kết quả!")
        
        # Phân tích nguyên nhân
        print(f"\n🔍 Phân tích:")
        if not item.get('cypher_query'):
            print(f"  ❌ Không sinh được Cypher query → Sẽ dùng LLM fallback")
        elif not query_results:
            print(f"  ❌ KG không có dữ liệu → Sẽ dùng LLM fallback")
        else:
            print(f"  ❌ Có KG results nhưng LLM không sinh được answer")
        
        print(f"{'─'*80}")
    
    # Lưu vào file
    log_file = os.path.join(OUTPUT_DIR, 'failed_queries_detail.txt')
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("CHI TIẾT CÁC CÂU HỎI BỊ FAIL\n")
        f.write("="*80 + "\n\n")
        
        for idx, item in enumerate(failed_queries, 1):
            f.write(f"\nCÂU {idx}/{len(failed_queries)}\n")
            f.write("-"*80 + "\n")
            f.write(f"ID: {item['id']}\n")
            f.write(f"Câu hỏi: {item['question']}\n")
            f.write(f"Đáp án chuẩn: {item['reference_answer']}\n")
            f.write(f"Cypher: {item.get('cypher_query', 'KHÔNG CÓ')}\n")
            f.write(f"KG Results: {item.get('query_results', [])}\n")
            
            if not item.get('cypher_query'):
                f.write(f"Lỗi: Không sinh được Cypher → Sẽ fallback LLM\n")
            elif not item.get('query_results'):
                f.write(f"Lỗi: KG không có dữ liệu → Sẽ fallback LLM\n")
            else:
                f.write(f"Lỗi: LLM không sinh answer\n")
            
            f.write("-"*80 + "\n\n")
    
    print(f"\n✅ Chi tiết đã lưu vào: {log_file}\n")


def retry_failed():
    """Retry với FORCE LLM fallback"""
    failed_queries, all_results = find_failed_queries()
    
    if not failed_queries:
        print("✅ Không có câu hỏi nào bị fail!")
        return
    
    print(f"\n{'='*80}")
    print(f"RETRY FAILED QUERIES (FORCE LLM FALLBACK)")
    print(f"Total failed: {len(failed_queries)}/{len(all_results)}")
    print(f"{'='*80}\n")
    
    # LOG CHI TIẾT CÁC CÂU FAIL
    log_failed_details(failed_queries)
    
    # Khởi tạo experiment
    exp = GraphRAG_Experiment3()
    
    # Retry từng câu
    retry_results = []
    success_count = 0
    fallback_count = 0
    
    print(f"\n{'='*80}")
    print(f"BẮT ĐẦU RETRY (FORCE LLM FALLBACK)")
    print(f"{'='*80}\n")
    
    for item in tqdm(failed_queries, desc="Retrying", unit="query"):
        print(f"\nRetrying ID={item['id']}: {item['question']}")
        
        # BỎ QUA GraphRAG - GỌI TRỰC TIẾP LLM FALLBACK
        print(f"  🔄 Gọi trực tiếp LLM fallback...")
        
        try:
            # Gọi trực tiếp method llm_fallback_answer
            answer, tokens = exp.llm_fallback_answer(item['question'])
            
            if answer and answer.strip():
                # Tính metrics
                metrics = exp.compute_metrics(answer, item['reference_answer'])
                
                result = {
                    'id': item['id'],
                    'question': item['question'],
                    'cypher_query': None,
                    'cypher_tokens': 0,
                    'query_results': [],
                    'generated_answer': answer,
                    'answer_tokens': tokens,
                    'total_tokens': tokens,
                    'reference_answer': item['reference_answer'],
                    'fallback_method': 'LLM_ONLY',
                    **metrics
                }
                
                success_count += 1
                fallback_count += 1
                all_results[item['id']] = result
                
                print(f"  ✓ LLM FALLBACK SUCCESS: {answer[:100]}...")
                print(f"     BLEU: {metrics['BLEU']:.4f}, ROUGE: {metrics['ROUGE']:.4f}")
            else:
                print(f"  ✗ LLM fallback trả về rỗng!")
                result = {
                    'id': item['id'],
                    'question': item['question'],
                    'cypher_query': None,
                    'query_results': [],
                    'generated_answer': '',
                    'reference_answer': item['reference_answer'],
                    'error': 'LLM fallback returned empty'
                }
            
        except Exception as e:
            print(f"  ⚠️ Exception: {e}")
            result = {
                'id': item['id'],
                'question': item['question'],
                'error': str(e)
            }
        
        retry_results.append(result)
        time.sleep(1.0)  # Tăng delay lên 1s
    
    # Lưu kết quả retry
    retry_file = os.path.join(OUTPUT_DIR, 'retry_results.json')
    with open(retry_file, 'w', encoding='utf-8') as f:
        json.dump(retry_results, f, ensure_ascii=False, indent=2)
    
    # Cập nhật file results chính
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    # Tính lại metrics
    scores = {"BLEU": [], "ROUGE": [], "METEOR": []}
    for r in all_results:
        if r.get('generated_answer'):
            scores["BLEU"].append(r.get('BLEU', 0))
            scores["ROUGE"].append(r.get('ROUGE', 0))
            scores["METEOR"].append(r.get('METEOR', 0))
    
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
            "llm_fallback_used": fallback_count,
            "still_failed": len(failed_queries) - success_count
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
    print(f"  - LLM Fallback: {fallback_count}")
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