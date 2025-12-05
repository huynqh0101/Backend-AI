import json
import os
import sys
from tqdm import tqdm
from dotenv import load_dotenv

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
RESULTS_FILE = os.path.join(BASE_DIR, 'results/experiment3_2hop_mixed_deepseek/results.json')
OUTPUT_DIR = os.path.join(BASE_DIR, 'results/experiment3_retry')
RETRY_LOG_FILE = os.path.join(OUTPUT_DIR, 'retry_log.json')


def find_failed_queries():
    """Tìm các câu bị fallback hoặc lỗi"""
    if not os.path.exists(RESULTS_FILE):
        print(f"❌ File not found: {RESULTS_FILE}")
        return [], []
    
    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # Lấy các câu bị fallback
    failed = []
    for r in results:
        if r.get('status') == 'fallback':  # Chỉ retry những câu fallback
            failed.append({
                'id': r['id'],
                'question': r['question'],
                'reference_answer': r.get('reference_answer', ''),
                'original_status': r.get('status', ''),
                'original_answer': r.get('generated_answer', '')
            })
    
    return failed, results


def retry_query(item):
    """Retry 1 câu hỏi"""
    question = item['question']
    
    log_entry = {
        'id': item['id'],
        'question': question,
        'reference_answer': item['reference_answer'],
        'original_status': item['original_status'],
        'original_answer': item['original_answer'],
        'retry_status': 'processing'
    }
    
    # === BƯỚC 1: Phân loại ===
    qtype, sub_type = classify_question_type(question)
    log_entry['question_type'] = f"{qtype}_{sub_type}"
    
    # === BƯỚC 2: Sinh Cypher ===
    try:
        cypher = fpt_generate_cypher(question, KG_SCHEMA, qtype, sub_type)
        log_entry['cypher_query'] = cypher
    except Exception as e:
        cypher = None
        log_entry['cypher_error'] = str(e)
    
    # === BƯỚC 3: Thực thi query ===
    if cypher:
        results = run_query(cypher)
        if results:
            log_entry['query_results'] = results[:5]
            log_entry['total_results'] = len(results)
    else:
        results = None
    
    # === BƯỚC 4: Sinh câu trả lời ===
    answer = None
    
    if results:
        # Thử trả lời từ KG
        answer = llm_generate_answer(question, results, qtype)
        
        if answer:
            log_entry['generated_answer'] = answer
            log_entry['retry_status'] = 'success'
        else:
            # Vẫn thất bại → Giữ nguyên fallback
            answer = item['original_answer']
            log_entry['generated_answer'] = answer
            log_entry['retry_status'] = 'still_fallback'
    else:
        # Vẫn không có kết quả → Giữ nguyên fallback
        answer = item['original_answer']
        log_entry['generated_answer'] = answer
        log_entry['retry_status'] = 'still_fallback'
    
    return log_entry


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 60)
    print("RETRY FAILED QUERIES - EXPERIMENT 3")
    print("=" * 60)
    
    # 1. Tìm các câu bị fallback
    failed_queries, all_results = find_failed_queries()
    
    if not failed_queries:
        print("\n✅ Không có câu nào bị fallback!")
        return
    
    print(f"\n📊 Thống kê:")
    print(f"   - Tổng số câu: {len(all_results)}")
    print(f"   - Số câu fallback: {len(failed_queries)}")
    print(f"   - Tỷ lệ fallback: {len(failed_queries)/len(all_results)*100:.1f}%")
    
    # 2. Backup file gốc TRƯỚC KHI retry
    import shutil
    backup_file = RESULTS_FILE.replace('.json', '_backup.json')
    shutil.copy(RESULTS_FILE, backup_file)
    print(f"\n✅ Đã backup: {backup_file}")
    
    # 3. Retry từng câu
    print(f"\n🔄 Bắt đầu retry {len(failed_queries)} câu...")
    
    retry_logs = []
    success_count = 0
    still_failed_count = 0
    
    for item in tqdm(failed_queries, desc="Retrying"):
        try:
            log = retry_query(item)
            retry_logs.append(log)
            
            if log['retry_status'] == 'success':
                success_count += 1
            else:
                still_failed_count += 1
                
        except Exception as e:
            print(f"\n❌ Error at ID {item['id']}: {e}")
            retry_logs.append({
                'id': item['id'],
                'question': item['question'],
                'error': str(e),
                'retry_status': 'error'
            })
    
    # 4. Tạo dict để tra cứu nhanh
    retry_dict = {log['id']: log for log in retry_logs}
    
    # 5. Cập nhật TRỰC TIẾP vào all_results
    for r in all_results:
        if r['id'] in retry_dict:
            retry_log = retry_dict[r['id']]
            if retry_log['retry_status'] == 'success':
                # Cập nhật câu trả lời mới
                r['generated_answer'] = retry_log['generated_answer']
                r['status'] = 'success'
                r['query_results'] = retry_log.get('query_results', [])
                r['retried'] = True
            else:
                # Vẫn giữ nguyên fallback nhưng đánh dấu đã retry
                r['retried'] = True
                r['retry_status'] = retry_log['retry_status']
    
    # 6. GHI ĐÈ trực tiếp vào file gốc
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Đã cập nhật: {RESULTS_FILE}")
    
    # 7. Lưu RETRY LOG (chỉ các câu retry thôi)
    with open(RETRY_LOG_FILE, 'w', encoding='utf-8') as f:
        json.dump(retry_logs, f, ensure_ascii=False, indent=2)
    
    # 8. Thống kê cuối cùng
    total_success = sum(1 for r in all_results if r['status'] == 'success')
    total_fallback = sum(1 for r in all_results if r['status'] == 'fallback')
    
    summary = {
        "retry_summary": {
            "total_retried": len(failed_queries),
            "retry_success": success_count,
            "still_fallback": still_failed_count,
            "improvement_rate": f"{success_count/len(failed_queries)*100:.1f}%" if len(failed_queries) > 0 else "0%"
        },
        "final_results": {
            "total_queries": len(all_results),
            "total_success": total_success,
            "total_fallback": total_fallback,
            "success_rate": f"{total_success/len(all_results)*100:.1f}%"
        }
    }
    
    summary_file = os.path.join(OUTPUT_DIR, 'retry_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    # 9. In kết quả
    print(f"\n" + "=" * 60)
    print("KẾT QUẢ RETRY")
    print("=" * 60)
    print(f"\n📊 Retry:")
    print(f"   - Đã retry: {len(failed_queries)} câu")
    print(f"   - Thành công: {success_count} ({success_count/len(failed_queries)*100:.1f}%)")
    print(f"   - Vẫn thất bại: {still_failed_count} ({still_failed_count/len(failed_queries)*100:.1f}%)")
    
    print(f"\n📈 Kết quả tổng thể (sau retry):")
    print(f"   - Tổng câu: {len(all_results)}")
    print(f"   - Success (KG): {total_success} ({total_success/len(all_results)*100:.1f}%)")
    print(f"   - Fallback (LLM): {total_fallback} ({total_fallback/len(all_results)*100:.1f}%)")
    
    improvement = success_count
    print(f"\n✨ Cải thiện: +{improvement} câu")
    
    print(f"\n📁 Files:")
    print(f"   - Backup: {backup_file}")
    print(f"   - Updated: {RESULTS_FILE}")
    print(f"   - Retry log: {RETRY_LOG_FILE}")
    print(f"   - Summary: {summary_file}")
    
    # 10. Lưu chi tiết các câu VẪN FAIL
    still_failed = [log for log in retry_logs if log['retry_status'] != 'success']
    if still_failed:
        failed_detail_file = os.path.join(OUTPUT_DIR, 'still_failed_detail.txt')
        with open(failed_detail_file, 'w', encoding='utf-8') as f:
            f.write("CÁC CÂU VẪN BỊ FAIL SAU KHI RETRY\n")
            f.write("=" * 80 + "\n\n")
            
            for i, log in enumerate(still_failed, 1):
                f.write(f"CÂU {i}/{len(still_failed)}\n")
                f.write("-" * 80 + "\n")
                f.write(f"ID: {log['id']}\n")
                f.write(f"Câu hỏi: {log['question']}\n")
                f.write(f"Đáp án chuẩn: {log.get('reference_answer', '')}\n")
                f.write(f"Cypher: {log.get('cypher_query', 'N/A')}\n")
                f.write(f"KG Results: {log.get('query_results', [])}\n")
                f.write(f"Retry Status: {log['retry_status']}\n")
                f.write("-" * 80 + "\n\n")
        
        print(f"   - Still failed detail: {failed_detail_file}")


if __name__ == "__main__":
    main()