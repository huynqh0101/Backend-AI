import json
import os

def convert_answer_list_to_string(input_file, output_file):
    """
    Chuyển đổi answer từ list sang string (nối bằng dấu phẩy)
    
    Args:
        input_file: Đường dẫn file JSON gốc
        output_file: Đường dẫn file JSON mới
    """
    print(f"Đang đọc file: {input_file}")
    
    # Đọc file JSON gốc
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Tổng số câu hỏi: {len(data)}")
    
    # Thống kê
    list_count = 0
    string_count = 0
    
    for item in data:
        if 'answer' in item:
            if isinstance(item['answer'], list):
                item['answer'] = ', '.join(str(ans) for ans in item['answer'])
                list_count += 1
            elif isinstance(item['answer'], str):
                string_count += 1
    
    print(f"\n📊 Thống kê:")
    print(f"  - Đã chuyển từ list sang string: {list_count} câu")
    print(f"  - Giữ nguyên dạng string: {string_count} câu")
    
    # Ghi ra file mới
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Hoàn tất! File mới đã được lưu tại: {output_file}")
    
    # In một vài ví dụ
    print(f"\n📝 Ví dụ một vài câu sau khi chuyển đổi:")
    for i, item in enumerate(data[:3]):
        print(f"\n--- Câu {i+1} ---")
        print(f"Question: {item.get('question', 'N/A')}")
        print(f"Answer: {item.get('answer', 'N/A')[:100]}...")


if __name__ == "__main__":
    # Đường dẫn file
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    INPUT_FILE = os.path.join(BASE_DIR, '../../data/benchmark/1hop.json')
    OUTPUT_FILE = os.path.join(BASE_DIR, '../../data/benchmark/1hop_converted.json')
    
    print("="*80)
    print("CHUYỂN ĐỔI ANSWER TỪ LIST SANG STRING")
    print("="*80)
    
    # Kiểm tra file tồn tại
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Lỗi: Không tìm thấy file {INPUT_FILE}")
        exit(1)
    
    # Chạy chuyển đổi
    convert_answer_list_to_string(INPUT_FILE, OUTPUT_FILE)
    
    print("="*80)