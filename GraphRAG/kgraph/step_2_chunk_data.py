import re
import os

INPUT_FILE = r"D:\Code\Khoaluan\Backend-AI\data\cay_thuoc_clean2.txt"
OUTPUT_DIR = "chunks"
OUTPUT_FILE = r"D:\Code\Khoaluan\Backend-AI\data\cay_thuoc_chunks.txt"

def is_plant_name(line):
    """
    Nhận diện tên cây để bắt đầu một chunk mới.
    Logic: Dòng không bắt đầu bằng số thứ tự (1., 2.), ngắn, không phải mô tả dài,
    ký tự đầu tiên phải viết hoa, không chứa các từ khóa mô tả, và không chứa dấu câu/ký tự lạ.
    """
    # Không bắt đầu bằng số (ví dụ: 1. Tên gọi)
    if re.match(r'^\d+\.', line):
        return False
    # Ký tự đầu phải viết hoa
    if not line or not line[0].isupper():
        return False
    # Không chứa các từ khóa mô tả
    keywords = ["công", "dụng", "đơn", "thuốc", "là", "mô tả", "bộ phận", "thành phần", "tính vị", "tác dụng", "nơi sống", "thu hái"]
    lower_line = line.lower()
    if any(kw in lower_line for kw in keywords):
        return False
    # Không chứa dấu câu/ký tự lạ
    if re.search(r'[.,;:()\-\[\]{}!?\"\'/\\]', line):
        return False
    # Độ dài ngắn (tên cây thường < 50 ký tự) và không chứa quá nhiều dấu câu
    if len(line) < 50 and line.count(',') < 2:
        return True
    return False

def chunk_text_by_plant(input_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    chunks = []
    current_chunk = []

    for line in lines:
        line = line.strip()
        if not line: continue

        # Nếu phát hiện tên cây mới -> Lưu chunk cũ, tạo chunk mới
        if is_plant_name(line):
            if current_chunk:
                chunks.append("\n".join(current_chunk))
            current_chunk = [line]
        else:
            current_chunk.append(line)

    # Lưu chunk cuối cùng
    if current_chunk:
        chunks.append("\n".join(current_chunk))

    print(f"Đã phân tách được {len(chunks)} cây thuốc.")
    return chunks

if __name__ == "__main__":
    chunks = chunk_text_by_plant(INPUT_FILE)
    # In thử 1 chunk đầu tiên để kiểm tra
    if chunks:
        print("-" * 20 + " MẪU CHUNK 1 " + "-" * 20)
        print(chunks[0])
        print("-" * 50)
    # Ghi toàn bộ chunk ra file
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.strip() + "\n\n")
    print(f"Đã lưu các chunk vào: {OUTPUT_FILE}")