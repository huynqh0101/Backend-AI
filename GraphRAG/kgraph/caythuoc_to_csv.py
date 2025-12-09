import requests
import csv
import os
from openai import OpenAI
from dotenv import load_dotenv
import io

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = os.getenv("FPT_API_KEY")
MODEL_NAME = "Llama-3.3-70B-Instruct"
MAX_TOKENS = 4096  
TEMPERATURE = 0.2 

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=10.0
)

DATA_DIR = os.path.join(
    os.path.dirname(
        os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )
    ),
    "data"
)
INPUT_TXT_FILE = r"D:\Code\Khoaluan\Backend-AI\data\cay_thuoc_chunks.txt"
OUTPUT_CSV_FILE = r"D:\Code\Khoaluan\Backend-AI\data\cay_thuoc_test.csv"

CSV_COLUMNS = [
    "Tên chính", "Tên khác", "Tên khoa học", "Họ", "Mô tả", "Bộ phận dùng",
    "Nơi sống và thu hái", "Thành phần hoá học", "Tính vị, tác dụng",
    "Công dụng, chỉ định và phối hợp", "Bệnh", "Liều dùng", "Đơn thuốc",
    "", "", "", "", "", "", "", "", ""
]

PROMPT = (
    "Hãy phân tích nội dung TXT sau và điền thông tin vào các cột sau, không được bỏ sót thông tin nào nếu có:\n"
    "Tên chính, Tên khác, Tên khoa học, Họ, Mô tả, Bộ phận dùng, Nơi sống và thu hái, Thành phần hoá học, Tính vị, tác dụng, Công dụng, chỉ định và phối hợp, Bệnh, Liều dùng, Đơn thuốc.\n"
    "Chỉ trả về bảng CSV, mỗi trường một cột, không thêm giải thích, không thêm ký hiệu markdown.\n"
    "Nếu không có thông tin thì để trống."
)

# --- Hàm chia nhỏ văn bản theo dòng ---
def split_text_by_lines(text, chunk_size=1000):
    lines = text.split('\n')
    for i in range(0, len(lines), chunk_size):
        yield '\n'.join(lines[i:i+chunk_size])

def read_blocks(input_file):
    with open(input_file, "r", encoding="utf-8") as f:
        content = f.read()
    # Mỗi block cách nhau bởi 2 dòng xuống (hoặc 1 dòng trống)
    blocks = [block.strip() for block in content.split('\n\n') if block.strip()]
    return blocks

def read_chunks(chunk_file):
    with open(chunk_file, "r", encoding="utf-8") as f:
        content = f.read()
    # Mỗi chunk cách nhau bởi 1 dòng trống
    chunks = [chunk.strip() for chunk in content.split('\n\n') if chunk.strip()]
    return chunks

# --- Hàm gọi API ---
def convert_txt_to_csv(input_file, output_file, num_test_chunks=2):
    chunks = read_chunks(input_file)[:num_test_chunks]  # Chỉ lấy 2 chunk đầu
    all_rows = []
    header_found = False

    for chunk in chunks:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": f"{PROMPT}\n\n{chunk}"}
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS
        )
        csv_data = response.choices[0].message.content
        print(f"Raw output:\n{csv_data}\n{'-'*40}")

        try:
            reader = csv.reader(io.StringIO(csv_data))
            for row in reader:
                # Loại bỏ dòng header lặp lại
                if row and row[0].strip().lower() == "tên chính":
                    if not header_found:
                        header_found = True
                        continue
                    else:
                        continue
                if any(cell.strip() for cell in row):
                    all_rows.append(row)
        except Exception as e:
            print(f"Lỗi xử lý dữ liệu trả về: {e}")

    if all_rows:
        with open(output_file, "w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(CSV_COLUMNS)
            writer.writerows(all_rows)
        print(f"Đã chuyển đổi thành công! File CSV lưu tại: {output_file}")
    else:
        print("Không có dữ liệu nào được ghi vào file CSV.")

# --- Chạy chương trình ---
if __name__ == "__main__":
    convert_txt_to_csv(INPUT_TXT_FILE, OUTPUT_CSV_FILE, num_test_chunks=2)
    #test_block = "Actisô\n1. Tên thường gọi: Actisô\n2. Tên khoa học: Cynara scolymus L., thuộc họ cúc - Asteraceae"
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": f"{PROMPT}\n\n{test_block}"}
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS
    )
    print(response.choices[0].message.content)

    CHUNK_FILE = r"D:\Code\Khoaluan\Backend-AI\data\cay_thuoc_chunks.txt"
    chunks = read_chunks(CHUNK_FILE)
    print(f"Đã đọc được {len(chunks)} cây thuốc.")
    print("Mẫu chunk đầu tiên:\n", chunks[0])