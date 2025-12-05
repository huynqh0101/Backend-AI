import re

INPUT_FILE = r"D:\Khoaluan\ChatBot\backend-ai\data\cay_thuoc.txt"
OUTPUT_FILE = r"D:\Khoaluan\ChatBot\backend-ai\data\cay_thuoc_clean.txt"

def is_page_number(line):
    return re.match(r'^\s*\d+\s*$', line)

def is_herb_name(line):
    # Dòng tên cây: không bắt đầu bằng số, không thụt đầu dòng, không chứa dấu chấm, không quá ngắn
    return line and not line[0].isdigit() and not line.startswith(" ") and len(line.strip()) > 2 and '.' not in line

def clean_lines(lines):
    cleaned = []
    for line in lines:
        # Bỏ số trang
        if is_page_number(line):
            continue
        # Bỏ dòng trống, khoảng trắng dư
        line = line.strip()
        if not line:
            continue
        # Bỏ ký tự lạ (giữ lại tiếng Việt, số, dấu câu cơ bản)
        line = re.sub(r'[^\w\s,.;:()\-\–\[\]À-ỹà-ỹ]', '', line)
        cleaned.append(line)
    return cleaned

def join_description_blocks(lines):
    # Gom các dòng mô tả bị xuống dòng về 1 dòng (trừ khi là tên cây mới)
    result = []
    buffer = ""
    for line in lines:
        if is_herb_name(line):
            if buffer:
                result.append(buffer)
                buffer = ""
            result.append(line)
        else:
            if buffer:
                buffer += " " + line
            else:
                buffer = line
    if buffer:
        result.append(buffer)
    return result

if _name_ == "_main_":
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    cleaned = clean_lines(lines)
    joined = join_description_blocks(cleaned)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for line in joined:
            f.write(line.strip() + "\n")

    print(f"Đã làm sạch và lưu vào: {OUTPUT_FILE}")