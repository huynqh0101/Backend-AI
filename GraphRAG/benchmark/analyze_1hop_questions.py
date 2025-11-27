import json
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import numpy as np
import re
import os

# Cấu hình đường dẫn file JSON của bạn
DATA_FILE = '../../data/benchmark/1hop.json'  # Sửa lại đường dẫn nếu cần
OUTPUT_DIR = "charts"  # Thư mục lưu ảnh

def load_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def tokenize(text):
    # Nếu là list, nối lại thành chuỗi
    if isinstance(text, list):
        text = " ".join(text)
    return re.findall(r'\w+', text.lower())

def analyze_dataset(data):
    # 1. QUESTION DISTRIBUTION
    q_types = [item.get('question_type', 'Unknown') for item in data]
    type_counts = Counter(q_types)
    
    # 2. LEXICAL STATISTICS (Độ dài câu)
    q_lengths = [len(tokenize(item['question'])) for item in data]
    a_lengths = [len(tokenize(item['answer'])) for item in data if 'answer' in item]
    
    # 3. TOKEN FREQUENCY
    stopwords = set(['là', 'của', 'những', 'các', 'có', 'gì', 'nào', 'được', 'trong', 'với', 'và']) 
    q_tokens = [t for item in data for t in tokenize(item['question']) if t not in stopwords]
    a_tokens = [t for item in data for t in tokenize(item['answer']) if t not in stopwords and 'answer' in item]
    q_token_counts = Counter(q_tokens).most_common(20)
    a_token_counts = Counter(a_tokens).most_common(20)

    return type_counts, q_lengths, q_token_counts, a_token_counts

def plot_charts(type_counts, q_lengths, q_token_counts, a_token_counts, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # --- Biểu đồ 1: Question Distribution ---
    plt.figure(figsize=(10, 6))
    types = list(type_counts.keys())
    counts = list(type_counts.values())
    sns.barplot(x=counts, y=types, palette="viridis")
    plt.title("Phân bố các loại câu hỏi (Question Types)")
    plt.xlabel("Số lượng")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "question_distribution.png"))
    plt.close()

    # --- Biểu đồ 2: Lexical Statistics (Histogram độ dài) ---
    plt.figure(figsize=(10, 6))
    sns.histplot(q_lengths, kde=True, bins=20, color="skyblue")
    plt.title("Phân bố độ dài câu hỏi (Số từ/câu)")
    plt.xlabel("Số từ")
    plt.ylabel("Số lượng câu")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "lexical_statistics.png"))
    plt.close()

    # --- Biểu đồ 3a: Token Frequency in Questions ---
    plt.figure(figsize=(8, 10))
    q_words = [x[0] for x in q_token_counts]
    q_freqs = [x[1] for x in q_token_counts]
    sns.barplot(x=q_freqs, y=q_words, color="#34495e")  # Xám xanh đậm
    plt.title("Top-20 Tokens in Questions", fontsize=20)
    plt.xlabel("Tần suất", fontsize=18)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "token_frequency_questions.png"))
    plt.close()

    # --- Biểu đồ 3b: Token Frequency in Answers ---
    plt.figure(figsize=(8, 10))
    a_words = [x[0] for x in a_token_counts]
    a_freqs = [x[1] for x in a_token_counts]
    sns.barplot(x=a_freqs, y=a_words, color="#0E562C")  # Xanh lá đậm
    plt.title("Top-20 Tokens in Answers", fontsize=20)
    plt.xlabel("Tần suất", fontsize=18)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "token_frequency_answers.png"))
    plt.close()

    print(f"Đã lưu: {os.path.join(output_dir, 'token_frequency_questions.png')}")
    print(f"Đã lưu: {os.path.join(output_dir, 'token_frequency_answers.png')}")

def calc_vocab_and_ttr(data):
    stopwords = set(['là', 'của', 'những', 'các', 'có', 'gì', 'nào', 'được', 'trong', 'với', 'và'])
    q_tokens = [t for item in data for t in tokenize(item['question']) if t not in stopwords]
    a_tokens = [t for item in data for t in tokenize(item['answer']) if t not in stopwords and 'answer' in item]
    q_vocab = set(q_tokens)
    a_vocab = set(a_tokens)
    q_ttr = len(q_vocab) / len(q_tokens) if q_tokens else 0
    a_ttr = len(a_vocab) / len(a_tokens) if a_tokens else 0
    print("Vocabulary size (Question):", len(q_vocab))
    print("Vocabulary size (Answer):", len(a_vocab))
    print("Type-Token Ratio (Question):", round(q_ttr, 4))
    print("Type-Token Ratio (Answer):", round(a_ttr, 4))

if __name__ == "__main__":
    try:
        data = load_data(DATA_FILE)
        if isinstance(data, dict):
            full_data = data.get('train', []) + data.get('test', [])
        else:
            full_data = data
        stats = analyze_dataset(full_data)
        plot_charts(*stats, OUTPUT_DIR)
        calc_vocab_and_ttr(full_data)  # Thêm dòng này để in ra các chỉ số
        print("Xong! Hãy kiểm tra các file ảnh trong thư mục 'charts'.")
    except Exception as e:
        print(f"Lỗi: {e}")