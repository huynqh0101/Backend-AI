"""
Regenerate generated_answer cho toàn bộ results.json
GHI ĐÈ lên file gốc (có backup trước)
+ SẮP XẾP LẠI theo ID từ bé đến lớn
"""
import json
import os
import sys
import time
import shutil
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ============= FPT API CONFIG =============
BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = os.getenv("FPT_API_KEY")
MODEL_NAME = "Llama-3.3-70B-Instruct"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=30.0)

# ============= PATHS =============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(BASE_DIR, 'results/experiment3_2hop_mixed/results.json')
BACKUP_FILE = os.path.join(BASE_DIR, 'results/experiment3_2hop_mixed/results_backup_before_regen.json')
CHECKPOINT_FILE = os.path.join(BASE_DIR, 'results/experiment3_2hop_mixed/regen_checkpoint.json')


def llm_generate_answer_direct(question, kg_results, question_type='1hop'):
    """
    Sinh câu trả lời TỰ NHIÊN từ kết quả KG - DÙNG TRỰC TIẾP FPT API
    """
    
    if not kg_results:
        return None
    
    # Giới hạn context
    context = json.dumps(kg_results[:10], ensure_ascii=False, indent=2)
    
    system_prompt = """
Bạn là chuyên gia Y học cổ truyền Việt Nam.

🎯 NHIỆM VỤ:
Dựa vào dữ liệu từ Knowledge Graph, trả lời câu hỏi một cách TỰ NHIÊN, DỄ HIỂU.

⚠️ QUY TẮC BẮT BUỘC:

1️⃣ TỔNG HỢP ĐẦY ĐỦ:
   - Nếu có NHIỀU bài thuốc → LIỆT KÊ TẤT CẢ
   - Nếu có NHIỀU nguyên liệu → LIỆT KÊ TẤT CẢ
   - Nếu có NHIỀU công hiệu → LIỆT KÊ TẤT CẢ
   ❌ CẤM chỉ nói 1 cái rồi bỏ qua phần còn lại

2️⃣ ĐỊNH DẠNG RÕ RÀNG:
   ✅ Có nhiều bài thuốc:
      "Có thể dùng các bài thuốc: A, B, C, D, E"
   ✅ Có nhiều nguyên liệu:
      "Bài X cần: nguyên liệu 1, 2, 3, 4"
   ✅ Liệt kê theo dạng danh sách nếu >3 item

3️⃣ NGẮN GỌN NHƯNG ĐẦY ĐỦ:
   - Không giải thích dài dòng
   - Không thêm thông tin ngoài dữ liệu
   - Ưu tiên liệt kê trực tiếp

4️⃣ TRƯỜNG HỢP ĐẶC BIỆT:
   - Nếu hỏi "bài thuốc nào" → PHẢI liệt kê TẤT CẢ bài thuốc
   - Nếu hỏi "nguyên liệu gì" → PHẢI liệt kê TẤT CẢ nguyên liệu của TỪNG bài
   - Nếu hỏi "công hiệu gì" → PHẢI liệt kê TẤT CẢ công hiệu

❌ VÍ DỤ SAI (CHỈ LẤY 1 CÁI):
Q: "Chữa bệnh A bằng bài thuốc nào?"
KG: [{"bài_thuốc": "X"}, {"bài_thuốc": "Y"}, {"bài_thuốc": "Z"}]
BAD: "Dùng bài thuốc X"  ← SAI! Thiếu Y, Z

✅ VÍ DỤ ĐÚNG (TỔNG HỢP ĐẦY ĐỦ):
Q: "Chữa bệnh hoàng đản bằng bài thuốc nào và cần nguyên liệu gì?"
KG: [
  {"bài_thuốc": "cá chuối", "nguyên_liệu": ["Cá chuối"]},
  {"bài_thuốc": "mật ong", "nguyên_liệu": ["Nước sôi", "Mật ong"]},
  {"bài_thuốc": "nhân trần, rễ cỏ tranh", "nguyên_liệu": ["Nước", "Đường phèn", "Nhân trần", "Rễ cỏ tranh"]}
]

GOOD: "Có thể dùng các bài thuốc sau:
1. Cá chuối (cần: Cá chuối)
2. Mật ong (cần: Nước sôi, Mật ong)
3. Nhân trần, rễ cỏ tranh (cần: Nước, Đường phèn, Nhân trần, Rễ cỏ tranh)"

✅ VÍ DỤ KHÁC:
Q: "Bài thuốc gừng có công hiệu gì?"
KG: [{"công_hiệu": "A"}, {"công_hiệu": "B"}, {"công_hiệu": "C"}]
GOOD: "Bài thuốc gừng có các công hiệu: A, B, C"
"""

    user_prompt = f"""
Câu hỏi: {question}

Dữ liệu từ Knowledge Graph:
{context}

⚠️ LƯU Ý: Dữ liệu trên có THỂ CÓ NHIỀU HÀNG → PHẢI TỔNG HỢP TẤT CẢ!

Hãy trả lời:
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        answer = response.choices[0].message.content.strip()
        
        if len(answer) < 10:
            return None
        
        return answer
        
    except Exception as e:
        print(f"⚠️ LLM answer generation failed: {e}")
        return None


class AnswerRegenerator:
    
    def __init__(self):
        self.results = []
        self.updated_count = 0
        self.failed_count = 0
        self.last_index = -1
    
    def load_results(self):
        """Load file results.json"""
        print(f"📥 Loading: {RESULTS_FILE}")
        with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
            self.results = json.load(f)
        print(f"✅ Loaded {len(self.results)} entries")
    
    def sort_by_id(self):
        """Sắp xếp lại theo ID từ bé đến lớn"""
        print(f"\n🔄 Sorting by ID...")
        
        # Kiểm tra xem có field 'id' không
        has_id = all('id' in entry for entry in self.results)
        
        if not has_id:
            print("⚠️  Some entries missing 'id' field. Adding sequential IDs...")
            for idx, entry in enumerate(self.results):
                if 'id' not in entry:
                    entry['id'] = idx + 1
        
        # Sắp xếp theo ID
        self.results.sort(key=lambda x: x.get('id', 0))
        
        print(f"✅ Sorted {len(self.results)} entries by ID")
    
    def backup_original(self):
        """Backup file gốc trước khi ghi đè"""
        print(f"💾 Creating backup: {BACKUP_FILE}")
        shutil.copy(RESULTS_FILE, BACKUP_FILE)
        print(f"✅ Backup created")
    
    def load_checkpoint(self):
        """Load checkpoint nếu có"""
        if os.path.exists(CHECKPOINT_FILE):
            try:
                with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                    checkpoint = json.load(f)
                self.last_index = checkpoint.get('last_index', -1)
                print(f"📍 Resuming from index {self.last_index + 1}")
                return True
            except:
                return False
        return False
    
    def save_checkpoint(self):
        """Lưu checkpoint"""
        checkpoint = {
            'last_index': self.last_index,
            'updated_count': self.updated_count,
            'failed_count': self.failed_count,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)
    
    def regenerate_single_answer(self, entry, idx):
        """Regenerate answer cho 1 entry"""
        question = entry.get('question', '')
        query_results = entry.get('query_results', [])
        question_type = entry.get('question_type', '1hop')
        
        if not query_results:
            # Không có KG results → giữ nguyên
            return entry
        
        # Generate answer MỚI với FPT API
        try:
            new_answer = llm_generate_answer_direct(question, query_results, question_type)
            
            if new_answer:
                entry['generated_answer'] = new_answer
                self.updated_count += 1
            else:
                # Nếu generate thất bại → giữ nguyên
                self.failed_count += 1
                print(f"\n⚠️  Failed to regenerate #{idx + 1}: {question[:50]}...")
        
        except Exception as e:
            self.failed_count += 1
            print(f"\n❌ Error #{idx + 1}: {e}")
        
        return entry
    
    def regenerate_all(self):
        """Regenerate toàn bộ answers"""
        has_checkpoint = self.load_checkpoint()
        start_idx = self.last_index + 1 if has_checkpoint else 0
        
        if start_idx >= len(self.results):
            print("✅ Already completed!")
            return
        
        print(f"\n🔄 Regenerating answers from #{start_idx + 1} to #{len(self.results)}...")
        
        with tqdm(total=len(self.results) - start_idx, desc="Regenerating", unit="answer") as pbar:
            for idx in range(start_idx, len(self.results)):
                entry = self.results[idx]
                
                # Regenerate
                self.results[idx] = self.regenerate_single_answer(entry, idx)
                self.last_index = idx
                
                # Checkpoint mỗi 100 câu
                if (idx + 1) % 100 == 0:
                    self.save_checkpoint()
                    self.save_results(is_final=False)
                
                pbar.update(1)
                
                # Rate limit
                time.sleep(0.2)
        
        print(f"\n✅ Regeneration completed!")
        print(f"   Updated: {self.updated_count}")
        print(f"   Failed: {self.failed_count}")
        print(f"   Total: {len(self.results)}")
    
    def save_results(self, is_final=True):
        """Lưu kết quả (GHI ĐÈ lên file gốc)"""
        if is_final:
            print(f"\n💾 Saving to: {RESULTS_FILE}")
        
        with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        if is_final:
            print(f"✅ File updated successfully!")
            
            # Xóa checkpoint sau khi hoàn thành
            if os.path.exists(CHECKPOINT_FILE):
                os.remove(CHECKPOINT_FILE)
                print(f"🗑️  Removed checkpoint file")
    
    def run(self):
        """Quy trình chính"""
        print("="*80)
        print("🔄 REGENERATE GENERATED_ANSWER - GHI ĐÈ FILE GỐC")
        print(f"📡 Using: {MODEL_NAME} via FPT API")
        print("="*80)
        
        # 1. Load results
        self.load_results()
        
        # 2. Sắp xếp theo ID
        self.sort_by_id()
        
        # 3. Backup
        if not os.path.exists(BACKUP_FILE):
            self.backup_original()
        else:
            print(f"⚠️  Backup already exists: {BACKUP_FILE}")
        
        # 4. Regenerate
        self.regenerate_all()
        
        # 5. Save final (giữ nguyên thứ tự đã sắp xếp)
        self.save_results(is_final=True)
        
        print("\n" + "="*80)
        print("✅ COMPLETED!")
        print("="*80)
        print(f"📄 Original file (updated): {RESULTS_FILE}")
        print(f"💾 Backup file: {BACKUP_FILE}")
        print(f"📊 Statistics:")
        print(f"   - Total entries: {len(self.results)}")
        print(f"   - Successfully updated: {self.updated_count}")
        print(f"   - Failed to update: {self.failed_count}")
        print(f"   - Sorted by ID: ✅")
        print("="*80)


def main():
    if not os.path.exists(RESULTS_FILE):
        print(f"❌ File not found: {RESULTS_FILE}")
        return
    
    regenerator = AnswerRegenerator()
    regenerator.run()


if __name__ == "__main__":
    main()