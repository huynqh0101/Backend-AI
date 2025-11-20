"""
Hệ thống RAG 2 bước với LLM cho Knowledge Graph V5
Database: dongyi
"""

from neo4j import GraphDatabase
import requests
import json
import re
from typing import List, Dict

# --- Configuration ---
NEO4J_URI = "neo4j://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "huy1552004"
NEO4J_DATABASE = "dongyi"

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:latest"

print("=" * 70)
print("HỆ THỐNG RAG - KNOWLEDGE GRAPH V5 (dongyi)")
print("=" * 70)
print(f"✓ Neo4j Database: {NEO4J_DATABASE}")
print(f"✓ Ollama Model: {OLLAMA_MODEL}")
print("=" * 70 + "\n")


class OllamaService:
    """Service gọi Ollama LLM"""
    
    def __init__(self, base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.api_url = f"{self.base_url}/api/generate"
    
    def call_llm(self, prompt: str, temperature: float = 0.1, max_tokens: int = 500) -> str:
        """Gọi LLM với prompt - WITH RETRY"""
        max_retries = 2
        
        for attempt in range(max_retries):
            try:
                payload = {
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    }
                }
                
                # GIẢM TIMEOUT: 30s thay vì 90s
                response = requests.post(self.api_url, json=payload, timeout=30)
                
                if response.status_code == 200:
                    result = response.json()
                    return result.get('response', '').strip()
                else:
                    print(f"Lỗi Ollama (attempt {attempt+1}): {response.status_code}")
                    if attempt < max_retries - 1:
                        continue
                    return ""
                        
            except requests.Timeout:
                print(f"Timeout (attempt {attempt+1})")
                if attempt < max_retries - 1:
                    continue
                return ""
            except Exception as e:
                print(f"Lỗi gọi LLM (attempt {attempt+1}): {e}")
                if attempt < max_retries - 1:
                    continue
                return ""
        
        return ""


class Neo4jRAG:
    """RAG System cho KG V5"""
    
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
        self.database = NEO4J_DATABASE
        self.llm = OllamaService()
        
        # SCHEMA NGẮN GỌN HƠN
        self.kg_schema = """
NODES:
- CÂY_THUỐC {tên_chính, tên_khoa_học, mô_tả, tính_vị_tác_dụng, công_dụng, liều_dùng}
- BÀI_THUỐC {tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý}
- NGUYÊN_LIỆU {tên_nguyên_liệu}
- BỆNH {tên_bệnh, mô_tả}
- TRIỆU_CHỨNG {mô_tả}
- CÔNG_HIỆU {tên_công_hiệu}

RELATIONSHIPS:
- (CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC {tên})
- (NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)
- (BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU {liều_lượng}]->(NGUYÊN_LIỆU)
- (BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
"""
        
        self.cypher_examples = """
VÍ DỤ 1:
Q: "Cây tre là gì?"
Cypher:
MATCH (c:CÂY_THUỐC)
WHERE toLower(c.tên_chính) CONTAINS 'tre'
OPTIONAL MATCH (c)-[:CÒN_GỌI_LÀ]->(alias:TÊN_KHÁC)
RETURN c.tên_chính, c.tên_khoa_học, c.mô_tả, c.công_dụng, 
       collect(alias.tên) AS tên_khác
LIMIT 3

VÍ DỤ 2:
Q: "Bài thuốc từ cam thảo"
Cypher:
MATCH (c:CÂY_THUỐC)<-[:LÀ_DƯỢC_LIỆU_TỪ]-(nl:NGUYÊN_LIỆU)
      <-[r:CHỨA_NGUYÊN_LIỆU]-(bt:BÀI_THUỐC)
WHERE toLower(c.tên_chính) CONTAINS 'cam thảo'
OPTIONAL MATCH (bt)-[:ĐIỀU_TRỊ]->(b:BỆNH)
RETURN bt.tên_bài_thuốc, nl.tên_nguyên_liệu, r.liều_lượng,
       bt.liều_lượng_cách_dùng, collect(b.tên_bệnh) AS bệnh_trị
LIMIT 10

VÍ DỤ 3:
Q: "Thuốc chữa sốt?"
Cypher:
MATCH (bt:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(b.tên_bệnh) CONTAINS 'sốt'
OPTIONAL MATCH (bt)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
RETURN bt.tên_bài_thuốc, bt.liều_lượng_cách_dùng, b.tên_bệnh,
       collect(nl.tên_nguyên_liệu) AS nguyên_liệu
LIMIT 10

VÍ DỤ 4:
Q: "Lá tre có tác dụng gì?"
Cypher:
MATCH (c:CÂY_THUỐC)
WHERE toLower(c.tên_chính) CONTAINS 'tre'
RETURN c.tên_chính, c.tính_vị_tác_dụng, c.công_dụng
LIMIT 3

VÍ DỤ 5:
Q: "Cây actisô điều trị bệnh gì?"
Cypher:
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) CONTAINS 'actisô'
RETURN c.tên_chính, collect(b.tên_bệnh) AS bệnh_điều_trị
LIMIT 5
"""

    def close(self):
        self.driver.close()
    
    def analyze_question(self, question: str) -> Dict:
        """Phân tích câu hỏi bằng LLM - WITH TIMEOUT"""
        
        # QUICK CHECK: Nếu câu hỏi quá ngắn → skip LLM
        if len(question.strip()) <= 10 and 'bài thuốc' not in question.lower():
            print("STEP 1: Câu hỏi ngắn → Dùng rule-based...")
            return self._fallback_analysis(question)
        
        prompt = f"""Bạn là chuyên gia phân tích câu hỏi về Y học Đông y.
Phân tích câu hỏi và trả về JSON:

{{
  "intent": "<herb_info|remedy_list|disease_remedy|symptom_remedy|effect_info>",
  "main_entity": "<tên thực thể chính>",
  "entity_type": "<CÂY_THUỐC|BỆNH|TRIỆU_CHỨNG|BÀI_THUỐC|CÔNG_HIỆU>",
  "keywords": ["<keyword1>", "<keyword2>"],
  "search_target": "<mô tả ngắn gọn>"
}}

ĐỊNH NGHĨA INTENT:
- herb_info: Hỏi thông tin CÂY THUỐC (tên đơn giản, "là gì", "thông tin về...")
  VD: "cây tre", "ắc ó", "cam thảo là gì?"
  
- remedy_list: Hỏi BÀI THUỐC từ CÂY THUỐC (có từ "bài thuốc", "đơn thuốc")
  VD: "bài thuốc từ cây tre", "đơn thuốc có cam thảo"
  
- disease_remedy: Hỏi cách chữa BỆNH (có từ "chữa", "trị", "điều trị")
  VD: "thuốc chữa sốt?", "trị ho bằng gì?"
  
- symptom_remedy: Hỏi cách chữa TRIỆU CHỨNG
  VD: "khó tiêu uống gì?", "mệt mỏi dùng gì?"
  
- effect_info: Hỏi CÔNG HIỆU/TÁC DỤNG (có từ "tác dụng", "công dụng")
  VD: "tre có tác dụng gì?", "công dụng của lá tre?"

QUY TẮC ƯU TIÊN:
1. Nếu chỉ là TÊN CÂY (1-3 từ, không có động từ) → herb_info
2. Nếu có "bài thuốc" → remedy_list
3. Nếu có "chữa/trị" → disease_remedy

VÍ DỤ:
Q: "ắc ó" → {{"intent": "herb_info", "main_entity": "ắc ó", "entity_type": "CÂY_THUỐC", "keywords": ["ắc ó"], "search_target": "thông tin về ắc ó"}}
Q: "cây tre" → {{"intent": "herb_info", "main_entity": "tre", "entity_type": "CÂY_THUỐC", "keywords": ["tre"], "search_target": "thông tin về tre"}}
Q: "bài thuốc từ cây cam thảo" → {{"intent": "remedy_list", "main_entity": "cam thảo", "entity_type": "CÂY_THUỐC", "keywords": ["cam thảo"], "search_target": "bài thuốc sử dụng cam thảo"}}

BÂY GIỜ PHÂN TÍCH:
Câu hỏi: "{question}"

CHỈ TRẢ VỀ JSON, KHÔNG GIẢI THÍCH:"""

        print("STEP 1: Phân tích câu hỏi...")
        
        try:
            # GIẢM TIMEOUT: 30s thay vì 90s
            response = self.llm.call_llm(prompt, temperature=0.05, max_tokens=200)
            
            # FALLBACK NHANH nếu response rỗng
            if not response or len(response) < 10:
                print("   LLM trả về rỗng → Fallback")
                return self._fallback_analysis(question)
            
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                analysis = json.loads(json_match.group())
                
                # VALIDATE: Nếu intent = "Không xác định" → fallback
                if analysis.get('intent') in ['Không xác định', 'unknown', None]:
                    print("   LLM không xác định intent → Fallback")
                    return self._fallback_analysis(question)
                
                print(f"   Intent: {analysis.get('intent')}")
                print(f"   Entity: {analysis.get('main_entity')} ({analysis.get('entity_type')})")
                return analysis
            else:
                print("   Không parse được JSON → Fallback")
                return self._fallback_analysis(question)
                
        except Exception as e:
            print(f"   Lỗi LLM: {e} → Fallback")
            return self._fallback_analysis(question)
    
    def _fallback_analysis(self, question: str) -> Dict:
        """Fallback nếu LLM thất bại - ALWAYS PREFER herb_info"""
        q_lower = question.lower().strip()
        
        # RULE 1: Nếu có "bài thuốc" + từ khóa → remedy_list
        if 'bài thuốc' in q_lower or 'đơn thuốc' in q_lower:
            # Extract entity sau "từ", "cây", "có"...
            for prefix in ['từ cây ', 'từ ', 'cây ', 'có ', 'dùng ']:
                if prefix in q_lower:
                    parts = q_lower.split(prefix, 1)
                    if len(parts) > 1:
                        entity = parts[1].strip().rstrip('?').rstrip()
                        return {
                            "intent": "remedy_list",
                            "main_entity": entity,
                            "entity_type": "CÂY_THUỐC",
                            "keywords": [entity],
                            "search_target": f"bài thuốc từ {entity}"
                        }
    
        # RULE 2: Nếu có "chữa", "trị", "điều trị" → disease_remedy
        if any(kw in q_lower for kw in ['chữa', 'trị', 'điều trị', 'chữa bệnh']):
            # Loại bỏ các từ không cần
            entity = q_lower
            for remove_word in ['thuốc gì', 'thuốc nào', 'bằng gì', 'chữa', 'trị', 'điều trị']:
                entity = entity.replace(remove_word, '').strip()
            
            return {
                "intent": "disease_remedy",
                "main_entity": entity,
                "entity_type": "BỆNH",
                "keywords": [entity],
                "search_target": f"bài thuốc chữa {entity}"
            }
        
        # RULE 3: Nếu có "tác dụng", "công dụng" → effect_info
        if any(kw in q_lower for kw in ['tác dụng', 'công dụng', 'công hiệu']):
            entity = q_lower.replace('có tác dụng gì', '').replace('có công dụng gì', '')
            entity = entity.replace('cây ', '').replace('?', '').strip()
            
            return {
                "intent": "effect_info",
                "main_entity": entity,
                "entity_type": "CÂY_THUỐC",
                "keywords": [entity],
                "search_target": f"công dụng của {entity}"
            }
        
        # RULE 4 (DEFAULT): CÂU HỎI ĐƠN GIẢN → herb_info
        # Loại bỏ "cây", "là gì", "?"
        entity = q_lower.replace('cây ', '').replace('là gì', '').replace('?', '').strip()
        
        # Nếu entity rỗng → dùng toàn bộ câu hỏi
        if not entity or len(entity) < 2:
            entity = question.strip().rstrip('?')
        
        return {
            "intent": "herb_info",
            "main_entity": entity,
            "entity_type": "CÂY_THUỐC",
            "keywords": [entity],
            "search_target": f"thông tin về {entity}"
        }
    
    # ========== STEP 2: TẠO CYPHER QUERY BẰNG LLM ==========
    def generate_cypher(self, analysis: Dict) -> str:
        """SINH CYPHER TỰ ĐỘNG BẰNG LLM"""
        
        question = analysis.get('search_target', '')
        keywords = analysis.get('keywords', [])
        
        print(f"\nSTEP 2: Sinh Cypher query từ câu hỏi...")
        
        prompt = f"""Bạn là chuyên gia Neo4j Cypher. Tạo query CHÍNH XÁC cho cơ sở dữ liệu Đông y.

SCHEMA:
{self.kg_schema}

{self.cypher_examples}

QUY TẮC:
1. LUÔN dùng toLower() khi so sánh chuỗi
2. Dùng CONTAINS thay vì = để tìm kiếm linh hoạt
3. OPTIONAL MATCH cho quan hệ không bắt buộc
4. collect() để gom dữ liệu liên quan
5. LIMIT để tránh trả về quá nhiều
6. CHỈ DÙNG các node/relationship có trong SCHEMA

KEYWORDS: {keywords}

CÂU HỎI: "{question}"

SINH CYPHER (CHỈ MỘT QUERY, KHÔNG GIẢI THÍCH):"""

        try:
            response = self.llm.call_llm(prompt, temperature=0.1, max_tokens=300)
            cypher = response.strip()
            # Remove markdown code blocks
            if '```' in cypher:
                parts = cypher.split('```')
                for part in parts:
                    if 'MATCH' in part.upper():
                        cypher = part.replace('cypher', '').strip()
                        break
            # Validate cơ bản
            if 'MATCH' not in cypher.upper() or 'RETURN' not in cypher.upper():
                print("   LLM không sinh Cypher hợp lệ → Fallback")
                return self._fallback_cypher(analysis)
            print(f"   Cypher generated:")
            print(f"   {cypher[:100]}...")
            return cypher
        except Exception as e:
            print(f"   Lỗi sinh Cypher: {e} → Fallback")
            return self._fallback_cypher(analysis)
    
    def _fallback_cypher(self, analysis: Dict) -> str:
        """Fallback về template cũ nếu LLM thất bại"""
        intent = analysis.get('intent')
        
        print(f"   Sử dụng template fallback cho intent: {intent}")
        
        if intent == 'herb_info':
            return """
            MATCH (c:CÂY_THUỐC)
            WHERE ANY(kw IN $keywords WHERE toLower(c.tên_chính) CONTAINS toLower(kw))
            OPTIONAL MATCH (c)-[:CÒN_GỌI_LÀ]->(alias:TÊN_KHÁC)
            RETURN c.tên_chính, c.tên_khoa_học, c.mô_tả, c.công_dụng, 
                   collect(alias.tên) AS tên_khác
            LIMIT 3
            """
        
        elif intent == 'remedy_list':
            return """
            MATCH (c:CÂY_THUỐC)<-[:LÀ_DƯỢC_LIỆU_TỪ]-(nl:NGUYÊN_LIỆU)
                  <-[r:CHỨA_NGUYÊN_LIỆU]-(bt:BÀI_THUỐC)
            WHERE ANY(kw IN $keywords WHERE toLower(c.tên_chính) CONTAINS toLower(kw))
            OPTIONAL MATCH (bt)-[:ĐIỀU_TRỊ]->(b:BỆNH)
            RETURN bt.tên_bài_thuốc, nl.tên_nguyên_liệu, r.liều_lượng,
                   bt.liều_lượng_cách_dùng, collect(b.tên_bệnh) AS bệnh_trị
            LIMIT 10
            """
        
        elif intent == 'disease_remedy':
            return """
            MATCH (bt:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
            WHERE ANY(kw IN $keywords WHERE 
                toLower(b.tên_bệnh) CONTAINS toLower(kw)
            )
            OPTIONAL MATCH (bt)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
            RETURN bt.tên_bài_thuốc, bt.liều_lượng_cách_dùng, b.tên_bệnh,
                   collect(nl.tên_nguyên_liệu) AS nguyên_liệu
            LIMIT 10
            """
        
        elif intent == 'herb_treats_disease':
            return """
            MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
            WHERE ANY(kw IN $keywords WHERE toLower(c.tên_chính) CONTAINS toLower(kw))
            RETURN c.tên_chính, collect(b.tên_bệnh) AS bệnh_điều_trị
            LIMIT 5
            """
        
        else:
            return """
            MATCH (c:CÂY_THUỐC)
            WHERE ANY(kw IN $keywords WHERE toLower(c.tên_chính) CONTAINS toLower(kw))
            RETURN c.tên_chính, c.công_dụng
            LIMIT 5
            """

    # ========== STEP 3: TỔNG HỢP TRẢ LỜI ==========
    def generate_answer(self, question: str, analysis: Dict, data: List[Dict]) -> str:
        if not data or all(not any(row.values()) for row in data):
            return "Không có dữ liệu liên quan trong cơ sở dữ liệu."

        print("STEP 3: Tổng hợp câu trả lời...\n")
        context = json.dumps(data, ensure_ascii=False, indent=2)
        intent = analysis.get('intent')

        # Hướng dẫn chi tiết cho từng intent
        if intent == 'remedy_list':
            instruction = """
- Liệt kê CÁC BÀI THUỐC sử dụng cây thuốc
- Với mỗi bài: tên, thành phần chính, cách dùng, bệnh trị, chú ý
- Dạng danh sách có số thứ tự
"""
        elif intent == 'herb_info':
            instruction = """
- Mô tả CÂY THUỐC: tên khoa học, họ, đặc điểm, bộ phận dùng
- Nêu tính vị, công dụng
- Liệt kê vài bài thuốc liên quan (nếu có)
"""
        elif intent == 'effect_info':
            instruction = """
- Tập trung CÔNG DỤNG, TÁC DỤNG
- Giải thích tính vị, công dụng chỉ định
- Liệt kê công hiệu cụ thể
"""
        else:
            instruction = """
- Trả lời ĐÚNG TRỌNG TÂM
- Nêu rõ: tên bài thuốc/cây, thành phần, công dụng, cách dùng
"""

        # Thêm yêu cầu bắt buộc không bịa
        instruction += """
- Chỉ sử dụng dữ liệu đã cung cấp bên trên để trả lời.
- KHÔNG tự bổ sung, suy diễn hoặc bịa thông tin ngoài dữ liệu.
- Nếu dữ liệu không đủ để trả lời, hãy nói rõ: 'Không đủ thông tin để trả lời câu hỏi này.'
- Kết thúc: 'Nên tham khảo bác sĩ Đông y'
- Tối đa 400 từ
"""

        prompt = f"""Bạn là chuyên gia Y học Đông y Việt Nam. Dựa trên dữ liệu, trả lời CHÍNH XÁC, NGẮN GỌN, DỄ HIỂU.

DỮ LIỆU:
{context}

CÂU HỎI: {question}

HƯỚNG DẪN:
{instruction}

TRẢ LỜI:"""

        return self.llm.call_llm(prompt, temperature=0.2, max_tokens=1200)
    
    def normalize_keywords(self, keywords: List[str]) -> List[str]:
        """Chuẩn hóa keywords: loại bỏ từ thừa, stopwords"""
        
        # Danh sách từ cần loại bỏ
        stopwords = [
            'cây', 'cây thuốc', 'thuốc', 'bài thuốc', 'đơn thuốc',
            'là gì', 'gì', 'như thế nào', 'thế nào',
            'bạn', 'có', 'biết', 'không', 'nào', 'nó',
            'có thể', 'được', 'này', 'đó', 'kia'
        ]
        
        normalized = []
        
        for kw in keywords:
            # Loại bỏ khoảng trắng thừa
            kw = kw.strip().lower()
            
            # Loại bỏ stopwords
            for sw in stopwords:
                kw = kw.replace(sw, '').strip()
            
            # Loại bỏ các ký tự không cần thiết
            kw = kw.rstrip('?').rstrip('.').strip()
            
            # Chỉ giữ keyword không rỗng và dài hơn 1 ký tự
            if kw and len(kw) > 1:
                normalized.append(kw)
        
        # Nếu không còn keyword nào → fallback về keywords gốc
        if not normalized:
            # Lấy từ cuối cùng của câu hỏi (thường là tên cây)
            last_word = keywords[-1].strip().lower()
            for sw in stopwords:
                last_word = last_word.replace(sw, '').strip()
            if last_word:
                normalized = [last_word]
            else:
                normalized = keywords
        
        print(f"   Normalized keywords: {keywords} → {normalized}")
        return normalized
    
    # ========== MAIN FLOW ==========
    def query(self, question: str) -> str:
        """Pipeline RAG chính"""
        print("\n" + "=" * 70)
        print(f"{question}")
        print("=" * 70 + "\n")
        
        # Step 1
        analysis = self.analyze_question(question)
        
        # CHUẨN HÓA KEYWORDS
        original_keywords = analysis.get('keywords', [question])
        normalized_keywords = self.normalize_keywords(original_keywords)
        analysis['keywords'] = normalized_keywords
        
        # Step 2
        cypher = self.generate_cypher(analysis)
        data = self.execute_query(cypher, normalized_keywords)
        
        # In dữ liệu thô từ Neo4j để kiểm tra
        print("Kết quả truy vấn Neo4j (raw data):")
        print(json.dumps(data, ensure_ascii=False, indent=2))
        
        # Step 3
        answer = self.generate_answer(question, analysis, data)
        
        print("=" * 70)
        print("TRẢ LỜI:")
        print("=" * 70)
        print(answer)
        print("=" * 70 + "\n")
        
        return answer
    
    def execute_query(self, cypher: str, keywords: List[str]) -> List[Dict]:
        """Thực thi Cypher query trên Neo4j"""
        
        print(f"\nSTEP 2.5: Thực thi query trên Neo4j...")
        print(f"   Keywords: {keywords}")
        
        try:
            with self.driver.session(database=self.database) as session:
                # KIỂM TRA: Nếu query có $keywords thì truyền vào
                if '$keywords' in cypher:
                    result = session.run(cypher, {"keywords": keywords})
                else:
                    # Nếu LLM tự sinh query không dùng parameter
                    result = session.run(cypher)
                
                data = [dict(record) for record in result]
                
                print(f"   Tìm thấy {len(data)} kết quả")
                
                return data
                
        except Exception as e:
            print(f"   Lỗi Neo4j: {e}")
            
            # FALLBACK: Thử query đơn giản
            print("   Thử fallback query...")
            return self._execute_fallback_query(keywords)
    
    def _execute_fallback_query(self, keywords: List[str]) -> List[Dict]:
        """Query đơn giản nhất nếu lỗi"""
        try:
            with self.driver.session(database=self.database) as session:
                # Chỉ tìm cây thuốc đơn giản
                query = """
                MATCH (c:CÂY_THUỐC)
                WHERE ANY(kw IN $keywords WHERE toLower(c.tên_chính) CONTAINS toLower(kw))
                RETURN c.tên_chính, c.tên_khoa_học, c.mô_tả, c.công_dụng
                LIMIT 5
                """
                result = session.run(query, {"keywords": keywords})
                data = [dict(record) for record in result]
                
                print(f"   Fallback: {len(data)} kết quả")
                return data
                
        except Exception as e:
            print(f"   Fallback cũng lỗi: {e}")
            return []


# ========== MAIN ==========
def main():
    print("\nKHỞI ĐỘNG RAG SYSTEM - KG V5\n")
    
    rag = Neo4jRAG()
    
    print("Gõ 'exit' để thoát, 'help' xem ví dụ\n")
    
    try:
        while True:
            question = input("Câu hỏi: ").strip()
            
            if not question:
                continue
            
            if question.lower() == 'exit':
                print("\nTạm biệt!\n")
                break
            
            if question.lower() == 'help':
                print("""
VÍ DỤ:
  - Cây tre là gì?
  - Bài thuốc từ cây cam thảo
  - Thuốc chữa sốt cao?
  - Lá tre có tác dụng gì?
  - Trị ho bằng gì?
""")
                continue
            
            rag.query(question)
            
    except KeyboardInterrupt:
        print("\n\nTạm biệt!\n")
    finally:
        rag.close()


if __name__ == "__main__":
    main()