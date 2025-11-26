# Hệ thống LightRAG + Neo4j cho Kiến thức Đông y
# ------------------------------------------------
# Dựng và nạp các bài thuốc Đông y vào LightRAG và Neo4j

import os
import asyncio
import traceback
import xml.etree.ElementTree as ET
import json
import csv
from google import genai
from google.genai import types
from dotenv import load_dotenv
from lightrag.utils import EmbeddingFunc
from lightrag import LightRAG
from sentence_transformers import SentenceTransformer
from lightrag.kg.shared_storage import initialize_pipeline_status
from neo4j import GraphDatabase
import nest_asyncio
import logging

# Apply nest_asyncio to solve event loop issues
nest_asyncio.apply()

# Load environment variables
load_dotenv()

# --- Cấu hình ---
print("--- Hệ thống LightRAG + Neo4j cho Kiến thức Đông y ---")

# Gemini API
GEMINI_API_KEY = "AIzaSyA0iZcnwsIGMaivFdYw5fAwwcb6urr16GY"
os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY

# Neo4j Configuration
NEO4J_URI = "neo4j://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "huy1552004"
NEO4J_DATABASE = "lightrag"  # Database chuyên về Đông y

# Working Directory
WORKING_DIR = "./dongyi_knowledge_graph"
if not os.path.exists(WORKING_DIR):
    os.makedirs(WORKING_DIR)
    print(f"Đã tạo thư mục lưu trữ kiến thức: {WORKING_DIR}")

print(f"Đã cấu hình Gemini API và Neo4j (Database: {NEO4J_DATABASE})")

# --- Neo4j Knowledge Graph cho Đông y ---
class DongyiKnowledgeGraph:
    def __init__(self, uri, username, password, database="lightrag"):
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.database = database
        print(f"Kết nối Neo4j database Đông y: {database}")
        
    def close(self):
        self.driver.close()
    
    def create_entity(self, tx, entity_id, entity_type, description, source_id):
        """Tạo entity trong Neo4j - SỬ DỤNG MERGE để tránh trùng lặp"""
        query = """
        MERGE (e:Entity {id: $entity_id})
        ON CREATE SET 
            e.type = $entity_type, 
            e.description = $description, 
            e.source_id = $source_id,
            e.displayName = $entity_id,
            e.created_at = datetime()
        ON MATCH SET
            e.type = $entity_type,
            e.description = $description,
            e.updated_at = datetime()
        RETURN e
        """
        return tx.run(query, entity_id=entity_id, entity_type=entity_type, 
                     description=description, source_id=source_id)
    
    def create_relationship(self, tx, source_id, target_id, weight, description, keywords, source_doc):
        """Tạo relationship trong Neo4j - SỬ DỤNG MERGE để tránh trùng lặp"""
        query = """
        MATCH (source:Entity {id: $source_id})
        MATCH (target:Entity {id: $target_id})
        MERGE (source)-[r:CHUA_TRI]->(target)
        ON CREATE SET
            r.weight = $weight, 
            r.description = $description, 
            r.keywords = $keywords,
            r.source_doc = $source_doc,
            r.created_at = datetime()
        ON MATCH SET
            r.weight = $weight,
            r.description = $description,
            r.keywords = $keywords,
            r.updated_at = datetime()
        RETURN r
        """
        return tx.run(query, source_id=source_id, target_id=target_id, 
                     weight=weight, description=description, 
                     keywords=keywords, source_doc=source_doc)
    
    def import_from_graphml(self, graphml_file):
        """Import GraphML file vào Neo4j - CHẾ ĐỘ BỔ SUNG"""
        try:
            print(f"Đang đọc GraphML file: {graphml_file}")
            tree = ET.parse(graphml_file)
            root = tree.getroot()
            
            # Định nghĩa namespace
            ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}
            
            with self.driver.session(database=self.database) as session:
                # Import nodes (entities)
                nodes = root.findall('.//graphml:node', ns)
                print(f"Tìm thấy {len(nodes)} thành phần y học trong GraphML")
                
                entity_count = 0
                entity_updated = 0
                for node in nodes:
                    node_id = node.get('id')
                    entity_type = "Unknown"
                    description = ""
                    
                    # Đọc data của node
                    for data in node.findall('graphml:data', ns):
                        key = data.get('key')
                        if key == 'd1' or key == 'entity_type':
                            entity_type = data.text or "Unknown"
                        elif key == 'd2' or key == 'description':
                            description = data.text or ""
                    
                    result = session.execute_write(self.create_entity, node_id, entity_type, description, "dongyi_import")
                    entity_count += 1
                
                print(f"✅ Đã xử lý {entity_count} thành phần y học (MERGE - tự động tránh trùng)")
                
                # Import edges (relationships)
                edges = root.findall('.//graphml:edge', ns)
                print(f"Tìm thấy {len(edges)} mối liên hệ chữa trị trong GraphML")
                
                rel_count = 0
                for edge in edges:
                    source_id = edge.get('source')
                    target_id = edge.get('target')
                    weight = 1.0
                    description = ""
                    keywords = ""
                    
                    # Đọc data của edge
                    for data in edge.findall('graphml:data', ns):
                        key = data.get('key')
                        if key == 'd5' or key == 'weight':
                            try:
                                weight = float(data.text or 1.0)
                            except:
                                weight = 1.0
                        elif key == 'd6' or key == 'description':
                            description = data.text or ""
                        elif key == 'd7' or key == 'keywords':
                            keywords = data.text or ""
                    
                    session.execute_write(self.create_relationship, source_id, target_id, 
                                        weight, description, keywords, "dongyi_import")
                    rel_count += 1
                
                print(f"✅ Đã xử lý {rel_count} mối liên hệ chữa trị (MERGE - tự động tránh trùng)")
                
        except Exception as e:
            print(f"Lỗi import GraphML: {e}")
            traceback.print_exc()
            raise e
    
    def get_stats(self):
        """Lấy thống kê database"""
        with self.driver.session(database=self.database) as session:
            entity_count = session.run("MATCH (e:Entity) RETURN count(e) as count").single()["count"]
            rel_count = session.run("MATCH ()-[r:CHUA_TRI]->() RETURN count(r) as count").single()["count"]
            
            print(f"📊 Thống kê Kiến thức Đông y ({self.database}):")
            print(f"   - Thành phần y học: {entity_count}")
            print(f"   - Mối liên hệ chữa trị: {rel_count}")
            return {"entities": entity_count, "relationships": rel_count}

    def clear_database(self):
        """Xóa toàn bộ dữ liệu trong database (entities + relationships)"""
        with self.driver.session(database=self.database) as session:
            # Xóa relationships
            session.run("MATCH ()-[r:CHUA_TRI]->() DELETE r")
            # Xóa entities
            session.run("MATCH (e:Entity) DELETE e")
            print("✅ Đã xóa toàn bộ dữ liệu cũ trong Neo4j")

# --- LightRAG Functions ---
async def gemini_llm_model_func(prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs):
    """Custom LLM function sử dụng Gemini API cho Đông y"""
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        if history_messages is None:
            history_messages = []

        dongyi_system_prompt = """Bạn là chuyên gia về y học cổ truyền Đông y. 
Hãy trả lời chính xác về các bài thuốc, dược liệu, bệnh lý và phương pháp chữa trị theo Đông y.
Luôn trả lời bằng tiếng Việt."""
        
        combined_prompt = dongyi_system_prompt + "\n"
        if system_prompt:
            combined_prompt += system_prompt + "\n"
        for msg in history_messages or []:
            combined_prompt += f"{msg['role']}: {msg['content']}\n"
        combined_prompt += f"user: {prompt}"

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[combined_prompt],
            config=types.GenerateContentConfig(max_output_tokens=1000, temperature=0.1),
        )

        return response.text
    except Exception as e:
        print(f"Lỗi Gemini LLM: {e}")
        raise e

async def sentence_transformer_embedding_func(texts):
    """Custom embedding function sử dụng SentenceTransformer"""
    try:
        model = SentenceTransformer("dangvantuan/vietnamese-embedding")
        embeddings = model.encode(texts, convert_to_numpy=True)
        return embeddings
    except Exception as e:
        print(f"Lỗi Embedding: {e}")
        raise e

async def initialize_rag():
    """Khởi tạo LightRAG instance cho Đông y"""
    print("\n--- Khởi tạo LightRAG cho Kiến thức Đông y ---")
    
    try:
        rag = LightRAG(
            working_dir=WORKING_DIR,
            llm_model_func=gemini_llm_model_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=768,
                max_token_size=8192,
                func=sentence_transformer_embedding_func,
            ),
            chunk_token_size=1200,
            chunk_overlap_token_size=100,
        )
        
        print("Đang khởi tạo storages...")
        await rag.initialize_storages()
        
        print("Đang khởi tạo pipeline status...")
        await initialize_pipeline_status()
        
        print("✅ LightRAG đã sẵn sàng (chế độ BỔ SUNG)")
        return rag
        
    except Exception as e:
        print(f"Lỗi khởi tạo LightRAG: {e}")
        traceback.print_exc()
        return None

async def load_documents_from_csv(file_path):
    documents = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                doc = f"""
Mã bệnh: {row.get('ma_benh', '')}
Tên bệnh: {row.get('ten_benh', '')}
Tên bài thuốc: {row.get('ten_bai_thuoc', '')}
Mô tả bệnh: {row.get('mo_ta_benh', '')}
Triệu chứng: {row.get('trieu_chung', '')}
Liều lượng cách dùng: {row.get('lieu_luong_cach_dung', '')}
Nguyên liệu: {row.get('nguyen_lieu', '')}
Công hiệu: {row.get('cong_hieu', '')}
Chú ý: {row.get('chu_y', '')}
Ghi chú: {row.get('ghi_chu', '')}
Đối tượng phù hợp: {row.get('doi_tuong_phu_hop', '')}
Lưu ý: {row.get('luu_y', '')}
Công dụng khác: {row.get('cong_dung_khac', '')}
                """.strip()
                documents.append(doc)
        return documents
    except Exception as e:
        print(f"Lỗi đọc CSV: {e}")
        return []

async def process_dongyi_documents(rag, dongyi_kg):
    file_path = "d:/Khoaluan/ChatBot/backend-ai/data/dataLightRAG.csv"  # Đường dẫn mặc định
    dongyi_documents = await load_documents_from_csv(file_path)
    if not dongyi_documents:
        print("Không có tài liệu để xử lý!")
        return False
    try:
        for doc in dongyi_documents:
            await rag.ainsert(doc.strip())
            await asyncio.sleep(1)
        await asyncio.sleep(5)
        graphml_file = os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml")
        if os.path.exists(graphml_file):
            dongyi_kg.import_from_graphml(graphml_file)
            dongyi_kg.get_stats()
        else:
            print(f"Không tìm thấy GraphML file: {graphml_file}")
            return False
        return True
    except Exception as e:
        print(f"Lỗi xử lý tài liệu: {e}")
        traceback.print_exc()
        return False

async def main():
    rag = None
    dongyi_kg = None
    try:
        dongyi_kg = DongyiKnowledgeGraph(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE)
        dongyi_kg.clear_database()
        rag = await initialize_rag()
        if not rag:
            return
        success = await process_dongyi_documents(rag, dongyi_kg)
        if not success:
            return
    except Exception as e:
        print(f"Lỗi không mong muốn: {e}")
        traceback.print_exc()
    finally:
        if rag:
            try:
                await rag.close_storages()
            except:
                pass
        if dongyi_kg:
            dongyi_kg.close()

if __name__ == "__main__":
    asyncio.run(main())