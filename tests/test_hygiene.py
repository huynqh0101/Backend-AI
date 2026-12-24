from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MAIN_FLOW_FILES = [
    "app.py",
    "GraphRAG/config.py",
    "GraphRAG/schema.py",
    "GraphRAG/langgraph_agent.py",
    "GraphRAG/create_KG_combined_v5.py",
    "GraphRAG/query_Llama_v1.py",
    "GraphRAG/query_Llama_v2.py",
    "GraphRAG/query_Llama_v3.py",
]


def test_no_hardcoded_secrets_in_main_flow():
    for rel_path in MAIN_FLOW_FILES:
        content = (ROOT / rel_path).read_text(encoding="utf-8")
        assert "sk-" not in content, f"Hardcoded API key found in {rel_path}"
        assert "huy1552004" not in content, f"Hardcoded Neo4j password found in {rel_path}"


def test_symptom_relationship_unified_in_main_flow():
    for rel_path in MAIN_FLOW_FILES:
        content = (ROOT / rel_path).read_text(encoding="utf-8")
        assert "TRỊ_TRIỆU_CHỨNG" not in content, f"Legacy TRỊ_TRIỆU_CHỨNG found in {rel_path}"


def test_no_windows_paths_in_create_kg_v5():
    content = (ROOT / "GraphRAG/create_KG_combined_v5.py").read_text(encoding="utf-8")
    assert r"..\data" not in content
