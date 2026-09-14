from GraphRAG.config import get_settings
from GraphRAG.schema import KG_SCHEMA


def test_get_settings_reads_env(monkeypatch):
    monkeypatch.setenv("FPT_API_KEY", "test-key")
    monkeypatch.setenv("NEO4J_URI", "neo4j://example:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASS", "secret")
    monkeypatch.setenv("NEO4J_DATABASE", "dongyi")
    monkeypatch.setenv("MAX_CYPHER_RETRIES", "2")

    s = get_settings()
    assert s.llm_api_key == "test-key"
    assert s.neo4j_uri == "neo4j://example:7687"
    assert s.neo4j_database == "dongyi"
    assert s.max_cypher_retries == 2


def test_get_settings_has_no_hardcoded_secrets(monkeypatch):
    monkeypatch.delenv("FPT_API_KEY", raising=False)
    monkeypatch.delenv("NEO4J_PASS", raising=False)
    s = get_settings()
    assert s.llm_api_key == ""
    assert s.neo4j_pass == ""


def test_schema_uses_cai_thien_trieu_chung():
    assert "CẢI_THIỆN_TRIỆU_CHỨNG" in KG_SCHEMA
    assert "TRỊ_TRIỆU_CHỨNG" not in KG_SCHEMA
