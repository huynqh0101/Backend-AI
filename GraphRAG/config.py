"""Cấu hình dùng chung cho backend GraphRAG (đọc từ .env, không hardcode secret)."""

from dataclasses import dataclass
import os
from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase
from openai import OpenAI

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout: float
    neo4j_uri: str
    neo4j_user: str
    neo4j_pass: str
    neo4j_database: str
    max_cypher_retries: int


def _parse_int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def _parse_float(value: str | None, default: float) -> float:
    try:
        return float(value) if value is not None else default
    except ValueError:
        return default


def get_settings() -> Settings:
    return Settings(
        llm_base_url=os.getenv("LLM_BASE_URL", "https://mkp-api.fptcloud.jp"),
        llm_api_key=os.getenv("FPT_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "Llama-3.3-70B-Instruct"),
        llm_timeout=_parse_float(os.getenv("LLM_TIMEOUT"), 20.0),
        neo4j_uri=os.getenv("NEO4J_URI", "neo4j://localhost:7687"),
        neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
        neo4j_pass=os.getenv("NEO4J_PASS", ""),
        neo4j_database=os.getenv("NEO4J_DATABASE", "dongyi"),
        max_cypher_retries=max(0, _parse_int(os.getenv("MAX_CYPHER_RETRIES"), 2)),
    )


def get_llm_client(settings: Settings | None = None) -> OpenAI:
    cfg = settings or get_settings()
    if not cfg.llm_api_key:
        raise ValueError("Thiếu biến môi trường FPT_API_KEY để gọi LLM.")
    return OpenAI(
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        timeout=cfg.llm_timeout,
    )


def get_neo4j_driver(settings: Settings | None = None) -> Driver:
    cfg = settings or get_settings()
    if not cfg.neo4j_pass:
        raise ValueError("Thiếu biến môi trường NEO4J_PASS để kết nối Neo4j.")
    return GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_pass))
