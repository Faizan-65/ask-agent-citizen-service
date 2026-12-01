"""Central configuration loader for the Pakistan Citizen Services Assistant.

All runtime settings live in ``config/settings.yaml``. This module loads the
file once, validates it with Pydantic models, and exposes typed objects.
A few values can be overridden through environment variables (loaded from
your ``.env`` file) so you never have to edit YAML to switch providers:

* ``LLM_PROVIDER``       gemini | groq | ollama | none
* ``GEMINI_API_KEY``     your Google AI Studio key
* ``GROQ_API_KEY``       your Groq key (optional alternative)
* ``LLM_MODEL``          override the model name
* ``EMBEDDING_BACKEND``  minilm | hashing
"""
from __future__ import annotations

import os

# shortcut: faiss and torch each bundle their own OpenMP runtime; loading
# both in one process aborts with "OMP: Error #15" on some setups (notably
# macOS). This must be set before either library is imported anywhere, so it
# lives in config.py, which every entry point imports first.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ProjectSettings(BaseModel):
    name: str = "Pakistan Citizen Services Assistant"
    short_name: str = "AskAgent"
    version: str = "1.0.0"
    track: int = 3
    paper_extension: str = "corrective_rag"


class PathSettings(BaseModel):
    raw_documents_dir: str = "data/raw_documents"
    processed_documents_dir: str = "data/processed_documents"
    metadata_csv: str = "data/metadata.csv"
    test_questions: str = "data/test_questions.json"
    vector_store_dir: str = "vector_store"
    reports_dir: str = "reports"
    results_dir: str = "evaluation/results"
    logs_dir: str = "logs"


class EmbeddingSettings(BaseModel):
    backend: str = "minilm"  # minilm | hashing
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = 384
    batch_size: int = 32
    device: str = "cpu"


class ChunkingSettings(BaseModel):
    target_tokens: int = 300
    overlap_tokens: int = 50
    min_chunk_tokens: int = 40


class RetrievalSettings(BaseModel):
    top_k: int = 5
    score_threshold_warn: float = 0.25


class GeminiSettings(BaseModel):
    model: str = "gemini-2.0-flash"


class GroqSettings(BaseModel):
    model: str = "llama-3.3-70b-versatile"


class OllamaSettings(BaseModel):
    model: str = "llama3.1:8b"
    url: str = "http://localhost:11434"


class LLMSettings(BaseModel):
    provider: str = "gemini"  # gemini | groq | ollama | none
    model: str = "gemini-2.0-flash"
    temperature: float = 0.2
    judge_temperature: float = 0.0
    max_output_tokens: int = 1200
    request_timeout_seconds: int = 60
    max_retries: int = 4
    retry_base_delay_seconds: float = 2.0
    cache_enabled: bool = True
    cache_dir: str = ".llm_cache"
    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    groq: GroqSettings = Field(default_factory=GroqSettings)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)


class AgentSettings(BaseModel):
    max_verify_retries: int = 2
    router_fallback: str = "keyword"


class CorrectiveRagSettings(BaseModel):
    enabled_in_v3: bool = True
    correct_threshold: float = 0.45
    wrong_threshold: float = 0.25
    max_corrective_rounds: int = 1
    use_llm_grader: bool = False


class ToolSettings(BaseModel):
    fee_tables: str = "config/fee_tables.json"
    service_rules: str = "config/service_rules.json"
    working_days: List[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    weekend: List[int] = Field(default_factory=lambda: [5, 6])


class LoggingSettings(BaseModel):
    level: str = "INFO"
    file: str = "logs/app.log"


class Settings(BaseModel):
    project: ProjectSettings = Field(default_factory=ProjectSettings)
    paths: PathSettings = Field(default_factory=PathSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    agents: AgentSettings = Field(default_factory=AgentSettings)
    corrective_rag: CorrectiveRagSettings = Field(default_factory=CorrectiveRagSettings)
    tools: ToolSettings = Field(default_factory=ToolSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Merge nested dictionaries so partial YAML files still work."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


@lru_cache(maxsize=1)
def _load_settings_cached(yaml_path: str) -> Settings:
    path = Path(yaml_path)
    data: Dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    settings = Settings.model_validate(data)

    # Environment overrides. API keys are ONLY ever read from the
    # environment / .env file, never stored in YAML or code.
    load_dotenv(PROJECT_ROOT / ".env")
    provider = os.getenv("LLM_PROVIDER")
    if provider:
        settings.llm.provider = provider.strip().lower()
    model_env = os.getenv("LLM_MODEL")
    if model_env:
        settings.llm.model = model_env.strip()
        if settings.llm.provider == "gemini":
            settings.llm.gemini.model = model_env.strip()
        elif settings.llm.provider == "groq":
            settings.llm.groq.model = model_env.strip()
        elif settings.llm.provider == "ollama":
            settings.llm.ollama.model = model_env.strip()
    backend = os.getenv("EMBEDDING_BACKEND")
    if backend:
        settings.embedding.backend = backend.strip().lower()
    return settings


def get_settings() -> Settings:
    """Return the cached Settings object (loads settings.yaml once)."""
    return _load_settings_cached(str(PROJECT_ROOT / "config" / "settings.yaml"))


def reload_settings() -> Settings:
    """Force a fresh load - mainly used by tests."""
    _load_settings_cached.cache_clear()
    return get_settings()


def resolve_path(path: Union[str, Path]) -> Path:
    """Resolve a possibly-relative project path to an absolute Path."""
    given = Path(path)
    if not given.is_absolute():
        given = PROJECT_ROOT / given
    return given


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create (and return) a directory if it does not exist yet."""
    full = resolve_path(path)
    full.mkdir(parents=True, exist_ok=True)
    return full


def load_dotenv_env() -> None:
    """Explicitly load the .env file (safe to call many times)."""
    load_dotenv(PROJECT_ROOT / ".env")


def get_env_var(name: str, default: str = "") -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    return os.getenv(name, default).strip()


def get_api_key(provider: str) -> str:
    """Return the API key for a provider, or '' if none is configured."""
    provider = (provider or "").lower()
    if provider == "gemini":
        return get_env_var("GEMINI_API_KEY")
    if provider == "groq":
        return get_env_var("GROQ_API_KEY")
    return ""
