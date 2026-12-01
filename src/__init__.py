"""AskAgent source package.

Modules:
    config        - loads config/settings.yaml into typed Settings objects
    logging_config- central logging setup
    schemas       - Pydantic data models shared by all agents
    llm_client    - LLM providers (Gemini / Groq / Ollama) with retry + cache
    document_loader, document_cleaner, chunking, embeddings,
    vector_store, retrieval, citations - the RAG pipeline
    prompts       - every LLM prompt in one place
    router_agent, retrieval_agent, tool_agent, answer_verifier_agent,
    corrective_rag, graph - the four agents, CRAG extension and workflow
    tools         - deterministic fee / processing-date calculators
"""

__version__ = "1.0.0"
