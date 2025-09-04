"""
Configuration management for the Agentic AI system.
"""
import os
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

class VectorDBConfig(BaseModel):
    """Configuration for a vector database connection."""
    name: str
    type: str = "chroma"  # chroma, faiss, etc.
    connection_string: Optional[str] = None
    collection_name: str
    embedding_model: str = "text-embedding-3-small"
    embedding_provider: str = "openai"  # openai, gemini, or local
    # OpenAI-specific settings
    openai_api_key: Optional[str] = None
    # Gemini-specific settings
    gemini_api_key: Optional[str] = None
    gemini_project_id: Optional[str] = None
    gemini_location: str = "us-central1"
    # General settings
    host: Optional[str] = None
    port: Optional[int] = None
    username: Optional[str] = None
    password: Optional[str] = None
    api_key: Optional[str] = None

class AgentConfig(BaseModel):
    """Configuration for an agent."""
    name: str
    description: str
    vector_dbs: List[str] = Field(default_factory=list)
    tools: List[str] = Field(default_factory=list)
    system_prompt: str
    model: str = "llama3-8b-8192"
    temperature: float = 0.1
    max_tokens: int = 4096
    enabled: bool = True

class SystemConfig(BaseModel):
    """Main system configuration."""
    groq_api_key: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_project_id: str = Field(default_factory=lambda: os.getenv("GEMINI_PROJECT_ID", ""))
    default_model: str = "llama3-8b-8192"
    default_temperature: float = 0.1
    default_max_tokens: int = 4096
    agents: Dict[str, AgentConfig] = Field(default_factory=dict)
    vector_dbs: Dict[str, VectorDBConfig] = Field(default_factory=dict)
    tools: Dict[str, Any] = Field(default_factory=dict)

# Default configurations
DEFAULT_AGENTS = {
    "general": AgentConfig(
        name="General Assistant",
        description="A general-purpose AI assistant that can access multiple knowledge bases",
        vector_dbs=["general_kb", "documents"],
        system_prompt="You are a helpful AI assistant with access to multiple knowledge bases. Use the available tools and vector databases to provide accurate and helpful responses."
    ),
    "research": AgentConfig(
        name="Research Assistant",
        description="Specialized in research and analysis tasks",
        vector_dbs=["research_papers", "academic_db"],
        system_prompt="You are a research assistant specialized in academic and research tasks. Use the available knowledge bases to provide thorough and accurate research assistance."
    ),
    "technical": AgentConfig(
        name="Technical Support",
        description="Specialized in technical documentation and support",
        vector_dbs=["technical_docs", "api_docs"],
        system_prompt="You are a technical support specialist. Use the available technical documentation to provide accurate and helpful technical assistance."
    )
}

DEFAULT_VECTOR_DBS = {
    "general_kb": VectorDBConfig(
        name="General Knowledge Base",
        type="chroma",
        collection_name="general_knowledge",
        embedding_model="text-embedding-3-small",
        embedding_provider="openai"
    ),
    "documents": VectorDBConfig(
        name="Document Store",
        type="chroma",
        collection_name="documents",
        embedding_model="text-embedding-3-small",
        embedding_provider="openai"
    ),
    "research_papers": VectorDBConfig(
        name="Research Papers",
        type="chroma",
        collection_name="research_papers",
        embedding_model="text-embedding-3-small",
        embedding_provider="openai"
    ),
    "academic_db": VectorDBConfig(
        name="Academic Database",
        type="chroma",
        collection_name="academic",
        embedding_model="text-embedding-3-small",
        embedding_provider="openai"
    ),
    "technical_docs": VectorDBConfig(
        name="Technical Documentation",
        type="chroma",
        collection_name="technical_docs",
        embedding_model="text-embedding-3-small",
        embedding_provider="openai"
    ),
    "api_docs": VectorDBConfig(
        name="API Documentation",
        type="chroma",
        collection_name="api_docs",
        embedding_model="text-embedding-3-small",
        embedding_provider="openai"
    )
}

def load_config() -> SystemConfig:
    """Load system configuration from environment and defaults."""
    config = SystemConfig()
    
    # Load default configurations
    config.agents.update(DEFAULT_AGENTS)
    config.vector_dbs.update(DEFAULT_VECTOR_DBS)
    
    return config
