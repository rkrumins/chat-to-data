#!/usr/bin/env python3
"""
Example configuration for using Gemini embeddings in the Agentic AI system.
"""
from config import VectorDBConfig, AgentConfig, SystemConfig
from agent_manager import AgentManager

def create_gemini_config():
    """Create a configuration using Gemini embeddings."""
    
    # Create vector database configurations with Gemini embeddings
    gemini_vector_dbs = {
        "research_papers": VectorDBConfig(
            name="Research Papers",
            type="chroma",
            collection_name="research_papers",
            embedding_model="text-embedding-004",
            embedding_provider="gemini",
            gemini_location="us-central1"
        ),
        "academic_db": VectorDBConfig(
            name="Academic Database",
            type="chroma",
            collection_name="academic",
            embedding_model="text-embedding-004",
            embedding_provider="gemini",
            gemini_location="us-central1"
        ),
        "technical_docs": VectorDBConfig(
            name="Technical Documentation",
            type="faiss",  # Using FAISS for technical docs
            collection_name="technical_docs",
            embedding_model="text-embedding-004",
            embedding_provider="gemini",
            gemini_location="us-central1"
        )
    }
    
    # Create agent configurations
    gemini_agents = {
        "research": AgentConfig(
            name="Research Assistant",
            description="Specialized in research and analysis tasks using Gemini embeddings",
            vector_dbs=["research_papers", "academic_db"],
            system_prompt="You are a research assistant specialized in academic and research tasks. Use the available knowledge bases to provide thorough and accurate research assistance."
        ),
        "technical": AgentConfig(
            name="Technical Support",
            description="Specialized in technical documentation and support using Gemini embeddings",
            vector_dbs=["technical_docs"],
            system_prompt="You are a technical support specialist. Use the available technical documentation to provide accurate and helpful technical assistance."
        )
    }
    
    # Create system configuration
    gemini_system_config = SystemConfig()
    gemini_system_config.vector_dbs.update(gemini_vector_dbs)
    gemini_system_config.agents.update(gemini_agents)
    
    return gemini_system_config

def create_mixed_config():
    """Create a configuration using both OpenAI and Gemini embeddings."""
    
    # OpenAI-based databases
    openai_vector_dbs = {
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
        )
    }
    
    # Gemini-based databases
    gemini_vector_dbs = {
        "research_papers": VectorDBConfig(
            name="Research Papers",
            type="chroma",
            collection_name="research_papers",
            embedding_model="text-embedding-004",
            embedding_provider="gemini",
            gemini_location="us-central1"
        ),
        "api_docs": VectorDBConfig(
            name="API Documentation",
            type="faiss",
            collection_name="api_docs",
            embedding_model="text-embedding-004",
            embedding_provider="gemini",
            gemini_location="us-central1"
        )
    }
    
    # Create agents that can access both types of databases
    mixed_agents = {
        "general": AgentConfig(
            name="General Assistant",
            description="A general-purpose AI assistant with access to multiple knowledge bases",
            vector_dbs=["general_kb", "documents"],
            system_prompt="You are a helpful AI assistant with access to multiple knowledge bases. Use the available tools and vector databases to provide accurate and helpful responses."
        ),
        "research": AgentConfig(
            name="Research Assistant",
            description="Specialized in research and analysis tasks",
            vector_dbs=["research_papers", "general_kb"],
            system_prompt="You are a research assistant specialized in academic and research tasks. Use the available knowledge bases to provide thorough and accurate research assistance."
        ),
        "technical": AgentConfig(
            name="Technical Support",
            description="Specialized in technical documentation and support",
            vector_dbs=["api_docs", "general_kb"],
            system_prompt="You are a technical support specialist. Use the available technical documentation to provide accurate and helpful technical assistance."
        )
    }
    
    # Create system configuration
    mixed_system_config = SystemConfig()
    mixed_system_config.vector_dbs.update(openai_vector_dbs)
    mixed_system_config.vector_dbs.update(gemini_vector_dbs)
    mixed_system_config.agents.update(mixed_agents)
    
    return mixed_system_config

def demonstrate_gemini_usage():
    """Demonstrate how to use the Gemini configuration."""
    print("🔤 Gemini Embeddings Configuration Example")
    print("=" * 50)
    
    try:
        # Create Gemini-only configuration
        print("\n1. Creating Gemini-only configuration...")
        gemini_config = create_gemini_config()
        
        print(f"   - Vector Databases: {len(gemini_config.vector_dbs)}")
        for name, config in gemini_config.vector_dbs.items():
            print(f"     * {name}: {config.embedding_provider} + {config.embedding_model}")
        
        print(f"   - Agents: {len(gemini_config.agents)}")
        for name, config in gemini_config.agents.items():
            print(f"     * {name}: {config.description}")
        
        # Create mixed configuration
        print("\n2. Creating mixed configuration (OpenAI + Gemini)...")
        mixed_config = create_mixed_config()
        
        print(f"   - Vector Databases: {len(mixed_config.vector_dbs)}")
        openai_dbs = [name for name, config in mixed_config.vector_dbs.items() 
                      if config.embedding_provider == "openai"]
        gemini_dbs = [name for name, config in mixed_config.vector_dbs.items() 
                      if config.embedding_provider == "gemini"]
        
        print(f"     * OpenAI: {openai_dbs}")
        print(f"     * Gemini: {gemini_dbs}")
        
        print(f"   - Agents: {len(mixed_config.agents)}")
        for name, config in mixed_config.agents.items():
            print(f"     * {name}: {config.description}")
        
        print("\n✅ Configuration examples created successfully!")
        print("\n💡 To use these configurations:")
        print("   1. Set your API keys:")
        print("      export GROQ_API_KEY='your-groq-key'")
        print("      export GEMINI_API_KEY='your-gemini-key'")
        print("      export GEMINI_PROJECT_ID='your-project-id'")
        print("      export OPENAI_API_KEY='your-openai-key'")
        print("   2. Initialize the agent manager:")
        print("      agent_manager = AgentManager(your_config)")
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating configurations: {e}")
        return False

def main():
    """Run the Gemini configuration example."""
    print("🤖 AGENTIC AI SYSTEM - GEMINI CONFIGURATION EXAMPLES")
    print("=" * 70)
    
    # Check for required environment variables
    import os
    
    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    gemini_project = os.getenv("GEMINI_PROJECT_ID")
    
    if not groq_key:
        print("❌ GROQ_API_KEY is required")
        print("   export GROQ_API_KEY='your-api-key'")
        return
    
    if not gemini_key or not gemini_project:
        print("⚠️ GEMINI_API_KEY and GEMINI_PROJECT_ID are recommended for this example")
        print("   export GEMINI_API_KEY='your-api-key'")
        print("   export GEMINI_PROJECT_ID='your-project-id'")
        print("\n   Continuing with configuration examples only...")
    
    # Demonstrate configurations
    if demonstrate_gemini_usage():
        print("\n🎉 Gemini configuration examples completed successfully!")
    else:
        print("\n❌ Failed to create Gemini configurations")

if __name__ == "__main__":
    main()
