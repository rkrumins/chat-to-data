#!/usr/bin/env python3
"""
Example usage of the Agentic AI system.
"""
import os
from langchain.schema import Document
from config import load_config, AgentConfig, VectorDBConfig
from agent_manager import AgentManager

def example_basic_usage():
    """Basic usage example."""
    print("🚀 Basic Usage Example")
    print("=" * 40)
    
    # Load configuration
    config = load_config()
    
    # Initialize agent manager
    agent_manager = AgentManager(config)
    
    # Get system status
    status = agent_manager.get_system_status()
    print(f"System initialized with {status['total_agents']} agents")
    print(f"Using {status['embedding_provider']} embeddings")
    
    # List available agents
    agents = agent_manager.list_agents()
    print("\nAvailable agents:")
    for agent in agents:
        print(f"  - {agent['name']} ({agent['id']}): {agent['description']}")
    
    # Process a query with auto-routing
    query = "What is machine learning?"
    print(f"\n🔍 Query: {query}")
    
    agent_name, response, processing_method = agent_manager.route_query(query)
    print(f"🤖 Selected Agent: {agent_name}")
    print(f"📋 Processing Method: {processing_method}")
    print(f"💬 Response: {response}")
    
    return agent_manager

def example_generic_vs_complex_queries():
    """Example showing the difference between generic and complex queries."""
    print("\n\n🔍 Generic vs Complex Queries Example")
    print("=" * 50)
    
    config = load_config()
    agent_manager = AgentManager(config)
    
    # Example 1: Generic question (should use direct LLM)
    generic_query = "Hello, how are you?"
    print(f"👤 Generic Query: {generic_query}")
    
    agent_name, response, processing_method = agent_manager.route_query(generic_query)
    print(f"🤖 Agent: {agent_name}")
    print(f"📋 Method: {processing_method}")
    print(f"💬 Response: {response[:100]}...")
    
    # Example 2: Complex query (should use tools and vector DBs)
    complex_query = "Search for information about artificial intelligence in your databases"
    print(f"\n👤 Complex Query: {complex_query}")
    
    agent_name, response, processing_method = agent_manager.route_query(complex_query)
    print(f"🤖 Agent: {agent_name}")
    print(f"📋 Method: {processing_method}")
    print(f"💬 Response: {response[:100]}...")
    
    # Example 3: Simple factual question (should use direct LLM)
    factual_query = "What is the capital of France?"
    print(f"\n👤 Factual Query: {factual_query}")
    
    agent_name, response, processing_method = agent_manager.route_query(factual_query)
    print(f"🤖 Agent: {agent_name}")
    print(f"📋 Method: {processing_method}")
    print(f"💬 Response: {response[:100]}...")
    
    # Example 4: Database-specific query (should use tools)
    db_query = "What documents do you have about machine learning?"
    print(f"\n👤 Database Query: {db_query}")
    
    agent_name, response, processing_method = agent_manager.route_query(db_query)
    print(f"🤖 Agent: {agent_name}")
    print(f"📋 Method: {processing_method}")
    print(f"💬 Response: {response[:100]}...")
    
    return agent_manager

def example_agent_specific_queries():
    """Example of using specific agents."""
    print("\n\n🎯 Agent-Specific Queries Example")
    print("=" * 40)
    
    config = load_config()
    agent_manager = AgentManager(config)
    
    # Query the research agent specifically
    research_query = "What are the latest developments in quantum computing?"
    print(f"🔍 Research Query: {research_query}")
    
    agent_name, response, processing_method = agent_manager.route_query(research_query, "research")
    print(f"🤖 Agent: {agent_name}")
    print(f"📋 Method: {processing_method}")
    print(f"💬 Response: {response[:100]}...")
    
    # Query the technical agent specifically
    tech_query = "How do I implement a REST API?"
    print(f"\n🔍 Technical Query: {tech_query}")
    
    agent_name, response, processing_method = agent_manager.route_query(tech_query, "technical")
    print(f"🤖 Agent: {agent_name}")
    print(f"📋 Method: {processing_method}")
    print(f"💬 Response: {response[:100]}...")
    
    return agent_manager

def example_vector_database_operations():
    """Example of vector database operations."""
    print("\n\n🗄️ Vector Database Operations Example")
    print("=" * 40)
    
    config = load_config()
    agent_manager = AgentManager(config)
    
    # Add some sample documents
    sample_docs = [
        Document(
            page_content="Machine learning is a subset of artificial intelligence that enables computers to learn without being explicitly programmed.",
            metadata={"topic": "machine_learning", "source": "example", "type": "definition"}
        ),
        Document(
            page_content="Deep learning uses neural networks with multiple layers to model and understand complex patterns in data.",
            metadata={"topic": "deep_learning", "source": "example", "type": "definition"}
        ),
        Document(
            page_content="Natural language processing (NLP) is a field of AI that focuses on the interaction between computers and human language.",
            metadata={"topic": "nlp", "source": "example", "type": "definition"}
        )
    ]
    
    # Add documents to the general knowledge base
    print("📚 Adding sample documents to general_kb...")
    success = agent_manager.add_documents_to_db("general_kb", sample_docs)
    print(f"Documents added: {success}")
    
    # Search across all databases
    search_query = "What is machine learning?"
    print(f"\n🔍 Searching for: {search_query}")
    results = agent_manager.search_across_all_dbs(search_query)
    print(f"📚 Results:\n{results}")
    
    return agent_manager

def example_custom_agent():
    """Example of creating a custom agent."""
    print("\n\n🤖 Custom Agent Example")
    print("=" * 40)
    
    config = load_config()
    agent_manager = AgentManager(config)
    
    # Create a custom finance agent
    finance_agent_config = AgentConfig(
        name="Finance Expert",
        description="Specialized in financial analysis and investment advice",
        vector_dbs=["general_kb", "documents"],
        system_prompt="You are a finance expert with deep knowledge of markets, investments, and financial analysis. Provide accurate and helpful financial advice."
    )
    
    print("🤖 Adding custom finance agent...")
    success = agent_manager.add_agent("finance", finance_agent_config)
    print(f"Finance agent added: {success}")
    
    if success:
        # Test the custom agent with a generic question
        finance_query = "What is compound interest?"
        print(f"\n🔍 Finance Query (Generic): {finance_query}")
        
        agent_name, response, processing_method = agent_manager.route_query(finance_query, "finance")
        print(f"🤖 Agent: {agent_name}")
        print(f"📋 Method: {processing_method}")
        print(f"💬 Response: {response[:100]}...")
        
        # Test with a database-specific query
        finance_db_query = "What financial documents do you have about investments?"
        print(f"\n🔍 Finance Query (Database): {finance_db_query}")
        
        agent_name, response, processing_method = agent_manager.route_query(finance_db_query, "finance")
        print(f"🤖 Agent: {agent_name}")
        print(f"📋 Method: {processing_method}")
        print(f"💬 Response: {response[:100]}...")
    
    return agent_manager

def example_embedding_providers():
    """Example of different embedding provider configurations."""
    print("\n\n🔤 Embedding Provider Examples")
    print("=" * 40)
    
    config = load_config()
    
    # Example 1: OpenAI embeddings
    openai_config = VectorDBConfig(
        name="openai_example",
        type="chroma",
        collection_name="openai_collection",
        embedding_model="text-embedding-3-small",
        embedding_provider="openai",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Example 2: Gemini embeddings
    gemini_config = VectorDBConfig(
        name="gemini_example",
        type="chroma",
        collection_name="gemini_collection",
        embedding_model="text-embedding-004",
        embedding_provider="gemini",
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        gemini_project_id=os.getenv("GEMINI_PROJECT_ID"),
        gemini_location="us-central1"
    )
    
    print("📋 Example configurations:")
    print("\n1. OpenAI Embeddings:")
    print(f"   - Provider: {openai_config.embedding_provider}")
    print(f"   - Model: {openai_config.embedding_model}")
    print(f"   - Collection: {openai_config.collection_name}")
    
    print("\n2. Gemini Embeddings:")
    print(f"   - Provider: {gemini_config.embedding_provider}")
    print(f"   - Model: {gemini_config.embedding_model}")
    print(f"   - Collection: {gemini_config.collection_name}")
    print(f"   - Project ID: {gemini_config.gemini_project_id}")
    print(f"   - Location: {gemini_config.gemini_location}")
    
    print("\n💡 To use these configurations:")
    print("   - Add them to your config.py file")
    print("   - Or create them programmatically")
    print("   - Make sure to set the appropriate API keys")
    
    return config

def example_chat_history():
    """Example of chat history functionality."""
    print("\n\n💬 Chat History Example")
    print("=" * 40)
    
    config = load_config()
    agent_manager = AgentManager(config)
    
    # Simulate a conversation with mixed query types
    queries = [
        "Hello, how are you?",
        "What can you help me with?",
        "Tell me about artificial intelligence",
        "Search for documents about machine learning"
    ]
    
    print("Simulating a conversation with mixed query types...")
    for i, query in enumerate(queries, 1):
        print(f"\n👤 Query {i}: {query}")
        agent_name, response, processing_method = agent_manager.route_query(query)
        print(f"🤖 {agent_name} ({processing_method}): {response[:100]}...")
    
    # Show chat history
    print(f"\n📜 Chat History ({len(agent_manager.get_chat_history())} messages):")
    for i, message in enumerate(agent_manager.get_chat_history()[-6:], 1):
        role = "👤" if hasattr(message, 'type') and message.type == 'human' else "🤖"
        content = message.content[:50] + "..." if len(message.content) > 50 else message.content
        print(f"  {i}. {role} {content}")
    
    return agent_manager

def main():
    """Run all examples."""
    print("🤖 AGENTIC AI SYSTEM - EXAMPLES")
    print("=" * 60)
    
    try:
        # Check environment variables
        if not os.getenv("GROQ_API_KEY"):
            print("❌ Error: GROQ_API_KEY environment variable is required")
            return
        
        # Check for at least one embedding provider
        openai_key = os.getenv("OPENAI_API_KEY")
        gemini_key = os.getenv("GEMINI_API_KEY")
        gemini_project = os.getenv("GEMINI_PROJECT_ID")
        
        if not openai_key and not (gemini_key and gemini_project):
            print("❌ Error: At least one embedding provider is required:")
            print("   - OPENAI_API_KEY for OpenAI embeddings")
            print("   - GEMINI_API_KEY and GEMINI_PROJECT_ID for Gemini embeddings")
            return
        
        # Run examples
        agent_manager = example_basic_usage()
        example_generic_vs_complex_queries()
        example_agent_specific_queries()
        example_vector_database_operations()
        example_custom_agent()
        example_embedding_providers()
        example_chat_history()
        
        print("\n💡 For more advanced examples, run:")
        print("   python examples/mixed_conversation_example.py")
        
        print("\n✅ All examples completed successfully!")
        print("\n💡 Key Insights:")
        print("   - Generic questions are answered directly by the LLM (faster)")
        print("   - Complex queries use tools and vector databases (more comprehensive)")
        print("   - The system automatically chooses the best approach")
        
    except Exception as e:
        print(f"❌ Error running examples: {e}")
    finally:
        if 'agent_manager' in locals():
            agent_manager.close()

if __name__ == "__main__":
    main()
