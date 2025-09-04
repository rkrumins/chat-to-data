#!/usr/bin/env python3
"""
Example demonstrating mixed conversation handling with both generic and complex queries.
"""
import os
from langchain.schema import Document
from config import load_config, AgentConfig
from agent_manager import AgentManager

def example_mixed_conversation():
    """Example of a mixed conversation with both generic and complex queries."""
    print("💬 Mixed Conversation Example")
    print("=" * 50)
    
    config = load_config()
    agent_manager = AgentManager(config)
    
    # Add some sample documents first
    sample_docs = [
        Document(
            page_content="Machine learning is a subset of artificial intelligence that enables computers to learn without being explicitly programmed. It uses algorithms to build mathematical models based on training data.",
            metadata={"topic": "machine_learning", "source": "example", "type": "definition"}
        ),
        Document(
            page_content="Deep learning is a subset of machine learning that uses neural networks with multiple layers to model and understand complex patterns in data. It's particularly effective for image recognition and natural language processing.",
            metadata={"topic": "deep_learning", "source": "example", "type": "definition"}
        ),
        Document(
            page_content="Natural language processing (NLP) is a field of AI that focuses on the interaction between computers and human language. It combines computational linguistics with machine learning to help computers understand, interpret, and generate human language.",
            metadata={"topic": "nlp", "source": "example", "type": "definition"}
        )
    ]
    
    print("📚 Adding sample documents to general_kb...")
    agent_manager.add_documents_to_db("general_kb", sample_docs)
    
    # Simulate a mixed conversation
    conversation_flow = [
        # Generic greeting
        ("Hello! How are you today?", "generic"),
        
        # Generic question about AI
        ("What is artificial intelligence?", "generic"),
        
        # Complex query about documents
        ("What documents do you have about machine learning?", "complex"),
        
        # Follow-up generic question
        ("Can you tell me more about that?", "generic"),
        
        # Another complex query
        ("Search for information about deep learning in your databases", "complex"),
        
        # Generic question that builds on context
        ("How does that relate to neural networks?", "generic"),
        
        # Complex analysis request
        ("Compare machine learning and deep learning based on your documents", "complex"),
        
        # Generic follow-up
        ("What are the main differences?", "generic"),
        
        # Simple factual question
        ("What is 2 + 2?", "generic"),
        
        # Complex search
        ("Find documents about natural language processing", "complex")
    ]
    
    print("\n🎭 Starting mixed conversation simulation...")
    print("=" * 60)
    
    for i, (query, expected_type) in enumerate(conversation_flow, 1):
        print(f"\n👤 Query {i} ({expected_type}): {query}")
        
        # Process the query
        agent_name, response, processing_method = agent_manager.route_query(query)
        
        # Show the processing method and response
        if processing_method == "direct_llm":
            print(f"🤖 {agent_name} (Direct LLM): {response[:150]}...")
        else:
            print(f"🤖 {agent_name} (Tools + Vector DBs): {response[:150]}...")
        
        # Show memory status every few queries
        if i % 3 == 0:
            memory_status = agent_manager.get_memory_status()
            print(f"🧠 Memory: Global={memory_status['global_chat_history']} messages")
    
    print("\n" + "=" * 60)
    print("✅ Mixed conversation completed!")
    
    # Show final memory status
    print("\n📊 Final Memory Status:")
    memory_status = agent_manager.get_memory_status()
    print(f"  Global Chat History: {memory_status['global_chat_history']} messages")
    for agent_name, agent_memory in memory_status['agents'].items():
        print(f"  {agent_name}: {agent_memory['memory_summary']}")
    
    return agent_manager

def example_context_preservation():
    """Example showing how context is preserved across different query types."""
    print("\n\n🔄 Context Preservation Example")
    print("=" * 50)
    
    config = load_config()
    agent_manager = AgentManager(config)
    
    # Add some sample documents
    sample_docs = [
        Document(
            page_content="Python is a high-level programming language known for its simplicity and readability. It's widely used in data science, web development, and artificial intelligence.",
            metadata={"topic": "python", "source": "example", "type": "definition"}
        ),
        Document(
            page_content="Django is a high-level Python web framework that encourages rapid development and clean, pragmatic design. It follows the model-view-template (MVT) architectural pattern.",
            metadata={"topic": "django", "source": "example", "type": "definition"}
        )
    ]
    
    agent_manager.add_documents_to_db("general_kb", sample_docs)
    
    # Context-preserving conversation
    context_queries = [
        "What is Python?",  # Generic question
        "What documents do you have about Python?",  # Complex query
        "Tell me more about it",  # Generic follow-up (should reference Python)
        "Search for information about web frameworks",  # Complex query
        "How does Django relate to what we discussed?",  # Generic question with context
        "What are the main features of Django?",  # Generic question
        "Find more details about Django in your databases"  # Complex query
    ]
    
    print("🔄 Testing context preservation across query types...")
    
    for i, query in enumerate(context_queries, 1):
        print(f"\n👤 Query {i}: {query}")
        
        agent_name, response, processing_method = agent_manager.route_query(query)
        
        if processing_method == "direct_llm":
            print(f"🤖 {agent_name} (Direct LLM): {response[:200]}...")
        else:
            print(f"🤖 {agent_name} (Tools + Vector DBs): {response[:200]}...")
    
    print("\n✅ Context preservation test completed!")
    
    return agent_manager

def example_memory_management():
    """Example demonstrating memory management features."""
    print("\n\n🧠 Memory Management Example")
    print("=" * 50)
    
    config = load_config()
    agent_manager = AgentManager(config)
    
    # Add some sample documents
    sample_docs = [
        Document(
            page_content="Memory management is the process of controlling and coordinating computer memory, assigning portions called blocks to various running programs to optimize overall system performance.",
            metadata={"topic": "memory_management", "source": "example", "type": "definition"}
        )
    ]
    
    agent_manager.add_documents_to_db("general_kb", sample_docs)
    
    # Test memory management
    test_queries = [
        "Hello, I'm testing memory management",
        "What is memory management?",
        "Search for documents about memory management",
        "Can you explain more about it?"
    ]
    
    print("🧠 Testing memory management...")
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n👤 Query {i}: {query}")
        
        agent_name, response, processing_method = agent_manager.route_query(query)
        print(f"🤖 {agent_name} ({processing_method}): {response[:100]}...")
        
        # Show memory status
        memory_status = agent_manager.get_memory_status()
        print(f"🧠 Memory: Global={memory_status['global_chat_history']} messages")
    
    print("\n🗑️ Clearing all memory...")
    agent_manager.clear_all_memory()
    
    # Show memory status after clearing
    memory_status = agent_manager.get_memory_status()
    print(f"🧠 Memory after clearing: Global={memory_status['global_chat_history']} messages")
    
    return agent_manager

def main():
    """Run all mixed conversation examples."""
    print("🤖 AGENTIC AI SYSTEM - MIXED CONVERSATION EXAMPLES")
    print("=" * 70)
    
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
        example_mixed_conversation()
        example_context_preservation()
        example_memory_management()
        
        print("\n✅ All mixed conversation examples completed successfully!")
        print("\n💡 Key Insights:")
        print("   - Generic questions are answered directly by the LLM (faster)")
        print("   - Complex queries use tools and vector databases (comprehensive)")
        print("   - Context is preserved across both types of interactions")
        print("   - Memory management allows for seamless conversation flow")
        print("   - The system automatically chooses the best approach for each query")
        
    except Exception as e:
        print(f"❌ Error running examples: {e}")
    finally:
        if 'agent_manager' in locals():
            agent_manager.close()

if __name__ == "__main__":
    main()
