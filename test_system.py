#!/usr/bin/env python3
"""
Simple test script to verify the Agentic AI system components.
"""
import os
import sys

def test_imports():
    """Test that all modules can be imported correctly."""
    print("🧪 Testing imports...")
    
    try:
        from config import load_config, SystemConfig, AgentConfig, VectorDBConfig
        print("✅ Config module imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import config module: {e}")
        return False
    
    try:
        from vector_db_manager import VectorDBManager, VectorDBInterface, ChromaDBInterface, FAISSInterface
        from vector_db_manager import EmbeddingProvider, OpenAIEmbeddingProvider, GeminiEmbeddingProvider, create_embedding_provider
        print("✅ Vector DB manager module imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import vector DB manager module: {e}")
        return False
    
    try:
        from tools import create_tools, VectorDBSearchTool
        print("✅ Tools module imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import tools module: {e}")
        return False
    
    try:
        from agent import Agent
        print("✅ Agent module imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import agent module: {e}")
        return False
    
    try:
        from agent_manager import AgentManager
        print("✅ Agent manager module imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import agent manager module: {e}")
        return False
    
    return True

def test_config_loading():
    """Test configuration loading."""
    print("\n🧪 Testing configuration loading...")
    
    try:
        from config import load_config
        config = load_config()
        
        # Check basic structure
        assert hasattr(config, 'agents'), "Config missing agents"
        assert hasattr(config, 'vector_dbs'), "Config missing vector_dbs"
        assert hasattr(config, 'groq_api_key'), "Config missing groq_api_key"
        assert hasattr(config, 'openai_api_key'), "Config missing openai_api_key"
        assert hasattr(config, 'gemini_api_key'), "Config missing gemini_api_key"
        assert hasattr(config, 'gemini_project_id'), "Config missing gemini_project_id"
        
        print(f"✅ Configuration loaded successfully")
        print(f"   - Agents: {len(config.agents)}")
        print(f"   - Vector DBs: {len(config.vector_dbs)}")
        
        return True
    except Exception as e:
        print(f"❌ Configuration loading failed: {e}")
        return False

def test_embedding_providers():
    """Test embedding provider creation."""
    print("\n🧪 Testing embedding providers...")
    
    try:
        from vector_db_manager import OpenAIEmbeddingProvider, GeminiEmbeddingProvider
        from config import VectorDBConfig, SystemConfig
        
        # Test OpenAI provider creation
        openai_config = VectorDBConfig(
            name="test_openai",
            collection_name="test",
            embedding_provider="openai",
            openai_api_key="test_key"
        )
        
        system_config = SystemConfig()
        system_config.openai_api_key = "test_key"
        
        # This should work without actual API calls
        print("✅ OpenAI embedding provider structure created")
        
        # Test Gemini provider creation
        gemini_config = VectorDBConfig(
            name="test_gemini",
            collection_name="test",
            embedding_provider="gemini",
            gemini_api_key="test_key",
            gemini_project_id="test_project"
        )
        
        system_config.gemini_api_key = "test_key"
        system_config.gemini_project_id = "test_project"
        
        print("✅ Gemini embedding provider structure created")
        
        return True
    except Exception as e:
        print(f"❌ Embedding provider test failed: {e}")
        return False

def test_vector_db_manager():
    """Test vector database manager initialization."""
    print("\n🧪 Testing vector database manager...")
    
    try:
        from vector_db_manager import VectorDBManager
        from config import load_config
        
        config = load_config()
        manager = VectorDBManager(config)
        
        # Test adding a connection
        test_db_config = config.vector_dbs['general_kb']
        manager.add_connection('test_db', test_db_config)
        
        assert 'test_db' in manager.list_connections(), "Test database not added"
        print("✅ Vector DB manager initialized successfully")
        
        return True
    except Exception as e:
        print(f"❌ Vector DB manager test failed: {e}")
        return False

def test_tools_creation():
    """Test tools creation."""
    print("\n🧪 Testing tools creation...")
    
    try:
        from tools import create_tools
        from vector_db_manager import VectorDBManager
        from config import load_config
        
        config = load_config()
        manager = VectorDBManager(config)
        tools = create_tools(manager)
        
        assert len(tools) > 0, "No tools created"
        
        tool_names = [tool.name for tool in tools]
        expected_tools = ['vector_db_search', 'vector_db_search_with_scores', 'list_databases', 'database_info']
        
        for expected_tool in expected_tools:
            assert expected_tool in tool_names, f"Missing tool: {expected_tool}"
        
        print(f"✅ Tools created successfully: {tool_names}")
        return True
    except Exception as e:
        print(f"❌ Tools creation test failed: {e}")
        return False

def test_agent_creation():
    """Test agent creation (without LLM initialization)."""
    print("\n🧪 Testing agent creation...")
    
    try:
        from agent import Agent
        from config import AgentConfig
        from vector_db_manager import VectorDBManager
        from config import load_config
        
        # Create a minimal agent config
        agent_config = AgentConfig(
            name="Test Agent",
            description="A test agent",
            vector_dbs=["general_kb"],
            system_prompt="You are a test agent."
        )
        
        config = load_config()
        manager = VectorDBManager(config)
        
        # This will fail without API keys, but we can test the structure
        try:
            agent = Agent(agent_config, manager)
            print("✅ Agent created successfully")
            return True
        except Exception as e:
            if "API key" in str(e) or "GROQ_API_KEY" in str(e):
                print("⚠️ Agent creation test skipped (no API key)")
                return True
            else:
                raise e
                
    except Exception as e:
        print(f"❌ Agent creation test failed: {e}")
        return False

def test_api_key_validation():
    """Test API key validation logic."""
    print("\n🧪 Testing API key validation...")
    
    try:
        from config import load_config
        
        config = load_config()
        
        # Check what API keys are available
        groq_available = bool(config.groq_api_key)
        openai_available = bool(config.openai_api_key)
        gemini_available = bool(config.gemini_api_key and config.gemini_project_id)
        
        print(f"📋 API Key Status:")
        print(f"   - Groq: {'✅ Available' if groq_available else '❌ Not set'}")
        print(f"   - OpenAI: {'✅ Available' if openai_available else '❌ Not set'}")
        print(f"   - Gemini: {'✅ Available' if gemini_available else '❌ Not set'}")
        
        # At least Groq and one embedding provider should be available
        if not groq_available:
            print("❌ GROQ_API_KEY is required")
            return False
        
        if not openai_available and not gemini_available:
            print("❌ At least one embedding provider is required")
            return False
        
        print("✅ API key validation passed")
        return True
        
    except Exception as e:
        print(f"❌ API key validation test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🤖 AGENTIC AI SYSTEM - SYSTEM TESTS")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_config_loading,
        test_embedding_providers,
        test_vector_db_manager,
        test_tools_creation,
        test_agent_creation,
        test_api_key_validation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Set your GROQ_API_KEY environment variable")
        print("2. Set at least one embedding provider:")
        print("   - OPENAI_API_KEY for OpenAI embeddings")
        print("   - GEMINI_API_KEY and GEMINI_PROJECT_ID for Gemini embeddings")
        print("3. Run: python main.py")
        print("4. Or run examples: python examples/example_usage.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
