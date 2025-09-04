#!/usr/bin/env python3
"""
Main application for the Agentic AI system.
"""
import os
import sys
from typing import List, Optional
from config import load_config, AgentConfig
from agent_manager import AgentManager
from langchain.schema import Document

def print_banner():
    """Print the application banner."""
    print("=" * 60)
    print("🤖 AGENTIC AI SYSTEM")
    print("Powered by Langchain + Groq + Vector Databases")
    print("=" * 60)

def print_help():
    """Print help information."""
    print("\nAvailable commands:")
    print("  help                    - Show this help message")
    print("  status                  - Show system status")
    print("  agents                  - List all agents")
    print("  chat [agent]            - Start chat with optional agent specification")
    print("  search <query>          - Search across all vector databases")
    print("  add-doc <db> <content>  - Add document to vector database")
    print("  add-agent <name>        - Add a new agent")
    print("  remove-agent <name>     - Remove an agent")
    print("  clear                   - Clear chat history")
    print("  clear-all               - Clear all memory (chat + agent memories)")
    print("  memory                  - Show memory status")
    print("  quit/exit               - Exit the application")
    print("\nExamples:")
    print("  chat                    - Start chat with auto-routing")
    print("  chat research           - Start chat with research agent")
    print("  search 'machine learning'")
    print("  add-doc general_kb 'This is a sample document'")
    print("\n💡 Generic questions (like 'Hello' or 'What is AI?') are answered directly by the LLM.")
    print("   Complex queries automatically use tools and vector databases.")

def check_api_keys():
    """Check for required API keys and provide guidance."""
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    gemini_project = os.getenv("GEMINI_PROJECT_ID")
    
    print("🔑 Checking API keys...")
    
    if not groq_key:
        print("❌ GROQ_API_KEY is required for LLM access")
        print("   Get your API key from: https://console.groq.com/")
        print("   Set it with: export GROQ_API_KEY='your-api-key'")
        return False
    
    # Check for at least one embedding provider
    if not openai_key and not (gemini_key and gemini_project):
        print("❌ At least one embedding provider is required:")
        print("   Option 1: OpenAI embeddings")
        print("     export OPENAI_API_KEY='your-openai-api-key'")
        print("   Option 2: Gemini embeddings")
        print("     export GEMINI_API_KEY='your-gemini-api-key'")
        print("     export GEMINI_PROJECT_ID='your-gcp-project-id'")
        return False
    
    if openai_key:
        print("✅ OPENAI_API_KEY is set (OpenAI embeddings available)")
    
    if gemini_key and gemini_project:
        print("✅ GEMINI_API_KEY and GEMINI_PROJECT_ID are set (Gemini embeddings available)")
    
    print("✅ GROQ_API_KEY is set (LLM access available)")
    return True

def chat_loop(agent_manager: AgentManager, agent_name: Optional[str] = None):
    """Main chat loop."""
    print(f"\n💬 Starting chat session{' with ' + agent_name if agent_name else ''}")
    print("Type 'quit' to exit chat, 'help' for commands")
    print("\n💡 Generic questions are answered directly by the LLM.")
    print("   Complex queries automatically use tools and vector databases.")
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Ending chat session")
                break
            elif user_input.lower() == 'help':
                print_help()
                continue
            elif user_input.lower() == 'clear':
                agent_manager.clear_chat_history()
                print("🗑️ Chat history cleared")
                continue
            elif user_input.lower() == 'memory':
                memory_status = agent_manager.get_memory_status()
                print(f"🧠 Memory Status:")
                print(f"  Global Chat History: {memory_status['global_chat_history']} messages")
                for agent_name, agent_memory in memory_status['agents'].items():
                    print(f"  {agent_name}: {agent_memory['memory_summary']}")
                continue
            elif user_input.lower() == 'status':
                status = agent_manager.get_system_status()
                print(f"📊 System Status:")
                print(f"  Agents: {status['total_agents']}")
                print(f"  Vector DBs: {status['total_vector_dbs']}")
                print(f"  Chat History: {status['chat_history_length']} messages")
                print(f"  Embedding Provider: {status['embedding_provider']}")
                continue
            elif user_input.lower() == 'agents':
                agents = agent_manager.list_agents()
                print("🤖 Available Agents:")
                for agent in agents:
                    print(f"  - {agent['name']} ({agent['id']}): {agent['description']}")
                continue
            
            if not user_input:
                continue
            
            # Process the query
            print("🤔 Processing...")
            selected_agent, response, processing_method = agent_manager.route_query(user_input, agent_name)
            
            # Show processing method indicator
            if processing_method == "direct_llm":
                print(f"\n🤖 {selected_agent} (Direct LLM): {response}")
            else:
                print(f"\n🤖 {selected_agent} (Tools + Vector DBs): {response}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Chat session interrupted")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    """Main application entry point."""
    print_banner()
    
    # Check for required API keys
    if not check_api_keys():
        print("\n❌ Please set the required API keys and try again.")
        sys.exit(1)
    
    try:
        # Load configuration
        print("\n⚙️ Loading configuration...")
        config = load_config()
        
        # Initialize agent manager
        print("🚀 Initializing agent manager...")
        agent_manager = AgentManager(config)
        
        print("✅ System initialized successfully!")
        print(f"📊 Loaded {len(agent_manager.agents)} agents and {len(config.vector_dbs)} vector databases")
        
        # Show embedding provider info
        status = agent_manager.get_system_status()
        print(f"🔤 Using {status['embedding_provider']} embeddings")
        
        # Main command loop
        while True:
            try:
                command = input("\n🔧 Command (type 'help' for options): ").strip().lower()
                
                if command in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                elif command == 'help':
                    print_help()
                elif command == 'status':
                    status = agent_manager.get_system_status()
                    print(f"📊 System Status:")
                    print(f"  Agents: {status['total_agents']}")
                    print(f"  Vector DBs: {status['total_vector_dbs']}")
                    print(f"  Chat History: {status['chat_history_length']} messages")
                    print(f"  Embedding Provider: {status['embedding_provider']}")
                elif command == 'agents':
                    agents = agent_manager.list_agents()
                    print("🤖 Available Agents:")
                    for agent in agents:
                        print(f"  - {agent['name']} ({agent['id']}): {agent['description']}")
                elif command == 'chat':
                    chat_loop(agent_manager)
                elif command.startswith('chat '):
                    agent_name = command.split(' ', 1)[1]
                    if agent_name in agent_manager.agents:
                        chat_loop(agent_manager, agent_name)
                    else:
                        print(f"❌ Agent '{agent_name}' not found")
                elif command.startswith('search '):
                    query = command.split(' ', 1)[1]
                    print(f"🔍 Searching for: {query}")
                    result = agent_manager.search_across_all_dbs(query)
                    print(f"📚 Results:\n{result}")
                elif command.startswith('add-doc '):
                    parts = command.split(' ', 2)
                    if len(parts) >= 3:
                        db_name = parts[1]
                        content = parts[2]
                        doc = Document(page_content=content, metadata={"source": "manual_input"})
                        if agent_manager.add_documents_to_db(db_name, [doc]):
                            print(f"✅ Document added to {db_name}")
                        else:
                            print(f"❌ Failed to add document to {db_name}")
                    else:
                        print("❌ Usage: add-doc <db_name> <content>")
                elif command.startswith('add-agent '):
                    agent_name = command.split(' ', 1)[1]
                    print(f"🤖 Adding agent: {agent_name}")
                    # Create a basic agent config
                    new_agent = AgentConfig(
                        name=agent_name.title(),
                        description=f"A custom {agent_name} agent",
                        vector_dbs=["general_kb"],
                        system_prompt=f"You are a {agent_name} specialist. Help users with {agent_name}-related questions."
                    )
                    if agent_manager.add_agent(agent_name, new_agent):
                        print(f"✅ Agent '{agent_name}' added successfully")
                    else:
                        print(f"❌ Failed to add agent '{agent_name}'")
                elif command.startswith('remove-agent '):
                    agent_name = command.split(' ', 1)[1]
                    if agent_manager.remove_agent(agent_name):
                        print(f"✅ Agent '{agent_name}' removed successfully")
                    else:
                        print(f"❌ Agent '{agent_name}' not found")
                elif command == 'clear':
                    agent_manager.clear_chat_history()
                    print("🗑️ Chat history cleared")
                elif command == 'clear-all':
                    agent_manager.clear_all_memory()
                elif command == 'memory':
                    memory_status = agent_manager.get_memory_status()
                    print(f"🧠 Memory Status:")
                    print(f"  Global Chat History: {memory_status['global_chat_history']} messages")
                    for agent_name, agent_memory in memory_status['agents'].items():
                        print(f"  {agent_name}: {agent_memory['memory_summary']}")
                else:
                    print("❌ Unknown command. Type 'help' for available commands.")
                    
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        sys.exit(1)
    finally:
        if 'agent_manager' in locals():
            agent_manager.close()

if __name__ == "__main__":
    main()
