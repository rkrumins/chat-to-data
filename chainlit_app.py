#!/usr/bin/env python3
"""
Chainlit integration for the Agentic AI system.
Provides a modern web-based chat interface with all system capabilities.
"""
import os
import asyncio
from typing import Optional, List
import chainlit as cl
from langchain.schema import BaseMessage, HumanMessage, AIMessage

from config import load_config
from agent_manager import AgentManager

# Global agent manager instance
agent_manager: Optional[AgentManager] = None

@cl.on_chat_start
async def start():
    """Initialize the chat session."""
    global agent_manager
    
    try:
        # Check environment variables
        if not os.getenv("GROQ_API_KEY"):
            await cl.Message(
                content="❌ Error: GROQ_API_KEY environment variable is required. Please set it and restart the application.",
                author="System"
            ).send()
            return
        
        # Check for at least one embedding provider
        openai_key = os.getenv("OPENAI_API_KEY")
        gemini_key = os.getenv("GEMINI_API_KEY")
        gemini_project = os.getenv("GEMINI_PROJECT_ID")
        
        if not openai_key and not (gemini_key and gemini_project):
            await cl.Message(
                content="❌ Error: At least one embedding provider is required:\n"
                       "- OPENAI_API_KEY for OpenAI embeddings\n"
                       "- GEMINI_API_KEY and GEMINI_PROJECT_ID for Gemini embeddings",
                author="System"
            ).send()
            return
        
        # Load configuration and initialize agent manager
        config = load_config()
        agent_manager = AgentManager(config)
        
        # Get system status
        status = agent_manager.get_system_status()
        
        # Welcome message with system information
        welcome_msg = f"""🤖 **Welcome to the Agentic AI System!**

**System Status:**
- 🧠 **Agents Available**: {status['total_agents']}
- 🗄️ **Vector Databases**: {status['total_vector_dbs']}
- 🔧 **Embedding Provider**: {status.get('embedding_provider', 'Unknown')}

**Available Agents:**
"""
        for agent_name, agent_info in status['agents'].items():
            welcome_msg += f"- **{agent_name}**: {agent_info['description']}\n"
        
        welcome_msg += """
**How to use:**
- Ask general questions for direct LLM responses
- Ask specific questions to search databases and use tools
- The system automatically chooses the best approach
- Context is preserved across the conversation

**Example queries:**
- "Hello, how are you?" (Generic)
- "What is artificial intelligence?" (Generic)
- "Search for documents about machine learning" (Complex)
- "What databases do you have access to?" (Complex)
"""
        
        await cl.Message(
            content=welcome_msg,
            author="System"
        ).send()
        
        # Set up the chat interface
        cl.user_session.set("agent_manager", agent_manager)
        
    except Exception as e:
        await cl.Message(
            content=f"❌ Error initializing system: {str(e)}",
            author="System"
        ).send()

@cl.on_message
async def main(message: cl.Message):
    """Handle incoming messages."""
    global agent_manager
    
    if not agent_manager:
        await cl.Message(
            content="❌ System not initialized. Please restart the application.",
            author="System"
        ).send()
        return
    
    try:
        user_input = message.content
        
        # Show processing indicator
        await cl.Message(
            content="🤔 Processing your query...",
            author="System"
        ).send()
        
        # Process the query
        selected_agent, response, processing_method = agent_manager.route_query(user_input)
        
        # Determine the author and styling based on processing method
        if processing_method == "direct_llm":
            author = f"🤖 {selected_agent} (Direct LLM)"
            # Use a different color for direct LLM responses
            await cl.Message(
                content=response,
                author=author,
                elements=[cl.Text(name="processing_method", content="Direct LLM Response")]
            ).send()
        else:
            author = f"🤖 {selected_agent} (Tools + Vector DBs)"
            await cl.Message(
                content=response,
                author=author,
                elements=[cl.Text(name="processing_method", content="Tool-Based Response")]
            ).send()
        
        # Show memory status periodically
        if len(agent_manager.chat_history) % 6 == 0:  # Every 3 exchanges
            memory_status = agent_manager.get_memory_status()
            memory_msg = f"🧠 **Memory Status:**\n"
            memory_msg += f"- Global Chat History: {memory_status['global_chat_history']} messages\n"
            for agent_name, agent_memory in memory_status['agents'].items():
                memory_msg += f"- {agent_name}: {agent_memory['memory_summary']}\n"
            
            await cl.Message(
                content=memory_msg,
                author="System"
            ).send()
        
    except Exception as e:
        await cl.Message(
            content=f"❌ Error processing message: {str(e)}",
            author="System"
        ).send()

@cl.on_chat_end
async def end():
    """Handle chat session end."""
    global agent_manager
    
    if agent_manager:
        # Get final memory status
        memory_status = agent_manager.get_memory_status()
        final_msg = f"👋 **Chat session ended!**\n\n"
        final_msg += f"**Final Memory Status:**\n"
        final_msg += f"- Total Messages: {memory_status['global_chat_history']}\n"
        for agent_name, agent_memory in memory_status['agents'].items():
            final_msg += f"- {agent_name}: {agent_memory['memory_summary']}\n"
        
        await cl.Message(
            content=final_msg,
            author="System"
        ).send()
        
        # Clean up
        agent_manager.close()

# Additional Chainlit configuration
cl.set_auth(False)  # Disable authentication for demo purposes

# Customize the chat interface
cl.ChatSettings(
    name="Agentic AI System",
    description="An intelligent AI system with multiple agents, vector databases, and tools",
    show_upload_button=False,
    show_clear_button=True,
    show_restart_button=True,
    show_export_button=True,
    show_share_button=False
)
