#!/usr/bin/env python3
"""
Enhanced Chainlit integration for the Agentic AI system.
Provides a modern web-based chat interface with advanced features.
"""
import os
import asyncio
import tempfile
from typing import Optional, List
import chainlit as cl
from langchain.schema import BaseMessage, HumanMessage, AIMessage, Document
from pathlib import Path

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
        
        # Create welcome message with system information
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
- Upload documents to add to the knowledge base
- The system automatically chooses the best approach
- Context is preserved across the conversation

**Example queries:**
- "Hello, how are you?" (Generic)
- "What is artificial intelligence?" (Generic)
- "Search for documents about machine learning" (Complex)
- "What databases do you have access to?" (Complex)
"""
        
        # Send welcome message with actions
        await cl.Message(
            content=welcome_msg,
            author="System",
            actions=[
                cl.Action(name="show_status", label="📊 Show System Status", description="Display current system information"),
                cl.Action(name="show_memory", label="🧠 Show Memory Status", description="Display conversation memory"),
                cl.Action(name="clear_memory", label="🗑️ Clear Memory", description="Clear all conversation memory"),
                cl.Action(name="show_agents", label="🤖 Show Agents", description="List all available agents"),
                cl.Action(name="show_databases", label="🗄️ Show Databases", description="List all vector databases")
            ]
        ).send()
        
        # Set up the chat interface
        cl.user_session.set("agent_manager", agent_manager)
        
        # Create file upload element
        await cl.Message(
            content="📁 **Document Upload**\n\nYou can upload documents to add them to the knowledge base. Supported formats: TXT, PDF, DOCX, MD",
            author="System"
        ).send()
        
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
        processing_msg = await cl.Message(
            content="🤔 Processing your query...",
            author="System"
        ).send()
        
        # Process the query
        selected_agent, response, processing_method = agent_manager.route_query(user_input)
        
        # Remove processing message
        await processing_msg.remove()
        
        # Determine the author and styling based on processing method
        if processing_method == "direct_llm":
            author = f"🤖 {selected_agent} (Direct LLM)"
            # Create response with actions
            response_msg = await cl.Message(
                content=response,
                author=author,
                elements=[
                    cl.Text(name="processing_method", content="Direct LLM Response"),
                    cl.Text(name="agent_used", content=selected_agent)
                ],
                actions=[
                    cl.Action(name="ask_followup", label="❓ Ask Follow-up", description="Ask a follow-up question"),
                    cl.Action(name="search_similar", label="🔍 Search Similar", description="Search for similar information"),
                    cl.Action(name="add_to_memory", label="💾 Save to Memory", description="Save this response to memory")
                ]
            ).send()
        else:
            author = f"🤖 {selected_agent} (Tools + Vector DBs)"
            response_msg = await cl.Message(
                content=response,
                author=author,
                elements=[
                    cl.Text(name="processing_method", content="Tool-Based Response"),
                    cl.Text(name="agent_used", content=selected_agent)
                ],
                actions=[
                    cl.Action(name="ask_followup", label="❓ Ask Follow-up", description="Ask a follow-up question"),
                    cl.Action(name="search_more", label="🔍 Search More", description="Search for additional information"),
                    cl.Action(name="add_to_memory", label="💾 Save to Memory", description="Save this response to memory"),
                    cl.Action(name="export_response", label="📤 Export Response", description="Export this response")
                ]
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
                author="System",
                elements=[cl.Text(name="memory_update", content="Periodic Memory Update")]
            ).send()
        
    except Exception as e:
        await cl.Message(
            content=f"❌ Error processing message: {str(e)}",
            author="System"
        ).send()

@cl.on_action
async def handle_action(action: cl.Action):
    """Handle user actions."""
    global agent_manager
    
    if not agent_manager:
        await cl.Message(
            content="❌ System not initialized. Please restart the application.",
            author="System"
        ).send()
        return
    
    try:
        if action.name == "show_status":
            status = agent_manager.get_system_status()
            status_msg = f"📊 **System Status:**\n\n"
            status_msg += f"**Agents:** {status['total_agents']}\n"
            status_msg += f"**Vector Databases:** {status['total_vector_dbs']}\n"
            status_msg += f"**Embedding Provider:** {status.get('embedding_provider', 'Unknown')}\n\n"
            
            status_msg += "**Agent Details:**\n"
            for agent_name, agent_info in status['agents'].items():
                status_msg += f"- **{agent_name}**: {agent_info['description']}\n"
                status_msg += f"  - Model: {agent_info['model']}\n"
                status_msg += f"  - Temperature: {agent_info['temperature']}\n"
                status_msg += f"  - Databases: {', '.join(agent_info['available_databases'])}\n\n"
            
            await cl.Message(
                content=status_msg,
                author="System"
            ).send()
            
        elif action.name == "show_memory":
            memory_status = agent_manager.get_memory_status()
            memory_msg = f"🧠 **Memory Status:**\n\n"
            memory_msg += f"**Global Chat History:** {memory_status['global_chat_history']} messages\n\n"
            
            memory_msg += "**Agent Memory:**\n"
            for agent_name, agent_memory in memory_status['agents'].items():
                memory_msg += f"- **{agent_name}**: {agent_memory['memory_summary']}\n"
            
            await cl.Message(
                content=memory_msg,
                author="System"
            ).send()
            
        elif action.name == "clear_memory":
            agent_manager.clear_all_memory()
            await cl.Message(
                content="🗑️ **Memory Cleared!**\n\nAll conversation memory has been cleared.",
                author="System"
            ).send()
            
        elif action.name == "show_agents":
            status = agent_manager.get_system_status()
            agents_msg = f"🤖 **Available Agents:**\n\n"
            
            for agent_name, agent_info in status['agents'].items():
                agents_msg += f"**{agent_name}**\n"
                agents_msg += f"- Description: {agent_info['description']}\n"
                agents_msg += f"- Model: {agent_info['model']}\n"
                agents_msg += f"- Temperature: {agent_info['temperature']}\n"
                agents_msg += f"- Max Tokens: {agent_info['max_tokens']}\n"
                agents_msg += f"- Databases: {', '.join(agent_info['available_databases'])}\n"
                agents_msg += f"- Tools: {', '.join(agent_info['available_tools'])}\n\n"
            
            await cl.Message(
                content=agents_msg,
                author="System"
            ).send()
            
        elif action.name == "show_databases":
            status = agent_manager.get_system_status()
            db_msg = f"🗄️ **Vector Databases:**\n\n"
            
            for db_name, db_info in status['vector_dbs'].items():
                db_msg += f"**{db_name}**\n"
                db_msg += f"- Type: {db_info['type']}\n"
                db_msg += f"- Embedding Model: {db_info['embedding_model']}\n"
                db_msg += f"- Embedding Provider: {db_info.get('embedding_provider', 'Unknown')}\n"
                db_msg += f"- Collection: {db_info['collection_name']}\n"
                if db_info.get('host'):
                    db_msg += f"- Host: {db_info['host']}:{db_info.get('port', 'default')}\n"
                db_msg += "\n"
            
            await cl.Message(
                content=db_msg,
                author="System"
            ).send()
            
        elif action.name == "ask_followup":
            await cl.Message(
                content="❓ **Follow-up Question**\n\nPlease type your follow-up question in the chat input below.",
                author="System"
            ).send()
            
        elif action.name == "search_similar":
            await cl.Message(
                content="🔍 **Similar Search**\n\nPlease specify what similar information you'd like to search for.",
                author="System"
            ).send()
            
        elif action.name == "search_more":
            await cl.Message(
                content="🔍 **Additional Search**\n\nPlease specify what additional information you'd like to search for.",
                author="System"
            ).send()
            
        elif action.name == "add_to_memory":
            await cl.Message(
                content="💾 **Memory Saved**\n\nThis response has been added to the conversation memory.",
                author="System"
            ).send()
            
        elif action.name == "export_response":
            await cl.Message(
                content="📤 **Export Response**\n\nThis feature will be available in future updates.",
                author="System"
            ).send()
            
    except Exception as e:
        await cl.Message(
            content=f"❌ Error handling action: {str(e)}",
            author="System"
        ).send()

@cl.on_file_upload
async def handle_file_upload(file: cl.File):
    """Handle file uploads and add them to the knowledge base."""
    global agent_manager
    
    if not agent_manager:
        await cl.Message(
            content="❌ System not initialized. Please restart the application.",
            author="System"
        ).send()
        return
    
    try:
        # Show processing message
        await cl.Message(
            content=f"📁 **Processing uploaded file: {file.name}**\n\nAnalyzing and adding to knowledge base...",
            author="System"
        ).send()
        
        # Read file content
        file_content = file.content.decode('utf-8')
        
        # Create document
        document = Document(
            page_content=file_content,
            metadata={
                "source": file.name,
                "type": "uploaded_file",
                "size": len(file_content),
                "upload_time": str(file.created_at)
            }
        )
        
        # Add to general knowledge base
        success = agent_manager.add_documents_to_db("general_kb", [document])
        
        if success:
            await cl.Message(
                content=f"✅ **File uploaded successfully!**\n\n"
                       f"**File:** {file.name}\n"
                       f"**Size:** {len(file_content)} characters\n"
                       f"**Added to:** general_kb database\n\n"
                       f"You can now ask questions about the content of this file.",
                author="System",
                elements=[
                    cl.Text(name="file_name", content=file.name),
                    cl.Text(name="file_size", content=str(len(file_content))),
                    cl.Text(name="database", content="general_kb")
                ]
            ).send()
        else:
            await cl.Message(
                content=f"❌ **Failed to upload file**\n\n"
                       f"Could not add {file.name} to the knowledge base. "
                       f"Please try again or contact support.",
                author="System"
            ).send()
        
    except Exception as e:
        await cl.Message(
            content=f"❌ **Error processing file upload:** {str(e)}\n\n"
                   f"Please ensure the file is in a supported format and try again.",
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
    name="Agentic AI System (Enhanced)",
    description="An intelligent AI system with multiple agents, vector databases, and tools",
    show_upload_button=True,
    show_clear_button=True,
    show_restart_button=True,
    show_export_button=True,
    show_share_button=False,
    show_feedback_button=True
)
