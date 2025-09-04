# 🤖 Agentic AI System

A powerful, extensible agentic AI system built with Langchain, Groq, and vector databases. This system supports multiple intelligent agents that can access multiple vector databases and use various tools to provide intelligent responses.

## ✨ Features

- **Multiple AI Agents**: Configurable agents with different specializations (General, Research, Technical, etc.)
- **Vector Database Support**: Multiple vector database backends (ChromaDB, FAISS) with unified interface
- **Multiple Embedding Providers**: Support for OpenAI and Gemini (Google Cloud) embeddings
- **Intelligent Query Routing**: Automatic agent selection based on query content
- **Smart Processing Selection**: Automatic choice between direct LLM responses and tool-based processing
- **Tool Integration**: Built-in tools for vector database operations and more
- **Extensible Architecture**: Easy to add new agents, tools, and vector databases
- **Chat History**: Persistent conversation context across sessions
- **Groq Integration**: Fast LLM inference using Groq's API

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   User Query   │───▶│  Agent Manager  │───▶│   Agent Router  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                       │
                                ▼                       ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │ Vector DB Mgr   │    │   Agent Pool    │
                       └─────────────────┘    └─────────────────┘
                                │                       │
                                ▼                       ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │  ChromaDB      │    │  General Agent  │
                       │  FAISS         │    │ Research Agent  │
                       │  (Extensible)  │    │Technical Agent  │
                       └─────────────────┘    │  (Extensible)  │
                                              └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │ Embedding Mgr   │
                       │ OpenAI/Gemini   │
                       └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │ Processing      │
                       │ Direct LLM      │
                       │ or Tools        │
                       └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Groq API key
- At least one embedding provider:
  - OpenAI API key, OR
  - Gemini API key + Google Cloud Project ID

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd chat-to-data
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set environment variables:
```bash
# Required for LLM access
export GROQ_API_KEY="your_groq_api_key"

# Choose one or both embedding providers:
export OPENAI_API_KEY="your_openai_api_key"
# OR
export GEMINI_API_KEY="your_gemini_api_key"
export GEMINI_PROJECT_ID="your_gcp_project_id"
```

4. Run the application:
```bash
python main.py
```

## 🔤 Embedding Providers

The system supports multiple embedding providers, allowing you to choose the best option for your needs:

### OpenAI Embeddings
- **Models**: `text-embedding-3-small`, `text-embedding-3-large`
- **Cost**: Pay-per-token
- **Setup**: `export OPENAI_API_KEY="your-key"`

### Gemini (Google Cloud) Embeddings
- **Models**: `text-embedding-004`
- **Cost**: Pay-per-token (often cheaper than OpenAI)
- **Setup**: 
  ```bash
  export GEMINI_API_KEY="your-key"
  export GEMINI_PROJECT_ID="your-project-id"
  ```

### Mixed Usage
You can use both providers simultaneously for different databases, optimizing costs and performance based on your specific use case.

## 🧠 Smart Processing Selection

The system automatically determines the best way to handle each query:

### Direct LLM Processing
For generic questions that don't require specific tools or database access:
- **Greetings**: "Hello", "How are you?", "Good morning"
- **Basic Definitions**: "What is AI?", "Define machine learning"
- **Simple Facts**: "What is the capital of France?", "What is 2+2?"
- **General Knowledge**: "How does photosynthesis work?"
- **Follow-up Questions**: "Can you tell me more?", "What else?"

**Benefits**: Faster responses, lower costs, immediate answers

### Tool-Based Processing
For complex queries that require specific information:
- **Database Searches**: "Search for documents about machine learning"
- **File Retrieval**: "Show me technical documentation about APIs"
- **Specific Content**: "What research papers do you have about quantum computing?"
- **Analysis Requests**: "Compare the performance of different ML algorithms"

**Benefits**: Comprehensive answers, access to specific knowledge, detailed analysis

### Mixed Conversation Support
The system seamlessly handles mixed conversations where users alternate between generic and complex queries:
- **Context Preservation**: Each agent maintains conversation memory
- **Intelligent Routing**: Automatic selection of processing method per query
- **Memory Management**: Both global and agent-specific memory tracking
- **Seamless Transitions**: Smooth flow between direct LLM and tool-based responses

## 📖 Usage

### Command Line Interface

The main application provides an interactive CLI:

```bash
# Start chat with auto-routing
chat

# Start chat with specific agent
chat research

# Search across all vector databases
search "machine learning"

# Add documents to vector database
add-doc general_kb "This is a sample document"

# View system status
status

# List available agents
agents

# View memory status
memory

# Clear all memory
clear-all
```

The system automatically shows which processing method is being used:
- `🤖 Agent (Direct LLM): Response` - Generic question answered directly
- `🤖 Agent (Tools + Vector DBs): Response` - Complex query using tools

### Programmatic Usage

```python
from config import load_config
from agent_manager import AgentManager

# Load configuration
config = load_config()

# Initialize agent manager
agent_manager = AgentManager(config)

# Process a query with auto-routing
agent_name, response, processing_method = agent_manager.route_query("What is machine learning?")

# Use specific agent
agent_name, response, processing_method = agent_manager.route_query("Research quantum computing", "research")

# Add documents to vector database
from langchain.schema import Document
doc = Document(page_content="Sample content", metadata={"source": "manual"})
agent_manager.add_documents_to_db("general_kb", [doc])
```

## ⚙️ Configuration

### Agent Configuration

Agents are configured in `config.py` with the following options:

```python
AgentConfig(
    name="Research Assistant",
    description="Specialized in research and analysis",
    vector_dbs=["research_papers", "academic_db"],
    tools=["vector_db_search", "web_search"],
    system_prompt="You are a research assistant...",
    model="llama3-8b-8192",
    temperature=0.1,
    max_tokens=4096
)
```

### Vector Database Configuration

```python
# OpenAI embeddings
VectorDBConfig(
    name="Research Papers",
    type="chroma",
    collection_name="research_papers",
    embedding_model="text-embedding-3-small",
    embedding_provider="openai"
)

# Gemini embeddings
VectorDBConfig(
    name="Technical Docs",
    type="faiss",
    collection_name="technical_docs",
    embedding_model="text-embedding-004",
    embedding_provider="gemini",
    gemini_location="us-central1"
)
```

## 🔧 Adding New Agents

1. Create agent configuration:
```python
from config import AgentConfig

new_agent = AgentConfig(
    name="Finance Expert",
    description="Financial analysis specialist",
    vector_dbs=["financial_data", "market_reports"],
    system_prompt="You are a finance expert..."
)
```

2. Add to agent manager:
```python
agent_manager.add_agent("finance", new_agent)
```

## 🛠️ Adding New Tools

1. Create tool class:
```python
from langchain.tools import BaseTool
from pydantic import BaseModel

class CustomToolInput(BaseModel):
    query: str

class CustomTool(BaseTool):
    name: str = "custom_tool"
    description: str = "Description of what the tool does"
    args_schema: type[BaseModel] = CustomToolInput
    
    def _run(self, query: str) -> str:
        # Tool implementation
        return "Tool result"
```

2. Add to tools list in `tools.py`

## 🗄️ Vector Database Support

### ChromaDB
- Persistent storage
- HTTP client support
- Metadata filtering

### FAISS
- Local file-based storage
- High-performance similarity search
- Memory-efficient

### Adding New Backends
Implement the `VectorDBInterface` abstract class for new vector database types.

## 📚 Examples

Run the example files to see various usage patterns:

```bash
# Basic examples
python examples/example_usage.py

# Gemini embeddings configuration
python examples/gemini_config_example.py

# Mixed conversation examples
python examples/mixed_conversation_example.py

# Test generic question handling
python test_generic_questions.py

# Test mixed conversation functionality
python test_mixed_conversation.py

# Chainlit web interface demo
python examples/chainlit_demo.py

# Test Chainlit integration
python test_chainlit_integration.py
```

Examples include:
- Basic agent usage
- Generic vs complex query handling
- Mixed conversation flows
- Context preservation across query types
- Memory management
- Agent-specific queries
- Vector database operations
- Custom agent creation
- Chat history management
- Gemini embeddings configuration
- Mixed embedding provider setups
- Chainlit web interface demo

## 🔍 Query Routing

The system automatically routes queries to appropriate agents based on:

- **Keywords**: Research-related queries → Research Agent
- **Technical terms**: API/code queries → Technical Agent
- **Fallback**: General queries → General Agent

## 🧠 Processing Method Selection

The system automatically chooses the processing method:

- **Generic Questions**: Direct LLM response (faster, cheaper)
- **Complex Queries**: Tools + Vector databases (comprehensive, detailed)
- **Mixed Queries**: Intelligent fallback based on content analysis

## 🚧 Error Handling

- Graceful fallbacks for failed agent initialization
- Vector database connection error handling
- Tool execution error recovery
- Chat history management
- Embedding provider fallbacks
- Processing method fallbacks

## 🔒 Security

- API keys stored in environment variables
- No hardcoded credentials
- Input validation and sanitization
- Resource cleanup on shutdown

## 📈 Performance

- Efficient vector similarity search
- Configurable result limits
- Memory management for chat history
- Connection pooling for vector databases
- Multiple embedding provider support for cost optimization
- Smart processing selection for optimal response times

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Implement your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🆘 Support

For issues and questions:
1. Check the examples
2. Review the configuration
3. Check environment variables
4. Open an issue with details

## 🌐 Chainlit Web Interface

The system now includes a modern, interactive web-based chat interface powered by Chainlit.

### Features

- 🎨 **Modern UI**: Beautiful, responsive web interface
- 💬 **Real-time Chat**: Instant messaging with AI agents
- 📁 **File Upload**: Add documents to the knowledge base
- 🔘 **Interactive Actions**: Clickable buttons for system control
- 📊 **System Dashboard**: Real-time status and memory information
- 📱 **Mobile Friendly**: Works on all devices
- 🧠 **Memory Management**: Visual memory status and controls
- 🎯 **Smart Routing**: Automatic agent selection with visual indicators

### Quick Start

```bash
# Automated startup (recommended)
python run_chainlit.py

# Basic Chainlit app
chainlit run chainlit_app.py

# Enhanced features
chainlit run chainlit_app_enhanced.py
```

### Access

- **Local**: http://localhost:8000
- **Network**: http://your-ip:8000 (accessible from other devices)

### Configuration

The web interface can be customized through `.chainlit/config.toml`:

```toml
[project]
name = "Agentic AI System"
description = "An intelligent AI system with multiple agents"
icon = "🤖"

[UI]
theme = "light"
primary_color = "#667eea"
custom_css = "..."
```

### Demo

Run the demo to see all features:

```bash
python examples/chainlit_demo.py
```

## 🔮 Future Enhancements

- REST API
- More vector database backends
- Advanced agent routing algorithms
- Plugin system for tools
- Multi-modal support
- Real-time collaboration
- Additional embedding providers (Cohere, Hugging Face, etc.)
- Advanced query classification and routing
- Learning-based processing method selection