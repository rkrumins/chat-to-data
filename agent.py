"""
Core Agent class for the Agentic AI system.
"""
from typing import List, Dict, Any, Optional, Union
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import BaseTool
from langchain_groq import ChatGroq
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema.runnable import RunnablePassthrough
from langchain.agents.format_scratchpad import format_log_to_messages
from langchain.agents.output_parsers import OpenAIToolsAgentOutputParser
from config import AgentConfig
from vector_db_manager import VectorDBManager
from tools import create_tools, get_tool_by_name

class Agent:
    """Intelligent agent that can use tools and access vector databases."""
    
    def __init__(self, config: AgentConfig, vector_db_manager: VectorDBManager):
        self.config = config
        self.vector_db_manager = vector_db_manager
        self.llm = None
        self.agent_executor = None
        self.tools = []
        self._initialize_agent()
    
    def _initialize_agent(self):
        """Initialize the agent with LLM, tools, and executor."""
        # Initialize Groq LLM
        self.llm = ChatGroq(
            groq_api_key=self.config.groq_api_key if hasattr(self.config, 'groq_api_key') else None,
            model_name=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )
        
        # Create tools
        self.tools = create_tools(self.vector_db_manager)
        
        # Create system prompt with agent-specific information
        system_prompt = self._create_system_prompt()
        
        # Create the agent
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        # Create agent with tools
        agent = create_openai_tools_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=10
        )
    
    def _create_system_prompt(self) -> str:
        """Create a system prompt tailored to the agent's configuration."""
        base_prompt = self.config.system_prompt
        
        # Add information about available vector databases
        if self.config.vector_dbs:
            db_info = f"\n\nYou have access to the following vector databases: {', '.join(self.config.vector_dbs)}"
            db_info += "\nUse the vector database search tools to retrieve relevant information when needed."
            base_prompt += db_info
        
        # Add information about available tools
        if self.config.tools:
            tool_info = f"\n\nYou have access to the following tools: {', '.join(self.config.tools)}"
            base_prompt += tool_info
        
        # Add general instructions
        base_prompt += """
        
        Instructions:
        1. Always use the most appropriate tool for the task at hand
        2. When searching for information, use the vector database search tools
        3. Be concise but thorough in your responses
        4. If you're unsure about something, use the available tools to find out
        5. Always provide helpful and accurate information
        """
        
        return base_prompt
    
    def process_query(self, query: str, chat_history: Optional[List[BaseMessage]] = None) -> str:
        """Process a user query using the agent."""
        try:
            # Prepare input for the agent
            inputs = {
                "input": query,
                "chat_history": chat_history or []
            }
            
            # Execute the agent
            result = self.agent_executor.invoke(inputs)
            
            return result.get("output", "I encountered an error processing your request.")
        
        except Exception as e:
            return f"Error processing query: {str(e)}"
    
    def get_available_tools(self) -> List[str]:
        """Get list of available tool names."""
        return [tool.name for tool in self.tools]
    
    def get_available_databases(self) -> List[str]:
        """Get list of databases this agent can access."""
        return self.config.vector_dbs
    
    def add_documents(self, database_name: str, documents: List[Any]) -> bool:
        """Add documents to a vector database this agent can access."""
        if database_name not in self.config.vector_dbs:
            return False
        
        try:
            self.vector_db_manager.add_documents(database_name, documents)
            return True
        except Exception:
            return False
    
    def search_databases(self, query: str, k: int = 4) -> str:
        """Search across all databases this agent can access."""
        try:
            results = self.vector_db_manager.search_across_dbs(
                query, 
                self.config.vector_dbs, 
                k
            )
            
            if not results:
                return "No relevant documents found in the accessible databases."
            
            # Format results
            formatted_results = []
            for i, doc in enumerate(results, 1):
                content = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                metadata = doc.metadata
                formatted_results.append(f"{i}. Content: {content}\n   Metadata: {metadata}")
            
            return f"Found {len(results)} relevant documents:\n\n" + "\n\n".join(formatted_results)
        
        except Exception as e:
            return f"Error searching databases: {str(e)}"
    
    def update_config(self, new_config: AgentConfig) -> None:
        """Update the agent's configuration."""
        self.config = new_config
        self._initialize_agent()
    
    def get_agent_info(self) -> Dict[str, Any]:
        """Get information about the agent."""
        return {
            "name": self.config.name,
            "description": self.config.description,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "available_databases": self.config.vector_dbs,
            "available_tools": self.get_available_tools(),
            "enabled": self.config.enabled
        }
