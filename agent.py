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
        self.conversation_memory = []  # Store conversation context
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
        6. For general knowledge questions that don't require specific tools or database access, answer directly from your foundational knowledge
        7. Maintain conversation context and refer to previous messages when relevant
        8. If a user asks a follow-up question that relates to previous context, incorporate that context into your response
        """
        
        return base_prompt
    
    def _is_generic_question(self, query: str) -> bool:
        """Determine if a query is generic and can be answered without tools or vector databases."""
        query_lower = query.lower().strip()
        
        # Generic question patterns that don't need tools
        generic_patterns = [
            # Greetings and basic questions
            "hello", "hi", "how are you", "what's up", "good morning", "good afternoon", "good evening",
            "who are you", "what can you do", "what are your capabilities", "introduce yourself",
            
            # General knowledge questions
            "what is", "how does", "explain", "describe", "tell me about",
            
            # Philosophical or conceptual questions
            "what is the meaning of", "why do", "how come", "what makes",
            
            # Basic definitions
            "define", "definition of", "what does mean",
            
            # Simple calculations or conversions
            "what is", "calculate", "convert", "how many", "how much",
            
            # General advice
            "how to", "tips for", "advice on", "best way to",
            
            # Current date/time
            "what time", "what date", "current time", "today's date",
            
            # Simple factual questions
            "what year", "who wrote", "when was", "where is",
            
            # Follow-up questions that might be generic
            "can you tell me more", "what else", "anything else", "go on", "continue"
        ]
        
        # Check if query matches generic patterns
        for pattern in generic_patterns:
            if pattern in query_lower:
                return True
        
        # Check for very short questions (likely generic)
        if len(query.split()) <= 5:
            return True
        
        # Check if it's a simple yes/no or factual question
        if query_lower.endswith("?") and len(query.split()) <= 8:
            return True
        
        # Check for follow-up questions that might be generic
        follow_up_patterns = ["more about", "tell me more", "what about", "how about", "can you explain"]
        for pattern in follow_up_patterns:
            if pattern in query_lower:
                return True
        
        return False
    
    def _should_use_tools(self, query: str) -> bool:
        """Determine if tools should be used for this query."""
        query_lower = query.lower().strip()
        
        # Patterns that suggest tools are needed
        tool_patterns = [
            # Specific search requests
            "search for", "find", "look up", "retrieve", "get information about",
            
            # Database-specific requests
            "in the database", "from the knowledge base", "in your documents",
            "in your files", "in your data", "in your records",
            
            # Specific content requests
            "show me", "display", "list", "what documents", "what files",
            
            # Tool-specific requests
            "use the tool", "run the", "execute", "perform",
            
            # Complex analysis requests
            "analyze", "compare", "evaluate", "assess", "review",
            
            # Specific database names
            "in general_kb", "in research_papers", "in technical_docs"
        ]
        
        # Check if query matches tool patterns
        for pattern in tool_patterns:
            if pattern in query_lower:
                return True
        
        return False
    
    def _build_conversation_context(self, chat_history: Optional[List[BaseMessage]] = None) -> List[BaseMessage]:
        """Build conversation context from chat history and internal memory."""
        context = []
        
        # Add internal conversation memory
        context.extend(self.conversation_memory)
        
        # Add external chat history if provided
        if chat_history:
            context.extend(chat_history)
        
        # Keep only the most recent messages to avoid token limits
        max_messages = 20
        if len(context) > max_messages:
            context = context[-max_messages:]
        
        return context
    
    def _add_to_memory(self, query: str, response: str, processing_method: str):
        """Add query and response to internal conversation memory."""
        self.conversation_memory.append(HumanMessage(content=query))
        self.conversation_memory.append(AIMessage(content=response))
        
        # Keep only recent messages to prevent memory bloat
        max_memory = 30  # 15 exchanges
        if len(self.conversation_memory) > max_memory:
            self.conversation_memory = self.conversation_memory[-max_memory:]
    
    def process_query(self, query: str, chat_history: Optional[List[BaseMessage]] = None) -> tuple[str, str]:
        """Process a user query using the agent and return response and processing method."""
        try:
            # Build conversation context
            conversation_context = self._build_conversation_context(chat_history)
            
            # Check if this is a generic question that can be answered directly
            if self._is_generic_question(query) and not self._should_use_tools(query):
                response = self._process_generic_question(query, conversation_context)
                processing_method = "direct_llm"
            else:
                # Use the full agent with tools for complex queries
                response = self._process_with_tools(query, conversation_context)
                processing_method = "tools_and_databases"
            
            # Add to internal memory
            self._add_to_memory(query, response, processing_method)
            
            return response, processing_method
        
        except Exception as e:
            error_response = f"Error processing query: {str(e)}"
            self._add_to_memory(query, error_response, "error")
            return error_response, "error"
    
    def _process_generic_question(self, query: str, conversation_context: List[BaseMessage]) -> str:
        """Process a generic question using direct LLM response with conversation context."""
        try:
            # Create a simple prompt for generic questions
            messages = []
            
            # Add system context
            system_message = f"You are {self.config.name}. {self.config.description}. "
            system_message += "Answer this question directly using your foundational knowledge. "
            system_message += "Be helpful, accurate, and concise. "
            system_message += "If this is a follow-up question, consider the conversation context and refer to previous messages when relevant."
            messages.append(("system", system_message))
            
            # Add conversation context
            for msg in conversation_context:
                if hasattr(msg, 'type') and msg.type == 'human':
                    messages.append(("human", msg.content))
                elif hasattr(msg, 'type') and msg.type == 'ai':
                    messages.append(("assistant", msg.content))
            
            # Add current query
            messages.append(("human", query))
            
            # Create prompt template
            prompt = ChatPromptTemplate.from_messages(messages)
            
            # Get response from LLM
            response = self.llm.invoke(prompt.format_messages())
            
            return response.content
            
        except Exception as e:
            # Fallback to tool-based processing if direct LLM fails
            print(f"Direct LLM response failed, falling back to tools: {e}")
            return self._process_with_tools(query, conversation_context)
    
    def _process_with_tools(self, query: str, conversation_context: List[BaseMessage]) -> str:
        """Process a query using the full agent with tools and conversation context."""
        try:
            # Prepare input for the agent
            inputs = {
                "input": query,
                "chat_history": conversation_context
            }
            
            # Execute the agent
            result = self.agent_executor.invoke(inputs)
            
            return result.get("output", "I encountered an error processing your request.")
        
        except Exception as e:
            return f"Error processing query with tools: {str(e)}"
    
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
            "enabled": self.config.enabled,
            "conversation_memory_length": len(self.conversation_memory)
        }
    
    def clear_memory(self):
        """Clear the agent's internal conversation memory."""
        self.conversation_memory.clear()
    
    def get_memory_summary(self) -> str:
        """Get a summary of the agent's conversation memory."""
        if not self.conversation_memory:
            return "No conversation memory."
        
        memory_count = len(self.conversation_memory) // 2  # Each exchange has 2 messages
        return f"Agent has {memory_count} conversation exchanges in memory."
