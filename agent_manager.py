"""
Agent Manager for coordinating multiple agents in the system.
"""
from typing import List, Dict, Any, Optional, Tuple
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from config import SystemConfig, AgentConfig
from vector_db_manager import VectorDBManager
from agent import Agent
from tools import create_tools

class AgentManager:
    """Manages multiple agents and routes queries appropriately."""
    
    def __init__(self, config: SystemConfig):
        self.config = config
        self.vector_db_manager = VectorDBManager(config)
        self.agents: Dict[str, Agent] = {}
        self.chat_history: List[BaseMessage] = []
        
        # Initialize vector databases
        self._initialize_vector_dbs()
        
        # Initialize agents
        self._initialize_agents()
    
    def _initialize_vector_dbs(self):
        """Initialize all configured vector databases."""
        for name, db_config in self.config.vector_dbs.items():
            try:
                self.vector_db_manager.add_connection(name, db_config)
                print(f"Initialized vector database: {name}")
            except Exception as e:
                print(f"Failed to initialize vector database {name}: {e}")
    
    def _initialize_agents(self):
        """Initialize all configured agents."""
        for name, agent_config in self.config.agents.items():
            if agent_config.enabled:
                try:
                    # Add Groq API key to agent config if not present
                    if not hasattr(agent_config, 'groq_api_key'):
                        agent_config.groq_api_key = self.config.groq_api_key
                    
                    self.agents[name] = Agent(agent_config, self.vector_db_manager)
                    print(f"Initialized agent: {name}")
                except Exception as e:
                    print(f"Failed to initialize agent {name}: {e}")
    
    def get_agent(self, name: str) -> Optional[Agent]:
        """Get a specific agent by name."""
        return self.agents.get(name)
    
    def list_agents(self) -> List[Dict[str, Any]]:
        """List all available agents with their information."""
        agent_info = []
        for name, agent in self.agents.items():
            info = agent.get_agent_info()
            info['id'] = name
            agent_info.append(info)
        return agent_info
    
    def add_agent(self, name: str, config: AgentConfig) -> bool:
        """Add a new agent to the system."""
        try:
            if not hasattr(config, 'groq_api_key'):
                config.groq_api_key = self.config.groq_api_key
            
            self.agents[name] = Agent(config, self.vector_db_manager)
            self.config.agents[name] = config
            return True
        except Exception as e:
            print(f"Failed to add agent {name}: {e}")
            return False
    
    def remove_agent(self, name: str) -> bool:
        """Remove an agent from the system."""
        if name in self.agents:
            del self.agents[name]
            if name in self.config.agents:
                del self.config.agents[name]
            return True
        return False
    
    def update_agent(self, name: str, new_config: AgentConfig) -> bool:
        """Update an existing agent's configuration."""
        if name in self.agents:
            try:
                if not hasattr(new_config, 'groq_api_key'):
                    new_config.groq_api_key = self.config.groq_api_key
                
                self.agents[name].update_config(new_config)
                self.config.agents[name] = new_config
                return True
            except Exception as e:
                print(f"Failed to update agent {name}: {e}")
                return False
        return False
    
    def route_query(self, query: str, agent_name: Optional[str] = None) -> Tuple[str, str, str]:
        """
        Route a query to the appropriate agent.
        Returns (agent_name, response, processing_method)
        """
        if agent_name and agent_name in self.agents:
            # Use specified agent
            agent = self.agents[agent_name]
            response, method = self._process_with_agent(agent, query)
            self._add_to_chat_history(query, response)
            return agent_name, response, method
        
        # Auto-route based on query content
        best_agent = self._select_best_agent(query)
        if best_agent:
            response, method = self._process_with_agent(best_agent, query)
            self._add_to_chat_history(query, response)
            return best_agent.config.name, response, method
        
        # Fallback to general agent if available
        if "general" in self.agents:
            agent = self.agents["general"]
            response, method = self._process_with_agent(agent, query)
            self._add_to_chat_history(query, response)
            return "general", response, method
        
        return "none", "No suitable agent found to handle your query.", "none"
    
    def _process_with_agent(self, agent: Agent, query: str) -> Tuple[str, str]:
        """Process a query with a specific agent and return response and method."""
        # Use the agent's enhanced process_query method
        response, processing_method = agent.process_query(query, self.chat_history)
        
        # Log the processing method
        if processing_method == "direct_llm":
            print(f"🤖 {agent.config.name}: Processing generic question directly with LLM")
        elif processing_method == "tools_and_databases":
            print(f"🤖 {agent.config.name}: Using tools and vector databases")
        else:
            print(f"🤖 {agent.config.name}: Processing with method: {processing_method}")
        
        return response, processing_method
    
    def _select_best_agent(self, query: str) -> Optional[Agent]:
        """Select the best agent for a given query based on content analysis."""
        if not self.agents:
            return None
        
        # Simple keyword-based routing (can be enhanced with more sophisticated NLP)
        query_lower = query.lower()
        
        # Research-related queries
        if any(word in query_lower for word in ["research", "paper", "study", "academic", "analysis"]):
            if "research" in self.agents:
                return self.agents["research"]
        
        # Technical queries
        if any(word in query_lower for word in ["technical", "api", "code", "documentation", "error", "bug"]):
            if "technical" in self.agents:
                return self.agents["technical"]
        
        # General queries or fallback
        if "general" in self.agents:
            return self.agents["general"]
        
        # Return first available agent
        return list(self.agents.values())[0]
    
    def _add_to_chat_history(self, query: str, response: str):
        """Add query and response to chat history."""
        self.chat_history.append(HumanMessage(content=query))
        self.chat_history.append(AIMessage(content=response))
        
        # Keep only last 20 messages to prevent memory issues
        if len(self.chat_history) > 20:
            self.chat_history = self.chat_history[-20:]
    
    def get_chat_history(self) -> List[BaseMessage]:
        """Get the current chat history."""
        return self.chat_history.copy()
    
    def clear_chat_history(self):
        """Clear the chat history."""
        self.chat_history.clear()
    
    def clear_all_memory(self):
        """Clear both global chat history and individual agent memories."""
        self.chat_history.clear()
        for agent in self.agents.values():
            agent.clear_memory()
        print("🗑️ All conversation memory cleared")
    
    def get_memory_status(self) -> Dict[str, Any]:
        """Get memory status for all agents and the system."""
        memory_status = {
            "global_chat_history": len(self.chat_history),
            "agents": {}
        }
        
        for name, agent in self.agents.items():
            memory_status["agents"][name] = {
                "memory_length": len(agent.conversation_memory),
                "memory_summary": agent.get_memory_summary()
            }
        
        return memory_status
    
    def add_documents_to_db(self, db_name: str, documents: List[Any]) -> bool:
        """Add documents to a specific vector database."""
        try:
            self.vector_db_manager.add_documents(db_name, documents)
            return True
        except Exception as e:
            print(f"Failed to add documents to {db_name}: {e}")
            return False
    
    def search_across_all_dbs(self, query: str, k: int = 4) -> str:
        """Search across all vector databases."""
        try:
            results = self.vector_db_manager.search_across_dbs(
                query, 
                list(self.config.vector_dbs.keys()), 
                k
            )
            
            if not results:
                return "No relevant documents found across all databases."
            
            # Format results
            formatted_results = []
            for i, doc in enumerate(results, 1):
                content = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                metadata = doc.metadata
                formatted_results.append(f"{i}. Content: {content}\n   Metadata: {metadata}")
            
            return f"Found {len(results)} relevant documents across all databases:\n\n" + "\n\n".join(formatted_results)
        
        except Exception as e:
            return f"Error searching databases: {str(e)}"
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get overall system status."""
        return {
            "total_agents": len(self.agents),
            "total_vector_dbs": len(self.config.vector_dbs),
            "agents": self.list_agents(),
            "vector_dbs": list(self.config.vector_dbs.keys()),
            "chat_history_length": len(self.chat_history),
            "embedding_provider": self.vector_db_manager.default_embedding_provider
        }
    
    def close(self):
        """Clean up resources."""
        self.vector_db_manager.close_all_connections()
