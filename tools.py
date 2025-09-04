"""
Tools module for the Agentic AI system.
"""
from typing import List, Dict, Any, Optional
from langchain.tools import BaseTool
from langchain.schema import Document
from pydantic import BaseModel, Field
from vector_db_manager import VectorDBManager

class VectorDBSearchInput(BaseModel):
    """Input for vector database search tool."""
    query: str = Field(description="The search query")
    database_names: List[str] = Field(description="List of database names to search in")
    k: int = Field(default=4, description="Number of results to return")

class VectorDBSearchTool(BaseTool):
    """Tool for searching across vector databases."""
    
    name: str = "vector_db_search"
    description: str = "Search for information across multiple vector databases"
    args_schema: type[BaseModel] = VectorDBSearchInput
    
    def __init__(self, vector_db_manager: VectorDBManager):
        super().__init__()
        self.vector_db_manager = vector_db_manager
    
    def _run(self, query: str, database_names: List[str], k: int = 4) -> str:
        """Execute the vector database search."""
        try:
            results = self.vector_db_manager.search_across_dbs(query, database_names, k)
            
            if not results:
                return "No relevant documents found in the specified databases."
            
            # Format results
            formatted_results = []
            for i, doc in enumerate(results, 1):
                content = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                metadata = doc.metadata
                formatted_results.append(f"{i}. Content: {content}\n   Metadata: {metadata}")
            
            return f"Found {len(results)} relevant documents:\n\n" + "\n\n".join(formatted_results)
        
        except Exception as e:
            return f"Error searching vector databases: {str(e)}"

class VectorDBSearchWithScoresInput(BaseModel):
    """Input for vector database search with scores tool."""
    query: str = Field(description="The search query")
    database_names: List[str] = Field(description="List of database names to search in")
    k: int = Field(default=4, description="Number of results to return")

class VectorDBSearchWithScoresTool(BaseTool):
    """Tool for searching across vector databases with similarity scores."""
    
    name: str = "vector_db_search_with_scores"
    description: str = "Search for information across multiple vector databases with similarity scores"
    args_schema: type[BaseModel] = VectorDBSearchWithScoresInput
    
    def __init__(self, vector_db_manager: VectorDBManager):
        super().__init__()
        self.vector_db_manager = vector_db_manager
    
    def _run(self, query: str, database_names: List[str], k: int = 4) -> str:
        """Execute the vector database search with scores."""
        try:
            results = self.vector_db_manager.search_with_scores_across_dbs(query, database_names, k)
            
            if not results:
                return "No relevant documents found in the specified databases."
            
            # Format results with scores
            formatted_results = []
            for i, (doc, score, db_name) in enumerate(results, 1):
                content = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                metadata = doc.metadata
                formatted_results.append(
                    f"{i}. Score: {score:.4f} | DB: {db_name}\n   Content: {content}\n   Metadata: {metadata}"
                )
            
            return f"Found {len(results)} relevant documents:\n\n" + "\n\n".join(formatted_results)
        
        except Exception as e:
            return f"Error searching vector databases: {str(e)}"

class ListDatabasesInput(BaseModel):
    """Input for listing available databases tool."""
    pass

class ListDatabasesTool(BaseTool):
    """Tool for listing available vector databases."""
    
    name: str = "list_databases"
    description: str = "List all available vector databases"
    args_schema: type[BaseModel] = ListDatabasesInput
    
    def __init__(self, vector_db_manager: VectorDBManager):
        super().__init__()
        self.vector_db_manager = vector_db_manager
    
    def _run(self) -> str:
        """List all available vector databases."""
        try:
            databases = self.vector_db_manager.list_connections()
            if not databases:
                return "No vector databases are currently available."
            
            return f"Available vector databases:\n" + "\n".join(f"- {db}" for db in databases)
        
        except Exception as e:
            return f"Error listing databases: {str(e)}"

class DatabaseInfoInput(BaseModel):
    """Input for getting database information tool."""
    database_name: str = Field(description="Name of the database to get information about")

class DatabaseInfoTool(BaseTool):
    """Tool for getting information about a specific database."""
    
    name: str = "database_info"
    description: str = "Get information about a specific vector database"
    args_schema: type[BaseModel] = DatabaseInfoInput
    
    def __init__(self, vector_db_manager: VectorDBManager):
        super().__init__()
        self.vector_db_manager = vector_db_manager
    
    def _run(self, database_name: str) -> str:
        """Get information about a specific database."""
        try:
            connection = self.vector_db_manager.get_connection(database_name)
            if not connection:
                return f"Database '{database_name}' not found."
            
            # Get basic info about the database
            info = f"Database: {database_name}\n"
            info += f"Type: {connection.config.type}\n"
            info += f"Collection: {connection.config.collection_name}\n"
            info += f"Embedding Model: {connection.config.embedding_model}\n"
            
            if hasattr(connection, 'client'):
                info += "Status: Connected\n"
            else:
                info += "Status: Local/File-based\n"
            
            return info
        
        except Exception as e:
            return f"Error getting database info: {str(e)}"

def create_tools(vector_db_manager: VectorDBManager) -> List[BaseTool]:
    """Create and return all available tools."""
    tools = [
        VectorDBSearchTool(vector_db_manager),
        VectorDBSearchWithScoresTool(vector_db_manager),
        ListDatabasesTool(vector_db_manager),
        DatabaseInfoTool(vector_db_manager),
    ]
    return tools

def get_tool_by_name(tools: List[BaseTool], name: str) -> Optional[BaseTool]:
    """Get a tool by name."""
    for tool in tools:
        if tool.name == name:
            return tool
    return None
