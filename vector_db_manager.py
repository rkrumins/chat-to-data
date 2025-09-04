"""
Vector Database Manager for handling multiple vector database connections.
"""
import os
from typing import Dict, List, Optional, Any, Tuple
from abc import ABC, abstractmethod
import chromadb
from chromadb.config import Settings
import faiss
import numpy as np
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma, FAISS
from langchain.schema import Document
from config import VectorDBConfig, SystemConfig

class EmbeddingProvider(ABC):
    """Abstract interface for embedding providers."""
    
    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Embed a single text query."""
        pass
    
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents."""
        pass

class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI embeddings provider."""
    
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self.embeddings = OpenAIEmbeddings(
            model=model,
            openai_api_key=api_key
        )
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single text query."""
        return self.embeddings.embed_query(text)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents."""
        return self.embeddings.embed_documents(texts)

class GeminiEmbeddingProvider(EmbeddingProvider):
    """Gemini embeddings provider."""
    
    def __init__(self, api_key: str, project_id: str, location: str = "us-central1", model: str = "text-embedding-004"):
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=api_key,
            task_type="retrieval_query"
        )
        self.project_id = project_id
        self.location = location
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single text query."""
        return self.embeddings.embed_query(text)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents."""
        return self.embeddings.embed_documents(texts)

def create_embedding_provider(config: VectorDBConfig, system_config: SystemConfig) -> EmbeddingProvider:
    """Factory function to create embedding providers."""
    if config.embedding_provider.lower() == "gemini":
        api_key = config.gemini_api_key or system_config.gemini_api_key
        project_id = config.gemini_project_id or system_config.gemini_project_id
        
        if not api_key:
            raise ValueError("Gemini API key is required for Gemini embeddings")
        if not project_id:
            raise ValueError("Gemini project ID is required for Gemini embeddings")
        
        return GeminiEmbeddingProvider(
            api_key=api_key,
            project_id=project_id,
            location=config.gemini_location,
            model=config.embedding_model
        )
    
    elif config.embedding_provider.lower() == "openai":
        api_key = config.openai_api_key or system_config.openai_api_key
        
        if not api_key:
            raise ValueError("OpenAI API key is required for OpenAI embeddings")
        
        return OpenAIEmbeddingProvider(
            api_key=api_key,
            model=config.embedding_model
        )
    
    else:
        raise ValueError(f"Unsupported embedding provider: {config.embedding_provider}")

class VectorDBInterface(ABC):
    """Abstract interface for vector database operations."""
    
    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the vector database."""
        pass
    
    @abstractmethod
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents."""
        pass
    
    @abstractmethod
    def similarity_search_with_score(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        """Search for similar documents with similarity scores."""
        pass
    
    @abstractmethod
    def delete_collection(self) -> None:
        """Delete the entire collection."""
        pass

class ChromaDBInterface(VectorDBInterface):
    """ChromaDB implementation of the vector database interface."""
    
    def __init__(self, config: VectorDBConfig, system_config: SystemConfig):
        self.config = config
        self.embedding_provider = create_embedding_provider(config, system_config)
        
        # Initialize ChromaDB client
        if config.host and config.port:
            self.client = chromadb.HttpClient(
                host=config.host,
                port=config.port,
                ssl=False
            )
        else:
            self.client = chromadb.PersistentClient(
                path=f"./chroma_db/{config.name}"
            )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        # Initialize Langchain vectorstore
        self.vectorstore = Chroma(
            client=self.client,
            collection_name=config.collection_name,
            embedding_function=self.embedding_provider.embeddings
        )
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to ChromaDB."""
        self.vectorstore.add_documents(documents)
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents in ChromaDB."""
        return self.vectorstore.similarity_search(query, k=k)
    
    def similarity_search_with_score(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        """Search for similar documents with similarity scores in ChromaDB."""
        return self.vectorstore.similarity_search_with_score(query, k=k)
    
    def delete_collection(self) -> None:
        """Delete the ChromaDB collection."""
        self.client.delete_collection(self.config.collection_name)

class FAISSInterface(VectorDBInterface):
    """FAISS implementation of the vector database interface."""
    
    def __init__(self, config: VectorDBConfig, system_config: SystemConfig):
        self.config = config
        self.embedding_provider = create_embedding_provider(config, system_config)
        self.index_path = f"./faiss_db/{config.name}"
        self.documents: List[Document] = []
        
        # Load existing index if it exists
        if os.path.exists(f"{self.index_path}/index.faiss"):
            self.vectorstore = FAISS.load_local(
                self.index_path,
                self.embedding_provider.embeddings
            )
        else:
            # Create empty index
            self.vectorstore = FAISS.from_documents(
                [Document(page_content="", metadata={})],
                self.embedding_provider.embeddings
            )
            # Remove the dummy document
            self.vectorstore.docstore._dict.clear()
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to FAISS."""
        self.documents.extend(documents)
        self.vectorstore.add_documents(documents)
        self._save_index()
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents in FAISS."""
        return self.vectorstore.similarity_search(query, k=k)
    
    def similarity_search_with_score(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        """Search for similar documents with similarity scores in FAISS."""
        return self.vectorstore.similarity_search_with_score(query, k=k)
    
    def delete_collection(self) -> None:
        """Delete the FAISS index."""
        if os.path.exists(self.index_path):
            import shutil
            shutil.rmtree(self.index_path)
        self.documents = []
    
    def _save_index(self) -> None:
        """Save the FAISS index to disk."""
        os.makedirs(self.index_path, exist_ok=True)
        self.vectorstore.save_local(self.index_path)

class VectorDBManager:
    """Manager for multiple vector database connections."""
    
    def __init__(self, system_config: SystemConfig):
        self.system_config = system_config
        self.connections: Dict[str, VectorDBInterface] = {}
        self.default_embedding_provider = None
        
        # Set default embedding provider based on available API keys
        if system_config.gemini_api_key and system_config.gemini_project_id:
            self.default_embedding_provider = "gemini"
        elif system_config.openai_api_key:
            self.default_embedding_provider = "openai"
        else:
            print("Warning: No embedding API keys found. Please set either OPENAI_API_KEY or GEMINI_API_KEY and GEMINI_PROJECT_ID")
    
    def add_connection(self, name: str, config: VectorDBConfig) -> None:
        """Add a new vector database connection."""
        # Set default embedding provider if not specified
        if not config.embedding_provider:
            config.embedding_provider = self.default_embedding_provider or "openai"
        
        if config.type.lower() == "chroma":
            self.connections[name] = ChromaDBInterface(config, self.system_config)
        elif config.type.lower() == "faiss":
            self.connections[name] = FAISSInterface(config, self.system_config)
        else:
            raise ValueError(f"Unsupported vector database type: {config.type}")
    
    def get_connection(self, name: str) -> Optional[VectorDBInterface]:
        """Get a vector database connection by name."""
        return self.connections.get(name)
    
    def list_connections(self) -> List[str]:
        """List all available vector database connections."""
        return list(self.connections.keys())
    
    def add_documents(self, db_name: str, documents: List[Document]) -> None:
        """Add documents to a specific vector database."""
        if db_name not in self.connections:
            raise ValueError(f"Vector database '{db_name}' not found")
        self.connections[db_name].add_documents(documents)
    
    def search_across_dbs(self, query: str, db_names: List[str], k: int = 4) -> List[Document]:
        """Search across multiple vector databases and return combined results."""
        all_results = []
        
        for db_name in db_names:
            if db_name in self.connections:
                try:
                    results = self.connections[db_name].similarity_search(query, k=k)
                    all_results.extend(results)
                except Exception as e:
                    print(f"Error searching in {db_name}: {e}")
        
        # Sort by relevance (you could implement more sophisticated ranking here)
        return all_results[:k * len(db_names)]
    
    def search_with_scores_across_dbs(self, query: str, db_names: List[str], k: int = 4) -> List[Tuple[Document, float, str]]:
        """Search across multiple vector databases and return results with scores and source DB."""
        all_results = []
        
        for db_name in db_names:
            if db_name in self.connections:
                try:
                    results = self.connections[db_name].similarity_search_with_score(query, k=k)
                    # Add source database information
                    for doc, score in results:
                        all_results.append((doc, score, db_name))
                except Exception as e:
                    print(f"Error searching in {db_name}: {e}")
        
        # Sort by score (higher is better)
        all_results.sort(key=lambda x: x[1], reverse=True)
        return all_results[:k * len(db_names)]
    
    def get_embeddings(self, text: str) -> List[float]:
        """Get embeddings for a text using the default embedding model."""
        if not self.default_embedding_provider:
            raise ValueError("No embedding provider configured")
        
        # Create a temporary provider for this operation
        temp_config = VectorDBConfig(
            name="temp",
            collection_name="temp",
            embedding_provider=self.default_embedding_provider
        )
        
        provider = create_embedding_provider(temp_config, self.system_config)
        return provider.embed_query(text)
    
    def close_all_connections(self) -> None:
        """Close all vector database connections."""
        for connection in self.connections.values():
            if hasattr(connection, 'client'):
                try:
                    connection.client.close()
                except:
                    pass
