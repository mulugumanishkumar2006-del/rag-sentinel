import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
import logging
from typing import List, Dict, Any, Optional
from app.config import settings

logger = logging.getLogger(__name__)

class LocalSentenceTransformerEmbeddings(Embeddings):
    """
    Fallback class using sentence-transformers when OpenAI key is missing.
    Ensures local execution works out-of-the-box.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
        except ImportError:
            raise ImportError(
                "Could not import sentence-transformers. Please install it or provide an OPENAI_API_KEY."
            )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode(text, show_progress_bar=False)
        return embedding.tolist()


class VectorStoreManager:
    def __init__(self):
        # Choose embedding model
        openai_active = (settings.OPENAI_API_KEY and 
                         settings.OPENAI_API_KEY.strip() != "your-openai-api-key-here" and 
                         settings.OPENAI_API_KEY.strip() != "")
        google_active = (settings.GOOGLE_API_KEY and 
                         settings.GOOGLE_API_KEY.strip() != "your-google-api-key-here" and 
                         settings.GOOGLE_API_KEY.strip() != "")

        if settings.LLM_PROVIDER == "google" or (google_active and not openai_active):
            try:
                # pyrefly: ignore [missing-import]
                from langchain_google_genai import GoogleGenerativeAIEmbeddings
                logger.info("Using Google Gemini Embeddings (text-embedding-004)")
                self.embeddings = GoogleGenerativeAIEmbeddings(
                    model="models/text-embedding-004",
                    google_api_key=settings.GOOGLE_API_KEY
                )
            except Exception as e:
                logger.error(f"Failed to load Google GenAI Embeddings ({e}). Falling back to local SentenceTransformers.")
                self.embeddings = LocalSentenceTransformerEmbeddings()
        elif openai_active:
            logger.info("Using OpenAI Embeddings (text-embedding-3-small)")
            self.embeddings = OpenAIEmbeddings(
                openai_api_key=settings.OPENAI_API_KEY,
                model="text-embedding-3-small"
            )
        else:
            logger.info("No active LLM provider configured for embeddings. Using local SentenceTransformers (all-MiniLM-L6-v2)")
            self.embeddings = LocalSentenceTransformerEmbeddings()

        # Connect to Chroma DB client
        try:
            logger.info(f"Connecting to ChromaDB at {settings.CHROMADB_HOST}:{settings.CHROMADB_PORT}")
            self.client = chromadb.HttpClient(
                host=settings.CHROMADB_HOST,
                port=int(settings.CHROMADB_PORT),
                settings=ChromaSettings(allow_reset=True)
            )
            # Ping database to confirm connection
            self.client.heartbeat()
        except Exception as e:
            logger.warning(f"Could not connect to ChromaDB HTTP Server: {e}. Creating a persistent local Chroma client instead.")
            # Fallback to local persistence for unit testing or when database is offline
            self.client = chromadb.PersistentClient(path="./chroma_data_fallback")

        # Default collection
        self.collection_name = "sentinel_docs"
        self._get_or_create_collection()

    def _get_or_create_collection(self):
        try:
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            logger.error(f"Error initializing Chroma collection: {e}")
            raise e

    def add_documents(self, texts: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
        """
        Embeds and adds documents into Chroma DB.
        """
        try:
            embeddings = self.embeddings.embed_documents(texts)
        except Exception as e:
            logger.warning(f"Failed to generate embeddings via provider: {e}. Falling back to local SentenceTransformer embeddings.")
            fallback_embeddings = LocalSentenceTransformerEmbeddings()
            embeddings = fallback_embeddings.embed_documents(texts)
            
        try:
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
        except Exception as e:
            if "does not exist" in str(e):
                logger.warning(f"Chroma collection may have been recreated: {e}. Retrying with fresh collection reference.")
                self._get_or_create_collection()
                self.collection.add(
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                    ids=ids
                )
            else:
                raise e

    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Queries Chroma DB for the top_k most similar document chunks.
        """
        try:
            query_embedding = self.embeddings.embed_query(query_text)
        except Exception as e:
            logger.warning(f"Failed to embed query via provider: {e}. Falling back to local SentenceTransformer embeddings.")
            fallback_embeddings = LocalSentenceTransformerEmbeddings()
            query_embedding = fallback_embeddings.embed_query(query_text)
            
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
        except Exception as e:
            if "does not exist" in str(e):
                logger.warning(f"Chroma collection may have been recreated: {e}. Retrying with fresh collection reference.")
                self._get_or_create_collection()
                results = self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k
                )
            else:
                raise e

        formatted_results = []
        if not results or not results['documents'] or len(results['documents'][0]) == 0:
            return formatted_results

        # Extract values
        docs = results['documents'][0]
        ids = results['ids'][0]
        metadatas = results['metadatas'][0]
        # Distances are optional, sometimes return None or list of floats
        distances = results['distances'][0] if 'distances' in results and results['distances'] else [0.0] * len(docs)

        for i in range(len(docs)):
            similarity = 1.0 - distances[i]  # Cosine similarity conversion
            formatted_results.append({
                "id": ids[i],
                "content": docs[i],
                "metadata": metadatas[i],
                "score": float(similarity)
            })

        return formatted_results

    def reset_store(self):
        """
        Clears all documents in the collection by deleting and re-creating it.
        """
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass  # Ignore if it doesn't exist
        self._get_or_create_collection()

# Singleton instance
vector_store = VectorStoreManager()
