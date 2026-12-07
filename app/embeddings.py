from functools import lru_cache
from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL
from app.llm import AgentError

@lru_cache(maxsize=1)
def get_model():
    try:
        return SentenceTransformer(EMBEDDING_MODEL)
    except Exception as exc:
        raise AgentError(
            "Could not load the embedding model. Check your internet connection "
            "for the first download, then try again. Details: " + str(exc)
        )

def embed_texts(texts):
    if not texts:
        return []
    try:
        vectors = get_model().encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()
    except AgentError:
        raise
    except Exception as exc:
        raise AgentError(f"Could not create document embeddings: {exc}")
