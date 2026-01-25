"""
Embedding service module. 
Handles generate embeddings for text chunks.
"""
from typing import List, Dict, Any, Tuple, Optional
import logging
from openai import AsyncOpenAI
from app.config import settings

logger = logging.getLogger(__name__)

class EmbeddingService:

    def __init__(self,api_key: str | None,query_cache_service=None):
        self.api_key = api_key or settings.OPENAI_API_KEY

        if not self.api_key:
            raise ValueError("OpenAI API key must be provided either via parameter or environment variable.")   
    
        self.client = AsyncOpenAI(api_key=self.api_key)
        self.query_cache_service = query_cache_service
        self.model="text-embedding-3-small"
        self.dimension=1536  # Dimension for text-embedding-3-small

    async def generate_embeddings(self, texts: List[str]) -> Tuple[List[List[float]], Optional[Dict]]:

        """
        Generate embeddings for a list of texts with caching support.

        NEW: Implements per-text caching to avoid re-computing identical embeddings.
        - Cache key: hash(text)
        - Cache TTL: 7 days (embeddings are deterministic)
        - Falls back to uncached if Redis unavailable

        Args:
            texts: List of text strings to embed

        Returns:
            Tuple of (embeddings, usage_info) where:
            - embeddings: List of embedding vectors (each is a list of floats)
            - usage_info: Dict with token counts and model info for cost tracking

        """
        if not texts:
            return [], None
        
        if self.query_cache_service and self.query_cache_service.enabled:
            embeddings=[]
            texts_to_generate=[]
            text_indices=[]
            cache_hits=0
            cache_misses=0

            for idx,text in enumerate(texts):
                cache_key=self.query_cache_service.get_embedding_key(text)
                cached=self.query_cache_service.get(cache_key,cache_type='embedding')

                if cached and 'embedding' in cached:
                    embeddings.append(cached['embedding'])
                    cache_hits+=1
                else:
                    texts_to_generate.append(text)
                    text_indices.append(idx)
                    cache_misses+=1
                
            if texts_to_generate:
                try:

                    response = await self.client.embeddings.create(
                        model=self.model,
                        input=texts_to_generate,
                        encoding_format="float"
                    )
                    generated_embeddings = [data.embedding for data in response.data]

                    for idx, emb in zip(text_indices, generated_embeddings):
                        embeddings[idx] = emb

                        cache_key=self.query_cache_service.get_embedding_key(texts[idx])
                        cache_value = {
                            'embedding': emb,
                            "model": self.model,
                            "text_length": len(texts[idx])
                        }
                        ttl=settings.CACHE_TTL_EMBEDDINGS
                        self.query_cache_service.set(cache_key, 
                                                     cache_value, 
                                                     ttl, cache_type='embedding')
                    logger.debug(f"Embedding cache: {cache_hits} hits, {cache_misses} misses "
                               f"({cache_hits/(cache_hits+cache_misses)*100:.1f}% hit rate)")
                    
                    Usage_info={
                        "model": self.model,
                        
                        "total_tokens": response.usage.total_tokens,
                        "prompt_tokens": response.usage.prompt_tokens,
                        "cache_hits": cache_hits,
                        "cache_misses": cache_misses

                    } if hasattr(response, 'usage') else {
                        "model": self.model,
                        "cache_hits": cache_hits,
                        "cache_misses": cache_misses
                    }
                    return embeddings, Usage_info
                except Exception as e:
                    logger.error(f"Error generating embeddings: {e}")
                    raise e
            else:
                logger.debug(f"Embedding cache: {cache_hits} hits, 0 misses (100% cache hit rate)")
                return embeddings, {
                    "cache_hits": cache_hits,
                    "cache_misses": 0,
                    "model": self.model
                }
        try:
            response = await self.client.embeddings.create(
                model=self.model,
                input=texts,
                encoding_format="float"
            )
            embeddings = [data.embedding for data in response.data]
            usage_info = {
                "model": self.model,
                
                "total_tokens": response.usage.total_tokens,
                "prompt_tokens": response.usage.prompt_tokens
            } if hasattr(response, 'usage') else None
        
            return embeddings, usage_info
        except Exception as e:
            raise Exception(f"Failed to generate embeddings: {str(e)}")
    
    async def generate_single_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text string.
        """
        embeddings, _ = await self.generate_embeddings([text])
        return embeddings[0]
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embedding vectors.
        """
        return self.dimension
    
if __name__ == "__main__":

    import asyncio


    async def main():
        texts = ["Hello, world!", "This is a test.", "Embeddings are fun!"]

        emb = EmbeddingService(api_key=None)

        results, usage = await emb.generate_embeddings(texts)
        print("Embeddings:", results)
        print("Usage:", usage)
                
                       
    asyncio.run(main())