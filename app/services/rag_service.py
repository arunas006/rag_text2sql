"""
Rag Service Module
This module combines vector search and LLM to answer the user question
"""
from typing import List, Dict, Any
from openai import AsyncOpenAI
import logging
from app.config import settings
from app.services.embedding_service import EmbeddingService
from app.services.vector_service import VectorService

logger = logging.getLogger("RAG_app.rag_service")

class RagService:
    def __init__(self,api_key: str | None = None,query_cache_service=None):

        self.api_key = api_key or settings.OPENAI_API_KEY
        if not self.api_key:
            raise ValueError("OpenAI API key must be provided either via parameter or environment variable.")
        
        self.embedding_service = EmbeddingService(api_key=self.api_key,
                                                  query_cache_service=query_cache_service)
        self.vector_service = VectorService()
        self.llm = AsyncOpenAI(api_key=self.api_key)
        self.model="gpt-4-turbo-preview"
        self.temperature=0
        self.max_tokens=1000
        self.query_cache_service=query_cache_service

    async def generate_answer(self,
                          question:str,
                          top_k:int=3,
                          namespace:str="default",
                          include_sources:bool=True) -> Dict[str, Any]:
        try:
            if self.query_cache_service and self.query_cache_service.enabled:
                cache_key = self.query_cache_service.get_rag_key(question, top_k)
                cached_result = self.query_cache_service.get(cache_key)
                if cached_result:
                    logger.info(f"RAG cache HIT for question: '{question[:50]}...'")
                    return {
                            **cached_result,
                            "cache_hit": True,
                            "cost_saved": "$0.05"  # Approximate GPT-4 cost per query
                        }
            
            embedding,embeding_usage = await self.embedding_service.generate_embeddings([question])
            query_embedding = embedding[0]

            search_result = await self.vector_service.search(query_embedding, top_k, namespace)
            
            chunks=search_result['chunks']
            if not chunks:
                    return {
                        "question": question,
                        "answer": "I don't have enough information to answer that question. Please upload relevant documents first.",
                        "sources": [],
                        "chunks_used": 0,
                        "model": self.model,
                        "usage": None  # No LLM call made
                    }
            context = self.build_context(chunks)
            prompt = self.create_prompt(question, context)
            response = await self.llm.chat.completions.create(
                
                model=self.model,
                messages=[{
                    "role": "system", 
                    "content": "you are a helpful assistant, answer the question like an Mentor."
                    "If you don't know the answer, just say that you don't know, don't try to make up an answer."
                    },
                    {"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            answer = response.choices[0].message.content
            llm_usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            } if hasattr(response, "usage") and response.usage  else None

            combined_usage = {
                "embedding_tokens": embeding_usage.get("total_tokens", 0) if embeding_usage else 0,
                "llm_prompt_tokens": llm_usage.get("prompt_tokens", 0) if llm_usage else 0,
                "llm_completion_tokens": llm_usage.get("completion_tokens", 0) if llm_usage else 0,
                "total_tokens": (llm_usage.get("total_tokens", 0) if llm_usage else 0 +
                                embeding_usage.get("total_tokens", 0) if embeding_usage else 0)
                                
            }
            result={
                "question": question,
                "answer": answer,
                "chunks_used": len(chunks),
                "model": self.model,
                "usage": combined_usage  # Include usage data for OPIK cos
            }

            if include_sources:
                result["sources"] = self._format_sources(chunks)

            if self.query_cache_service and self.query_cache_service.enabled:
                cache_key = self.query_cache_service.get_rag_key(question, top_k)
                ttl=settings.CACHE_TTL_RAG
                self.query_cache_service.set(cache_key,result,ttl,cache_type="rag")

            return {
                    **result,
                    "cache_hit": False,
                    "cost_saved": "$0.00"
                }
        except Exception as e:
            raise Exception(f"RAG pipeline failed: {str(e)}")
        
    def build_context(self,chunks:List[Dict[str,Any]])->str:
        
        import json
        context_part=[]
        for i,chunk in enumerate(chunks,1):
            filename = chunk['metadata'].get('filename','')
            text = chunk['metadata'].get('text','')
            score= chunk.get('score',0)
            heading_json = chunk['metadata'].get('heading','[]')
            try:
                heading=json.loads(heading_json) if isinstance(heading_json,str) else heading_json
            except (json.JSONDecodeError,TypeError):
                heading = []
            if heading and len(heading)>0:
                heading_context =">".join(heading)
                context_info = f"Source: {filename} (relevance: {score})\n[Section: {heading_context}]\n{text}\n"
            else:
                context_info = f"Source: {filename} (relevance: {score})\n{text}\n"

        context_part.append(context_info)
        context = "\n".join(context_part)
        return context
    
    def create_prompt(self, question: str, context:str):
        prompt = f"""You are a helpful assistant. 
                Answer the question based on the provided context.
                If the context doesn't contain enough information to answer 
                the question, say "I don't have enough information to answer that 
                based on the provided documents."

                Context:
                {context}

                Question: 
                {question}

                Answer:"""
        return prompt
    
    def format_sources(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        sources = []

        for chunk in chunks:
            sources.append({
                "filename": chunk['metadata'].get('filename', 'Unknown'),
                "chunk_index": chunk['metadata'].get('chunk_index', 0),
                "relevance_score": chunk.get('score', 0.0),
                "preview": chunk.get('text', '')[:200] + "..."  # First 200 chars
            })

        return sources
        

        

    
    
    
