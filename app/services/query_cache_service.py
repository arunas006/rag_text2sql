"""
Query level cache service module.
Provides functionality to cache query results for improved performance.

Separate from document cache (S3/local) which handles large file storage.
"""

import json
import hashlib
from typing import Any, Dict, Optional
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class QueryCacheService:

    def __init__(self,redis_url:Optional[str]=None,redis_token:Optional[str]=None):
        
        self.enabled = False
        self.client = None
        self.status ={
            "embedding": {"hits": 0, "misses": 0},
            "rag": {"hits": 0, "misses": 0},
            "sql_gen": {"hits": 0, "misses": 0},
            "sql_result": {"hits": 0, "misses": 0}
        }
        if redis_url and redis_token:
            try:
                from upstash_redis import Redis
                self.client = Redis(
                    url=redis_url,
                    token=redis_token
                )
                self.client.ping()
                self.enabled = True
                logger.info("Query cache enabled with Upstash Redis.")
            except Exception as e:
                logger.warning(f"Failed to connect to Upstash Redis: {e}. Query cache disabled.")
        else:
            logger.info("Redis configuration not provided. Query caching disabled.")

    def _compute_hash(self,text:str):
        return hashlib.sha256(text.strip().encode()).hexdigest()
    
    def _serialize(self,text:str):
        return json.dumps(text,default=str)
    
    def _deserialize(self,text:str):
        return json.loads(text)
    
#---------Stats update---------#

    def _record_hit(self,cache_type:str):
        if cache_type in self.status:
            self.status[cache_type]['hits'] += 1
    
    def _record_miss(self,cache_type:str):
        if cache_type in self.status:
            self.status[cache_type]['misses'] += 1

    def get_status(self) -> Dict:
        get_status ={}
        for cache_type,counts in self.status.items():
            total_hit = counts['hits']+counts['misses']
            hit_rate = (counts['hits']/total_hit) if total_hit>0 else 0
            get_status[cache_type] = {
                'hits': counts['hits'],
                'misses': counts['misses'],
                'total_hit' : total_hit,
                'hit_rate' : hit_rate
            }
        return {
            "enabled": self.enabled,
            "cache_type":get_status
        }
    
    #---------------Core Operation --------------------

    def get(self,key:str,cache_type:str = 'rag'):

        if not self.enabled:
            self._record_miss(cache_type)
            return None
        try:
            result = self.client.get(key)
            if result is None:
                self._record_miss(cache_type)
                logger.debug(f"Cache MISS: {key}")
                return None
            self._record_hit(cache_type)
            logger.debug(f"Cache HIT: {key}")
            return self._deserialize(result)
        except Exception as e:
            logger.warning(f"Cache GET error for key {key}: {e}")
            self._record_miss(cache_type)
            return None
        
    def set(self,
            key:str,value:Dict,ttl:int,cache_type:str = 'rag') -> bool:
        if not self.enabled:
            return False
        try:
            seralized = self._serialize(value)
            self.client.setex(key=key,seconds=ttl,value=seralized)
            logger.debug(f"Cache SET: {key} (TTL: {ttl}s)")
            return True
        except Exception as e:
            logger.warning(f"Cache SET error for key {key}: {e}")
            return False
        
    def delete(self,pattern:str):
        if not self.enabled:
            return 0
        try:
            key=self.client.keys(pattern)
            if not key:
                return 0
            deleted =0
            for ky in key:
                self.client.delete(ky)
                deleted =+1
            logger.info(f"Cache invalidation: Deleted {deleted} keys matching '{pattern}'")
            return deleted
        except Exception as e:
            logger.warning(f"Cache DELETE error for pattern {pattern}: {e}")
            return 0
        
    def flush(self):
        if not self.enabled:
            return False
        try:
            self.client.flushdb()
            logger.info("Cache flushed: All keys deleted")
            return True
        except Exception as e:
            logger.warning(f"Cache FLUSH error: {e}")
            return False
    
    # -----------------------Cache Key Generators ----------------

    def get_embedding_key(self,text:str):
        text_hash = self._compute_hash(text)
        return f"embedding:{text_hash}"
    def get_rag_key(self, question: str, top_k: int) -> str:
        """Generate cache key for RAG response."""
        question_hash = self._compute_hash(question.lower())
        return f"rag:{question_hash}:{top_k}"

    def get_sql_gen_key(self, question: str) -> str:
        """Generate cache key for SQL generation."""
        question_hash = self._compute_hash(question.lower())
        return f"sql_gen:{question_hash}"

    def get_sql_result_key(self, sql_query: str) -> str:
        """
        Generate cache key for SQL result.

        Normalizes SQL (removes extra whitespace, lowercase) for better cache hits.
        """
        normalized_sql = " ".join(sql_query.strip().lower().split())
        sql_hash = self._compute_hash(normalized_sql)
        return f"sql_result:{sql_hash}"
    
    def health_check(self):
        if not self.enabled:
            return {"status": "disabled", "message": "Redis cache not configured"}

        try:
            self.client.ping()
            return {"status": "healthy", "message": "Redis connection OK"}
        except Exception as e:
            return {"status": "unhealthy", "message": f"Redis error: {str(e)}"}

        
    

        


