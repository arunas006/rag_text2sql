"""
Cache Service
Manages caching of document chunks and embeddings to avoid redundant processing.
"""
import hashlib
import json
from pathlib import Path
import logging
from typing import List, Dict, Any, Optional
import numpy as np

from app.services.local_storage import LocalStorageBackend
#from app.services.s3_storage import S3StorageBackend
from app.config import Settings

logger = logging.getLogger("rag_app.cache_service")

class CacheService:

    def __init__(self,storage_backend=None):
        backend_type = Settings.STORAGE_BACKEND
        if backend_type == "local":
            self.storage_backend = LocalStorageBackend()
        elif backend_type == "s3":
            try:
                self.storage_backend = S3StorageBackend()
                logger.info(f"Using S3 storage (bucket: {settings.S3_CACHE_BUCKET})")
            except Exception as e:
                logger.warning(f"Failed to initialize S3 storage: {e}. Falling back to local.")
                self.storage_backend = LocalStorageBackend()
        else:
            self.storage_backend = storage_backend
            logger.info(f"Using custom storage backend: {type(storage_backend).__name__}")

    def compute_document_id(self,file_path: Path) -> str:
        
        if not file_path.exists():
            raise FileNotFoundError(f"The file {file_path} does not exist.")    
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        document_id = sha256.hexdigest()
        logger.debug(f"Computed document ID: {document_id} for {file_path.name}")
        return document_id
    
    def cache_exists(self,document_id: str,file_extension: str) -> bool:
        try:
            return self.storage_backend.exisits(document_id,file_extension)
        except Exception as e:  
            logger.warning(f"Error checking cache for document {document_id}: {e}")
            return False
    
    def save_document(self,document_id:str,file_path:Path,file_extension:str):
        try:
            self.storage_backend.save_documents(document_id,file_path,file_extension)
            logger.info(f"Saved document {document_id} to cache")
        except Exception as e:  
            logger.warning(f"Error saving document {document_id} to cache: {e}")

    def save_chunks_embeddings(self,
                                document_id:str,
                                file_extension:str,
                                chunks: List[Dict[str, Any]],
                                embeddings: List[List[float]],
                                metadata: Dict[str, Any]):
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")
        embedding_array = np.array(embeddings, dtype=np.float32)
        try:
            self.storage_backend.save_chunks(document_id,file_extension,chunks)
            self.storage_backend.save_embeddings(document_id,file_extension,embedding_array)
            self.storage_backend.save_metadata(document_id,file_extension,metadata)
            logger.info(f"Saved chunks and embeddings for document {document_id} to cache")
        except Exception as e:  
            logger.warning(f"Error saving chunks and embeddings for document {document_id} to cache: {e}")
        
    def load_chunks_embeddings(self,document_id:str,file_extension:str)->Optional[Dict[str, Any]]:
        if not self.cache_exists(document_id,file_extension):
            return None
        try:
            chunks = self.storage_backend.load_chunks(document_id,file_extension)
            embeddings_array = self.storage_backend.load_embeddings(document_id,file_extension)
            metadata = self.storage_backend.load_metadata(document_id,file_extension)

            embeddings = embeddings_array.tolist()

            if len(chunks) != len(embeddings):
                raise ValueError("Chunks and embeddings length mismatch.")
            
            logger.info(f"Loaded {len(chunks)} chunks from cache for {document_id}")
                                 
            return {"chunks": chunks, "embeddings": embeddings, "metadata": metadata}
        except Exception as e:  
            logger.warning(f"Error loading chunks and embeddings for document {document_id} from cache: {e}")
            return None
            
    def get_cache_stats(self):
        try:
            return self.storage_backend.get_stats()
        except Exception as e:  
            logger.warning(f"Error getting cache stats: {e}")
            return None
        
    def clear_cache(self, doc_id: Optional[str] = None,
                     file_extension: Optional[str] = None) -> Dict[str, Any]:
      try:
        if doc_id and file_extension:
           self.storage_backend.delete(doc_id,file_extension)
           return {
               'cleared': True,
                'message': f'Cleared cache for document {doc_id}',
                'documents_cleared': 1
           }
        else:
            if hasattr(self.storage_backend, 'delete_all'):
                try:
                    objects_deleted = self.storage_backend.delete_all()
                    return {
                        'cleared': True,
                        'message': f'Cleared cache for all documents',
                        'documents_cleared': objects_deleted
                    }
                except Exception as e:
                    return {
                        'cleared': False,
                        'message': f'Failed to clear cache: {e}',
                        'documents_cleared': 0
                    }
            else:
                return {
                    'cleared': False,
                    'message': 'Cache backend does not support clearing all documents',
                    'documents_cleared': 0
                }
      except Exception as e:
        return {
            'cleared': False,
            'message': f'Failed to clear cache: {e}',
            'documents_cleared': 0
        }
