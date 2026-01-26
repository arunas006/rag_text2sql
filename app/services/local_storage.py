"""
local file storage for backend development.
The documents,chunks,metadata and embeddings can be stored locally for development.
When moved to production all the files will be stored in S3
"""

import json
import shutil
from pathlib import Path
from typing import List, Dict, Any
from app.config import Settings
import numpy as np
from app.config import Settings
import logging

logger = logging.getLogger(__name__)

class LocalStorageBackend:

    def __init__(self,cache_dir: Path = None):
        
        self.cache_dir = cache_dir or Path(Settings.CACHE_DIR)

        if not self.cache_dir.exists():
            logger.info(f"Creating cache directory {self.cache_dir}")
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"LocalStorage initialized with cache_dir: {self.cache_dir}")

    def _get_document_path(self, document_id: str) -> Path:
        return self.cache_dir / document_id
    
    def exisits(self,document_id: str,file_extension: str) -> bool:
        doc_path = self._get_document_path(document_id)
        required_files = [
            doc_path / "chunks.json",
            doc_path / "embeddings.npy",
            doc_path / "metadata.json"
        ]
        exisits = all(file.exists() for file in required_files)
        if exisits:
            logger.info(f"Document {document_id} exists in local storage")
        else:
            logger.info(f"Document {document_id} does not exist in local storage")
        return exisits
    
    def save_documents(self,document_id:str,file_path:Path,file_extension:str):

        doc_path = self._get_document_path(document_id)
        doc_path.mkdir(parents=True, exist_ok=True)
        destination=doc_path / f"document.{file_extension}"
        shutil.copy2(file_path, destination)
        logger.info(f"Saved original document to {destination}")

    def save_chunks(self,document_id:str,file_extension:str, chunks: List[Dict[str, Any]]):

        doc_path = self._get_document_path(document_id)
        doc_path.mkdir(parents=True, exist_ok=True)
        chunks_path = doc_path / "chunks.json"
        with open(chunks_path, "w") as f:
            json.dump(chunks, f)
        logger.debug(f"Saved {len(chunks)} chunks to {chunks_path}")

    def save_embeddings(self,document_id:str,file_extension:str,embeddings: List[List[float]]):
        doc_path = self._get_document_path(document_id)
        doc_path.mkdir(parents=True, exist_ok=True)
        embeddings_path = doc_path / "embeddings.npy"
        np.save(embeddings_path, embeddings)
        logger.debug(f"Saved {len(embeddings)} embeddings to {embeddings_path}")

    def save_metadata(self,document_id:str,file_extension:str,metadata: Dict[str, Any]):
        doc_path = self._get_document_path(document_id)
        doc_path.mkdir(parents=True, exist_ok=True)
        metadata_path = doc_path / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f,indent=2)
        logger.debug(f"Saved metadata to {metadata_path}")

    def load_chunks(self,document_id:str,file_extension:str)->List[Dict[str, Any]]:

        doc_path = self._get_document_path(document_id)
        chunks_path = doc_path / "chunks.json"
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found for document {document_id}")
        with open(chunks_path, "r") as f:
            chunks = json.load(f)
        logger.debug(f"Loaded {len(chunks)} chunks from {chunks_path}")
        return chunks
    
    def load_embeddings(self,document_id:str,file_extension:str)->List[List[float]]:

        doc_path = self._get_document_path(document_id)
        embeddings_path = doc_path / "embeddings.npy"
        if not embeddings_path.exists():
            raise FileNotFoundError(f"Embeddings file not found for document {document_id}")
        embeddings = np.load(embeddings_path)
        logger.debug(f"Loaded {len(embeddings)} embeddings from {embeddings_path}")
        return embeddings
    
    def load_metadata(self,document_id:str,file_extension:str)->Dict[str, Any]:

        doc_path = self._get_document_path(document_id)
        metadata_path = doc_path / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found for document {document_id}")
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        logger.debug(f"Loaded metadata from {metadata_path}")
        return metadata
    
    def delete(self,document_id:str,file_extension:str):
        doc_path = self._get_document_path(document_id)
        if not doc_path.exists():
            logger.info(f"Document {document_id} does not exist in local storage")
            return
        shutil.rmtree(doc_path)
        logger.info(f"Deleted document {document_id} from local storage")

    def list_documents(self)->List[str]:
        if not self.cache_dir.exists():
            logger.info(f"Cache directory {self.cache_dir} does not exist")
            return []
        documents = []
        for doc_path in self.cache_dir.iterdir():
            documents.append(doc_path.name)
        return documents
    
    def get_stats(self):

        if not self.cache_dir.exists():
            logger.info(f"Cache directory {self.cache_dir} does not exist")
            return {}
        total_size = 0
        total_files = 0
        documents_count = 0
        for doc_path in self.cache_dir.iterdir():
            if doc_path.is_dir():
                documents_count += 1
                for file in doc_path.is_dir():
                    total_size += file.stat().st_size
                    total_files += 1
                
        stats = {
            "backend": "local",
            "cache_dir": str(self.cache_dir),
            "total_documents": documents_count,
            "total_files": total_files,
            "total_size_mb": round(total_size / (1024 * 1024), 2)
        }

        logger.info(f"Local storage stats: {stats}")
        return stats