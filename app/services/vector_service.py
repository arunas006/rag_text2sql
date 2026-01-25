"""
Vector service module.
Loads, Manages and queries vector databases.
"""
from typing import List, Dict, Any
import logging
from pinecone.grpc import PineconeGRPC
from pinecone import ServerlessSpec
from app.config import settings

logger = logging.getLogger(__name__)

class VectorService:

    def __init__(self,api_key:str | None = None):

        self.api_key = api_key or settings.PINECONE_API_KEY
        if not self.api_key:
            raise ValueError("Pinecone API key must be provided either via parameter or environment variable.")
        
        self.environment = settings.PINECONE_ENVIRONMENT
        self.index_name = settings.PINECONE_INDEX_NAME
        self.index=None
        self.pc=PineconeGRPC(api_key=self.api_key)

    def connect_index(self):
        """
        Connect to Pinecone index.
        """
        try:
            existing_indexes= self.pc.list_indexes()
            index_name = [idx['name'] for idx in existing_indexes]

            if self.index_name not in index_name:
                logger.info(f"Creating Pinecone index: {self.index_name}")
                self.pc.create_index(
                    name=self.index_name,
                    dimension=1536,
                    metric='cosine',
                    spec=ServerlessSpec(
                        cloud="aws",
                        region=self.environ
                    )
                )
                logger.info(f"Pinecone index {self.index_name} created successfully.")
            
            index_description = self.pc.describe_index(name=self.index_name)
            self.index = self.pc.Index(host=index_description.host)

        except Exception as e:
            raise Exception(f"Failed to connect to Pinecone index: {str(e)}")
            
    def add_documents(self,
                      chunks: List[Dict[str, Any]],
                      embeddings: List[List[float]],
                      filename: str,
                      namespace: str ="default"):
        if not self.index:
            self.connect_index()
        
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")
        
        try:
            vector_to_upserts = []
            for chunk, embedding in zip(chunks, embeddings):
                vector_id = f"{filename}_chunk_{chunk['chunk_index']}"
                import json
                metadata = {
                    'filename': filename,
                    'chunk_index': chunk['chunk_index'],
                    'token_count': chunk['token_count'],
                    'text':chunk['text'][:500],
                    'start_char': chunk.get('start_char',0),
                    'end_char': chunk.get('end_char',0),
                    'heading': json.dumps(chunk.get('heading',[])),
                    'page_number': json.dumps(chunk.get('page_numbers',[])),
                    'has_context':len(chunk.get('headings',[])) >0

                }
                vector_to_upserts.append((vector_id, embedding, metadata))
            
            batch_size = 100
            for i in range(0, len(vector_to_upserts), batch_size):
                batch = vector_to_upserts[i:i + batch_size]
                self.index.upsert(vectors=batch, namespace=namespace)

            logger.info(f"Upserted {len(vector_to_upserts)} vectors to Pinecone index '{self.index_name}' in namespace '{namespace}'.")
        except Exception as e:
            raise Exception(f"Failed to add documents to Pinecone index: {str(e)}")
        
    async def search(self,
                     query_embedding: List[float],
                     top_k: int = 3,
                     namespace: str = "default",
                     filter_dict: dict[str,Any] | None = None) -> List[Dict[str, Any]]:
        
        if not self.index:
            self.connect_index()
        
        try:
            query_response = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                namespace=namespace,
                include_metadata=True,
                filter=filter_dict
            )
            # Format query_response to return list of dicts
            chunks = []
            for match in query_response.matches:
                chunk_data = {
                    'id': match.id,
                    'score': match.score,
                    'text': match['metadata'].get('text',''),
                    'metadata': {
                        'filename': match['metadata'].get('filename',''),
                        'chunk_index': match['metadata'].get('chunk_index',0),
                        'token_count': match['metadata'].get('token_count',0),
                    }
                }
                chunks.append(chunk_data)

            return {
                'query_preview':query_embedding[:5],
                'chunks': chunks,
                'total_found': len(chunks)
            }
        except Exception as e:
            raise Exception(f"Failed to search Pinecone index: {str(e)}")
        
    def get_index_stats(self,namespace: str = "default") -> Dict[str, Any]:
        """
        Get Pinecone index statistics.
        """
        if not self.index:
            self.connect_index()
        
        try:
            stats = self.index.describe_index_stats()
            return stats
        except Exception as e:
            raise Exception(f"Failed to get Pinecone index stats: {str(e)}")
    
    def delete_by_filename(self,filename: str,namespace: str = "default"):
        """
        Delete vectors by filename from Pinecone index.
        """
        if not self.index:
            self.connect_index()
        
        try:
            filter_dict = {
                'filename': {'$eq': filename}
            }
            self.index.delete(
                filter=filter_dict,
                namespace=namespace
            )
            logger.info(f"Deleted vectors with filename '{filename}' from Pinecone index '{self.index_name}' in namespace '{namespace}'.")
        except Exception as e:
            raise Exception(f"Failed to delete vectors by filename from Pinecone index: {str(e)}")
           
    def delete_all_vectors(self,namespace: str = "default"):
        """
        Delete all vectors from Pinecone index.
        """
        if not self.index:
            self.connect_index()
        
        try:
            if namespace=="default":
                status=self.get_index_stats()
                namespace_to_clear=list(status.get('namespaces',{}).keys())
                print(namespace_to_clear)

                if not namespace_to_clear:
                    logger.info(f"No namespaces found in Pinecone index '{self.index_name}'. Nothing to delete.")
                    return {
                        'status': 'success',
                        'namespaces_cleared': [],
                        'message': 'No vectors found in index'
                    }
                for ns in namespace_to_clear:
                    self.index.delete(
                        delete_all=True, namespace=ns
                    )
                logger.info(f"Deleted all vectors from all namespaces in Pinecone index '{self.index_name}'.")
                return {
                    'status': 'success',
                    'namespaces_cleared': namespace_to_clear,
                    'message': f'Deleted all vectors from namespaces: {namespace_to_clear}'
                }
        except Exception as e:
            raise Exception(f"Failed to delete all vectors from Pinecone index: {str(e)}")
        
if __name__ == "__main__":
    import random
    import asyncio
    vector_service = VectorService()
    vector_service.connect_index()
    print("Connected to Pinecone index.")
    sample_chunks = [
        {
            "text": "Artificial Intelligence is transforming industries.",
            "chunk_index": 0,
            "token_count": 6,
            "start_char": 0,
            "end_char": 55,
            "headings": ["Introduction"],
            "page_numbers": [1],
        },
        {
            "text": "Machine Learning is a subset of AI focused on data-driven predictions.",
            "chunk_index": 1,
            "token_count": 10,  
            "start_char": 56,
            "end_char": 120,
            "headings": ["Machine Learning"],
            "page_numbers": [2],
        },
        {
            "text": "Deep Learning utilizes neural networks for complex tasks.",
            "chunk_index": 2,
            "token_count": 8,  
            "start_char": 121,
            "end_char": 180,
            "headings": ["Deep Learning"],
            "page_numbers": [3],
        }
    ]
    def generate_fake_embedding(dim=1536):
        return [random.random() for _ in range(dim)]
    
    sample_embeddings = [
        generate_fake_embedding()
        for _ in range(len(sample_chunks))
    ]
    vector_service.add_documents(
        chunks=sample_chunks,
        embeddings=sample_embeddings,
        filename="test_file.txt")

    stats = vector_service.get_index_stats()
    print(f"Pinecone Index Stats: {stats}")

    query_embedding = generate_fake_embedding()
    search_results = asyncio.run(
        vector_service.search(
            query_embedding=query_embedding,
            top_k=2
        )
    )
    print(f"Search Results: {search_results}")
    delete_result = vector_service.delete_all_vectors()
    print(f"Delete All Vectors Result: {delete_result}")

            