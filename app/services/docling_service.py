"""
Docling Service Module
This module provides context aware parsing and chunking using hybrid chuckking strategies.
preserves document structure and hierarchy.
"""
import logging
from typing import List, Dict, Any
from pathlib import Path


logger = logging.getLogger("RAG_app.docling_service")

try:
    from docling.document_converter import DocumentConverter
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
    DOCLING_AVAILABLE = True
except ImportError as e:
    logger.warning("Docling library is not installed. DoclingService will not be available.")
    DOCLING_AVAILABLE = False

def convert_document(file_path: str):
    """
    Convert a document to structured format using Docling.
    Args:
        file_path (str): Path to the document file.
    Returns:
        Dict[str, Any]: Structured representation of the document.
    """
    if not DOCLING_AVAILABLE:
        raise ImportError("Docling library is not installed.")
    
    if not Path(file_path).exists():
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    try:
        logger.info(f"Converting document: {file_path}")
        converter = DocumentConverter()
        result = converter.convert(Path(file_path))
        doc=result.document

        logger.info("Document converted successfully: {len(doc.texts)} text elements")

        return doc
    except Exception as e:
        logger.error(f"Error converting document: {e}")
        raise e

def chunk_with_hybrid(doc,max_tokens:int=512, min_tokens:int=256) -> List[Dict[str, Any]]:
    """
    Chunk the document using hybrid chunking strategy.
    Args:
        doc: The structured document to be chunked.
        max_tokens (int): Maximum tokens per chunk.
        min_tokens: Minimum tokens per chunk - smaller chunks will be merged (default: 256)
    Returns:
        List[Dict[str, Any]]: List of chunked document parts.
    """
    if not DOCLING_AVAILABLE:
        raise ImportError("Docling library is not installed.")
    
    try:
        import tiktoken
        tiktoken_encoder = tiktoken.get_encoding("cl100k_base")
        tokenizer = OpenAITokenizer(tokenizer=tiktoken_encoder,max_tokens=max_tokens)

        chunker = HybridChunker(tokenizer=tokenizer, max_tokens=max_tokens,
                                 merge_peers=True)
        
        logger.info(f"Chunking with HybridChunker (max_tokens={max_tokens}, merge_peers=True)")
        raw_chunks = list(chunker.chunk(dl_doc=doc))
        logger.info(f"Generated {len(raw_chunks)} raw semantic chunks, merging to target {min_tokens}-{max_tokens} tokens")
      
        # Merge smaller chunks to meet min_tokens requirement
        merged_chunks = []
        current_merge = None

        for chunk in raw_chunks:
            token_count = len(tiktoken_encoder.encode(chunk.text))

            if current_merge is None:
                current_merge = chunk
            else:
                current_token = len(tiktoken_encoder.encode(current_merge.text))
                combined_token = current_token +token_count
                if current_token < min_tokens and combined_token <= max_tokens:
                    # Merge chunks
                    current_merge.text += "\n\n" + chunk.text

                    if chunk.meta and hasattr(chunk.meta, "heading") and chunk.meta.heading:
                        if not hasattr(current_merge.meta, "heading") or not current_merge.meta.heading:
                            current_merge.meta.heading = []
                        for h in chunk.meta.heading:
                            if h not in current_merge.meta.heading:
                                current_merge.meta.heading.append(h)

                    if (chunk.meta and hasattr(chunk.meta, "origin") and chunk.meta.origin 
                    and hasattr(chunk.meta.origin, "page_numbers") and chunk.meta.origin.page_numbers):
                        if chunk.meta.origin.page_numbers:
                            if not hasattr(current_merge.meta.origin, 'page_numbers') or not current_merge.meta.origin.page_numbers:
                                
                                current_merge.meta.origin.page_numbers = []
                        
                            for p in chunk.meta.origin.page_numbers:
                                if p not in current_merge.meta.origin.page_numbers:
                                    current_merge.meta.origin.page_numbers.append(p)
                else:
                    merged_chunks.append(current_merge)
                    current_merge = chunk

        if current_merge is not None:
            merged_chunks.append(current_merge)

        logger.info(f"After merging: {len(merged_chunks)} chunks (avg {sum(len(tiktoken_encoder.encode(c.text)) for c in merged_chunks) / len(merged_chunks):.1f} tokens)")

        # convert to the format compatible with downstream processing
        result=[]
        char_position=0

        for idx,chunk in enumerate(merged_chunks):
            heading=[]
            if chunk.meta and hasattr(chunk.meta, "heading") and chunk.meta.heading:
                heading=[h.text for h in chunk.meta.heading if hasattr(h,'text')]

            page_numbers=[]
            if chunk.meta and chunk.meta.origin and hasattr(chunk.meta.origin, 'page_numbers'):
                page_numbers=[p for p in chunk.meta.origin.page_numbers if p is not None]
            
            caption=[]
            if chunk.meta and chunk.meta.origin and hasattr(chunk.meta.origin, 'caption'):
                caption=[c.text for c in chunk.meta.origin.caption if hasattr(c,'text')]

            doc_item=[]
            if chunk.meta and chunk.meta.doc_items and hasattr(chunk.meta.doc_items, 'document_items'):
                doc_item=[di.text for di in chunk.meta.doc_items.document_items if hasattr(di,'text')]

            token_count = len(tiktoken_encoder.encode(chunk.text))
            chunk_text = chunk.text
            start_char = char_position
            end_char = start_char + len(chunk_text)
            char_position = end_char

            chunk_data = {
                "id": f"chunk_{idx+1}",
                "text": chunk_text,
                "token_count": token_count,
                "char_start": start_char,
                "char_end": end_char,
                "headings": heading,
                "page_numbers": page_numbers,
                "captions": caption,
                "document_items": doc_item
            }
            result.append(chunk_data)

            if result:
                logger.info(f"First chunk preview: {result[0]['text'][:200]}...")

        return result
    except Exception as e:
        logger.error(f"Error during chunking: {e}")
        raise e

def parse_chunk_document(file_path: str, 
                         max_tokens: int = 512, 
                         min_tokens: int = 256) -> List[Dict[str, Any]]:
    """
    parse and chunk the document using simple token-based chunking strategy.

    """
    if not DOCLING_AVAILABLE:
        logger.warning("Docling not available, cannot use context-aware chunking")
        raise ImportError("Docling is required for context-aware chunking. Run: pip install docling docling-core")
    try:
        text = convert_document(file_path)
        chunks = chunk_with_hybrid(text)
        logger.info(f"Simple token-based chunking complete: {len(chunks)} chunks")
        return chunks
    except Exception as e:
        logger.error(f"Docling processing failed for {Path(file_path).name}: {str(e)}")
        raise Exception(f"Failed to process document with Docling: {str(e)}")
    
def get_docling_status() -> Dict[str, Any]:
    """
    Check if Docling is available and functioning.

    Returns:
        Dictionary with status information
    """
    return {
        "docling_available": DOCLING_AVAILABLE,
        "features": {
            "context_aware_chunking": DOCLING_AVAILABLE,
            "heading_preservation": DOCLING_AVAILABLE,
            "table_structure": DOCLING_AVAILABLE,
            "layout_analysis": DOCLING_AVAILABLE
        }
    }





if __name__ == "__main__":
    # Example usage
    test_file = "C:\\dev\\rag_text2sql\\Zdata\\Attention is All You Need.pdf"
    try:
        structured_doc = convert_document(test_file)
        result=chunk_with_hybrid(structured_doc, max_tokens=512, min_tokens=256)
        print(result[0])
        print("Document converted successfully.")
    except Exception as e:
        logger.error(f"Error converting document: {e}")



