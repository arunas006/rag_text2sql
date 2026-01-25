from typing import List, Dict, Any
from pathlib import Path
import logging
from unstructured.partition.auto import partition
import tiktoken



logger = logging.getLogger("RAG_app.document_service")

def parse_document(file_path: str):

    """
    Parse any document type and return extracted text.
    Uses fast direct read for simple text files (.txt, .md, .csv).
    Uses Unstructured.io for complex formats (PDF, DOCX, JSON, etc.).
    """

    # verifying the file exists
    if not Path(file_path).exists():
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    file_extension = Path(file_path).suffix.lower()
    if file_extension in ['.txt', '.md', '.csv','.log','.json']:
        try:
            logger.info(f"Using fast text read for {file_extension} file")
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
                return text
        except UnicodeDecodeError:
            try:
                with open(file_path, 'r', encoding='latin-1') as f:
                    text = f.read()
                    return text
            except Exception as e:
                logger.warning(f"Fast text read failed: {e}, falling back to unstructured")
        except Exception as e:
            logger.warning(f"Fast text read failed: {e}, falling back to unstructured")
    
      
    try:
        logger.info(f"Parsing document using Unstructured.io: {file_path}")
        elements = partition(
            filename=file_path,
            strategy="fast"  # Fast mode: no OCR, works without tesseract
        )
        text = "\n\n".join([str(el) for el in elements])
        return text
    except Exception as e:
        raise Exception(f"Failed to parse document {file_path}: {str(e)}")
        
def chunk_text(text: str, max_tokens: int = 512, overlap_tokens: int = 50,
               encoding_name: str = "cl100k_base") -> List[Dict[str, Any]]:
    """
    Chunk text into smaller parts based on token count.
    Args:
        text (str): The input text to be chunked.
        max_tokens (int): Maximum tokens per chunk.
        overlap_tokens (int): Number of overlapping tokens between chunks.
        encoding_name (str): Tokenizer encoding name.
    Returns:
        List[str]: List of text chunks.
    """
    try:
        tokenizer = tiktoken.get_encoding(encoding_name)
    except Exception as e:
        tokenizer = tiktoken.encoding_for_model("gpt-4")

    tokens = tokenizer.encode(text)
    chunks = []
    start = 0
    text_length = len(tokens)

    while start < text_length:
        end = min(start + max_tokens, text_length)
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)
        
        if chunks:
            start_char = chunks[-1]['end_char'] - (overlap_tokens*4)
            start_char = max(0, start_char)
        else:
            start_char = 0
        end_char = start_char + len(chunk_text) 

        chunk_data = {
            'text': chunk_text,
            'chunk_index': len(chunks),
            'token_count': len(chunk_tokens),
            'start_char': start_char,
            'end_char': end_char
        }
        chunks.append(chunk_data)
        start += max_tokens - overlap_tokens

        if end >= text_length:
            break
    
    return chunks

def parse_and_chunk_with_context(file_path: str, max_tokens: int = 512,
                             min_tokens: int = 256) -> List[Dict[str, Any]]:
    """
    parse and chunk the document using docling hybrid chunking strategy.
    """
    from app.services.docling_service import parse_chunk_document
    file_extension = Path(file_path).suffix.lower()
    if file_extension in ['.txt', '.md', '.csv', '.log', '.json']:
        logger.info(f"Using fast token-based chunking for {file_extension} file (bypassing Docling)")
        text = parse_document(file_path)
        chunks= chunk_text(text, max_tokens=max_tokens, overlap_tokens=50)

        # add empty meta fields to match docling chunk format
        for chunk in chunks:
            chunk['headings'] = []
            chunk['page_numbers'] = []
            chunk['doc_items'] = []
            chunk['captions'] = []
        logger.info(f"Fast chunking complete: {len(chunks)} chunks")
        return chunks
    try:
        logger.info(f"Using Docling for context-aware chunking: {Path(file_path).name}")
        chunks=parse_chunk_document(file_path, 
                                   max_tokens=max_tokens, 
                                   min_tokens=min_tokens)
        logger.info(f"Docling chunking complete: {len(chunks)} chunks with heading context")
        return chunks
    except ImportError as e:
        logger.warning(f"Docling not available, falling back to token-based chunking: {e}")

        # Fallback to old method
        text = parse_document(file_path)
        chunks = chunk_text(text, max_tokens=max_tokens, min_tokens=min_tokens)

        # Add empty metadata fields for compatibility
        for chunk in chunks:
            chunk['headings'] = []
            chunk['page_numbers'] = []
            chunk['doc_items'] = []
            chunk['captions'] = []

        logger.info(f"Token-based chunking complete: {len(chunks)} chunks (no context)")
        return chunks
    
def get_documents_status(file_path:str) -> Dict[str, Any]:
    """
    Get document status including file size and number of chunks.
    """
    if not Path(file_path).exists():
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    path=Path(file_path)
    text = parse_document(file_path)
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)

    return {
        "filename": path.name,
        "file_size_bytes": path.stat().st_size,
        "file_type": path.suffix,
        "character_count": len(text),
        "token_count": len(tokens),
        "estimated_chunks_512": (len(tokens) // 512) + 1
    }
    

if __name__ == "__main__":

    test_file = "C:\\dev\\rag_text2sql\\Zdata\\Attention is All You Need.pdf"
    try:
        status = get_documents_status(test_file)
        print(f"Document status: {status}")
        chunks = parse_and_chunk_with_context(test_file, max_tokens=512, min_tokens=256)
        print(f"Total chunks created: {len(chunks)}")
        print(f"First chunk preview: {chunks[0]}")
    except Exception as e:
        logger.error(f"Error processing document: {e}")
   