"""
Utility function to validate, error handling and common operations
"""
from typing import List, Dict, Any, Optional
from fastapi import HTTPException,UploadFile
import re

class ValidationError(Exception):
    pass

class FileValidator:

    ALLOWED_EXTENSIONS = {
        '.pdf': 'application/pdf',
        '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        '.doc': 'application/msword',
        '.csv': 'text/csv',
        '.json': 'application/json',
        '.txt': 'text/plain'
    }

    MAX_FILE_SIZE = 50 * 1024 * 1024

    @staticmethod
    def get_file_extension(filename: str) -> str:
        return '.' + filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    
    @staticmethod
    def validate_file(file: UploadFile) -> None:

        if not file or not file.name:
            raise ValidationError("No file provided or filename is empty")
        
        file_extension = FileValidator.get_file_extension(file.filename)
        if file_extension not in FileValidator.ALLOWED_EXTENSIONS:
            raise ValidationError(f"Invalid file extension. Allowed extensions: {', '.join(FileValidator.ALLOWED_EXTENSIONS.keys())}")
        
        if hasattr(file,'size') and file.size:
            if file.size > FileValidator.MAX_FILE_SIZE:
                raise ValidationError(f"File size is too large. Maximum allowed size: {FileValidator.MAX_FILE_SIZE/1024/1024} MB")

class QueryValidator:

    MIN_QUESTION_LENGTH = 3
    MAX_QUESTION_LENGTH = 1000

    DANGEROUS_SQL_PATTERNS = [
        r'\bDROP\s+TABLE\b',
        r'\bDELETE\s+FROM\b',
        r'\bTRUNCATE\b',
        r'\bALTER\s+TABLE\b',
        r'\bCREATE\s+TABLE\b',
        r'\bINSERT\s+INTO\b',
        r'\bUPDATE\s+\w+\s+SET\b'
    ]

    @staticmethod
    def validate_query(question:str,allow_empty:bool=False) -> str:

        if not question and not question.strip():
            if allow_empty:
                raise ValidationError("No question provided")

        qus=question.strip()

        if len(qus)<QueryValidator.MIN_QUESTION_LENGTH:
            raise ValidationError(f"Question length should be at least {QueryValidator.MIN_QUESTION_LENGTH} characters")

        if len(qus)>QueryValidator.MAX_QUESTION_LENGTH:
            raise ValidationError(f"Question length should be at most {QueryValidator.MAX_QUESTION_LENGTH} characters")

        for pattern in QueryValidator.DANGEROUS_SQL_PATTERNS:
            if re.search(pattern, qus, re.IGNORECASE):
                raise ValidationError("Question contains potentially dangerous SQL commands")
            
        return qus

    @staticmethod
    def validation_top_k(top_k:int) -> int:

        if not isinstance(top_k,int):
            raise ValidationError("Top K should be an integer")

        if top_k<1:
            raise ValidationError("Top K should be at least 1")
        
        if top_k>10:
            raise ValidationError("Top K should be at most 10")

        return top_k
    
    @staticmethod
    def sanitize_sql_display(sql: str) -> str:
        sql = re.sub(r'--.*$', '', sql, flags=re.MULTILINE)
        sql = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)
        sql = ' '.join(sql.split())

        return sql.strip()
    
class ErrorResponse:
    """Structured error response generator."""

    @staticmethod
    def validation_error(message: str, field: Optional[str] = None) -> dict:
        """Generate validation error response."""
        response = {
            "error": "Validation Error",
            "message": message,
            "type": "validation_error"
        }
        if field:
            response["field"] = field
        return response

    @staticmethod
    def service_unavailable(service_name: str, reason: Optional[str] = None) -> dict:
        """Generate service unavailable error response."""
        message = f"{service_name} is not available"
        if reason:
            message += f": {reason}"

        return {
            "error": "Service Unavailable",
            "message": message,
            "service": service_name,
            "type": "service_unavailable"
        }

    @staticmethod
    def internal_error(operation: str, error: Exception) -> dict:
        """Generate internal error response."""
        return {
            "error": "Internal Error",
            "message": f"Failed to {operation}",
            "details": str(error),
            "type": "internal_error"
        }


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.

    Args:
        size_bytes: File size in bytes

    Returns:
        Formatted string (e.g., "2.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.

    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add if truncated

    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text

    return text[:max_length - len(suffix)] + suffix
    

