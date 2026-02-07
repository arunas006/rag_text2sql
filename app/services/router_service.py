"""
This defines logic to figure out which service to use for a given query
we three option: either to use RAG, SQL or using both
"""

from typing import Literal

QueryType = Literal["SQL","Documents","HYBRID"]

class QueryRouter:

    """
    Simple rule-based router for classifying queries.
    Determines whether to use Text-to-SQL, Document RAG, or both.
    """
       # Keywords that suggest both SQL and documents might be needed
    HYBRID_KEYWORDS = [
        # Combined requests
        'and explain', 'and describe', 'and tell me',
        'also explain', 'also describe', 'also tell me',

        # Context + data keywords
        'sales and policy', 'revenue and guideline', 'data and procedure',
        'show data and explain', 'list and describe',

        # Comparison with context
        'compare and explain', 'analyze and describe',
    ]

    DOCUMENT_KEYWORDS = [
        # Information keywords
        'what is', 'what are', 'define', 'definition', 'explain',
        'describe', 'tell me about', 'information about',

        # Policy/procedure keywords
        'policy', 'policies', 'procedure', 'procedures', 'process',
        'guideline', 'guidelines', 'rule', 'rules', 'regulation',

        # Documentation keywords
        'guide', 'manual', 'handbook', 'documentation', 'document',
        'reference', 'instruction', 'instructions',

        # Question keywords
        'how to', 'how do', 'how can', 'how should', 'why',
        'when should', 'where can', 'who should',

        # Context keywords
        'according to', 'based on', 'mentioned in', 'stated in',
        'document says', 'documentation states',

        # Understanding keywords
        'understand', 'clarify', 'elaborate', 'detail', 'overview',
        'summary', 'summarize',
    ]

    SQL_KEYWORDS = [
        # Aggregation keywords
        'how many', 'count', 'total', 'sum', 'average', 'avg', 'mean',
        'maximum', 'max', 'minimum', 'min', 'highest', 'lowest',

        # List/retrieval keywords
        'list all', 'show all', 'find all', 'get all', 'display all',
        'list', 'show', 'find', 'get', 'display',

        # Data-specific keywords
        'revenue', 'sales', 'orders', 'customers', 'products', 'order',
        'customer', 'product', 'price', 'cost', 'amount', 'quantity',

        # Time-based keywords
        'last', 'recent', 'past', 'previous', 'this month', 'this year',
        'today', 'yesterday', 'week', 'month', 'year',

        # Comparison keywords
        'more than', 'less than', 'greater than', 'top', 'bottom',
        'rank', 'ranking', 'best', 'worst',

        # Group/segment keywords
        'by segment', 'by category', 'by status', 'group by', 'per',
        'each', 'every',

        # Database-specific terms
        'database', 'table', 'record', 'row', 'data',
    ]

    @staticmethod
    def route(question:str) -> QueryType:

        question_lower = question.lower()

        has_hybrid_keyword = any(
            keyword in question_lower
            for keyword in QueryRouter.HYBRID_KEYWORDS
        )

        has_document_keyword = any(
            keyword in question_lower
            for keyword in QueryRouter.DOCUMENT_KEYWORDS
        )

        has_sql_keyword = any(
            keyword in question_lower
            for keyword in QueryRouter.SQL_KEYWORDS
        )

        if has_hybrid_keyword or (has_document_keyword and has_sql_keyword):
            return QueryType.HYBRID
        elif has_document_keyword:
            return QueryType.Documents
        elif has_sql_keyword:
            return QueryType.SQL
        else:
            return QueryType.Documents
        
    @staticmethod
    def get_routing_confidence(question: str) -> float:
        question_lower = question.lower()

        hybrid_matches = sum(
            1 for keyword in QueryRouter.HYBRID_KEYWORDS if keyword in question_lower
        )

        document_matches = sum(
            1 for keyword in QueryRouter.DOCUMENT_KEYWORDS if keyword in question_lower
        )
        
        sql_matches = sum(
            1 for keyword in QueryRouter.SQL_KEYWORDS if keyword in question_lower
        )

        total_matches = max(hybrid_matches+document_matches+sql_matches,1)
        sql_confidence = sql_matches/ total_matches
        doc_confidence = document_matches / total_matches
        hybrid_confidence = hybrid_matches / total_matches

        route_decision = QueryRouter.route(question)

        return {
            "question": question,
            "route": route_decision,
            "confidence_scores": {
                "sql": round(sql_confidence, 3),
                "documents": round(doc_confidence, 3),
                "hybrid": round(hybrid_confidence, 3)
            },
            "keyword_matches": {
                "sql_keywords": sql_matches,
                "document_keywords": document_matches,
                "hybrid_keywords": hybrid_matches
            }
        }
    
    @staticmethod
    def explanation(question: str):

        route = QueryRouter.route(question)
        confidence = QueryRouter.get_routing_confidence(question)

        explanation = f"Question routed to: {route}\n\n"
        explanation += f"Keyword matches:\n"
        explanation += f"- SQL keywords: {confidence['keyword_matches']['sql_keywords']}\n"
        explanation += f"- Document keywords: {confidence['keyword_matches']['document_keywords']}\n"
        explanation += f"- Hybrid keywords: {confidence['keyword_matches']['hybrid_keywords']}\n"
        explanation += f"Confidence scores:\n"
        
        
        if route=="SQL":
            explanation += "\nThis appears to be a data/analytics query about the database."
        elif route == "DOCUMENTS":
            explanation += "\nThis appears to be a knowledge/information query about documentation."
        else:
            explanation += "\nThis appears to require both data retrieval and contextual information."

        return explanation
