import importlib.metadata
packages = [
"fastapi",
"pydantic",
"pydantic-settings",
"python-multipart",

# Document Processing
"docling",            # Advanced PDF parsing with layout analysis
"docling-core",       # Chunking infrastructure
"semchunk",           # Semantic text splitting (used by HybridChunker)
"unstructured", # Keep as fallback for edge cases
"pdfminer.six",  # Pin compatible version for unstructured
"python-magic",  # For file type detection (uses system libmagic on macOS)
"pillow",  # Image processing for document parsing

# Embeddings & Vector DB
"openai",
"pinecone",
"tiktoken",

# Text-to-SQL
"vanna",
"sqlalchemy",
"psycopg2-binary",
"faker",

# Evaluation & Monitoring
"ragas",
"datasets",
"opik",

# Utilities
"python-dotenv",
"httpx",

# Caching
"numpy",  # Efficient binary storage of embeddings

# AWS Services (for S3 storage backend)
"boto3",  # AWS SDK for S3 storage

# Development
"pytest",
"pytest-asyncio",
"black",
"ruff",
"moto",  # Mock AWS S3 for testing
"ipykernel",  # For Jupyter notebooks
"mangum",  # ASGI adapter for AWS Lambda
"upstash-redis",  # Upstash Redis client

    ]
for pkg in packages:
    try:
        version = importlib.metadata.version(pkg)
        print(f"{pkg}=={version}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{pkg} (not installed)")