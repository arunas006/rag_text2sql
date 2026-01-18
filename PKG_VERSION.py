import importlib.metadata
packages = [
"fastapi",
"pydantic",
"pydantic-settings",
"python-multipart",
"llama-index-core",
"llama-index-llms-openai",
"llama-index-embeddings-openai",
"sqlalchemy",
"psycopg2-binary",
"pandas",
"numpy",
"python-dotenv",
"ipykernel",
"pytest",
"pytest-asyncio",
"httpx",
"uvicorn",
"qdrant-client",
"jsonpointer",
"jsonpatch",
"langchain-core",
"streamlit",

    ]
for pkg in packages:
    try:
        version = importlib.metadata.version(pkg)
        print(f"{pkg}=={version}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{pkg} (not installed)")