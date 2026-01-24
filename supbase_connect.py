import os
import psycopg2
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in environment variables")

try:
    conn=psycopg2.connect(DATABASE_URL)
    cursor = conn.cursor()
    cursor.execute("SELECT NOW();")
    print("✅ Connected. Time:", cursor.fetchone()[0])
    print("Connected to the database successfully")
    cursor.close()
    conn.close()
except Exception as e:
    print("Error connecting to the database:", e)
