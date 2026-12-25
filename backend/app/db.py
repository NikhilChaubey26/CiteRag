
import os
import psycopg2
from urllib.parse import urlparse, unquote
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

def get_connection():
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL not found in .env file")

    url = urlparse(DATABASE_URL)

    return psycopg2.connect(
        host=url.hostname,
        port=url.port or 5432,
        database=url.path.lstrip("/"),
        user=unquote(url.username),
        password=unquote(url.password),
        cursor_factory=RealDictCursor
    )


def test_connection():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS count FROM documents")
            row = cur.fetchone()
            return row["count"]
