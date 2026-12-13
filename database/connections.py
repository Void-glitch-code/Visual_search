
import psycopg

from database.config import get_database_config


def get_connection():
    """Create and return a PostgreSQL database connection."""
    return psycopg.connect(**get_database_config())


if __name__ == "__main__":
    try:
        with get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT version();")
                version = cursor.fetchone()[0]

                cursor.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
                )
                vector_version = cursor.fetchone()

                print("Database connection successful!")
                print(f"PostgreSQL: {version.split(',')[0]}")
                print(
                    f"pgvector: {vector_version[0] if vector_version else 'Not installed'}"
                )

    except Exception as error:
        print(
    f"Database connection failed: {type(error).__name__}"
)
        
        
