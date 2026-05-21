import psycopg
from src.config import settings

def get_conn():
    return psycopg.connect(settings.postgres_dsn)

def save_message(user_id: str, session_id: str, role: str, content: str) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (user_id, session_id, role, content)
            VALUES (%s, %s, %s, %s)
            """,
            (user_id, session_id, role, content),
        )
        conn.commit()

def get_history(user_id: str, limit: int = 20) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT role, content, created_at
            FROM chat_messages
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (user_id, limit),
        ).fetchall()
    return [{"role": r[0], "content": r[1], "created_at": str(r[2])} for r in reversed(rows)]

def create_table() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id          BIGSERIAL PRIMARY KEY,
                user_id     TEXT NOT NULL,
                session_id  TEXT NOT NULL,
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                created_at  TIMESTAMPTZ DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS idx_chat_user_time
                ON chat_messages (user_id, created_at DESC);
            """
        )
        conn.commit()
