
import sqlite3

DB_NAME = "documind_memory.db"


# ==========================================
# STEP 1: DATABASE CONNECTION
# ==========================================

def get_connection():

    return sqlite3.connect(DB_NAME)


# ==========================================
# STEP 2: CREATE CONVERSATIONS TABLE
# ==========================================

def initialize_database():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            session_id TEXT NOT NULL,

            role TEXT NOT NULL,

            content TEXT NOT NULL,

            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP

        )
    """)

    connection.commit()
    connection.close()


# ==========================================
# STEP 3: GET SESSION HISTORY
# ==========================================

def get_session_history(session_id):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT role, content
        FROM conversations
        WHERE session_id = ?
        ORDER BY id ASC
    """, (session_id,))

    rows = cursor.fetchall()

    connection.close()

    history = []

    for role, content in rows:

        history.append({
            "role": role,
            "content": content
        })

    return history


# ==========================================
# STEP 4: ADD USER AND ASSISTANT MESSAGES
# ==========================================

def add_message(session_id, user_message, ai_message):

    connection = get_connection()
    cursor = connection.cursor()

    try:

        cursor.execute("""
            INSERT INTO conversations
            (session_id, role, content)
            VALUES (?, ?, ?)
        """, (session_id, "user", user_message))

        cursor.execute("""
            INSERT INTO conversations
            (session_id, role, content)
            VALUES (?, ?, ?)
        """, (session_id, "assistant", ai_message))

        connection.commit()

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


# ==========================================
# STEP 5: GET CONVERSATION HISTORY
# ==========================================

def get_history(session_id):

    return get_session_history(session_id)


# ==========================================
# STEP 6: DELETE A SESSION'S HISTORY
# ==========================================

def delete_session_history(session_id):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        DELETE FROM conversations
        WHERE session_id = ?
    """, (session_id,))

    deleted_rows = cursor.rowcount

    connection.commit()
    connection.close()

    return deleted_rows


# ==========================================
# STEP 7: INITIALIZE DATABASE
# ==========================================

initialize_database()


print("DocuMind SQLite memory initialized successfully!")
