
import sqlite3
import uuid

DB_NAME = "documind_memory.db"


# ==========================================
# STEP 1: DATABASE CONNECTION
# ==========================================

def get_connection():

    return sqlite3.connect(DB_NAME)


# ==========================================
# STEP 2: CREATE DATABASE TABLES
# ==========================================

def initialize_database():

    connection = get_connection()
    cursor = connection.cursor()

    # Table 1: Store conversation messages
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            session_id TEXT NOT NULL,

            role TEXT NOT NULL,

            content TEXT NOT NULL,

            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP

        )
    """)

    # Table 2: Store chat session information
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (

            session_id TEXT PRIMARY KEY,

            title TEXT NOT NULL,

            created_at DATETIME DEFAULT CURRENT_TIMESTAMP

        )
    """)

    connection.commit()
    connection.close()


# ==========================================
# STEP 3: CREATE A NEW CHAT SESSION
# ==========================================

def create_session(title="New Chat"):

    session_id = str(uuid.uuid4())

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO chat_sessions (session_id, title)
        VALUES (?, ?)
    """, (session_id, title))

    connection.commit()
    connection.close()

    return session_id


# ==========================================
# STEP 4: GET SESSION HISTORY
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
# STEP 5: ADD USER AND ASSISTANT MESSAGES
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
# STEP 6: GET CONVERSATION HISTORY
# ==========================================

def get_history(session_id):

    return get_session_history(session_id)


# ==========================================
# STEP 7: DELETE A SESSION'S HISTORY
# ==========================================

def delete_session_history(session_id):

    connection = get_connection()
    cursor = connection.cursor()

    try:

        cursor.execute("""
            DELETE FROM conversations
            WHERE session_id = ?
        """, (session_id,))

        deleted_rows = cursor.rowcount

        cursor.execute("""
            DELETE FROM chat_sessions
            WHERE session_id = ?
        """, (session_id,))

        connection.commit()

        return deleted_rows

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


# ==========================================
# STEP 8: GET ALL CHAT SESSIONS
# ==========================================

def get_all_sessions():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT session_id, title, created_at
        FROM chat_sessions
        ORDER BY created_at DESC
    """)

    rows = cursor.fetchall()

    connection.close()

    sessions = []

    for session_id, title, created_at in rows:

        sessions.append({
            "session_id": session_id,
            "title": title,
            "created_at": created_at
        })

    return sessions


# ==========================================
# STEP 9: UPDATE CHAT SESSION TITLE
# ==========================================

def update_session_title(session_id, title):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        UPDATE chat_sessions
        SET title = ?
        WHERE session_id = ?
    """, (title, session_id))

    connection.commit()
    connection.close()


# ==========================================
# STEP 10: INITIALIZE DATABASE
# ==========================================

initialize_database()

print("DocuMind SQLite memory initialized successfully!")
