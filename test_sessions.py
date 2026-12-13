
from memory import (
    create_session,
    add_message,
    get_history,
    get_all_sessions
)


# ==========================================
# STEP 1: CREATE TWO INDEPENDENT CHATS
# ==========================================

session1 = create_session("AI Discussion")
session2 = create_session("Python Discussion")


# ==========================================
# STEP 2: ADD MESSAGES TO EACH CHAT
# ==========================================

add_message(
    session1,
    "What is Artificial Intelligence?",
    "AI is a field of computer science."
)

add_message(
    session2,
    "What is Python?",
    "Python is a programming language."
)


# ==========================================
# STEP 3: RETRIEVE CHAT HISTORIES
# ==========================================

print("\n========== CHAT 1 ==========")

print("Session ID:", session1)

for message in get_history(session1):
    print(message["role"], ":", message["content"])


print("\n========== CHAT 2 ==========")

print("Session ID:", session2)

for message in get_history(session2):
    print(message["role"], ":", message["content"])


# ==========================================
# STEP 4: DISPLAY ALL PREVIOUS CHATS
# ==========================================

print("\n========== ALL CHAT SESSIONS ==========")

sessions = get_all_sessions()
from memory import (
    create_session,
    add_message,
    get_history,
    get_all_sessions,
    update_session_title
)


# ==========================================
# STEP 1: CREATE A NEW CHAT SESSION
# ==========================================

session1 = create_session()

print("\nNew Session Created:", session1)


# ==========================================
# STEP 2: ADD USER AND AI MESSAGES
# ==========================================

user_question = "What is Artificial Intelligence?"

ai_answer = "AI is a field of computer science."

add_message(
    session1,
    user_question,
    ai_answer
)


# ==========================================
# STEP 3: UPDATE CHAT TITLE
# ==========================================

update_session_title(
    session1,
    user_question[:50]
)


# ==========================================
# STEP 4: DISPLAY CHAT HISTORY
# ==========================================

print("\n========== CHAT HISTORY ==========")

history = get_history(session1)

for message in history:

    print(message["role"], ":", message["content"])


# ==========================================
# STEP 5: DISPLAY ALL CHAT SESSIONS
# ==========================================

print("\n========== ALL CHAT SESSIONS ==========")

sessions = get_all_sessions()

for session in sessions:

    print("\nTitle:", session["title"])
    print("Session ID:", session["session_id"])
    print("Created At:", session["created_at"])


# ==========================================
# STEP 6: VERIFY UPDATED TITLE
# ==========================================

print("\n========== TITLE VERIFICATION ==========")

for session in sessions:

    if session["session_id"] == session1:

        print("Expected Title:", user_question[:50])
        print("Actual Title:", session["title"])

        if session["title"] == user_question[:50]:
            print("Title updated successfully!")
        else:
            print("Title update failed!")

for session in sessions:

    print("\nTitle:", session["title"])
    print("Session ID:", session["session_id"])
    print("Created At:", session["created_at"])
