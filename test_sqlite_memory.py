
from memory import add_message, get_history

session_id = "user_1"

add_message(
    session_id,
    "What is Artificial Intelligence?",
    "AI is a field of computer science."
)

history = get_history(session_id)

for message in history:
    print(message["role"], ":", message["content"])


print("\nUser 2 history:")

history = get_history("user_2")

print(history)