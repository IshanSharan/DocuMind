
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from memory import get_history, add_message

# STEP 1: Load environment variables
load_dotenv()

# STEP 2: Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# STEP 3: Create session
session_id = "user_1"


# STEP 4: Chat function
def chat(user_input):

    # Get previous conversation
    history = get_history(session_id)

    # Convert history into text
    conversation = ""

    for message in history:
        conversation += (
            f"{message['role']}: {message['content']}\n"
        )

    # STEP 5: Create prompt
    prompt = f"""
You are DocuMind, a helpful conversational AI assistant.

Instructions:
1. Use conversation history to understand follow-up questions.
2. Answer the latest question clearly and completely.
3. Never merge previous answers into the current answer.
4. Do not repeat or modify previous messages.
5. If the question is ambiguous, ask for clarification.
6. Return only the answer, without unnecessary phrases.

Conversation History:
{conversation}

Current Question:
{user_input}

Answer:
"""

    # STEP 6: Generate response
    response = llm.invoke(prompt)

    answer = response.text.strip()

    # STEP 7: Save conversation automatically
    add_message(
        session_id,
        user_input,
        answer
    )

    return answer


# STEP 8: Interactive chatbot
print("\n========== DOCUMIND CHATBOT ==========")
print("Type 'exit' to quit.\n")

while True:

    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        print("DocuMind: Goodbye!")
        break

    if not user_input:
        continue

    try:
        answer = chat(user_input)
        print("\nDocuMind:", answer)
        print()

    except Exception as e:
        print("\nError:", str(e))
