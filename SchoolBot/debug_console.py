
import sys
import os

# Ensure we can import Bot
sys.path.append(os.getcwd())

try:
    from Bot import get_bot_response, knowledge_base
except ImportError as e:
    print(f"Error importing Bot: {e}")
    sys.exit(1)

# Test cases
test_inputs = [
    "tell me about teachers",
    "teacher",
    "grade",
    "hello"
]

print("--- DEBUGGING START ---")
print(f"Total intents: {len(knowledge_base['intents'])}")

# Check if list_teachers is in KB
found = False
for i in knowledge_base['intents']:
    if i['tag'] == 'list_teachers':
        found = True
        break
print(f"'list_teachers' intent in KB: {found}")

# Run queries
for text in test_inputs:
    print(f"\nQuery: '{text}'")
    try:
        response = get_bot_response(text)
        print(f"Response: '{response}'")
        if not response:
            print("!!! EMPTY RESPONSE DETECTED !!!")
    except Exception as e:
        print(f"Exception during generating response: {e}")

print("\n--- DEBUGGING END ---")
