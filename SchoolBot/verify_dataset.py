import sys
import os

# Create dataset directory if it doesn't exist (it should, but safety first)
if not os.path.exists("dataset"):
    print("Dataset directory missing!")
    sys.exit(1)

# Import Bot to trigger the loading logic
try:
    from Bot import knowledge_base
except ImportError as e:
    print(f"Failed to import Bot: {e}")
    sys.exit(1)

# Check for specific generated intents
found_teacher = False
found_subject = False
found_list_teacher = False
found_list_subject = False

print(f"Total intents in knowledge_base: {len(knowledge_base['intents'])}")

for intent in knowledge_base['intents']:
    if intent['tag'] == 'teacher_mr._smith':
        found_teacher = True
        print("Found intent: teacher_mr._smith")
    if intent['tag'] == 'subject_mathematics':
        found_subject = True
        print("Found intent: subject_mathematics")
    if intent['tag'] == 'list_teachers':
        found_list_teacher = True
        print("Found intent: list_teachers")
        if "tell me about the teachers" in intent['patterns']:
            print("Found pattern: tell me about the teachers")
        else:
            print("MISSING PATTERN: tell me about the teachers")
        print(f"Response: {intent['responses'][0]}")
    if intent['tag'] == 'list_subjects':
        found_list_subject = True
        print("Found intent: list_subjects")
        print(f"Response: {intent['responses'][0]}")


if found_teacher and found_subject and found_list_teacher and found_list_subject:
    print("SUCCESS: CSV data loaded correctly as intents (including Lists).")
else:
    print("FAILURE: CSV data NOT fully loaded.")
    if not found_teacher: print("- Missing teacher intent")
    if not found_subject: print("- Missing subject intent")
    if not found_list_teacher: print("- Missing list_teachers intent")
    if not found_list_subject: print("- Missing list_subjects intent")
