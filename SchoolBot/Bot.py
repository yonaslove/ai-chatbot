import warnings
import sys
sys.stdout.reconfigure(line_buffering=True)
from flask import Flask, render_template, request, jsonify, session
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import nltk
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import re
import os
from datetime import datetime, timedelta
import uuid
from spellchecker import SpellChecker
from textblob import TextBlob
from deep_translator import GoogleTranslator as Translator
from langdetect import detect
from apscheduler.schedulers.background import BackgroundScheduler
from datetime import date
import json
import csv

app = Flask(__name__)
app.secret_key = 'a_very_secret_and_random_string' # IMPORTANT: Change this!
warnings.filterwarnings("ignore", category=UserWarning, module='sklearn.feature_extraction.text')

translator = Translator(source='auto', target='en')
scheduler = BackgroundScheduler()
scheduler.start()
user_reminders = {}
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/wordnet')
    NLTK_DATA_READY = True
except LookupError:
    print("Downloading required NLTK data (one-time setup)...")
    nltk.download('punkt')
    nltk.download('wordnet')
    NLTK_DATA_READY = True
    print("NLTK data downloaded.")


def get_current_time():
    try:
        response = requests.get("http://worldtimeapi.org/api/timezone/Etc/UTC.json")
        if response.status_code == 200:
            data = response.json()
            current_time = data['datetime'].split('.')[0].replace('T', ' at ')
            return f"The current UTC time is {current_time}."
        return "I'm having trouble checking the time right now."
    except requests.exceptions.RequestException:
        return "I'm having trouble checking the time right now."

def tokenize_and_lemmatize(text):
    """Tokenizes and lemmatizes text for NLP processing."""
    lemmatizer = nltk.stem.WordNetLemmatizer()
    tokens = nltk.word_tokenize(text.lower())
    lemmas = [lemmatizer.lemmatize(token) for token in tokens if token.isalnum()]
    return lemmas

def correct_typos(text):
    """Corrects spelling mistakes in a given text string."""
    spell = SpellChecker()
    misspelled = spell.unknown(text.split())
    corrected_text = [spell.correction(word) if word in misspelled else word for word in text.split()]
    return " ".join(corrected_text)

def check_reminders():
    """Scheduled job to check for and trigger proactive reminders."""
    now = datetime.now()
    for session_id, reminders in list(user_reminders.items()):
        for reminder_id, reminder_data in list(reminders.items()):
            if now >= reminder_data['time']:
                print(f"Proactive Reminder triggered: {reminder_data['text']}")
                if 'proactive_messages' not in globals():
                    globals()['proactive_messages'] = {}
                globals()['proactive_messages'][session_id] = f"🔔 Proactive Reminder: {reminder_data['text']}"
                del user_reminders[session_id][reminder_id]

scheduler.add_job(func=check_reminders, trigger="interval", minutes=1, id='reminder_job')

# --- Knowledge Base ---
knowledge_base = {
    "intents": [
        # --- Core Conversational Intents ---
        {
            "tag": "greeting",
            "patterns": ["Hi", "Hello", "Hey", "Good day", "Good morning"],
            "responses": [
                "Hello! How can I help you today?", 
                "Hi there! Welcome to SchoolBot. What's your question?", 
                "Hey! Ready to tackle your school projects? What do you need?",
                "Good day! I'm here to assist you."
            ] 
        },
        {
            "tag": "goodbye",
            "patterns": ["Bye", "See you later", "Goodbye", "thanks bye"],
            "responses": ["Goodbye! Have a great day.", "See you later!", "Bye!"]
        },
        {
            "tag": "thanks",
            "patterns": ["Thanks", "Thank you", "That's helpful", "cool thanks"],
            "responses": ["You're welcome!", "Happy to help!", "Anytime!"]
        },
        {
            "tag": "current_time",
            "patterns": ["what time is it?", "current time", "tell me the time"],
            "responses": []  # Handled by function in main app
        },
        {
            "tag": "history",
            "patterns": ["show me my history", "chat history", "conversation history", "what did we talk about"],
            "responses": ["You can view your chat history by clicking the history button at the bottom of the chat window."]
        },
        {
            "tag": "bot_languages",
            "patterns": ["what languages do you speak", "can you speak spanish", "do you know french", "speak german", "speak italian", "language support", "what spoken languages do you know"],
            "responses": ["I can understand and speak multiple languages like Spanish, French, and Chinese via translation! Use the language dropdown to switch, or just type in your language."]
        },
        {
            "tag": "bot_tech_stack",
            "patterns": ["what language are you written in?", "learn language for chatbot", "what is your code", "programming language", "how were you built", "learn language the chatbot ai"],
            "responses": ["I am built using Python (Flask) for the backend and HTML/JS for the frontend. If you want to learn how to build me, check the 'Bot.py' file!"]
        },
        {
            "tag": "how_to_teach",
            "patterns": ["how do i teach you", "add new data", "update knowledge base", "add more info", "train the bot"],
            "responses": ["To teach me new things, you can add data to the 'dataset/' folder (like Teachers.csv) or update 'intents.json' with new patterns and responses."]
        },

        # --- Academic & Coursework ---
        {
            "tag": "homework",
            "patterns": ["What is the homework for math?", "When is the science project due?", "Do we have homework tonight?", "assignments due"],
            "responses": ["You can find all homework assignments posted on Google Classroom. Please check your class page there.", "For specific due dates, please refer to the syllabus or ask your teacher directly."]
        },
        {
            "tag": "schedule",
            "patterns": ["What time does school start?", "When is lunch?", "What class do I have next?", "school timings", "tell me about schedule", "general schedule", "daily schedule", "class schedule"],
            "responses": ["School starts at 8:30 AM. Lunch is from 12:00 PM to 12:45 PM. For your personal schedule, please check the student portal."]
        },
        {
            "tag": "grades",
            "patterns": ["What are my grades?", "show my report card", "how did i do on the test", "check my marks"],
            "responses": ["For your privacy and security, please check your grades by logging into the student portal.", "Grade information is available on the school's official student portal. Please log in to view them."]
        },
        {
            "tag": "exams",
            "patterns": ["When is the next exam?", "exam schedule", "finals dates", "midterm timetable"],
            "responses": ["Exam schedules are posted on the student portal. Make sure to check your course page for specific dates.", "Final exam dates are available on the university academic calendar."]
        },
        {
            "tag": "library_help",
            "patterns": ["How do I find journal articles?", "I need help with research", "Accessing academic databases", "Where can I find ebooks?", "How do I cite sources?"],
            "responses": [
                "You can access academic databases like JSTOR, ScienceDirect, and IEEE Xplore through the university library portal.",
                "For ebooks, check the online library catalog. Many books are available in PDF or ePub formats.",
                "When writing research papers, always cite sources using APA or MLA style. The library has a citation guide available online.",
                "If you need help with literature review, visit the library research help desk or schedule a session with a research librarian."
            ]
        },
        {
            "tag": "school_info",
            "patterns": ["tell me about the school", "school information", "info about school", "give me information about school", "general school info", "education", "tell me about education"],
            "responses": ["Our school is dedicated to providing high-quality education. You can find more details on our official website or ask me about specific topics like clubs, grades, or schedules."]
        },
        {
            "tag": "website_url",
            "patterns": ["what is the school website?", "website link", "how to enter in school website", "school url", "visit website", "online portal link"],
            "responses": ["You can visit our official website at https://www.university.edu. The student portal is accessible at https://portal.university.edu."]
        },
        {
            "tag": "library_info", 
            "patterns": ["library hours", "where is the library", "library desk information", "library help desk", "library info", "tell me about the library"],
            "responses": ["The library is open from 8:00 AM to 5:00 PM. The help desk is located at the entrance for any research or account assistance."]        },

        # --- University Life ---
        {
            "tag": "cafeteria",
            "patterns": ["What's for lunch today?", "What is the cafeteria menu?", "Is pizza served today?", "food menu"],
            "responses": ["Today's lunch menu is: Grilled Chicken Sandwich, Salad, and Fruit. You can find the full weekly menu on the school website."]
        },
        {
            "tag": "clubs",
            "patterns": ["How do I join a club?", "what clubs are there", "debate club sign up", "after school activities"],
            "responses": ["A list of all available clubs and their sign-up forms is on the school website under the 'Student Life' section.", "Club fair is next Wednesday! You can talk to club leaders then. For a list now, check the student portal."]
        },
        {
            "tag": "sports",
            "patterns": ["When is the next football game?", "How do I join the basketball team?", "Sports schedule", "tryout dates"],
            "responses": ["The next football game is this Friday at 7:00 PM. For information on joining sports teams, please visit the athletics office or check the school website for tryout schedules."]
        },
        {
            "tag": "bus_info",
            "patterns": ["what time does the bus arrive?", "when is the late bus?", "bus schedule", "which bus do I take?"],
            "responses": ["The school's bus schedule is available on the student portal.", "For specific bus times and routes, please contact the transportation department at 555-876-5309."]
        },
        {
            "tag": "housing",
            "patterns": ["How do I apply for dorms?", "Dorm rules", "On-campus housing", "Roommates", "Housing application"],
            "responses": ["You can apply for on-campus housing through the student housing portal. Make sure to check deadlines.", "For roommate requests or room changes, contact the housing office at housing@university.edu."]
        },
        {
            "tag": "campus_safety",
            "patterns": ["Is the campus safe?", "Emergency numbers", "Report suspicious activity", "Security help"],
            "responses": ["For emergencies, call campus security at 555-911-0000.", "Campus security is available 24/7 and you can also use the blue emergency phones around campus."]
        },
        {
            "tag": "student_id",
            "patterns": ["How do I get a student ID?", "Lost ID card", "ID replacement", "Campus card"],
            "responses": ["You can request a student ID card at the student services office. Replacement cards may have a small fee.", "Your ID card also works for library access, cafeteria payments, and campus events."]
        },
        {
            "tag": "mental_health",
            "patterns": ["I feel stressed", "Need mental health support", "Counseling services", "Depression help", "Anxiety help"],
            "responses": ["The university counseling center is available for all students. Email counseling@university.edu to schedule an appointment.", "If you need immediate help, call the mental health hotline at 555-101-HELP."]
        },
        {
            "tag": "study_tips",
            "patterns": ["How do I study effectively?", "Exam preparation tips", "Time management for students", "Study hacks"],
            "responses": ["Break study sessions into 25-30 minute intervals (Pomodoro technique).", "Use active recall and spaced repetition to improve memory retention.", "Form study groups with classmates to review material together."]
        },
        {
            "tag": "online_platforms",
            "patterns": ["How do I access Moodle?", "Online learning platform help", "Submit assignments online", "Blackboard login"],
            "responses": ["Login to the student portal and select your course to access the online learning platform.", "For technical issues with Moodle or Blackboard, contact the IT help desk."]
        },

        # --- Student Support ---
        {
            "tag": "it_support",
            "patterns": ["my laptop is broken", "i cant connect to wifi", "password reset", "computer not working", "it help", "what is the wifi password"],
            "responses": ["For IT support, please visit the IT Help Desk in the library, or email IT-support@schoolmail.edu.", "The school Wi-Fi password is 'SchoolRocks123'. For other issues, fill out a support ticket on the school portal."]
        },
        {
            "tag": "counselor",
            "patterns": ["I need to talk to a counselor", "How do I make an appointment with the counselor?", "Counselor contact", "mental health support"],
            "responses": ["You can make an appointment with the school counselor by emailing counselor@schoolmail.edu or by stopping by the main office. They are available to talk about anything."]
        },
        {
            "tag": "bullying_report",
            "patterns": ["I want to report bullying", "someone is being mean to me", "how to report a bully", "safety concern"],
            "responses": ["Your safety is our priority. Report anonymously on the school website or speak with a trusted teacher or counselor.", "Please report any bullying incidents to a counselor or administrator immediately. There is also an anonymous tip line at 555-789-1011."]
        },
        {
            "tag": "absence",
            "patterns": ["How do I report an absence?", "My child is sick today", "Report absence", "call in sick"],
            "responses": ["To report an absence, please call the attendance line at 555-123-4567 or email attendance@schoolmail.edu before 9:00 AM."]
        },
        {
            "tag": "parent_teacher_communication",
            "patterns": ["how to contact a teacher", "schedule a meeting with my son's teacher", "parent teacher conference", "email teacher"],
            "responses": ["You can find teacher contact information on the school's website directory. To schedule a meeting, please email the teacher directly.", "Parent-teacher conference sign-ups are done through the online portal."]
        },
        {
            "tag": "teacher_admin",
            "patterns": ["how to book a room", "reserve the computer lab", "order supplies", "staff meeting schedule"],
            "responses": ["You can book rooms and order supplies through the internal staff portal, under 'Resources'.", "The weekly staff meeting is every Tuesday at 3:15 PM in the main conference room."]
        },

        {
            "tag": "career_support",
            "patterns": ["How do I find internships?", "Career advice", "Job opportunities on campus", "Resume help", "Interview preparation", "Career counseling"],
            "responses": [
                "You can find internships and job postings on the university career portal.",
                "The career center offers resume and cover letter review services.",
                "Attend the next career fair to meet employers and explore opportunities.",
                "For interview preparation, the career center provides mock interviews and workshops."
            ]
        },
        {
            "tag": "financial_support",
            "patterns": ["How do I apply for scholarships?", "Tuition fees", "Financial aid", "Payment deadlines", "Student loans"],
            "responses": [
                "Scholarship applications are available on the student finance portal.",
                "Tuition payment deadlines and details are listed on the university finance page.",
                "For financial aid or student loans, contact the student finance office at finance@university.edu."
            ]
        },
        {
            "tag": "labs",
            "patterns": ["How do I book a lab?", "Science lab schedule", "Chemistry lab timings", "Computer lab reservation", "book a lab"],
            "responses": ["Lab bookings can be made through the student portal. Check each lab's availability and safety guidelines before visiting.", "Some labs require a supervisor present. Make sure to follow the instructions on the lab portal."]
        },

        {
            "tag": "lost_and_found",
            "patterns": ["I lost my wallet", "I found a phone", "I lost my keys", "has anyone turned in a jacket", "what do I do if I find something"],
            "responses": ["Report lost/found items to the main office. Check the lost and found box near the library.", "For valuable items like wallets or phones, report them immediately to a teacher or the front office."]
        },
        {
            "tag": "school_events",
            "patterns": ["when is the next school holiday", "parent teacher association meeting", "school calendar", "upcoming events"],
            "responses": ["The school calendar is available on the main page of the school website. The next holiday is on Monday, October 9th."]
        },
        {
            "tag": "school_holidays",
            "patterns": ["When is winter break?", "What are the school holidays?", "Is there a long weekend soon?"],
            "responses": ["You can find the full list of school holidays on the school's official calendar page.", "Major holidays: Winter Break (Dec 25-Jan 5), Spring Break (Mar 15-19), Summer Break (Jun 10-Aug 20)."]
        },
        {
            "tag": "subscription_management",
            "patterns": ["How do I cancel my subscription?", "Colab paid products - Cancel contracts here", "I want to cancel my plan", "How to stop colab pro payment", "manage my subscription", "cancel contract"],
            "responses": ["To manage your subscription, visit 'Manage your subscription' page in your Google Account settings. From there, you can cancel or change your plan."]
        },
        {
            "tag": "fallback",
            "patterns": [],
            "responses": ["I'm sorry, I don't understand that. Can you rephrase?", "I'm not sure how to help with that. Try asking about homework, schedules, IT support, or teacher contact."]
        }
    ]
}

def load_kaggle_dataset(filepath="intents.json"):
    """Loads external dataset from a JSON file."""
    try:
        # Construct absolute path relative to the script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        abs_filepath = os.path.join(script_dir, filepath)
        
        if not os.path.exists(abs_filepath):
             print(f"Dataset file {abs_filepath} not found. Using default knowledge base.")
             return []

        with open(abs_filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        new_intents = []
        for item in data.get('intents', []):
            new_intents.append({
                "tag": item.get('intent'),
                "patterns": item.get('text', []),
                "responses": item.get('responses', [])
            })
        print(f"Successfully loaded {len(new_intents)} intents from {filepath}")
        return new_intents
    except Exception as e:
        print(f"Error loading external dataset: {e}")
        return []

def load_csv_data():
    """Loads CSV data from dataset/ folder and converts to intents."""
    generated_intents = []
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(script_dir, "dataset")

    if not os.path.exists(dataset_dir):
        print("Dataset directory not found.")
        return []

    # Process Teachers.csv
    teachers_file = os.path.join(dataset_dir, "Teachers.csv")
    all_teachers = []
    if os.path.exists(teachers_file):
        try:
            with open(teachers_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    name = (row.get('Name') or '').strip()
                    subject = (row.get('AssociatedSubjects') or '').strip()
                    if name and subject:
                        all_teachers.append(f"{name} ({subject})")
                        generated_intents.append({
                            "tag": f"teacher_{name.replace(' ', '_').lower()}",
                            "patterns": [f"Who teaches {subject}?", f"Who is the {subject} teacher?", f"Tell me about {name}", f"What does {name} teach?", f"Info on {name}"],
                            "responses": [f"{name} teaches {subject}. You can contact them at {row.get('ContactDetails')}."]
                        })
            print(f"Loaded {len(generated_intents)} intents from Teachers.csv")
            
            # Add summary intent for teachers
            if all_teachers:
                teacher_list = ", ".join(all_teachers)
                generated_intents.append({
                    "tag": "list_teachers",
                    "patterns": ["tell me teachers", "list teachers", "who works here?", "show me the staff", "teacher list", "who are the teachers", "tell me the teacher", "tell me teacher", "tell me about the teachers", "tell me about teachers"],
                    "responses": [f"We have the following teachers: {teacher_list}."]
                })
                
        except Exception as e:
            print(f"Error loading Teachers.csv: {e}")

    # Process Subjects.csv
    subjects_file = os.path.join(dataset_dir, "Subjects.csv")
    all_subjects = []
    if os.path.exists(subjects_file):
        try:
            with open(subjects_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    subject = (row.get('SubjectName') or '').strip()
                    if subject:
                        all_subjects.append(subject)
                        generated_intents.append({
                            "tag": f"subject_{subject.replace(' ', '_').lower()}",
                            "patterns": [f"Is {subject} available?", f"Do you offer {subject}?", f"Tell me about {subject}"],
                            "responses": [f"Yes, we offer {subject} as part of our curriculum."]
                        })
            print(f"Loaded {len(all_subjects)} subjects from Subjects.csv")
            
            # Add summary intent for subjects
            if all_subjects:
                subject_list = ", ".join(all_subjects)
                generated_intents.append({
                    "tag": "list_subjects",
                    "patterns": ["what subjects do you have?", "list courses", "available classes", "list subjects", "show me subjects", "tell me about subject", "tell me about subjects"],
                    "responses": [f"We offer the following subjects: {subject_list}."]
                })
                
        except Exception as e:
            print(f"Error loading Subjects.csv: {e}")
            
    return generated_intents

# Load and merge external intents
external_intents = load_kaggle_dataset()
csv_intents = load_csv_data()
knowledge_base['intents'].extend(external_intents)
knowledge_base['intents'].extend(csv_intents)


corpus, tags = [], []
for intent in knowledge_base['intents']:
    for pattern in intent['patterns']:
        corpus.append(pattern)
        tags.append(intent['tag'])

custom_stop_words = list(ENGLISH_STOP_WORDS) + ['tell', 'say', 'ask', 'know', 'want']
vectorizer = TfidfVectorizer(tokenizer=tokenize_and_lemmatize, stop_words=custom_stop_words)
tfidf_matrix = vectorizer.fit_transform(corpus)

def get_bot_response(user_input, user_lang='en', session_id=None):
    if 'history' not in session:
        session['history'] = []
    session['history'].append({'user': user_input})
    session['history'] = session['history'][-5:]

    user_input_en = user_input
    detected_lang = 'en'

    if user_lang == 'auto':
        try:
            detected_lang = detect(user_input)
            print(f"Detected language: {detected_lang}")
            user_input_en = Translator(source=detected_lang, target='en').translate(user_input)
            if not user_input_en:
                user_input_en = user_input
        except Exception as e:
            print(f"Language detection/translation error: {e}")
            detected_lang = 'en' # Default to English on error
            user_input_en = user_input
    elif user_lang != 'en':
        try:
            user_input_en = Translator(source=user_lang, target='en').translate(user_input)
            if not user_input_en:
                 user_input_en = user_input
            detected_lang = user_lang
        except Exception as e:
            print(f"Translation error: {e}")
            user_input_en = user_input

    print(f"DEBUG: Processing input: {user_input}")
    try:
        user_input_en = correct_typos(user_input_en)
    except Exception as e:
         print(f"Error in correct_typos: {e}")

    # Sentiment detection
    try:
        blob = TextBlob(user_input_en)
        is_negative = blob.sentiment.polarity < -0.3
    except Exception as e:
        print(f"Error in TextBlob: {e}")
        is_negative = False

    # Find most similar intent
    try:
        user_tfidf = vectorizer.transform([user_input_en])
        similarities = cosine_similarity(user_tfidf, tfidf_matrix)
        most_similar_idx = np.argmax(similarities)
        max_similarity = similarities[0, most_similar_idx]
        print(f"DEBUG: Max similarity: {max_similarity} for tag: {tags[most_similar_idx]}")
        
        tag = "fallback"
        if max_similarity > 0.5:
            tag = tags[most_similar_idx]

        # --- Context Handling ---
        # 1. Check if input is a generic follow-up
        is_generic_followup = user_input_en.lower().strip() in ["how", "how?", "how in", "why", "why?", "where", "where?", "when", "when?"]
        
        # 2. Retrieve last intent
        last_intent = session.get('last_intent')
        print(f"DEBUG: Last intent was: {last_intent}, is_generic={is_generic_followup}")

        # 3. Resolve context
        if is_generic_followup and last_intent:
            if last_intent == 'grades' and ('how' in user_input_en.lower() or 'where' in user_input_en.lower()):
                tag = "how_to_check_grades" 
            elif last_intent == 'website_url' and ('how' in user_input_en.lower()):
                 tag = "website_url"
            elif last_intent == 'clubs' and ('where' in user_input_en.lower() or 'how' in user_input_en.lower()):
                 tag = "clubs"
            elif last_intent == 'schedule' and ('how' in user_input_en.lower()):
                 tag = "schedule"

        # 4. Save current intent (if not fallback/generic)
        if tag != "fallback" and not is_generic_followup:
            session['last_intent'] = tag
        # ------------------------

    except Exception as e:
        print(f"Error in matching: {e}")
        tag = "fallback"

    # Generate response
    response_text_en = ""
    print(f"DEBUG: Selected tag: {tag}")
    
    # Handle virtual intents for context
    if tag == "how_to_check_grades":
        response_text_en = "To check your grades: 1. Go to the student portal (https://portal.university.edu). 2. Log in with your Student ID. 3. Click on 'My Grades'."
    else:
        for intent in knowledge_base['intents']:
            if intent['tag'] == tag:
                print(f"DEBUG: Matched intent in KB: {tag}")
                if tag == 'current_time':
                    response_text_en = get_current_time()
                elif tag == 'set_reminder':
                    match = re.search(r'remind me to (.*) in (\d+) minutes?', user_input_en.lower())
                    if match:
                        task = match.group(1)
                        minutes = int(match.group(2))
                        reminder_time = datetime.now() + timedelta(minutes=minutes)
                        if session_id not in user_reminders: user_reminders[session_id] = {}
                        reminder_id = f"{task}_{reminder_time.timestamp()}"
                        user_reminders[session_id][reminder_id] = {'text': task, 'time': reminder_time}
                        response_text_en = f"Okay, I'll remind you to '{task}' in {minutes} minutes."
                    else:
                        response_text_en = "I can set a reminder. Try saying: 'Remind me to study for my test in 30 minutes'."
                else:
                    response_text_en = random.choice(intent['responses'])
                break
    
    print(f"DEBUG: Final response_text_en: '{response_text_en}'")
    response_text = response_text_en
    if detected_lang != 'en' and response_text_en:
        try:
            translated_text = Translator(source='en', target=detected_lang).translate(response_text_en)
            if translated_text:
                response_text = translated_text
            else:
                print("Warning: Translation returned empty string. Using English response.")
        except Exception as e:
            print(f"Translation error: {e}")
            response_text = response_text_en

    if is_negative:
        response_text = "I'm sorry to hear you're feeling this way. " + response_text

    session['history'].append({'bot': response_text})
    session['history'] = session['history'][-5:]

    return response_text

# ------------------------
# Flask Routes
# ------------------------
@app.route('/')
def home():
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    return render_template('index.html')

@app.route('/status', methods=['GET', 'HEAD'])
def status():
    return jsonify({"status": "connected"})

@app.route('/get', methods=['POST'])
def get_response():
    try:
        session_id = session.get('session_id', str(uuid.uuid4()))
        session['session_id'] = session_id

        user_message = request.form.get('msg', '')
        user_lang = request.form.get('lang', 'en')

        if 'proactive_messages' in globals() and session_id in globals()['proactive_messages']:
            proactive_response = globals()['proactive_messages'][session_id]
            del globals()['proactive_messages'][session_id]
            return jsonify({"response": proactive_response})

        bot_response = get_bot_response(user_message, user_lang, session_id)
        return jsonify({"response": bot_response})
    except Exception as e:
        print(f"Error in get_response: {e}")
        return jsonify({"response": "I'm sorry, I encountered an error. Please try again."})

@app.route('/history', methods=['GET'])
def get_history():
    try:
        session_id = session.get('session_id', str(uuid.uuid4()))
        session['session_id'] = session_id
        
        # Return the session history
        if 'history' in session:
            return jsonify({"history": session['history']})
        else:
            return jsonify({"history": []})
    except Exception as e:
        print(f"Error in get_history: {e}")
        return jsonify({"error": "Failed to retrieve history"})

# ------------------------
# Run Server
# ------------------------
if __name__ == '__main__':
    print("Starting Enhanced SchoolBot server...")
    print("Open your browser and go to: http://127.0.0.1:5000")
    try:
        app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
    except KeyboardInterrupt:
        print("Shutting down...")
        scheduler.shutdown()