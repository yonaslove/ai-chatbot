
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from Bot import knowledge_base, tokenize_and_lemmatize, vectorizer, tfidf_matrix, tags, corpus

print("\n--- TF-IDF Debugging ---\n")

# Check if new intents are present
school_intents = [i for i in knowledge_base['intents'] if i['tag'] == 'school_info']
if not school_intents:
    print("CRITICAL: 'school_info' intent NOT found in knowledge_base!")
else:
    print(f"'school_info' intent found with patterns: {school_intents[0]['patterns']}")

vocab = vectorizer.get_feature_names_out()

def analyze_query(query):
    print(f"\nAnalyzing Query: '{query}'")
    tokens = tokenize_and_lemmatize(query)
    print(f"Tokens (after stopwords/lemmatization): {[t for t in tokens if t in vocab]}")
    
    query_vec = vectorizer.transform([query])
    
    similarities = cosine_similarity(query_vec, tfidf_matrix)
    top_indices = similarities[0].argsort()[-5:][::-1]
    
    print("Top 5 Matches:")
    for idx in top_indices:
        score = similarities[0][idx]
        tag = tags[idx]
        pattern = corpus[idx]
        print(f"  [{score:.4f}] Tag: {tag} | Pattern: '{pattern}'")

analyze_query("tell me about the school")
analyze_query("education")
