
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from Bot import knowledge_base, tokenize_and_lemmatize
import pandas as pd

# Reconstruct corpus from Bot's knowledge_base
corpus = []
tags = []
intent_map = {} # tag -> patterns

for intent in knowledge_base['intents']:
    tag = intent['tag']
    if tag not in intent_map: intent_map[tag] = []
    for pattern in intent['patterns']:
        corpus.append(pattern)
        tags.append(tag)
        intent_map[tag].append(pattern)

print(f"Corpus size: {len(corpus)}")
print(f"Tags size: {len(tags)}")

# Initialize Vectorizer
vectorizer = TfidfVectorizer(tokenizer=tokenize_and_lemmatize, stop_words='english')
tfidf_matrix = vectorizer.fit_transform(corpus)
vocab = vectorizer.get_feature_names_out()
print(f"Vocabulary size: {len(vocab)}")
# print(f"Vocabulary: {vocab}")

def test_query(query):
    print(f"\n--- Testing Query: '{query}' ---")
    
    # 1. Preprocessing check
    tokens = tokenize_and_lemmatize(query)
    print(f"Tokens/Lemmas: {tokens}")
    
    # 2. Vector check
    query_vec = vectorizer.transform([query])
    non_zero = query_vec.nonzero()
    print("Non-zero vocabulary matches:")
    for idx in non_zero[1]:
        print(f" - {vocab[idx]} (IDF={vectorizer.idf_[idx]:.2f})")
        
    if query_vec.nnz == 0:
        print("!! Query vector is EMPTY (No vocabulary matches) !!")
    
    # 3. Similarity check
    similarities = cosine_similarity(query_vec, tfidf_matrix)
    most_similar_idx = np.argmax(similarities)
    score = similarities[0, most_similar_idx]
    tag = tags[most_similar_idx]
    
    print(f"Top Match Index: {most_similar_idx}")
    print(f"Top Match Tag: {tag}")
    print(f"Top Match Score: {score:.4f}")
    print(f"Matched Pattern: {corpus[most_similar_idx]}")
    
    # Show top 3
    top_indices = similarities[0].argsort()[-3:][::-1]
    print("Top 3 Candidates:")
    for idx in top_indices:
        print(f" - {tags[idx]} ({similarities[0][idx]:.4f}): {corpus[idx]}")

# Test the problematic queries
test_query("i need some information about school")
test_query("give me library desk information")
test_query("how?")
