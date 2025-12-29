
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Bot import knowledge_base, tokenize_and_lemmatize, vectorizer, tfidf_matrix, tags, corpus

print("\n--- TF-IDF Debugging ---\n")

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

analyze_query("i need to learn language please learn it")
analyze_query("do you speak spanish?")
analyze_query("can you talk in french")
