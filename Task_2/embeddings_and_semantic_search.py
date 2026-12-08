import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "faqs.csv"

OUTPUT_DIR = (ROOT / "Task_2")

OUTPUT_DIR.mkdir(exist_ok=True)

faqs = pd.read_csv(DATA_PATH)
questions = faqs["question"].tolist()

print("Loading Sentence Transformer model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embeddings = model.encode(questions)
print("Embeddings generated successfully!")


# STEP 4: IMPLEMENT COSINE SIMILARITY
def cosine_similarity(a, b):

    a = np.array(a)
    b = np.array(b)
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    similarity = dot_product / (norm_a * norm_b)
    return float(similarity)


# STEP 5: KEYWORD SEARCH
def keyword_search(query):
    query_words = set(query.lower().split())

    results = []
    for index, question in enumerate(questions):
        question_words = set(question.lower().split())
        score = len(query_words.intersection(question_words))
        if score > 0:
            results.append((index, score))

    results.sort(
        key=lambda item: item[1],
        reverse=True
    )
    return results[:3]


# STEP 6: SEMANTIC SEARCH
def semantic_search(query, top_k=3):
    query_embedding = model.encode([query])[0]

    scores = []
    for index, embedding in enumerate(embeddings):
        similarity = cosine_similarity(
            query_embedding,
            embedding
        )
        scores.append((index, similarity))
    scores.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return scores[:top_k]


# STEP 7: TEST QUERIES
test_queries = [
    "I cannot log in",
    "when is salary credited",
    "work from home rules"
]

comparison_results = []

for query in test_queries:

    print("\n================================")
    print("Query:", query)

    keyword_results = keyword_search(query)
    semantic_results = semantic_search(query, top_k=3)

    # Get the top keyword result
    keyword_answer = (
        questions[keyword_results[0][0]]
        if keyword_results
        else "No keyword match"
    )

    # Get all 3 semantic results with similarity scores
    semantic_answers = []

    for index, similarity in semantic_results:
        semantic_answers.append(
            f"{questions[index]} (Similarity: {similarity:.4f})"
        )

    semantic_answer = "\n".join(semantic_answers)

    # Print results
    print("\nKeyword Search:")
    print(keyword_answer)

    print("\nSemantic Search:")
    for answer in semantic_answers:
        print(answer)

        
    # Store results for comparison table
    comparison_results.append({
        "Query": query,
        "Keyword Result": keyword_answer,
        "Semantic Results": semantic_answer
         
    })
# STEP 8: SAVE COMPARISON
result_df = pd.DataFrame(comparison_results)
result_df.to_markdown("Assessment-2/Task_2/search_comparison.md",index=False)
