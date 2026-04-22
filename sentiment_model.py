# Simple Sentiment Analysis Model (AI/NLP)

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample dataset
texts = [
    "I love this product",
    "This is amazing",
    "I hate this",
    "Very bad experience",
    "I am happy",
    "I am sad"
]

labels = [1, 1, 0, 0, 1, 0]  # 1 = Positive, 0 = Negative

# Vectorization
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

# Model
model = MultinomialNB()
model.fit(X, labels)

print("✅ Model trained")
