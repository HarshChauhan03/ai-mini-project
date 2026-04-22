# Prediction script

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Same data (for simplicity)
texts = [
    "I love this product",
    "This is amazing",
    "I hate this",
    "Very bad experience",
    "I am happy",
    "I am sad"
]

labels = [1, 1, 0, 0, 1, 0]

# Train again (simple approach)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

# Test input
test_text = ["I really love this"]

X_test = vectorizer.transform(test_text)
prediction = model.predict(X_test)

print("Prediction:", "Positive" if prediction[0] == 1 else "Negative")
