import os
print(">>> RUNNING train_model.py")
print("Working directory:", os.getcwd())
print("Files:", os.listdir())
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# 1️⃣ Load dataset
df = pd.read_csv("IMDB Dataset.csv")
print("Dataset loaded:", df.shape)

# 2️⃣ Split data
X = df['review']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Data split done.")

# 3️⃣ Convert text to numbers
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vectors = vectorizer.fit_transform(X_train)
X_test_vectors = vectorizer.transform(X_test)
print("Vectorization done.")

# 4️⃣ Train model
model = LogisticRegression(max_iter=1000)  # increase max_iter for convergence
model.fit(X_train_vectors, y_train)
print("Model trained.")

# 5️⃣ Test accuracy
y_pred = model.predict(X_test_vectors)
print("Accuracy:", accuracy_score(y_test, y_pred))

# 6️⃣ Save model and vectorizer
pickle.dump(model, open("sentiment_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("Model and vectorizer saved as .pkl files!")
