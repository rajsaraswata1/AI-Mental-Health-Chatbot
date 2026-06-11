import pandas as pd
import joblib

from sentence_transformers import SentenceTransformer

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


print("Loading dataset...")

df = pd.read_csv("emotion_dataset.csv")

# Keep only useful emotions

emotion_map = {
    "Sadness": "Depression",
    "Fear": "Anxiety",
    "Anger": "Stress",
    "Joy": "Normal"
}

df = df[df["label"].isin(emotion_map.keys())]

df["label"] = df["label"].map(emotion_map)

print("Rows after filtering:", len(df))

# Load Sentence Transformer

print("Loading Sentence Transformer...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Convert text into embeddings

print("Generating embeddings...")

X = embedding_model.encode(
    df["text"].tolist(),
    show_progress_bar=True
)

y = df["label"]

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train classifier

print("Training classifier...")

classifier = LogisticRegression(
    max_iter=1000
)

classifier.fit(
    X_train,
    y_train
)

# Evaluate

predictions = classifier.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"Accuracy: {accuracy*100:.2f}%")

# Save files

joblib.dump(
    classifier,
    "chatbot_model.pkl"
)

joblib.dump(
    embedding_model,
    "embedding_model.pkl"
)

print("Model Saved Successfully!")