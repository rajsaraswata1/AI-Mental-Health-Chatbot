from datasets import load_dataset
import pandas as pd

# Emotion dataset download
dataset = load_dataset("dair-ai/emotion")

# Train data
df = pd.DataFrame(dataset["train"])

# Labels ko naam do
label_map = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

df["label"] = df["label"].map(label_map)

# Save CSV
df.to_csv("emotion_dataset.csv", index=False)

print("Dataset downloaded successfully!")
print("Rows:", len(df))
