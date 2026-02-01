"""
Model Training Script - SentimentServe

Trains a sentiment analysis model using scikit-learn's Naive Bayes classifier
on a sample dataset. The model is saved with metadata for production deployment.

Usage:
    python train_model.py

Output:
    models/sentiment_v1/model.joblib - Trained model
    models/sentiment_v1/metadata.json - Model metadata
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


TRAINING_DATA = [
    ("I love this product, it's amazing!", "positive"),
    ("This is the best thing I've ever bought!", "positive"),
    ("Absolutely wonderful experience", "positive"),
    ("Great quality and fast shipping", "positive"),
    ("Exceeded my expectations", "positive"),
    ("Fantastic service, highly recommend", "positive"),
    ("I'm so happy with this purchase", "positive"),
    ("Perfect, exactly what I wanted", "positive"),
    ("Outstanding product, will buy again", "positive"),
    ("Superb quality and great value", "positive"),
    ("Love it! Works perfectly", "positive"),
    ("Best purchase I've made this year", "positive"),
    ("Incredible product, 5 stars!", "positive"),
    ("Very satisfied customer here", "positive"),
    ("This made my day, thank you!", "positive"),
    ("Terrible product, waste of money", "negative"),
    ("Very disappointed with the quality", "negative"),
    ("Would not recommend to anyone", "negative"),
    ("Worst purchase I've ever made", "negative"),
    ("Complete garbage, don't buy", "negative"),
    ("Horrible experience, never again", "negative"),
    ("Poor quality, broke after one use", "negative"),
    ("Total disappointment", "negative"),
    ("Awful customer service", "negative"),
    ("Regret buying this", "negative"),
    ("Not worth the money at all", "negative"),
    ("Extremely frustrated with this", "negative"),
    ("Useless product, returning it", "negative"),
    ("Save your money, this is junk", "negative"),
    ("Absolutely terrible, zero stars", "negative"),
    ("It's okay, nothing special", "neutral"),
    ("Average product, does the job", "neutral"),
    ("Neither good nor bad", "neutral"),
    ("Decent for the price", "neutral"),
    ("It works, but nothing impressive", "neutral"),
    ("Standard quality, as expected", "neutral"),
    ("Meets basic expectations", "neutral"),
    ("Fair product, no complaints", "neutral"),
    ("Middle of the road quality", "neutral"),
    ("Acceptable but not great", "neutral"),
]


def train_model() -> tuple[Pipeline, dict]:
    """Train the sentiment analysis model."""
    texts = [item[0] for item in TRAINING_DATA]
    labels = [item[1] for item in TRAINING_DATA]
    
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            max_features=5000
        )),
        ('classifier', MultinomialNB(alpha=0.1))
    ])
    
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    print("\n" + "="*50)
    print("MODEL TRAINING COMPLETE")
    print("="*50)
    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    metadata = {
        "model_name": "sentiment_classifier",
        "model_version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "framework": "scikit-learn",
        "framework_version": "1.4.0",
        "model_type": "MultinomialNB",
        "classes": list(pipeline.classes_),
        "metrics": {
            "accuracy": accuracy,
            "classification_report": report
        },
        "feature_extraction": {
            "type": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "max_features": 5000
        },
        "training_samples": len(X_train),
        "test_samples": len(X_test)
    }
    
    return pipeline, metadata


def save_model(model: Pipeline, metadata: dict, model_dir: str = "models/sentiment_v1"):
    """Save model and metadata to disk."""
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    
    model_file = model_path / "model.joblib"
    joblib.dump(model, model_file, compress=3)
    print(f"\nModel saved to: {model_file}")
    
    metadata_file = model_path / "metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"Metadata saved to: {metadata_file}")
    
    model_size = model_file.stat().st_size / 1024
    print(f"Model size: {model_size:.1f} KB")


def main():
    print("Training Sentiment Analysis Model...")
    print("-" * 50)
    
    model, metadata = train_model()
    save_model(model, metadata)
    
    print("\n" + "="*50)
    print("Testing predictions:")
    print("="*50)
    test_texts = [
        "I absolutely love this!",
        "This is terrible",
        "It's okay I guess"
    ]
    for text in test_texts:
        prediction = model.predict([text])[0]
        probabilities = model.predict_proba([text])[0]
        confidence = max(probabilities)
        print(f"  '{text}' -> {prediction} ({confidence:.1%})")


if __name__ == "__main__":
    main()
