from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification
)

import torch
import torch.nn.functional as F

MODEL_PATH = "./models/distilbert-emotion"

tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH)

model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_PATH
)

labels = [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise"
]

context_map = {
    "sadness": {
        "context": "Potential Emotional Distress",
        "advice": "It's okay to feel sad. Consider reaching out to a friend or taking a moment for self-care.",
        "color": "#4A90E2"
    },
    "fear": {
        "context": "Anxiety or Apprehension",
        "advice": "Take deep breaths. You are in a safe space. Focus on things you can control.",
        "color": "#F5A623"
    },
    "joy": {
        "context": "Positive Well-being",
        "advice": "That's wonderful! Capture this feeling and share it with others.",
        "color": "#7ED321"
    },
    "love": {
        "context": "Affection and Connection",
        "advice": "Nurturing relationships is key to mental health. Keep spreading the love.",
        "color": "#D0021B"
    },
    "anger": {
        "context": "Stress or Frustration",
        "advice": "Try to find the root of this frustration. A short walk might help clear your head.",
        "color": "#BD10E0"
    },
    "surprise": {
        "context": "Emotional Stimulus",
        "advice": "Surprises can be overwhelming. Take a moment to process the new information.",
        "color": "#50E3C2"
    }
}

def predict_emotion(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=1)[0]

    scores = {
        labels[i]: float(probs[i])
        for i in range(len(labels))
    }

    predicted_label = labels[
        torch.argmax(probs).item()
    ]
    predicted_info = context_map[predicted_label]
    confidence = float(probs[torch.argmax(probs).item()])
    
    intensity = "High" if confidence > 0.8 else "Moderate" if confidence > 0.5 else "Low"

    return {
        "emotion": predicted_label,
        "confidence": confidence,
        "intensity": intensity,
        "scores": scores,
        "context": predicted_info["context"],
        "advice": predicted_info["advice"],
        "color": predicted_info["color"]
    }