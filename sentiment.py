
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

EMOTION_WORDS = {
    "Joy": [
        "happy", "joy", "excellent", "amazing", "wonderful",
        "love", "great", "fantastic", "delightful", "excited",
        "pleased", "awesome", "perfect"
    ],
    "Sadness": [
        "sad", "disappointed", "unhappy", "upset", "regret",
        "lonely", "sorry", "poor"
    ],
    "Anger": [
        "angry", "hate", "annoyed", "furious", "terrible",
        "worst", "irritating", "awful", "frustrated", "bad"
    ],
    "Fear": [
        "afraid", "scared", "fear", "worried", "nervous",
        "unsafe", "anxious", "risk", "concern"
    ],
    "Love": [
        "adore", "care", "kind", "lovely", "beautiful",
        "affection", "support"
    ],
    "Surprise": [
        "surprised", "unexpected", "shocked", "wow",
        "astonishing", "unbelievable"
    ]
}


def analyze_sentiment(text):
    text = str(text).strip()

    if not text:
        return "Neutral", 0.0

    score = analyzer.polarity_scores(text)["compound"]

    if score >= 0.05:
        sentiment = "Positive"
    elif score <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return sentiment, round(score, 3)


def detect_emotion(text):
    words = re.findall(r"\b[a-zA-Z]+\b", str(text).lower())

    scores = {}

    for emotion, keywords in EMOTION_WORDS.items():
        scores[emotion] = sum(
            word in keywords for word in words
        )

    if not scores or max(scores.values()) == 0:
        return "No clear emotion"

    return max(scores, key=scores.get)


def analyze_text(text):
    sentiment, score = analyze_sentiment(text)

    return {
        "Sentiment": sentiment,
        "Score": score,
        "Emotion": detect_emotion(text)
    }
