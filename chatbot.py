"""Library FAQ chatbot: TF-IDF features + linear SVM intent classifier.

python chatbot.py               chat in the console (trains at start-up)
python chatbot.py --evaluate    run the 20-question benchmark -> results.csv
python chatbot.py --validate    show the validation scores used to pick THRESHOLD
"""
import argparse
import csv
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

DATA = Path(__file__).parent / "data"
# Minimum SVM decision value needed to answer. All values from -0.75 to +0.25 tied on
# data/validation.csv, so 0 (the SVM decision boundary itself) is used.
THRESHOLD = 0.0
FALLBACK = ("Sorry, I don't have that information. "
            "Please ask the library staff or check the library website.")


def read_csv(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalise(text):
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return " ".join(text.split())


def train():
    rows = read_csv("training.csv")
    model = Pipeline([
        ("features", FeatureUnion([
            # whole words and word pairs carry the meaning
            ("word", TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2), sublinear_tf=True)),
            # character n-grams still overlap when a word is misspelled
            ("char", TfidfVectorizer(preprocessor=normalise, analyzer="char_wb",
                                     ngram_range=(3, 5), sublinear_tf=True)),
        ])),
        ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
    ])
    model.fit([r["text"] for r in rows], [r["intent"] for r in rows])
    return model


def predict(model, question):
    """Return (intent, decision value of the winning class)."""
    scores = model.decision_function([question])[0]
    best = scores.argmax()
    return model.classes_[best], float(scores[best])


def reply(model, answers, question, threshold=THRESHOLD):
    if not normalise(question):
        return FALLBACK, "out_of_scope", 0.0
    intent, score = predict(model, question)
    if intent == "out_of_scope" or score < threshold:
        return FALLBACK, "out_of_scope", score
    return answers[intent], intent, score


def validate(model, answers):
    rows = read_csv("validation.csv")
    for t in (-0.75, -0.5, -0.25, 0.0, 0.25):
        ok = sum(reply(model, answers, r["text"], t)[1] == r["intent"] for r in rows)
        print(f"threshold {t:+.2f}: {ok}/{len(rows)} correct")


def evaluate(model, answers):
    out = []
    for r in read_csv("test_questions.csv"):
        response, intent, score = reply(model, answers, r["question"])
        out.append({**r, "response": response, "predicted_intent": intent,
                    "svm_score": f"{score:.3f}", "correct": int(intent == r["expected_intent"])})
    with open(Path(__file__).parent / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out[0].keys())
        writer.writeheader()
        writer.writerows(out)
    for r in out:
        print(f"{r['id']}  {r['correct']}  {r['predicted_intent']:<13} {r['svm_score']:>7}  {r['question']}")
    for letter, group in zip("DPKN", ("Direct", "Paraphrased", "Noisy", "Unanswerable")):
        print(f"{group}: {sum(r['correct'] for r in out if r['id'][0] == letter)}/5")
    print(f"Total: {sum(r['correct'] for r in out)}/20")


def chat(model, answers):
    print("Library FAQ chatbot (type 'quit' to exit)")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"quit", "exit"}:
            break
        if question:
            print("Bot:", reply(model, answers, question)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    model = train()
    answers = {r["intent"]: r["answer"] for r in read_csv("faq.csv")}
    (validate if args.validate else evaluate if args.evaluate else chat)(model, answers)
