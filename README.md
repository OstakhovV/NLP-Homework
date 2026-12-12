# Library FAQ chatbot (SVM)

A console chatbot that answers library FAQs. A linear support vector machine classifies
the question into an intent, and the chatbot returns that intent's stored answer.
The library facts are a fictional teaching knowledge base, not the rules of a real library.

## Run

Requires Python 3.10 or newer.

    pip install -r requirements.txt
    python chatbot.py              # chat; type quit to exit
    python chatbot.py --validate   # scores used to choose the rejection threshold
    python chatbot.py --evaluate   # 20-question benchmark, writes results.csv

The model trains at start-up (under a few seconds), so there is no model file to download.

## Try these

- When is the library open?
- how many dys can i borrow a book?
- How do I renew my loan?
- What do I need to register?
- Where can I book a group study room?
- What will the weather be tomorrow? (should be refused)

## How it works

1. Text is lower-cased and punctuation is removed.
2. Features: TF-IDF of words and word pairs, plus character 3-5-grams to tolerate typos.
3. `LinearSVC` (one-vs-rest) chooses among five FAQ intents and `out_of_scope`.
4. The chatbot refuses if the class is `out_of_scope` or the SVM decision value is below 0.

## Files

| File | Contents |
|---|---|
| `chatbot.py` | training, chat and evaluation |
| `data/faq.csv` | five questions with correct answers and their source |
| `data/training.csv` | self-written training phrasings |
| `data/validation.csv` | unseen phrasings used to choose the threshold |
| `data/test_questions.csv` | 20 benchmark questions (from the course template's library example) |
| `results.csv` | actual benchmark output |

## Result

17/20: direct 5/5, paraphrased 3/5, noisy 5/5, unanswerable 4/5.
