from flask import Flask, request, render_template
import pickle
import re
from textblob import TextBlob

app = Flask(__name__)

# Load model and vectorizer
sentiment_model = pickle.load(open("sentiment_model.pkl", "rb"))
sentiment_vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


# 🔥 Step 1: Fix stretched words (goooood → good)
def fix_stretched_words(text):
    return re.sub(r'(.)\1{2,}', r'\1\1', text)


# 🔥 Step 2: Spell correction
def correct_spelling(text):
    return str(TextBlob(text).correct())


@app.route("/", methods=["GET", "POST"])
def index():
    sentiment_prediction = ""
    corrected_text = ""
    sentiment_class = ""

    if request.method == "POST":
        review = request.form.get("review")

        if review and review.strip():

            # ✅ 1. Fix stretched words FIRST
            normalized_text = fix_stretched_words(review)

            # ✅ 2. Then apply TextBlob correction
            corrected_text = correct_spelling(normalized_text)

            # ✅ 3. Vectorize and predict
            vec = sentiment_vectorizer.transform([corrected_text])
            pred = sentiment_model.predict(vec)[0]

            sentiment_prediction = pred

            # Assign CSS classes
            if pred == "positive":
                sentiment_class = "positive"
            elif pred == "negative":
                sentiment_class = "negative"
            else:
                sentiment_class = "neutral"

        else:
            sentiment_prediction = "⚠ Please enter a review!"
            sentiment_class = "neutral"

    return render_template(
        "index.html",
        sentiment=sentiment_prediction,
        corrected=corrected_text,
        sentiment_class=sentiment_class
    )


if __name__ == "__main__":
    app.run(debug=True)



