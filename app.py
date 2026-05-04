from flask import Flask, render_template, request
import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Load stopwords ONCE (optimization)
stop_words = set(stopwords.words('english'))

# Clean text function
def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    news = request.form['news']

    cleaned = clean_text(news)
    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]

    # Calculate percent
    percent = int(max(probabilities) * 100)

    # ✅ DEFINE label BEFORE returning
    if prediction == 0:
        label = "FAKE"
    else:
        label = "REAL"

    # ✅ RETURN ONLY ONCE
    return render_template(
        "result.html",
        label=label,
        percent=percent
    )


if __name__ == "__main__":
    app.run(debug=True)