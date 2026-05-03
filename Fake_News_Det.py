from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split

# ✅ LLM IMPORT
from llm import explain_news

# -------------------- APP SETUP --------------------
app = Flask(__name__)

# -------------------- LOAD MODEL --------------------
loaded_model = pickle.load(open('model.pkl', 'rb'))

# -------------------- LOAD DATA --------------------
dataframe = pd.read_csv('news.csv')
x = dataframe['text']
y = dataframe['label']

# Train-test split (used for vectorizer fitting only)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0
)

# -------------------- VECTORIZER --------------------
tfvect = TfidfVectorizer(stop_words='english', max_df=0.7)
tfvect.fit(x_train)

# -------------------- PREDICTION FUNCTION --------------------
def fake_news_det(news):
    vectorized_input_data = tfvect.transform([news])
    prediction = loaded_model.predict(vectorized_input_data)

    if prediction[0] == 'FAKE':
        return "Fake"
    else:
        return "Real"

# -------------------- ROUTES --------------------

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']

    # ML prediction
    pred = fake_news_det(message)

    # LLM explanation (string)
    explanation_text = explain_news(message)

    # -------------------- CLEAN BULLET POINTS --------------------
    points = []

    if explanation_text:
        # Try splitting by numbered points
        temp = explanation_text.replace("\n", " ").split("1.")
        for item in temp:
            item = item.strip()
            if item:
                points.append(item)

    # Fallback if splitting fails
    if len(points) == 0:
        points = [explanation_text]

    # -------------------- RETURN --------------------
    return render_template(
        'index.html',
        prediction=pred,
        explanation=points,
        message=message
    )


# -------------------- API ROUTE --------------------
@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.json
    text = data.get("text", "")

    return jsonify({
        "prediction": fake_news_det(text),
        "explanation": explain_news(text)
    })


# -------------------- RUN --------------------
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)