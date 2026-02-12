from flask import Flask, render_template, request, jsonify
import numpy as np
import json
import random
import pickle
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model

# Download once (first run only)
nltk.download('punkt')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

app = Flask(__name__)

model = load_model("chatbot_model.h5")
intents = json.loads(open("intents.json", encoding="utf-8").read())
words = pickle.load(open("words.pkl", "rb"))
classes = pickle.load(open("classes.pkl", "rb"))

# 🔹 Better text cleaning
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence.lower())
    sentence_words = [lemmatizer.lemmatize(word) for word in sentence_words]
    return sentence_words

# 🔹 Bag of words
def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)

    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1

    return np.array(bag)

# 🔹 Better prediction
def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]), verbose=0)[0]

    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res)]
    results.sort(key=lambda x: x[1], reverse=True)

    return_list = []

    for r in results:
        if r[1] > ERROR_THRESHOLD:
            return_list.append(classes[r[0]])

    # If nothing confident, return best guess instead of greeting randomly
    if not return_list:
        return_list.append(classes[results[0][0]])

    return return_list

# 🔹 Response selection
def get_response(intents_list):
    tag = intents_list[0]

    for i in intents["intents"]:
        if i["tag"] == tag:
            return random.choice(i["responses"])

    return "Please contact the college office for more details."

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def chatbot_response():
    msg = request.json["message"]
    ints = predict_class(msg)
    res = get_response(ints)
    return jsonify({"reply": res})

if __name__ == "__main__":
    app.run(debug=True)
