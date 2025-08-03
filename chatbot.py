import json
import random
import requests
import nltk
import tkinter as tk
from tkinter import scrolledtext
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
import wikipedia
from textblob import TextBlob
import datetime
import pyttsx3

# Download necessary NLTK packages
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

# Load intents from JSON file
with open('intents.json') as file:
    data = json.load(file)

# Initialize WordNet Lemmatizer
lemmatizer = WordNetLemmatizer()

# Preprocess dataset from intents
corpus = []
labels = []
for intent in data['intents']:
    for pattern in intent['patterns']:
        tokens = nltk.word_tokenize(pattern.lower())  # Tokenization and lowercasing
        tokens = [lemmatizer.lemmatize(word) for word in tokens]  # Lemmatization
        corpus.append(' '.join(tokens))
        labels.append(intent['tag'])

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(corpus, labels, test_size=0.2, random_state=42)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Label Encoding
encoder = LabelEncoder()
y_train_enc = encoder.fit_transform(y_train)
y_test_enc = encoder.transform(y_test)

# Train the model
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(X_train, y_train_enc)

# Function to process user input
def process_input(input_text):
    tokens = nltk.word_tokenize(input_text.lower())
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

# Function to get current time
def get_current_time():
    now = datetime.datetime.now()
    return now.strftime("%H:%M:%S")

# Function to get current date
def get_current_date():
    today = datetime.date.today()
    return today.strftime("%B %d, %Y")

# Function to search Wikipedia for information
def search_wikipedia(query):
    try:
        result = wikipedia.summary(query, sentences=2)
        return result
    except wikipedia.exceptions.DisambiguationError as e:
        return e.options[0]
    except wikipedia.exceptions.PageError:
        return "Sorry, I couldn't find any information on that topic."

# Function to get top news headlines using NewsAPI.org
NEWS_API_KEY = '9d094c5e15a8430d8048679f3478b09c'
NEWS_API_URL = 'https://newsapi.org/v2/top-headlines'

def get_news_headlines():
    params = {
        'country': 'in',  # Adjust country code as per your preference (India in this case)
        'apiKey': NEWS_API_KEY
    }
    try:
        response = requests.get(NEWS_API_URL, params=params)
        response.raise_for_status()  # Raise an error for bad responses
        news_data = response.json()
        headlines = news_data.get('articles', [])
        if headlines:
            return headlines[:5]  # Return top 5 headlines
        else:
            return "Sorry, I couldn't fetch the latest news at the moment."
    except requests.exceptions.RequestException as e:
        return f"Error fetching news data: {e}"

# Function to determine the emotional tone of user input
def get_emotional_response(input_text):
    analysis = TextBlob(input_text)
    if analysis.sentiment.polarity > 0.5:
        return "happy"
    elif analysis.sentiment.polarity < -0.5:
        return "sad"
    else:
        return "neutral"

# Initialize pyttsx3 for voice output
engine = pyttsx3.init()

# Function to speak text
def speak(text):
    engine.say(text)
    engine.runAndWait()


# GUI setup using tkinter
def send_message(event=None):
    user_input = entry.get()
    chat_history.config(state=tk.NORMAL)
    chat_history.insert(tk.END, "You: " + user_input + "\n")
    chat_history.see(tk.END)
    entry.delete(0, tk.END)
    processed_input = process_input(user_input)
    prediction = model.predict([processed_input])
    
    try:
        tag = encoder.inverse_transform(prediction)[0]
    except ValueError:
        tag = 'unknown'
    
    print(f"Processed input: {processed_input}")  # Debugging statement
    print(f"Predicted tag: {tag}")  # Debugging statement
    
    # Get the emotional response (assuming this function is defined elsewhere)
    emotion = get_emotional_response(user_input)
    print(f"Detected emotion: {emotion}")  # Debugging statement

    # Generate response based on intent and emotion
    if tag == 'search':
        response = search_wikipedia(user_input)
    elif tag == 'news':
        response = get_news_headlines()
        if isinstance(response, list):
            response = "\n".join([f"- {headline['title']}" for headline in response])
        elif isinstance(response, str):
            response = response  # Handle error message from get_news_headlines()
        else:
            response = "Sorry, I couldn't fetch the latest news at the moment."
    elif tag == 'time':
        current_time = get_current_time()
        response = f"The current time is {current_time}."
    elif tag == 'date':
        current_date = get_current_date()
        response = f"Today's date is {current_date}."
    else:
        for intent in data['intents']:
            if tag == intent['tag']:
                responses = intent['responses']
                response = random.choice(responses)
                break

    # Add emotional tone to the response
    if emotion == "happy":
        response = f"Chatbot (happy): {response}"
    elif emotion == "sad":
        response = f"Chatbot (sad): {response}"
    else:
        response = f"Chatbot (neutral): {response}"

    chat_history.insert(tk.END, response + "\n")
    chat_history.see(tk.END)
    chat_history.config(state=tk.DISABLED)
    speak(response)

# Tkinter GUI window initialization and setup (unchanged)
window = tk.Tk()
window.title("Chatbot")
window.geometry("600x700")
window.resizable(True, True)

# Chat history display with a scrollbar (unchanged)
chat_history_frame = tk.Frame(window)
chat_history_frame.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

chat_history = scrolledtext.ScrolledText(chat_history_frame, wrap=tk.WORD, state=tk.DISABLED, height=20, width=60, font=("Arial", 14))
chat_history.pack(expand=True, fill=tk.BOTH)

# Entry field for user input (unchanged)
entry_frame = tk.Frame(window)
entry_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)

entry = tk.Entry(entry_frame, width=80, font=("Arial", 14))
entry.bind("<Return>", send_message)
entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

# Send button (unchanged)
send_button = tk.Button(entry_frame, text="Send", command=send_message, width=20, height=2, font=("Arial", 14))
send_button.pack(side=tk.RIGHT)

# Start the GUI event loop (unchanged)
window.mainloop()
