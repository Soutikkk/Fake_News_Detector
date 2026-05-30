# Fake News Detector
# A beginner-friendly machine learning project using Python and scikit-learn

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load the dataset
# We use pandas to read our CSV file containing "text" and "label" columns.
print("Loading dataset...")
df = pd.read_csv("news_dataset.csv")

# Step 2: Split the dataset into training and testing sets
# x represents the input features (news text).
# y represents the labels (0 = fake news, 1 = real news).
# We split the data: 80% for training and 20% for testing.
# random_state is set to a fixed number (e.g., 42) so the split is reproducible.
x_train, x_test, y_train, y_test = train_test_split(
    df['text'], 
    df['label'], 
    test_size=0.2, 
    random_state=42
)

# Step 3: Initialize TF-IDF Vectorizer
# TF-IDF (Term Frequency-Inverse Document Frequency) converts text into numbers 
# that the machine learning algorithm can understand.
# stop_words='english' removes common words (like 'the', 'is', 'and') that don't add meaning.
print("Vectorizing text data...")
tfidf_vectorizer = TfidfVectorizer(stop_words='english')

# Fit and transform the training set, and transform the testing set
tfidf_train = tfidf_vectorizer.fit_transform(x_train)
tfidf_test = tfidf_vectorizer.transform(x_test)

# Step 4: Initialize and train the PassiveAggressiveClassifier
# Passive Aggressive algorithms are online learning algorithms. They remain passive 
# if the classification is correct, but become aggressive (update model weights) 
# if the classification is incorrect. This is great for text classification.
print("Training the Passive Aggressive Classifier...")
pac = PassiveAggressiveClassifier(max_iter=50, random_state=42)
pac.fit(tfidf_train, y_train)

# Step 5: Evaluate the model
# Predict on the test set and check how accurate our model is.
y_pred = pac.predict(tfidf_test)
score = accuracy_score(y_test, y_pred)
print(f"Model Training Complete!")
print(f"Test Accuracy: {round(score * 100, 2)}%\n")

# Step 6: Interactive Terminal Testing Loop
# This loop allows you to type custom news headlines or articles in the terminal
# to see if the trained model classifies them as Real News or Fake News.
print("=" * 45)
print("          Fake News Detector CLI")
print("=" * 45)
print("Type 'exit' or press Ctrl+C to quit.\n")

while True:
    try:
        user_input = input("Enter news text to classify: ")
        
        # Check if the user wants to quit
        if user_input.strip().lower() == 'exit':
            print("\nExiting program. Goodbye!")
            break
            
        # Ignore empty input
        if not user_input.strip():
            print("Please enter some text.\n")
            continue
        
        # 1. Convert the user input text into TF-IDF features (using the same vectorizer)
        vectorized_input = tfidf_vectorizer.transform([user_input])
        
        # 2. Make the prediction
        prediction = pac.predict(vectorized_input)
        
        # 3. Print the result
        # Label 0 is Fake News, and Label 1 is Real News.
        if prediction[0] == 0:
            print("Result: [Fake News]\n")
        elif prediction[0] == 1:
            print("Result: [Real News]\n")
            
    except KeyboardInterrupt:
        print("\n\nExiting program. Goodbye!")
        break
