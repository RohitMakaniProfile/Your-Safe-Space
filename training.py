# ---------------------------------
# PART 1: IMPORT LIBRARIES & SETUP
# ---------------------------------
import nltk
from nltk.stem import WordNetLemmatizer
import json
import pickle
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import SGD
import random

# Download necessary NLTK data (only needs to be done once)
# This corrected block now properly handles missing packages.
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:  # CORRECTED EXCEPTION
    print("NLTK 'punkt' package not found. Downloading...")
    nltk.download('punkt')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:  # CORRECTED EXCEPTION
    print("NLTK 'wordnet' package not found. Downloading...")
    nltk.download('wordnet')

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

print("Libraries imported and NLTK data is available.")

# ----------------------------------------------------
# PART 2: LOAD & PREPROCESS THE DATA FROM intents.json
# ----------------------------------------------------
words = []
classes = []
documents = []
ignore_words = ['?', '!']

# Load the intents file
data_file = open('intents.json').read()
intents = json.loads(data_file)

print("Processing intents...")

# Loop through each intent and its patterns
for intent in intents['intents']:
    for pattern in intent['patterns']:
        # Tokenize each word in the sentence
        w = nltk.word_tokenize(pattern)
        words.extend(w)
        # Add the pattern and its tag to our documents list
        documents.append((w, intent['tag']))

        # Add the tag to our classes list if it's not already there
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

# Lemmatize, convert to lowercase, and remove duplicates from the words list
words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_words]
words = sorted(list(set(words)))

# Sort classes alphabetically
classes = sorted(list(set(classes)))

# Print statistics about the processed data
print(f"{len(documents)} documents (pattern-intent pairs)")
print(f"{len(classes)} classes (intents): {classes}")
print(f"{len(words)} unique lemmatized words (vocabulary)")

# Save the processed words and classes to pickle files for later use in the chatbot
pickle.dump(words, open('texts.pkl', 'wb'))
pickle.dump(classes, open('labels.pkl', 'wb'))

print("Vocabulary (texts.pkl) and labels (labels.pkl) saved.")

# --------------------------------------
# PART 3: CREATE THE TRAINING DATA SET
# --------------------------------------
training = []
# Create an empty list for our output representation (a list of zeros)
output_empty = [0] * len(classes)

print("Creating training data...")

# Create training set using the bag-of-words model
for doc in documents:
    # Initialize our bag of words for the current document
    bag = []
    # Get the list of tokenized words for the pattern
    pattern_words = doc[0]
    # Lemmatize each word
    pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]

    # Create the bag of words array: 1 if word is in the pattern, 0 otherwise
    for w in words:
        bag.append(1) if w in pattern_words else bag.append(0)

    # Create the output row: 0 for all tags, and 1 for the current tag
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1

    training.append([bag, output_row])

# Shuffle the features and convert to a NumPy array
random.shuffle(training)

# Manually unpack due to NumPy's limitations with ragged arrays
train_x = np.array([item[0] for item in training])
train_y = np.array([item[1] for item in training])

print("Training data created successfully.")

# ---------------------------------------
# PART 4: BUILD THE NEURAL NETWORK MODEL
# ---------------------------------------
print("Building the Keras model...")

model = Sequential()
# Input layer: Dense layer with 128 neurons, using ReLU activation
# input_shape is the length of our bag-of-words vector (which is the vocabulary size)
model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
# Dropout layer to prevent overfitting
model.add(Dropout(0.5))
# Hidden layer: Dense layer with 64 neurons, also using ReLU
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.5))
# Output layer: Dense layer with neurons equal to the number of intents
# Softmax activation gives a probability distribution over the classes
model.add(Dense(len(train_y[0]), activation='softmax'))

# Compile the model
# Using Stochastic Gradient Descent with Nesterov accelerated gradient
sgd = SGD(learning_rate=0.01, decay=1e-6, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])

print("Model built and compiled.")

# --------------------------------
# PART 5: TRAIN AND SAVE THE MODEL
# --------------------------------
print("Starting model training...")

# Fit the model to the training data
# epochs=200 means the model will see the entire dataset 200 times
hist = model.fit(train_x, train_y, epochs=200, batch_size=5, verbose=1)

# Save the trained model to a file
model.save('model.h5')  # Removed hist from save, it's not needed here

print("\nModel training complete. Model saved as 'model.h5'.")