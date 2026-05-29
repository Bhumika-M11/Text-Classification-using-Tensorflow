# Text Classification with TensorFlow

## Project Overview
This project focuses on **Language Detection using Text Classification** with TensorFlow and Keras. The system identifies the language of a given text input using deep learning techniques.
The project uses:
* Text preprocessing
* Tokenization
* Sequence padding
* Embedding layers
* LSTM neural networks
to classify text into different languages.

## Features
* Language detection using Deep Learning
* Text preprocessing and cleaning
* Tokenization using Keras Tokenizer
* LSTM-based sequence learning
* TensorFlow and Keras implementation
* Accuracy and loss visualization
* Confusion matrix and classification report

## Technologies Used
* Python
* TensorFlow
* Keras
* NumPy
* Pandas
* Scikit-learn
* Matplotlib

## Dataset
Dataset used:
* Language Detection Dataset
The dataset contains:
* Text samples
* Corresponding language labels

## Workflow
### Step 1: Data Loading
df = pd.read_csv('Language Detection.csv')

### Step 2: Text Cleaning
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.lower()

### Step 3: Tokenization
tokenizer.fit_on_texts(df['Text'])

### Step 4: Sequence Padding
data = pad_sequences(sequences, maxlen=256)

### Step 5: Model Training
model.fit(train_data, train_labels)

### Step 6: Evaluation
model.evaluate(test_data, test_labels)

## Model Architecture
The deep learning model contains:
1. Embedding Layer
2. LSTM Layer
3. Global Average Pooling
4. Dense Layer
5. Dropout Layer
6. Softmax Output Layer

## Model Compilation
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

## Performance Evaluation
The model performance is evaluated using:
* Accuracy
* Loss
* Confusion Matrix
* Classification Report

## Visualization
The project visualizes:
* Training accuracy
* Validation accuracy
* Training loss
* Validation loss
using Matplotlib graphs.

## Advantages
* Handles multilingual text efficiently
* Deep learning based approach
* Sequence learning with LSTM
* Easy to scale and improve

## Results
The model successfully performed language detection using text classification techniques and demonstrated the practical application of deep learning in NLP tasks.

## Conclusion
This project demonstrates how TensorFlow and Keras can be used to build an effective language detection system using text classification techniques.
The use of Embedding and LSTM layers enables the model to understand sequential text patterns and classify languages effectively.