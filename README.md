# IMDB Sentiment Analysis with Deep Learning

This notebook demonstrates a complete NLP pipeline for performing sentiment analysis on the IMDB Dataset of 50,000 movie reviews. It covers data cleaning, text preprocessing, and a comparison of different Recurrent Neural Network (RNN) architectures.

## Project Overview
The goal is to classify movie reviews as either **positive** or **negative** using deep learning models built with TensorFlow/Keras.

## Requirements
- **Data Manipulation:** `pandas`, `numpy`
- **NLP Preprocessing:** `nltk`, `contractions`, `textblob`, `spacy`, `re`
- **Deep Learning:** `TensorFlow`, `Keras`
- **Visualization:** `wordcloud`, `matplotlib`

## Pipeline Steps
1.  **Data Loading & Cleaning**: Handled duplicate records (418 removed) and verified no missing values.
2.  **Text Preprocessing**:
    - Lowercasing
    - HTML tag and URL removal
    - Punctuation and Emoji removal
    - Chat word conversion (e.g., LOL -> Laughing Out Loud)
    - Stopword removal
    - Contraction expansion
    - Tokenization and Padding (max length set to 100)
3.  **Label Encoding**: Converted sentiment labels ('positive'/'negative') to binary integers.
4.  **Modeling**: Implemented and trained three distinct architectures:
    - **Bidirectional RNN**
    - **LSTM (Long Short-Term Memory)**
    - **GRU (Gated Recurrent Unit)**

##  Model Performance

| Model | Accuracy |
| :--- | :--- |
| **Bidirectional RNN** | ~72.03% |
| **LSTM** | ~86.39% |
| **GRU** | **~87.23%** |

## Conclusion
In this specific task, the **GRU** model outperformed both the LSTM and the Bidirectional RNN, achieving the highest accuracy. While the Bidirectional RNN struggled with lower accuracy, the LSTM and GRU models showed robust performance in capturing the sentiment of movie reviews.
