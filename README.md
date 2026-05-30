# Simple Fake News Detector in Python

A beginner-friendly Machine Learning project that classifies news text as either **Real News** or **Fake News** using Python, `pandas`, and `scikit-learn`.

---

## How It Works

This project uses two main concepts from Machine Learning:
1. **TF-IDF Vectorizer (Term Frequency-Inverse Document Frequency):** Text cannot be directly processed by algorithms. TF-IDF converts text into numbers by evaluating how relevant a word is to a document relative to all documents.
2. **Passive-Aggressive Classifier:** An online learning algorithm that is perfect for text classification. It remains *passive* if a classification is correct, and becomes *aggressive* (modifying weights) if the classification is incorrect.

---

## Project Structure

```text
Fake News Detector/
├── news_dataset.csv     # The training and testing dataset
├── detector.py          # The main python script containing logic and interactive CLI
├── requirements.txt     # List of dependencies to install
└── README.md            # Project guide and instructions (this file)
```

---

## Example Dataset Format

The project requires a CSV file named `news_dataset.csv` with a header and two columns:
* **`text`**: The content of the news article/headline (enclosed in double quotes if it contains commas).
* **`label`**: The classification where:
  * `0` = Fake News
  * `1` = Real News

Example content:
```csv
text,label
"Scientists discover a new species of deep-sea jellyfish in the Pacific Ocean.",1
"Shocking report: drinking lemon juice overnight cures all forms of cancer instantly.",0
```

---

## Installation & Setup Instructions

### 1. Prerequisites
Ensure you have Python installed. You can download it from [python.org](https://www.python.org/downloads/). During installation, make sure to check the option to **"Add Python to PATH"**.

### 2. Install Dependencies
Open your terminal or command prompt, navigate to this project's directory, and run the following command to install the required libraries (`pandas` and `scikit-learn`):

```bash
pip install -r requirements.txt
```

---

## How to Run the Detector

1. Open your terminal or command prompt in the project directory.
2. Run the main script using:
   ```bash
   python detector.py
   ```
3. The script will:
   * Load the sample dataset (`news_dataset.csv`).
   * Train the Passive-Aggressive model.
   * Print the validation accuracy score.
   * Start an interactive prompt where you can input custom sentences to classify them.
4. To quit the interactive loop, type `exit` or press `Ctrl+C`.
