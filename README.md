# 📰 RNN News Classifier

A deep learning-based news category classifier that uses Recurrent Neural Networks (RNN) to automatically classify news headlines into 10 different categories.

## 🎯 Overview

This project implements an end-to-end machine learning pipeline for classifying news articles into categories such as Politics, Business, Sports, Tech, Entertainment, World News, Science, Environment, Media, and Impact.

## 📊 Dataset

- **Source**: News Category Dataset v3
- **Categories**: 10 news categories
  - POLITICS
  - BUSINESS
  - SPORTS
  - TECH
  - ENTERTAINMENT
  - WORLD NEWS
  - SCIENCE
  - ENVIRONMENT
  - MEDIA
  - IMPACT

## 🔄 Pipeline Architecture

```
Raw Data (JSON)
    ↓
[Preprocessing] → Clean text, filter categories
    ↓
Processed CSV
    ↓
[Tokenization & Padding] → Convert text to sequences
    ↓
[Training RNN Model] → Bidirectional RNN with embeddings
    ↓
Trained Model + Artifacts
    ↓
[Streamlit Web Interface] → Make predictions
```

### Pipeline Components

1. **Preprocessing** (`src/preprocess.py`)
   - Loads raw JSON data
   - Filters selected news categories
   - Cleans text (lowercase, removes special characters)
   - Normalizes whitespace
   - Outputs processed CSV

2. **Model Training** (`src/train.py`)
   - Tokenizes text data
   - Creates embeddings (128-dim)
   - Builds Bidirectional RNN with 128 units
   - Trains on 80% data, validates on 20%
   - Generates training plots and confusion matrix

3. **Evaluation** (`src/eval.py`)
   - Tests model performance
   - Generates evaluation metrics

4. **Web Interface** (`app.py`)
   - Streamlit application
   - Real-time prediction interface
   - Shows top-3 predictions with confidence scores

## 🛠️ Setup Instructions

### Prerequisites

- Python 3.8+
- pip or conda

### Installation

1. **Clone/Navigate to the project**

   ```bash
   cd /path/to/RNN-News-Classifier
   ```

2. **Create a virtual environment (optional but recommended)**

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### Step 1: Preprocess the Data

```bash
python src/preprocess.py
```

This will:

- Read the raw JSON dataset
- Clean and filter the text
- Generate `data/processed_news.csv`

### Step 2: Train the Model

```bash
python src/train.py
```

This will:

- Load processed data
- Tokenize and pad sequences
- Train the RNN model
- Save model artifacts to `model/` directory:
  - `news_rnn_model.h5` - Trained model
  - `tokenizer.pkl` - Text tokenizer
  - `encoder.pkl` - Label encoder
  - `training_plot.png` - Training/validation curves
  - `confusion_matrix.png` - Confusion matrix visualization

### Step 3: Evaluate the Model

```bash
python src/eval.py
```

This will generate evaluation metrics and performance statistics.

### Step 4: Run the Web Interface

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501` and start classifying news headlines!

## 📁 Project Structure

```
RNN-News-Classifier/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── app.py                             # Streamlit web interface
├── data/
│   ├── News_Category_Dataset_v3.json # Raw dataset
│   └── processed_news.csv            # Processed data (after preprocessing)
├── model/
│   ├── news_rnn_model.h5            # Trained RNN model
│   ├── tokenizer.pkl                # Tokenizer object
│   ├── encoder.pkl                  # Label encoder
│   ├── training_plot.png            # Training history plot
│   └── confusion_matrix.png         # Confusion matrix
└── src/
    ├── preprocess.py                # Data preprocessing script
    ├── train.py                     # Model training script
    └── eval.py                      # Model evaluation script
```

## 🧠 Model Architecture

- **Input**: Text sequences (max length: 120 tokens)
- **Embedding Layer**: 128-dimensional embeddings for 20,000 vocabulary
- **RNN Layer**: Bidirectional SimpleRNN with 128 units
- **Output**: 10 categories (softmax activation)

### Hyperparameters

- Vocabulary size: 20,000
- Max sequence length: 120
- Embedding dimension: 128
- RNN units: 128
- Batch size: 128
- Epochs: 10

## 📦 Dependencies

- **TensorFlow/Keras** - Deep learning framework
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning utilities
- **matplotlib & seaborn** - Visualization
- **streamlit** - Web interface
- **tqdm** - Progress bars
