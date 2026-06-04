# 🧠 Mental Health Emotion Detector

A deep learning-based application designed to detect emotions from text and provide supportive mental health context. Built with **DistilBERT**, **Hugging Face Transformers**, and **Gradio**.

## ✨ Features
- **Emotion Recognition**: Detects 6 core emotions: Sadness, Joy, Love, Anger, Fear, and Surprise.
- **Mental Health Insights**: Provides tailored advice and emotional context for each detected emotion.
- **Deep Learning Core**: Fine-tuned DistilBERT model for high accuracy and fast inference.
- **Interactive UI**: A modern, responsive Gradio interface for easy experimentation.

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Virtual Environment (recommended)

### Installation
1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd mental-health-emotion-detector
   ```

2. Activate your virtual environment and install dependencies:
   ```bash
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

### 🏋️ Model Training
The model is fine-tuned on the `dair-ai/emotion` dataset. To re-train or fine-tune:
```bash
python src/train.py
```

### 💻 Running the App
Launch the interactive web interface:
```bash
python app.py
```

## 🛠️ Technology Stack
- **Model Architecture**: DistilBERT (`distilbert-base-uncased`)
- **Frameworks**: PyTorch, Hugging Face Transformers, Datasets
- **UI/UX**: Gradio (Soft Theme)
- **Data Analysis**: Pandas, Scikit-learn

## 📄 License
This project is open-source and intended for educational and supportive purposes.

---
*Disclaimer: This tool is not a substitute for professional medical advice, diagnosis, or treatment for the people.*
