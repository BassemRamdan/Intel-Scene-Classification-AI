# Neural Network Project: CNN vs FFNN Architecture Comparison 🧠

An end-to-end Deep Learning project for Image Classification, featuring a Jupyter Notebook for rigorous analysis and a Streamlit web application for interactive model evaluation.

## 📁 Project Structure

```text
Neural Project/
│
├── app/
│   ├── app.py             # Main Streamlit web application
│   └── model_utils.py     # PyTorch model definitions & prediction utilities
│
├── data/
│   └── Dataset/           # Intel Image Classification dataset (train/test/pred)
│
├── models/                # Saved model weights & training logs
│   ├── cnn_model_weights.pth
│   ├── ffnn_model_weights.pth
│   ├── cnn_history.json
│   └── ffnn_history.json
│
├── notebooks/
│   └── Project.ipynb      # Main Jupyter Notebook (EDA, Preprocessing, Training, Analysis)
│
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## ✨ Features
1. **Jupyter Analysis Notebook**: Comprehensive Exploratory Data Analysis (EDA), Data Augmentation, Custom Training Loop with Early Stopping, and detailed comparison between CNN and FFNN using Matplotlib/Seaborn.
2. **Interactive Web App**: A beautiful Streamlit dashboard to visualize data, predict new user-uploaded images in real-time, and compare model architectures side-by-side.

## 🚀 How to Run the Web App

1. Ensure all dependencies are installed:
   ```bash
   pip install -r requirements.txt
   pip install streamlit
   ```

2. Navigate to the `app/` directory:
   ```bash
   cd app
   ```

3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## 📊 Dataset
This project uses the Intel Image Classification dataset containing 6 classes:
- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

Images are resized to 224x224 and normalized using ImageNet statistics for optimal PyTorch performance.

## ⚖️ Model Comparison
- **Feedforward Neural Network (FFNN)**: A dense network taking flattened image vectors. Tends to overfit faster due to massive parameter counts but serves as an excellent baseline.
- **Convolutional Neural Network (CNN)**: A deep learning architecture leveraging spatial hierarchies and weight sharing. Achieves significantly higher validation accuracy and robustness.
