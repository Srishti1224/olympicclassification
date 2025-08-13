# olympicclassification
video classification using i3d model

## 📌 Overview

This project implements a **sports video classification system** using the **Inflated 3D ConvNet (I3D)** model, a state-of-the-art deep learning architecture for action recognition. The system processes raw video data, extracts spatiotemporal features, and classifies the videos into predefined sports categories. The dataset used contains **1,189 sports videos**, with additional preprocessing, annotation, and dataset management steps.

## 🎯 Objectives

* Classify sports videos into action categories using the I3D model.
* Preprocess and standardize videos for deep learning input.
* Implement efficient data handling with Google Drive integration in Google Colab.
* Provide performance evaluation using classification metrics and confusion matrix.

## 🛠 Features

* **I3D Model from TensorFlow Hub** for 3D convolutional feature extraction.
* **Video Preprocessing Pipeline** using OpenCV for frame extraction and resizing.
* **Dataset Splitting** into training, validation, and test sets.
* **Google Drive Integration** with error handling for Colab environments.
* **Performance Metrics** including classification report and confusion matrix.
* **Configurable Parameters** for batch size, epochs, learning rate, and frame count.

## 📂 Project Structure

```
├── main.ipynb / main.py       # Main implementation file
├── README.md                  # Project documentation
└── dataset/                   # Sports video dataset
    ├── train/
    ├── validation/
    └── test/
```

## 📊 Dataset

* Total videos: 1,189
* Format: Videos organized by class folders inside the dataset directory.

## ⚙️ Installation & Setup

1. Clone the repository (if applicable) or upload project files to Google Colab.
2. Install dependencies:

   ```bash
   pip install tensorflow-hub opencv-python scikit-learn seaborn tqdm
   ```
3. Mount Google Drive (for Colab):

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

🖥 Usage
1. Set Configuration in the `CONFIG` dictionary:
   * Dataset path
   * Batch size
   * Number of epochs
   * Learning rate
   * Frame count and image size
2. Run the preprocessing pipeline to extract frames from videos.
3. Load the I3D model from TensorFlow Hub.
4. Train the model with the training set, validate on the validation set.
5. Evaluate performance on the test set.

🧠 Model Details
* Model: Inflated 3D ConvNet (I3D)
* Source: TensorFlow Hub
* Input Shape: `(FRAME_COUNT, IMG_SIZE[0], IMG_SIZE[1], 3)`
* Output: Class probabilities for sports categories
* Loss Function: Categorical Crossentropy
* Optimizer: Adam

📈 Evaluation Metrics

* Accuracy
* Precision, Recall, F1-score
* Confusion Matrix (visualized with Seaborn)

📋 Requirements

* Python 3.8+
* TensorFlow 2.x
* TensorFlow Hub
* OpenCV
* scikit-learn
* seaborn
* tqdm
* Google Colab
