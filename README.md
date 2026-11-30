# Digital Signal and Image Management

### Machine Learning & Deep Learning for Biomedical Signal and Medical Image Analysis

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLOv8-111F68?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

## Project Overview

This repository explores the application of Digital Signal Processing (DSP), Machine Learning, and Deep Learning to biomedical signal analysis and medical imaging.

The project covers three independent applications, combining traditional signal processing techniques with modern deep learning architectures for classification, semantic segmentation, and object detection.

Developed as part of the MSc in Data Science at the University of Milano-Bicocca.

## Projects at a Glance

| Project | Application | Models |
|---|---|---|
| Heartbeat Classification | Biomedical Signal Processing | Random Forest, CNN |
| Polyp Segmentation | Semantic Segmentation | Custom U-Net |
| Polyp Detection | Object Detection | YOLOv8 Nano |

---

## 01. Heartbeat Classification

### Objective

Develop an automated classification pipeline to distinguish healthy and unhealthy heart sound recordings using signal processing, machine learning, and deep learning.

### Methodology

- Biomedical signal preprocessing
- Band-pass filtering
- Peak detection
- Heartbeat segmentation
- Mel-Frequency Cepstral Coefficients (MFCC)
- Random Forest classification
- Convolutional Neural Network (CNN)
- Model performance evaluation

### Dataset

Heart sound recordings in WAV format.

### Workflow

Heart Sound Acquisition → Signal Preprocessing → Beat Segmentation → Feature Extraction → Classification → Evaluation

### Outcome

The project investigates how signal preprocessing, feature extraction, and machine learning can support automated heart sound classification.

[Explore Heartbeat Classification](./Task%201%20-%20Heartbeat%20classification/)

---

## 02. Polyp Segmentation

### Objective

Develop a deep learning model capable of identifying the pixel-wise location of gastrointestinal polyps in endoscopic images.

### Methodology

- Medical image preprocessing
- Binary segmentation mask generation
- Custom U-Net architecture
- Encoder-decoder network
- Dice Loss
- Intersection over Union (IoU)
- Model training and evaluation

### Dataset

Kvasir-SEG Dataset.

### Workflow

Endoscopic Images → Image Preprocessing → U-Net → Segmentation Masks → Performance Evaluation

### Outcome

The model generates pixel-level segmentation masks to identify polyp regions in endoscopic images, demonstrating the potential of deep learning for computer-assisted medical image analysis.

### Training Results

![U-Net Training Curves](./Task%202-Polyp_Segmentation/U-Net/training_curves.png)

[Explore Polyp Segmentation](./Task%202-Polyp_Segmentation/)

---

## 03. Polyp Detection

### Objective

Detect and localize gastrointestinal polyps in endoscopic images using a deep learning object detection framework.

### Methodology

- Image preprocessing
- YOLOv8 Nano architecture
- Transfer learning
- Data augmentation
- Bounding box prediction
- Object detection performance evaluation

### Dataset

Kvasir Dataset.

### Workflow

Endoscopic Images → Data Preparation → YOLOv8 Training → Bounding Box Prediction → Evaluation

### Outcome

The model predicts bounding boxes around polyps, demonstrating the application of object detection techniques to medical imaging.

### Training Results

![YOLO Training Results](./Task%203-%20Polyp-Detection/YOLO/results.png)

[Explore Polyp Detection](./Task%203-%20Polyp-Detection/)

---

## Technologies & Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | NumPy, Pandas |
| Signal Processing | Librosa |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, U-Net, YOLOv8 |
| Visualization | Matplotlib |
| Development | Jupyter Notebook, Google Colab |
| Version Control | Git, GitHub, Git LFS |

---

## Repository Structure

```text
Digital-Signal-and-Image-Management/
│
├── Task 1 - Heartbeat classification/
│   ├── Heartbeat_Classification.ipynb
│   └── README_Heartbeat_Analysis.md
│
├── Task 2-Polyp_Segmentation/
│   ├── Polyp_Segmentation.ipynb
│   ├── preprocess.py
│   ├── README_Polyp_Segmentation.md
│   └── U-Net/
│       ├── best_model.keras
│       ├── test_metrics.txt
│       └── training_curves.png
│
├── Task 3- Polyp-Detection/
│   ├── Polyp_Detection.ipynb
│   ├── preprocess.py
│   ├── README_Polyp_Detection.md
│   └── YOLO/
│       ├── best.pt
│       └── results.png
│
├── .gitattributes
├── .gitignore
└── README.md
```

Additional Jupyter notebooks contain coursework exercises related to digital signal and image management.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Husseinmoha/Digital-Signal-and-Image-Management-main.git
```

### 2. Navigate to the Project

```bash
cd Digital-Signal-and-Image-Management-main
```

### 3. Download Trained Models

The trained models are managed using Git Large File Storage (Git LFS).

```bash
git lfs install
git lfs pull
```

### 4. Run the Notebooks

Open the repository using Visual Studio Code, Jupyter Notebook, or Google Colab.

Navigate to the corresponding project folder and follow its documentation for dataset preparation, dependencies, training, and evaluation.

---

## Technical Competencies

- Digital Signal Processing
- Biomedical Signal Analysis
- Medical Image Processing
- Feature Extraction and Engineering
- Supervised Machine Learning
- Deep Learning
- Convolutional Neural Networks
- Semantic Segmentation
- Object Detection
- Transfer Learning
- Model Training and Evaluation
- Git and Version Control

---

## Limitations

This project was developed for academic and research purposes. The models have not been clinically validated and are not intended for clinical diagnosis or medical decision-making.

---

## Academic Background

**University of Milano-Bicocca**

- Programme: MSc in Data Science
- Course: Digital Signal and Image Management

---

## Author

**Hussein Mohammed Hussein**

MSc Data Science | Machine Learning | Artificial Intelligence

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/Husseinmoha)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/hussein-mohammed-hussein-308b0b139/)

---

## Usage

This repository is intended for educational and academic research purposes. Third-party datasets and resources remain subject to their respective licenses and usage conditions.