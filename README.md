# Digital Signal and Image Management

### Machine Learning & Deep Learning for Biomedical Signal and Medical Image Analysis

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-111F68?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

## Project Overview

This repository explores the application of Digital Signal Processing (DSP), Machine Learning, and Deep Learning to biomedical signal analysis and medical imaging.

The project combines traditional signal processing techniques with modern deep learning architectures to address three biomedical applications:

- Heart sound classification
- Gastrointestinal polyp segmentation
- Gastrointestinal polyp detection

The implementation covers the complete machine learning lifecycle, including data preparation, signal and image preprocessing, feature engineering, model development, training, performance evaluation, and prediction visualization.

Developed as part of the MSc in Data Science at the University of Milano-Bicocca.

## Projects at a Glance

| Project | Application | Models |
|---|---|---|
| [Heartbeat Classification](./Task%201%20-%20Heartbeat%20classification/) | Biomedical Signal Processing | Random Forest, CNN |
| [Polyp Segmentation](./Task%202-Polyp_Segmentation/) | Semantic Segmentation | Custom U-Net |
| [Polyp Detection](./Task%203-%20Polyp-Detection/) | Object Detection | YOLOv8 Nano |

## Performance Highlights

![Accuracy](https://img.shields.io/badge/Random_Forest_Accuracy-71%25-blue?style=for-the-badge)
![Dice](https://img.shields.io/badge/U--Net_Dice-80.08%25-green?style=for-the-badge)
![mAP](https://img.shields.io/badge/YOLO_mAP50-95.90%25-orange?style=for-the-badge)

| Project | Model | Evaluation Metric | Result | Split |
|---|---|---|---:|---|
| Heartbeat Classification | Random Forest | Accuracy | 71% | Validation |
| Heartbeat Classification | Random Forest | Macro F1-score | 71% | Validation |
| Heartbeat Classification | Weighted CNN | Unhealthy Class Recall | 97% | Validation |
| Polyp Segmentation | U-Net | Dice Coefficient | 80.08% | Test |
| Polyp Segmentation | U-Net | IoU | 67.26% | Test |
| Polyp Detection | YOLOv8 Nano | Precision | 92.64% | Test |
| Polyp Detection | YOLOv8 Nano | Recall | 92.26% | Test |
| Polyp Detection | YOLOv8 Nano | mAP@50 | 95.90% | Test |
| Polyp Detection | YOLOv8 Nano | mAP@50-95 | 75.58% | Test |

These metrics are task-specific and should not be interpreted as directly comparable accuracy scores.

---

## 01. Heartbeat Classification

### Objective

Develop an automated classification pipeline to distinguish healthy and unhealthy heart sound recordings using digital signal processing, machine learning, and deep learning.

### Dataset

Phonocardiogram (PCG) audio recordings in WAV format.

| Dataset Parameter | Value |
|---|---:|
| Training Recordings | 3,240 |
| Validation Recordings | 301 |
| CNN Training Beat Segments | 64,597 |
| CNN Validation Beat Segments | 5,961 |
| Number of Classes | 2 |

### Methodology

- Biomedical signal preprocessing
- Band-pass filtering
- Peak detection
- Heartbeat segmentation
- Mel-Frequency Cepstral Coefficients (MFCC)
- Random Forest classification
- Convolutional Neural Network (CNN)
- Class-weighted training
- Model performance evaluation

### Processing Pipeline

Heart Sound Acquisition → Signal Preprocessing → Beat Segmentation → Feature Extraction → Classification → Evaluation

### Notebook Visualizations

The following figures are extracted directly from the heartbeat classification notebook.

![Notebook figure 1](./Task%201%20-%20Heartbeat%20classification/visualizations/figure_001.png)

![Notebook figure 2](./Task%201%20-%20Heartbeat%20classification/visualizations/figure_002.png)

![Notebook figure 3](./Task%201%20-%20Heartbeat%20classification/visualizations/figure_003.png)

![Notebook figure 4](./Task%201%20-%20Heartbeat%20classification/visualizations/figure_004.png)

![Notebook figure 5](./Task%201%20-%20Heartbeat%20classification/visualizations/figure_005.png)

![Notebook figure 6](./Task%201%20-%20Heartbeat%20classification/visualizations/figure_006.png)

![Notebook figure 7](./Task%201%20-%20Heartbeat%20classification/visualizations/figure_007.png)

### Experimental Results

| Evaluation Metric | Random Forest | CNN | Weighted CNN |
|---|---:|---:|---:|
| Accuracy | **71%** | 55% | 63% |
| Macro Precision | 72% | 69% | **74%** |
| Macro Recall | **71%** | 55% | 63% |
| Macro F1-score | **71%** | 45% | 59% |
| Unhealthy Class Recall | 64% | 12% | **97%** |
| Unhealthy Class F1-score | 69% | 22% | **73%** |

### Classification Evaluation

See the notebook visualizations above and the numerical evaluation table for the saved experimental outputs.

### Class Imbalance Analysis

| Class | Training Segments | Distribution |
|---|---:|---:|
| Healthy | 51,353 | 79.5% |
| Unhealthy | 13,244 | 20.5% |
| Total | 64,597 | 100% |

Class-weighted training was introduced to increase the importance of the minority class during model optimization.

### Key Findings

- Random Forest achieved 71% validation accuracy and macro F1-score.
- The standard CNN achieved only 12% recall for unhealthy heartbeats.
- Class-weighted training increased unhealthy-class recall from 12% to 97%.
- Healthy-class recall decreased from 98% to 30%, demonstrating a trade-off between sensitivity and specificity.
- Different validation segment counts limit direct comparison between Random Forest and CNN experiments.

### Outcome

The experiments demonstrate the importance of signal preprocessing, feature engineering, class imbalance management, and appropriate evaluation metrics in biomedical classification.

[View Notebook](./Task%201%20-%20Heartbeat%20classification/Heartbeat_Classification.ipynb) |
[Project Documentation](./Task%201%20-%20Heartbeat%20classification/README_Heartbeat_Analysis.md)

---

## 02. Polyp Segmentation

### Objective

Develop a deep learning model capable of identifying the pixel-wise location of gastrointestinal polyps in endoscopic images using semantic segmentation.

### Dataset

Kvasir-SEG Dataset.

| Dataset Parameter | Value |
|---|---:|
| Original Images | 1,000 |
| Original Training Images | 700 |
| Training Images After Augmentation | 2,800 |
| Validation Images | 150 |
| Test Images | 150 |
| Image Resolution | 256 x 256 |
| Random Seed | 42 |

The dataset was divided into 70% training, 15% validation, and 15% testing.

Data augmentation was applied exclusively to the training set after splitting.

### Methodology

- Medical image preprocessing
- Image resizing and normalization
- Binary segmentation mask generation
- Horizontal flipping
- Random rotation
- Brightness and contrast augmentation
- Custom U-Net architecture
- Encoder-decoder network with skip connections
- Binary Cross-Entropy and Dice Loss
- Early stopping
- Learning rate scheduling

### Processing Pipeline

Endoscopic Images → Image Preprocessing → Data Augmentation → U-Net → Predicted Segmentation Masks → Evaluation

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | Custom U-Net |
| Model Parameters | Approximately 7.77 million |
| Batch Size | 8 |
| Initial Learning Rate | 0.0001 |
| Maximum Epochs | 50 |
| Completed Epochs | 43 |
| Best Epoch | 28 |
| Loss Function | BCE + Dice Loss |
| Model Selection | Best Validation Dice |
| Framework | TensorFlow / Keras |

### Experimental Results

| Evaluation Metric | Result |
|---|---:|
| Best Validation Dice | 81.89% |
| **Test Dice Coefficient** | **80.08%** |
| **Test Intersection over Union (IoU)** | **67.26%** |
| Test Loss | 0.2743 |
| Test Images | 150 |

### Qualitative Results: Actual vs Predicted Images

The following figures are original saved outputs from the U-Net notebook, retained in their original layout.

![Notebook figure 1](./Task%202-Polyp_Segmentation/U-Net/predictions/figure_001.png)

![Notebook figure 2](./Task%202-Polyp_Segmentation/U-Net/predictions/figure_002.png)

![Notebook figure 3](./Task%202-Polyp_Segmentation/U-Net/predictions/figure_003.png)

### Training Performance

<p align="center">
  <img src="./Task%202-Polyp_Segmentation/U-Net/training_curves.png" width="100%" alt="U-Net training and validation loss and Dice coefficient">
</p>

*Training and validation loss (BCE + Dice) and Dice coefficient across training epochs.*

### Results Analysis

The training Dice coefficient reached approximately 98.8%, while the validation Dice coefficient stabilized around 81%.

The difference between training and validation performance indicates overfitting.

Nevertheless, the best validation Dice of 81.89% and test Dice of 80.08% demonstrate relatively consistent performance across the held-out datasets.

### Outcome

The trained U-Net generates pixel-level segmentation masks for gastrointestinal polyps, demonstrating the application of deep learning to medical image segmentation.

[View Notebook](./Task%202-Polyp_Segmentation/Polyp_Segmentation.ipynb) |
[Project Documentation](./Task%202-Polyp_Segmentation/README_Polyp_Segmentation.md) |
[Test Metrics](./Task%202-Polyp_Segmentation/U-Net/test_metrics.txt)

---

## 03. Polyp Detection

### Objective

Detect and localize gastrointestinal polyps in endoscopic images using a lightweight deep learning object detection framework.

### Dataset

Kvasir-SEG Dataset, with bounding box annotations generated from the original segmentation masks.

| Dataset Parameter | Value |
|---|---:|
| Original Images | 1,000 |
| Training Images After Augmentation | 2,800 |
| Validation Images | 150 |
| Test Images | 150 |
| Test Object Instances | 155 |
| Object Classes | 1 |
| Image Resolution | 256 x 256 |

### Methodology

- Medical image preprocessing
- Automated bounding box annotation generation
- OpenCV contour detection
- YOLO annotation format conversion
- Data augmentation
- YOLOv8 Nano architecture
- Transfer learning
- Bounding box prediction
- Object detection performance evaluation

### Processing Pipeline

Endoscopic Images → Data Preparation → Annotation Generation → YOLOv8 Training → Polyp Detection → Evaluation

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | YOLOv8 Nano |
| Model Parameters | Approximately 3.01 million |
| Training Strategy | Transfer Learning |
| Optimizer | AdamW |
| Initial Learning Rate | 0.001 |
| Batch Size | 16 |
| Training Epochs | 50 |
| Image Resolution | 256 x 256 |
| GPU | NVIDIA L4 |
| Framework | Ultralytics / PyTorch |

### Experimental Results

| Evaluation Metric | Validation | Test |
|---|---:|---:|
| Precision | 91.70% | **92.64%** |
| Recall | 93.10% | **92.26%** |
| mAP@50 | 93.90% | **95.90%** |
| mAP@50-95 | 73.80% | **75.58%** |

### Qualitative Results: Actual vs Predicted Images

The following figure is the original saved visualization from the YOLOv8 notebook.

![Notebook figure 1](./Task%203-%20Polyp-Detection/YOLO/predictions/figure_001.png)

### Inference Performance

| Metric | Time per Image |
|---|---:|
| Preprocessing | 0.5 ms |
| Model Inference | 4.1 ms |
| Postprocessing | 0.7 ms |
| Total | 5.3 ms |

Measured during test evaluation on an NVIDIA L4 GPU.

### Training Performance

<p align="center">
  <img src="./Task%203-%20Polyp-Detection/YOLO/results.png" width="100%" alt="YOLO training loss, validation loss, precision, recall and mAP curves">
</p>

*Saved YOLO training visualization showing bounding box loss, classification loss, distribution focal loss, precision, recall, and mean average precision.*

Note: The saved training visualization appears to represent a shorter training run than the 50-epoch experiment reported in the notebook. The evaluation metrics are taken from the notebook's saved test results.

### Results Analysis

The YOLOv8 Nano model achieved a test mAP@50 of 95.90% and mAP@50-95 of 75.58%.

The relatively consistent validation and test results indicate generalization within the evaluated dataset.

Further evaluation on independent datasets and polyp-free images is required to assess real-world detection performance.

### Outcome

The model automatically detects and localizes gastrointestinal polyps using bounding boxes, demonstrating the application of lightweight object detection architectures to medical imaging.

[View Notebook](./Task%203-%20Polyp-Detection/Polyp_Detection.ipynb) |
[Project Documentation](./Task%203-%20Polyp-Detection/README_Polyp_Detection.md)

---

## Technologies & Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | NumPy, Pandas |
| Signal Processing | Librosa, SciPy |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Computer Vision | OpenCV, U-Net, Ultralytics YOLOv8 |
| Visualization | Matplotlib |
| Development | Jupyter Notebook, Google Colab, VS Code |
| Version Control | Git, GitHub, Git LFS |

---

## Repository Structure

```text
Digital-Signal-and-Image-Management/
│
├── Task 1 - Heartbeat classification/
│   ├── Heartbeat_Classification.ipynb
│   ├── README_Heartbeat_Analysis.md
│   └── visualizations/
│
├── Task 2-Polyp_Segmentation/
│   ├── Polyp_Segmentation.ipynb
│   ├── preprocess.py
│   ├── README_Polyp_Segmentation.md
│   └── U-Net/
│       ├── best_model.keras
│       ├── test_metrics.txt
│       ├── training_curves.png
│       └── predictions/
│
├── Task 3- Polyp-Detection/
│   ├── Polyp_Detection.ipynb
│   ├── preprocess.py
│   ├── README_Polyp_Detection.md
│   └── YOLO/
│       ├── best.pt
│       ├── results.png
│       └── predictions/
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

### 4. Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn scipy librosa opencv-python tensorflow ultralytics jupyter tqdm
```

Refer to the individual notebooks for additional dependencies and environment configurations.

### 5. Prepare the Datasets

Obtain the corresponding datasets and update the dataset paths in the notebooks.

The medical image preprocessing scripts support image resizing, dataset splitting, augmentation, segmentation mask generation, and YOLO annotation generation.

### 6. Run the Notebooks

Open the repository using Visual Studio Code, Jupyter Notebook, or Google Colab.

Navigate to the corresponding project folder and follow its documentation for data preparation, training, inference, and evaluation.

---

## Technical Competencies

- Digital Signal Processing
- Biomedical Signal Analysis
- Medical Image Processing
- Feature Extraction and Engineering
- Supervised Machine Learning
- Deep Learning
- Convolutional Neural Networks
- Class Imbalance Management
- Semantic Segmentation
- Object Detection
- Transfer Learning
- Data Augmentation
- Model Training and Optimization
- Model Performance Evaluation
- Qualitative and Quantitative Analysis
- Git and Version Control

---

## Limitations and Future Work

- Standardize heartbeat validation samples across classification models.
- Adapt the CNN output layer specifically to binary classification.
- Investigate alternative class imbalance strategies.
- Reduce U-Net overfitting through regularization and architectural improvements.
- Verify patient-level dataset independence where identifiers are available.
- Evaluate the models on independent external datasets.
- Include polyp-free images in future detection experiments.
- Improve reproducibility through version-pinned dependencies and configurable dataset paths.
- Investigate additional segmentation and object detection architectures.

The models have not been clinically validated and are not intended for clinical diagnosis or medical decision-making.

---

## Academic Background

**University of Milano-Bicocca**

- Programme: MSc in Data Science
- Course: Digital Signal and Image Management
- Project Areas: Biomedical Signal Processing, Machine Learning, Deep Learning, and Medical Computer Vision

---

## Author

**Hussein Mohammed Hussein**

MSc Data Science | Machine Learning | Artificial Intelligence

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Husseinmoha)[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/hussein-mohammed-hussein-308b0b139/)

---

## Usage

This repository is intended for educational and academic research purposes. Third-party datasets, pretrained models, and research resources remain subject to their respective licenses and usage conditions.
