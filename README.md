# Neural-Sentiment-Dynamics

## Project Overview
This project explores deep learning architectures for binary sentiment classification on the Rotten Tomatoes dataset. It implements and compares two distinct neural network models: a **Deep Averaging Network (DAN)** and a **Convolutional Neural Network (CNN)**.

Building upon linear classifiers, this project leverages **PyTorch** and pre-trained **GloVe word embeddings** to capture semantic meaning and local dependencies in text, achieving higher accuracy and robustness.

## Dataset
* **Source:** Movie review snippets from Rotten Tomatoes (Socher et al., 2013).
* **Task:** Binary classification (0 for negative, 1 for positive).
* [cite_start]**Embeddings:** Pre-trained GloVe vectors (300-dimensional) used to initialize the embedding layers[cite: 3767].

## Models Implemented

### [cite_start]1. Deep Averaging Network (DAN) [cite: 3762]
A feed-forward neural network that averages word embeddings across a sentence before passing them through a non-linear transformation.
* **Architecture:** Embedding Layer (Frozen GloVe) $\rightarrow$ Average Pooling $\rightarrow$ Linear $\rightarrow$ ReLU $\rightarrow$ Linear (Output).
* [cite_start]**Optimization:** Trained using Adam optimizer with a learning rate of 0.001[cite: 3789].
* [cite_start]**Batching:** Implemented batch processing (Batch Size: 32) which significantly reduced training time from ~14s to ~1.8s without compromising accuracy[cite: 3802].

### [cite_start]2. Convolutional Neural Network (CNN) [cite: 3958]
A 1D Convolutional network inspired by Yoon Kim (2014) to capture local n-gram features.
* [cite_start]**Architecture:** Embedding Layer (Frozen GloVe) $\rightarrow$ Conv1D (100 filters, kernel size 3) $\rightarrow$ ReLU $\rightarrow$ MaxPool1D $\rightarrow$ Linear (Output)[cite: 3966].
* **Key Feature:** effectively identifies informative keywords and phrases regardless of their position in the sentence.

## Results
The models were evaluated on the Development Set. The **CNN model** achieved the highest accuracy, slightly outperforming the DAN.

| Model | Configuration | Dev Accuracy | Key Observation |
| :--- | :--- | :--- | :--- |
| **DAN** | Hidden Size=10, LR=0.001 | 77.52% | [cite_start]Surprisingly robust even with small hidden dimensions[cite: 3869]. |
| **DAN** | **Hidden Size=100, LR=0.001** | **77.64%** | [cite_start]**Best DAN Performance.** Optimal balance of capacity and generalization[cite: 3865]. |
| **DAN** | Random Embeddings | 76.61% | [cite_start]Lower accuracy and severe overfitting (99.7% train acc) compared to frozen GloVe[cite: 3853, 3856]. |
| **CNN** | **100 Filters, Kernel=3** | **78.21%** | [cite_start]**Best Overall.** Captured local context better than averaging[cite: 4028]. |
| **CNN** | 150 Filters, Kernel=3 | 75.11% | [cite_start]Performance dropped due to overfitting with increased complexity[cite: 4020, 4023]. |

## Key Findings
1.  **Impact of Embeddings:** Using frozen GloVe embeddings acted as a powerful regularizer. [cite_start]Training embeddings from scratch led to massive overfitting (near 100% training accuracy) but lower generalization[cite: 3858].
2.  [cite_start]**Efficiency of Batching:** Vectorizing operations via batching provided a **7x speedup** in training time[cite: 3803].
3.  [cite_start]**Model Complexity:** The CNN outperformed the DAN by capturing local features (like "not good"), but it was much more prone to overfitting, as evidenced by the widening gap between training and dev loss curves[cite: 3971, 4030].
4.  [cite_start]**Robustness:** The DAN was remarkably robust to hyperparameter changes, maintaining high performance across hidden sizes ranging from 10 to 200[cite: 3873].

## Project Structure
* `models.py`: Defines the `DAN` and `CNN` PyTorch modules and the `NeuralSentimentClassifier` wrapper.
* `neural_sentiment_classifier.py`: Driver script for training, batching, and evaluation.
* `sentiment_data.py`: Handles data loading and Word Embeddings (with padding for batching).
* `utils.py`: Utility classes for indexing.

## How to Run

**Train Deep Averaging Network (Best Config):**

* python neural_sentiment_classifier.py --model DAN --hidden_size 100 --lr 0.001 --batch_size 32

**Train Convolutional Neural Network:**

* python neural_sentiment_classifier.py --model CNN --lr 0.001

## How to Run

Python 3.5+

PyTorch

Numpy