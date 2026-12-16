# Handwritten Digit Recognition: Traditional Machine Learning vs. Deep Learning

**Repository:** `12534783_handwritten-digit-recognition`  
**Matriculation Number:** 12534783  
**Course:** Applied Deep Learning  
**Project Type:** Beat the Classics

## 1. Project Overview

This project compares traditional machine-learning methods with a Convolutional Neural Network (CNN) for image classification.

The main research question is:

> How do traditional machine-learning approaches and a CNN compare when recognising images across different datasets, both on clean images and under controlled image distortions?

The project investigates three approaches:

1. Logistic Regression — a traditional classifier using raw pixel values.
2. HOG + SVM — a traditional approach using engineered image features and a Support Vector Machine.
3. Convolutional Neural Network (CNN) — a deep-learning approach that learns visual features directly from images.

The goal is to compare their classification performance, computational cost, and robustness to image distortions.

## 2. Project Type: Beat the Classics

The project compares traditional machine-learning algorithms against a deep-learning model.

Each approach is trained independently on each dataset. This results in nine primary model/dataset combinations.

The comparison focuses on:
- Classification accuracy and other evaluation metrics.
- Training and inference time.
- Differences in performance across datasets.
- Common classification errors.
- Robustness when images are distorted.

The project does not assume that the CNN will always perform best. The experimental results will determine which approach performs better under each condition.

## 3. Datasets

Three grayscale image datasets are used. Each contains 60,000 training images and 10,000 test images, with image dimensions of 28 × 28 pixels and ten classes.

### 3.1 MNIST

MNIST contains handwritten digits from 0 to 9.

- Training images: 60,000
- Test images: 10,000
- Image dimensions: 28 × 28 pixels
- Number of classes: 10

Source: https://yann.lecun.com/exdb/mnist/

### 3.2 KMNIST

Kuzushiji-MNIST contains ten classes of handwritten Japanese Kuzushiji characters. It provides a different and more challenging recognition task than ordinary handwritten digits.

- Training images: 60,000
- Test images: 10,000
- Image dimensions: 28 × 28 pixels
- Number of classes: 10

Source: https://github.com/rois-codh/kmnist

### 3.3 Fashion-MNIST

Fashion-MNIST contains ten clothing categories, including T-shirts, trousers, dresses, coats, shoes and bags. It is designed as a drop-in replacement for MNIST.

- Training images: 60,000
- Test images: 10,000
- Image dimensions: 28 × 28 pixels
- Number of classes: 10

Source: https://github.com/zalandoresearch/fashion-mnist

### Why these datasets?

All three datasets share the same image dimensions and number of classes, making a comparison practical. However, their class labels have different meanings.

Each algorithm is therefore trained separately for each dataset. A model trained on MNIST is not reused as a classifier for KMNIST or Fashion-MNIST.

## 4. Methodology

### 4.1 Logistic Regression

Logistic Regression is used as the first traditional machine-learning baseline.

Each 28 × 28 image is flattened into a vector of 784 pixel values. Pixel values are normalised before training.

Implementation:
- Library: scikit-learn
- Classifier: `sklearn.linear_model.LogisticRegression`
- Solver: L-BFGS
- Hyperparameter tuning: regularisation strength (`C`)

### 4.2 HOG + SVM

HOG + SVM is the second traditional machine-learning approach.

It consists of two stages:

1. Histogram of Oriented Gradients (HOG) extracts image features such as local edge directions and shapes.
2. Support Vector Machine (SVM) classifies the extracted feature vectors.

Implementation:
- HOG library: scikit-image
- HOG function: `skimage.feature.hog`
- Classifier: scikit-learn `SVC`
- Initial kernel: RBF
- Hyperparameter tuning: SVM regularisation parameter (`C`), with other settings documented in the experiments.

### 4.3 Convolutional Neural Network

A custom CNN is implemented using TensorFlow/Keras.

The baseline architecture consists of:

1. Input layer: 28 × 28 × 1.
2. Convolutional layer with 32 filters and ReLU activation.
3. Max-pooling layer.
4. Convolutional layer with 64 filters and ReLU activation.
5. Max-pooling layer.
6. Flatten layer.
7. Dense layer with 128 units and ReLU activation.
8. Dropout layer.
9. Output layer with 10 units and softmax activation.

Initial training configuration:
- Optimiser: Adam.
- Learning rate: 0.001.
- Loss: sparse categorical cross-entropy.
- Batch size: 128.
- Training duration: up to 20 epochs.

An additional CNN architectural experiment is included to investigate the effect of Batch Normalization on performance.

## 5. Experimental Protocol

The same data-splitting protocol is used for each dataset:

| Split | Number of images |
|---|---:|
| Training | 48,000 |
| Validation | 12,000 |
| Official test | 10,000 |

The original 60,000 training images are split into training and validation sets using stratification and `random_state=42`.

The official test set remains separate and is used for final evaluation.

Validation data is used for model selection and hyperparameter tuning. Test performance is not used to select model settings.

Each approach is trained independently on all three datasets.

### 5.1 Image Conditions

Models are evaluated under the following conditions:

- **Clean:** Original, unmodified test images.
- **Distorted:** Controlled image distortions applied to test images.

The distortion experiments use documented settings and a fixed random seed where applicable. The same distortion-generation procedure is applied across the three datasets.

Distorted test images are used for robustness evaluation, not as additional training data.

## 6. Evaluation Metrics

The experiments evaluate more than accuracy alone.

The following measurements are recorded:

- Accuracy.
- Per-class precision.
- Per-class recall.
- Per-class F1-score.
- Confusion matrix.
- Model training time.
- Inference time, where measured.

The results will be compared across all nine model/dataset combinations and across clean and distorted image conditions.

The analysis will investigate:

- Which algorithm performs best on each dataset?
- Does the ranking of the algorithms change across datasets?
- Which dataset is most challenging?
- Which classes are most frequently confused?
- Does HOG + SVM outperform Logistic Regression?
- Which algorithm is most robust to distortions?
- What performance benefit does the CNN provide relative to its computational cost?

## 7. Current Experiment Status

The implementation has progressed beyond the original MNIST-only proposal.

| Dataset | Logistic Regression | HOG + SVM | CNN |
|---|---|---|---|
| MNIST | Completed | Completed | Completed |
| KMNIST | Completed | Completed | Completed |
| Fashion-MNIST | Completed | Completed | Completed |

Clean-image experiments and controlled-distortion experiments have been conducted across the three datasets.

The detailed experiment configurations, code, tuning results, classification reports and confusion matrices will be documented in the project documentation.

A consolidated comparison of all nine models and their distortion performance will be added after the individual experiment reports have been reviewed.

## 8. Software and Libraries

The project is implemented in Python.

Main libraries and tools:

- Python 3.12.10
- TensorFlow / Keras — CNN implementation and training.
- NumPy — numerical operations and image processing.
- scikit-learn — Logistic Regression, SVM, data splitting and evaluation metrics.
- scikit-image — HOG feature extraction.
- Matplotlib — visualisation.
- Joblib — saving and loading traditional machine-learning models.
- SciPy — image rotation for distortion experiments.
- Python standard library — file handling, timing and dataset loading.

The project dependencies are listed in `requirements.txt`. Install them from the repository root before running the experiments.

## 9. How to Run the Experiments

Run commands from the repository root using Python 3.12.10. Install dependencies once:

```powershell
python -m pip install -r requirements.txt
```

MNIST is loaded through TensorFlow/Keras and may be downloaded the first time it is used. KMNIST scripts read the `.npz` files in `datasets/kmnist/`; Fashion-MNIST scripts read the gzip files in `dataset fashion_mnist/data/`.

### MNIST

```powershell
python dataset_mnist/logistic_regression/explore_mnist.py
python dataset_mnist/logistic_regression/prepare_mnist.py

python dataset_mnist/logistic_regression/train_logistic.py
python dataset_mnist/logistic_regression/tune_logistic.py
# This clean evaluator loads the C=1 baseline, not the selected C=0.1 model.
python dataset_mnist/logistic_regression/evaluate_logistic.py

python dataset_mnist/hog_svm/train_hog_svm.py
python dataset_mnist/hog_svm/tune_hog_svm.py
python dataset_mnist/hog_svm/evaluate_hog_svm.py

python dataset_mnist/cnn/train_cnn.py
python dataset_mnist/cnn/evaluate_cnn.py

# Optional CNN V2 experiment
python dataset_mnist/cnn/train_cnn_v2.py
python dataset_mnist/cnn/evaluate_cnn_v2.py
python dataset_mnist/cnn/compare_cnn_validation.py

python dataset_mnist/mnist_distortion/evaluate_distortions_mnist.py
```

The MNIST Logistic Regression evaluator loads `logistic_model.pkl` (C=1); the selected C=0.1 model is `logistic_tuned_model.pkl`. Do not use that clean evaluator's output as the selected model's test result. The distortion evaluator loads the tuned C=0.1 Logistic Regression model, the tuned RBF SVM model (C=10, gamma=scale), and CNN V1. The clean HOG evaluator loads the baseline C=10, gamma=scale SVM, which has the selected configuration; the clean CNN evaluator loads CNN V1.

### KMNIST

```powershell
python datasets/kmnist/explore_kmnist.py
python datasets/kmnist/prepare_kmnist.py

python datasets/kmnist/logistic_regression/train_logistic_kmnist.py
python datasets/kmnist/logistic_regression/tune_logistic_kmnist.py
python datasets/kmnist/logistic_regression/evaluate_logistic_kmnist.py

python datasets/kmnist/hog_svm/train_hog_svm_kmnist.py
python datasets/kmnist/hog_svm/tune_hog_svm_kmnist.py
python datasets/kmnist/hog_svm/evaluate_hog_svm_kmnist.py

python datasets/kmnist/cnn/train_cnn_kmnist.py
python datasets/kmnist/cnn/evaluate_cnn_kmnist.py

python datasets/kmnist/distortion/evaluate_distortions_kmnist.py
```

The clean and distortion evaluators load the tuned C=0.1 Logistic Regression model, the tuned RBF SVM model (C=10, gamma=scale), and the KMNIST CNN model.

### Fashion-MNIST

Quote paths containing spaces in PowerShell:

```powershell
python "dataset fashion_mnist/explore_fashion_mnist.py"

python "dataset fashion_mnist/logistic_regression/train_logistic_fashion.py"
python "dataset fashion_mnist/logistic_regression/tune_logistic_fashion.py"
python "dataset fashion_mnist/logistic_regression/evaluate_logistic_fashion.py"

python "dataset fashion_mnist/hog_svm/extract_hog_features.py"
python "dataset fashion_mnist/hog_svm/train_svm_fashion.py"
python "dataset fashion_mnist/hog_svm/tune_svm_fashion.py"
python "dataset fashion_mnist/hog_svm/evaluate_svm_fashion.py"

python "dataset fashion_mnist/cnn/train_cnn_fashion.py"
python "dataset fashion_mnist/cnn/evaluate_cnn_fashion.py"

python "dataset fashion_mnist/distortion/evaluate_distortions_fashion.py"
```

There is no dedicated Fashion-MNIST preparation script; the scripts read the local gzip data directly. HOG feature extraction creates `hog_features.npz` and should be run before training or tuning the SVM if that cache needs rebuilding. The Logistic Regression evaluator loads the tuned C=0.1 model, and the HOG evaluator loads the tuned RBF SVM (C=100, gamma=scale). The CNN evaluator defaults to `cnn_fashion_baseline.keras`; the distortion evaluator also loads that baseline. Neither evaluator loads `cnn_fashion_no_dropout.keras`, so confirm the baseline is the intended final CNN before comparing it as the selected model.

Training and tuning scripts save artifacts beside the scripts; rerunning them may overwrite those artifacts. Evaluation scripts load the model files specified in their code.

## 10. Repository Organisation

The MNIST, KMNIST, and Fashion-MNIST experiments are grouped separately. Distortion helpers shared by all datasets stay in `shared/`.

```text
.
├── dataset_mnist/
│   ├── cnn/
│   ├── hog_svm/
│   ├── logistic_regression/
│   └── mnist_distortion/
├── datasets/
│   └── kmnist/
│       ├── cnn/
│       ├── distortion/
│       ├── hog_svm/
│       ├── logistic_regression/
│       ├── kmnist-test-imgs.npz
│       ├── kmnist-test-labels.npz
│       ├── kmnist-train-imgs.npz
│       ├── kmnist-train-labels.npz
│       ├── kmnist_classmap.csv
│       ├── explore_kmnist.py
│       └── prepare_kmnist.py
├── dataset fashion_mnist/
│   ├── cnn/
│   ├── data/
│   ├── distortion/
│   ├── hog_svm/
│   ├── logistic_regression/
│   └── explore_fashion_mnist.py
└── shared/
    └── distortions.py
```

## 11. Assignment 2: Hacking

Assignment 2 focuses on building a working end-to-end implementation, establishing baselines, conducting incremental experiments and documenting optimisation.

The project follows these practices:

- Separate training and evaluation procedures.
- Validation-based hyperparameter tuning.
- Independent training for each dataset.
- Clean and distorted test evaluation.
- Recording model configurations and experiment results.
- Documentation of the implementation and dependencies.
- Tests for important preprocessing and postprocessing functions.

### Error Metric and Target

**Primary performance metric:** Classification accuracy.

**Target accuracy:** To be finalised and documented for the project.

**Achieved accuracy:** To be reported in the consolidated results table, using the final clean test evaluations.

### Actual Time Spent

Actual time spent will be documented using the project work breakdown structure and updated before submission.

## 12. Future Work: Assignment 3

The next stage will focus on a small demonstration application.

A possible Gradio interface will allow users to:

- Select a dataset.
- Select a trained classification algorithm.
- Upload or draw an image.
- Display the predicted class.
- Display confidence scores where supported.

The application will load the model corresponding to the selected dataset and algorithm.

The final report and presentation will summarise the methodology, experimental results, comparisons, limitations and lessons learned.

## 13. References

- MNIST: https://yann.lecun.com/exdb/mnist/
- KMNIST: https://github.com/rois-codh/kmnist
- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
- TensorFlow CNN tutorial: https://www.tensorflow.org/tutorials/images/cnn
- scikit-learn documentation: https://scikit-learn.org/stable/
- scikit-image HOG documentation: https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html

---

**Project:** Handwritten Digit Recognition: Traditional Machine Learning vs. Deep Learning  
**Course:** Applied Deep Learning  
**Project Type:** Beat the Classics  
**Matriculation Number:** 12534783

I'll look at accuracy, training time and the kinds of mistakes each model makes. What I want to find out is whether the CNN is really better at reading handwritten digits, and if it is, whether that comes with a higher computational cost.

3. Related Research
3.1 Paper 1: Comparison of Classical Machine Learning Algorithms in the Task of Handwritten Digits Classification

Authors: Oleksandr Voloshchenko and Małgorzata Plechawska-Wójcik Year: 2021 Journal: Journal of Computer Sciences Institute, Volume 21, pages 279–286.

Journal article
Full-text PDF
DOI

Summary and relevance to my project

This paper compares several traditional machine learning algorithms on MNIST: Logistic Regression, Support Vector Machines, Decision Trees, Random Forests and k-Nearest Neighbours. The authors don't only look at accuracy. They also measure training speed, prediction speed and how heavily each algorithm loads the machine.

It's useful for me because it shows there are plenty of ways to recognise digits without deep learning, and it backs up my choice of Logistic Regression as a baseline to compare the CNN against.

3.2 Paper 2: Recognition of Handwritten Number using Convolutional Neural Network with TensorFlow

Authors: Vaibhav Taank, Atish Kumar and Ravi Sharma Year: 2024 Source: SSRN

Paper and abstract
DOI

Summary and relevance to my project

This paper uses a CNN built with TensorFlow to recognise handwritten numbers. CNNs work well for images because the convolutional layers pick up patterns like edges and shapes by themselves, instead of treating every pixel as unrelated.

For me it's a good example of how TensorFlow is used for this task, so it gives me a starting point for my own CNN.

Two notes. The paper uses a split of 42,000 training images and 28,000 test images, but I'll use the standard MNIST split instead. Also, the paper is on SSRN and I haven't been able to check whether it was peer reviewed.

3.3 What I Learned from the Papers

Together the papers show that digit recognition can be done with traditional machine learning and with deep learning. The traditional methods are a solid starting point, while CNNs can learn image features straight from the data.

So I'll compare Logistic Regression and a CNN on the same dataset. I don't want to assume one of them wins before I've tested it, so the results from my own experiments will decide that.

4. Dataset Description

I'll use the MNIST handwritten digits dataset, which is public and very commonly used for image classification.

It has 70,000 grayscale images of digits from 0 to 9, each 28 × 28 pixels. The standard split is 60,000 images for training and 10,000 for testing.

I'll load it directly through TensorFlow/Keras, so there's nothing to collect or label by hand. Before training I'll look at some of the images and labels, check the dimensions and normalise the pixel values.

Both models will use the same training and test data, which keeps the comparison meaningful.

Dataset source: MNIST dataset in the Keras documentation

5. Proposed Methodology
5.1 Traditional Machine Learning Model

I'll start with Logistic Regression as the baseline. Each 28 × 28 image gets flattened into a vector of 784 pixel values, and the model predicts which of the ten digit classes it belongs to. It's a fairly simple model, which makes it a good thing to compare the CNN against.

5.2 Deep Learning Model

For the deep learning side I'll build a CNN in TensorFlow/Keras. It will have convolutional layers to learn patterns from the images, followed by pooling and classification layers. I'll train it on the MNIST training set and try a few settings, like the learning rate and the number of epochs.

5.3 Evaluation and Comparison

Once both models are trained, I'll evaluate them on the same held-out test set and compare:

Accuracy: the share of digits classified correctly.
Confusion matrix: which digits get mixed up with which.
Training time: how long each model takes to train.

I'll keep the test set out of any tuning decisions so it doesn't leak into training. The results will go into a table or simple plots.

5.4 Simple Demonstration Application

If time allows, I'll build a small web app where you can draw a digit and get a prediction from the trained model. The app will convert the drawing into the format the model expects and show the predicted digit. It makes the project easier to demo than just showing accuracy numbers.

6. Work Breakdown Structure and Time Estimates

This is my first estimate of the time for the whole project. It might shift a bit once I start implementing.

Task	Planned work	Estimated time
Dataset collection and preparation	Load MNIST, inspect images and labels, prepare inputs	5 hours
Designing and building the models	Implement Logistic Regression and the CNN	7 hours
Training and fine-tuning	Train both models, try settings and record results	8 hours
Building the application	Create a drawing interface and connect the trained model	7 hours
Writing the final report	Explain methods, results and limitations	6 hours
Preparing the presentation	Slides, visualisations and a demo	5 hours
Total		38 hours
Breakdown of the Work

1. Dataset collection and preparation: 5 hours Load MNIST, look at sample images, check labels and dimensions, and prepare the pixel values for training.

2. Designing and building the models: 7 hours Implement the Logistic Regression baseline and the CNN, and set up the loss function, optimiser and evaluation metrics for the network.

3. Training and fine-tuning: 8 hours Train both models, compare results and try different CNN settings. I'll record accuracy, training time and confusion matrices.

4. Building the application: 7 hours Make a simple interface for drawing digits, connect it to the trained model and make sure the input is processed correctly before prediction.

5. Writing the final report: 6 hours Describe the dataset, explain the models, present the results and discuss how the two approaches differ. I'll also cover limitations and check the report for clarity and spelling.

6. Preparing the presentation: 5 hours Make slides on the idea, dataset, methods and results, plus a short demo if the app is working.

7. Expected Outcome

At the end I want two working models for digit recognition and a clear comparison of how they perform.

I expect this to help me understand how a traditional model and a CNN differ on image data. I'm not assuming the result in advance; the experiments will show it.

The planned app will give a simple way to demo the trained model with a digit drawn by hand.

8. Repository Plan

I'll use GitHub to keep the files and documentation organised.

Repository name: 12534783_handwritten-digit-recognition

I'm starting with this README, which has the project idea, references, dataset description, methodology and time estimates. As the project moves forward I'll add the code, evaluation results, the app and the final documentation.
