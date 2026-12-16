**Comparative Evaluation of Traditional Machine Learning and Deep Learning for Image Classification**
*A comparative study using MNIST, KMNIST, and Fashion-MNIST.*

Repository: 12534783_handwritten-digit-recognition
Course: Applied Deep Learning
Project type: Beat the Classics
Python: 3.12.10
1. Project Overview
This project compares three approaches to image classification:
1. Logistic Regression — a traditional classifier trained on raw pixel values.
2. HOG + SVM — a traditional pipeline that extracts Histogram of Oriented Gradients (HOG) features and classifies them with a Support Vector Machine.
3. Convolutional Neural Network (CNN) — a deep-learning model that learns image features directly from the data.
The main research question is:
How do traditional machine-learning approaches and a CNN compare across different image datasets, on clean images and under controlled image distortions?

The comparison considers classification performance, computational cost, common errors, and robustness to image distortions. Each model is trained independently on each dataset, resulting in nine primary model/dataset combinations.
2. Datasets
All three datasets contain 60,000 training images and 10,000 official test images. Images are grayscale, 28 × 28 pixels, and contain ten classes.
Dataset	Classification task	Source
MNIST	Handwritten digits (0–9)	MNIST
KMNIST	Ten classes of handwritten Japanese Kuzushiji characters	KMNIST
Fashion-MNIST	Ten clothing categories	Fashion-MNIST
The original 60,000-image training set is split into 48,000 training images and 12,000 validation images using a stratified split with random_state=42. The official 10,000-image test set is kept separate for final evaluation. Models and learned weights are not transferred between datasets.

Although the datasets share the same image dimensions and number of classes, their labels represent different things. Cross-dataset comparisons therefore compare model performance, not equivalent class meanings.
3. Methods
3.1 Logistic Regression
Each 28 × 28 image is flattened into 784 features. Pixel values are converted to floating point and normalised to the range 0–1.
- Library: scikit-learn
- Classifier: sklearn.linear_model.LogisticRegression
- Solver: L-BFGS
- Main tuned parameter: regularisation strength (C)
- Selected configuration reported: C=0.1, max_iter=1000
3.2 HOG + SVM
HOG describes local image structure using gradient directions. The resulting feature vectors are classified by an SVM.
- HOG library/function: scikit-image, skimage.feature.hog
- Classifier: scikit-learn sklearn.svm.SVC
- Kernel: RBF
- HOG settings: 9 orientations, (4, 4) pixels per cell, (2, 2) cells per block, L2-Hys block normalisation
- Feature vector: 1,296 features per image
- Selected SVM regularisation values: MNIST C=10, KMNIST C=10, Fashion-MNIST C=100; gamma=scale
3.3 Convolutional Neural Network
The custom CNN is implemented with TensorFlow/Keras. The baseline architecture uses an input of 28 × 28 × 1, convolutional layers with 32 and 64 filters, max-pooling, a 128-unit dense layer, dropout, and a 10-unit softmax output layer.

The initial training configuration uses Adam (learning rate 0.001), sparse categorical cross-entropy, batch size 128, and up to 20 epochs. An additional MNIST CNN experiment adds Batch Normalization to investigate an architectural change. CNN V2 is supplementary; the main comparison uses CNN V1 for MNIST.

The Fashion-MNIST CNN result reported below is from the selected Dropout 0.5 experiment. The KMNIST and MNIST results use their respective baseline CNN experiments.
4. Experimental Evaluation
Models are evaluated on:
- Clean images: the original official test images.
- Gaussian noise: zero-mean Gaussian noise with standard deviation 0.3, applied to normalised images and clipped to 0–1.
- Rotation: 15-degree image rotation using bilinear interpolation and black fill, retaining the 28 × 28 image size.
The distortion experiments use the same procedure across the datasets and are applied to the test images. Models are not retrained on distorted images.

Evaluation measures include accuracy, per-class precision, recall and F1-score, confusion matrices, training time, and inference time where recorded. The tables below show the selected clean-test accuracy and the two robustness conditions.
5. Results
5.1 Clean test accuracy
All clean accuracies below are percentages on the official 10,000-image test sets.
Dataset	Logistic Regression	HOG + SVM	CNN
MNIST	92.37%	98.94%	99.32%
KMNIST	69.58%	94.19%	95.02%
Fashion-MNIST	84.61%	91.02%	90.85%
Main observations
- MNIST: CNN achieves the highest accuracy (99.32%), followed closely by HOG + SVM (98.94%). Logistic Regression provides a lower but useful baseline (92.37%).
- KMNIST: CNN performs best (95.02%), with HOG + SVM close behind (94.19%). Logistic Regression is substantially lower (69.58%).
- Fashion-MNIST: HOG + SVM (91.02%) and CNN (90.85%) are nearly tied, with HOG ahead by 0.17 percentage points. Logistic Regression reaches 84.61%.
5.2 Distortion robustness
Accuracy (%) on the distorted versions of the official test sets:
Dataset	Model	Clean	Gaussian noise	Rotation
MNIST	Logistic Regression	92.37	62.60	83.32
MNIST	HOG + SVM	98.94	60.22	96.71
MNIST	CNN	99.32	97.80	97.65
KMNIST	Logistic Regression	69.58	61.21	42.75
KMNIST	HOG + SVM	94.19	33.51	76.48
KMNIST	CNN	95.02	75.49	83.34
Fashion-MNIST	Logistic Regression	84.61	64.53	52.19
Fashion-MNIST	HOG + SVM	91.02	19.57	63.89
Fashion-MNIST	CNN	90.85	45.49	73.29
Robustness observations
- CNN achieves the highest rotation accuracy on all three datasets.
- CNN also achieves the highest mean accuracy across the two distortion conditions on MNIST and KMNIST. On Fashion-MNIST, CNN's mean distorted accuracy is 59.39%, higher than Logistic Regression's 58.36%.
- Logistic Regression is the strongest model under Gaussian noise on Fashion-MNIST (64.53%).
- HOG + SVM is highly sensitive to Gaussian noise on KMNIST and Fashion-MNIST, where accuracy falls to 33.51% and 19.57%, respectively.
- Robustness depends on both the dataset and the distortion type; clean-image accuracy alone does not describe model behaviour.
5.3 Overall comparison across datasets
The average of the three clean-test accuracies for each approach is:
Approach	Average clean-test accuracy
CNN	95.06%
HOG + SVM	94.72%
Logistic Regression	82.19%
Across these experiments, CNN has the highest average clean-test accuracy. HOG + SVM is a strong traditional alternative and is especially competitive on MNIST and Fashion-MNIST. Logistic Regression is a useful baseline but has lower accuracy, particularly on KMNIST.
5.4 Computational cost
The following are the recorded experiment timings. They are useful for comparing the runs in this project, but timing scope can differ between implementations: HOG prediction time excludes feature extraction, and HOG feature extraction is a separate preprocessing step.
Dataset	Model	Recorded training time	Recorded prediction time
MNIST	Logistic Regression	9.04 s
MNIST	HOG + SVM	279.98 s
MNIST	CNN V1	231.39 s	1.47 s
KMNIST	Logistic Regression	27.29 s	0.07 s
KMNIST	HOG + SVM	572.35 s	234.67 s
KMNIST	CNN V1	264.72 s	2.85 s
Fashion-MNIST	Logistic Regression	28.34 s	0.03 s
Fashion-MNIST	HOG + SVM	501.5 s	230.76 s
Fashion-MNIST	CNN	237.3 s	1.26 s
Training and prediction times depend on the machine, software environment, and exactly which processing steps are included. In particular, HOG prediction timings refer to prediction on already extracted features and do not include HOG extraction.
6. Main Findings
1. CNN is the strongest overall approach in this set of experiments. It achieves the highest average clean-test accuracy and performs particularly well on MNIST and KMNIST.
2. HOG + SVM is highly competitive on clean images. It is the best model on Fashion-MNIST by a small margin and is close to CNN on MNIST and KMNIST.
3. Logistic Regression is a useful baseline. It is simpler and has short recorded training and prediction times, but its clean accuracy is lower on all three datasets.
4. Distortion robustness changes the ranking. CNN is strongest under rotation across all datasets, while Logistic Regression performs best under Gaussian noise on Fashion-MNIST. HOG + SVM is particularly vulnerable to Gaussian noise on KMNIST and Fashion-MNIST.
5. Fashion-MNIST is challenging for visually similar clothing categories. Shirt, T-shirt/top, Pullover and Coat are commonly confused. KMNIST also presents more difficulty for Logistic Regression than MNIST.
7. Assignment 2: Hacking
Assignment 2 focuses on an end-to-end implementation, baseline models, incremental experiments, evaluation, and documentation.

Primary error metric: classification error rate (equivalent to 1 - accuracy).
Project target: at least 90% clean-test accuracy for the CNN on each dataset.
Achieved CNN clean-test accuracy:
Dataset	Target	Achieved
MNIST	90%	99.32%
KMNIST	90%	95.02%
Fashion-MNIST	90%	90.85%
The target was achieved on all three datasets.

Actual hours spent should be entered from the project's work log before submission; they should not be estimated retrospectively as measured values.
8. Software and Dependencies
The project uses:
- Python 3.12.10
- TensorFlow / Keras
- NumPy
- scikit-learn
- scikit-image
- Matplotlib
- Joblib
- SciPy
Install dependencies from the repository root:
python -m pip install -r requirements.txt
#9 How to Run
Run commands from the repository root using Python 3.12.10. MNIST is loaded through TensorFlow/Keras and may be downloaded the first time it is used. KMNIST scripts read local .npz files in datasets/kmnist/; Fashion-MNIST scripts read gzip files in dataset fashion_mnist/data/.
MNIST
python dataset_mnist/logistic_regression/explore_mnist.py
python dataset_mnist/logistic_regression/prepare_mnist.py

python dataset_mnist/logistic_regression/train_logistic.py
python dataset_mnist/logistic_regression/tune_logistic.py
python dataset_mnist/logistic_regression/evaluate_logistic.py

python dataset_mnist/hog_svm/train_hog_svm.py
python dataset_mnist/hog_svm/tune_hog_svm.py
python dataset_mnist/hog_svm/evaluate_hog_svm.py

python dataset_mnist/cnn/train_cnn.py
python dataset_mnist/cnn/evaluate_cnn.py

# Optional supplementary CNN V2 experiment
python dataset_mnist/cnn/train_cnn_v2.py
python dataset_mnist/cnn/evaluate_cnn_v2.py
python dataset_mnist/cnn/compare_cnn_validation.py

python dataset_mnist/mnist_distortion/evaluate_distortions_mnist.py
MNIST Logistic Regression note: the current clean evaluator loads logistic_model.pkl (C=1), whereas the selected C=0.1 experiment is saved as logistic_tuned_model.pkl. The MNIST Logistic Regression result in the results table is the reported selected C=0.1 result; running the current clean evaluator as-is may therefore produce a different value. The distortion evaluator loads the tuned C=0.1 model. The clean HOG evaluator loads the C=10, gamma=scale baseline artifact, which has the selected configuration.
KMNIST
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
The clean and distortion evaluators load the tuned Logistic Regression and HOG + SVM models and the KMNIST CNN model.
Fashion-MNIST
Quote paths containing spaces in PowerShell:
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
There is no dedicated Fashion-MNIST preparation script; the scripts read the local gzip data directly. HOG feature extraction creates hog_features.npz and should be run before SVM training or tuning if the feature cache needs rebuilding. The Logistic Regression evaluator loads the tuned C=0.1 model, the HOG evaluator loads the tuned RBF SVM (C=100, gamma=scale), and the CNN evaluator loads cnn_fashion_baseline.keras. Training and tuning scripts save artifacts beside the scripts; rerunning them may overwrite those artifacts.
10. Repository Organisation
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
│       ├── explore_kmnist.py
│       └── prepare_kmnist.py
├── dataset fashion_mnist/
│   ├── cnn/
│   ├── data/
│   ├── distortion/
│   ├── hog_svm/
│   ├── logistic_regression/
│   └── explore_fashion_mnist.py
├── shared/
│   └── distortions.py
├── requirements.txt
└── README.md
Large datasets and trained model artifacts should not be committed directly to the repository unless required by the course. The local dataset directories and model files are used by the experiment scripts.
11. Future Work: Assignment 3
The next stage is to prepare the final report, presentation, and demonstration. A possible Gradio interface may allow a user to select a dataset and model, provide an image, and view the predicted class and confidence scores. The final report will discuss the methodology, results, comparisons, limitations, and lessons learned.
12. References
- MNIST dataset
- KMNIST dataset
- Fashion-MNIST dataset
- TensorFlow CNN tutorial
- scikit-learn documentation
- scikit-image HOG documentation