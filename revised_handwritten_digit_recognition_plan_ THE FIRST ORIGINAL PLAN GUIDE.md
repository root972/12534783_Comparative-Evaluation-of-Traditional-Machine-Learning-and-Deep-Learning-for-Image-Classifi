# Handwritten Digit Recognition --- Revised Project Plan

## 1. Project overview

**Working title:** Comparing Traditional Machine Learning and Convolutional
Neural Networks Across MNIST, KMNIST, and Fashion-MNIST

**Project type:** Beat the Classics

**Main research question:**

> How do traditional machine-learning approaches and a convolutional
> neural network compare when recognising handwritten digits, both on
> clean images and under controlled image distortions?

The project uses the MNIST handwritten-digit dataset. The goal is not
simply to show that a CNN can achieve high accuracy, but to investigate
how different approaches learn or use visual information, how robust
they are to image changes, and what trade-offs they make.

## 2. Datasets

Use three datasets:

### 2.1 MNIST

- 60,000 training images and 10,000 test images.
- Grayscale images of size 28 × 28 pixels.
- Ten classes: handwritten digits 0 through 9.
- Official source: http://yann.lecun.com/exdb/mnist/

### 2.2 KMNIST (Kuzushiji-MNIST)

- 60,000 training images and 10,000 test images.
- Grayscale images of size 28 × 28 pixels.
- Ten classes of handwritten Japanese Kuzushiji characters.
- The dataset has the same basic image dimensions and split sizes as
  MNIST, but represents a different and more challenging recognition task.
- Official repository: https://github.com/rois-codh/kmnist

### 2.3 Fashion-MNIST

- 60,000 training images and 10,000 test images.
- Grayscale images of size 28 × 28 pixels.
- Ten clothing categories, including T-shirt/top, trouser, pullover,
  dress, coat, sandal, shirt, sneaker, bag, and ankle boot.
- It was designed as a more challenging drop-in replacement for MNIST.
- Official repository: https://github.com/zalandoresearch/fashion-mnist

### 2.4 What “drop-in replacement” means

All three datasets have the same basic input shape (28 × 28 grayscale
images), the same number of classes (10), and the same standard
train/test split sizes. This makes it practical to reuse the same
preprocessing and model pipelines.

However, their labels have different meanings. Class 0, for example,
means the digit zero in MNIST, a particular character in KMNIST, and
T-shirt/top in Fashion-MNIST. Each approach must therefore be trained
separately on each dataset. A model trained on MNIST must not be used
as though it had learned the classes in KMNIST or Fashion-MNIST.

The main experiment consists of nine model/dataset combinations:
three approaches trained independently on each of the three datasets.

### 2.5 Data split and protocol

For each dataset, use the same split protocol:

- Split the original 60,000 training images into 48,000 training and
  12,000 validation images, preferably with stratification.
- Keep the original 10,000 test images untouched until final evaluation.
- Use the validation set for model selection and hyperparameter tuning.
- Use the test set for final reported results only.
- Record the random seed and exact split procedure for reproducibility.

Use consistent preprocessing within each approach and apply it
identically to the training, validation, and test data. Do not use test
labels or test performance to select model settings.

## 3. The three approaches

### 3.1 Logistic Regression

Logistic Regression is a traditional machine-learning classifier.

For each dataset, every 28 × 28 image can be flattened into a vector
of 784 pixel values. The classifier learns relationships between those input
values and the ten classes of the selected dataset.

**Python library:** scikit-learn
(`sklearn.linear_model.LogisticRegression`).

Possible tuning: - Regularisation strength (`C`). - Solver, if
appropriate. - Maximum iterations and convergence checks.

This gives a simple traditional baseline.

### 3.2 HOG + SVM

This is an additional traditional machine-learning baseline.

It is a two-stage pipeline:

1.  **HOG (Histogram of Oriented Gradients)** extracts visual features
    from each image. It describes local edge directions and shapes and
    converts them into a numerical feature vector.
2.  **SVM (Support Vector Machine)** receives those feature vectors and
    learns how to distinguish the ten digit classes.

HOG is a feature-extraction method, not a classifier by itself. SVM is
the classifier.

**Python libraries:** - `scikit-image` for HOG
(`skimage.feature.hog`). - `scikit-learn` for SVM (`sklearn.svm.SVC`).

Possible tuning: - SVM kernel, initially use the RBF kernel. -
Regularisation parameter `C`. - Kernel coefficient `gamma`, where
relevant. - HOG settings such as orientations, pixels per cell and cells
per block.

The HOG settings should be selected sensibly and documented. Avoid an
excessively large parameter search.

### 3.3 Convolutional Neural Network (CNN)

A CNN is a deep-learning model designed to learn useful visual patterns
from image data.

A modest custom CNN could use the same initial architecture for all
three datasets:

1.  Input: 28 × 28 × 1.
2.  Convolution layer with 32 filters and ReLU activation.
3.  Max-pooling.
4.  Convolution layer with 64 filters and ReLU activation.
5.  Max-pooling.
6.  Flatten.
7.  Dense layer with 128 units and ReLU.
8.  Dropout.
9.  Output layer with 10 units and softmax.

**Python library:** TensorFlow/Keras.

Initial training configuration to test: - Optimiser: Adam. - Initial
learning rate: 0.001. - Loss: sparse categorical cross-entropy. - Batch
size: 128. - Up to around 20 epochs, with early stopping based on
validation loss.

These are starting settings, not guaranteed final choices. At least one
architectural adjustment should be implemented and evaluated, as
requested in the instructor feedback. For example, compare a CNN with
and without dropout, or compare a smaller and larger convolutional
configuration.

## 4. Experimental conditions across datasets

Evaluate the models under more than one image condition.

### Condition A: Clean images

Use the original, unmodified test images for the corresponding dataset.

### Condition B: Noisy images

Create a controlled noisy version of each dataset's test images, for
example by adding a defined amount of random pixel noise and clipping
values to the valid image range. Use a fixed random seed and the same
noise-generation procedure for all datasets.

### Condition C: Rotated images

Create a controlled rotated version of each dataset's test images using
a documented rotation angle and interpolation method.

The purpose is to test robustness: does a model that performs well on
clean images also perform well when the handwriting is altered?

**Important experimental rule:** Do not use the test labels or test
performance to tune models. Choose model settings using training and
validation data. Generate corrupted test conditions using a fixed,
documented procedure and report them as final evaluation conditions.

A manageable first version must evaluate all nine model/dataset
combinations on clean test images and include at least one controlled
distortion condition. Add both noise and rotation if time permits and
the pipeline is stable. Apply the same documented distortion settings
to all three datasets so the results remain comparable.

## 5. Evaluation

Do not report accuracy alone.

For each model and test condition, report:

-   Accuracy.
-   Per-class precision.
-   Per-class recall.
-   Per-class F1-score.
-   Confusion matrix.
-   Training time.
-   Optionally, inference time.

Explain what the metrics reveal. For example, precision measures how
often predictions of a class are correct, while recall measures how many
actual examples of that class are found.

Compare:
- Which approach performs best on each dataset?
- Does the ranking of the three approaches change across datasets?
- Which dataset is most challenging for each approach?
- Which classes are most frequently confused within each dataset?
- Does HOG + SVM provide a stronger traditional baseline than Logistic
  Regression?
- Which approach loses the least performance under distortions?
- What accuracy or robustness benefit does the CNN provide, and at what
  computational cost?

## 6. Implementation plan

Organise the implementation into reusable pipelines that accept a
dataset as input. The same pipeline should be used for MNIST, KMNIST,
and Fashion-MNIST rather than maintaining three unrelated copies of
the code.

### Shared data-loading and preprocessing

1. Load one of the three datasets.
2. Create its training, validation, and test splits using the documented
   protocol.
3. Apply the appropriate preprocessing for the selected approach.
4. Preserve the original labels for that dataset.
5. Make the dataset selection configurable so the same experiment
   scripts can run on all three datasets.

### Pipeline 1 --- Logistic Regression

1. Load the selected dataset.
2. Flatten each image from 28 × 28 to 784 features.
3. Scale or normalise pixel values consistently.
4. Train Logistic Regression on that dataset's training split.
5. Tune selected hyperparameters using its validation split.
6. Evaluate on the clean and distorted test conditions.

### Pipeline 2 --- HOG + SVM

1. Load the selected dataset.
2. Apply HOG to each image to obtain feature vectors.
3. Apply the same HOG configuration to training, validation, and test
   images.
4. Train an SVM on that dataset's HOG features.
5. Tune a small number of SVM hyperparameters using its validation split.
6. Evaluate on the clean and distorted test conditions.

### Pipeline 3 --- CNN

1. Load the selected dataset.
2. Normalise pixel values and retain the image dimensions.
3. Build the CNN in TensorFlow/Keras.
4. Train a separate CNN for each dataset and monitor validation
   performance.
5. Test at least one architectural adjustment, as requested in the
   instructor feedback. A manageable option is to compare the initial
   CNN with a version that changes dropout or the convolutional
   configuration.
6. Evaluate on the clean and distorted test conditions.

All three approaches should use the same train/validation/test protocol
within each dataset. The models are trained independently for each
dataset; weights learned on one dataset are not carried over to another.

### Main experiment matrix

| Dataset | Logistic Regression | HOG + SVM | CNN |
|---|---|---|---|
| MNIST | Train and evaluate | Train and evaluate | Train and evaluate |
| KMNIST | Train and evaluate | Train and evaluate | Train and evaluate |
| Fashion-MNIST | Train and evaluate | Train and evaluate | Train and evaluate |

This results in nine primary trained models. Each model can then be
evaluated on clean and controlled-distortion versions of its own test
set. Distorted test images are evaluation data, not additional
training data, unless a separate training-augmentation experiment is
explicitly designed.

## 7. Estimated additional work for HOG + SVM

The following is a rough estimate for adding HOG + SVM after the
Logistic Regression and CNN pipelines are working:

  Task                                            Estimated time
  -------------------------------------------- -----------------
  Understand HOG and SVM concepts                     1--2 hours
  Implement and check HOG feature extraction          1--2 hours
  Implement SVM training                            About 1 hour
  Tune a small number of SVM parameters               1--2 hours
  Run experiments and compare results                 1--3 hours
  Update report and demo                              1--2 hours
  **Estimated additional total**                 **6--12 hours**

Actual time may vary, especially while learning the concepts and
debugging. The estimate should be updated with actual hours for the
later assignments.

## 8. What HOG + SVM adds to the project

Without HOG + SVM, the project compares: - A traditional model that uses
raw pixel values (Logistic Regression). - A deep-learning model that
learns image features (CNN).

With HOG + SVM, it also compares a traditional approach that uses
manually designed visual features before classification.

This creates a more informative comparison:

-   Logistic Regression: raw pixels + traditional classifier.
-   HOG + SVM: engineered image features + traditional classifier.
-   CNN: automatically learned image features + deep-learning
    classifier.

The third approach makes it possible to investigate whether manually
engineered visual features can provide a stronger classical baseline,
and how that compares with learned CNN features.

## 9. Scope control

The instructor has specifically requested KMNIST and Fashion-MNIST as
additional drop-in replacement datasets and asked that the approaches
also be trained on them. Therefore, all three datasets and all three
approaches are part of the revised core experiment.

**Core work:**
- MNIST, KMNIST, and Fashion-MNIST.
- Logistic Regression, HOG + SVM, and CNN.
- Nine independently trained model/dataset combinations.
- Correct train/validation/test protocol for each dataset.
- At least one CNN architectural adjustment.
- Clean evaluation and detailed metrics across all datasets.
- At least one controlled distortion condition, applied consistently
  across datasets.

**Additional work if time permits:**
- Evaluate both noise and rotation rather than only one distortion.
- Conduct a broader hyperparameter search.
- Add further architectural variants or experiments.

Keep the project focused. Do not add more datasets or model families
unless the instructor requests them. Prioritise completing the nine
core comparisons correctly over adding many optional experiments.

## 10. Workload estimate and use of AI assistance

These are planning estimates, not guaranteed completion times. They
assume that AI tools are used extensively to draft code, explain errors,
and help prepare documentation, while the student still runs the code,
checks outputs, understands the implementation, and verifies the
experimental results.

| Task | Estimated focused time |
|---|---:|
| Understand the datasets and finalise the experiment protocol | 2–3 hours |
| Set up the project structure, dependencies, and reusable data loaders | 2–4 hours |
| Implement and validate Logistic Regression | 2–3 hours |
| Implement and validate HOG + SVM | 3–5 hours |
| Implement and validate the CNN, including one architectural comparison | 4–6 hours |
| Run the nine main model/dataset experiments and resolve issues | 4–7 hours |
| Add one distortion condition and evaluate robustness | 2–4 hours |
| Metrics, plots, result analysis, and reproducibility checks | 2–4 hours |
| Demo, README, report, and presentation preparation | 4–6 hours |
| **Estimated total** | **25–42 hours** |

The estimate assumes a manageable hyperparameter search and at least one
distortion condition. Running both noise and rotation, extensive tuning,
or significant debugging may require additional time. AI-generated code
does not remove the need to test it: dataset label mappings, preprocessing,
data leakage, model loading, and reported metrics must be checked.

Record actual hours spent per task for the assignment deliverables.

## 11. Assignment 2 implementation and software quality

Assignment 2 requires a working end-to-end implementation, documented
incremental experiments, and evidence of model optimisation.

Planned practices: - Keep code organised into modules for data loading,
preprocessing, models, training, evaluation and distortion generation. -
Include a `requirements.txt` and document the Python version. - Add
tests for important preprocessing and postprocessing functions. -
Include clear run instructions. - Use sensible names, comments and
documentation. - Use formatting/linting tools such as Ruff or Black. -
Do not commit large datasets or model-weight files directly to the
repository; document how to obtain them or use an appropriate release
mechanism. - Record experiment configurations and results so comparisons
are reproducible.

The Assignment 2 README summary should state: - The chosen error
metric. - The target value. - The achieved value. - Actual hours spent
per task.

## 12. Assignment 3 demo, report and presentation

### Demo application

A small demo is sufficient. A Gradio interface is a practical option.

Possible features: - Select a dataset (MNIST, KMNIST, or Fashion-MNIST). - Draw or upload
an image appropriate to the selected dataset. - Select Logistic
Regression, HOG + SVM, or CNN. - Display the predicted class using the
selected dataset's label mapping. - Display class probabilities or
confidence scores where supported. - Optionally show a comparison
between model predictions.

The demo should load the model trained for the selected dataset and
approach. It should not imply that a model trained on one dataset can
recognise the classes of another dataset.

The interface is a demonstration of the trained models, not a separate
large web-development project.

### Final report

The report is limited to five pages. It should explain: - The problem
and why it matters. - The three datasets and why they were selected. -
The proposed approaches and why they were selected. - The experimental
setup and data protocol. - Results across all nine model/dataset
combinations. - Distortion results, if included. - Main insights and
limitations. - What would be done differently. - Actual time spent
compared with the original estimate, including reasons for differences.

### Presentation

The presentation is limited to four minutes: - Around two minutes for
the problem, approach and results. - Around two minutes for insights
and, if possible, a short demo.

## 13. Learning resources

-   HOG tutorial (scikit-image):
    https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html
-   SVM documentation (scikit-learn):
    https://scikit-learn.org/stable/modules/svm.html
-   Logistic Regression documentation (scikit-learn):
    https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
-   GridSearchCV documentation (scikit-learn):
    https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
-   KMNIST repository: https://github.com/rois-codh/kmnist
-   Fashion-MNIST repository: https://github.com/zalandoresearch/fashion-mnist
-   CNN tutorial (TensorFlow):
    https://www.tensorflow.org/tutorials/images/cnn
-   Image classification, augmentation and overfitting (TensorFlow):
    https://www.tensorflow.org/tutorials/images/classification

## 14. Key principle

Using Python libraries and AI assistance to implement standard
algorithms is acceptable as a development aid, but the project must
demonstrate understanding of the methods, experimental design,
evaluation and results. The important work is not merely writing the
shortest possible code; it is asking a clear question, running a fair
experiment, and explaining what the evidence shows.
