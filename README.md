# Machine Learning Project – Flower Image Classification

This is my university project for learning Machine Learning and Deep Learning using Python and PyTorch.

The project focuses on building a flower image classification system using the **Oxford 102 Flower Dataset**. I developed the project step by step across two milestones, starting with a basic Convolutional Neural Network (CNN) built from scratch and progressing to transfer learning and fine-tuning with a pretrained ResNet-18 model.

The main goal is to understand the complete deep learning workflow, including image preprocessing, model development, training, validation, evaluation, and performance improvement.

---

## Project Progress

### Milestone 1: Data Preparation and Baseline CNN

The first milestone focuses on understanding the fundamentals of image classification and building a CNN from scratch.

The notebook includes:

1. Importing the required Python libraries and configuring project settings.
2. Setting up paths to the flower dataset folders.
3. Reading numbered class folders and collecting image paths.
4. Mapping flower class IDs to their corresponding names using `cat_to_name.json`.
5. Resizing images and converting them into PyTorch tensors.
6. Creating a custom PyTorch `Dataset` using `__len__` and `__getitem__`.
7. Creating training, validation, and held-out test `DataLoader` objects.
8. Visualizing transformed image batches and checking tensor shapes.
9. Building a basic CNN using `torch.nn.Module` with randomly initialized weights.
10. Implementing manual training and validation loops.
11. Calculating training and validation loss and accuracy.
12. Plotting training and validation performance across epochs.
13. Calculating validation macro F1 after each training epoch.
14. Evaluating macro F1 on a separate held-out test split.
15. Performing an overfitting sanity check using 12 training images.

**Model:** Custom CNN built from scratch (no pretrained weights).

**Main objective:** Understand how a CNN learns image features and performs multi-class classification.

### Milestone 2: Advanced Image Classification with Transfer Learning

The second milestone focuses on improving image classification performance using transfer learning, data augmentation, fine-tuning, and more detailed evaluation techniques.

Instead of training an entire network from random initialization, I used a pretrained **ResNet-18** model with weights learned from ImageNet.

#### 1. Data Preparation and Preprocessing

- Loaded the flower dataset and prepared the image paths and class labels.
- Reused the class-to-index mapping for consistent label assignment.
- Applied image resizing to `224 × 224` pixels.
- Used training data augmentation techniques to create variations of input images.
- Applied random cropping, horizontal flipping, and colour jitter.
- Converted images into PyTorch tensors.
- Normalized images using the ImageNet mean and standard deviation.
- Created Dataset and DataLoader objects to process images in batches.

#### 2. Transfer Learning with ResNet-18

- Loaded a pretrained ResNet-18 model using Torchvision.
- Used ImageNet pretrained weights to benefit from previously learned visual features.
- Initially froze the pretrained backbone to prevent its weights from changing.
- Replaced the original fully connected classifier with a new classification layer for 102 flower categories.
- Added a Dropout layer with a probability of `0.3` to help reduce overfitting.

#### 3. Progressive Fine-Tuning

I trained the model using three progressive training phases. In each phase, additional pretrained layers were unfrozen to allow the model to adapt to the flower dataset.

| Training Phase | Trainable Layers | Epochs |
|---|---|---:|
| Phase 1 | Fully connected classifier (FC) | 3 |
| Phase 2 | Layer4 + FC | 3 |
| Phase 3 | Layer3 + Layer4 + FC | 4 |

**Total training: 10 epochs.**

This progressive approach allows the model to first learn the new classification task and then gradually adapt deeper pretrained features to the target dataset.

#### 4. Training Configuration

The following techniques were used during training:

- **Model:** Pretrained ResNet-18
- **Optimizer:** AdamW
- **Loss Function:** CrossEntropyLoss
- **Learning Rate Scheduler:** CosineAnnealingLR
- **Regularization:** Dropout (0.3)
- **Training Strategy:** Progressive unfreezing and fine-tuning

#### 5. Model Evaluation

The model was evaluated using multiple performance metrics:

- Training and validation loss.
- Training and validation accuracy.
- Macro F1 score.
- Weighted F1 score.
- Final evaluation on a held-out test set.

These metrics provide a broader understanding of model performance, especially when comparing results across different flower categories.

#### 6. Failure Analysis and Per-Class Evaluation

Additional evaluation was performed to understand where the model makes incorrect predictions.

- Identified the five highest-loss test images for failure analysis.
- Examined difficult image examples and model predictions.
- Calculated individual precision, recall, and F1 scores for the flower categories.
- Used per-class evaluation to identify categories where the model performs less effectively.

**Model:** ResNet-18 with ImageNet pretrained weights.

**Main objective:** Improve classification performance and understand how transfer learning, progressive fine-tuning, and detailed evaluation work in practice.

---

## Dataset Information

This project uses the **Oxford 102 Flower Dataset**, which contains images belonging to 102 different flower categories.

The dataset includes numbered class folders and a JSON file that maps class IDs to flower names.

### Dataset Structure

The notebook expects the following directory structure:

```text
flower_data/
└── flower_data/
    ├── train/
    │   ├── 1/
    │   ├── 2/
    │   └── ...
    ├── valid/
    │   ├── 1/
    │   ├── 2/
    │   └── ...
    ├── test/
    │   └── ...                 # Unlabeled images
    └── cat_to_name.json
```

### Data Splitting and Evaluation

The dataset provides numbered class folders under the `train` and `valid` directories.

A consistent class-to-index mapping is created from the training folders and reused for validation.

For labelled test evaluation, the notebook reserves 20% of the labelled images originally available in the training dataset using a stratified split.

- 80% of the labelled training images are used for model training.
- 20% are reserved as a held-out test set.
- The existing validation dataset is used to monitor model performance during training.
- The held-out test set is used for final evaluation.

The original `test` directory contains unlabeled images. These images are not used to calculate accuracy or F1 scores because ground-truth labels are unavailable.

### Why Macro F1?

Accuracy alone does not always show how well a model performs across all classes.

Macro F1 calculates the F1 score independently for every class and then averages the scores equally.

This helps identify poor performance on individual flower categories, even when the overall accuracy is high.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image transformations and pretrained models |
| NumPy | Numerical operations |
| scikit-learn | Stratified splitting and evaluation metrics |
| Matplotlib | Visualizing training progress and results |
| Pillow (PIL) | Image loading and processing |
| Jupyter Notebook | Development and experimentation |

---

## Project Structure

```text
Machine-Learning-Project/
│
├── flower_data/
│   └── flower_data/
│       ├── train/
│       ├── valid/
│       ├── test/
│       └── cat_to_name.json
│
├── milestone-1-train-valid-test-f1.ipynb
│
├── milestone-2.ipynb
│
├── README.md
│
└── ...
```

---

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/arunAK096/Machine-Learning-Project.git
```

### 2. Navigate to the Project Folder

```bash
cd Machine-Learning-Project
```

### 3. Install Required Libraries

```bash
pip install torch torchvision scikit-learn numpy matplotlib pillow jupyter
```

### 4. Download and Extract the Dataset

Make sure the Oxford 102 Flower Dataset is extracted into the expected folder structure.

### 5. Open Jupyter Notebook

```bash
jupyter notebook
```

### 6. Run the Milestones

Open the notebooks and execute their cells from top to bottom.

- `milestone-1-train-valid-test-f1.ipynb` – Baseline CNN implementation.
- `milestone-2.ipynb` – Transfer learning and advanced model training.

**Important:** Update the `data_path` variable in the notebooks if the dataset is stored in a different location.

The ZIP extraction cell only needs to be executed when the dataset has not already been extracted.

---

## Current Project Status

Both milestones have been implemented.

| Milestone | Description | Status |
|---|---|---|
| Milestone 1 | Data preparation and baseline CNN | Completed |
| Milestone 2 | Transfer learning with ResNet-18 | Implemented |
| Model Training | Manual training and validation | Implemented |
| Fine-Tuning | Progressive unfreezing | Implemented |
| Evaluation | Accuracy, loss, Macro F1 and Weighted F1 | Implemented |
| Failure Analysis | Highest-loss image analysis | Implemented |
| Per-Class Evaluation | Individual class performance analysis | Implemented |

The notebooks should be executed to generate fresh metrics and visualizations. Previously recorded results should not be treated as the current results unless they are reproduced using the latest notebook implementation.

---

## Learning Outcomes

Through this project, I have gained practical experience with:

- Understanding how Convolutional Neural Networks work.
- Building a CNN architecture from scratch using PyTorch.
- Creating custom Dataset and DataLoader classes.
- Understanding image preprocessing and data augmentation.
- Learning how transfer learning works.
- Using pretrained ResNet architectures.
- Understanding freezing, unfreezing, and progressive fine-tuning.
- Implementing training and validation loops.
- Working with optimizers, loss functions, and learning rate schedulers.
- Evaluating classification models using Accuracy, Precision, Recall, Macro F1, and Weighted F1.
- Understanding overfitting and model generalization.
- Performing failure analysis and per-class performance evaluation.

---

## Author

**Arun Kumar**

GitHub: [@arunAK096](https://github.com/arunAK096)
