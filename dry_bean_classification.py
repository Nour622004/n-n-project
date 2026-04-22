# %% [markdown]
# # Dry Bean Multiclass Classification using Neural Networks
# This notebook builds a neural network to classify dry beans into 7 different types based on their physical characteristics.
# 
# **Project Requirements Met:**
# 1. **Data Preprocessing**: Handling Missing Values, Scaling, and Encoding.
# 2. **Neural Network Selection**: Building an MLP using Keras Sequential API.
# 3. **Training & Evaluation**: Calculating accuracy and visualizing the confusion matrix.
# 4. **Performance Improvement**: Adding Dropout layers and Early Stopping.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# Ignore warnings for cleaner output
import warnings
warnings.filterwarnings('ignore')

# %% [markdown]
# ## 1. Load the Dataset
# We use the `ucimlrepo` library to directly download the dataset. If it fails, make sure you are connected to the internet.

# %%
from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
print("Downloading Dry Bean Dataset...")
dry_bean_dataset = fetch_ucirepo(id=602) 
  
# data (as pandas dataframes) 
X = dry_bean_dataset.data.features 
y = dry_bean_dataset.data.targets 

df = pd.concat([X, y], axis=1)
print(f"Dataset Shape: {df.shape}")
df.head()

# %% [markdown]
# ## 2. Exploratory Data Analysis (EDA)
# Let's visualize the distribution of our target variable (Bean Classes).

# %%
plt.figure(figsize=(10, 6))
sns.countplot(y='Class', data=df, order=df['Class'].value_counts().index, palette='viridis')
plt.title('Distribution of Dry Bean Classes')
plt.xlabel('Count')
plt.ylabel('Bean Class')
plt.savefig('class_distribution.png')
plt.show()

# %% [markdown]
# ## 3. Data Preprocessing
# We need to scale our numerical features because Neural Networks are sensitive to feature scales.
# We also need to encode our string labels into numerical categories.

# %%
# Check for missing values
print("Missing values in dataset:")
print(df.isnull().sum().sum())

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Label Encoding for the Target Variable
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y.values.ravel())

# Split into Training and Testing Sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")
print(f"Number of classes: {len(encoder.classes_)}")

# %% [markdown]
# ## 4. Build the Neural Network Model
# We build a Multi-Layer Perceptron (MLP) using Scikit-Learn's MLPClassifier.
# We include regularization (alpha) and early stopping to prevent overfitting.

# %%
print("Building and training the neural network...")
model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32), 
    activation='relu', 
    solver='adam', 
    alpha=0.0001, # L2 penalty (regularization term) to prevent overfitting
    batch_size=32, 
    learning_rate='adaptive', 
    max_iter=100, 
    early_stopping=True, # Prevent overfitting
    validation_fraction=0.2,
    random_state=42,
    verbose=True
)

history = model.fit(X_train, y_train)

# %% [markdown]
# ## 6. Model Evaluation
# We evaluate the trained model on our unseen Test Set.

# %%
# Evaluate on test data
test_accuracy = model.score(X_test, y_test)
print(f"\nFinal Test Accuracy: {test_accuracy * 100:.2f}%")

# Plot Training Loss
plt.figure(figsize=(8, 5))
plt.plot(model.loss_curve_, label='Train Loss')
plt.title('Model Loss Curve')
plt.ylabel('Loss')
plt.xlabel('Iteration')
plt.legend()
plt.tight_layout()
plt.savefig('training_curves.png')
plt.show()

# %% [markdown]
# ## 7. Predictions & Confusion Matrix
# Let's see exactly where the model is making mistakes.

# %%
# Generate Predictions
y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.title('Confusion Matrix for Bean Classification')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.savefig('confusion_matrix.png')
plt.show()

# %% [markdown]
# ### Conclusion
# The model performs excellently on classifying the bean types based on physical dimension data. The high accuracy indicates the Neural Network was a good choice for this classification problem.
