# Dry Bean Multiclass Classification
## Neural Network Project Presentation

---

### Slide 1: Introduction & Problem Statement
**Title:** Classifying Dry Beans Using Neural Networks
**Talking Points:**
- **The Problem:** The agricultural industry needs an automated way to classify different types of dry beans based on their physical characteristics (such as Area, Perimeter, Compactness, etc.).
- **The Solution:** We built an Artificial Neural Network (Multi-Layer Perceptron) to perform Multiclass Classification.
- **The Dataset:** We used the "Dry Bean Dataset" from the UCI Machine Learning Repository, containing structured data of 7 distinct bean types.

---

### Slide 2: Data Preprocessing
**Title:** Preparing the Data for the Neural Network
**Talking Points:**
- Neural Networks require clean and scaled data to perform optimally. Our pipeline includes:
  1. **Scaling:** We used `StandardScaler` to normalize the 16 physical measurement features so they all have a mean of 0 and standard deviation of 1.
  2. **Encoding Target Variable:** We used `LabelEncoder` to transform the 7 string class names (Seker, Barbunya, Bombay, Cali, Dermosan, Horoz, Sira) into numerical categories (0 to 6).
  3. **Data Splitting:** The data was split into **80% Training Data** and **20% Test Data**, ensuring our evaluation metric reflects performance on completely unseen data.

*(Insert `class_distribution.png` here to show the dataset balance)*

---

### Slide 3: Model Architecture
**Title:** Our Neural Network Architecture
**Talking Points:**
- We chose a **Multi-Layer Perceptron (MLP)** built with Keras (TensorFlow).
- **Input Layer:** Designed to accept the 16 input features.
- **Hidden Layers:**
  - Layer 1: 128 neurons (ReLU activation)
  - Layer 2: 64 neurons (ReLU activation)
  - Layer 3: 32 neurons (ReLU activation)
- **Output Layer:** 7 neurons with a `Softmax` activation function to output the probability of each bean class.

---

### Slide 4: Improving Model Performance
**Title:** Strategies for Optimization & Overfitting Prevention
**Talking Points:**
- During development, we realized deep networks can easily "memorize" (overfit) the training data. We solved this by:
  1. **Dropout Layers:** Added between hidden layers to randomly drop neurons during training (rates of 0.3 and 0.2). This forces the network to generalize.
  2. **Early Stopping:** We monitored the *Validation Loss* during training. The training would automatically halt if the loss stopped improving for 10 epochs, ensuring we capture the model at its absolute best state.

*(Insert `training_curves.png` here to visually show the loss and accuracy over epochs)*

---

### Slide 5: Results & Evaluation
**Title:** Model Performance on the Test Set
**Talking Points:**
- The model achieved high performance across all evaluation metrics.
- Our **Test Accuracy** indicates the model is highly capable of distinguishing between all 7 bean types.
- The **Confusion Matrix** shows us exactly where the model predicted correctly and where it made slight errors between visually similar bean types.

*(Insert `confusion_matrix.png` here to highlight the predictions)*

---

### Slide 6: Conclusion
**Title:** Summary & Final Thoughts
**Talking Points:**
- **Success:** The Neural Network provided a highly accurate, automated classification solution.
- **Significance:** This demonstrates how deep learning can be effectively applied to structured tabular data (not just images/audio).
- **Future Work:** Further improvements could include trying different architectures (like Random Forests) as baselines, or hyperparameter tuning using Grid Search to optimize the number of neurons.
