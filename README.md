
# **Live Sports Event Streaming with DGIM, Flajolet-Martin, Bloom Filter & ML Models**

## **Overview**

This project simulates **real-time sports event analytics** using streaming algorithms for approximate counting and machine learning for goal prediction.
It processes an **`events.csv`** dataset containing player actions, applies **three streaming algorithms** to extract features, and then trains multiple classifiers (**Random Forest, Logistic Regression, XGBoost**) to predict whether an event is a **goal**.

---

## **Core Features**

1. **Streaming Algorithms for Feature Extraction**

   * **DGIM (Datar–Gionis–Indyk–Motwani)**: Estimates the number of goals in the last `N` events.
   * **Flajolet-Martin**: Estimates the number of unique players/teams.
   * **Bloom Filter**: Tracks whether a team has been seen before (probabilistic check).

2. **Machine Learning Models**

   * **Random Forest Classifier**
   * **Logistic Regression**
   * **XGBoost Classifier**

3. **Evaluation Metrics**

   * Classification Report (Precision, Recall, F1-score)
   * Confusion Matrix
   * ROC Curve & AUC Comparison

---

## **Project Workflow**

### **1. Data Loading & Preprocessing**

* Reads `events.csv` using Pandas.
* Missing values are filled with `0`.
* Iterates over events to simulate streaming.

### **2. Streaming Feature Extraction**

For each event:

* **DGIM** → `goals_last_100`: Estimated goals in the last 100 events.
* **Flajolet-Martin** → `unique_entities_est`: Estimated number of unique players/teams.
* **Bloom Filter** → `team_previously_seen`: Whether the team has appeared before in the stream.

A snapshot of these values is stored in `features_df`.

---

### **3. Feature Engineering**

Extracted features:

| Feature                | Description                                   |
| ---------------------- | --------------------------------------------- |
| `goals_last_100`       | DGIM count of recent goals                    |
| `unique_entities_est`  | Flajolet-Martin estimation of unique entities |
| `team_previously_seen` | Bloom Filter check result                     |
| `is_goal`              | Target variable (1 if goal, else 0)           |

---

### **4. Handling Class Imbalance**

Uses **SMOTE (Synthetic Minority Oversampling Technique)** to balance goal vs non-goal events.

---

### **5. Model Training**

Three classifiers are trained and evaluated:

* **Random Forest**: Ensemble of decision trees
* **Logistic Regression**: Linear model for classification
* **XGBoost**: Gradient boosting decision trees

---

### **6. Evaluation & Visualization**

For each model:

* Prints **classification report**
* Displays **confusion matrix**
* Plots **ROC curve** with AUC score

Additionally:

* Combined ROC curve plot compares all models.


## **Streaming Algorithms Used**

### **DGIM**

* **Purpose:** Approximate counting of `1`s in the last `N` bits.
* **Usage here:** Counts recent goals without storing all events.

### **Flajolet-Martin**

* **Purpose:** Estimate the number of distinct elements in a data stream.
* **Usage here:** Estimates unique players and teams.

### **Bloom Filter**

* **Purpose:** Probabilistic membership test (with false positives, no false negatives).
* **Usage here:** Checks if a team has already appeared in the stream.

---


