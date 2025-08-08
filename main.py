import pandas as pd

df = pd.read_csv("events.csv")
df = df.fillna(0)
print(df.head())

import math
from collections import deque

class DGIM:
    def __init__(self, window_size):
        self.window_size = window_size
        self.buckets = deque()
        self.current_time = 0

    def _expire_buckets(self):
        threshold = self.current_time - self.window_size
        while self.buckets and self.buckets[-1][1] <= threshold:
            self.buckets.pop()

    def update(self, bit):
        self.current_time += 1
        if bit == 1:
            self.buckets.appendleft((1, self.current_time))

            # Merge same-size buckets
            count = 0
            temp = deque()
            for bucket in self.buckets:
                if bucket[0] == 1:
                    count += 1
                    temp.append(bucket)
                    if count == 3:
                        oldest = temp.pop()
                        middle = temp.pop()
                        new_bucket = (2, middle[1])
                        self.buckets.remove(middle)
                        self.buckets.remove(oldest)
                        self.buckets.appendleft(new_bucket)
                        break
                else:
                    break
        self._expire_buckets()

    def query(self):
        total = 0
        for i, (size, timestamp) in enumerate(self.buckets):
            if i == len(self.buckets) - 1:
                total += size / 2
            else:
                total += size
        return int(total)

import random

class FlajoletMartin:
    def __init__(self, num_hashes=16):
        self.num_hashes = num_hashes
        self.max_zeroes = [0] * num_hashes
        self.seeds = [random.randint(1, 100000) for _ in range(num_hashes)]

    def _hash(self, item, seed):
        return hash((item, seed)) & 0xffffffff

    def add(self, item):
        for i in range(self.num_hashes):
            h = self._hash(item, self.seeds[i])
            bin_repr = bin(h)[2:]
            trailing_zeros = len(bin_repr) - len(bin_repr.rstrip('0'))
            self.max_zeroes[i] = max(self.max_zeroes[i], trailing_zeros)

    def estimate(self):
        return 2 ** (sum(self.max_zeroes) / self.num_hashes)


class BloomFilter:
    def __init__(self, size=1000, hash_count=10):
        self.size = size
        self.hash_count = hash_count
        self.bit_array = [0] * size

    def _hash(self, item, i):
        return hash((item, i)) % self.size

    def add(self, item):
        for i in range(self.hash_count):
            digest = self._hash(item, i)
            self.bit_array[digest] = 1

    def check(self, item):
        return all(self.bit_array[self._hash(item, i)] for i in range(self.hash_count))


dgim = DGIM(window_size=100)
fm = FlajoletMartin()
bf = BloomFilter()


stream_features = []

# Simulate event streaming
for idx, row in df.iterrows():
    player = str(row['player'])
    event_team = str(row['event_team'])
    is_goal = int(row['is_goal'])

    # update with goal info
    dgim.update(is_goal)

    # add player and team
    fm.add(player)
    fm.add(event_team)

    # check if team already seen
    previously_seen = bf.check(event_team)
    bf.add(event_team)

    # current snapshot of the stream
    stream_features.append({
        'event_idx': idx,
        'goals_last_100': dgim.query(),
        'unique_entities_est': fm.estimate(),
        'team_previously_seen': int(previously_seen),
        'is_goal': is_goal
    })

    # Stop after 2000 events 
    if idx > 2000:
        break

# Convert to DataFrame for ML
features_df = pd.DataFrame(stream_features)
features_df.head(20)

# @title unique_entities_est

from matplotlib import pyplot as plt
features_df['unique_entities_est'].plot(kind='hist', bins=20, title='unique_entities_est')
plt.gca().spines[['top', 'right',]].set_visible(False)


# @title goals_last_100
from matplotlib import pyplot as plt
features_df['goals_last_100'].plot(kind='hist', bins=20, title='goals_last_100')
plt.gca().spines[['top', 'right',]].set_visible(False)



from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Features and label
X = features_df[['goals_last_100', 'unique_entities_est', 'team_previously_seen']]
y = features_df['is_goal']

from imblearn.over_sampling import SMOTE

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# Random forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
print(" Random Forest Report:")
print(classification_report(y_test, y_pred))


# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)
print(" Logistic Regression Report:")
print(classification_report(y_test, y_pred_lr))

# XGBoost Classifier
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
print(" XGBoost Report:")
print(classification_report(y_test, y_pred_xgb))


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    accuracy_score, precision_score,
    recall_score, f1_score
)

# RANDOM FOREST
y_proba_rf = rf.predict_proba(X_test)[:, 1]
cm_rf = confusion_matrix(y_test, y_pred)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)
auc_rf = auc(fpr_rf, tpr_rf)

plt.figure(figsize=(5, 4))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues')
plt.title(" Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.2f})", color='blue')
plt.plot([0, 1], [0, 1], 'k--')
plt.title("Random Forest - ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()

print(" Random Forest Scores:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))


#  LOGISTIC REGRESSION
y_proba_lr = lr_model.predict_proba(X_test)[:, 1]
cm_lr = confusion_matrix(y_test, y_pred_lr)
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_proba_lr)
auc_lr = auc(fpr_lr, tpr_lr)

plt.figure(figsize=(5, 4))
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Oranges')
plt.title(" Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc_lr:.2f})", color='orange')
plt.plot([0, 1], [0, 1], 'k--')
plt.title("Logistic Regression - ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()

print("Logistic Regression Scores:")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Precision:", precision_score(y_test, y_pred_lr))
print("Recall:", recall_score(y_test, y_pred_lr))
print("F1 Score:", f1_score(y_test, y_pred_lr))


#  XGBOOST
y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]
cm_xgb = confusion_matrix(y_test, y_pred_xgb)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_proba_xgb)
auc_xgb = auc(fpr_xgb, tpr_xgb)

plt.figure(figsize=(5, 4))
sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Greens')
plt.title(" XGBoost - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(fpr_xgb, tpr_xgb, label=f"XGBoost (AUC = {auc_xgb:.2f})", color='green')
plt.plot([0, 1], [0, 1], 'k--')
plt.title("XGBoost - ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()

print(" XGBoost Scores:")
print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
print("Precision:", precision_score(y_test, y_pred_xgb))
print("Recall:", recall_score(y_test, y_pred_xgb))
print("F1 Score:", f1_score(y_test, y_pred_xgb))

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

#  predicted probabilities for class 1 (goal = 1
rf_probs = rf.predict_proba(X_test)[:, 1]
log_probs = lr_model.predict_proba(X_test)[:, 1]
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]

# plot ROC Curve
def plot_roc_curves(y_true, preds_dict):
    plt.figure(figsize=(6, 5))
    for model_name, y_score in preds_dict.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Plot ROC curves for all models
plot_roc_curves(y_test, {
    "Random Forest": rf_probs,
    "Logistic Regression": log_probs,
    "XGBoost": xgb_probs
})
