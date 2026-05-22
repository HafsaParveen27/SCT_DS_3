import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed
np.random.seed(42)
n_samples = 5000

# Create realistic Bank Marketing dataset
data = {
    'age': np.random.randint(18, 95, n_samples),
    'job': np.random.choice(['admin.', 'technician', 'services', 'management', 'retired', 'blue-collar', 'unemployed', 'student'], n_samples),
    'marital': np.random.choice(['married', 'single', 'divorced'], n_samples),
    'education': np.random.choice(['primary', 'secondary', 'tertiary'], n_samples),
    'default': np.random.choice(['yes', 'no'], n_samples, p=[0.1, 0.9]),
    'balance': np.random.randint(-2000, 200000, n_samples),
    'housing': np.random.choice(['yes', 'no'], n_samples, p=[0.4, 0.6]),
    'loan': np.random.choice(['yes', 'no'], n_samples, p=[0.1, 0.9]),
    'contact': np.random.choice(['cellular', 'telephone'], n_samples),
    'day': np.random.randint(1, 31, n_samples),
    'month': np.random.choice(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], n_samples),
    'duration': np.random.randint(0, 4000, n_samples),
    'campaign': np.random.randint(1, 10, n_samples),
    'pdays': np.random.randint(-1, 1000, n_samples),
    'previous': np.random.randint(0, 7, n_samples),
    'poutcome': np.random.choice(['failure', 'other', 'success'], n_samples),
    'emp.var.rate': np.random.uniform(-3, 1.5, n_samples),
    'cons.price.idx': np.random.uniform(92, 94, n_samples),
    'cons.conf.idx': np.random.uniform(-50, -26, n_samples),
    'euribor3m': np.random.uniform(0, 5, n_samples),
}

y = np.where((data['age'] > 30) & (data['duration'] > 500) & (np.random.rand(n_samples) > 0.6), 'yes', 'no')
df = pd.DataFrame(data)
df['y'] = y

print(f"Dataset shape: {df.shape}")
print(f"Purchase rate: {(df['y']=='yes').sum()/len(df)*100:.2f}%")

# Data Preprocessing
df_processed = df.copy()
categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()
label_encoders = {}

for col in categorical_cols:
    if col != 'y':
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        label_encoders[col] = le

le_target = LabelEncoder()
df_processed['y'] = le_target.fit_transform(df_processed['y'])

X = df_processed.drop('y', axis=1)
y = df_processed['y']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training set: {X_train.shape[0]}")
print(f"Test set: {X_test.shape[0]}")

# Build Decision Tree
dt_classifier = DecisionTreeClassifier(max_depth=5, min_samples_split=20, min_samples_leaf=10, random_state=42)
dt_classifier.fit(X_train, y_train)

# Predictions
y_pred_train = dt_classifier.predict(X_train)
y_pred_test = dt_classifier.predict(X_test)

# Evaluate
train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred_test)
test_precision = precision_score(y_test, y_pred_test, zero_division=0)
test_recall = recall_score(y_test, y_pred_test, zero_division=0)
test_f1 = f1_score(y_test, y_pred_test, zero_division=0)

print(f"\nTraining Accuracy: {train_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test F1-Score: {test_f1:.4f}")

# Feature Importance
feature_importance = dt_classifier.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importance}).sort_values('Importance', ascending=False)

print(f"\nTop 5 Features:")
print(importance_df.head(5))

# Visualize Tree
fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(dt_classifier, feature_names=feature_names, class_names=['No Purchase', 'Purchase'], filled=True, rounded=True, ax=ax)
plt.title('Decision Tree - Customer Purchase Prediction', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('decision_tree.png', dpi=300, bbox_inches='tight')
print("\n✓ Tree visualization saved!")

# Performance Metrics Visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Decision Tree Performance', fontsize=16, fontweight='bold')

axes[0, 0].bar(['Train', 'Test'], [train_accuracy, test_accuracy], color=['#3498db', '#2ecc71'])
axes[0, 0].set_title('Accuracy'), axes[0, 0].set_ylim([0, 1]), axes[0, 0].grid(axis='y', alpha=0.3)

metrics = ['Precision', 'Recall', 'F1-Score']
test_scores = [test_precision, test_recall, test_f1]
axes[0, 1].bar(metrics, test_scores, color='#9b59b6'), axes[0, 1].set_title('Test Metrics'), axes[0, 1].set_ylim([0, 1]), axes[0, 1].grid(axis='y', alpha=0.3)

cm = confusion_matrix(y_test, y_pred_test)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0], xticklabels=['No Purchase', 'Purchase'], yticklabels=['No Purchase', 'Purchase'])
axes[1, 0].set_title('Confusion Matrix')

top_features = importance_df.head(10)
axes[1, 1].barh(top_features['Feature'], top_features['Importance'], color='#e74c3c')
axes[1, 1].set_title('Top 10 Features'), axes[1, 1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('decision_tree_metrics.png', dpi=300, bbox_inches='tight')
print("✓ Metrics visualization saved!")

# Sample Predictions
new_predictions = dt_classifier.predict(X_test.head(5))
new_probabilities = dt_classifier.predict_proba(X_test.head(5))

print(f"\nSample Predictions:")
for idx, (pred, proba) in enumerate(zip(new_predictions, new_probabilities)):
    label = 'PURCHASE' if pred == 1 else 'NO PURCHASE'
    confidence = max(proba) * 100
    print(f"   Customer {idx+1}: {label} (Confidence: {confidence:.2f}%)")

# Save Dataset
df.to_csv('bank_marketing_dataset.csv', index=False)
print("\n✓ Dataset saved: bank_marketing_dataset.csv")
print("✓ Analysis complete!") 

