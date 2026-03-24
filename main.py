import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)
from sklearn.decomposition import PCA

RANDOM_STATE = 42
DATA_PATH = "creditcard.csv"

sns.set_theme(style="whitegrid")
np.random.seed(RANDOM_STATE)

print("=" * 80)
print("Loading data")
print("=" * 80)

df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isna().sum().sort_values(ascending=False).head(10))
print("\nDuplicates:", df.duplicated().sum())

target_col = "Class"
feature_cols = [c for c in df.columns if c != target_col]

print("\nTarget distribution:")
target_counts = df[target_col].value_counts().sort_index()
print(target_counts)
print("\nTarget ratio:")
print((target_counts / len(df)).round(6))

print("\nDescriptive statistics for Amount:")
print(df["Amount"].describe())

print("\nDescriptive statistics for Time:")
print(df["Time"].describe())

print("\nClass-wise Amount summary:")
print(df.groupby(target_col)["Amount"].describe())

print("=" * 80)
print("Exploratory Data Analysis")
print("=" * 80)

plt.figure(figsize=(8, 6))
sns.countplot(x=target_col, data=df)
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.histplot(np.log1p(df["Amount"]), bins=60, kde=True)
plt.title("Log1p Amount Distribution")
plt.xlabel("log1p(Amount)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.boxplot(x=target_col, y=np.log1p(df["Amount"]), data=df)
plt.title("Log1p Amount by Class")
plt.xlabel("Class")
plt.ylabel("log1p(Amount)")
plt.tight_layout()
plt.show()

df["Time_Bin"] = pd.cut(df["Time"], bins=20)
time_counts = df.groupby("Time_Bin", observed=False)[target_col].count().reset_index(name="Count")

plt.figure(figsize=(14, 6))
sns.barplot(data=time_counts, x="Time_Bin", y="Count")
plt.title("Transaction Count Across Time Bins")
plt.xlabel("Time Bin")
plt.ylabel("Count")
plt.xticks(rotation=75)
plt.tight_layout()
plt.show()

corr = df.drop(columns=["Time_Bin"]).corr(numeric_only=True)
top_corr = corr[target_col].drop(target_col).abs().sort_values(ascending=False).head(20)

plt.figure(figsize=(12, 8))
sns.barplot(x=top_corr.values, y=top_corr.index)
plt.title("Top 20 Absolute Correlations with Class")
plt.xlabel("Absolute Correlation")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

heatmap_features = top_corr.index.tolist() + [target_col]
plt.figure(figsize=(12, 10))
sns.heatmap(corr.loc[heatmap_features, heatmap_features], cmap="coolwarm", center=0)
plt.title("Correlation Heatmap for Most Relevant Features")
plt.tight_layout()
plt.show()

sample_n = min(6000, len(df))
sample_df = df.sample(n=sample_n, random_state=RANDOM_STATE)

pca_features = sample_df[feature_cols].copy()
pca_features_scaled = StandardScaler().fit_transform(pca_features)
pca = PCA(n_components=2, random_state=RANDOM_STATE)
pca_result = pca.fit_transform(pca_features_scaled)

pca_plot_df = pd.DataFrame({
    "PC1": pca_result[:, 0],
    "PC2": pca_result[:, 1],
    "Class": sample_df[target_col].values
})

plt.figure(figsize=(12, 8))
sns.scatterplot(data=pca_plot_df, x="PC1", y="PC2", hue="Class", alpha=0.6, s=20)
plt.title("PCA Projection of a Stratified Sample")
plt.tight_layout()
plt.show()

df = df.drop(columns=["Time_Bin"])

print("=" * 80)
print("Preprocessing and split")
print("=" * 80)

X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Train shape:", X_train.shape, y_train.shape)
print("Test shape:", X_test.shape, y_test.shape)
print("Train class distribution:")
print(y_train.value_counts(normalize=True).sort_index())
print("Test class distribution:")
print(y_test.value_counts(normalize=True).sort_index())

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

def evaluate_model(name, model, X_te, y_te):
    y_pred = model.predict(X_te)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_te)[:, 1]
    else:
        y_prob = model.decision_function(X_te)

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_te, y_pred),
        "Precision": precision_score(y_te, y_pred, zero_division=0),
        "Recall": recall_score(y_te, y_pred, zero_division=0),
        "F1": f1_score(y_te, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_te, y_prob)
    }
    print("\n" + "-" * 80)
    print(name)
    print("-" * 80)
    print("Confusion matrix:")
    print(confusion_matrix(y_te, y_pred))
    print("\nClassification report:")
    print(classification_report(y_te, y_pred, digits=4, zero_division=0))
    return result, y_prob, y_pred

def cross_val_summary(name, estimator, X_tr, y_tr):
    scores = cross_validate(
        estimator,
        X_tr,
        y_tr,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False
    )
    summary = {
        "Model": name,
        "CV_Accuracy": scores["test_accuracy"].mean(),
        "CV_Precision": scores["test_precision"].mean(),
        "CV_Recall": scores["test_recall"].mean(),
        "CV_F1": scores["test_f1"].mean(),
        "CV_ROC_AUC": scores["test_roc_auc"].mean()
    }
    return summary

print("=" * 80)
print("Baseline cross-validation")
print("=" * 80)

baseline_logit = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE, class_weight="balanced"))
])

baseline_tree = DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced")

baseline_rf = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_estimators=100,
    n_jobs=-1,
    class_weight="balanced_subsample"
)

baseline_results = []
baseline_results.append(cross_val_summary("Baseline Logistic Regression", baseline_logit, X_train, y_train))
baseline_results.append(cross_val_summary("Baseline Decision Tree", baseline_tree, X_train, y_train))
baseline_results.append(cross_val_summary("Baseline Random Forest", baseline_rf, X_train, y_train))

baseline_df = pd.DataFrame(baseline_results)
print(baseline_df.round(5))

print("=" * 80)
print("Hyperparameter tuning with 5-fold cross-validation")
print("=" * 80)

logit_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE, class_weight="balanced"))
])

logit_grid = {
    "model__C": [0.1, 1.0, 10.0],
    "model__penalty": ["l1", "l2"],
    "model__solver": ["liblinear"]
}

tree_model = DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced")
tree_grid = {
    "max_depth": [None, 8, 16],
    "min_samples_split": [2, 10],
    "min_samples_leaf": [1, 5]
}

rf_model = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced_subsample"
)
rf_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 12],
    "min_samples_leaf": [1, 5]
}

searches = {}

searches["Logistic Regression"] = GridSearchCV(
    estimator=logit_pipe,
    param_grid=logit_grid,
    scoring=scoring,
    refit="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=False
)

searches["Decision Tree"] = GridSearchCV(
    estimator=tree_model,
    param_grid=tree_grid,
    scoring=scoring,
    refit="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=False
)

searches["Random Forest"] = GridSearchCV(
    estimator=rf_model,
    param_grid=rf_grid,
    scoring=scoring,
    refit="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=False
)

tuned_models = {}
tuned_cv_summaries = []

for name, search in searches.items():
    print("\n" + "=" * 80)
    print("Tuning:", name)
    print("=" * 80)
    search.fit(X_train, y_train)
    tuned_models[name] = search.best_estimator_
    best_idx = search.best_index_
    cv_res = search.cv_results_
    summary = {
        "Model": name,
        "Best_Params": search.best_params_,
        "Best_CV_Accuracy": cv_res["mean_test_accuracy"][best_idx],
        "Best_CV_Precision": cv_res["mean_test_precision"][best_idx],
        "Best_CV_Recall": cv_res["mean_test_recall"][best_idx],
        "Best_CV_F1": cv_res["mean_test_f1"][best_idx],
        "Best_CV_ROC_AUC": cv_res["mean_test_roc_auc"][best_idx]
    }
    tuned_cv_summaries.append(summary)
    print("Best params:", search.best_params_)
    print("Best CV F1:", round(search.best_score_, 5))
    print("Best CV Accuracy:", round(summary["Best_CV_Accuracy"], 5))
    print("Best CV Precision:", round(summary["Best_CV_Precision"], 5))
    print("Best CV Recall:", round(summary["Best_CV_Recall"], 5))
    print("Best CV ROC AUC:", round(summary["Best_CV_ROC_AUC"], 5))

tuned_cv_df = pd.DataFrame(tuned_cv_summaries)
print("\nTuned cross-validation summary:")
print(tuned_cv_df[[
    "Model",
    "Best_CV_Accuracy",
    "Best_CV_Precision",
    "Best_CV_Recall",
    "Best_CV_F1",
    "Best_CV_ROC_AUC"
]].round(5))

print("=" * 80)
print("Final evaluation on the hold-out test set")
print("=" * 80)

final_rows = []
roc_data = []

for name, model in tuned_models.items():
    result, y_prob, y_pred = evaluate_model(name, model, X_test, y_test)
    final_rows.append(result)
    roc_data.append((name, y_test, y_prob))

final_df = pd.DataFrame(final_rows)
print("\nFinal test set comparison:")
print(final_df.round(5).sort_values(by="F1", ascending=False))

best_name = final_df.sort_values(by="F1", ascending=False).iloc[0]["Model"]
best_model = tuned_models[best_name]

print("\nBest tuned model by test F1:", best_name)

for name, y_true, y_score in roc_data:
    plt.figure(figsize=(8, 6))
    RocCurveDisplay.from_predictions(y_true, y_score, name=name)
    plt.title(f"ROC Curve - {name}")
    plt.tight_layout()
    plt.show()

for name, model in tuned_models.items():
    plt.figure(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, model.predict(X_test), colorbar=False)
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.show()

print("=" * 80)
print("Model comparison table")
print("=" * 80)

comparison = baseline_df.merge(
    tuned_cv_df,
    on="Model",
    how="inner"
)

comparison["Test_Accuracy"] = comparison["Model"].map(final_df.set_index("Model")["Accuracy"])
comparison["Test_Precision"] = comparison["Model"].map(final_df.set_index("Model")["Precision"])
comparison["Test_Recall"] = comparison["Model"].map(final_df.set_index("Model")["Recall"])
comparison["Test_F1"] = comparison["Model"].map(final_df.set_index("Model")["F1"])
comparison["Test_ROC_AUC"] = comparison["Model"].map(final_df.set_index("Model")["ROC_AUC"])

print(comparison.round(5))

print("=" * 80)
print("Feature importance / coefficient analysis")
print("=" * 80)

if "Logistic Regression" in tuned_models:
    logit_best = tuned_models["Logistic Regression"]
    coef = logit_best.named_steps["model"].coef_[0]
    coef_df = pd.DataFrame({
        "Feature": feature_cols,
        "Coefficient": coef
    }).sort_values(by="Coefficient", ascending=False)

    print("\nTop 10 positive logistic coefficients:")
    print(coef_df.head(10).round(6))
    print("\nTop 10 negative logistic coefficients:")
    print(coef_df.tail(10).round(6))

    top_coef = pd.concat([coef_df.head(10), coef_df.tail(10)]).sort_values(by="Coefficient")
    plt.figure(figsize=(12, 6))
    sns.barplot(data=top_coef, x="Coefficient", y="Feature")
    plt.title("Logistic Regression Coefficients")
    plt.tight_layout()
    plt.show()

if "Decision Tree" in tuned_models:
    tree_best = tuned_models["Decision Tree"]
    tree_imp = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": tree_best.feature_importances_
    }).sort_values(by="Importance", ascending=False)
    print("\nTop 10 Decision Tree feature importances:")
    print(tree_imp.head(10).round(6))

    plt.figure(figsize=(12, 6))
    sns.barplot(data=tree_imp.head(15), x="Importance", y="Feature")
    plt.title("Decision Tree Feature Importances")
    plt.tight_layout()
    plt.show()

if "Random Forest" in tuned_models:
    rf_best = tuned_models["Random Forest"]
    rf_imp = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": rf_best.feature_importances_
    }).sort_values(by="Importance", ascending=False)
    print("\nTop 10 Random Forest feature importances:")
    print(rf_imp.head(10).round(6))

    plt.figure(figsize=(12, 6))
    sns.barplot(data=rf_imp.head(15), x="Importance", y="Feature")
    plt.title("Random Forest Feature Importances")
    plt.tight_layout()
    plt.show()

print("=" * 80)
print("Done")
print("=" * 80)