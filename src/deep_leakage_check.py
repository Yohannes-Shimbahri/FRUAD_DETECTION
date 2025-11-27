"""
Deep dive into potential data leakage
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns


def load_and_analyze():
    """Deep analysis of the dataset"""

    print("=" * 80)
    print("DEEP LEAKAGE ANALYSIS")
    print("=" * 80)

    # Load features
    df = pd.read_parquet("data/features/final_features.parquet")

    print(f"\nDataset shape: {df.shape}")
    print(f"Fraud rate: {df['isFraud'].mean() * 100:.4f}%")
    print(f"\nAll features: {list(df.columns)}")

    # Check for perfect predictors
    print("\n" + "=" * 80)
    print("CHECKING EACH FEATURE INDIVIDUALLY")
    print("=" * 80)

    X = df.drop("isFraud", axis=1)
    y = df["isFraud"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Test each feature individually
    feature_scores = {}

    for col in X.columns:
        # Train on single feature
        rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        rf.fit(X_train[[col]].values.reshape(-1, 1), y_train)

        y_pred_proba = rf.predict_proba(X_test[[col]].values.reshape(-1, 1))[:, 1]
        roc_auc = roc_auc_score(y_test, y_pred_proba)

        feature_scores[col] = roc_auc

        if roc_auc > 0.90:
            print(f"🚨 {col:40s} ROC-AUC: {roc_auc:.4f} (SUSPICIOUS!)")
        elif roc_auc > 0.75:
            print(f"⚠️  {col:40s} ROC-AUC: {roc_auc:.4f} (Very strong)")
        elif roc_auc > 0.60:
            print(f"✓  {col:40s} ROC-AUC: {roc_auc:.4f} (Good)")

    # Sort and show top features
    print("\n" + "=" * 80)
    print("TOP 10 MOST PREDICTIVE FEATURES (by single-feature ROC-AUC):")
    print("=" * 80)

    sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)[
        :10
    ]
    for feat, score in sorted_features:
        status = (
            "🚨 SUSPICIOUS"
            if score > 0.90
            else "⚠️  STRONG"
            if score > 0.75
            else "✓ Good"
        )
        print(f"{feat:40s} {score:.4f}  {status}")

    # Analyze the PaySim dataset characteristics
    print("\n" + "=" * 80)
    print("PAYSIM DATASET ANALYSIS")
    print("=" * 80)

    # Check if fraud cases have obvious patterns
    fraud_df = df[df["isFraud"] == 1]
    non_fraud_df = df[df["isFraud"] == 0].sample(len(fraud_df), random_state=42)

    print("\nFraud vs Non-Fraud Statistics:")
    print("-" * 80)

    for col in X.columns[:10]:  # Check first 10 features
        if df[col].dtype in [np.float64, np.int64]:
            fraud_mean = fraud_df[col].mean()
            non_fraud_mean = non_fraud_df[col].mean()
            separation = abs(fraud_mean - non_fraud_mean) / (
                non_fraud_df[col].std() + 1e-10
            )

            if separation > 2:
                print(f"⚠️  {col:40s} Separation: {separation:.2f}σ (very distinct!)")
            elif separation > 1:
                print(f"✓  {col:40s} Separation: {separation:.2f}σ")

    # Create visualization
    plt.figure(figsize=(14, 10))

    # Plot 1: Feature importance by single-feature performance
    plt.subplot(2, 2, 1)
    top_features = dict(sorted_features[:15])
    colors = [
        "red" if v > 0.90 else "orange" if v > 0.75 else "green"
        for v in top_features.values()
    ]
    plt.barh(list(top_features.keys()), list(top_features.values()), color=colors)
    plt.xlabel("Single-Feature ROC-AUC")
    plt.title("Top 15 Features by Individual Predictive Power")
    plt.axvline(x=0.90, color="red", linestyle="--", label="Suspicious threshold")
    plt.axvline(x=0.75, color="orange", linestyle="--", label="Strong threshold")
    plt.legend()

    # Plot 2: Correlation heatmap
    plt.subplot(2, 2, 2)
    corr_matrix = df.corr()
    sns.heatmap(
        corr_matrix[["isFraud"]].sort_values("isFraud", ascending=False)[:15],
        annot=True,
        fmt=".3f",
        cmap="RdYlGn_r",
        center=0,
    )
    plt.title("Top 15 Feature Correlations with Fraud")

    # Plot 3: Distribution of key features
    plt.subplot(2, 2, 3)
    top_feature = sorted_features[0][0]
    df[df["isFraud"] == 0][top_feature].hist(
        bins=50, alpha=0.5, label="Non-Fraud", density=True
    )
    df[df["isFraud"] == 1][top_feature].hist(
        bins=50, alpha=0.5, label="Fraud", density=True
    )
    plt.xlabel(top_feature)
    plt.ylabel("Density")
    plt.title(f"Distribution: {top_feature}")
    plt.legend()

    # Plot 4: Fraud rate by feature bins
    plt.subplot(2, 2, 4)
    feature_bins = pd.qcut(df[top_feature], q=10, duplicates="drop")
    fraud_rate_by_bin = df.groupby(feature_bins)["isFraud"].mean()
    fraud_rate_by_bin.plot(kind="bar")
    plt.xlabel(f"{top_feature} (binned)")
    plt.ylabel("Fraud Rate")
    plt.title(f"Fraud Rate by {top_feature} Quantile")
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()
    plt.savefig("deep_leakage_analysis.png", dpi=300, bbox_inches="tight")
    print("\n📊 Deep analysis visualization saved to 'deep_leakage_analysis.png'")

    # Final verdict
    print("\n" + "=" * 80)
    print("VERDICT:")
    print("=" * 80)

    max_single_feature_auc = max(feature_scores.values())

    if max_single_feature_auc > 0.95:
        print("🚨 CRITICAL: At least one feature has >95% AUC by itself!")
        print("   This is almost certainly data leakage.")
        print(
            f"   Problem feature: {max(feature_scores.items(), key=lambda x: x[1])[0]}"
        )
    elif max_single_feature_auc > 0.85:
        print("⚠️  WARNING: Very high single-feature performance detected")
        print("   This could be leakage OR the PaySim dataset is 'too easy'")
        print("   PaySim is synthetic and known to have very obvious fraud patterns")
    else:
        print("✅ No single feature dominates - this looks legitimate!")

    print("\n" + "=" * 80)
    print("PAYSIM DATASET CONTEXT:")
    print("=" * 80)
    print("""
The PaySim dataset is a SYNTHETIC dataset created for research.
It's known to have very clean, obvious fraud patterns that may not
reflect real-world complexity. High performance (>95% AUC) on this
dataset is actually normal and expected, even without leakage.

Real-world fraud detection typically achieves:
- 70-85% precision
- 70-85% recall  
- 75-90% ROC-AUC

Your 99.91% ROC-AUC might be legitimate for PaySim, but would be
unrealistic for real production fraud detection.
    """)

    return feature_scores


if __name__ == "__main__":
    scores = load_and_analyze()

    print("\n" + "=" * 80)
    print("RECOMMENDATION:")
    print("=" * 80)
    print("""
If no single feature has >95% AUC:
  → Your model is likely clean (no leakage)
  → High performance is due to PaySim being 'too easy'
  → This is fine for learning, but be cautious about real-world expectations

If any feature has >95% AUC:
  → Investigate that feature immediately
  → It likely contains post-transaction information
    """)
