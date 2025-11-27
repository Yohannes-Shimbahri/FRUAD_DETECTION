import os
import yaml
import pandas as pd
import logging
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def add_balance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Balance-related features (STRONG correlation with fraud)"""
    col_map = {c: c for c in df.columns}

    # dest_amount_ratio (correlation: 0.180) - STRONG!
    if "amount" in df.columns:
        if "oldbalancedest" in df.columns:
            df["dest_amount_ratio"] = df["amount"] / (df["oldbalancedest"] + 1)
        elif "oldbalanceDest" in df.columns:
            df["dest_amount_ratio"] = df["amount"] / (df["oldbalanceDest"] + 1)

    # dest_zero_balance_before
    if "oldbalanceDest" in df.columns:
        df["dest_zero_balance_before"] = (df["oldbalanceDest"] == 0).astype(int)
    elif "oldbalancedest" in df.columns:
        df["dest_zero_balance_before"] = (df["oldbalancedest"] == 0).astype(int)

    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Amount-related features"""

    if "amount" in df.columns:
        # Log transform
        df["amount_log1p"] = np.log1p(df["amount"].clip(lower=0))

        # is_high_amount (correlation: 0.083)
        amount_99 = df["amount"].quantile(0.99)
        df["is_high_amount"] = (df["amount"] > amount_99).astype(int)

        # amount_to_balance_ratio
        if "oldbalanceorg" in df.columns:
            df["amount_to_balance_ratio"] = df["amount"] / (
                df["oldbalanceorg"].replace(0, np.nan).abs() + 1
            )
            df["amount_to_balance_ratio"] = df["amount_to_balance_ratio"].fillna(0)
        elif "oldbalanceOrg" in df.columns:
            df["amount_to_balance_ratio"] = df["amount"] / (
                df["oldbalanceOrg"].replace(0, np.nan).abs() + 1
            )
            df["amount_to_balance_ratio"] = df["amount_to_balance_ratio"].fillna(0)

    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time-based features"""
    # Convert step to hour of the day (0–23)
    df["hour"] = df["step"] % 24

    # is_night (correlation: 0.072)
    if "step" in df.columns:
        df["is_night"] = df["hour"].between(0, 6).astype(int)

    return df


def add_transaction_type_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transaction type features"""

    # is_high_risk_type (correlation: 0.041)
    if "type" in df.columns:
        df["is_high_risk_type"] = df["type"].isin(["TRANSFER", "CASH_OUT"]).astype(int)

    return df


def add_fraud_indicator_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combination features that indicate fraud - WITHOUT LEAKAGE
    Only uses information available BEFORE the transaction
    """

    # (using BEFORE balance and amount - both known at prediction time)
    if "oldbalanceOrg" in df.columns and "amount" in df.columns:
        df["sender_emptying_account"] = (
            df["amount"] >= df["oldbalanceOrg"] * 0.95  # Taking 95%+ of balance
        ).astype(int)

    # Check if destination has zero balance BEFORE transaction
    if "oldbalanceDest" in df.columns:
        df["dest_zero_balance_before"] = (df["oldbalanceDest"] == 0).astype(int)

    # Check if sender has zero balance BEFORE transaction
    if "oldbalanceOrg" in df.columns:
        df["sender_zero_balance_before"] = (df["oldbalanceOrg"] == 0).astype(int)

    # COMBO 1: Emptying account to send to empty destination
    # This is suspicious - often fraud pattern
    required_cols = ["sender_emptying_account", "dest_zero_balance_before"]
    if all(col in df.columns for col in required_cols):
        df["suspicious_combo1"] = (
            (df["sender_emptying_account"] == 1) & (df["dest_zero_balance_before"] == 1)
        ).astype(int)

    # COMBO 2: High amount + High risk type + Emptying account
    required_cols = ["is_high_amount", "is_high_risk_type", "sender_emptying_account"]
    if all(col in df.columns for col in required_cols):
        df["suspicious_combo2"] = (
            (df["is_high_amount"] == 1)
            & (df["is_high_risk_type"] == 1)
            & (df["sender_emptying_account"] == 1)
        ).astype(int)

    # COMBO 3: Large transfer to brand new account
    required_cols = ["amount", "dest_zero_balance_before", "is_high_risk_type"]
    if all(col in df.columns for col in required_cols):
        df["large_to_new_account"] = (
            (df["amount"] > 100000)
            & (df["dest_zero_balance_before"] == 1)
            & (df["is_high_risk_type"] == 1)
        ).astype(int)

    # 4: Sending from empty account (weird but possible - overdraft?)
    required_cols = ["sender_zero_balance_before", "is_high_amount"]
    if all(col in df.columns for col in required_cols):
        df["sending_from_empty"] = (
            (df["sender_zero_balance_before"] == 1) & (df["is_high_amount"] == 1)
        ).astype(int)

    # Amount is suspiciously close to current balance
    if "oldbalanceOrg" in df.columns and "amount" in df.columns:
        balance_ratio = df["amount"] / (df["oldbalanceOrg"] + 1)
        df["amount_near_full_balance"] = (
            (balance_ratio > 0.8) & (balance_ratio < 1.2)
        ).astype(int)

    return df


def drop_unnecessary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns not needed for training"""

    cols_to_drop = [
        "nameOrig",  # String identifier
        "nameDest",  # String identifier
        "type",  # Already encoded as is_high_risk_type
        "isFlaggedFraud",  # Weak correlation (0.044) + potential leakage
        "step",  # Already used to create is_night
        "newbalanceOrig",  # possible data leakage (can not know new balance before transaction)
        "newbalanceDest",  # possible data leakage (can not know new balance before transaction)
        ## "amount_to_balance_ratio",  # possible data leakage (high ROC - AUC score)
        ## "amount_near_full_balance",  # possible data leakage (high ROC - AUC score)
    ]

    cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    logging.info(f"Dropped columns: {cols_to_drop}")

    return df


def encode_categoricals(df: pd.DataFrame, categorical_cols=None):
    """Encode categorical columns"""
    if categorical_cols is None:
        categorical_cols = [
            c
            for c in df.select_dtypes(include=["object", "category"]).columns
            if df[c].nunique() < 200
        ]

    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        try:
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        except Exception:
            continue
    return df, encoders


def feature_engineer(
    input_path: str,
    train_output_path: str,
    eval_output_path: str,
    eval_frac=0.2,
    random_state=42,
):
    logging.info("Loading cleaned data from %s", input_path)
    df = pd.read_parquet(input_path)
    logging.info("Initial shape: %s", df.shape)
    logging.info("Initial columns: %s", df.columns.tolist())

    # Apply feature engineering in order
    df = add_balance_features(df)
    df = add_amount_features(df)
    df = add_temporal_features(df)
    df = add_transaction_type_features(df)
    df = add_fraud_indicator_features(df)
    df = drop_unnecessary_columns(df)
    df, encoders = encode_categoricals(df)

    # Split train/eval
    train_df, eval_df = train_test_split(
        df, test_size=eval_frac, random_state=random_state, shuffle=True
    )

    # Save
    os.makedirs(os.path.dirname(train_output_path), exist_ok=True)
    os.makedirs(os.path.dirname(eval_output_path), exist_ok=True)
    train_df.to_parquet(train_output_path, index=False)
    eval_df.to_parquet(eval_output_path, index=False)

    # Log new features
    logging.info(
        "Saved train features to %s (shape %s)", train_output_path, train_df.shape
    )
    logging.info(
        "Saved eval features to %s (shape %s)", eval_output_path, eval_df.shape
    )


if __name__ == "__main__":
    params = load_params()
    fe_params = params.get("feature_engineering", {})
    input_path = fe_params.get("input")
    train_output_path = fe_params.get("train_output")  # train features
    eval_output_path = fe_params.get(
        "eval_output", "data/features/eval_features.parquet"
    )

    if not input_path or not train_output_path:
        logging.error(
            "Please set feature_engineering.input and feature_engineering.output in params.yaml"
        )
        raise SystemExit(1)

    feature_engineer(input_path, train_output_path, eval_output_path)
