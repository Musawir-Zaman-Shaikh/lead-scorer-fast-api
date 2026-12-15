from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "company_size",
    "website_visits",
    "email_opens",
    "response_hours",
    "industry_fit",
    "scope_complexity",
]
REQUIRED_COLS = FEATURE_COLS + ["converted", "deal_value"]


def load_colab_dataset() -> pd.DataFrame:
    """Load CSV from Colab folder or prompt file upload if not found."""
    for candidate in ["leads_10000.csv", "leads_1000.csv", "leads.csv"]:
        if Path(candidate).exists():
            print(f"Loaded dataset from Colab directory: {candidate}")
            return pd.read_csv(candidate)

    csv_files = sorted(Path(".").glob("*.csv"))
    if csv_files:
        print(f"Loaded dataset: {csv_files[0].name}")
        return pd.read_csv(csv_files[0])

    try:
        from google.colab import files

        print("No CSV found in Colab folder. Please upload your leads CSV file:")
        uploaded = files.upload()
        filename = next(iter(uploaded.keys()))
        print(f"Uploaded and loaded: {filename}")
        return pd.read_csv(filename)
    except ImportError as exc:
        raise FileNotFoundError(
            "Place leads_10000.csv, leads_1000.csv, or leads.csv in the working directory."
        ) from exc


def route_outreach_tier(score_pct: float) -> tuple[str, str]:
    if score_pct >= 70.0:
        return "Tier 1: High Priority", "Immediate phone call and custom proposal."
    if score_pct >= 40.0:
        return "Tier 2: Medium Priority", "Personalized multi-touch email follow-up sequence."
    return "Tier 3: Low Priority", "Low-touch automated newsletter nurture track."


# 1. Load imported dataset
df = load_colab_dataset()
missing = [col for col in REQUIRED_COLS if col not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing required columns: {missing}")

print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(df.head())

# 2. 80/20 stratified train-test split
X = df[FEATURE_COLS]
y_conv = df["converted"]
y_deal = df["deal_value"]

X_train, X_test, y_conv_train, y_conv_test, y_deal_train, y_deal_test = train_test_split(
    X, y_conv, y_deal, test_size=0.2, stratify=y_conv, random_state=42
)

# 3. Train Gradient Boosting Classifier & Gradient Boosting Regressor
gb_classifier = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
)
gb_classifier.fit(X_train, y_conv_train)

gb_regressor = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
)
gb_regressor.fit(X_train, y_deal_train)

# 4. Evaluate both models on the 20% test split
conv_preds = gb_classifier.predict(X_test)
conv_probs = gb_classifier.predict_proba(X_test)[:, 1]
deal_preds = gb_regressor.predict(X_test)

print("\n=== Gradient Boosting Evaluation (20% Test Split) ===")
print(
    f"Gradient Boosting Classifier -> Accuracy: {accuracy_score(y_conv_test, conv_preds) * 100:.2f}% | "
    f"ROC-AUC: {roc_auc_score(y_conv_test, conv_probs):.3f}"
)
print(
    f"Gradient Boosting Regressor  -> R² Score: {r2_score(y_deal_test, deal_preds):.3f} | "
    f"MAE: ${mean_absolute_error(y_deal_test, deal_preds):,.0f}"
)
print("\nClassification Report:")
print(classification_report(y_conv_test, conv_preds, target_names=["Not Converted", "Converted"]))

# 5. Plot Feature Importances for Both Models
clf_imp = pd.Series(gb_classifier.feature_importances_, index=FEATURE_COLS).sort_values()
reg_imp = pd.Series(gb_regressor.feature_importances_, index=FEATURE_COLS).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
clf_imp.plot(kind="barh", ax=axes[0], color="#0f766e")
axes[0].set_title("Gradient Boosting Classifier\n(Conversion Drivers)")
axes[0].set_xlabel("Importance")

reg_imp.plot(kind="barh", ax=axes[1], color="#d97706")
axes[1].set_title("Gradient Boosting Regressor\n(Deal Value Drivers)")
axes[1].set_xlabel("Importance")

plt.tight_layout()
plt.show()


# 6. Interactive Lead Scorer (Live What-If Sliders in Colab)
def score_lead(
    company_size=120,
    website_visits=11,
    email_opens=6,
    response_hours=12.0,
    industry_fit=4,
    scope_complexity=3,
):
    lead_df = pd.DataFrame(
        [
            {
                "company_size": company_size,
                "website_visits": website_visits,
                "email_opens": email_opens,
                "response_hours": response_hours,
                "industry_fit": industry_fit,
                "scope_complexity": scope_complexity,
            }
        ]
    )

    conv_prob = float(gb_classifier.predict_proba(lead_df)[0, 1]) * 100.0
    conv_label = "Will Convert (1)" if conv_prob >= 50.0 else "Unlikely to Convert (0)"
    deal_forecast = max(0.0, float(gb_regressor.predict(lead_df)[0]))
    tier, playbook = route_outreach_tier(conv_prob)

    print(f"Gradient Boosting Classifier -> Conversion Odds : {conv_prob:.1f}% ({conv_label})")
    print(f"Gradient Boosting Regressor  -> Deal Value      : ${deal_forecast:,.0f}")
    print(f"Outreach Routing             -> {tier}: {playbook}")


try:
    import ipywidgets as widgets

    widgets.interact(
        score_lead,
        company_size=widgets.IntSlider(min=5, max=300, step=5, value=120),
        website_visits=widgets.IntSlider(min=0, max=20, step=1, value=11),
        email_opens=widgets.IntSlider(min=0, max=10, step=1, value=6),
        response_hours=widgets.FloatSlider(min=0.5, max=96.0, step=0.5, value=12.0),
        industry_fit=widgets.IntSlider(min=1, max=5, step=1, value=4),
        scope_complexity=widgets.IntSlider(min=1, max=4, step=1, value=3),
    )
except ImportError:
    score_lead()