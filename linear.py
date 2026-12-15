from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "company_size",
    "website_visits",
    "email_opens",
    "response_hours",
    "industry_fit",
    "scope_complexity",
]


def generate_leads_dataset(n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    """Generate 800-row B2B lead dataset directly in Colab (no file upload needed)."""
    rng = np.random.default_rng(seed)

    company_size = rng.integers(5, 301, size=n_samples)
    website_visits = rng.integers(0, 21, size=n_samples)
    email_opens = rng.integers(0, 11, size=n_samples)
    response_hours = np.round(rng.uniform(0.5, 96.0, size=n_samples), 1)
    industry_fit = rng.integers(1, 6, size=n_samples)
    scope_complexity = rng.integers(1, 5, size=n_samples)

    df = pd.DataFrame(
        {
            "company_size": company_size,
            "website_visits": website_visits,
            "email_opens": email_opens,
            "response_hours": response_hours,
            "industry_fit": industry_fit,
            "scope_complexity": scope_complexity,
        }
    )

    z = (df[FEATURE_COLS] - df[FEATURE_COLS].mean()) / df[FEATURE_COLS].std(ddof=0)
    logits = 1.75 * (
        1.21 * z["website_visits"]
        + 0.98 * z["email_opens"]
        + 0.94 * z["company_size"]
        + 0.82 * z["industry_fit"]
        - 0.89 * z["response_hours"]
        + 0.25 * z["scope_complexity"]
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    df["converted"] = rng.binomial(1, probs)

    deal_signal = (
        4500.0
        + 145.0 * company_size
        + 6800.0 * scope_complexity
        + 2600.0 * industry_fit
        + 420.0 * website_visits
        - 25.0 * response_hours
    )
    deal_noise = rng.normal(0.0, 4100.0, size=n_samples)
    df["deal_value"] = np.round(np.clip(deal_signal + deal_noise, 2500.0, None), 2)
    return df


def route_outreach_tier(score_pct: float) -> tuple[str, str]:
    if score_pct >= 70.0:
        return "Tier 1: High Priority", "Immediate phone call and custom proposal."
    if score_pct >= 40.0:
        return "Tier 2: Medium Priority", "Personalized multi-touch email follow-up sequence."
    return "Tier 3: Low Priority", "Low-touch automated newsletter nurture track."


# 1. Generate dataset (800 rows x 8 columns) and save locally in Colab runtime
df = generate_leads_dataset(n_samples=800, seed=42)
df.to_csv(Path("leads.csv"), index=False)
print(f"Dataset ready: {df.shape[0]} rows x {df.shape[1]} columns")
print(df.head())

# 2. 80/20 stratified split & StandardScaler
X = df[FEATURE_COLS]
y_conv = df["converted"]
y_deal = df["deal_value"]

X_train, X_test, y_conv_train, y_conv_test, y_deal_train, y_deal_test = train_test_split(
    X, y_conv, y_deal, test_size=0.2, stratify=y_conv, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Train all three models
log_model = LogisticRegression(random_state=42, max_iter=1000).fit(X_train_scaled, y_conv_train)
knn_model = KNeighborsClassifier(n_neighbors=7).fit(X_train_scaled, y_conv_train)
lin_model = LinearRegression().fit(X_train_scaled, y_deal_train)

# 4. Evaluate on 20% test set (160 leads)
log_preds = log_model.predict(X_test_scaled)
log_probs = log_model.predict_proba(X_test_scaled)[:, 1]
knn_preds = knn_model.predict(X_test_scaled)
knn_probs = knn_model.predict_proba(X_test_scaled)[:, 1]
deal_preds = lin_model.predict(X_test_scaled)

print("\n=== Evaluation Benchmarks (Test Set: 160 Leads) ===")
print(f"Logistic Regression Accuracy : {accuracy_score(y_conv_test, log_preds)*100:.1f}% | ROC-AUC: {roc_auc_score(y_conv_test, log_probs):.3f}")
print(f"KNN (k=7) Accuracy           : {accuracy_score(y_conv_test, knn_preds)*100:.1f}% | ROC-AUC: {roc_auc_score(y_conv_test, knn_probs):.3f}")
print(f"Linear Regression R²         : {r2_score(y_deal_test, deal_preds):.2f}   | MAE: ${mean_absolute_error(y_deal_test, deal_preds):,.0f}")

# 5. Feature Weights Chart
weights_df = pd.DataFrame({"Feature": FEATURE_COLS, "Weight": log_model.coef_[0]}).sort_values("Weight")
colors = ["#d97706" if w < 0 else "#0f766e" for w in weights_df["Weight"]]
plt.figure(figsize=(8, 4))
plt.barh(weights_df["Feature"], weights_df["Weight"], color=colors)
plt.axvline(0, color="gray", linewidth=0.8)
plt.title("What Drives Lead Conversion? (Logistic Regression Weights)")
plt.xlabel("Standardized Log-Odds Weight")
plt.tight_layout()
plt.show()


# 6. Interactive Lead Scorer (Works directly inside Google Colab)
def score_lead(
    company_size=120,
    website_visits=11,
    email_opens=6,
    response_hours=12.0,
    industry_fit=4,
    scope_complexity=3,
    logistic_weight=0.5,
):
    lead_df = pd.DataFrame([{
        "company_size": company_size,
        "website_visits": website_visits,
        "email_opens": email_opens,
        "response_hours": response_hours,
        "industry_fit": industry_fit,
        "scope_complexity": scope_complexity,
    }])
    lead_scaled = scaler.transform(lead_df)

    log_pct = float(log_model.predict_proba(lead_scaled)[0, 1]) * 100.0
    knn_pct = float(knn_model.predict_proba(lead_scaled)[0, 1]) * 100.0
    blended = logistic_weight * log_pct + (1.0 - logistic_weight) * knn_pct
    deal_val = max(0.0, float(lin_model.predict(lead_scaled)[0]))
    tier, playbook = route_outreach_tier(blended)

    print(f"Logistic Regression Odds : {log_pct:.1f}%")
    print(f"KNN (k=7) Match Odds     : {knn_pct:.1f}%")
    print(f"Blended Priority Score   : {blended:.1f}%")
    print(f"Forecasted Deal Value    : ${deal_val:,.0f}")
    print(f"Routing                  : {tier} -> {playbook}")

    distances, indices = knn_model.kneighbors(lead_scaled, n_neighbors=7)
    neighbors = X_train.reset_index(drop=True).iloc[indices[0]].copy()
    neighbors["converted"] = y_conv_train.reset_index(drop=True).iloc[indices[0]].values
    neighbors["deal_value ($)"] = y_deal_train.reset_index(drop=True).iloc[indices[0]].values
    neighbors["distance"] = np.round(distances[0], 3)
    print("\n7 Nearest Historical Leads:")
    print(neighbors.to_string(index=False))


try:
    import ipywidgets as widgets
    from IPython.display import display

    widgets.interact(
        score_lead,
        company_size=widgets.IntSlider(min=5, max=300, step=5, value=120),
        website_visits=widgets.IntSlider(min=0, max=20, step=1, value=11),
        email_opens=widgets.IntSlider(min=0, max=10, step=1, value=6),
        response_hours=widgets.FloatSlider(min=0.5, max=96.0, step=0.5, value=12.0),
        industry_fit=widgets.IntSlider(min=1, max=5, step=1, value=4),
        scope_complexity=widgets.IntSlider(min=1, max=4, step=1, value=3),
        logistic_weight=widgets.FloatSlider(min=0.0, max=1.0, step=0.05, value=0.5),
    )
except ImportError:
    score_lead()