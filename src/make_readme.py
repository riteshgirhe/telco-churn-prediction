"""Write README.md and career_drafts.md from the saved result files.

Run from the project root, after notebooks 05, 06 and 07 have finished:
    python src/make_readme.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.roi import break_even_probability

R = ROOT / "reports"
FIG = R / "figures"

NEEDED = ["test_results.csv", "roi_table.csv", "gains_table.csv", "calibration_table.csv",
          "model_comparison.csv", "top_drivers.csv", "sensitivity_cost.csv", "sensitivity_discount.csv",
          "final_policy.json", "key_numbers.json", "best_model.json"]
missing = [f for f in NEEDED if not (R / f).exists()]
if missing:
    sys.exit("Missing files in reports/: " + ", ".join(missing) +
             "\nRun the notebooks (and the save cell at the end of notebook 06) first.")


def fmt(v):
    if isinstance(v, float):
        s = f"{v:.3f}".rstrip("0").rstrip(".")
        return s if s not in ("", "-0") else "0"
    return str(v)


def money(v):
    return f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}"


def md_table(df, index=True):
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r.tolist()) + " |")
    return "\n".join(lines)


def img(name, alt, width=None):
    if not (FIG / name).exists():
        return ""
    w = f' width="{width}"' if width else ""
    return f'<img src="reports/figures/{name}" alt="{alt}"{w}>\n'


test = pd.read_csv(R / "test_results.csv", index_col=0)
pol = pd.read_csv(R / "roi_table.csv", index_col=0)
gains = pd.read_csv(R / "gains_table.csv")
cal = pd.read_csv(R / "calibration_table.csv", index_col=0)
comp = pd.read_csv(R / "model_comparison.csv", index_col=0)
drivers = pd.read_csv(R / "top_drivers.csv", index_col=0).iloc[:, 0]
sens_cost = pd.read_csv(R / "sensitivity_cost.csv", index_col=0)
sens_disc = pd.read_csv(R / "sensitivity_discount.csv", index_col=0)
sens_cost.index.name = "Acceptance rate"
sens_disc.index.name = "Acceptance rate"
policy = json.load(open(R / "final_policy.json"))
key = json.load(open(R / "key_numbers.json"))
meta = json.load(open(R / "best_model.json"))
A = policy["assumptions"]

auc, auc_lo, auc_hi = test.loc["ROC-AUC", ["test", "ci_low", "ci_high"]]
pr, pr_lo, pr_hi = test.loc["PR-AUC", ["test", "ci_low", "ci_high"]]
brier = test.loc["Brier", "test"]

cal_gap = (cal["predicted"] - cal["actual"]).abs()
g20 = gains[gains["contact_top_%"] == 20].iloc[0]
g30 = gains[gains["contact_top_%"] == 30].iloc[0]

nobody = pol.loc["Contact nobody"]
everyone = pol.loc["Contact everyone"]
polA = pol.loc[[i for i in pol.index if i.startswith("A:")][0]]
polB = pol.loc[[i for i in pol.index if i.startswith("B:")][0]]
be_acc = key.get("break_even_acceptance")
be_acc_txt = f"{be_acc * 100:.0f}%" if be_acc is not None else "n/a"
be_p65 = break_even_probability(65.0, A)
top5 = [str(i) for i in drivers.index[:5]]
if cal_gap.max() <= 0.05:
    cal_txt = (f"predicted and actual churn rates agree closely across risk deciles (largest gap "
               f"{cal_gap.max() * 100:.1f} percentage points, average {cal_gap.mean() * 100:.1f}), so the probabilities can be used in the profit calculation.")
else:
    cal_txt = (f"predicted and actual churn rates differ by up to {cal_gap.max() * 100:.1f} percentage points across risk deciles "
               f"(average {cal_gap.mean() * 100:.1f}), so the profit figures carry extra uncertainty.")
n_test, n_churn = key["n_test"], key["churners_test"]

comp_show = comp[["roc_auc", "pr_auc", "brier", "pr_gap"]].copy()
comp_show.columns = ["ROC-AUC", "PR-AUC", "Brier (lower is better)", "Train minus validation PR-AUC"]
comp_show.index.name = "Model (5-fold CV on training data)"

readme = f"""# Telecom Customer Churn Prediction with Business ROI

Predicts which telecom customers are likely to leave, then decides **who is actually worth contacting**
once the cost of a retention offer is counted. Built on the public IBM Telco sample data (7,043 customers).

{img("15_gains_curve.png", "Cumulative gains curve", 520)}
## Business Problem
A telecom company loses customers every month. The retention team can only contact some of them with a
discount offer, and the offer also costs money when it goes to customers who would have stayed anyway.
Who should they call, and how many?

## Key Results
Measured once on a held-out test set ({n_test:,} customers, {n_churn} of whom churned). Ranges are 95% bootstrap intervals.

- **Model:** {meta["chosen"]} with {len(meta["features"])} features. ROC-AUC **{auc:.3f}** ({auc_lo:.3f} to {auc_hi:.3f}),
  PR-AUC **{pr:.3f}** ({pr_lo:.3f} to {pr_hi:.3f}), Brier score {brier:.3f}.
- **Calibration:** {cal_txt}
- **Targeting:** contacting the top 20% of customers by risk reaches **{g20["share_of_churners_%"]:.0f}%** of all churners
  (lift {g20["lift"]:.1f}x). The top 30% reaches {g30["share_of_churners_%"]:.0f}%.
- **Campaign profit (assumed costs, see below):** contacting customers whose expected profit is positive
  contacts {polA["contacted_%"]:.0f}% of customers and earns **{money(polA["profit_per_customer"])} per customer**
  ({money(polA["ci_low"])} to {money(polA["ci_high"])}), against {money(everyone["profit_per_customer"])} for contacting everyone
  and $0 for contacting nobody. A single probability cut-off ({polB.name}) earns {money(polB["profit_per_customer"])}.
- **Break-even:** under these assumptions the campaign makes money as long as at least **{be_acc_txt}** of contacted customers accept the offer.
- **Strongest drivers:** {", ".join(top5)}.

{img("13_profit_vs_threshold.png", "Profit versus threshold", 480)}
## Recommendations
1. **Target by expected profit, not by risk alone.** Contact a customer only when their churn probability is above
   a break-even point that depends on their bill (about {be_p65 * 100:.0f}% for a $65 monthly bill under these assumptions).
2. **Pilot before rolling out.** Run the offer on a random sample with a control group, because the model predicts who
   is likely to leave, not who would respond to an offer, and the {A["accept"] * 100:.0f}% acceptance rate is an assumption.
3. **Look first at the strongest drivers** ({", ".join(top5[:3])}) when designing the offer and the customer journey.

## Business Assumptions (placeholders, not real company data)
| Assumption | Value |
|---|---|
| Cost to contact one customer | ${A["contact_cost"]:.0f} |
| Offer | {A["discount"] * 100:.0f}% off the monthly bill for {A["months"]} months |
| Share of contacted customers who accept | {A["accept"] * 100:.0f}% |
| Customer value | Monthly charge as revenue (no margin data) |

Expected profit of contacting a customer = probability of churn x accepted offers saved at the discounted price
minus the discount given to loyal customers who also accept, minus the contact cost.

### Sensitivity: profit per 1,000 customers in dollars, contact list fixed
Acceptance rate (rows) against contact cost per customer (columns):

{md_table(sens_cost)}

Acceptance rate (rows) against discount (columns):

{md_table(sens_disc)}

{img("17_sensitivity.png", "Sensitivity heatmaps")}
## Models Compared
{md_table(comp_show.round(3))}

Selected: **{meta["chosen"]}**. Rule used: pick the best cross-validated PR-AUC, but prefer a simpler model if it is within one standard deviation.
Class weights were avoided because they distort the probabilities that the profit calculation depends on.

{img("12_model_comparison.png", "Model comparison", 520)}
## Explainability
Explanations use the exact linear SHAP formula (coefficient x difference from the average customer). Verified that the contributions plus the baseline reproduce the model's log-odds exactly.

Related features share credit (for example tenure, tenure_band and is_new; InternetService and has_internet; Contract and is_month_to_month), so read them as families, not as separate effects.

{img("19_feature_importance.png", "Feature importance", 480)}
{img("18_shap_beeswarm.png", "SHAP beeswarm", 480)}
## Demo App
A Streamlit app scores a customer, recommends contact or no contact, and shows the main reasons.

{img("app_high_risk.png", "App: high-risk customer", 420)}{img("app_low_risk.png", "App: low-risk customer", 420)}
Run it locally:
```
python -m streamlit run app/app.py
```

## Approach
1. Cleaned the data and tested five hypotheses (`notebooks/02`)
2. Engineered 13 features and split train/test with the test set locked away (`notebooks/03`)
3. Built a leak-proof preprocessing pipeline and a baseline (`notebooks/04`)
4. Compared and tuned models on cross-validated PR-AUC (`notebooks/05`)
5. Chose the contact policy on training predictions, then evaluated once on the test set (`notebooks/06`)
6. Explained the model and built the app (`notebooks/07`, `app/`)

Decisions and their reasons are in `reports/decisions_log.md`.

## Limitations
- The campaign costs, discount and acceptance rate are assumptions, so the sensitivity tables matter more than any single profit figure.
- Monthly charges are treated as revenue because there is no margin data.
- The model finds customers likely to leave, not customers who would respond to an offer (uplift modelling would be the next step).
- The test set has only {n_churn} churners, so the ranges are wide.
- It is a snapshot of one public dataset: tenure and total charges stop growing once a customer leaves.
- Explanations describe what the model learned, not what causes churn.

## How to Run
1. `pip install -r requirements.txt`
2. Download the Telco Customer Churn data from Kaggle and save it as `data/raw/telco_churn.csv`
3. Run notebooks `01` to `07` in order
4. `python -m streamlit run app/app.py`

## Tech Stack
Python, pandas, scikit-learn, XGBoost, SHAP, Streamlit, Jupyter, Git
"""
(ROOT / "README.md").write_text(readme, encoding="utf-8")

drafts = f"""# Career drafts (private, not for GitHub)

## Numbers to memorise
- Test set: {n_test:,} customers, {n_churn} churners
- ROC-AUC {auc:.3f} ({auc_lo:.3f} to {auc_hi:.3f}), PR-AUC {pr:.3f}, Brier {brier:.3f}
- Top 20% by risk reaches {g20["share_of_churners_%"]:.0f}% of churners (lift {g20["lift"]:.1f}x)
- Profit policy: {money(polA["profit_per_customer"])} per customer vs {money(everyone["profit_per_customer"])} for everyone, contacts {polA["contacted_%"]:.0f}%
- Break-even acceptance rate: {be_acc_txt}
- Top drivers: {", ".join(top5)}

## Resume bullets (3 bullets)
- Built a customer churn prediction pipeline in Python (scikit-learn, XGBoost) on {7043:,} telecom customers, comparing logistic regression, random forest and XGBoost with stratified cross-validation; the selected {meta["chosen"].lower()} reached a held-out ROC-AUC of {auc:.2f} and PR-AUC of {pr:.2f}.
- Turned predictions into a business decision: a profit-based contact policy that earns {money(polA["profit_per_customer"])} per customer on held-out data (vs {money(everyone["profit_per_customer"])} for contacting everyone), with sensitivity analysis showing the campaign breaks even at a {be_acc_txt} offer acceptance rate.
- Explained the model with SHAP-style contributions (top drivers: {", ".join(top5[:3])}) and shipped a Streamlit app that scores customers and recommends whether to contact them.

## Resume bullets (2 short bullets)
- Built and tuned churn models on {7043:,} telecom customers (held-out ROC-AUC {auc:.2f}); top 20% of customers by risk contain {g20["share_of_churners_%"]:.0f}% of churners.
- Designed a profit-based targeting policy with sensitivity analysis and a Streamlit demo app.

## Project header
Telecom Churn Prediction with Business ROI | Python, scikit-learn, XGBoost, SHAP, Streamlit | github.com/riteshgirhe/telco-churn-prediction

## LinkedIn post
The top 20% of telecom customers by churn risk contain {g20["share_of_churners_%"]:.0f}% of everyone who leaves.

But calling all of them is not the answer. I built a churn model, then asked who is actually worth contacting.

A retention offer also costs money on customers who would have stayed. Once I counted that, only customers above a break-even risk were worth calling. On held-out data, that policy earned {money(polA["profit_per_customer"])} per customer against {money(everyone["profit_per_customer"])} for calling everyone (assumed costs, so I tested how sensitive it is: the campaign breaks even if at least {be_acc_txt} of contacted customers accept).

What drives churn in this data: {", ".join(top5[:3])}.

Built with Python, scikit-learn and Streamlit, with the code, the analysis, and a demo app on GitHub: [link]

What would you add next? Uplift modelling is my next step.

#DataScience #MachineLearning #Python #Analytics

## Interview one-liner
"I built a churn model, then went one step further and worked out who is actually worth contacting. Once you count the discount that goes to customers who would have stayed, only customers above a break-even risk are worth calling, and that policy earned {money(polA["profit_per_customer"])} per customer on held-out data."
"""
(ROOT / "career_drafts.md").write_text(drafts, encoding="utf-8")
print("Wrote README.md and career_drafts.md")