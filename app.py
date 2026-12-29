import os
import urllib.request

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Kickstarter Campaign Advisor", layout="centered")

RELEASE = "https://github.com/musfirahshakil/kickstarter-success-prediction/releases/download/v1.0/"


@st.cache_resource(show_spinner="Loading model, please wait...")
def load_everything():
    for filename in ["model.pkl", "Kickstarter_Merged_cleaned.csv"]:
        if not os.path.exists(filename):
            urllib.request.urlretrieve(RELEASE + filename, filename + ".part")
            os.replace(filename + ".part", filename)
    a = joblib.load("model.pkl")
    past = pd.read_csv("Kickstarter_Merged_cleaned.csv")
    past["goal_usd"] = past["goal"] * past["static_usd_rate"]
    try:
        import shap
        explainer = shap.TreeExplainer(a["model"])
    except Exception as err:          # app still works if SHAP is missing
        print("SHAP not available:", err)
        explainer = None
    return a, past, explainer


a, past, explainer = load_everything()


def features(name, blurb, category, country, goal, date, duration, prep, prelaunch, video):
    launch = pd.to_datetime(date, errors="coerce")
    if (not name.strip() or not category or not goal or goal <= 0
            or prep is None or prep < 0 or pd.isna(launch)):
        raise ValueError("Please fill in the title, category, goal, launch date and preparation days.")
    parent, sub = a["categories"][category]
    X = pd.DataFrame([{
        "goal_usd": goal, "duration_days": duration, "prep_days": prep,
        "goal_per_day": goal / duration, "launch_year": launch.year,
        "launch_month": launch.month, "launch_weekday": launch.dayofweek,
        "name_words": len(name.split()),
        "blurb_words": len(blurb.split()) if blurb.strip() else np.nan,
    }])
    X[a["num_cols"]] = a["imputer"].transform(X[a["num_cols"]])
    for col, (low, high) in a["limits"].items():
        X[col] = np.log1p(X[col].clip(low, high))
    X["category_freq"] = a["category_freq"].get(sub, 0)
    X[a["scale_cols"]] = a["scaler"].transform(X[a["scale_cols"]])
    X["prelaunch_activated"] = int(prelaunch)
    X["has_video"] = int(video)
    X = X.reindex(columns=a["columns"], fill_value=0)
    for col in [f"country_{country}", f"parent_category_{parent}"]:
        if col in X:
            X[col] = 1
    return X[a["selected"]]


def score(*v):
    return a["model"].predict_proba(features(*v))[0][1]


LABELS = {"goal_usd": "Funding goal", "goal_per_day": "Goal per day", "duration_days": "Duration",
          "prep_days": "Preparation days", "launch_year": "Launch year", "name_words": "Title length",
          "category_freq": "Sub-category", "prelaunch_activated": "Pre-launch page", "has_video": "Video"}


def explain(X):
    if explainer is None:
        return "Explanation is unavailable because SHAP is not installed."
    values = explainer.shap_values(X)
    values = values[1][0] if isinstance(values, list) else values[0, :, 1]
    effect = {}
    for col, v in zip(X.columns, values):
        label = LABELS.get(col, "Country" if col.startswith("country_") else "Main category")
        effect[label] = effect.get(label, 0) + v
    ordered = sorted(effect.items(), key=lambda t: t[1])
    up = [f"- {k} (+{v * 100:.1f} points)" for k, v in ordered[::-1][:3] if v > 0]
    down = [f"- {k} ({v * 100:.1f} points)" for k, v in ordered[:3] if v < 0]
    return "\n".join(["### Pushing the score up", *up, "", "### Pulling the score down", *down])


def what_if(v):
    name, blurb, category, country, goal, date, duration, prep, prelaunch, video = v
    base = score(*v)
    changes = {"Half the goal": {4: goal / 2}, "Double the goal": {4: goal * 2},
               "15 days": {6: 15}, "30 days": {6: 30}, "45 days": {6: 45}, "60 days": {6: 60},
               "Video: " + ("remove" if video else "add"): {9: not video},
               "Pre-launch page: " + ("remove" if prelaunch else "add"): {8: not prelaunch}}
    rows = []
    for label, change in changes.items():
        new = list(v)
        for i, value in change.items():
            new[i] = value
        p = score(*new)
        rows.append([label, f"{p:.0%}", f"{(p - base) * 100:+.1f}"])
    return pd.DataFrame(rows, columns=["Change", "Score", "Difference (points)"])


def similar(category, goal):
    parent, sub = a["categories"][category]
    same = past[(past["parent_category"] == parent) & (past["category_name"] == sub)]
    near = same.iloc[(np.log(same["goal_usd"]) - np.log(goal)).abs().argsort()[:5]]
    return pd.DataFrame({"Project": near["name"], "Goal (USD)": near["goal_usd"].round(),
                         "Result": near["state"]})


def analyse(*v):
    X = features(*v)
    p = a["model"].predict_proba(X)[0][1]
    color = "#047857" if p >= 0.5 else "#b45309"
    verdict = "Likely to succeed" if p >= 0.5 else "Likely to fall short"
    card = (f'<div class="result"><div style="color:{color};font-size:20px;font-weight:600">{verdict}</div>'
            f'<div style="font-size:40px;font-weight:700">{p:.0%}</div>model score for success</div>')
    return card, explain(X), what_if(v), similar(v[2], v[4])


def tips(blurb, goal, prelaunch, video):
    out = []
    if len(blurb.split()) < 10:
        out.append("- Your description is short. Say what you are making and who it is for.")
    if not video:
        out.append("- Consider adding a short video that shows the project.")
    if not prelaunch:
        out.append("- Consider a pre-launch page to collect interest early.")
    if goal and goal > 10000:
        out.append("- Your goal is high. Check whether a smaller first target would work.")
    return "\n".join(out) or "- The basics are covered. Proofread your title and description."


st.markdown("""<style>
.block-container {max-width: 960px;}
#header {border-bottom: 2px solid #047857; padding: 8px 0 14px; margin-bottom: 16px;}
#header h1 {margin: 0; font-size: 28px; padding: 0;}
.result {border: 1px solid #e5e7eb; border-radius: 8px; padding: 20px; background: #fff;}
.stButton {text-align: center;}
.stButton button {background: #047857; color: #fff; border: none; border-radius: 6px; width: 260px;}
.stButton button:hover, .stButton button:focus:not(:active) {background: #065f46; color: #fff;}
footer {display: none;}
</style>""", unsafe_allow_html=True)

st.markdown('<div id="header"><h1>Kickstarter Campaign Advisor</h1>'
            'Check a campaign before launch and see what drives the score.</div>', unsafe_allow_html=True)

with st.container(border=True):
    name = st.text_input("Project title")
    blurb = st.text_area("Short description", height=80)
    c1, c2 = st.columns(2)
    category = c1.selectbox("Category", sorted(a["categories"]), index=None)
    countries = list(a["countries"])
    country = c2.selectbox("Country", countries, index=countries.index("US") if "US" in countries else 0)
    c1, c2, c3 = st.columns(3)
    goal = c1.number_input("Funding goal (USD)", min_value=0.0, value=5000.0, step=500.0)
    date = c2.text_input("Launch date (YYYY-MM-DD)", value="2026-01-15")
    prep = c3.number_input("Preparation days", min_value=0, value=14)
    duration = st.slider("Campaign duration (days)", 1, 60, 30)
    c1, c2 = st.columns(2)
    prelaunch = c1.checkbox("Has a pre-launch page")
    video = c2.checkbox("Has a video")

values = (name, blurb, category, country, goal, date, duration, prep, prelaunch, video)

if st.button("Analyse campaign"):
    st.session_state.pop("output", None)
    try:
        st.session_state["output"] = analyse(*values)
    except ValueError as err:
        st.error(str(err))

output = st.session_state.get("output")
tab1, tab2, tab3, tab4 = st.tabs(["Prediction", "What if", "Similar projects", "Campaign tips"])
with tab1:
    if output:
        st.markdown(output[0], unsafe_allow_html=True)
        st.markdown(output[1])
with tab2:
    st.write("These are model estimates, not proof that a change will cause success.")
    if output:
        st.dataframe(output[2], hide_index=True)
with tab3:
    if output:
        st.dataframe(output[3], hide_index=True)
with tab4:
    if st.button("Get tips"):
        st.markdown(tips(blurb, goal, prelaunch, video))
