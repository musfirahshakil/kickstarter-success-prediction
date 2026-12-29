import gradio as gr
import joblib
import numpy as np
import pandas as pd
import os
import urllib.request

FILES = {
    "model.pkl": "https://github.com/musfirahshakil/kickstarter-success-prediction/releases/download/v1.0/model.pkl",
    "Kickstarter_Merged_cleaned.csv": "https://github.com/musfirahshakil/kickstarter-success-prediction/releases/download/v1.0/Kickstarter_Merged_cleaned.csv",
}

opener = urllib.request.build_opener()
opener.addheaders = [("User-Agent", "Mozilla/5.0")]
urllib.request.install_opener(opener)

for filename, url in FILES.items():
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)


a = joblib.load("model.pkl")

past = pd.read_csv("Kickstarter_Merged_cleaned.csv")
past["goal_usd"] = past["goal"] * past["static_usd_rate"]

try:
    import shap
    explainer = shap.TreeExplainer(a["model"])
except Exception as err:          # app still works if SHAP is missing
    print("SHAP not available:", err)
    explainer = None


def features(name, blurb, category, country, goal, date, duration, prep, prelaunch, video):
    launch = pd.to_datetime(date, errors="coerce")
    if (not name.strip() or not category or not goal or goal <= 0
            or prep is None or prep < 0 or pd.isna(launch)):
        raise gr.Error("Please fill in the title, category, goal, launch date and preparation days.")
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


css = """
.gradio-container {max-width: 960px !important; margin: auto !important;}
#header {border-bottom: 2px solid #047857; padding: 8px 0 14px;}
#header h1 {margin: 0; font-size: 28px;}
.card {background: #fff !important; border: 1px solid #e5e7eb !important;
       border-radius: 10px !important; padding: 18px 20px !important;}
.result {border: 1px solid #e5e7eb; border-radius: 8px; padding: 20px; background: #fff;}
.btn {background: #047857 !important; color: #fff !important; border: none !important;
      border-radius: 6px !important; max-width: 260px; margin: 8px auto !important;}
.btn:hover {background: #065f46 !important;}
footer {display: none !important;}
"""

with gr.Blocks(title="Kickstarter Campaign Advisor") as demo:
    gr.HTML('<div id="header"><h1>Kickstarter Campaign Advisor</h1>'
            '<p>Check a campaign before launch and see what drives the score.</p></div>')
    with gr.Column(elem_classes="card"):
        name = gr.Textbox(label="Project title")
        blurb = gr.Textbox(label="Short description", lines=2)
        with gr.Row():
            category = gr.Dropdown(sorted(a["categories"]), value=None, label="Category")
            country = gr.Dropdown(a["countries"], value="US", label="Country")
        with gr.Row():
            goal = gr.Number(label="Funding goal (USD)", value=5000)
            date = gr.Textbox(label="Launch date (YYYY-MM-DD)", value="2026-01-15")
            prep = gr.Number(label="Preparation days", value=14)
        duration = gr.Slider(1, 60, value=30, step=1, label="Campaign duration (days)")
        with gr.Row():
            prelaunch = gr.Checkbox(label="Has a pre-launch page")
            video = gr.Checkbox(label="Has a video")
    button = gr.Button("Analyse campaign", elem_classes="btn")

    with gr.Tab("Prediction"):
        result = gr.HTML()
        why = gr.Markdown()
    with gr.Tab("What if"):
        gr.Markdown("These are model estimates, not proof that a change will cause success.")
        table = gr.Dataframe(interactive=False)
    with gr.Tab("Similar projects"):
        matches = gr.Dataframe(interactive=False)
    with gr.Tab("Campaign tips"):
        tip_button = gr.Button("Get tips", elem_classes="btn")
        tip_text = gr.Markdown()

    inputs = [name, blurb, category, country, goal, date, duration, prep, prelaunch, video]
    button.click(analyse, inputs, [result, why, table, matches])
    tip_button.click(tips, [blurb, goal, prelaunch, video], tip_text)

light = """<script>
const u = new URL(window.location.href);
if (u.searchParams.get("__theme") !== "light") {
  u.searchParams.set("__theme", "light");
  window.location.replace(u);
}
</script>"""

demo.launch(
    theme=gr.themes.Base(primary_hue="emerald", neutral_hue="gray"),
    css=css,
    head=light,
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
)
