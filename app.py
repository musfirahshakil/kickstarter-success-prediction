import gradio as gr
import joblib
import numpy as np
import pandas as pd

a = joblib.load("model.pkl")


def predict(name, blurb, category, country, location, goal, launch_date,
            duration, prep_days, prelaunch, video):
    launch = pd.to_datetime(launch_date, errors="coerce")
    if (not name.strip() or not category or not goal or goal <= 0
            or prep_days is None or prep_days < 0 or pd.isna(launch)):
        raise gr.Error("Please fill in the title, category, goal, launch date and preparation days.")
    parent, sub = a["categories"][category]

    X = pd.DataFrame([{
        "goal_usd": goal, "duration_days": duration, "prep_days": prep_days,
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
    for col in [f"country_{country}", f"parent_category_{parent}", f"location_type_{location}"]:
        if col in X:
            X[col] = 1

    p = a["model"].predict_proba(X[a["selected"]])[0][1]
    verdict = "Likely to succeed" if p >= 0.5 else "Likely to fall short"
    color = "#047857" if p >= 0.5 else "#b45309"
    return f"""
    <div class="result">
      <div style="color:{color};font-size:20px;font-weight:600">{verdict}</div>
      <div style="font-size:40px;font-weight:700;color:#111827">{p:.0%}</div>
      <div style="color:#6b7280">model score for success</div>
      <div class="track"><div style="width:{p*100:.0f}%;background:{color};height:100%"></div></div>
    </div>"""


css = """
.gradio-container {max-width: 960px !important; margin: auto !important;}
#header {border-bottom: 2px solid #047857; padding: 8px 0 14px;}
#header h1 {margin: 0; font-size: 28px; color: #111827;}
#header p {margin: 4px 0 0; color: #6b7280;}
.result {border: 1px solid #e5e7eb; border-radius: 8px; padding: 20px; background: #fff;}
.track {height: 8px; background: #e5e7eb; border-radius: 4px; margin-top: 12px; overflow: hidden;}
footer {display: none !important;}

.card {
    background: #ffffff !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    padding: 18px 20px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.card h3 {margin: 0 0 4px; color: #047857;}
.card .block {border: none !important; box-shadow: none !important; background: transparent !important;}
.card textarea,
.card input:not([type="checkbox"]):not([type="range"]):not([role="listbox"]),
.card .wrap:has(input[role="listbox"]) {
    border: 1px solid #d1d5db !important;
    border-radius: 6px !important;
    background: #ffffff !important;
}
.card textarea:focus,
.card input:focus {border-color: #047857 !important;}

#predict-btn {
    background: #047857 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 6px !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    padding: 12px 32px !important;
    max-width: 260px;
    margin: 8px auto !important;
    transition: background 0.2s;
}
#predict-btn:hover {
    background: #065f46 !important;
}
"""

# keeps the page light even if the computer is in dark mode
light = """<script>
const u = new URL(window.location.href);
if (u.searchParams.get("__theme") !== "light") {
  u.searchParams.set("__theme", "light");
  window.location.replace(u);
}
</script>"""

with gr.Blocks(title="Kickstarter Success Predictor") as demo:
    gr.HTML('<div id="header"><h1>Kickstarter Success Predictor</h1>'
            '<p>Estimate a campaign using only information available at launch.</p></div>')

    with gr.Column(elem_classes="card"):
        gr.Markdown("### Project details")
        name = gr.Textbox(label="Project title", placeholder="e.g. A handmade board game")
        blurb = gr.Textbox(label="Short description", lines=2,
                           placeholder="Describe your project in one or two sentences")
        with gr.Row():
            category = gr.Dropdown(sorted(a["categories"]), value=None, label="Category")
            country = gr.Dropdown(a["countries"], value="US", label="Country")
            location = gr.Dropdown(a["locations"], value="Town", label="Location type")

    with gr.Column(elem_classes="card"):
        gr.Markdown("### Campaign plan")
        with gr.Row():
            goal = gr.Number(label="Funding goal (USD)", value=5000)
            date = gr.Textbox(label="Launch date (YYYY-MM-DD)", value="2026-01-15")
            prep = gr.Number(label="Preparation days", value=14)
        duration = gr.Slider(1, 60, value=30, step=1, label="Campaign duration (days)")
        with gr.Row():
            prelaunch = gr.Checkbox(label="Has a pre-launch page")
            video = gr.Checkbox(label="Has a video")

    button = gr.Button("Predict success", variant="primary", elem_id="predict-btn")
    result = gr.HTML()
    gr.Markdown("Student project. The score is an estimate, not a guarantee or financial advice.")

    button.click(predict, [name, blurb, category, country, location, goal, date,
                           duration, prep, prelaunch, video], result)

theme = gr.themes.Base(primary_hue="emerald", neutral_hue="gray",
                       font=[gr.themes.GoogleFont("Source Sans 3"), "sans-serif"])
demo.launch(theme=theme, css=css, head=light)