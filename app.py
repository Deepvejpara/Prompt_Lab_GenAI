"""
app.py — GenAI PR 1: Prompt Lab (Streamlit App with Feedback Loop)
Tabs:
  1. Playground (technique, parameter sliders, latency/tokens)
  2. Tweet Classifier (label + prompt expander + thumbs up/down feedback)
  3. Feedback Dashboard (ratings saved to feedback.csv, positive rate by technique, CSV download)
  4. About (architecture, MODEL_ID, course mapping, safety & AI-use declaration)

Run with: streamlit run app.py
"""

import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from llm_utils import (
    DEFAULT_MODEL_ID,
    build_tweet_prompt,
    call_gemini,
    parse_sentiment_label,
)

st.set_page_config(
    page_title="Prompt Lab — GenAI PR 1",
    page_icon="🧪",
    layout="wide",
)

FEEDBACK_FILE = Path("feedback.csv")
FEEDBACK_COLUMNS = [
    "timestamp",
    "source_tab",
    "reviewer",
    "technique",
    "prompt_version",
    "input_text",
    "model_output",
    "predicted_label",
    "rating",
    "comment",
    "latency_s",
    "total_tokens",
]

SAMPLE_TWEETS = [
    "@VirginAmerica seriously would pay $30 a flight for seats that didn't have this playing. it's really the only bad thing about flying VA",
    "@united Thanks for losing my suitcase on a direct flight. Best airline ever!",
    "@SouthwestAir What time does check-in open for flight 1245 tomorrow morning?",
    "@JetBlue Huge shoutout to the crew on flight 518 — smoothest landing and super kind service!",
    "@AmericanAir Sitting on the runway for 90 minutes with no AC and zero announcements.",
    "@USAirways Flight 742 to Charlotte is now boarding at Gate C14.",
]

TECHNIQUES = ["Zero-shot", "One-shot", "Few-shot (6)", "Role + JSON", "Chain-of-Thought"]


def load_feedback() -> pd.DataFrame:
    if FEEDBACK_FILE.exists():
        try:
            df = pd.read_csv(FEEDBACK_FILE)
            for col in FEEDBACK_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            return df[FEEDBACK_COLUMNS]
        except Exception:
            pass
    return pd.DataFrame(columns=FEEDBACK_COLUMNS)


def save_feedback_row(row: dict) -> None:
    df = load_feedback()
    new_df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    new_df.to_csv(FEEDBACK_FILE, index=False)


# Session state defaults
if "last_playground_res" not in st.session_state:
    st.session_state.last_playground_res = None
if "last_clf_res" not in st.session_state:
    st.session_state.last_clf_res = None

st.title("🧪 Prompt Lab — Gemini Prompt Engineering & Feedback Loop")
st.caption(f"Active Model: `{DEFAULT_MODEL_ID}` · Checked: Dec 11, 2026 · Red & White Skill Education (GenAI PR 1)")

tab_play, tab_clf, tab_dash, tab_about = st.tabs(
    ["🎮 Playground", "✈️ Tweet Classifier", "📊 Feedback Dashboard", "ℹ️ About"]
)

# =============================================================================
# TAB 1: PLAYGROUND
# =============================================================================
with tab_play:
    st.subheader("Prompt Engineering & Parameter Playground")
    col_left, col_right = st.columns([2, 1])

    with col_right:
        st.markdown("**Generation Parameters**")
        pg_technique = st.selectbox("Prompting Style", ["Custom"] + TECHNIQUES, key="pg_tech")
        temperature = st.slider("Temperature", 0.0, 2.0, 0.3, 0.1, key="pg_temp")
        top_p = st.slider("Top-P", 0.05, 1.0, 0.95, 0.05, key="pg_top_p")
        use_top_k = st.checkbox("Set Top-K (may be rejected by some models)", value=False, key="pg_use_topk")
        top_k = st.slider("Top-K", 1, 100, 40, 1, disabled=not use_top_k, key="pg_top_k")
        max_tokens = st.slider("Max Output Tokens", 16, 1024, 256, 16, key="pg_max_tok")
        stop_seq_str = st.text_input("Stop Sequence (optional)", value="", key="pg_stop")
        use_seed = st.checkbox("Use Fixed Seed (42)", value=False, key="pg_use_seed")

    with col_left:
        pg_input = st.text_area(
            "Input Prompt / Text",
            value="Explain the difference between zero-shot and few-shot prompting in 3 bullet points.",
            height=160,
            key="pg_input",
        )
        run_pg = st.button("Run Prompt", type="primary", key="pg_run")

        if run_pg:
            if not pg_input.strip():
                st.warning("Please enter a prompt before running.")
            else:
                if pg_technique == "Custom":
                    sys_inst, final_prompt, mime = None, pg_input.strip(), None
                else:
                    built = build_tweet_prompt(pg_input.strip(), technique=pg_technique)
                    sys_inst, final_prompt, mime = (
                        built["system_instruction"],
                        built["prompt"],
                        built["response_mime_type"],
                    )

                stop_list = [stop_seq_str] if stop_seq_str.strip() else None
                with st.spinner("Generating response..."):
                    res = call_gemini(
                        prompt=final_prompt,
                        system_instruction=sys_inst,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k if use_top_k else None,
                        max_output_tokens=max_tokens,
                        stop_sequences=stop_list,
                        seed=42 if use_seed else None,
                        response_mime_type=mime,
                    )
                st.session_state.last_playground_res = {
                    "res": res,
                    "technique": pg_technique,
                    "input": pg_input.strip(),
                    "final_prompt": final_prompt,
                }

        if st.session_state.last_playground_res:
            data = st.session_state.last_playground_res
            res = data["res"]
            if res["ok"]:
                st.markdown("### Model Output")
                st.success(res["text"])
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Latency", f"{res['latency_s']} s")
                m2.metric("Input Tokens", res["input_tokens"])
                m3.metric("Output Tokens", res["output_tokens"])
                m4.metric("Total Tokens", res["total_tokens"])

                with st.expander("View Rendered Prompt"):
                    st.code(data["final_prompt"], language="text")

                st.markdown("**Rate this response (logs to Feedback Dashboard):**")
                fcol1, fcol2, fcol3 = st.columns([1.2, 2, 1.5])
                pg_reviewer = fcol1.text_input("Your Name", value="Student", key="pg_rev")
                pg_comment = fcol2.text_input("Optional Comment", value="", key="pg_comm")
                with fcol3:
                    b1, b2 = st.columns(2)
                    if b1.button("👍 Good", key="pg_up"):
                        save_feedback_row({
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "source_tab": "Playground",
                            "reviewer": pg_reviewer.strip() or "Anonymous",
                            "technique": data["technique"],
                            "prompt_version": "v1",
                            "input_text": data["input"][:200],
                            "model_output": res["text"][:300],
                            "predicted_label": "",
                            "rating": "positive",
                            "comment": pg_comment.strip(),
                            "latency_s": res["latency_s"],
                            "total_tokens": res["total_tokens"],
                        })
                        st.toast("Saved 👍 feedback to feedback.csv!")
                    if b2.button("👎 Needs Work", key="pg_down"):
                        save_feedback_row({
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "source_tab": "Playground",
                            "reviewer": pg_reviewer.strip() or "Anonymous",
                            "technique": data["technique"],
                            "prompt_version": "v1",
                            "input_text": data["input"][:200],
                            "model_output": res["text"][:300],
                            "predicted_label": "",
                            "rating": "negative",
                            "comment": pg_comment.strip(),
                            "latency_s": res["latency_s"],
                            "total_tokens": res["total_tokens"],
                        })
                        st.toast("Saved 👎 feedback to feedback.csv!")
            else:
                st.error(f"API Error (valid Task 5/7 finding): {res['error']}")

# =============================================================================
# TAB 2: TWEET CLASSIFIER
# =============================================================================
with tab_clf:
    st.subheader("Airline Tweet Sentiment Classifier")
    c1, c2 = st.columns([2, 1])

    with c2:
        clf_technique = st.selectbox("Prompting Technique", TECHNIQUES, index=0, key="clf_tech")
        use_v2 = st.checkbox(
            "Use Revised Prompt (v2 — post-feedback sarcasm/neutral rules)",
            value=False,
            help="Applies the improved Zero-shot v2 prompt created after error analysis & feedback loop.",
            key="clf_v2",
        )
        preset = st.selectbox("Or pick a sample tweet:", ["(Type your own)"] + SAMPLE_TWEETS, key="clf_preset")

    with c1:
        default_tweet = "" if preset == "(Type your own)" else preset
        tweet_text = st.text_area(
            "Airline Tweet",
            value=default_tweet or SAMPLE_TWEETS[1],
            height=120,
            key="clf_tweet",
        )
        classify_btn = st.button("Classify Tweet", type="primary", key="clf_run")

        if classify_btn:
            if not tweet_text.strip():
                st.warning("Please enter a tweet to classify.")
            else:
                built = build_tweet_prompt(tweet_text.strip(), technique=clf_technique, revised_v2=use_v2)
                with st.spinner("Classifying with Gemini..."):
                    res = call_gemini(
                        prompt=built["prompt"],
                        system_instruction=built["system_instruction"],
                        temperature=0.0,
                        max_output_tokens=200,
                        response_mime_type=built["response_mime_type"],
                    )
                label = parse_sentiment_label(res["text"], technique=clf_technique) if res["ok"] else "error"
                st.session_state.last_clf_res = {
                    "res": res,
                    "label": label,
                    "tweet": tweet_text.strip(),
                    "technique": clf_technique,
                    "version": "v2" if (use_v2 and clf_technique == "Zero-shot") else "v1",
                    "prompt": built["prompt"],
                    "system_instruction": built["system_instruction"],
                }

        if st.session_state.last_clf_res:
            cdata = st.session_state.last_clf_res
            res = cdata["res"]
            if res["ok"]:
                badge_color = {"positive": "green", "neutral": "blue", "negative": "red"}.get(cdata["label"], "orange")
                st.markdown(f"### Predicted Sentiment: :{badge_color}[**{cdata['label'].upper()}**]")
                st.caption(f"Technique: {cdata['technique']} ({cdata['version']}) · Latency: {res['latency_s']}s · Tokens: {res['total_tokens']}")

                with st.expander("Raw Model Output"):
                    st.write(res["text"])

                with st.expander("Inspect Exact Prompt Sent to Gemini"):
                    if cdata["system_instruction"]:
                        st.markdown("**System Instruction:**")
                        st.code(cdata["system_instruction"], language="text")
                    st.markdown("**User Prompt:**")
                    st.code(cdata["prompt"], language="text")

                st.divider()
                st.markdown("**Submit Feedback (saved to `feedback.csv`):**")
                fc1, fc2, fc3 = st.columns([1.2, 2, 1.5])
                clf_reviewer = fc1.text_input("Reviewer Name", value="Student", key="clf_rev")
                clf_comment = fc2.text_input("Comment (e.g., missed sarcasm)", value="", key="clf_comm")
                with fc3:
                    cb1, cb2 = st.columns(2)
                    if cb1.button("👍 Accurate", key="clf_up"):
                        save_feedback_row({
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "source_tab": "Tweet Classifier",
                            "reviewer": clf_reviewer.strip() or "Anonymous",
                            "technique": cdata["technique"],
                            "prompt_version": cdata["version"],
                            "input_text": cdata["tweet"][:200],
                            "model_output": res["text"][:300],
                            "predicted_label": cdata["label"],
                            "rating": "positive",
                            "comment": clf_comment.strip(),
                            "latency_s": res["latency_s"],
                            "total_tokens": res["total_tokens"],
                        })
                        st.success("Logged 👍 rating! Check the Feedback Dashboard tab.")
                    if cb2.button("👎 Wrong", key="clf_down"):
                        save_feedback_row({
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "source_tab": "Tweet Classifier",
                            "reviewer": clf_reviewer.strip() or "Anonymous",
                            "technique": cdata["technique"],
                            "prompt_version": cdata["version"],
                            "input_text": cdata["tweet"][:200],
                            "model_output": res["text"][:300],
                            "predicted_label": cdata["label"],
                            "rating": "negative",
                            "comment": clf_comment.strip(),
                            "latency_s": res["latency_s"],
                            "total_tokens": res["total_tokens"],
                        })
                        st.warning("Logged 👎 rating! Check the Feedback Dashboard tab.")
            else:
                st.error(f"API Error: {res['error']}")

# =============================================================================
# TAB 3: FEEDBACK DASHBOARD
# =============================================================================
with tab_dash:
    st.subheader("Human-in-the-Loop Feedback Dashboard")
    df_fb = load_feedback()

    if df_fb.empty:
        st.info("No feedback logged yet. Rate a response in the Playground or Tweet Classifier tab to populate `feedback.csv`.")
    else:
        total_ratings = len(df_fb)
        pos_count = (df_fb["rating"] == "positive").sum()
        pos_rate = (pos_count / total_ratings) * 100
        unique_reviewers = df_fb["reviewer"].nunique()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Ratings", total_ratings)
        k2.metric("Positive Rate", f"{pos_rate:.1f}%")
        k3.metric("Unique Reviewers", unique_reviewers)
        k4.metric("Techniques Rated", df_fb["technique"].nunique())

        st.markdown("### Positive Rate by Prompting Technique")
        summary = (
            df_fb.groupby(["technique", "prompt_version"], as_index=False)
            .agg(
                ratings=("rating", "count"),
                positive=("rating", lambda s: (s == "positive").sum()),
                avg_latency_s=("latency_s", "mean"),
                avg_tokens=("total_tokens", "mean"),
            )
        )
        summary["positive_rate_%"] = (summary["positive"] / summary["ratings"] * 100).round(1)
        summary["avg_latency_s"] = summary["avg_latency_s"].round(3)
        summary["avg_tokens"] = summary["avg_tokens"].round(1)
        st.dataframe(summary, use_container_width=True)

        chart_df = summary.set_index("technique")["positive_rate_%"]
        st.bar_chart(chart_df)

        st.markdown("### Recent Feedback Entries")
        st.dataframe(df_fb.iloc[::-1], use_container_width=True)

        csv_bytes = df_fb.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download feedback.csv",
            data=csv_bytes,
            file_name="feedback.csv",
            mime="text/csv",
        )

# =============================================================================
# TAB 4: ABOUT
# =============================================================================
with tab_about:
    st.subheader("About Prompt Lab (GenAI PR 1)")
    st.markdown(
        f"""
        **Project:** Red & White Skill Education — Generative AI Foundations (PR 1: Prompt Lab)  
        **Model ID:** `{DEFAULT_MODEL_ID}` (verified active on December 11, 2026)  
        **Stack:** Python 3.9+, `venv`, `python-dotenv`, `streamlit`, `google-genai` SDK

        #### How the Feedback Loop Works
        1. **Generate:** User runs a tweet or prompt through one of 5 prompting techniques.
        2. **Collect:** User (or classmate) rates the output 👍 / 👎 with an optional comment; stored in `feedback.csv`.
        3. **Analyze:** The Feedback Dashboard aggregates positive rates by technique and prompt version.
        4. **Iterate:** The lowest-performing prompt is revised (e.g., adding sarcasm & neutral-question rules in Zero-shot `v2`) and re-evaluated to measure before/after improvement.

        #### Privacy & API Key Safety
        - The Gemini API key is loaded exclusively from `.env` via `python-dotenv` and excluded via `.gitignore`.
        - No personal or sensitive data is sent to the free-tier Gemini API (free-tier prompts may be used by Google to improve products).

        #### AI-Use Declaration
        - Code structure, boilerplate, and documentation templates were drafted with AI assistance; all experiments, evaluations, error analyses, parameter sweeps, classmate feedback runs, and explanations were executed, verified, and written in the student's own words.
        """
    )
