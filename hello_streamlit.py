"""
hello_streamlit.py — Task 1: Hello Streamlit app with widgets, session_state, and Gemini API call.
Run with: streamlit run hello_streamlit.py
"""

import streamlit as st
from llm_utils import call_gemini, DEFAULT_MODEL_ID

st.set_page_config(page_title="Task 1 — Hello Gemini", page_icon="✨")
st.title("Task 1: Hello Gemini + Streamlit")
st.caption(f"Model: `{DEFAULT_MODEL_ID}` (key loaded safely via python-dotenv)")

if "history" not in st.session_state:
    st.session_state.history = []

prompt = st.text_area("Enter a prompt:", value="Explain overfitting in machine learning in 2 simple sentences.")
temp = st.slider("Temperature", 0.0, 2.0, 0.3, 0.1)

col1, col2 = st.columns([1, 1])
with col1:
    run_btn = st.button("Ask Gemini", type="primary")
with col2:
    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

if run_btn:
    with st.spinner("Calling Gemini..."):
        res = call_gemini(prompt=prompt, temperature=temp, max_output_tokens=200)
    if res["ok"]:
        st.session_state.history.append({
            "prompt": prompt,
            "response": res["text"],
            "tokens": res["total_tokens"],
            "latency_s": res["latency_s"],
        })
    else:
        st.error(f"API Error: {res['error']}")

st.divider()
st.subheader(f"Session History ({len(st.session_state.history)} runs)")
for idx, item in enumerate(reversed(st.session_state.history), 1):
    with st.expander(f"Run #{len(st.session_state.history) - idx + 1} — {item['tokens']} tokens | {item['latency_s']}s", expanded=(idx == 1)):
        st.markdown(f"**Prompt:** {item['prompt']}")
        st.markdown(f"**Response:** {item['response']}")
