# 🧪 Prompt Lab — Gemini Prompt Engineering & Feedback Loop

An interactive Generative AI project for experimenting with prompt-engineering strategies, evaluating airline-tweet sentiment classification, tuning Gemini generation parameters, and improving prompts through human feedback.

Built with **Python**, **Streamlit**, and Google's **Gemini API** using the official `google-genai` SDK.

<p align="center">
  <img src="results/task3_multimodal_sample.png" alt="Sample airline delay chart used in the multimodal Gemini experiment" width="620">
</p>

## 🚀 Live Application

Explore the deployed application:

[**Open Airline Tweets Sentiment Analysis App**](https://promptlabgenai-cbldtt6wmfroeyt6f2gxgq.streamlit.app/)

## 🎥 Video Walkthrough

Watch the complete project walkthrough, including implementation and project demonstrations:

[**View Project Walkthrough (Google Drive)**](https://drive.google.com/drive/folders/1UVPEIpt7m6Qyr7DwuVy4xy8PeeBTH8z6?usp=drive_link)

## ✨ Project Overview

Prompt Lab combines practical GenAI experiments with a Streamlit application. It explores how prompt structure and generation settings affect model responses, then applies those lessons to a three-class airline tweet sentiment task.

The project includes:
- A **Prompt Playground** for trying prompts and comparing prompting styles.
- An **Airline Tweet Sentiment Classifier** for positive, neutral, and negative predictions.
- A **human-in-the-loop feedback workflow** that records ratings and comments.
- A **Feedback Dashboard** for reviewing ratings and comparing techniques.
- A Jupyter notebook documenting experiments, evaluations, and robustness checks.

## 🚀 Application Features

### 1. Prompt Playground

Send custom prompts to Gemini or try a built-in prompting technique:

- Zero-shot
- One-shot
- Few-shot (6 examples)
- Role + JSON
- Chain-of-Thought

Adjust generation settings, including:

- Temperature
- Top-P
- Top-K (optional; model support may vary)
- Maximum output tokens
- Stop sequences
- Fixed seed (optional; model support may vary)

Successful generations display response text, latency, input tokens, output tokens, and total tokens. The rendered prompt can also be inspected.

### 2. Airline Tweet Sentiment Classifier

Classifies airline-related tweets into:

- **Positive**
- **Neutral**
- **Negative**

Choose a prompting technique, test a sample tweet or enter your own, and inspect the raw model output and exact prompt sent to Gemini.

A revised Zero-shot v2 prompt adds explicit rules for sarcasm and neutral factual questions or updates.

### 3. Human-in-the-Loop Feedback

Rate generated responses or classifications using positive/negative feedback and optionally add a comment.

Feedback is saved locally to `feedback.csv`, together with details such as timestamp, prompting technique, prompt version, model output, latency, and token usage.

### 4. Feedback Dashboard

Review collected feedback through:

- Total ratings and positive-feedback rate
- Number of reviewers and techniques rated
- Positive rate grouped by prompting technique and prompt version
- Average latency and token usage
- Recent feedback entries
- CSV export

The feedback loop supports an iterative workflow:

**Generate → Review → Analyze → Revise → Evaluate Again**

## 🧪 Experiments in the Notebook

Open `GenAI_PR1.ipynb` for the full practical work and experiment outputs.

| Task | What it covers |
|---|---|
| **1. Environment & API setup** | Python virtual environment, environment variables, secure API-key loading, and a basic Streamlit + Gemini app. |
| **2. GenAI foundations** | AI/ML/DL/GenAI concepts and a framework for understanding generative AI tools. |
| **3. Gemini & multimodal experiments** | Gemini model research, image-understanding test, and a two-model comparison. |
| **4. Prompt engineering evaluation** | Five prompting techniques evaluated on 30 held-out airline tweets, with accuracy, macro-F1, error analysis, example-order sensitivity, and a revised prompt comparison. |
| **5. Generation parameters** | Temperature, Top-P, Top-K, seed, maximum output tokens, and stop-sequence experiments. |
| **6. AI tools & assistants** | AI assistant comparison, a custom airline customer-experience assistant blueprint, and practical mini-labs. |
| **7. Robustness testing** | Eight edge-case tests covering empty text, sarcasm, emojis, prompt injection attempts, and non-English/Hinglish text. |

### Evaluation Notes

The sentiment experiment uses a stratified sample of **30 held-out tweets** from the Kaggle Twitter US Airline Sentiment dataset, with 10 examples per sentiment class.

Few-shot examples are kept separate from the held-out evaluation examples to avoid data leakage.

Because the evaluation set contains only 30 tweets, one prediction changes the measured accuracy by approximately **3.33 percentage points**. Small differences between prompting techniques should therefore be interpreted cautiously.

## 🧰 Tech Stack

- **Language:** Python 3.9+
- **App framework:** Streamlit
- **LLM provider:** Google Gemini API
- **SDK:** `google-genai`
- **Configuration:** `python-dotenv`
- **Data handling:** pandas, NumPy
- **Evaluation:** scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Notebook environment:** Jupyter

See [`requirements.txt`](requirements.txt) for the complete dependency list.

## 📁 Repository Structure

```text
Prompt_Lab_GenAI/
├── app.py                         # Main four-tab Streamlit Prompt Lab
├── hello_streamlit.py             # Basic Streamlit + Gemini example
├── llm_utils.py                   # Gemini client, prompt builders and parsing helpers
├── GenAI_PR1.ipynb                # Practical tasks and experiment notebook
├── requirements.txt               # Python dependencies
├── .gitignore                     # Excludes local environment and secrets
├── data/
│   └── Tweets.csv                 # Airline sentiment dataset
└── results/
    ├── task3_model_comparison.csv
    ├── task3_multimodal_sample.png
    ├── task4_*.csv
    ├── task4_chart.png
    ├── task5_param_sweeps.csv
    └── task7_robustness_tests.csv
```

The Streamlit application creates `feedback.csv` locally when feedback is submitted. It is not required to be present before the first run.

## ⚙️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Deepvejpara/Prompt_Lab_GenAI.git
cd Prompt_Lab_GenAI
```

### 2. Create and Activate a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation because of the execution policy, use Command Prompt instead:

```cmd
venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Your Gemini API Key

Create a file named `.env` in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Optionally, choose a model ID:

```env
MODEL_ID=gemini-3.5-flash-lite
```

Get an API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Important:** Keep your real API key private. Do not commit `.env` or paste the key into notebooks, source files, screenshots, or public issues. The project uses `python-dotenv` to load the key from the environment.

### 5. Run the Prompt Lab

```bash
streamlit run app.py
```

To run the introductory app instead:

```bash
streamlit run hello_streamlit.py
```

Streamlit will print a local URL in the terminal; open it in your browser.

### 6. Explore the Notebook

Start Jupyter from the project directory:

```bash
jupyter notebook
```

Open `GenAI_PR1.ipynb` and run the cells in order. API-based experiments require a valid Gemini API key. The notebook's dataset experiments expect `data/Tweets.csv`.

## 🔐 Security & Data Notes

- API credentials are read from `.env`; never hard-code or publish your key.
- The repository's `.gitignore` excludes local secrets and the virtual environment.
- Feedback is stored in a local CSV file by the Streamlit app.
- Avoid submitting personal, confidential, or sensitive information to an external model API. Review Google's current API data-use terms before using the service with real user data.

## 📌 Current Scope & Limitations

- The application requires internet access and a working Gemini API key for model calls.
- Available model IDs and supported generation parameters can change; set `MODEL_ID` to a model currently available to your API account.
- Top-K and seed support can vary by model.
- Sentiment evaluation is based on a small 30-example held-out sample and is an educational experiment, not a production benchmark.
- Feedback is stored locally in `feedback.csv`; no shared database or multi-user backend is configured.

## 👨‍💻 Author

**Deep Vejpara**

- GitHub: [@Deepvejpara](https://github.com/Deepvejpara)
- Project: [Prompt_Lab_GenAI](https://github.com/Deepvejpara/Prompt_Lab_GenAI)

---

*Created as a practical Generative AI learning project covering Gemini API integration, prompt engineering, model evaluation, parameter experimentation, and human feedback.*
