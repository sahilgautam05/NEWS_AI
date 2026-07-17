# 🌌 IntelliNews AI: Next-Gen News Summarizer & Sentiment Agent

> **An Intelligent NLP & LLM-Powered News Analysis Engine**  
> Built with Streamlit, LangChain Expression Language (LCEL), and Google Gemini 3.5 Models.

🌐 **Live Demo**: [newsai-aixbeggz6jnydos27ozjzp.streamlit.app](https://newsai-aixbeggz6jnydos27ozjzp.streamlit.app/)

---

## ⚡ Core Features

- **🌐 Semantic Web Scraping**: Extracts clean news title and body text from any online URL automatically using `BeautifulSoup4` with fallback handlers.
- **⚙️ Manual NLP Preprocessing Pipeline**: Performs text cleaning, lowercasing, punctuation stripping, and filters out high-frequency English stopwords to calculate raw metrics and visualize term frequencies.
- **🤖 Structured LangChain Core**: Leverages Pydantic schemas in a single-call LangChain structure to perform multi-task extraction (TL;DR, executive summaries, named entities, and keyword relevance).
- **📊 Multi-Dimensional Sentiment Charting**: Detects overall sentiment (Positive, Negative, Neutral) with confidence ratios rendered as interactive Plotly donut charts and writer bias justifications.
- **💬 Semantic Q&A Chatbot**: Context-locked conversation engine that answers questions strictly using the article context, preventing hallucinations.
- **🎨 Glassmorphism Dark UI**: A responsive dashboard styling system built with custom fonts, cards, and animated loading states.

---

## 🛸 Technology Stack

| Layer | Component | Description |
| :--- | :--- | :--- |
| **Front-End & UI** | `Streamlit` | Interactive web dashboard framework with custom CSS styling |
| **Orchestration** | `LangChain` & `langchain-core` | Managing prompt templates and expression chains (LCEL) |
| **Cognitive Models** | `Google Gemini 3.5 Flash` / `Pro` | Generative reasoning and JSON-structured output formatting |
| **Scraping & Parser** | `BeautifulSoup4` & `requests` | HTML extraction and tag filtering |
| **NLP Utilities** | `python-native` | Stopword removal, normalization, and frequency counter |
| **Visualizations** | `Plotly` & `Pandas` | Dynamic gauges, donuts, and word frequency charts |

---

## 🛰️ Architecture & Data Flow

```mermaid
graph TD
    User([User Input]) -->|Paste URL / Raw Text| StreamlitUI[Streamlit Glassmorphic Dashboard]
    StreamlitUI -->|If URL| Scraper[BeautifulSoup Article Scraper]
    Scraper -->|Article Text| Preprocessor[NLP Preprocessing Pipeline]
    StreamlitUI -->|If Raw Text| Preprocessor
    
    subgraph NLP Preprocessing & Normalisation
        Preprocessor -->|Lower & Punctuation Strip| Normalizer[Normalized Text]
        Normalizer -->|Stopword Removal| Stopwords[Clean Tokens]
        Stopwords -->|Frequency Counter| FrequencyChart[Plotly Frequency Bar Chart]
    end
    
    Stopwords -->|Article Context| Core[LangChain Expression Chain]
    
    subgraph LangChain & Gemini Cognitive Core
        Core -->|Pydantic Parsing| Summarizer[Abstractive Summarizer]
        Core -->|Sentiment Analysis| Sentiment[Sentiment & Confidence Donut]
        Core -->|Entity Extraction| NER[Named Entities & Keywords Badge]
        Core -->|Prompt Constraints| QA[Semantic Q&A Chat Window]
    end
    
    Summarizer -->|Visual Panel| StreamlitUI
    Sentiment -->|Visual Panel| StreamlitUI
    NER -->|Visual Panel| StreamlitUI
    QA -->|Visual Panel| StreamlitUI
```

---

## 🚀 Setup & Launch Protocol

### 1. Clone & Position
```bash
git clone https://github.com/sahilgautam05/NEWS_AI.git
cd NEWS_AI
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Inject API Credentials
Create a `.env` file in the root of the project directory:
```env
# Google AI Studio Gemini API Key
GOOGLE_API_KEY=AIzaSy...your_gemini_api_key
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

---

## 🛡️ Gitignore Safeguards

The project contains a `.gitignore` configured to prevent private credentials from being pushed to the cloud:
- Excludes `.env` files.
- Excludes `.streamlit/secrets.toml` files.
- Excludes `__pycache__/` and Python artifacts.
- Excludes local virtual environments (`venv/`, `.venv/`).

---

> Designed with 🌟 using LangChain and Google Gemini.
