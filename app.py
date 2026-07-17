import streamlit as st
import os
import re
import string
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# LangChain and Pydantic Imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List

# ---------------------------------------------------------
# 1. SETUP & INITIALIZATION
# ---------------------------------------------------------
# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="IntelliNews AI - Summarizer & Sentiment Analyzer",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
    <style>
        /* Import Outfit & Plus Jakarta Sans from Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
        
        /* Apply fonts */
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        .main-title {
            background: linear-gradient(135deg, #FF6B6B 0%, #4D96FF 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.8rem;
            font-weight: 800;
            margin-bottom: 5px;
            text-align: center;
        }
        
        .subtitle {
            font-size: 1.1rem;
            color: #8A9Aad;
            text-align: center;
            margin-bottom: 30px;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        
        /* Glassmorphism card styling */
        .glass-card {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 25px;
            margin-bottom: 20px;
        }
        
        .glass-card-header {
            font-size: 1.3rem;
            font-weight: 700;
            margin-bottom: 15px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.15);
            padding-bottom: 8px;
            color: #4D96FF;
        }
        
        /* Custom badges */
        .entity-badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 15px;
            font-size: 0.85rem;
            font-weight: 500;
            margin: 4px;
            color: white;
        }
        
        .person { background-color: #3B82F6; }
        .organization { background-color: #10B981; }
        .location { background-color: #F59E0B; }
        .event { background-color: #8B5CF6; }
        .other-entity { background-color: #6B7280; }
        
        .keyword-badge {
            display: inline-block;
            padding: 4px 12px;
            background-color: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 8px;
            font-size: 0.9rem;
            margin: 5px;
            color: #E2E8F0;
        }
        
        /* Accent elements */
        .highlight-text {
            color: #FF6B6B;
            font-weight: 600;
        }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------

def fetch_article_from_url(url: str) -> dict:
    """Scrapes the news article title and text from a given URL."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    try:
        response = requests.get(url, headers=headers, timeout=12)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Extract title
        title = ""
        title_el = soup.find('h1')
        if title_el:
            title = title_el.get_text().strip()
        else:
            title_el = soup.find('title')
            if title_el:
                title = title_el.get_text().replace(" - BBC News", "").replace(" - Reuters", "").strip()
        
        # Remove noisy elements
        for element in soup(["script", "style", "nav", "footer", "header", "aside", "form", "iframe", "noscript"]):
            element.decompose()
            
        # Extract paragraph elements
        paragraphs = soup.find_all('p')
        text_lines = [p.get_text().strip() for p in paragraphs if len(p.get_text().strip()) > 30]
        
        # Join lines
        text = "\n\n".join(text_lines)
        
        # If no paragraphs, attempt body extraction
        if not text or len(text) < 150:
            text = soup.get_text()
            # Clean spaces/newlines
            text = re.sub(r'\n+', '\n\n', text)
            text = re.sub(r' +', ' ', text)
            
        return {
            "title": title or "Scraped News Article",
            "text": text.strip(),
            "success": True,
            "error": None
        }
    except Exception as e:
        return {
            "title": "",
            "text": "",
            "success": False,
            "error": str(e)
        }

def preprocess_text(text: str) -> dict:
    """Performs manual NLP preprocessing, text cleaning, stopword removal, and counts stats."""
    # Text cleaning: strip extra spaces
    cleaned = text.strip()
    char_count = len(cleaned)
    words = cleaned.split()
    word_count = len(words)
    
    # Sentence splitting
    sentences = re.split(r'[.!?]+', cleaned)
    sentences = [s.strip() for s in sentences if s.strip()]
    sentence_count = len(sentences) if len(sentences) > 0 else 1
    
    # Token estimation (Standard LLM token metric: 1.33 tokens per word approx)
    est_tokens = int(word_count * 1.33)
    
    # Advanced NLP Preprocessing: Lowercasing, punctuation stripping, stopword removal
    stopwords = {
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
        'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
        'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
        'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
        'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
        'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
        'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
        'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
        'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
        "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
        'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
        'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
        'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't", "also", "said", "new", "mr", "mrs",
        "would", "could", "one", "two", "three", "first", "second", "last", "year", "years"
    }
    
    # Strip punctuation and lowercase
    translator = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
    normalized_text = cleaned.translate(translator).lower()
    
    normalized_words = []
    for word in normalized_text.split():
        # Keep alphanumeric tokens of length > 2
        if word.isalnum() and len(word) > 2:
            if word not in stopwords:
                normalized_words.append(word)
                
    # Calculate word frequency
    freq_dict = {}
    for word in normalized_words:
        freq_dict[word] = freq_dict.get(word, 0) + 1
        
    # Get top 10 words
    top_words = sorted(freq_dict.items(), key=lambda item: item[1], reverse=True)[:10]
    
    # Create sample of normalized preprocessed text
    preprocessed_sample = " ".join(normalized_words[:300])
    if len(normalized_words) > 300:
        preprocessed_sample += "..."
        
    return {
        "raw_char_count": char_count,
        "raw_word_count": word_count,
        "sentence_count": sentence_count,
        "estimated_tokens": est_tokens,
        "top_words": top_words,
        "cleaned_tokens_count": len(normalized_words),
        "preprocessed_sample": preprocessed_sample
    }

# ---------------------------------------------------------
# 3. PYDANTIC SCHEMAS FOR STRUCTURED LLM ANALYSIS
# ---------------------------------------------------------

class SentimentAnalysisSchema(BaseModel):
    label: str = Field(description="Overall sentiment: 'Positive', 'Negative', or 'Neutral'")
    score_positive: float = Field(description="Sentiment confidence score for positive from 0 to 100")
    score_negative: float = Field(description="Sentiment confidence score for negative from 0 to 100")
    score_neutral: float = Field(description="Sentiment confidence score for neutral from 0 to 100")
    explanation: str = Field(description="2-3 sentences explaining the core tone, emotional undertones, or bias of the writer.")

class EntitySchema(BaseModel):
    name: str = Field(description="The exact name of the entity, e.g. 'United Nations', 'Joe Biden'")
    type: str = Field(description="The type category: 'Person', 'Organization', 'Location', 'Event', or 'Other'")

class KeywordSchema(BaseModel):
    word: str = Field(description="The extracted keyword or short key phrase")
    relevance: str = Field(description="1-sentence explanation of its contextual significance in the article")

class ArticleAnalysisSchema(BaseModel):
    tldr: str = Field(description="A single, concise, summary sentence summarizing the entire story.")
    key_takeaways: List[str] = Field(description="List of 3 to 5 key bullet points summarizing the article's findings.")
    sentiment: SentimentAnalysisSchema = Field(description="Detailed sentiment analysis breakdown.")
    entities: List[EntitySchema] = Field(description="List of top 6-8 key entities found in the article.")
    keywords: List[KeywordSchema] = Field(description="List of top 6-8 keywords or key phrases.")

# ---------------------------------------------------------
# 4. LANGCHAIN CORE PROCESSING FUNCTIONS
# ---------------------------------------------------------

def run_article_analysis(api_key: str, text: str, model_name: str, temperature: float) -> ArticleAnalysisSchema:
    """Leverages LangChain Expression Language (LCEL) and Gemini's structured output capability."""
    os.environ["GOOGLE_API_KEY"] = api_key
    
    # Initialize the Gemini Chat model
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=api_key
    )
    
    # Build structured parser
    parser = JsonOutputParser(pydantic_object=ArticleAnalysisSchema)
    
    # Define prompt template
    prompt = PromptTemplate(
        template="""You are an advanced news parsing system. Analyze the following news article text and return your analysis structured exactly in the requested JSON format.
        
Format Instructions:
{format_instructions}

Article Text to Analyze:
{article_text}
""",
        input_variables=["article_text"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    
    # Construct Langchain LCEL Chain
    chain = prompt | llm | parser
    
    # Invoke
    result = chain.invoke({"article_text": text})
    return result

def run_article_qa(api_key: str, title: str, text: str, question: str, model_name: str, temperature: float) -> str:
    """Answers a question about the news article using LangChain prompt engineering."""
    os.environ["GOOGLE_API_KEY"] = api_key
    
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=api_key
    )
    
    qa_prompt = PromptTemplate(
        template="""You are a dedicated News Q&A assistant. Your job is to answer user queries regarding the article provided below.

Article Title: {article_title}
Article Body Content:
{article_text}

---
User's Question: {question}

Instructions:
1. Answer the question using ONLY the facts and content provided in the article.
2. If the article does not contain enough information to answer the question, respond with:
   "I am sorry, but the article does not provide enough information to answer this question." Do not fabricate information.
3. Keep the response factual, concise, and professional.

Answer:""",
        input_variables=["article_title", "article_text", "question"]
    )
    
    chain = qa_prompt | llm
    response = chain.invoke({
        "article_title": title,
        "article_text": text,
        "question": question
    })
    
    return response.content

# ---------------------------------------------------------
# 5. STREAMLIT INTERACTIVE UI
# ---------------------------------------------------------

# Title and Logo
st.markdown('<div class="main-title">IntelliNews AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Next-Gen News Summarizer, Sentiment Analyzer & Semantic Q&A Agent</div>', unsafe_allow_html=True)

# API Setup Expandable Guide in Sidebar
st.sidebar.markdown("## 🔑 Credentials & Configuration")

# Try loading API Key from environment or streamlit secrets safely
api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
if not api_key:
    try:
        if hasattr(st, "secrets"):
            if "GOOGLE_API_KEY" in st.secrets:
                api_key = st.secrets["GOOGLE_API_KEY"]
            elif "GEMINI_API_KEY" in st.secrets:
                api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

# Display status of API key
if api_key:
    st.sidebar.success("🔑 API Key loaded from environment!")
else:
    st.sidebar.error("❌ API Key missing! Please set GOOGLE_API_KEY in your env or .env file.")

# Step-by-Step Guide
with st.sidebar.expander("ℹ️ How to get your Gemini API Key?"):
    st.markdown("""
    **Step-by-Step API Key Setup Guide:**
    
    1. **Go to Google AI Studio**:
       Visit [Google AI Studio](https://aistudio.google.com/).
    
    2. **Sign In**:
       Sign in using your standard Google/Gmail account.
       
    3. **Create API Key**:
       - Click on the prominent **"Get API Key"** or **"Create API Key"** button.
       - Copy the key string (starts with `AIzaSy...`).
       
    4. **Add to Project (2 Options)**:
       - **Option A (Recommended)**: Create a file named `.env` in this project directory and add:
         ```env
         GOOGLE_API_KEY=your_copied_api_key_here
         ```
       - **Option B (Cloud Deployment)**: Create `.streamlit/secrets.toml` in your project and add:
         ```toml
         GOOGLE_API_KEY = "your_copied_api_key_here"
         ```
    """)

# Model and Hyperparameters Configuration
st.sidebar.markdown("## 🛠️ Model Parameters")
model_choice = st.sidebar.selectbox(
    "Select Model Engine:",
    ["gemini-3.5-flash", "gemini-3.5-pro"],
    index=0,
    help="gemini-3.5-flash is the standard free-tier model (highly recommended). gemini-3.5-pro is for complex documents."
)

temp_slider = st.sidebar.slider(
    "Creativity Temperature:",
    min_value=0.0,
    max_value=1.0,
    value=0.1,
    step=0.05,
    help="Lower values make output more focused and deterministic. Higher values make it more creative."
)

st.sidebar.info("Designed using Streamlit, LangChain, & Google Gemini 🌟")

# ---------------------------------------------------------
# 6. MAIN PANEL - INPUT & PROCESSING
# ---------------------------------------------------------

# Tab selection for input type
input_method = st.radio("Choose Article Source Input Method:", ["🌐 Fetch News via URL Link", "✍️ Copy-Paste Article Text"], horizontal=True)

input_title = ""
input_text = ""
ready_to_analyze = False

if input_method == "🌐 Fetch News via URL Link":
    url_input = st.text_input("Paste News Article URL Link:", placeholder="https://example-news.com/article-slug")
    
    col1, col2 = st.columns([1, 4])
    with col1:
        fetch_btn = st.button("🔍 Fetch & Extract")
    
    # Store scraped data in session state to survive re-runs
    if fetch_btn:
        if not url_input.strip():
            st.error("Please enter a valid URL.")
        else:
            with st.spinner("Accessing website and extracting article body..."):
                scraped_res = fetch_article_from_url(url_input)
                if scraped_res["success"]:
                    st.session_state["scraped_title"] = scraped_res["title"]
                    st.session_state["scraped_text"] = scraped_res["text"]
                    st.success(f"Successfully scraped article: **{scraped_res['title']}**")
                else:
                    st.error(f"Failed to scrape: {scraped_res['error']}. Try Copy-Pasting the article text instead.")
                    
    # Display and bind scraped data
    if "scraped_title" in st.session_state and "scraped_text" in st.session_state:
        input_title = st.session_state["scraped_title"]
        input_text = st.session_state["scraped_text"]
        
        st.markdown(f"### Scraped Title: {input_title}")
        with st.expander("📄 View Scraped Article Content Preview", expanded=False):
            st.text_area("Content Preview", input_text, height=200, disabled=True)
        ready_to_analyze = len(input_text.strip()) > 50

else:
    # Manual Input
    input_title = st.text_input("Article Title (Optional):", placeholder="Enter the headline...")
    input_text = st.text_area("Paste Article Body Text:", placeholder="Paste full article text here...", height=250)
    
    if not input_title.strip() and input_text.strip():
        # Auto-title first 50 chars
        input_title = input_text.split(".")[0][:70] + "..."
        
    ready_to_analyze = len(input_text.strip()) > 50

# Action Button
st.markdown("---")
col_action_left, col_action_right = st.columns([3, 1])

with col_action_left:
    analyze_btn = st.button("🚀 Analyze Article & Generate Insights", type="primary", use_container_width=True)

# Initialize Session state for analysis results
if "analysis_results" not in st.session_state:
    st.session_state["analysis_results"] = None
    st.session_state["article_stored"] = None
    st.session_state["title_stored"] = None
    st.session_state["preproc_stats"] = None
    st.session_state["qa_history"] = []

if analyze_btn:
    if not api_key:
        st.error("🔑 API Key Missing! Please provide your Google Gemini API key in the sidebar configuration.")
    elif not ready_to_analyze:
        st.warning("⚠️ Article Content is too short. Please provide a longer news article (at least 50 characters).")
    else:
        # 1. NLP Preprocessing
        with st.spinner("⚙️ Executing NLP Preprocessing (Tokenization, normalisation, stopword cleaning)..."):
            preproc_results = preprocess_text(input_text)
            st.session_state["preproc_stats"] = preproc_results
        
        # 2. LLM Analysis Chain
        with st.spinner("🤖 Running LangChain & Gemini Analysis (Summarizing, Sentiment analysis, Entity extraction)..."):
            try:
                analysis = run_article_analysis(
                    api_key=api_key,
                    text=input_text,
                    model_name=model_choice,
                    temperature=temp_slider
                )
                st.session_state["analysis_results"] = analysis
                st.session_state["article_stored"] = input_text
                st.session_state["title_stored"] = input_title
                st.session_state["qa_history"] = [] # Reset Q&A
                st.success("✅ Analysis Complete!")
            except Exception as e:
                err_msg = str(e)
                st.error(f"❌ Error during Gemini processing: {err_msg}")
                if "404" in err_msg or "not found" in err_msg.lower():
                    st.warning("💡 **Troubleshooting Tip**: The selected model (e.g. `gemini-3.5-pro`) might not be enabled, supported, or within quota on your Google AI Studio account/region. Please change the **Select Model Engine** in the sidebar to **`gemini-3.5-flash`** (which is free and widely available) and try again!")
                else:
                    st.info("Check your API key. Gemini API requires a valid key, and ensure your internet connection is stable.")

# ---------------------------------------------------------
# 7. DISPLAYING INSIGHTS
# ---------------------------------------------------------
if st.session_state["analysis_results"] is not None:
    results = st.session_state["analysis_results"]
    preproc = st.session_state["preproc_stats"]
    
    # Layout tabs
    tab_summary, tab_sentiment, tab_entities, tab_nlp, tab_qa = st.tabs([
        "📝 Summary & Highlights",
        "📊 Sentiment Analysis",
        "🏷️ Entities & Keywords",
        "⚙️ NLP Preprocessing",
        "💬 Interactive Semantic Q&A"
    ])
    
    # ---------------- TAB 1: SUMMARY & HIGHLIGHTS ----------------
    with tab_summary:
        st.markdown(f"## {st.session_state['title_stored']}")
        
        st.markdown("### ⚡ TL;DR Quick Snapshot")
        st.markdown(f"<div class='glass-card' style='border-left: 5px solid #FF6B6B;'><i>\"{results['tldr']}\"</i></div>", unsafe_allow_html=True)
        
        st.markdown("### 📋 Executive Takeaways")
        for takeaway in results['key_takeaways']:
            st.markdown(f"• {takeaway}")
            
        # Stats summary metrics
        st.markdown("### 📏 Article Statistics")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Word Count", f"{preproc['raw_word_count']} words")
        c2.metric("Sentences", f"{preproc['sentence_count']}")
        c3.metric("Cleaned Tokens (NLP)", f"{preproc['cleaned_tokens_count']}")
        c4.metric("Est. LLM Tokens", f"{preproc['estimated_tokens']}")

    # ---------------- TAB 2: SENTIMENT ANALYSIS ----------------
    with tab_sentiment:
        st.markdown("## 📊 Sentiment Analysis & Writer Bias")
        
        col_sent_left, col_sent_right = st.columns([1, 1])
        
        with col_sent_left:
            sent_label = results['sentiment']['label']
            if sent_label == "Positive":
                label_color = "#10B981" # Green
            elif sent_label == "Negative":
                label_color = "#EF4444" # Red
            else:
                label_color = "#F59E0B" # Amber
                
            st.markdown(f"### Detected Sentiment: <span style='color:{label_color}; font-size:1.8rem; font-weight:800;'>{sent_label}</span>", unsafe_allow_html=True)
            
            # Scores metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("😊 Positive", f"{results['sentiment']['score_positive']}%")
            m2.metric("😐 Neutral", f"{results['sentiment']['score_neutral']}%")
            m3.metric("😢 Negative", f"{results['sentiment']['score_negative']}%")
            
            st.markdown("### 📝 Sentiment Explanation")
            st.write(results['sentiment']['explanation'])
            
        with col_sent_right:
            # Generate donut chart
            pos = results['sentiment']['score_positive']
            neu = results['sentiment']['score_neutral']
            neg = results['sentiment']['score_negative']
            
            labels = ['Positive', 'Neutral', 'Negative']
            values = [pos, neu, neg]
            colors = ['#10B981', '#F59E0B', '#EF4444']
            
            fig = go.Figure(data=[go.Pie(
                labels=labels,
                values=values,
                hole=.4,
                marker=dict(colors=colors, line=dict(color='#0E1117', width=2)),
                textinfo='percent',
                hoverinfo='label+percent',
                textfont=dict(size=14)
            )])
            
            fig.update_layout(
                title=dict(text="Sentiment Confidence Distribution", x=0.5, font=dict(size=16)),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#FFFFFF'),
                legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
            )
            
            st.plotly_chart(fig, use_container_width=True)

    # ---------------- TAB 3: ENTITIES & KEYWORDS ----------------
    with tab_entities:
        st.markdown("## 🏷️ Extracted Entities & Keywords")
        
        col_ent_left, col_ent_right = st.columns([1, 1])
        
        with col_ent_left:
            st.markdown("### 🧩 Named Entities Extracted")
            st.write("Named Entity Recognition classifies key subjects mentioned in the text:")
            
            # Group entities by type
            ent_grouped = {}
            for ent in results['entities']:
                ent_type = ent['type'].capitalize()
                if ent_type not in ent_grouped:
                    ent_grouped[ent_type] = []
                ent_grouped[ent_type].append(ent['name'])
                
            for etype, enames in ent_grouped.items():
                st.markdown(f"**{etype}:**")
                # Class color selection
                badge_class = "other-entity"
                if etype.lower() == 'person': badge_class = "person"
                elif etype.lower() == 'organization': badge_class = "organization"
                elif etype.lower() == 'location': badge_class = "location"
                elif etype.lower() == 'event': badge_class = "event"
                
                badges_html = " ".join([f"<span class='entity-badge {badge_class}'>{name}</span>" for name in enames])
                st.markdown(badges_html, unsafe_allow_html=True)
                st.write("")
                
        with col_ent_right:
            st.markdown("### 🔑 Contextual Keywords")
            st.write("Important themes and concepts, with relevance notes:")
            
            for kw in results['keywords']:
                st.markdown(f"<span class='keyword-badge'>🔑 <b>{kw['word']}</b></span>", unsafe_allow_html=True)
                st.markdown(f"<p style='margin-left: 10px; font-size: 0.9rem; color:#A0AEC0;'>{kw['relevance']}</p>", unsafe_allow_html=True)

    # ---------------- TAB 4: NLP PREPROCESSING ----------------
    with tab_nlp:
        st.markdown("## ⚙️ NLP Text Preprocessing Pipeline")
        st.write("This tab shows the output of the traditional NLP preprocessing pipeline, which includes lowering the text, removing punctuation, filtering noisy elements, and discarding high-frequency English stopwords.")
        
        col_nlp_left, col_nlp_right = st.columns([1, 1])
        
        with col_nlp_left:
            st.markdown("### 📊 Top Word Frequencies (excluding Stopwords)")
            # Create a dataframe of top words
            top_words_df = pd.DataFrame(preproc['top_words'], columns=['Word', 'Count'])
            
            # Render styled horizontal bar chart
            fig_words = px.bar(
                top_words_df,
                x='Count',
                y='Word',
                orientation='h',
                title="Top 10 Most Frequent Normalized Words",
                color='Count',
                color_continuous_scale='Bluered_r'
            )
            fig_words.update_layout(
                yaxis={'categoryorder':'total ascending'},
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#FFFFFF')
            )
            st.plotly_chart(fig_words, use_container_width=True)
            
        with col_nlp_right:
            st.markdown("### 🧼 Cleaned Normalized Text Sample")
            st.write("Below is a sample of the tokenized, lowercased text after removing all punctuation and English stopwords. This clean vocabulary is useful for tf-idf, word frequencies, or input modeling:")
            st.markdown(f"<div style='background-color:#1E293B; color:#94A3B8; padding:15px; border-radius:8px; border:1px solid #334155; height:320px; overflow-y:scroll;'>{preproc['preprocessed_sample']}</div>", unsafe_allow_html=True)

    # ---------------- TAB 5: SEMANTIC Q&A CHAT ----------------
    with tab_qa:
        st.markdown("## 💬 Ask the Article Anything")
        st.write("Ask semantic questions about the article content. The QA assistant uses prompt engineering and the article as context to answer accurately.")
        
        # Display chat logs
        for chat in st.session_state["qa_history"]:
            with st.chat_message(chat["role"]):
                st.write(chat["content"])
                
        # Chat input
        user_query = st.chat_input("Ask a question about the article...")
        
        if user_query:
            # Display user message
            st.session_state["qa_history"].append({"role": "user", "content": user_query})
            # Re-render chat logs immediately
            st.rerun()

# This block executes if rerun was triggered by user_query
if st.session_state["analysis_results"] is not None and len(st.session_state["qa_history"]) > 0:
    # Run the model response for the latest user query if it has no assistant response yet
    last_chat = st.session_state["qa_history"][-1]
    if last_chat["role"] == "user":
        with st.spinner("Finding answer from article text..."):
            try:
                answer = run_article_qa(
                    api_key=api_key,
                    title=st.session_state["title_stored"],
                    text=st.session_state["article_stored"],
                    question=last_chat["content"],
                    model_name=model_choice,
                    temperature=temp_slider
                )
                st.session_state["qa_history"].append({"role": "assistant", "content": answer})
                st.rerun()
            except Exception as e:
                err_msg = str(e)
                st.error(f"Error answering question: {err_msg}")
                if "404" in err_msg or "not found" in err_msg.lower():
                    st.warning("💡 **Troubleshooting Tip**: The selected model (e.g. `gemini-3.5-pro`) might not be enabled or supported on your Google AI Studio account. Please select **`gemini-3.5-flash`** in the sidebar.")
