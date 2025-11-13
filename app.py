
# app.py
import os
import sqlite3
import json
import requests
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
import faiss
from sentence_transformers import SentenceTransformer

# --- PAGE CONFIG ---
st.set_page_config(page_title="RAG Profile Search Dashboard", layout="wide")
st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #f5f5f5 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- ENVIRONMENT VARIABLES ---
load_dotenv()
HF_TOKEN = os.getenv("HF_API_TOKEN")
HF_GEN_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"  # free LLM model

VECTOR_DIR = "vector_store"
FAISS_PATH = os.path.join(VECTOR_DIR, "faiss.index")
SQL_PATH = os.path.join(VECTOR_DIR, "profiles_metadata.sqlite")

HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}
HF_GEN_URL = f"https://router.huggingface.co/hf-inference/models/{HF_GEN_MODEL}"


# --- CACHE MODEL FOR SPEED ---
@st.cache_resource
def load_model():
    with st.spinner("⏳ Loading lightweight embedding model..."):
        return SentenceTransformer("paraphrase-MiniLM-L3-v2")  # smaller, faster


# --- LOAD FAISS & METADATA ---
@st.cache_resource
def load_index_and_meta():
    if not os.path.exists(FAISS_PATH) or not os.path.exists(SQL_PATH):
        st.error("❌ FAISS index or metadata not found. Please run build_index.py first.")
        st.stop()
    index = faiss.read_index(FAISS_PATH)
    conn = sqlite3.connect(SQL_PATH)
    df = pd.read_sql_query("SELECT * FROM profiles", conn)
    conn.close()
    return index, df


# --- EMBED QUERY ---
def embed_query(model, text):
    emb = model.encode([text])
    return np.array(emb, dtype=np.float32)


# --- GENERATE LLM SUMMARY ---
def generate_summary(context, query):
    prompt = (
        f"Context profiles:\n{context}\n\nUser query: {query}\n\n"
        "Summarize which profiles best match the user's query and why (under 150 words)."
    )
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": 200, "temperature": 0.3}}
    r = requests.post(HF_GEN_URL, headers=HEADERS, json=payload, timeout=60)
    if r.status_code != 200:
        return f"Error: {r.text}"
    data = r.json()
    if isinstance(data, list) and "generated_text" in data[0]:
        return data[0]["generated_text"]
    elif isinstance(data, dict) and "generated_text" in data:
        return data["generated_text"]
    return str(data)


# --- SIDEBAR FILTERS ---
with st.sidebar:
    st.header("🎯 Filters")
    location_filter = st.selectbox("📍 Location", ["All", "Pune", "Mumbai", "Delhi", "Hyderabad"])
    exp_min, exp_max = st.slider("💼 Experience (years)", 0, 10, (0, 5))
    if st.button("🔄 Reset Filters"):
        st.experimental_rerun()

# --- MAIN UI ---
st.title("🔍 RAG Profile Search Dashboard")
query = st.text_input("Search for profiles (e.g. 'Python developer in Pune with 2 years exp')")
top_k = st.slider("Top K Results", 1, 10, 3)

# --- Load Model + FAISS in Background ---
with st.spinner("🚀 Initializing system... please wait..."):
    model = load_model()
    index, df = load_index_and_meta()

# --- Apply Filters ---
filtered_df = df.copy()
if location_filter != "All":
    filtered_df = filtered_df[filtered_df["location"].str.contains(location_filter, case=False, na=False)]
filtered_df = filtered_df[
    (filtered_df["experience"] >= exp_min) & (filtered_df["experience"] <= exp_max)
]

# --- Search Action ---
if st.button("Search") and query.strip():
    with st.spinner("🔎 Searching best matches..."):
        q_emb = embed_query(model, query)
        D, I = index.search(q_emb, top_k)
        results = df.iloc[I[0]]
        # Apply filters again on search results
        results = results[
            (results["experience"] >= exp_min) & (results["experience"] <= exp_max)
        ]
        if location_filter != "All":
            results = results[results["location"].str.contains(location_filter, case=False, na=False)]

        if len(results) == 0:
            st.warning("⚠️ No profiles found matching your filters and query.")
        else:
            st.subheader("📋 Top Matching Profiles")
            st.dataframe(results, use_container_width=True)

            # --- LLM Response ---
            context = "\n".join(
                results.apply(
                    lambda r: f"{r['name']} ({r['role']}) — Skills: {r['skills']}, Exp: {r['experience']} yrs, Location: {r['location']}",
                    axis=1,
                ).tolist()
            )
            with st.spinner("🧠 Generating AI summary..."):
                summary = generate_summary(context, query)
            st.subheader("💡 LLM Summary")
            st.write(summary)
