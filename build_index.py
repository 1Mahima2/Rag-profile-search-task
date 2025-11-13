# build_index.py
import os
import sqlite3
import pathlib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss

# Paths
ROOT = pathlib.Path(__file__).parent
VECTOR_DIR = ROOT / "vector_store"
VECTOR_DIR.mkdir(exist_ok=True)
FAISS_PATH = VECTOR_DIR / "faiss.index"
SQL_PATH = VECTOR_DIR / "profiles_metadata.sqlite"

# Load SentenceTransformer model (local CPU)
model = SentenceTransformer("all-MiniLM-L6-v2")

def fetch_profiles(csv_path=ROOT / "profiles.csv"):
    """
    Loads profiles from a CSV file. 
    Creates sample data if no CSV found.
    """
    if not csv_path.exists():
        sample_data = [
            {"name": "Mahima Rao", "role": "AI Engineer", "skills": "Python; ML; NLP; RAG", "experience": 2, "location": "pune"},
            {"name": "Urvashi Bandal", "role": "Data Analyst", "skills": "SQL; Power BI; ML", "experience": 1, "location": "mumbai"},
            {"name": "Aarav Mehta", "role": "Full Stack Developer", "skills": "React; Node.js; Express; MongoDB", "experience": 3, "location": "delhi"},
            {"name": "Diya Sharma", "role": "Backend Developer", "skills": "Python; Django; REST API", "experience": 4, "location": "pune"},
            {"name": "Rohan Verma", "role": "Data Scientist", "skills": "Python; TensorFlow; Deep Learning", "experience": 5, "location": "bangalore"},
            {"name": "Sneha Kapoor", "role": "Frontend Developer", "skills": "HTML; CSS; JavaScript; React", "experience": 2, "location": "chennai"},
            {"name": "Arjun Nair", "role": "Machine Learning Engineer", "skills": "Python; PyTorch; MLflow", "experience": 3, "location": "kochi"},
            {"name": "Isha Patel", "role": "Business Analyst", "skills": "Excel; Tableau; SQL", "experience": 2, "location": "mumbai"},
            {"name": "Kabir Singh", "role": "AI Researcher", "skills": "NLP; Transformers; LangChain", "experience": 4, "location": "pune"},
            {"name": "Meera Joshi", "role": "Software Engineer", "skills": "Java; Spring Boot; Microservices", "experience": 3, "location": "hyderabad"},
        ]
        df = pd.DataFrame(sample_data)
        df.to_csv(csv_path, index=False)
        print(f"Created sample dataset → {csv_path}")
    else:
        df = pd.read_csv(csv_path)

    # Normalize column data
    df["location"] = df["location"].astype(str).str.lower().str.strip()
    df["experience"] = pd.to_numeric(df["experience"], errors="coerce").fillna(0).astype(int)
    return df

def build_index(df):
    """
    Build FAISS vector index + SQLite metadata database.
    """
    print(f"🔹 Embedding {len(df)} profiles using MiniLM model...")

    # Combine text fields into one semantic string
    texts = df.apply(
        lambda r: f"{r['name']} | {r['role']} | {r['skills']} | {r['experience']} years | {r['location']}",
        axis=1
    ).tolist()

    # Generate embeddings
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_PATH))
    print(f"✅ Saved FAISS index → {FAISS_PATH}")

    # Save metadata in SQLite
    conn = sqlite3.connect(SQL_PATH)
    df.reset_index().rename(columns={"index": "rowid"}).to_sql("profiles", conn, if_exists="replace", index=False)
    conn.close()
    print(f"✅ Saved metadata → {SQL_PATH}")

def main():
    df = fetch_profiles()
    build_index(df)
    print("🎯 Index build complete!")

if __name__ == "__main__":
    main()
