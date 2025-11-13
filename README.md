## RAG Profile Search Dashboard
An AI-powered profile search app using Retrieval-Augmented Generation (RAG)

## Overview

The RAG Profile Search Dashboard is an intelligent system that allows users to search for candidate profiles using natural language queries (e.g. “Python developer in Pune with 2 years of experience”).

It uses Retrieval-Augmented Generation (RAG) — combining semantic retrieval with language generation — to provide contextually relevant results and summaries.

## The project is implemented using:

🧠 FAISS for similarity search

🤖 Hugging Face models for embeddings & LLM responses

💾 SQLite / CSV for data storage

🖥️ Streamlit for interactive UI

##  Features

✅ Natural language profile search
✅ Location and experience filters
✅ FAISS-based semantic similarity search
✅ AI-generated summary for top matches
✅ Data source from CSV or Supabase
✅ Lightweight & portable (runs on CPU)

## RAG Workflow
User Query → Query Embedding → FAISS Retrieval → Profile Context → LLM Summary → Output


Retrieval Phase: The query and profiles are embedded using a sentence transformer model.

Augmentation Phase: Top-matching profiles are retrieved from FAISS based on vector similarity.

Generation Phase: Retrieved profiles are passed to a Hugging Face summarization model to produce a natural-language summary.

## Tech Stack
Component	Technology
Frontend	Streamlit
Backend	Python
Database	SQLite / Supabase
Vector Search	FAISS
Embeddings	sentence-transformers/all-MiniLM-L6-v2 or thenlper/gte-small
Summarizer LLM	facebook/bart-large-cnn (Hugging Face API)
Data Handling	Pandas, NumPy
Environment	Python-dotenv

## Folder Structure
rag-profile-search/
│
├── app.py                → Streamlit UI for search and summarization
├── build_index.py        → Builds FAISS index and SQLite metadata
├── profiles.csv          → Dataset of profiles
├── vector_store/         → Stores FAISS index + SQLite DB
├── .env                  → API tokens and environment variables
├── requirements.txt      → Python dependencies
└── README.md             → Project documentation

## Dataset Example (profiles.csv)
name	role	skills	experience	location
Mahima Rao	AI Engineer	Python; ML; NLP; RAG	2	Pune
Urvashi Bandal	Data Analyst	SQL; Power BI; ML	1	Mumbai
Aarav Patel	Full Stack Developer	React; Node; MongoDB	3	Ahmedabad
Isha Sharma	Data Scientist	Python; TensorFlow; SQL	4	Delhi
Rohan Gupta	ML Engineer	PyTorch; NLP; Scikit-learn	3	Bangalore

## Setup Instructions
1️⃣ Clone Repository
git clone https://github.com/<your-username>/rag-profile-search.git
cd rag-profile-search

2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate   # (on Windows)

3️⃣ Install Requirements
pip install -r requirements.txt

4️⃣ Configure Environment Variables

Create a .env file in the root folder:

HF_API_TOKEN=hf_your_valid_token_here
SUPABASE_URL=
SUPABASE_KEY=

## Building the Index

Run the script to embed profiles and build the FAISS index:

python build_index.py


## This will:

Generate vector embeddings for all profiles

Save a FAISS index file (vector_store/faiss.index)

Store metadata in SQLite (vector_store/profiles_metadata.sqlite)

## Running the App

Once the index is built, start the Streamlit app:

streamlit run app.py


You’ll see an interactive dashboard with:

Search bar for natural language queries

Filters for location and experience

Profile results with relevance

AI-generated LLM summary

## Troubleshooting
Issue	Possible Fix
Invalid username/password (Hugging Face)	Check your HF_API_TOKEN in .env
404 or 410 error	Use https://api-inference.huggingface.co/models/... endpoint
Slow loading	Switch to paraphrase-MiniLM-L3-v2 embedding model
No profiles found	Check if profiles.csv exists and has valid data

## Future Enhancements

🔹 Connect to Supabase for live profile data

🔹 Add role-based filtering and sorting

🔹 Include skills-based ranking weights

🔹 Deploy app on Streamlit Cloud or Hugging Face Spaces

## License

This project is open-source under the MIT License.

## Author

Mahima Rao
📍 Pune, India
💼 Aspiring AI Engineer
📧 Contact: raomahim911@mail.com