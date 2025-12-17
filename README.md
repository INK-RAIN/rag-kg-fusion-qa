# RAG-KG Fusion QA System

A Multi-Hop Question Answering System that fuses **Retrieval-Augmented Generation (RAG)** and **Knowledge Graph (KG)** reasoning. This project demonstrates how to combine unstructured document retrieval (Vector Search) with structured graph reasoning (Neo4j + Cypher) to answer complex business questions.

## Features

- **Dual-Path Retrieval**: 
  - **RAG**: Uses `llama-index` and local HuggingFace embeddings (`BAAI/bge-small-en-v1.5`) to retrieve textual context.
  - **Knowledge Graph**: Uses Neo4j to store and query structured data (e.g., shareholder relationships).
- **DeepSeek Integration**: Uses DeepSeek-V3 (via OpenAI-compatible API) for reasoning and Cypher query generation.
- **Fusion Logic**: Automatically resolves conflicts between document history and graph facts (prioritizing the graph as the system of record).

## Prerequisites

- **Python 3.10+**
- **Docker** (for running Neo4j)
- **DeepSeek API Key**

## Setup

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```

2. **Install Dependencies**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   pip install llama-index-llms-openai-like llama-index-embeddings-huggingface
   ```

3. **Configure Environment**:
   Create a `.env` file in the root directory:
   ```ini
   OPENAI_API_KEY=sk-your-deepseek-key
   OPENAI_API_BASE=https://api.deepseek.com
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USERNAME=neo4j
   NEO4J_PASSWORD=password
   ```

4. **Start Neo4j**:
   ```bash
   sudo docker run -d --name neo4j-local \
     -p 7474:7474 -p 7687:7687 \
     -e NEO4J_AUTH=neo4j/password \
     neo4j:latest
   ```

## Usage

### 1. Ingest Data
Initialize the Knowledge Graph and create the Vector Index:
```bash
python src/ingest_data.py
```
*This script injects sample data about "Company A" into Neo4j and creates a local vector index from a dummy report.*

### 2. Run Query
Ask a question (e.g., about shareholders):
```bash
# If you are in China and have connection issues with HuggingFace:
export HF_ENDPOINT=https://hf-mirror.com

python src/rag_kg_fusion.py "Who is the largest shareholder of Company A?"
```

## Project Structure

- `src/ingest_data.py`: Data pipeline (Graph construction + Document indexing).
- `src/rag_kg_fusion.py`: Main query engine (RAG + KG fusion logic).
- `data/`: Storage for local vector indices.

## License

MIT
