import os
import logging
import sys
from dotenv import load_dotenv
from neo4j import GraphDatabase

from llama_index.core import (
    StorageContext, 
    load_index_from_storage, 
    Settings,
    PromptTemplate
)
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Configure logging
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)

# Load env
load_dotenv()

# --- Configuration ---
# Neo4j Connection Details
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

# DeepSeek / LLM Configuration
# We use OpenAILike to connect to DeepSeek API as it provides an OpenAI-compatible endpoint.
Settings.llm = OpenAILike(
    model="deepseek-chat",
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base=os.getenv("OPENAI_API_BASE", "https://api.deepseek.com"),
    temperature=0.1,  # Low temperature for more deterministic outputs
    max_tokens=1024,
    is_chat_model=True
)
# Local Embedding Model
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

class FusionQueryEngine:
    """
    A multi-hop QA engine that fuses results from a Knowledge Graph (Neo4j)
    and a Vector Store (RAG).
    """
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        
        # Load Vector Index from storage
        try:
            storage_context = StorageContext.from_defaults(persist_dir="./data/storage")
            self.vector_index = load_index_from_storage(storage_context)
            self.retriever = self.vector_index.as_retriever(similarity_top_k=2)
        except Exception as e:
            logger.error(f"Failed to load vector index: {e}")
            logger.error("Please run ingest_data.py first to initialize data.")
            sys.exit(1)
            
    def generate_cypher(self, question: str) -> str:
        """
        Use LLM to generate a Cypher query from natural language.
        """
        prompt = f"""
        You are an expert Neo4j Cypher translator.
        Schema:
        - Nodes: Company (name), Person (name)
        - Relationships: (:Company)-[:HAS_SHAREHOLDER {{percentage: float, type: string}}]->(:Company|:Person)
        
        Task: Translate the user question into a Cypher query.
        Question: {question}
        
        Rules:
        1. Return ONLY the Cypher query. No markdown, no explanation.
        2. Use case-insensitive matching for names if possible (e.g. toLower(n.name) CONTAINS ...).
        3. If asking for "largest shareholder", sort by percentage DESC and LIMIT 1.
        
        Cypher:
        """
        response = Settings.llm.complete(prompt)
        # Clean up code blocks if the LLM includes them
        return response.text.strip().replace("```cypher", "").replace("```", "")

    def query_graph(self, cypher: str):
        """
        Execute Cypher query against Neo4j.
        """
        logger.info(f"Executing Cypher: {cypher}")
        try:
            with self.driver.session() as session:
                result = session.run(cypher)
                records = [r.data() for r in result]
                return records
        except Exception as e:
            logger.error(f"Cypher Execution Error: {e}")
            return []

    def query(self, question: str) -> str:
        """
        Main query orchestration method.
        1. Retrieves docs from Vector Store (RAG)
        2. Generates & Executes Cypher query (KG)
        3. Fuses both contexts to generate final answer
        """
        # 1. RAG Retrieval
        logger.info("Step 1: Retrieving Documents (RAG)...")
        nodes = self.retriever.retrieve(question)
        rag_context = "\n".join([n.get_content() for n in nodes])
        
        # 2. Graph Retrieval (KG)
        logger.info("Step 2: Generating and Executing Graph Query (KG)...")
        cypher_query = self.generate_cypher(question)
        graph_data = self.query_graph(cypher_query)
        graph_context = str(graph_data) if graph_data else "No direct graph data found."
        
        # 3. Fusion & Generation
        logger.info("Step 3: Fusing Contexts and Generating Answer...")
        
        final_prompt = f"""
        You are an intelligent assistant combining Document Knowledge and Knowledge Graph data.
        
        Question: {question}
        
        --- Knowledge Graph Data (High Confidence for Relationships/Stats) ---
        {graph_context}
        
        --- Document Context (Background Information) ---
        {rag_context}
        
        Instructions:
        1. Answer the question based on the provided context.
        2. CONFLICT RESOLUTION: If the Graph Data conflicts with the Document Context regarding statistics or relationships (e.g., shareholder percentages), TRUST THE GRAPH DATA as it is the system of record.
        3. Explain your reasoning briefly, mentioning where you got the info (e.g., "According to the corporate records...").
        
        Answer:
        """
        
        response = Settings.llm.complete(final_prompt)
        return response.text

    def close(self):
        self.driver.close()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        q = sys.argv[1]
    else:
        q = "Who is the largest shareholder of Company A?"
        
    engine = FusionQueryEngine()
    try:
        print("\n" + "="*50)
        print(f"Question: {q}")
        print("="*50)
        answer = engine.query(q)
        print("\n" + "="*50)
        print("Final Answer:")
        print(answer)
        print("="*50 + "\n")
    finally:
        engine.close()
