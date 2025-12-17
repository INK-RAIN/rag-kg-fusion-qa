import os
import logging
import sys
from dotenv import load_dotenv
from neo4j import GraphDatabase

from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Configure logging to standard output
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

def setup_knowledge_graph():
    """
    Initialize Neo4j with Company A's shareholder data.
    This function connects to the Neo4j database, clears existing data,
    and inserts nodes and relationships representing the shareholder structure.
    """
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        
        with driver.session() as session:
            logger.info("Clearing existing Neo4j data...")
            # CAUTION: This deletes all data in the database
            session.run("MATCH (n) DETACH DELETE n")
            
            logger.info("Inserting Company A shareholder data...")
            # Create Company and Person nodes
            session.run("CREATE (:Company {name: 'Company A'})")
            session.run("CREATE (:Company {name: 'Fund B'})")
            session.run("CREATE (:Person {name: 'Person C'})")
            
            # Create relationships
            # Fund B owns 60% (Institutional Investor)
            session.run("""
                MATCH (a:Company {name: 'Company A'}), (b:Company {name: 'Fund B'})
                CREATE (a)-[:HAS_SHAREHOLDER {percentage: 60.0, type: 'Institutional'}]->(b)
            """)
            
            # Person C owns 30% (Individual Investor)
            session.run("""
                MATCH (a:Company {name: 'Company A'}), (p:Person {name: 'Person C'})
                CREATE (a)-[:HAS_SHAREHOLDER {percentage: 30.0, type: 'Individual'}]->(p)
            """)
            
        driver.close()
        logger.info("Knowledge Graph initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize Knowledge Graph: {e}")
        sys.exit(1)

def setup_rag_index():
    """
    Create a Vector Index with textual documents about Company A.
    This simulates the RAG component by embedding a text document and persisting it.
    """
    logger.info("Creating RAG documents...")
    
    # Simulating a document that might contain slightly conflicting or context-heavy info
    # This text contains historical info ("Person C... was true in the early days")
    # which conflicts with the current truth in the Graph (Fund B is majority owner).
    text_data = """
    Report on Company A - 2024 Overview
    
    Company A is a leading technology firm specializing in AI solutions. 
    Founded in 2000 by Person C, the company has grown significantly.
    
    Management Structure:
    Person C serves as the CEO and has historically been the face of the company.
    Many early articles refer to Person C as the owner, which was true in the early days.
    
    Recent Financials:
    In the latest round of restructuring, a major investment firm, Fund B, acquired a controlling interest.
    However, Person C remains the operational head.
    
    Market Position:
    Company A competes with major players in the Asia-Pacific region.
    """
    
    doc = Document(text=text_data, metadata={"title": "Company A Overview", "year": 2024})
    
    # Use local embeddings to avoid API costs/issues
    # BAAI/bge-small-en-v1.5 is a compact, high-performance embedding model
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    Settings.embed_model = embed_model
    
    # Create index from documents
    index = VectorStoreIndex.from_documents([doc])
    
    # Persist the index to disk for later retrieval
    persist_dir = "./data/storage"
    index.storage_context.persist(persist_dir=persist_dir)
    logger.info(f"Vector Index created and persisted to {persist_dir}")

if __name__ == "__main__":
    setup_knowledge_graph()
    setup_rag_index()
