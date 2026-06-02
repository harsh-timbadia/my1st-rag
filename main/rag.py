"""
Local RAG Pipeline using Gemma-2-2B, LangChain, and ChromaDB.
Hardware Target: Single 15GB VRAM GPU (e.g., NVIDIA T4)
"""

import os
import torch
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ==============================================================================
# 1. CONFIGURATION & AUTHENTICATION
# ==============================================================================
# WARNING: Do not hardcode your actual token when pushing to public repositories.
os.environ["HF_TOKEN"] = "YOUR_HUGGING_FACE_TOKEN_HERE"

DATA_FILE = "knowledge_base.txt"
COLLECTION_NAME = "local_rag_collection"
MODEL_ID = "google/gemma-2-2b-it"

# ==============================================================================
# 2. INITIALIZE MODELS (Embeddings & LLM)
# ==============================================================================
print("⏳ Initializing embedding model...")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print("⏳ Configuring NF4 4-bit quantization...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

print(f"⏳ Loading {MODEL_ID} into VRAM...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto"
)
print("🚀 Models successfully loaded!")

# ==============================================================================
# 3. DATA INGESTION & VECTOR DATABASE SETUP
# ==============================================================================
print(f"📖 Loading dataset from {DATA_FILE}...")
try:
    loader = TextLoader(DATA_FILE)
    documents = loader.load()
except FileNotFoundError:
    print(f"❌ Error: Create a '{DATA_FILE}' file in the directory with your text data before running.")
    exit()

print("✂️ Chunking text...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
clean_chunks = text_splitter.split_documents(documents)

print("🧹 Purging old database collection to prevent data duplication...")
try:
    vector_store = Chroma(collection_name=COLLECTION_NAME, embedding_function=embedding_model)
    vector_store.delete_collection()
except Exception:
    pass # Collection does not exist yet

print("📦 Indexing chunks into ChromaDB...")
vector_store = Chroma.from_documents(
    documents=clean_chunks, 
    embedding=embedding_model,
    collection_name=COLLECTION_NAME
)

# Configure retriever to fetch top 4 semantic matches
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
print("✅ Vector Database is live and indexed!")

# ==============================================================================
# 4. CORE RAG GENERATION FUNCTION
# ==============================================================================
def ask_local_rag(question):
    """Executes the RAG retrieval and strict generation pipeline."""
    print(f"\n🔍 Searching Vector Database for: '{question}'...")
    matching_docs = retriever.invoke(question)
    
    print("==== 📄 RETRIEVED CONTEXT ====")
    for i, doc in enumerate(matching_docs):
        # Print a snippet of the retrieved text for debugging visibility
        print(f"[Chunk {i+1}]: {doc.page_content[:150]}... (truncated)")
    print("==============================\n")
    
    context = "\n".join([doc.page_content for doc in matching_docs])
    
    # Strict archivist prompt to prevent LLM hallucinations
    prompt = f"""<start_of_turn>user
You are a strict, literal historical archivist. Your task is to answer the question using ONLY the facts explicitly stated in the Context below. 
Do not assume, do not extrapolate, and do not bring in outside knowledge. If the text does not explicitly state the answer, say "The context provided does not contain this information."

Context:
{context}

Question:
{question}<end_of_turn>
<start_of_turn>model
"""

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    print("🧠 Generating grounded response...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=150, 
            temperature=0.1, # Minimized temperature for factual adherence
            do_sample=True
        )
    
    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = decoded_output.split("model\n")[-1].strip()
    
    print("\n🤖 AI RESPONSE:")
    print(answer)
    print("-" * 50)

# ==============================================================================
# 5. EXECUTION
# ==============================================================================
if __name__ == "__main__":
    # Test the system with a query related to your knowledge_base.txt
    sample_query = "What are the core concepts outlined in the document?"
    ask_local_rag(sample_query)