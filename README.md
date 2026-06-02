Markdown# 🛠️ Local-RAG-Gemma2: Low-VRAM Retrieval-Augmented Generation Pipeline

An end-to-end, high-performance, completely localized Retrieval-Augmented Generation (RAG) system optimized to run within constrained hardware environments (e.g., a single 15GB T4 GPU). This pipeline ingests unstructured text datasets, processes them into mathematical vectors, and leverages a quantized state-of-the-art open-source LLM to provide deterministic, fact-grounded responses entirely offline.

---

## 🏗️ Architecture Pipeline

The system is engineered using a decoupled modular architecture to separate ingestion, retrieval, and generation states:

```text
[ Raw Text Document ] 
         │
         ▼  (RecursiveCharacterTextSplitter: Chunk 1200, Overlap 150)
[ Tokenized Text Chunks ] 
         │
         ▼  (sentence-transformers/all-MiniLM-L6-v2)
[ Dense Vector Embeddings ] 
         │
         ▼  
[ ChromaDB In-Memory Store ] 💻 <── (K=4 Semantic Search Query)
         │                                   │
         ▼                                   ▼
[ Context Window Injection ] ───► [ Quantized Gemma-2-2B-it (NF4) ] ───► [ Fact-Grounded Output ]
🚀 Key Engineering FeaturesNF4 4-Bit Quantization: Leverages bitsandbytes (NormalFloat4 precision) to squeeze the Gemma-2-2B-Instruct model into VRAM footprints under 6GB, maximizing compute efficiency on consumer or basic cloud infrastructure.Narrative-Optimized Chunking: Implements an advanced dynamic text-splitting strategy (chunk_size=1200, chunk_overlap=150) to preserve dialog boundaries and structural scene contexts within dense narrative datasets.Deterministic Fallback Guardrails: Configured with a zero-creative state (temperature=0.1) paired with an algorithmic historical archivist prompt pattern to completely eliminate hallucinations and cross-context stitching.Collection State Management: Built-in safeguards to wipe and rebuild vector collections programmatically, avoiding database pollution and data duplication during iterative indexing runs.🛠️ Tech Stack & DependenciesOrchestration Framework: LangChain / LangChain-CommunityVector Engine: ChromaDBEmbedding Generator: Hugging Face Sentence-Transformers (all-MiniLM-L6-v2)LLM Core: Google Gemma-2-2b-itQuantization Backend: Hugging Face Transformers / BitsAndBytes / Accelerate💻 Installation & Quickstart1. Clone the RepositoryBashgit clone [https://github.com/harsh-timbadia/my1st-rag.git](https://github.com/harsh-timbadia/my1st-rag.git)
cd my1st-rag
2. Install DependenciesEnsure you have Python 3.10+ and a CUDA-compatible GPU environment configured. Install the strict production matrix:Bashpip install -r requirements.txt
3. Environment SetupThe architecture requires a read-access Hugging Face token to authenticate and download gated model weights for Gemma-2. Set your environment variable:Pythonimport os
os.environ["HF_TOKEN"] = "your_hugging_face_read_token_here"
4. Ingest Data and LaunchPlace your raw document into the project directory as knowledge_base.txt, then execute the main execution script:Bashpython rag.py
🔬 Production Optimization ParametersWhen running evaluation queries over complex, non-linear text layouts, the pipeline utilizes the following runtime configurations to anchor precision:HyperparameterConfigurationCore System Purposechunk_size1200Prevents fragmentation of dense paragraphs and continuous character dialogue.chunk_overlap150Preserves semantic bridge context between neighboring vector tokens.search_kwargs{"k": 4}Maximizes context depth while protecting the LLM's maximum token capacity limit.temperature0.1Hard-locks model sampling to top-probability tokens, removing creative hallucinations.
📄 LicenseThis project is open-source and licensed under the MIT License. Gemma-2 model weights are subject to Google's sub-licensing terms via Hugging Face.
