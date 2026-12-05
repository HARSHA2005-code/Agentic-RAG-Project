
<div align="center">

# 🧠 Agentic RAG with Live Data & Memory

An intelligent Agentic Retrieval-Augmented Generation (RAG) system that combines a local FAISS vector database with live web search to deliver relevant, context-aware, and up-to-date answers.

Built using **LangGraph, LangChain, Qwen 2.5, FAISS, and Tavily**, the system intelligently routes user queries between local knowledge retrieval and real-time web search using confidence-based scoring.

The implementation includes session-level conversation handling, follow-up question detection, and in-memory retrieval caching.

</div>

---

## 🚀 Project Overview

Traditional RAG systems primarily retrieve information from a predefined knowledge base. However, they may struggle when users ask questions about recent events or information that is not available in their stored documents.

This project addresses that limitation through an Agentic RAG architecture.

The system:
- Retrieves relevant information from a local FAISS vector database.
- Calculates retrieval confidence scores.
- Uses live Tavily web search when local retrieval confidence is insufficient.
- Stores retrieved web results in FAISS for subsequent queries.
- Handles multi-turn conversations and follow-up questions.
- Provides source citations with generated answers.

**Example workflow:**

```text
User: What was the Brazil vs Haiti match result?

       |
       v

FAISS Knowledge Retrieval
       |
       v

Confidence Score Check
       |
       v

Low Confidence?
       |
       v

Tavily Live Web Search
       |
       v

Store Results in FAISS
       |
       v

Qwen 2.5 Answer Generation
       |
       v

Answer + Source Citations
```

---

## ✨ Key Features

### 1. Agentic RAG Workflow
- Built using LangGraph StateGraph.
- Intelligent routing between retrieval and web search.
- Confidence-based decision-making.

### 2. Live Web Search
- Integrates Tavily Search API.
- Retrieves information not available in the local knowledge base.
- Indexes retrieved information for subsequent queries.

### 3. Vector Database
- Uses FAISS for similarity-based retrieval.
- Embeddings generated using Sentence Transformers.
- Confidence scoring based on L2 distance.

### 4. Conversational Handling
- Supports multi-turn conversations.
- Detects follow-up questions.
- Uses previous conversation context to improve retrieval.

### 5. Source Citations
- Extracts source URLs from retrieved context.
- Appends citations to generated answers.

### 6. Performance Monitoring
- Retrieval timing.
- Web search timing.
- Generation timing.
- Tokens-per-second metrics.

### 7. GPU Deployment
- Supports Qwen 2.5-7B-Instruct.
- Uses 4-bit NF4 quantization.
- Supports Hugging Face ZeroGPU deployment.

**Memory note:** The current implementation provides session-level conversation handling and in-memory FAISS caching. Persistent long-term memory across application restarts is a planned enhancement.

---

## 🏗️ System Architecture

The application follows a three-node LangGraph workflow.

```text
                 USER QUERY
                     |
                     v
           +-------------------+
           |   Retrieve Node   |
           |                   |
           | FAISS Similarity  |
           | Search            |
           +---------+---------+
                     |
                     v
             Confidence Check
                     |
              +------+------+
              |             |
           High            Low
              |             |
              v             v
       +-------------+ +-------------+
       | Local RAG   | | Web Search  |
       | Retrieval   | | Tavily API  |
       +------+------+ +------+------+
              |               |
              |               v
              |        FAISS Indexing
              |               |
              +-------+-------+
                      |
                      v
              +---------------+
              |  Answer Node  |
              |               |
              |   Qwen 2.5    |
              +-------+-------+
                      |
                      v
                FINAL ANSWER
                      |
                      v
                SOURCE LINKS
```

**Routing logic:**

The system converts FAISS L2 distance into a similarity score:

`similarity = 1 / (1 + L2_distance)`

Default confidence threshold: `0.60`

- Similarity ≥ 0.60: Use local retrieval.
- Similarity < 0.60: Trigger live web search.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| LangGraph | Agent workflow orchestration |
| LangChain | RAG pipeline integration |
| FAISS | Vector database |
| Sentence Transformers | Text embeddings |
| Qwen 2.5-7B | Language model |
| Tavily | Live web search |
| Gradio | User interface |
| Hugging Face | Model and application deployment |
| ZeroGPU | Shared GPU execution |

---

## 📂 Project Structure

```text
Agentic-RAG-Project/
│
├── .gitignore
│
├── 01_agentic_rag_notebook_version.ipynb
│
├── 02_agentic_rag_hf_cpu_deployment.ipynb
│
├── 03_agentic_rag_hf_zerogpu_deployment.ipynb
│
├── LICENSE.md
│
└── README.md
```

### Notebook Descriptions

| Notebook | Description |
|---|---|
| 01 | Complete Agentic RAG reference implementation using Google Colab |
| 02 | CPU deployment experimentation |
| 03 | Hugging Face ZeroGPU deployment implementation |

---

## ⚙️ Getting Started

### Requirements

- Python 3.11
- Google account for Google Colab
- Tavily API key
- GPU runtime recommended for the 7B model

### Step 1: Clone the repository

```bash
git clone https://github.com/HARSHA2005-code/Agentic-RAG-Project.git
```

### Step 2: Navigate to the project

```bash
cd Agentic-RAG-Project
```

### Step 3: Open the notebook

Open:

`01_agentic_rag_notebook_version.ipynb`

You can run this notebook using Google Colab.

### Step 4: Configure API Key

Create a Tavily API key:

https://tavily.com/

Add your API key to Google Colab Secrets using:

```text
TAVILY_API_KEY
```

Never upload your private API key to GitHub.

### Step 5: Configure GPU

In Google Colab:

1. Open Runtime.
2. Select Change runtime type.
3. Choose T4 GPU if available.
4. Save the settings.

### Step 6: Execute the notebook

Run the notebook cells sequentially.

The notebook implements the retrieval pipeline and launches the Gradio interface.

---

## 🌐 Deployment

The original implementation includes a Hugging Face ZeroGPU deployment workflow.

Deployment notebook:

`03_agentic_rag_hf_zerogpu_deployment.ipynb`

The CPU deployment experiment is documented separately in:

`02_agentic_rag_hf_cpu_deployment.ipynb`

**Important:** The 7B quantized model and ZeroGPU-specific dependencies require a compatible GPU environment. Running the deployment implementation on a normal CPU-only computer is not supported as-is.

---

## 🔐 Configuration

| Configuration | Purpose |
|---|---|
| TAVILY_API_KEY | Enables live web search |
| CONFIDENCE_THRESHOLD | Controls retrieval routing |
| MAX_PROMPT_TOKENS | Controls prompt token budget |
| ZEROGPU_DURATION | Controls ZeroGPU execution duration |

Refer to the corresponding notebook configuration cells for the implementation details.

---

## ⚠️ Known Limitations

- FAISS index is in-memory and resets when the application restarts.
- No persistent long-term memory across application restarts.
- ZeroGPU availability may involve waiting queues.
- Follow-up question detection uses heuristic-based logic.
- Source citations are extracted from retrieved context and are not independently verified against every generated claim.
- GPU deployment requires a compatible environment.

---

## 🔮 Future Enhancements

- [ ] Implement persistent long-term conversational memory.
- [ ] Add persistent vector storage using FAISS or PostgreSQL/pgvector.
- [ ] Improve follow-up question detection.
- [ ] Add document upload and custom knowledge-base ingestion.
- [ ] Introduce multi-agent collaboration.
- [ ] Improve source verification and citation accuracy.
- [ ] Add a modern interactive web interface.
- [ ] Add evaluation metrics for retrieval accuracy and response quality.

---

## 📚 Learning Outcomes

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG).
- Agentic AI workflows.
- LangGraph orchestration.
- Vector databases and semantic search.
- Confidence-based retrieval.
- Large Language Model integration.
- Real-time web search.
- Conversational context handling.
- GPU-based model deployment.

---

## 📄 License and Attribution

This repository is based on the original open-source project by **SaintJeane**.

Original repository:

https://github.com/SaintJeane/agentic_rag

The original Apache License 2.0 is retained in `LICENSE.md`.

Please refer to the original license and preserve the required copyright and attribution notices when redistributing or modifying the code.

---

<div align="center">

**Agentic RAG with Live Data & Memory**

Developed and customized by **Harsha**

GitHub: https://github.com/HARSHA2005-code

</div>
