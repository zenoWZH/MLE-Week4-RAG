# Week 4: RAG with arXiv Papers

**Machine Learning Engineer in Generative AI Era - Professional Homework Repository**

Build a production-ready RAG system for research paper retrieval and question answering.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Learning Objectives](#learning-objectives)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Repository Structure](#repository-structure)
- [Assignment Structure](#assignment-structure)
- [Deliverables](#deliverables)
- [Grading Rubric](#grading-rubric)
- [Getting Started](#getting-started)
- [Resources](#resources)

---

## Overview

### What You'll Build

This week, you'll develop a complete RAG system with:
- **arXiv Paper Collection** via API
- **Text Extraction** from PDFs
- **Chunking Strategy** for optimal retrieval
- **Vector Embeddings** with sentence transformers
- **FAISS Indexing** for fast similarity search
- **LLM Integration** for answer generation
- **Performance Evaluation** metrics

### Why This Matters

### Resources

- [LangChain Documentation](https://python.langchain.com/docs/)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)
- [Hugging Face Embeddings](https://huggingface.co/sentence-transformers)
- [FAISS](https://faiss.ai/)
- [vLLM](https://docs.vllm.ai/en/latest/)

---

## 🗂️ Example Code (see `class_4.py` and notebook for full version)

```python
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
import os

# 1. Load your documents
resume = PyPDFLoader("./resume.pdf").load()
extras = TextLoader("./portfolio_notes.txt").load()
docs = resume + extras

# 2. Chunk the docs
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 3. Embed & Index
embedding_model = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
vectorstore = FAISS.from_documents(chunks, embedding_model)

# 4. RetrievalQA chain
agent = RetrievalQA.from_chain_type(
    llm=OpenAI(temperature=0),
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k":3})
)

# 5. Ask a question
agent.run("What Python projects has [Your Name] contributed?")
```

---

## 💡 Best Practices

- Tune chunk size and overlap for your data.
- Try different embedding models for speed vs. accuracy.
- Test with both “seen” and “unseen” questions.
- Evaluate using metrics: context recall, nDCG, chunk attribution, etc.
- Use RAGAS or RAGEval for more advanced evaluation.

---

## 📣 Homework Submission

- Complete the RAG pipeline for your resume agent in the notebook.
- Submit:  
  - Your code/notebook  
  - 2–3 demo Q&A examples
  - Short reflection: What worked? What didn’t? How would you make it better?
- Share best/funniest failure cases on Discord.

---

## 🏁 What’s Next?

**Next week:** Supervised Fine-Tuning (SFT)!  
You’ll move from retrieval to training your own custom LLM with personal data.

---

**References:**  
- [RAG Concepts & Code: LangChain, OpenAI, Hugging Face, FAISS docs]  
- [Lecture slide deck: Week 4 RAG (see repo)]  
- [Sample RAG agents: LlamaIndex, OpenAI cookbook]  

---

*Questions or stuck?*  
Ask in Discord, or ping the instructor for debugging help.

---
