# Multilingual RAG — One Space, Many Languages

A research-oriented multilingual Retrieval-Augmented Generation (RAG) system that enables users to ask questions in one language and retrieve relevant information from documents written in another.

## 1. Project Overview

Most document question-answering systems work best when the user's query and the document content are in the same language.

This project explores cross-lingual information retrieval: retrieving relevant passages from documents even when the question is asked in a different language.

The initial implementation focuses on retrieving relevant English passages using Hindi queries and generating grounded answers in the user's chosen language.

The system will initially support PDF documents.

## 2. Research Objective

To investigate how effectively multilingual embedding models retrieve relevant English document passages when users submit queries in Hindi.

The project will compare retrieval approaches, evaluate their performance and document the experimental findings.

### Primary Research Question

How effectively can multilingual embedding models retrieve semantically relevant English document passages from Hindi queries?

### Research Goals

- Build a functional multilingual RAG application.
- Investigate cross-lingual semantic retrieval.
- Compare multilingual embedding models and retrieval approaches.
- Evaluate retrieval quality independently from answer-generation quality.
- Measure and document experimental results.
- Develop a reproducible research framework.

## 3. Proposed System Workflow

1. User uploads a PDF document.
2. The system extracts text and page information.
3. Extracted text is divided into smaller passages (chunks).
4. An embedding model converts passages into numerical vectors.
5. The vectors are stored for semantic retrieval.
6. The user submits a question in their preferred language.
7. The query is converted into an embedding.
8. The retrieval component finds the most relevant document passages.
9. Retrieved passages are supplied to the language model as context.
10. The language model generates a grounded answer.
11. The application displays the answer with supporting original passages and page references.

## 4. Initial Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Embedding framework | Sentence Transformers |
| Initial embedding model | intfloat/multilingual-e5-small |
| Exact similarity search | NumPy |
| Vector indexing | FAISS CPU (IndexFlatIP) |
| LLM runtime | Ollama |
| Initial language model | Llama 3.2 3B |
| PDF processing | PyMuPDF |
| Data validation | Pydantic |
| Testing | pytest |
| Experiments | Jupyter Notebook |
| Data analysis | NumPy, Pandas, Matplotlib |
| Version control | Git and GitHub |

The initial implementation will avoid high-level RAG frameworks so that the core retrieval and generation pipeline can be understood, implemented and evaluated independently.

## 5. Research and Engineering Principles

- Keep retrieval and generation components independent of the web framework.
- Preserve document IDs, chunk IDs and page metadata.
- Keep application documents separate from fixed research evaluation datasets.
- Evaluate retrieval performance separately from generation quality.
- Use consistent conditions when comparing embedding models.
- Record experiment configurations, measurements and limitations.
- Introduce additional technologies only when there is a clear technical or research justification.

## 6. Project Structure

```text
Multilingual-RAG/
│
├── src/
│   └── multilingual_rag/
│       ├── ingestion/
│       ├── embeddings/
│       ├── retrieval/
│       ├── generation/
│       └── evaluation/
│
├── frontend/
├── tests/
├── experiments/
├── datasets/
│   └── evaluation/
│       └── public_document_allowlist.json
├── documents/
├── configs/
├── docs/
│
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.txt
```

The datasets/evaluation/ directory contains only the public document allowlist. Private evaluation data is excluded from this public repository.

## 7. Development Roadmap

| Phase | Focus |
|---|---|
| Phase 1 | Foundations and Environment |
| Phase 2 | Document Ingestion and Processing |
| Phase 3 | Embeddings and Semantic Retrieval |
| Phase 4 | RAG Generation and Grounded Answers |
| Phase 5 | Web Application Development |
| Phase 6 | Research and Evaluation |
| Phase 7 | Advanced Research and Optimization |
| Phase 8 | Portfolio, Documentation and Research Presentation |

## 8. Current Development Status

### Phase 1 — Foundations and Environment: Complete

- [x] Project environment and dependencies established.
- [x] Multilingual E5 model configuration and validation.
- [x] Local model integrity verification.
- [x] Core development and testing environment established.

### Phase 2 — Document Ingestion and Processing: Complete

- [x] PDF extraction and page diagnostics.
- [x] Text cleaning and normalization.
- [x] Token-aware page-level chunking.
- [x] Stable document and chunk identities.
- [x] Document and chunk metadata schemas.
- [x] JSONL metadata persistence.
- [x] Cross-file metadata validation.
- [x] Reproducible end-to-end ingestion pipeline.
- [x] Ingestion integration and documentation closeout.

### Phase 3 — Embeddings and Semantic Retrieval: In Progress

**Completed:**

- [x] Pinned multilingual E5 model configuration.
- [x] Model snapshot integrity verification.
- [x] English and Hindi query and passage encoding validation.
- [x] Full-corpus and public-scope embedding pipelines.
- [x] Embedding artifact verification and safe loading.
- [x] Numerical validation and reproducibility diagnostics.
- [x] Stage 3.4 implementation and validation.
- [x] NumPy exact retrieval with deterministic ranking.
- [x] FAISS exact indexing, persistence and integrity verification.
- [x] NumPy and FAISS comparison, including near-tie behaviour.
- [x] Initial Hindi-to-English retrieval inspection (five practice questions).

**Pending:**

- [ ] Retrieval evaluation.
- [ ] Cross-lingual retrieval experiments.

### Current Development Focus

Exact retrieval with NumPy and FAISS is implemented. Both returned the same ranking on the local corpora when stored passage vectors were used as queries. Hindi-to-English retrieval quality has not yet been evaluated, and answer generation and the web application are not yet built.

## 9. Document Ingestion Outputs

The ingestion pipeline generates structured outputs used by subsequent stages.

| Output | Purpose |
|---|---|
| Corpus manifest | Records document identity and provenance. |
| Document metadata | Stores validated document-level information. |
| Chunk metadata | Stores chunk identity, location and associated metadata. |

### Safe Data Management

- Generated corpus metadata and document contents should remain local unless explicitly reviewed and approved for public distribution.
- Private evaluation data and corpus-derived information must not be included in public releases.
- Embedding artifacts should be generated and stored locally unless specifically approved for publication.
- Only explicitly approved public-source material should be used for public artifact generation.
- Generated outputs can be rebuilt locally using the documented ingestion pipeline and validation procedures.

## 10. Research Scope

The initial research experiment will focus on English documents and Hindi queries.

Future experiments may investigate:

- Additional language combinations.
- Different multilingual embedding models.
- Direct cross-lingual retrieval versus translation-based retrieval.
- Chunking strategies.
- Retrieval ranking and similarity methods.
- Retrieval accuracy and latency.
- Grounded answer quality.

These extensions will be introduced progressively and supported by experimental evidence.

## 11. Project Philosophy

**One Space, Many Languages.**

The objective is not simply to build another document chatbot. It is to understand, implement and evaluate how information retrieval and language generation can work across language boundaries.

## 12. License

The original code in this repository is licensed under the MIT License. See the [LICENSE](LICENSE) file for the full licence text.

## 13. Third-party content

### Research paper test sample

This repository includes the following research paper:

**Ramakrishnan et al. Source Code for Biology and Medicine 2012, 7:7**

**Title:** Layout-aware text extraction from full-text PDF of scientific articles

**Authors:** Cartic Ramakrishnan, Abhishek Patnia, Eduard Hovy and Gully APC Burns.

- DOI: https://doi.org/10.1186/1751-0473-7-7
- Licence: [Creative Commons Attribution 2.0 (CC BY 2.0)](http://creativecommons.org/licenses/by/2.0)

The PDF was obtained from the publisher's website on 27 November 2026 and is included without modification by this project.

The paper is distributed under its own CC BY 2.0 licence. This licence does not apply to the project's original code, which is licensed separately under the MIT License. Likewise, the project's MIT License does not apply to the paper.

### E5 embedding model

The E5 model weights are not included in this repository. The project uses the model under its own terms and licence. Refer to the official [multilingual-e5-small model card](https://huggingface.co/intfloat/multilingual-e5-small) for the model's licence and usage conditions.

### PyMuPDF

This project uses [PyMuPDF](https://pymupdf.readthedocs.io/) for PDF processing and text extraction.

PyMuPDF is available under the GNU Affero General Public License v3 (AGPL-3.0) or a separate commercial licence. Refer to the [official PyMuPDF licensing information](https://pymupdf.io/licensing) for its terms and conditions.

The MIT License for this project's original code does not replace or override the licence applicable to PyMuPDF.
