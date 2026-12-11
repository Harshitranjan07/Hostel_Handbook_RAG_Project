# Hostel Handbook RAG

A local question-answering assistant over ten rasterized pages of a fictional
Greenfield College hostel handbook. The source PDF has no embedded text.
The project compares plain dense retrieval with BM25 + dense retrieval using RRF.

## Run

Use Python 3.12. Install Tesseract with English language data, or use the Tesseract.js
option below. The first run downloads the public MiniLM retriever, MiniLM relevance model, and Qwen model
weights from Hugging Face (approximately 1 GB combined).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
set -o pipefail
python -u rag.py --student "Your Name (Roll Number)" --interactive | tee terminal_output.txt
```

With Node.js installed, Tesseract.js runs the OCR engine locally via WebAssembly.
The included run uses this option.

```sh
npm ci
python -u rag.py --ocr-js ./tesseract.cjs --student "Your Name (Roll Number)" --interactive | tee terminal_output.txt
```

The program builds ChromaDB in a new temporary directory on each run. It asks
for an instructor question after the three preset questions and then evaluates
both pipelines on the fixed golden set. For an unattended run, use
`--question "Who should I call if there is an active water leak?"` in place of
`--interactive`. Use `--embedding-model`, `--relevance-model`, and `--llm` for local model directories.

## Pipeline

1. Render each scanned PDF page at 300 dpi and OCR its pixels. Store the physical PDF page number.
2. Normalize Unicode and whitespace, remove repeated marginal lines, printed page numbers and duplicate lines.
3. Embed adjacent sentences with SBERT. Split at low cosine similarity, subject to length limits. Keep chunks within pages.
4. Encode chunks and queries with all-MiniLM-L6-v2.
5. Index normalized vectors, text and page metadata in a cosine ChromaDB collection.
6. Rank dense and BM25 candidates independently, then sum reciprocal ranks with constant 60. Fetch the first three fused chunks from ChromaDB.
7. Score sentences from the three retrieved chunks with a MiniLM cross-encoder and shortlist up to four above the relevance threshold. Qwen2.5-0.5B-Instruct generates a constrained choice among those sentences. The renderer returns the exact sentence and its PDF page. If the shortlist is empty, it refuses.
8. Run both retrievers with the same index, golden questions, and answerer. Write per-question metrics and answers to `results.csv`.

## Evaluation

- Hit@3 and MRR use the ten answerable questions. A relevant chunk must
  match the reference page and contain all annotated facts. A retrieval miss contributes zero.
- Correctness is annotated fact coverage on answerable questions. Refusals score zero.
- Faithfulness is the share of emitted answers with a verbatim evidence sentence
  on the cited retrieved page. The value reflects the extractive output design.
- Refusal rate is the share of unsupported questions correctly refused.
  In-scope refusals are counted separately.

The fourth question in the recorded run is an instructor-question example.
Reported scores describe this small synthetic test set.

## Files

- `rag.py` and `tesseract.cjs` contain the runnable pipeline.
- `data/hostel_handbook_scanned.pdf` contains the image-only corpus.
- `data/golden_test_set.csv` contains ten answerable and two unsupported questions.
- `terminal_output.txt` contains the recorded run in the supplied format.
- `results.csv` contains both pipelines' per-question outcomes.
