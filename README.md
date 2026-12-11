# Hostel handbook RAG

Ask questions about the ten-page Greenfield College sample hostel handbook. Every source page is an image. The project uses English OCR, preserves physical page numbers and returns a cited answer or a refusal. All inference runs locally.

## Reproduce the full run

The recorded environment used macOS on Apple Silicon and Python 3.14. Install Python 3.14, Tesseract with its English language data, and llama.cpp with the `llama-server` executable on your PATH. For macOS with Homebrew, run the following from this project directory.

```sh
brew install tesseract llama.cpp
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
python main.py run --student "Your name (your roll number)"
```

The first run needs internet access for the pinned Sentence Transformers encoder and the 986 MB Qwen model. The downloader verifies the GGUF checksum. The submission ZIP omits model weights and the rebuildable database. On this Mac the GGUF already exists in the working project. A cached setup can add `--offline` to the run command.

`run` freshly indexes the PDF, prints steps 0–8, asks three demonstration questions and evaluates both retrievers. It saves `terminal_output.txt`, `results.csv` and `metrics.csv` beside the code. Each new index is published after all chunks have been written. Use `--out DIRECTORY` to preserve previous reports and `--work-dir DIRECTORY` to place the index elsewhere.

## Live demonstration

```sh
python main.py ask "When can I exchange my hostel bedsheet?" --offline
python main.py chat --offline
```

Both commands reopen the active Chroma collection and check the source PDF fingerprint. In chat mode, type the instructor's question and press Enter. Type `/quit` to finish. To rebuild just the index, run `python main.py index`. Each invocation starts and closes its own loopback-only model server when generation is needed.

## Terminal guide

| Step | What the run prints |
|---|---|
| 0 | Student or team, source PDF, actual package versions, OCR engine, LLM and timestamp |
| 1 | Page number, native text characters, image count, Tesseract character count and 300 dpi rendering method |
| 2 | Before/after character totals, counts for the five cleaning operations and a page 1 excerpt |
| 3 | Semantic chunking settings, chunk count per page, chunk IDs and examples |
| 4 | SBERT model, embedding dimensions, normalization check and a vector sample |
| 5 | ChromaDB collection name, stored count and page metadata |
| 6 | BM25 and dense rankings, fused top three, source pages and matching passage previews |
| 7 | Three questions, local LLM answers, source citations or a refusal |
| 8 | One evaluation row per question and pipeline followed by the five required metrics and refusal breakdown |

### Indexing and retrieval

PyMuPDF renders every page in grayscale at 300 dpi. Pytesseract groups recognized words into physical lines. Cleaning normalizes typography, removes page labels and recurring margin text, joins wrapped lines and drops identical paragraphs within each page. Whitespace counts are changed lines and joined wraps. Unicode normalization counts changed lines. A zero count indicates the operation found no matching input.

Sentence Transformers embeds adjacent sentence units with `all-MiniLM-L6-v2`. A cosine similarity below 0.40 starts a new chunk once the current chunk contains 14 words. Titles stay with their following text. A soft 100-word cap limits chunk size, and chunks end at page boundaries. The same encoder creates normalized 384-dimensional chunk vectors. ChromaDB persists each vector with its document text, filename and page.

The baseline asks ChromaDB for its three nearest neighbors using cosine distance. The hybrid pipeline takes up to ten dense and ten positive-scoring BM25 candidates, then sums `1 / (60 + rank)` across the lists. Ranks start at one. The three highest fusion scores go to the LLM. Ties in fusion sort by chunk ID.

Qwen2.5-1.5B-Instruct generates a short answer and selects supporting excerpt IDs. A separate model call checks whether those excerpts explicitly answer the question and support the generated response. Missing evidence or a failed check produces a refusal. Code derives page citations from the stored chunk metadata. Both pipelines use the same model, prompt, temperature and checks.

### Golden set and metrics

The included golden set and three demo questions were authored for this handbook. The 16 evaluation questions cover all ten pages, with 12 answerable questions and four questions about missing information. Gold answers and evidence anchors are available only to the scoring code. Use `--golden PATH` with another CSV of the same schema to evaluate a different set.

| Metric | Definition |
|---|---|
| Hit Rate @ 3 | Fraction of answerable questions whose first three chunks include the reference page **and** the labeled evidence phrase. Punctuation and case are normalized. |
| MRR @ 3 | Mean reciprocal rank of the first such chunk across answerable questions. A miss scores zero. |
| Answer Correctness | Fraction of all questions passing the predefined required-fact patterns, including correct refusals. This is an automatic fact-matching rubric. |
| Faithfulness | Fraction of non-refused answers for which a separate local LLM judgment finds all claims supported by the cited text. This is a same-model estimate. Refusals have no faithfulness score. |
| Refusal Rate | Fraction of all questions refused. The terminal also prints correct refusals among unanswerable questions and false refusals among answerable questions. |

`results.csv` contains the reference, generated answer, evidence IDs, retrieved text, citation-page check and component scores for every case. `metrics.csv` gives denominators and aggregate scores for both pipelines. A blank retrieval score means the question has no reference passage. A blank faithfulness score denotes a refusal.

## Paste into the submission form

The four files in `form_outputs/` contain consecutive, verbatim sections of `terminal_output.txt`. In filename order, paste their contents into the fields for steps 0–2, steps 3–5, steps 6–7, and step 8 with RUN COMPLETE. Concatenating the four files reproduces the entire transcript byte for byte. Use your own name, roll number and the URL of the repository you share with the instructor. Running with `--student` records the supplied identification in step 0.

## Files for submission

The repository includes the Python code, pinned Python requirements, scanned PDF, golden test set, results, metrics and terminal transcript. The accompanying Word document contains terminal views of the recorded output for the instructor's screenshot submission. The model, environment and index directories are excluded from Git.

Model documentation: [Sentence Transformers MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [Qwen GGUF model and quantization](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF).
