"""Read the scanned pages, clean OCR and build a persistent semantic index."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import unicodedata
from uuid import uuid4

import chromadb
import numpy as np
from PIL import Image
import pymupdf
import pytesseract

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DPI = 300
BREAK_SIMILARITY = 0.40
MAX_WORDS = 100
MIN_WORDS = 14
PAGE_NUMBER = re.compile(r"\bPage\s+\d+\s+(?:of|/)\s+\d+\b", re.I)


def step(n, label):
    print(f"\n========== STEP {n}: {label} ==========")


@dataclass
class Line:
    text: str
    y: int
    height: int
    zone: str


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ocr_pages(path):
    step(1, "LOAD & EXTRACT (IMAGE TO TEXT)")
    pages = []
    with pymupdf.open(path) as pdf:
        print(f"File: {path.name}\nPages loaded: {len(pdf)}")
        print("Page | Text layer chars | Images | OCR chars | Method")
        for page_no, page in enumerate(pdf, 1):
            pix = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY, alpha=False)
            image = Image.open(io.BytesIO(pix.tobytes("png")))
            data = pytesseract.image_to_data(image, lang="eng", config="--psm 6",
                                              output_type=pytesseract.Output.DICT)
            groups = defaultdict(list)
            for i, word in enumerate(data["text"]):
                if word.strip():
                    groups[tuple(data[k][i] for k in ("block_num", "par_num", "line_num"))].append(i)
            lines = []
            for group in groups.values():
                y = min(data["top"][i] for i in group)
                bottom = max(data["top"][i] + data["height"][i] for i in group)
                zone = "header" if y < 0.09 * pix.height else "body"
                if y > 0.90 * pix.height:
                    zone = "footer"
                lines.append(Line(" ".join(data["text"][i] for i in group), y, bottom-y, zone))
            if not lines:
                raise ValueError(f"OCR returned no text on page {page_no}.")
            pages.append(lines)
            print(f"{page_no:>4} | {len(page.get_text().strip()):>16} | "
                  f"{len(page.get_images()):>6} | {len(raw_text(lines)):>9} | OCR (Tesseract, {DPI} dpi)")
    print("Total characters:", sum(len(raw_text(lines)) for lines in pages))
    return pages


def raw_text(lines):
    return "\n".join(line.text for line in lines)


def normalize(text):
    return unicodedata.normalize("NFKC", text).translate(str.maketrans(
        {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u00ad": ""}))


def margin_key(line):
    return " ".join(PAGE_NUMBER.sub("", normalize(line.text)).lower().split())


def clean_pages(pages):
    step(2, "CLEAN")
    recurrence = Counter()
    for lines in pages:
        recurrence.update({(line.zone, margin_key(line)) for line in lines if line.zone != "body"})
    counts = Counter()
    clean = []
    for lines in pages:
        standard_height = statistics.median(line.height for line in lines)
        paragraphs, current = [], []
        last_bottom = None
        for line in lines:
            text = normalize(line.text)
            counts["Text Normalization"] += int(text != line.text)
            if line.zone != "body":
                text, n = PAGE_NUMBER.subn("", text)
                counts["Page Number Removal"] += n
                if text.strip() and recurrence[line.zone, margin_key(line)] >= max(2, len(pages)*0.6):
                    counts["Header and Footer Removal"] += 1
                    continue
            compact = " ".join(text.split())
            counts["Whitespace Removal"] += int(compact != text)
            if not compact:
                continue
            if current and line.y - last_bottom > standard_height:
                paragraphs.append(" ".join(current))
                current = []
            if current:
                counts["Whitespace Removal"] += 1  # physical line wrapping within a paragraph
            current.append(compact)
            last_bottom = line.y + line.height
        if current:
            paragraphs.append(" ".join(current))
        unique = list(dict.fromkeys(paragraphs))
        counts["Duplicate Text Removal"] += len(paragraphs) - len(unique)
        clean.append("\n\n".join(unique))
    print("Characters before cleaning:", sum(len(raw_text(p)) for p in pages))
    print("Characters after cleaning :", sum(map(len, clean)))
    print("Method                      | Count")
    for label in ("Whitespace Removal", "Header and Footer Removal", "Page Number Removal",
                  "Duplicate Text Removal", "Text Normalization"):
        print(f"{label:<27} | {counts[label]}")
    for label, sample in [("BEFORE", raw_text(pages[0])), ("AFTER", clean[0])]:
        print(f"--- Sample {label} (page 1, first 300 characters) ---\n{sample[:300]}")
    return clean


def sentence_units(text):
    units, headings = [], []
    for para in text.split("\n\n"):
        if len(para.split()) <= 12 and not re.search(r"[.!?]$", para):
            headings.append(para)
            continue
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', para)
        if headings:
            sentences[0] = " / ".join(headings) + " — " + sentences[0]
            headings = []
        units.extend(sentences)
    if headings:
        units.append(" / ".join(headings))
    return units


def semantic_chunks(pages, encoder):
    step(3, "SEMANTIC CHUNKING")
    print(f"Break at adjacent sentence cosine < {BREAK_SIMILARITY:.2f} after {MIN_WORDS} words.")
    print(f"Soft cap: {MAX_WORDS} words; single sentences stay intact. Page boundaries are hard.")
    chunks = []
    for page, text in enumerate(pages, 1):
        units = sentence_units(text)
        vecs = encoder.encode(units, normalize_embeddings=True, show_progress_bar=False)
        group, size, ordinal = [], 0, 0
        for i, unit in enumerate(units):
            words = len(unit.split())
            if group and (size + words > MAX_WORDS or
                          (size >= MIN_WORDS and float(vecs[i-1] @ vecs[i]) < BREAK_SIMILARITY)):
                ordinal += 1
                chunks.append((f"p{page:02d}-c{ordinal:02d}", page, " ".join(group)))
                group, size = [], 0
            group.append(unit)
            size += words
        if group:
            chunks.append((f"p{page:02d}-c{ordinal+1:02d}", page, " ".join(group)))
    print(f"Total chunks: {len(chunks)}")
    print("Chunks by page:", dict(sorted(Counter(c[1] for c in chunks).items())))
    for cid, page, text in chunks[:3]:
        print(f"{cid} | page {page} | {len(text.split())} words | {text[:125]}")
    return chunks


def build(pdf, work, encoder):
    fingerprint = file_hash(pdf)
    chunks = semantic_chunks(clean_pages(ocr_pages(pdf)), encoder)
    step(4, "EMBED (SENTENCE TRANSFORMERS)")
    ids, pages, texts = zip(*chunks)
    embeddings = encoder.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
    print(f"Model: {MODEL_ID}\nEmbedding shape: {embeddings.shape}\nL2 normalized: "
          f"{np.allclose(np.linalg.norm(embeddings, axis=1), 1)}")
    print("First vector (first 6 values):", ", ".join(f"{v:.4f}" for v in embeddings[0, :6]))
    step(5, "VECTOR STORE (CHROMADB)")
    work.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(work / "chroma"))
    generation = uuid4().hex
    collection = client.create_collection(f"hostel_{generation}", embedding_function=None,
                                          configuration={"hnsw": {"space": "cosine"}})
    collection.add(ids=list(ids), documents=list(texts), embeddings=embeddings.tolist(),
                   metadatas=[{"page": p, "source": pdf.name} for p in pages])
    if collection.count() != len(chunks):
        raise RuntimeError("Incomplete Chroma write.")
    manifest = {"collection": collection.name, "source_sha256": fingerprint,
                "encoder": MODEL_ID, "revision": MODEL_REV, "count": len(chunks)}
    tmp = work / f"index-{generation}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(work / "index.json")
    print(f"Database: {work.name}/chroma\nCollection: {collection.name}")
    print(f"Stored chunks: {collection.count()}\nMetadata: source filename, physical page number")
    return collection


def open_index(pdf, work):
    manifest = json.loads((work / "index.json").read_text(encoding="utf-8"))
    if (manifest["source_sha256"], manifest["encoder"], manifest["revision"]) != (
            file_hash(pdf), MODEL_ID, MODEL_REV):
        raise ValueError("The PDF or encoder has changed. Run the indexing command again.")
    client = chromadb.PersistentClient(path=str(work / "chroma"))
    collection = client.get_collection(manifest["collection"], embedding_function=None)
    if collection.count() != manifest["count"]:
        raise RuntimeError("Index count mismatch. Run the indexing command again.")
    return collection
