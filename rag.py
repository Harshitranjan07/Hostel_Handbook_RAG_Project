"""Image-only hostel handbook RAG and paired retrieval evaluation."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata

import chromadb
from pypdf import PdfReader
import pypdfium2 as pdfium
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
K = 3
THRESHOLD = 0.30
EVIDENCE_THRESHOLD = 0.2
STOP_WORDS = frozenset('a an and are at be can do for from how i if in is it me my of on or should the their to was what when where who will with you'.split())
MIN_CHARS = 95
MAX_CHARS = 500
RRF_CONSTANT = 60
REFUSAL = "I couldn't find this in the document."
EMBEDDING = 'sentence-transformers/all-MiniLM-L6-v2'
LLM = 'Qwen/Qwen2.5-0.5B-Instruct'
RELEVANCE = 'cross-encoder/ms-marco-MiniLM-L6-v2'


def block(step, title):
    print(f'\n========== STEP {step}: {title} ==========')


def terms(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def keywords(text):
    return [word for word in terms(text) if word not in STOP_WORDS]


def sentences(text):
    return re.split(r'(?<=[.!?])\s+', text.strip())


def extract(path, ocr_command):
    block(1, 'LOAD & EXTRACT (IMAGE TO TEXT)')
    pdf = pdfium.PdfDocument(path)
    metadata = PdfReader(path)
    raw = []
    print(f'File: {path.name}\nPages loaded: {len(pdf)}')
    print('Page | Text layer chars | Images | OCR chars | Method')
    with TemporaryDirectory() as scratch:
        for i, page in enumerate(pdf, 1):
            image = Path(scratch) / 'page.png'
            page.render(scale=300 / 72).to_pil().save(image)
            command = [*ocr_command, str(image), 'stdout', '-l', 'eng', '--psm', '3']
            result = subprocess.run(command, check=True, text=True, capture_output=True)
            raw.append(result.stdout.strip())
            pdf_page = metadata.pages[i - 1]
            print(f'{i:4} | {len(pdf_page.extract_text() or ""):16} | {len(pdf_page.images):6} | {len(raw[-1]):9} | OCR (Tesseract, 300 dpi)')
    print(f'Total characters: {sum(map(len, raw))}')
    return raw


def clean(raw):
    block(2, 'CLEAN')
    def without_page_label(line):
        return re.sub(r'(?i)\bpage\s+\d+(?:\s+of\s+\d+)?\s*$', '', line).rstrip()

    edges = [[line for line in page.splitlines() if line.strip()] for page in raw]
    edge_counts = Counter(
        without_page_label(line) for lines in edges for line in set(lines[:1] + lines[-2:])
        if without_page_label(line)
    )
    stats = Counter()
    cleaned = []
    for page in raw:
        original = page.splitlines()
        kept = []
        seen = set()
        for line in original:
            normalized = unicodedata.normalize('NFKC', line).translate(str.maketrans('’“”–—', "'\"\"--"))
            stats['Text Normalization'] += normalized != line
            compact = ' '.join(normalized.split())
            stats['Whitespace Removal'] += compact != normalized or not compact
            if not compact:
                continue
            if re.fullmatch(r'(?:page\s+\d+(?:\s+of\s+\d+)?|\d+)', compact, flags=re.I):
                stats['Page Number Removal'] += 1
                continue
            if compact in edges[len(cleaned)][-2:]:
                stripped = without_page_label(compact)
                stats['Page Number Removal'] += stripped != compact
                compact = stripped
            if edge_counts[compact] > 1 and line in (edges[len(cleaned)][:1] + edges[len(cleaned)][-2:]):
                stats['Header and Footer Removal'] += 1
                continue
            if compact.casefold() in seen:
                stats['Duplicate Text Removal'] += 1
                continue
            kept.append(compact)
            seen.add(compact.casefold())
        text = ' '.join(kept)
        dehyphenated, changes = re.subn(r'(?<=\w)-\s+(?=[a-z])', '-', text)
        stats['Text Normalization'] += changes
        cleaned.append(dehyphenated)
    print(f'Characters before cleaning: {sum(map(len, raw))}')
    print(f'Characters after cleaning : {sum(map(len, cleaned))}')
    print('Method                      | Count')
    for key in ['Whitespace Removal', 'Header and Footer Removal', 'Page Number Removal', 'Duplicate Text Removal', 'Text Normalization']:
        print(f'{key:27} | {stats[key]}')
    print(f'--- Sample BEFORE (page 1, first 300 characters) ---\n{raw[0][:300]}')
    print(f'--- Sample AFTER (page 1, first 300 characters) ---\n{cleaned[0][:300]}')
    return cleaned


def chunk_pages(pages, encoder):
    block(3, 'CHUNK (SEMANTIC)')
    print('Method: Semantic Chunking using adjacent-sentence cosine similarity')
    print(f'Parameters: model={EMBEDDING}, similarity_threshold={THRESHOLD}, min_chars={MIN_CHARS}, max_chars={MAX_CHARS}, never across pages')
    chunks = {}
    for page, text in enumerate(pages, 1):
        if not text:
            continue
        units = [unit for sentence in sentences(text) for unit in split_long(sentence)]
        vectors = encoder.encode(units, normalize_embeddings=True)
        current = units[0]
        index = 0
        for i, unit in enumerate(units[1:], 1):
            similarity = float(vectors[i - 1] @ vectors[i])
            if len(current) + len(unit) + 1 > MAX_CHARS or (len(current) >= MIN_CHARS and similarity < THRESHOLD):
                chunks[f'p{page}_c{index:02d}'] = (page, current)
                current = unit
                index += 1
            else:
                current += ' ' + unit
        chunks[f'p{page}_c{index:02d}'] = (page, current)
    lengths = [len(text) for _, text in chunks.values()]
    if not lengths:
        raise ValueError('OCR did not produce any indexable text.')
    print(f'Number of chunks: {len(chunks)}')
    print(f'Chunk length (characters): min {min(lengths)} | avg {sum(lengths)/len(lengths):.0f} | max {max(lengths)}')
    for i, (key, (page, text)) in enumerate(list(chunks.items())[:2], 1):
        print(f'--- Sample chunk {i} ---\nid: {key} | metadata: page {page}\n{text}')
    return chunks


def split_long(sentence):
    while len(sentence) > MAX_CHARS:
        boundary = sentence.rfind(' ', 0, MAX_CHARS + 1)
        boundary = boundary if boundary > 0 else MAX_CHARS
        yield sentence[:boundary]
        sentence = sentence[boundary:].lstrip()
    if sentence:
        yield sentence


class Index:
    def __init__(self, chunks, encoder, path):
        self.encoder = encoder
        self.ids = list(chunks)
        bodies = [text for _, text in chunks.values()]
        self.bm25 = BM25Okapi([keywords(text) for text in bodies])
        block(4, 'EMBED')
        started = perf_counter()
        vectors = encoder.encode(bodies, normalize_embeddings=True)
        print(f'Model: {EMBEDDING} (SBERT)\nEmbedding dimension: {vectors.shape[1]}')
        print(f'Vectors created: {len(vectors)}\nTime taken: {perf_counter() - started:.2f} s')
        block(5, 'VECTOR STORE')
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.create_collection('hostel_handbook', configuration={'hnsw': {'space': 'cosine'}})
        self.collection.add(ids=self.ids, documents=bodies, embeddings=vectors.tolist(),
                            metadatas=[{'page': page} for page, _ in chunks.values()])
        print(f'Store: ChromaDB\nCollection / index name: {self.collection.name}')
        print(f'Vectors stored: {self.collection.count()}\nDistance metric: cosine')

    def retrieve(self, question, hybrid):
        vector = self.encoder.encode([question], normalize_embeddings=True).tolist()
        limit = min(len(self.ids), max(20, K) if hybrid else K)
        result = self.collection.query(query_embeddings=vector, n_results=limit, include=[])
        dense = {key: i for i, key in enumerate(result['ids'][0], 1)}
        sparse = {}
        if hybrid:
            scores = zip(self.ids, self.bm25.get_scores(keywords(question)))
            ranked = sorted(((key, score) for key, score in scores if score > 0), key=lambda pair: (-pair[1], pair[0]))
            sparse = {key: i for i, (key, _) in enumerate(ranked[:20], 1)}
        fused = {}
        for ranking in (dense, sparse):
            for key, rank in ranking.items():
                fused[key] = fused.get(key, 0.0) + 1 / (RRF_CONSTANT + rank)
        selected = sorted(fused, key=lambda key: (-fused[key], dense.get(key, sys.maxsize), key))[:K] if hybrid else list(dense)
        stored = self.collection.get(ids=selected, include=['documents', 'metadatas'])
        passages = dict(zip(stored['ids'], zip(stored['metadatas'], stored['documents'])))
        return [(key, passages[key][0]['page'], passages[key][1], dense.get(key), sparse.get(key), fused[key]) for key in selected]


class Answerer:
    def __init__(self, name, relevance):
        torch.set_num_threads(4)
        self.relevance = CrossEncoder(relevance)
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).eval()

    def answer(self, question, hits):
        evidence = [(page, unit) for _, page, text, *_ in hits for unit in sentences(text)]
        scores = self.relevance.predict([(question, unit) for _, unit in evidence], show_progress_bar=False)
        ranked = sorted(zip(scores, evidence), key=lambda item: -item[0])
        candidates = [item for score, item in ranked[:4] if score >= EVIDENCE_THRESHOLD]
        if not candidates:
            return REFUSAL, None
        choices = '\n'.join(f'{i}. {unit}' for i, (_, unit) in enumerate(candidates, 1))
        messages = [
            {'role': 'system', 'content': 'Choose the numbered source sentence that best answers the question. Reply with its number only.'},
            {'role': 'user', 'content': f'Question: {question}\n\nSource sentences:\n{choices}\n\nAnswer number:'},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = self.tokenizer(prompt, return_tensors='pt')
        option_tokens = [self.tokenizer.encode(str(i), add_special_tokens=False)[0]
                         for i in range(1, len(candidates) + 1)]
        with torch.inference_mode():
            logits = self.model(**batch, logits_to_keep=1).logits[0, -1]
        selection = int(logits[option_tokens].argmax())
        page, quote = candidates[selection]
        return f'{quote} [page {page}]', page


def show_answer(number, question, answer, page, hits):
    print(f'Q{number}: {question}\nA{number}: {answer}')
    print('Sources: ' + ', '.join(hit[0] for hit in hits))
    print(f'Refused: {"YES" if page is None else "NO"}\n----------')


def normalized(text):
    return ' '.join(terms(text))


def supports(text, fact):
    return normalized(fact) in normalized(text)


def evaluate(index, answerer, gold, destination):
    block(8, f'EVALUATION (K = {K})')
    labels = [(False, 'Naive RAG'), (True, 'Required (Hybrid)')]
    output = []
    summaries = []
    for hybrid, label in labels:
        print(f'\nPipeline: {label}\nID  | Hit@3 | RR   | Correctness | Faithfulness | Refused')
        rows = []
        for item in gold:
            started = perf_counter()
            question = item['question']
            hits = index.retrieve(question, hybrid)
            answer, page = answerer.answer(question, hits)
            gold_page = int(item['page']) if item['page'] else None
            refused = page is None
            facts = item['required_facts'].split('|') if gold_page else []
            rank = next((i for i, (_, p, text, *_) in enumerate(hits, 1)
                         if facts and p == gold_page and all(supports(text, fact) for fact in facts)), None)
            hit = int(rank is not None) if facts else None
            rr = (1 / rank if rank else 0.0) if facts else None
            correctness = sum(supports(answer, fact) for fact in facts) / len(facts) if facts else None
            quote = re.sub(r' \[page \d+\]$', '', answer)
            faith = None if refused else float(any(p == page and quote in sentences(text) for _, p, text, *_ in hits))
            row = dict(pipeline=label, id=item['id'], question=question, reference_answer=item['reference_answer'],
                       gold_page=gold_page, retrieved_ids='|'.join(h[0] for h in hits),
                       answer=answer, cited_page=page, hit_at_3=hit, reciprocal_rank=rr,
                       correctness=correctness, faithfulness=faith, refused=refused,
                       seconds=round(perf_counter() - started, 4))
            rows.append(row)
            print(f'{item["id"]:3} | {str(hit) if hit is not None else "-":5} | {fmt(rr):4} | {fmt(correctness):11} | {fmt(faith):12} | {"yes" if refused else "no"}')
        outside = [row for row in rows if row['gold_page'] is None]
        wrong = sum(row['refused'] for row in rows if row['gold_page'] is not None)
        refused_outside = sum(row['refused'] for row in outside)
        metrics = [average(rows, key) for key in ['hit_at_3', 'reciprocal_rank', 'correctness', 'faithfulness']]
        summaries.append((label, metrics, refused_outside, len(outside), wrong, average(rows, 'seconds')))
        output.extend(rows)
    print('\n---------- SUMMARY ----------')
    print('Pipeline           | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate')
    for label, metrics, refused, count, _, _ in summaries:
        hit, rr, correctness, faith = map(fmt, metrics)
        rate = fmt(refused / count if count else None)
        print(f'{label:18} | {hit:5} | {rr:4} | {correctness:11} | {faith:12} | {rate} ({refused} of {count})')
    print('Wrongly refused in-scope questions: ' + ' | '.join(f'{label} {wrong}' for label, _, _, _, wrong, _ in summaries))
    print('Average time per question: ' + ' | '.join(f'{label} {elapsed:.2f} s' for label, _, _, _, _, elapsed in summaries))
    with destination.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    print(f'Saved per-question results to {destination.name}')


def average(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return sum(values) / len(values) if values else None


def fmt(value):
    return '-' if value is None else f'{value:.2f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', type=Path, default=ROOT / 'data/hostel_handbook_scanned.pdf')
    parser.add_argument('--gold', type=Path, default=ROOT / 'data/golden_test_set.csv')
    parser.add_argument('--results', type=Path, default=ROOT / 'results.csv')
    parser.add_argument('--student', default='Student name / roll number pending')
    parser.add_argument('--embedding-model', default=EMBEDDING)
    parser.add_argument('--llm', default=LLM)
    parser.add_argument('--relevance-model', default=RELEVANCE)
    parser.add_argument('--ocr-js', type=Path, help='Path to Tesseract.js helper when the native executable is unavailable')
    parser.add_argument('--question', help='Fourth demo question')
    parser.add_argument('--interactive', action='store_true', help='Read the instructor question after the three demos')
    args = parser.parse_args()
    if not args.ocr_js and not shutil.which('tesseract'):
        parser.error('Install Tesseract or use --ocr-js tesseract.cjs.')
    ocr_command = ['node', str(args.ocr_js.resolve())] if args.ocr_js else ['tesseract']
    with args.gold.open(newline='', encoding='utf-8') as file:
        gold = list(csv.DictReader(file))
    demo = {row['id']: row['question'] for row in gold}
    started = perf_counter()
    block(0, 'RUN INFO')
    print(f'Student / team : {args.student}\nDocument       : {args.pdf.name}\nPython version : {sys.version.split()[0]}')
    print('Libraries      : ' + ', '.join(f'{name}=={version(name)}' for name in (
        'pypdfium2', 'pypdf', 'sentence-transformers', 'chromadb', 'rank-bm25', 'transformers', 'torch')))
    ocr = subprocess.check_output([*ocr_command, '--version'], text=True).splitlines()[0]
    llm_label = LLM if Path(args.llm).is_dir() and args.llm.endswith('/qwen') else args.llm
    print(f'OCR engine     : {ocr}\nLLM used       : {llm_label}\nRun started    : {datetime.now().astimezone().isoformat(timespec="seconds")}')
    cleaned = clean(extract(args.pdf, ocr_command))
    encoder = SentenceTransformer(args.embedding_model)
    chunks = chunk_pages(cleaned, encoder)
    with TemporaryDirectory(prefix='hostel-chroma-') as path:
        index = Index(chunks, encoder, path)
        question = demo['Q3']
        block(6, 'RETRIEVE (HYBRID SEARCH)')
        print(f'Question: {question}')
        print('Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score')
        for i, (key, page, _, dense, sparse, score) in enumerate(index.retrieve(question, True), 1):
            print(f'{i:4} | {key:8} | {page:4} | {str(dense or "-"):10} | {str(sparse or "-"):9} | {score:.4f}')
        answerer = Answerer(args.llm, args.relevance_model)
        block(7, 'ANSWERS')
        print(f'Evidence filter: {RELEVANCE}, threshold {EVIDENCE_THRESHOLD:.2f}')
        questions = [demo[key] for key in ('Q1', 'Q2', 'X1')]
        for i, question in enumerate(questions, 1):
            hits = index.retrieve(question, True)
            show_answer(i, question, *answerer.answer(question, hits), hits)
        extra = args.question
        if args.interactive and not extra:
            extra = input('Instructor question: ').strip()
        if extra:
            hits = index.retrieve(extra, True)
            show_answer(4, extra, *answerer.answer(extra, hits), hits)
        evaluate(index, answerer, gold, args.results)
    print(f'\n========== RUN COMPLETE: {perf_counter() - started:.1f} s ==========')


if __name__ == '__main__':
    main()
