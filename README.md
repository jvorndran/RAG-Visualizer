![Unravel Demo](docs/unravel_logo.png)

# Unravel: Visualize RAG Pipelines in Real-Time

[![PyPI version](https://img.shields.io/pypi/v/unravel-rag.svg)](https://pypi.org/project/unravel-rag/)
[![Python Version](https://img.shields.io/pypi/pyversions/unravel-rag.svg)](https://pypi.org/project/unravel-rag/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Downloads](https://img.shields.io/pypi/dm/unravel-rag.svg)](https://pypi.org/project/unravel-rag/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Unravel** is an interactive tool to **visualize RAG (Retrieval-Augmented Generation)** pipelines. It helps developers understand, debug, and optimize their RAG systems through real-time visual inspection of document parsing, chunking, embeddings, and retrieval steps.

## Overview

Unravel is designed for developers who want to **visualize RAG** workflows and experiment with different configurations locally. Whether you are testing new chunking strategies, comparing embedding models, or fine-tuning retrieval parameters, Unravel provides the visual clarity needed to build better RAG applications.

## Demo

[**Live Demo**](https://unravel-swdurxfrvrtv96vretcssx.streamlit.app/?step=chunks)

![Unravel Demo](docs/demo.gif)

## Installation

### From PyPI

```bash
# Using pip
pip install unravel

# Or using uv (faster)
uv pip install unravel
```

### From Source

```bash
git clone https://github.com/unravel/unravel.git
cd unravel

# Create virtual environment
uv venv

# Activate virtual environment
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# Install in editable mode
uv sync
```

### Development Dependencies

For contributing to the project, install development tools:

```bash
uv sync --all-extras
```

> **Note**: This project uses [uv](https://github.com/astral-sh/uv) for fast, reliable Python package management. Install uv: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows) or see [uv installation docs](https://github.com/astral-sh/uv#installation).

## Usage

Simply run the CLI command to launch the Streamlit app:

```bash
unravel
```

This opens the app in your browser at `http://localhost:8501`.

In **Upload**, choose **Paste text** to add a source without creating a file first. Choose **Plain text** or **Markdown** as the source format, then click **Add text** to replace the current document with a UTF-8 TXT or MD source. Markdown uses the existing Markdown parser and parsing controls. Blank submissions leave the current document unchanged. Whitespace and Unicode are preserved; changed text or format receives a distinct document identity so parsing caches cannot reuse an earlier paste. Then continue to **Chunks** to parse and split it as usual. Pasted text is available in local mode.

### LLM Setup

Unravel can use **hosted LLM providers** (API key) or a **local/self-hosted LLM** (OpenAI-compatible server).

Unravel only loads keys from `~/.unravel/.env` (Windows: `%USERPROFILE%\.unravel\.env`) and **never** stores them in session/config files.

#### Option A: Hosted providers (API keys)

**Recommended:** Start with **Groq** (`GROQ_API_KEY`) — it’s usually the fastest path to “it works”, and does **not** require adding a credit card to get started. Sign up at [groq.com](https://console.groq.com/keys).

1. Run `unravel` once to create `~/.unravel/`
2. Edit `~/.unravel/.env` and add one or more keys:

```bash
# OpenAI
OPENAI_API_KEY=sk-...

# Anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Google Gemini
GEMINI_API_KEY=...

# Groq
GROQ_API_KEY=...

# OpenRouter (access many models via one API)
OPENROUTER_API_KEY=...
```

3. Refresh the app and open **Sidebar → LLM Config** to choose:
   - **Provider**: OpenAI / Anthropic / Gemini / Groq / OpenRouter
   - **Model**: select from the list (or enter a model name for OpenRouter)

#### Option B: Local LLM (Ollama / LM Studio / any OpenAI-compatible server)

In **Sidebar → LLM Config**, choose **Provider: OpenAI-Compatible**. This routes requests to any server that implements the OpenAI Chat Completions API.

- **Ollama**
  - Install Ollama and pull a model:

```bash
ollama pull llama3.1
```

  - Base URL: `http://localhost:11434/v1`
  - Model name: `llama3.1` (or whatever you pulled)

- **LM Studio**
  - Start the local server in LM Studio
  - Base URL (common default): `http://localhost:1234/v1`
  - Model name: the model identifier LM Studio exposes (shown in its server UI)

**Note:** Local servers typically don’t require a real API key. Unravel will use a placeholder value when needed for compatibility.

### Running as a Python Module

```bash
uv run python -m unravel
```

## Features

The Text splitting step includes an **Explore chunk text** panel. Use **Exclude chunk text** to hide chunks containing a literal substring, such as a repeated header. Surrounding search whitespace is ignored; an empty exclusion hides nothing. It composes with the other filters, clears prepared downloads when changed, and records `excluded_text` in JSON exports. Search generated raw text with a literal substring. Matching ignores case by default; enable **Case-sensitive text matching** to preserve case in both search and exclusion, including Unicode characters. Neither mode normalizes Unicode forms. Changing this control clears both prepared downloads, JSON records `case_sensitive`, and a new generation restores the default. Narrow matches with inclusive **Minimum characters** and **Maximum characters** bounds. Counts use raw Unicode characters, including whitespace, rather than tokens; leave the maximum empty for no upper bound or set both bounds to zero to inspect empty chunks. Enable **Repeated text only** to inspect every occurrence of text appearing in multiple generated chunks, including the first copy. Repeats require exact raw-text equality, including case, whitespace, and empty text; this filter composes with text search and size bounds. Choose Original order, Shortest first, or Longest first to inspect chunks by raw character count; ties keep their original order. JSON downloads follow this order and record `sort_order`. Changing the order clears a prepared download. Inspect the full text, original chunk number, source offsets, and metadata of each match. Choose **Prepare JSON download**, then **Download matching chunks** to export matching full text, original numbers, offsets, and applied filters (including `repeated_text_only`) as versioned Unicode JSON. An empty search with default filters exports all chunks. Preparation runs only on request and is reused until the filters or generated chunks change. The download excludes arbitrary metadata and provider settings. These controls use existing chunks locally and leave the chunking, embedding, and retrieval pipeline unchanged.

Unravel guides you through a structured 5-step pipeline for building and testing RAG systems:

### Step 1: Document Upload 📄
Advanced multi-format document ingestion with file upload and URL scraping:
- 📁 **File Upload**: PDF, DOCX, PPTX, XLSX, HTML, Markdown, TXT, and Images (PNG, JPG, BMP, TIFF)
- 🌐 **URL Scraping**: Extract content from web pages with JavaScript rendering support
  - **Crawl Modes**: Single page scraping or multi-page crawling
  - **Discovery Methods**: Crawler (follows internal links), Sitemap, or Feeds (RSS/Atom)
  - **Extraction Modes**: Balanced, Favor Precision, or Favor Recall
  - **Output Formats**: Markdown, TXT, CSV, JSON, HTML, XML, XML-TEI
  - **Metadata Extraction**: Author, publication date, description, tags/categories, site name
  - **Advanced Options**: robots.txt compliance, language filtering, content options (links, images, tables, formatting)
- 🔍 **Advanced Parsing**: OCR support for scanned documents and images
- 🏗️ **Structure Preservation**: Intelligent table structure extraction and hierarchical layout understanding
- 🎯 **Content Filtering**: Selective extraction by element type (headers, footers, code blocks, etc.)
- ⚙️ **Configurable Processing**: Thread settings and OCR options for optimal performance


### Step 2: Chunk Visualization ✂️
Flexible text splitting with transparent, visual chunk inspection:
- 🔀 **Two Chunking Strategies**:
  - **Hierarchical Chunker**: One chunk per document element, preserving semantic structure
  - **Hybrid Chunker**: Token-aware splitting with configurable limits and overlap for consistency
- 🎚️ **Token-Aware Configuration**: Set maximum chunk size (default: 512 tokens) and overlap percentage
- 🏷️ **Rich Metadata**: Attach configurable metadata to each chunk (section hierarchy, element type, token count, heading text, page numbers)
- 🎴 **Visual Chunk Cards**: Display full text with section breadcrumbs, metadata badges, and overlap highlighting
- 👁️ **Context Preview**: Expandable previews showing how chunks overlap with neighbors for seamless retrieval

The chunk explorer's Element types control filters by reported metadata labels, such as table or code. Selecting several labels includes chunks with any selected label, including chunks that report multiple types. Leave it empty to include all chunks and those without element metadata. This filter composes with search, size bounds, repeated text, and sorting. JSON downloads record `element_types`; changing the selection clears a prepared download. Original chunk identities, metadata, and pipeline inputs stay intact.

Use **Neighboring chunks on each side** below the chunk selector to inspect boundaries around the selected chunk. Choose one to three neighbors on each side, or zero to show only the selected chunk. The preview follows original document order, includes neighbors hidden by search or filters, and shows their full text, original numbers and source offsets. It stops at the document edges. Downloads contain the matching selection; changing the neighbor count leaves prepared downloads intact. This local inspection makes no provider calls and resets when the chunk generation changes.

### Step 3: Embedding Explorer 🧭
Visualize and analyze your document embeddings:
- 🤖 **10+ Embedding Models**: Choose from sentence-transformers models (all-MiniLM, all-mpnet, paraphrase variants), multilingual, QA-optimized, and BGE embeddings
- ⚡ **Fast Startup**: Lazy model loading ensures snappy UI responsiveness
- 🚀 **GPU Acceleration**: Automatic CUDA detection and acceleration when available
- 📊 **3D UMAP Visualization**: Interactive 3D scatter plot showing embedding space with cluster analysis
- 🎨 **Color Coding Options**: Visualize by KMeans clustering to identify semantic groupings
- 🔴 **Outlier Detection**: Identify and analyze outlier chunks in the embedding space
- 🔬 **Detailed Inspection**: Hover over points to preview chunks, click to view full details
- 🔎 **Semantic Search**: Test similarity search within embeddings with visual query point projection

### Step 4: Query Testing 🔍
End-to-end RAG testing with multiple retrieval strategies:
- 🎯 **Three Retrieval Methods**:
  - **Dense (Qdrant)**: Vector similarity search using embeddings for semantic matching
  - **Sparse (BM25)**: Keyword-based search for exact term matching
  - **Hybrid**: Combines dense and sparse with configurable fusion methods (weighted sum or reciprocal rank fusion)
- 🔄 **Query Expansion**: Generate multiple query variations with LLM to improve retrieval coverage (Reciprocal Rank Fusion for result merging)
- ⚙️ **Retrieval Configuration**: Adjust Top K results and minimum similarity score thresholds (strategy-specific defaults)
- 📈 **Reranking (Optional)**: Cross-encoder reranking to re-score and improve retrieval relevance
- 🤖 **LLM Answer Generation**: Integrate OpenAI, Anthropic, or local models (Ollama, LM Studio) to generate answers from retrieved chunks
- 🎛️ **Flexible Configuration**: Customize temperature, max tokens, system prompts, and API keys
- 📋 **Detailed Results**: View ranked chunks with similarity scores, source locations, and generated answers with full transparency
- 🌐 **API Endpoint**: Expose the entire RAG pipeline as a REST API with streaming responses for programmatic access

### Step 5: Code Export 💾
Generate production-ready Python code capturing your exact configuration:
- 📝 **Complete Implementation Code**: Exports working Python snippets for parsing, chunking, embedding, retrieval, and reranking
- 🎯 **Exact Configuration Preservation**: Every parameter and choice is captured in the generated code
- 📦 **Dependencies Management**: Complete requirements.txt with all necessary libraries and pinned versions
- ✂️ **Copy-Paste Ready**: Integration-ready code for immediate deployment to your application
- ✨ **Supports All Features**: Includes code for parsing options, chunking strategies, embedding models, retrieval methods, and LLM configuration

## Storage

All data is stored locally in `~/.unravel/`:

```
~/.unravel/
├── documents/          # Uploaded raw documents
├── chunks/             # Processed chunk data
├── embeddings/         # Cached embeddings
├── indices/            # Vector indices (Qdrant storage)
├── session_state.json  # UI state persistence
├── llm_config.json     # LLM configuration
└── rag_config.json     # RAG pipeline settings
```

No data is transmitted to external servers except when using LLM APIs for query generation.

## Development

### Setup

```bash
# Clone the repository
git clone https://github.com/unravel/unravel.git
cd unravel

# Create virtual environment
uv venv

# Activate virtual environment (Windows)
.venv\Scripts\activate
# Or macOS/Linux: source .venv/bin/activate

# Install in development mode with all dependencies
uv sync --all-extras
```

### Running Tests

```bash
uv run pytest
```

### Code Formatting

```bash
uv run black unravel
uv run ruff check unravel
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Guidelines

See [CLAUDE.md](CLAUDE.md) for coding standards and development philosophy.

## License

MIT License - see LICENSE file for details.


## Compare retrieved context

Use **Find in retrieved context** in the Query step to search this run's chunk text with case-insensitive substring matching. The count shows how many cards match, and each card retains its original retrieval rank and scores. With default rank bounds, clearing the search restores every card. This inspection control runs locally; the generated answer and pinned comparison retain all retrieved chunks.

First displayed rank and Last displayed rank narrow the cards to an inclusive retrieval-rank window and compose with text search. Leave the last rank empty for no upper bound; the first rank defaults to one. Reversed bounds show an error until corrected. Cards keep their original ranks and scores, and a window beyond the available results shows no matches. These controls leave answers, pinned snapshots, and complete experiment downloads unchanged.

Select **Download visible context as text** to save the matching cards as a UTF-8 text file with their original retrieval ranks and chunk indices. The download preserves full raw chunk text, including whitespace and Unicode, and follows the current search and rank window. It excludes scores and arbitrary metadata. Clear the filters to include every retrieved chunk; empty or invalid selections have no text download. Export uses the captured results without another provider call.

After asking a query, open **Compare retrieval runs** in the Query step and select **Pin current run as baseline**. Change the query, retrieval strategy, top k, minimum score, or reranking settings, then click **Ask** again. The table shows retained, added, and removed chunks with both ranks and scores; a positive rank change means the chunk moved up. Scores remain on their original scales and should not be compared numerically across retrievers or rerankers.

The pinned snapshot stays unchanged until replaced or cleared and lasts for the browser session. Comparison uses already retrieved results and makes no extra embedding, retrieval, or model calls. Chunk identity combines its index and full text, so replacing document content cannot silently match a different chunk with the same index.

Use **Show changes** to focus on added, removed, or retained chunks. Select **Moved up**, **Moved down**, or **Same rank** to inspect rank movement among chunks present in both runs; added and removed chunks are excluded from these rank filters. Use **Find in comparison text** to search their full text with case-insensitive literal matching. **Minimum rank movement** sets an inclusive absolute change in rank positions. Positive values include only retained chunks that moved at least that far in either direction; zero includes added, removed and unchanged chunks. These controls compose with ordering and the visible text download and preserve original ranks. Overall change counts, pinned snapshots, generated answers and complete experiment downloads stay unchanged. Clear the search, set minimum movement to zero and select **All changes** to restore the full comparison.

Select **Download retrieval experiment** in the Query step to save a JSON snapshot of the executed query, retrieval settings, full chunk text, ranks and scores. If a baseline is pinned, the download also contains its full snapshot and the comparison table. Empty-result runs can be exported. The versioned document uses JSON `null` for non-finite measurements and excludes provider configuration and arbitrary metadata; it includes the retrieved document text. Export uses only captured results and makes no additional provider calls.

Use **Top ranks in either run** to focus on chunks that reached a chosen rank or better in the baseline or current run. For example, 3 keeps the union of both top-three lists, including chunks removed from the current run. Zero restores all ranks. This filter combines with change type, movement, search and ordering, and applies to the inspector and visible text/JSON downloads. Original ranks, overall counts, complete snapshots and answers stay unchanged.

In **Explore chunk text**, set **First chunk number** and **Last chunk number** to inspect an inclusive range of original chunks. Leave the last number empty to continue through the document end. The range combines with text, size and metadata filters before deduplication and sorting. JSON and text downloads follow that selection; neighbor previews can still show chunks outside the range. Reversed ranges hide inspection and downloads until corrected.

Select **Show context size profile** to compare cumulative raw text at every retrieval depth. The table reports Unicode character counts, UTF-8 byte counts and the character difference (current minus baseline). Whitespace and repeated text in separate chunks count in full; shorter runs contribute their available context. Sizes exclude prompt instructions and separators, and do not estimate tokens. This profile uses both complete snapshots regardless of comparison filters. Select **Download context size profile as JSON** to save the full profile with both executed query labels and retrieval strategies. The versioned file uses snake_case fields, includes raw character and UTF-8 byte measurements at every depth, and omits chunk text, scores and arbitrary metadata. It remains available when comparison filters hide all rows.

Use **Minimum characters** and **Maximum characters** to narrow comparison rows by full raw Unicode text length, including whitespace and removed baseline text. Bounds are inclusive; zero maximum leaves the upper bound open. The inspector and both visible comparison downloads use these bounds. Snapshots, overall change counts and full-run profiles stay complete. A reversed range shows a warning and no matching rows.

Select **Show rank overlap profile** to compare the first N chunks from each run at every retrieval depth. The profile shows each prefix size, shared chunks, their union and Jaccard overlap (shared divided by union, as a percentage). Shorter runs contribute their available chunks. Identity uses the original index and full text, so changed text counts as different context; scores do not affect overlap. The profile always uses both complete snapshots, regardless of the table filters below. Select **Download rank overlap profile as JSON** to save these full-run measurements with both query labels and retrieval strategies. The versioned file records each depth, prefix counts, shared and union counts, and Jaccard overlap percentage. It omits chunk text and scores and remains available when comparison filters hide every row.

Use **Order comparison chunks** to sort by baseline rank, largest absolute rank movement, or full text length. Length includes whitespace and uses the pinned text for removed chunks. Added chunks sort last in baseline order, and chunks without a rank change sort last in movement order. Ties keep their current retrieval order. The table, inspector, and visible text download follow the selected order. Ranks and the complete experiment JSON retain the original retrieval order.

Use **Inspect full chunk text** below the comparison table to read beyond an excerpt. Added and retained chunks show the current run's complete text; removed chunks show the pinned baseline's text, even when the current run returns no chunks. The selector includes each chunk's change type and original ranks.

Use the chunk explorer's Sections control to inspect chunks under reported section headings. It matches any selected heading in `section_hierarchy`, with legacy Markdown `Header 1` through `Header 6` fields used when the hierarchy is absent. Empty selection includes all chunks; an active selection excludes chunks without a matching heading. Sections compose with the existing filters and sorting. JSON downloads record `sections`, and changing the selection clears a prepared download. Original chunk numbers, offsets, metadata, and pipeline inputs remain unchanged.

Use **Exclude sections** to hide chunks under any selected heading, such as legal notices or appendices. Labels match exactly anywhere in the reported hierarchy or legacy Markdown headers. Chunks without headings remain eligible. Exclusions intersect with other filters before deduplication and sorting, and apply to JSON, JSONL and text downloads. JSON records `excluded_sections`. Changing exclusions clears prepared downloads; a new chunk generation resets the selection.

Use the chunk explorer's Source pages control to inspect chunks from selected document pages. It reads Docling's `page_no` values, including multi-page lists, with `page_number` and `page` as fallbacks when the preceding field is absent. Only positive integer page numbers are listed. A chunk matches any selected page; leaving the selection empty includes chunks without page metadata. Pages compose with the other filters and sorting, appear as `pages` in JSON downloads, and clear a prepared download when changed. Chunk numbers, text, offsets and pipeline inputs stay unchanged.

After preparing a chunk download, choose **Download matching chunks as text** for a UTF-8 text bundle. It follows the current filters and sort order and keeps the original chunk numbers, full text, whitespace, and Unicode. Offsets and applied filters remain available in the JSON download. Both downloads clear when the filters or generated chunks change.

Select **Download visible comparison as text** below the comparison table to save full raw chunk text in the visible filtered order. The UTF-8 file includes baseline/current queries, change types, original chunk indices and ranks, including removed baseline text. Empty selections have no download button. The complete experiment JSON remains available separately. This download uses captured context and makes no provider request.

Use **Order displayed context** in the Query step to put the shortest or longest chunk text first. Character counts include whitespace and Unicode characters. Ordering follows the search and original-rank window; ties keep retrieval order. Cards and the visible text download follow the selected order while preserving original ranks. Generated answers, pinned snapshots and complete experiment exports retain the full retrieval order.

The chunk explorer's **One chunk per exact text** control keeps the first matching occurrence in original document order for each raw text. Case, whitespace, Unicode, and empty text remain distinct under exact equality. It applies after the other filters and before sorting, so a page filter can select a later occurrence. JSON and text downloads follow the same selection and retain original chunk numbers and offsets. Changing the control clears both prepared downloads. Generated chunks, retrieval, and neighbor previews remain unchanged.

Select **Download visible comparison as JSON** to analyze the filtered comparison outside the app. The versioned document contains only the visible rows in their selected order, with full raw text, original chunk indices, change types, both ranks and scores, query strings, and active filters. Removed rows use baseline text. Non-finite scores become JSON `null`; zero scores and Unicode text are preserved. Empty selections have no download button. The complete retrieval experiment export keeps both full snapshots. Both exports use captured results without provider calls.

Use **Download visible context as JSON** in the Query step to save the displayed retrieval cards in their current order. The file includes the executed query, active search and rank filters, full raw text, original ranks and chunk indices, retrieval scores and original scores. Non-finite scores become JSON `null`. Arbitrary chunk metadata is excluded. Search, rank windows and ordering affect this download; the complete experiment export, pinned comparison and generated answer retain the full run. Empty or reversed rank selections hide the download. Preparing it makes no provider request.

Select **Show context budget comparison** to compare how much ranked context fits within a **Character budget**. Each run includes whole chunks in retrieval order and stops at the first chunk that exceeds the budget. Chunks are never skipped or truncated; zero permits only leading empty chunks. The table shows included and excluded chunks, used and remaining characters, and the size of the next excluded chunk. Counts use raw Unicode characters, including whitespace, and exclude prompt instructions and separators. This simulation uses both complete snapshots regardless of comparison filters. It does not estimate tokens or change retrieval or generated answers.

Select **Download context budget as JSON** to save the current character budget and both complete runs' measurements with their executed query labels and strategies. The versioned file uses snake_case fields and includes the whole-chunk prefix rule. It omits chunk text, scores and arbitrary metadata, and remains available when comparison filters hide every row.

Select **Show context redundancy comparison** to compare exact full-text repetition in the complete baseline and current snapshots. The table reports chunk counts, distinct texts, copies after the first occurrence, total characters and characters in those excess copies. Text equality ignores chunk indices and scores but preserves case, whitespace and Unicode form. Empty texts can count as repeated chunks with zero repeated characters. Counts use raw Unicode characters; they do not measure partial overlaps, semantic similarity or token usage. Comparison filters do not affect these measurements, and retrieval and generated answers stay unchanged. Select **Inspect repeated text groups** to locate each duplicate group in both complete runs. The table shows exact text, all retrieval ranks and chunk IDs, total copies and characters in excess copies. Groups follow first-occurrence order within each run and ignore comparison filters. Empty texts may form a group with zero repeated characters. Use **Download context redundancy as JSON** to save both complete runs’ counts with query labels, strategies and exact-text measurement definitions. The export excludes raw context, scores and arbitrary metadata.

Use **Exclude comparison text** to hide chunks containing a literal substring, including removed baseline context. Matching trims the input and ignores case with Unicode case folding; punctuation has no special meaning. It combines with **Find in comparison text**, change and rank filters, character bounds and ordering. The inspector and both visible downloads use the filtered rows; the JSON records the normalized value in `filters.exclude_text`. Blank input disables exclusion. Full snapshots, overall change counts, retrieval and generated answers stay unchanged. Clear both text fields to restore rows hidden by text filters.

In **Compare retrieval runs**, enable **Show phrase coverage comparison** and enter one phrase per line to compare matching chunk counts and the first retrieval rank containing each phrase. Matching uses case-folded literal substrings within each chunk; repeated occurrences in one chunk count once. Blank lines and duplicate case-folded phrases are ignored, preserving the first spelling. Punctuation and Unicode form remain significant. Chunk change is current minus baseline. First ranks start at one and follow each snapshot's retrieval order, regardless of chunk index or score. First rank change is baseline minus current, so a positive value means the phrase appears earlier. A phrase absent from a run has no first rank; rank change is unavailable unless both runs match. Both complete snapshots are used, including zero matches and an empty current run, regardless of visible comparison filters. This diagnostic measures text presence, not semantic coverage or answer quality; retrieval and generation stay unchanged.

In the phrase coverage comparison, use **Download phrase coverage as JSON** to save both complete runs' matching chunk counts, first ranks and changes, with query labels and strategies. The versioned `full_phrase_coverage` export includes the trimmed, deduplicated phrases in input order; missing ranks are JSON `null`. It follows the same case-folded literal matching as the table and is independent of visible comparison filters. Blank input exports an empty phrase list. Raw chunk text, scores and arbitrary metadata are excluded. These measurements describe text presence, not semantic coverage or answer quality.

In the phrase coverage comparison, enable **Show phrase coverage by depth** to see how many distinct requested phrases appear in each run's first N chunks. The table shows covered phrases in each run, shared phrases, and phrases gained or lost at that depth. Unmatched phrases remain in the total; duplicate phrases count once. Shorter runs contribute all available chunks. Matching uses the phrase table's case-folded literal rules, independently of visible comparison filters. These counts describe text presence, not semantic coverage or answer quality.

Use **Download phrase coverage by depth as JSON** beneath that table to save every depth's coverage counts with both query labels and retrieval strategies. The versioned `full_phrase_coverage_profile` file includes the trimmed, deduplicated phrase list in input order and its total, including unmatched phrases. Each profile row uses snake_case fields for depth, total phrases, baseline/current coverage, shared coverage, gained and lost. Blank phrase input or two empty snapshots produce an empty profile; requested phrases remain listed when both snapshots are empty. Visible filters do not change the export. The file includes your phrases but excludes raw chunk text, scores and arbitrary metadata.

In the phrase coverage comparison, enable **Inspect phrase matches** and choose a phrase to see its complete matching chunks in both runs. The table preserves raw text, chunk IDs and one-based retrieval ranks, with baseline matches followed by current matches. It uses the same case-insensitive literal matching as the coverage counts, counts each chunk once, and ignores visible comparison filters. Blank lines and duplicate phrases are omitted from the selector. Unmatched phrases remain selectable. Editing the phrase list refreshes the selection when needed. This view inspects retrieved evidence without changing retrieval, answers or exports.

In **Chunk diagnostics**, enable **Compare with another chunk** to inspect two generated chunks side by side, with their original numbers, raw text and metadata. The second selection includes chunks outside the character threshold. Enable **Show line differences** for a unified diff that preserves case, spaces and final newlines. Comparison leaves generated chunks and the pipeline unchanged.

Enable **Inspect adjacent chunk overlap** to measure the longest exact suffix/prefix text match at every boundary in the complete generated order, including chunks outside the character threshold. Select a boundary to inspect the shared raw text. Matching preserves case, whitespace and Unicode form; empty chunks and unmatched boundaries report zero. These text matches do not prove shared source positions or measure the chunker's configured overlap. Inspection leaves chunks, retrieval and generation unchanged.

In Chunk diagnostics, use **Download visible diagnostics as JSON** to save a versioned snapshot of the rows matching the current character threshold. The file records the total generated chunk count, matching count, and inclusive minimum/maximum character filters; an inactive bound is JSON `null`. Each row keeps its original chunk number, raw character and whitespace-delimited word counts, first exact duplicate reference, and source start/end indexes. First copies have a null `duplicate_of`; unknown source indexes remain `-1`, and zero counts are preserved. A threshold with no matches exports an empty list with the selected filters. The snapshot refreshes when chunks or filters change and excludes raw text and metadata.

In Explore chunk text, use **Minimum words** and **Maximum words** for inclusive whitespace-delimited word bounds. A blank maximum has no upper bound; a maximum of zero selects empty or whitespace-only text. Hyphenated text without whitespace counts as one word. These counts are independent of model tokens. The bounds intersect with text, character, chunk-number and metadata filters before deduplication and sorting. Reversed bounds show an error. Changing either bound invalidates prepared JSON and text downloads; the JSON records `min_words` and `max_words`. New chunk generations reset the controls. Original chunk numbers, raw text and generated chunks stay unchanged.

Use **Minimum lines** and **Maximum lines** to find single-line or multiline chunks in Explore chunk text. Bounds are inclusive and use Python `str.splitlines()`, including CRLF, CR and Unicode line separators. Empty text has zero lines; a trailing line break adds no extra line. A blank maximum has no upper bound. Line bounds combine with the other filters before deduplication and sorting. Reversed bounds show an error. Changing either bound clears prepared JSON and text downloads; JSON records `min_lines` and `max_lines`. A new generation resets both controls.

In Chunk diagnostics, enable **Show size distribution** to see all generated chunks grouped into up to 5, 10 or 20 equal-width character ranges. Ranges start at zero and include both endpoints; zero-count ranges stay visible. Small sizes may need fewer buckets. Hover over a bar for its range and chunk count. The chart includes empty chunks and uses raw Unicode character counts, including whitespace and markup. The character threshold below it does not filter the chart. Changing chunks or the bucket count refreshes the distribution.

In Chunk diagnostics, enable **Inspect exact repeat groups** to locate identical generated chunk texts. Groups follow first-occurrence order and show every original chunk number, copy count and raw character count. Select a group to inspect its text. Matching preserves case, whitespace and Unicode form, including repeated empty text. The inspector covers the complete generated set independently of character thresholds and refreshes when chunks change.

In Explore chunk text, enable **Compare selected chunk with source text** to inspect the parsed source at the selected chunk's reported offsets. The range uses zero-based character positions with the end excluded. Invalid or out-of-range offsets show a warning. Exact matches are identified; for differing text, **Show source line differences** displays a unified diff. The chunker may normalize text or report approximate positions, so a difference alone does not identify a chunking error. Source inspection leaves prepared downloads and pipeline data unchanged.

In Explore chunk text, set **Search text matching** to **All terms** to require every whitespace-delimited term, or **Any term** to require at least one. Terms match literal substrings in any order; **Literal phrase** remains the default. Case matching follows the case-sensitive control; exclusion remains a single literal substring. An empty search matches all chunks. The mode combines with the other filters, is recorded as `all_search_terms` and `any_search_terms` in JSON, and changing it clears prepared downloads.

In Explore chunk text, choose **Fewest words first**, **Most words first**, **Fewest lines first** or **Most lines first** to inspect chunks by word or line count. Words use whitespace splitting; lines use Python `splitlines`, so empty text has zero lines and a trailing line break adds no extra line. Ties keep original chunk order. Filters apply before sorting, and both downloads use the selected order with original chunk numbers and text.

In Explore chunk text, choose **Most repeated first** to find recurring boilerplate, or **Least repeated first** to inspect uncommon text. Frequency counts exact raw text across the full generated chunk list, including case, whitespace and empty text, before filters or deduplication. Ties keep original chunk order. Inspection and both downloads use the selected order with original chunk numbers, text and offsets.

While comparing a selected chunk with source text, set **Source context characters on each side** to inspect up to 1,000 raw characters before and after its reported slice. Each preview shows its zero-based, end-excluded source range. Context stops at the document boundaries; a value of zero hides it. The previews follow the selected chunk and leave its source slice, line diff, generated chunks and prepared downloads unchanged. A new generation resets the context size.

In Explore chunk text, choose **Earliest source position first** or **Latest source position first** to inspect chunks by their reported start offset. Non-negative integer spans with an end at or after the start are sortable; invalid spans appear last in both directions. Ties keep original chunk order. Filters and deduplication run first, and both downloads follow the selected order. Offsets remain as reported and are not checked against source length by this ordering.

Use **Minimum source start** and **Maximum source start** to inspect chunks starting within an inclusive range of reported zero-based character offsets. Leave either field empty for no bound. An active bound excludes invalid, negative or reversed integer spans; zero-length spans are allowed. The bounds use the reported start without checking source length or testing overlap with the range. They combine with other filters before deduplication and sorting. Reversed bounds show an error. Changing a bound clears prepared downloads; JSON records `min_source_start` and `max_source_start`, and a new generation resets both fields.

In Explore chunk text, enable **Match whole words** to require no adjacent Unicode alphanumeric character or underscore around a search phrase or each search term in the original text. For example, `cat` matches `cat!` and excludes `catapult` and `cat_1`. Search text stays literal; case matching follows the existing control, with no Unicode normalization. Exclusion remains a substring. The control works with all three search modes, resets for a new generation, clears prepared downloads when changed, and records `whole_words` in JSON.

Use **Download matching chunks as JSONL** after preparing a download in Explore chunk text to save one JSON record per matching chunk in the selected order. Each line includes `schema_version: 1`, the document name, original chunk number, full raw text and reported start/end offsets. Newlines inside text are escaped so each record occupies one line. Metadata and pipeline configuration are excluded. Changing filters or generating new chunks clears the prepared file.

In Explore chunk text, select **Text ascending** or **Text descending** to group chunks by their raw text. Ordering compares Unicode characters, preserves case and whitespace, and keeps original order for identical texts in either direction. Filters and optional deduplication apply first. Inspection and JSON, JSONL and text downloads use this order while retaining original chunk numbers and offsets. Changing the order clears prepared downloads; a new generation restores Original order.

Use **Minimum source end** and **Maximum source end** to filter reported end-exclusive character offsets with inclusive bounds. Invalid, negative or reversed integer spans fail an active bound; zero-length spans remain eligible. Bounds combine with source-start and other filters without checking source length. Reversed bounds show an error. JSON records `min_source_end` and `max_source_end`.

Use **Exclude element types** to hide chunks with any selected reported type, including mixed-type chunks. Chunks without valid type metadata remain eligible. Exclusions intersect with other filters before deduplication and sorting; JSON records `excluded_element_types`. Both controls clear prepared JSON, JSONL and text downloads when changed and reset for a new generation.
