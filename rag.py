"""Production-grade website RAG.

Fetch side: crawl4ai's AsyncWebCrawler does a same-domain, breadth-first
deep crawl of the *entire* site starting from a seed URL (default up to
RAG_MAX_DEPTH=10 link-hops deep, bounded by RAG_MAX_PAGES so a large site
can't run away), rendering each page with a real browser (Playwright/
Chromium) so JS-driven sites still yield readable content.

Index side: LlamaIndex chunks every crawled page (SentenceSplitter),
embeds each chunk with a local, offline HuggingFace embedding model (no
API key / network call needed at query time), and builds a vector index.
The index is persisted to disk under kb_cache/<kb_id>/ (kb_id = sha1 of
the seed URL), so reconnecting with the same URL reuses it instead of
re-crawling the whole site.

Shared by web_server.py (crawl+index, on the /scrape and /token endpoints)
and agent.py (retrieval, inside Agent.on_user_turn_completed).
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import socket
import time
from urllib.parse import urlparse

logger = logging.getLogger("rag")

KB_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb_cache")

# All tunable via .env so a deploy can trade crawl thoroughness for time/
# resource cost without a code change.
DEFAULT_MAX_DEPTH = int(os.environ.get("RAG_MAX_DEPTH", "10"))
DEFAULT_MAX_PAGES = int(os.environ.get("RAG_MAX_PAGES", "150"))
CRAWL_TIMEOUT_S = float(os.environ.get("RAG_CRAWL_TIMEOUT", "900"))
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "80"))
# Small (~130MB), CPU-friendly, offline sentence-embedding model -- keeps
# retrieval fully local like the rest of this project (no embeddings API
# call, so it works even when LLM_PROVIDER=local / no internet).
EMBED_MODEL_NAME = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
MIN_RETRIEVAL_SCORE = float(os.environ.get("RAG_MIN_SCORE", "0.15"))


class SsrfBlocked(ValueError):
    pass


def _assert_public_host(url: str) -> None:
    """Reject URLs that resolve to loopback/private/link-local/reserved IPs
    (this includes 169.254.169.254, the cloud metadata address on AWS/GCP/
    Azure/etc) before crawling touches them. Scraping is reachable from the
    web UI, so without this a user could point it at internal services or
    the VPS's own metadata endpoint (SSRF). The deep crawl itself is also
    domain-locked to this same host (see _crawl_site), so no page it
    discovers can pivot the crawl to a different, unvalidated host."""
    host = urlparse(url).hostname
    if not host:
        raise SsrfBlocked("url has no host")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise SsrfBlocked(f"could not resolve host: {e}") from e
    for family, _, _, _, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise SsrfBlocked(f"url resolves to a non-public address ({ip})")


def kb_id_for(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def _kb_dir(kb_id: str) -> str:
    return os.path.join(KB_CACHE_DIR, kb_id)


def _meta_path(kb_id: str) -> str:
    return os.path.join(_kb_dir(kb_id), "kb_meta.json")


_embed_model = None


def _get_embed_model():
    """Lazily construct (and cache) the local embedding model -- loading it
    is a real cost (model weights from disk/HF cache), so do it once per
    process, not once per request."""
    global _embed_model
    if _embed_model is None:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        logger.info("RAG: loading embedding model %s", EMBED_MODEL_NAME)
        _embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    return _embed_model


def _extract_page_text(result) -> str:
    """crawl4ai's CrawlResult.markdown is a MarkdownGenerationResult object
    on current versions (.raw_markdown) but a plain string on some older
    ones -- handle both rather than assuming."""
    md = getattr(result, "markdown", None)
    text = getattr(md, "raw_markdown", None)
    if text is None:
        text = md if isinstance(md, str) else ""
    return (text or "").strip()


async def _crawl_site(url: str, max_depth: int, max_pages: int) -> list[dict]:
    """BFS-crawl `url` and every same-domain page reachable within
    `max_depth` hops, up to `max_pages` total, using a real browser so
    JS-rendered sites are captured too. Returns [{"url", "text"}, ...]."""
    from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
    from crawl4ai.deep_crawling import BFSDeepCrawlStrategy
    from crawl4ai.deep_crawling.filters import DomainFilter, FilterChain

    domain = urlparse(url).hostname
    strategy = BFSDeepCrawlStrategy(
        max_depth=max_depth,
        max_pages=max_pages,
        include_external=False,
        filter_chain=FilterChain([DomainFilter(allowed_domains=[domain])]),
    )
    config = CrawlerRunConfig(
        deep_crawl_strategy=strategy,
        word_count_threshold=20,
        excluded_tags=["nav", "footer", "header", "script", "style", "noscript"],
        exclude_external_links=True,
        verbose=False,
    )

    pages: list[dict] = []
    seen_urls: set[str] = set()
    async with AsyncWebCrawler() as crawler:
        results = await crawler.arun(url, config=config)
        for result in results:
            if not getattr(result, "success", False):
                logger.warning(
                    "RAG crawl: skipping %s (%s)",
                    getattr(result, "url", "?"),
                    getattr(result, "error_message", "unknown error"),
                )
                continue
            # The deep-crawl strategy can revisit a URL reached via more than
            # one link path (e.g. the seed page linked from its own nav) --
            # dedupe so it isn't embedded/indexed twice.
            if result.url in seen_urls:
                continue
            seen_urls.add(result.url)
            text = _extract_page_text(result)
            if len(text) < 40:
                continue
            pages.append({"url": result.url, "text": text})
    return pages


def build_knowledge_base(
    url: str,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_pages: int = DEFAULT_MAX_PAGES,
    force: bool = False,
) -> dict:
    """Crawl an entire site (BFS, same-domain, up to `max_depth` hops /
    `max_pages` pages) and build a persisted LlamaIndex vector index over
    its content. Cached to disk under kb_cache/<kb_id>/ keyed by the seed
    URL, so reconnecting with the same URL reuses the existing index
    instead of re-crawling the whole site."""
    kb_id = kb_id_for(url)
    if not force and os.path.isfile(_meta_path(kb_id)):
        with open(_meta_path(kb_id)) as f:
            return json.load(f)

    _assert_public_host(url)
    max_depth = max(0, min(max_depth, DEFAULT_MAX_DEPTH))

    try:
        pages = asyncio.run(
            asyncio.wait_for(_crawl_site(url, max_depth, max_pages), timeout=CRAWL_TIMEOUT_S)
        )
    except asyncio.TimeoutError as e:
        raise ValueError(
            f"crawl exceeded {CRAWL_TIMEOUT_S:.0f}s budget -- site may be too large; "
            "try a smaller max_depth"
        ) from e
    if not pages:
        raise ValueError("no readable text content found while crawling that site")

    from llama_index.core import Document, Settings, VectorStoreIndex
    from llama_index.core.node_parser import SentenceSplitter

    Settings.embed_model = _get_embed_model()
    Settings.node_parser = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    documents = [Document(text=p["text"], metadata={"source_url": p["url"]}) for p in pages]
    index = VectorStoreIndex.from_documents(documents, show_progress=False)

    kb_dir = _kb_dir(kb_id)
    os.makedirs(kb_dir, exist_ok=True)
    index.storage_context.persist(persist_dir=kb_dir)

    data = {
        "url": url,
        "kb_id": kb_id,
        "num_pages": len(pages),
        "pages": [p["url"] for p in pages],
        "max_depth": max_depth,
        "scraped_at": time.time(),
    }
    with open(_meta_path(kb_id), "w") as f:
        json.dump(data, f)
    logger.info("RAG: indexed %d page(s) from %s (kb_id=%s)", len(pages), url, kb_id)
    return data


def load_kb(kb_id: str) -> dict | None:
    """Metadata only (url, page count/list) -- use LlamaIndexKB(kb_id) to
    actually load the vector index for retrieval."""
    if not os.path.isfile(_meta_path(kb_id)):
        return None
    with open(_meta_path(kb_id)) as f:
        return json.load(f)


class LlamaIndexKB:
    """Loads a persisted LlamaIndex vector index for a kb_id and retrieves
    the top-k most relevant, source-attributed chunks for a query."""

    def __init__(self, kb_id: str) -> None:
        from llama_index.core import Settings, StorageContext, load_index_from_storage

        Settings.embed_model = _get_embed_model()
        storage_context = StorageContext.from_defaults(persist_dir=_kb_dir(kb_id))
        self._index = load_index_from_storage(storage_context)

    def query(self, text: str, k: int = 3, min_score: float = MIN_RETRIEVAL_SCORE) -> list[str]:
        if not text.strip():
            return []
        retriever = self._index.as_retriever(similarity_top_k=k)
        nodes = retriever.retrieve(text)
        out = []
        for node in nodes:
            score = node.score if node.score is not None else 1.0
            if score < min_score:
                continue
            src = node.node.metadata.get("source_url", "")
            content = node.node.get_content().strip()
            out.append(f"[source: {src}]\n{content}" if src else content)
        return out
