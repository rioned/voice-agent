"""Verifies the real RAG code path end to end (no audio/STT involved):
  1. rag.build_knowledge_base() -- crawl4ai deep crawl + LlamaIndex vector
     index -- against a live site (or the persisted index from a prior run)
  2. rag.LlamaIndexKB retrieval quality on that real content
  3. agent.Assistant.on_user_turn_completed() -- the ACTUAL hook agent.py
     registers with livekit-agents -- correctly injects the retrieved
     chunks into the chat context for a realistic user question.
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from livekit.agents import llm

import rag
import agent as agent_mod

URL = "https://en.wikipedia.org/wiki/Kali_Linux"
QUESTION = "Who develops Kali Linux and what is it used for?"


async def main(kb: dict, index: "rag.LlamaIndexKB") -> None:
    print("\n=== 3) Assistant.on_user_turn_completed (real agent.py code) ===")
    assistant = agent_mod.Assistant(
        instructions="test", rag_index=index, kb_url=kb["url"]
    )
    turn_ctx = llm.ChatContext()
    turn_ctx.add_message(role="system", content="You are a helpful assistant.")
    new_message = llm.ChatMessage(role="user", content=[QUESTION])

    await assistant.on_user_turn_completed(turn_ctx, new_message)

    items = turn_ctx.items
    injected = [
        it for it in items if getattr(it, "role", None) == "system" and "Reference material" in (it.text_content or "")
    ]
    assert injected, "on_user_turn_completed did not inject a reference-material system message"
    print("injected system message:")
    print(injected[0].text_content[:400])
    print("\n=== ALL RAG WIRING CHECKS PASSED ===")


if __name__ == "__main__":
    # build_knowledge_base() calls asyncio.run() internally (mirroring how
    # web_server.py's plain-threaded HTTP handler calls it -- no event loop
    # already running), so it must be invoked here at plain sync scope, not
    # from inside an async function, or asyncio.run() will nest and fail.
    print("=== 1) crawl + index (depth 0 -- single page is enough for this smoke test) ===")
    _kb = rag.build_knowledge_base(URL, max_depth=0)
    print(f"kb_id={_kb['kb_id']} pages={_kb['num_pages']}")

    print("\n=== 2) raw retrieval quality ===")
    _index = rag.LlamaIndexKB(_kb["kb_id"])
    _hits = _index.query(QUESTION, k=3)
    for i, h in enumerate(_hits):
        print(f"--- hit {i} ---\n{h[:200]}\n")
    assert _hits, "no chunks retrieved for a clearly on-topic question"
    assert any("offensive security" in h.lower() or "penetration" in h.lower() for h in _hits), (
        "retrieved chunks don't look relevant to the question"
    )
    print("retrieval OK")

    asyncio.run(main(_kb, _index))
