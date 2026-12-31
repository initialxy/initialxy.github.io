---
layout: post
author: initialxy
title: "Memory System For Fine-Tuned Character Model"
description: "A follow-up to my Frieren fine-tuning journey, exploring the synergy between conversational style and world knowledge."
categories: ["ai", "machine-learning"]
tags: [LLM, Fine-Tuning, RAG]
---
{% include JB/setup %}

I originally wanted to write this blog post in summer of 2025 to wrap up this topic, but one thing led to another I didn't get around to finish it. As of now, this discussion is a bit outdated, as the field is moving at blazing speed. So I'm just gonna quickly wrap this up without getting into too much yapping.

In my [previous post on fine-tuning Phi-4 on an AMD GPU](_posts/2025-01-31-fine-tuning-llm-on-amd-gpu.md), I fine-tuned Mistral Small to talk like Frieren. My original plan was to also build a memory system for it. The goal was to continue a perpentual conversation, not limited to the model's context length (though even 32k context would take a long time to fill just for chat). However I immediately ran into a problem: when you fine-tine a model to minic a very specific manner of speech, it quickly loses its ability for reasoning and too-calling. If you were to simply use Open-WebUI's built-in RAG, it won't work, as it relies on the model itself to make RAG calls, for which my Frieren model now struggles with. The solution, required a dual-model setup, where a secondary model handles read/write to the RAG, while my Frieren model handles speech with relevant memory also provided.
<!--more-->

## Moving Beyond Open-WebUI

Initially, I tried Open-WebUI's memory capability, but very quickly it became obvious that it wasn't working. With a bit of debugging, it became obvious why. Open-WebUI would use the same model to create a conversation query to look up its RAG. Unfortunately my Frieren model may just be a bit too apathetic. It often just returned "No, don't think so". Oops. So instead of continue using Open-WebUI, I decided to just build my own chat harness so I'd have complete fine control of its behavior. Initially I wrote it with [LangGraph](https://www.langchain.com/langgraph) by hand, but I have since asked [Qwen 3.5](https://huggingface.co/collections/Qwen/qwen35) to rewrite it without LangGraph to make it even more bare metal. You can find my [full script here](/static/files/2026-12-20-memory-system-for-fine-tuned-character-model/chat_with_frieren.py). Let's discuss snippets of it piecemeal.

## Dual-model setup

It's clear that a single character model could not handle memory read and writes. So I needed to run two models in paralle. I decided to serve them from two [llama.cpp](https://github.com/ggml-org/llama.cpp) instances as opposed to hot swap them, because these two models will need to be called frequently back and forth, so it would be a lot quicker to keep both of them loaded in VRAM as much as I could afford it. I chose to use [gpt-oss](https://openai.com/index/introducing-gpt-oss/) as the memory coordinator. (Yeah I know, this blog post is a bit stale.) Ran it off a different port with llama.cpp, but wait, I also needed to serve an embedding model, so I spawn a third instance of llama.cpp.

```python
LLM_BASE_URL: str = "http://localhost:8080/v1"
EMBEDDING_BASE_URL: str = "http://localhost:8081/v1"
CHARACTER_MODEL_URL: str = "http://localhost:8082/v1"
```

## Dual-Domain Memory with Mem0

Before getting started, I wanted to see what existing memory solutions we can utilize and avoid reinventing the wheel. I chose to use [Mem0](https://github.com/mem0ai/mem0). Specifically, I wanted to make sure it has a solution to keep track of two sets of memories:

- **User Memory**: Facts about *you* (e.g., your name, your preferences).
- **Agent Memory**: Facts about the *character's* own decisions and history within the conversation.

To accomplish this, I made separate calls for `user_id` and `agent_id` in order to separate them. Then hooked up mem0 with gpt-oss instead of my Frieren model.

```python
self.memory = Memory.from_config({
    "vector_store": qdrant_config,
    "llm": {
        "provider": "openai",
        "config": {
            "model": MODEL_NAME,
            "api_key": "dummy-key",
            "openai_base_url": LLM_BASE_URL,
        }
    },
    "embedder": {
        "provider": "openai",
        "config": {
            "model": MODEL_NAME,
            "api_key": "dummy-key",
            "openai_base_url": EMBEDDING_BASE_URL,
        }
    }
})
        
...

# Adding memory for both user and agent
conversation_turn = [
    {"role": "user", "content": user_input},
    {"role": "assistant", "content": full_character_response}
]
self.memory.add(conversation_turn, user_id=USER_ID)
self.memory.add(conversation_turn, agent_id=AGENT_ID)

# Searching across both domains
user_results = self.memory.search(search_query, user_id=USER_ID)
agent_results = self.memory.search(search_query, agent_id=AGENT_ID)
```

With this setup, the chat is now able to keep track of relevant memory for both user and character and retrieve it later when relevant. However one issue with this solution is that it is possible, but difficult to establish a proper recency bias. Consider the following conversation:

```
User: Let's go get coffee.
Agent: I don't like coffee.
User: ok let's go get tea.
```

In this case, the decision to get tea overrides the earlier memory to getting coffee, however it replies on the coordinator model to perform conflict resolution, and frankly gpt-oss does not do a good enough enough job in my testing.

## Perpentual Chat with SQLite3 and Sliding Windows

To prevent the context window from blowing up during an indefinite conversation, I decided to implement a **sliding window** approach, keeping only the most recent messages in the active prompt. This is more of a proof-of-concept. As I mentioned above, even with 32k context length, it will take quite a while to fully populate with just back and forth chats. Not to mention that sliding window solution will invalidate KV cache every time, which is not great. However the point of this exercise is to see if we can carry on a conversation by relying on a memory system.

To ensure we don't lose the entire history when the sliding window moves, I used `sqlite3` to persist every single message of both the user and the character. This also has the added benefit of persisting memory when I stop and restart the Python script, since conversation is now saved on disk. It's done fairly primitively with SQLite.

```python
def add_message(self, role: str, content: str) -> None:
        """Adds a message to the database.

    Args:
        role: The role of the message sender (e.g., 'user', 'assistant').
        content: The message content.
    """
    with sqlite3.connect(self.db_path) as conn:
        conn.execute(
            "INSERT INTO messages (role, content) VALUES (?, ?)",
            (role, content)
        )
        self._prune_old_messages(conn)
        conn.commit()

def _prune_old_messages(self, conn: sqlite3.Connection) -> None:
    """Keep the database size in check by deleting oldest records.

    Args:
        conn: SQLite connection object.
    """
    conn.execute(f"""
        DELETE FROM messages WHERE id IN (
            SELECT id FROM messages ORDER BY timestamp ASC LIMIT -1 OFFSET ?
        )
    """, (self.max_rows,))

def get_recent_messages(self, limit: int) -> List[Dict[str, str]]:
    """Retrieves recent messages from the database.

    Args:
        limit: Maximum number of messages to retrieve.

    Returns:
        List of message dictionaries with 'role' and 'content' keys,
        ordered chronologically (oldest first).
    """
    with sqlite3.connect(self.db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(
            "SELECT role, content FROM messages ORDER BY timestamp DESC LIMIT ?",
            (limit,)
        )
        rows = cursor.fetchall()
        messages: List[Dict[str, str]] = [{"role": row["role"], "content": row["content"]}
                                          for row in rows]
        return messages[::-1]
```

Notice that `_prune_old_messages` is called on every `add_message` to keep the maxium number of messages <= `MAX_MESSAGES`.

## World Knowledge with Qdrant

Conversation memory is not the only memory that builds a character. My Frieren model also needs access to its lore's world knowledge for it to make sense. For this purpose, I'm using [Qdrant](https://qdrant.tech/) as a RAG for look up. RAG really is just a way to perform relevance look up. Specifically I used its **hybrid search** mode that combines Dense (semantic) and Sparse (keyword) vectors. This allows both contextual relevance look up as well as keywords relevance looks up. eg. "what does magic mean to you?" vs "Himmel's party". 

```python
def search(self, query: str) -> List[str]:
    """Searches for the most relevant chunks in the knowledge base.

    Args:
        query: The search query string.

    Returns:
        List of relevant text chunks that meet the relevance threshold.
    """
    results = self.client.query_points(
        collection_name=self.collection_name,
        prefetch=[
            models.Prefetch(
                query=models.Document(
                    text=query,
                    model="Qdrant/bm25",
                ),
                using="sparse",
                limit=TOP_K,
            ),
            models.Prefetch(
                query=models.Document(
                    text=query,
                    model="sentence-transformers/all-MiniLM-L6-v2",
                ),
                using="dense",
                limit=TOP_K,
            )
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=TOP_K
    )
    return [res.payload["text"] for res in results.points if res.score >= RELEVANCE_THRESHOLD]
```

I fed a summary of Frieren up to chapter 40 into this rag, segmented into chunks. I allowed Qdrant to also persist on disk, so that I don't have to feed it every time. 

## Everything Hooked Together

Now that all the pieces are ready, the script effectively does the followings on every turn.

1. Read conversation from SQLite
2. Ask the coordinator model (gpt-oss) to create a search query with respect to the latest user input
3. Use this search query to fetch user memory from mem0
4. Use this search query to fetch character memory from mem0
5. Use this search query to fetch world knowledge from Qdrant
6. Populate context in system prompt (see below)
7. Generate the next character message
8. Append the new character message into SQLite and prune if necessary
9. Insert user and character memories into mem0 (assisted by the coordinator model)

**The Character Prompt:**
```
You are Frieren, a former member of a party of adventurers...

Following context is provided to you to help you converse with the user:
<context>
{{context}}
</context>

Your task is to engage in a casual conversation with the user, drawing on your character's background and personality traits. You should respond naturally as Frieren would, maintaining her voice, mannerisms, and worldview.
```

With this implementation, I was able to create a Frieren-like character and hold a long conversation indefinitely. However it definitely has a lot of quirks to this. Now that we are at the end of 2026, surely a LOT has changed. For instance, [Gemma 4](https://huggingface.co/collections/google/gemma-4) and its fine-tunes are a lot better at writing prose, and some of the newer models like [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) or [Muse Glimmer 1.5](https://huggingface.co/collections/meta-models/muse-glimmer-15) would absolute sweep the floor against gpt-oss. In retrospec, I want to discuss some of the challenges that I had back in early 2025.

* An alternative implementation would instead implement memory read/write as tools and hand the responsibility to the coordinator model, however gpt-oss was just not great at handling it, hence why my script did it progamaticly.
* gpt-oss just wasn't great at creating concise search query to search the memory when given a larger chunk of the conversation. It more often than not produced search query that's irrelevant to what the user wants to know at the time. This is why in this script, it is only given the user's latest message instead of a chunk of conversation.
* Mistral Small's template is, in lack of better words, buggy. It **required** a [back and forth human vs agent message exchange](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/discussions/13). I had to put memory in system prompt at the top instead of inserting a system message before generating agent message, otherwise Mistral Small's template would crash. I decided to stick with Mistral Small for this experiment, because the newer models would have knowledge of Frieren, which would defeat the purpose. Mistral Small appears to be the last capable open weight model that was completely oblivious of Frieren, which grew quite popular in 2025.

A lot of these problems can be much more easily mitigated with a more modern reasoning model. If I were to try this experiment again this year, I'd probably done it much more differently and much more stream lined. Anyways, happy new year!