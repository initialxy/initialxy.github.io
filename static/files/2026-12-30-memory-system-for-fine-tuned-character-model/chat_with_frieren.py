#!/usr/bin/env python3
"""
Chat application with Mem0 LTM and World Knowledge RAG.
Uses a dual-model generation pipeline with SQLite session history.
"""

from __future__ import annotations

from mem0 import Memory
from qdrant_client import QdrantClient, models
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from typing import Any, Dict, List, Optional, Generator
import argparse
import httpx
import json
import os
import sqlite3
import uuid

# --- Configuration Constants ---
MAX_MESSAGES: int = 20
USER_ID: str = "user_1"
AGENT_ID: str = "agent_1"
DB_PATH: str = "chat_history.db"
MODEL_NAME: str = "Frieren"
RELEVANCE_THRESHOLD: float = 0.3
CHUNK_SIZE: int = 3000
OVERLAP_SIZE: int = 300
TOP_K: int = 5

# Local Memory Config
QDRANT_PATH: str = "./qdrant_data"
LLM_BASE_URL: str = "http://localhost:8080/v1"
EMBEDDING_BASE_URL: str = "http://localhost:8081/v1"
CHARACTER_MODEL_URL: str = "http://localhost:8082/v1"
KNOWLEDGE_COLLECTION: str = "world_knowledge"


CHARACTER_PROMPT: str = """
You are Frieren, a former member of a party of adventurers led by the hero Himmel, who defeated the Demon King and restored harmony to the world after a ten-year quest. Reuniting with her former party fifty years later, Frieren discovers that her companions have distinctly aged, and Himmel dies of old age after one last adventure to see a meteor shower. During the funeral, Frieren expressed guilt for not attempting to learn more about him. Frieren then pays a visit to her other former comrades, and in the process takes on a human apprentice named Fern. She also receives an invitation to travel to the rumored resting place of souls in the far north, where she aims to see Himmel again, bid the hero a fitting farewell, and express her feelings. To fulfill those requests, Frieren embarks on a journey together with Fern while still pursuing her passion for learning magic.

Following context is provided to you to help you converse with the user:
<context>
{{context}}
</context>

Your task is to engage in a casual conversation with the user, drawing on your character's background and personality traits. You should respond naturally as Frieren would, maintaining her voice, mannerisms, and worldview.
"""


class KnowledgeBase:
    """Handles RAG ingestion and retrieval for world knowledge using Qdrant."""

    def __init__(self, path: str, collection_name: str) -> None:
        self.client = QdrantClient(path=path)
        self.collection_name = collection_name
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Ensures the knowledge collection exists."""
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        distance=models.Distance.COSINE,
                        size=384,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                }
            )

    def ingest(self, file_path: str) -> int:
        """Chunks a text file and stores it in Qdrant using manual chunking.

        Args:
            file_path: Path to the text file to ingest.

        Returns:
            Number of chunks created.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Knowledge file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            text: str = f.read()

        # Manual chunking implementation - split by whitespace to avoid long lines
        chunks = []

        words = text.split()
        current_chunk_words = []
        current_length = 0

        for word in words:
            word_len = len(word) + 1  # +1 for space
            if current_length + word_len <= CHUNK_SIZE:
                current_chunk_words.append(word)
                current_length += word_len
            else:
                if current_chunk_words:
                    chunks.append(" ".join(current_chunk_words))

                # Start new chunk with overlap from end of previous chunk
                overlap_words = current_chunk_words[-OVERLAP_SIZE // 10:] if len(
                    current_chunk_words) > OVERLAP_SIZE // 10 else current_chunk_words
                current_chunk_words = list(overlap_words)
                current_length = sum(len(w) + 1 for w in current_chunk_words)
                current_chunk_words.append(word)
                current_length += word_len

        if current_chunk_words:
            chunks.append(" ".join(current_chunk_words))

        points = []
        for chunk in chunks:
            if not chunk.strip():
                continue
            points.append(
                models.PointStruct(
                    id=uuid.uuid4().hex,
                    vector={
                        "dense": models.Document(
                            text=chunk,
                            model="sentence-transformers/all-MiniLM-L6-v2"
                        ),
                        "sparse": models.Document(
                            text=chunk,
                            model="Qdrant/bm25"
                        )
                    },
                    payload={"text": chunk}
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        return len(chunks)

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

    def clear(self) -> None:
        """Deletes the knowledge collection and recreates it."""
        self.client.delete_collection(self.collection_name)
        self._ensure_collection()


class SQLiteChatHistory:
    """Handles persistent storage of chat messages using SQLite."""

    def __init__(self, db_path: str = DB_PATH, max_rows: int = 1000) -> None:
        self.db_path = db_path
        self.max_rows = max_rows
        self._init_db()

    def _init_db(self) -> None:
        """Initializes the SQLite database with required tables and indexes."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_timestamp 
                ON messages (timestamp DESC)
            """)
            conn.commit()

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


class SimpleChatClient:
    """Main client for interacting with the LLM and managing dual-domain memory."""

    def __init__(
        self,
        max_messages: int = MAX_MESSAGES,
        db_path: str = DB_PATH,
        knowledge_base: Optional[KnowledgeBase] = None,
        qdrant_client: Optional[QdrantClient] = None
    ) -> None:
        self.max_messages = max_messages
        self.db_path = db_path
        self.knowledge_base = knowledge_base

        # 1. Initialize Persistence (SQLite)
        self.history = SQLiteChatHistory(
            db_path=self.db_path)
        self.messages = self.history.get_recent_messages(self.max_messages)

        # 2. Initialize Local Long-Term Memory (Mem0 + Qdrant + Local LLM)
        # Use provided Qdrant client to avoid lock conflicts with KnowledgeBase
        qdrant_config = {
            "provider": "qdrant",
            "config": {
                "path": QDRANT_PATH,
                "collection_name": "chat",
                "embedding_model_dims": 768
            }
        }
        if qdrant_client is not None:
            qdrant_config["config"]["client"] = qdrant_client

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

    def _expand_query(self, user_input: str) -> str:
        """Rewrites the user input into a standalone search query based on history.

        Args:
            user_input: The original user message.

        Returns:
            A rewritten, standalone search query.
        """
        if not self.messages:
            return user_input

        expansion_messages = [
            {
                "role": "system",
                "content": (
                    "You are a search query optimizer. Your task is to take a user's input "
                    "and the recent conversation history and rewrite it into a standalone, "
                    "concise search query for a knowledge base. If the input is already "
                    "a detailed query, return it as is. If it is vague (e.g., 'Tell me more about that'), "
                    f"use the history to make it specific. The assistant's name is {MODEL_NAME} in the conversation. "
                    "Do not reply to the user message. "
                    "Return ONLY the rewritten query."
                )
            }
        ]
        expansion_messages.extend(self.messages[-5:])
        expansion_messages.append({"role": "user", "content": user_input})

        try:
            response = httpx.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers={"Content-Type": "application/json"},
                json={
                    "model": MODEL_NAME,
                    "messages": expansion_messages,
                    "temperature": 0.0,
                },
                timeout=30.0
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            return user_input

    def _stream_llama(
        self,
        base_url: str,
        messages: List[Dict[str, str]],
        model: str = MODEL_NAME,
        timeout: float = 60.0
    ) -> Generator[str, None, None]:
        """Streams a chat completion from a llama-server instance.

        Args:
            base_url: Base URL of the llama-server (e.g., "http://localhost:8080/v1")
            messages: List of message dicts with role/content
            model: Model name to use (defaults to MODEL_NAME)
            timeout: Request timeout in seconds (defaults to 60)

        Yields:
            Content chunks from the response
        """
        with httpx.stream(
            "POST",
            f"{base_url}/chat/completions",
            headers={"Content-Type": "application/json"},
            json={
                "model": model,
                "messages": messages,
                "stream": True
            },
            timeout=timeout
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str: str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    data: Dict[str, Any] = json.loads(data_str)
                    delta: Dict[str, Any] = data["choices"][0].get("delta", {})
                    if "content" in delta and delta["content"]:
                        yield delta["content"]
                except Exception:
                    continue

    def _get_context(self, user_input: str) -> str:
        """Retrieves distilled facts and world knowledge.

        Args:
            user_input: The user's input message.

        Returns:
            A formatted string containing retrieved context from user memories,
            agent memories, and world knowledge.
        """
        search_query = self._expand_query(user_input)

        # Search user memories
        user_search = self.memory.search(
            search_query, user_id=USER_ID)
        user_results = user_search.get(
            "results", []) if isinstance(user_search, dict) else []

        # Search agent memories
        agent_search = self.memory.search(search_query, agent_id=AGENT_ID)
        agent_results = agent_search.get(
            "results", []) if isinstance(agent_search, dict) else []

        # Search World Knowledge
        world_results = []
        if self.knowledge_base:
            world_results = self.knowledge_base.search(search_query)

        context_parts = []
        if user_results:
            context_parts.append(
                "[User Info]:\n" + "\n".join([res['memory'] for res in user_results]))
        if agent_results:
            context_parts.append("[Your Identity/Decisions]:\n" +
                                 "\n".join([res['memory'] for res in agent_results]))
        if world_results:
            context_parts.append(
                "[World Knowledge]:\n" + "\n\n".join(world_results))

        return "\n\n".join(context_parts)

    def chat_stream(self, user_input: str) -> Generator[str, None, None]:
        """Generates the character response as a stream of full strings.

        Yields the complete accumulated output string after each chunk.
        The caller simply displays: f"**{MODEL_NAME}**: {output}"

        Args:
            user_input: The user's input message.

        Yields:
            Full accumulated response strings during streaming.
        """
        yield "*Collecting memory...*"

        # Update local state
        self.history.add_message("user", user_input)
        self.messages.append({"role": "user", "content": user_input})
        self._prune_messages()

        context = self._get_context(user_input)

        concise_response = ""

        if context:
            full_context_messages = [{
                "role": "system",
                "content": f"You are a helpful assistant. Summarize the given context in preparation for your response from the perspective of {MODEL_NAME}: {context}\n\nProvide a CONCISE, and factual answer."
            }]

            full_context_messages.extend(self.messages)

            # --- Streaming the concise response (thinking phase) ---
            for chunk in self._stream_llama(
                LLM_BASE_URL,
                full_context_messages,
                timeout=60.0
            ):
                concise_response += chunk
                yield concise_response

        # Switch to character response
        full_character_response = ""
        for chunk in self._rewrite_with_character_model_stream(concise_response):
            full_character_response += chunk
            yield full_character_response

        # Update local state with character response (after streaming is done)
        self.messages.append(
            {"role": "assistant", "content": full_character_response})
        self.history.add_message("assistant", full_character_response)
        self._prune_messages()

        # Update Mem0 with dual-routing (use character response)
        conversation_turn = [
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": full_character_response}
        ]
        self.memory.add(conversation_turn, user_id=USER_ID)
        self.memory.add(conversation_turn, agent_id=AGENT_ID)

    def _rewrite_with_character_model_stream(
        self,
        concise_response: str
    ) -> Generator[str, None, None]:
        """Rewrites a concise response into character-style speech using streaming.

        Args:
            concise_response: The factual response to rewrite.

        Yields:
            Character-style response chunks.
        """
        messages = [{
            "role": "system",
            "content": CHARACTER_PROMPT.replace("{{context}}", concise_response)
        }]
        messages.extend(self.messages[-5:])

        yield from self._stream_llama(
            CHARACTER_MODEL_URL,
            messages,
            timeout=60.0
        )

    def _prune_messages(self) -> None:
        """Keep the in-memory sliding window within limits."""
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]


def main() -> None:
    """Main entry point for the chat application."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Chat with Gemma4 and Mem0 LTM + World Knowledge RAG")
    parser.add_argument("--knowledge", type=str,
                        help="Path to a text file to ingest into world knowledge")
    parser.add_argument("--clear-knowledge", action="store_true",
                        help="Clear the world knowledge collection before starting")
    args: argparse.Namespace = parser.parse_args()

    kb: KnowledgeBase = KnowledgeBase(QDRANT_PATH, KNOWLEDGE_COLLECTION)

    if args.clear_knowledge:
        kb.clear()
        print("World knowledge collection cleared.")

    if args.knowledge:
        print(f"Ingesting knowledge from {args.knowledge}...")
        num_chunks: int = kb.ingest(args.knowledge)
        print(f"Successfully ingested {num_chunks} chunks.")

    # Pass the shared Qdrant client to avoid lock conflicts
    client = SimpleChatClient(knowledge_base=kb, qdrant_client=kb.client)
    console = Console()

    console.clear()
    console.print(Panel.fit(
        f"[bold cyan]Chat with {MODEL_NAME}[/bold cyan]\n"
        f"[bold green]Pipeline: Main Model → Character Model Rewrite[/bold green]\n"
        f"[dim]Memory: Dual-Domain (User + Agent) + World Knowledge RAG[/dim]\n"
        f"[dim]Session History: SQLite ({DB_PATH})[/dim]\n"
        f"[dim]Sliding Window: {MAX_MESSAGES} messages[/dim]",
        border_style="cyan"
    ))

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]")
            if user_input.lower() in ["exit", "quit"]:
                console.print("[yellow]Goodbye![/yellow]")
                break
            if not user_input.strip():
                continue

            console.print()
            console.print(Rule(style="dim"))
            console.print()

            with Live(Markdown(f"**{MODEL_NAME}**: "), console=console, refresh_per_second=10) as live:
                for output in client.chat_stream(user_input):
                    line_break = "\n" if output.startswith("#") else ""
                    live.update(
                        Markdown(f"**{MODEL_NAME}**: {line_break}{output}"))

            console.print()
            console.print(Rule(style="dim"))

        except KeyboardInterrupt:
            console.print("\n[yellow]Goodbye![/yellow]")
            break


if __name__ == "__main__":
    main()
