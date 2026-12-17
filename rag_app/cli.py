"""Rich terminal interface for the RAG pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from langchain_groq import ChatGroq
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from rag_app.assistant import RAGAssistant
from rag_app.config import Settings
from rag_app.indexing import create_vector_store, sync_index

console = Console()


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask questions about local PDF, Word, Excel, and CSV files.")
    parser.add_argument("--documents", type=Path, help="Directory to scan (defaults to the project root).")
    parser.add_argument("--rebuild", action="store_true", help="Recreate the vector collection from source files.")
    parser.add_argument("--once", help="Answer one question, then exit.")
    return parser.parse_args()


def _show_sources(sources: list) -> None:
    if not sources:
        return
    table = Table(title="Retrieved sources", show_header=True, header_style="bold cyan")
    table.add_column("Source")
    table.add_column("Location")
    seen: set[tuple[str, str]] = set()
    for document in sources:
        metadata = document.metadata
        location = ", ".join(
            f"{key} {metadata[key]}" for key in ("page", "sheet", "row") if key in metadata
        )
        item = (str(metadata.get("source", "unknown")), location)
        if item not in seen:
            table.add_row(*item)
            seen.add(item)
    console.print(table)


def _ask(assistant: RAGAssistant, question: str) -> None:
    result = assistant.answer(question)
    console.print(Panel(result.text, title="Answer", border_style="green"))
    _show_sources(result.sources)


def main() -> int:
    args = _arguments()
    settings = Settings.from_env()
    if args.documents:
        documents_dir = args.documents.expanduser()
        if not documents_dir.is_absolute():
            documents_dir = Path.cwd() / documents_dir
        settings = replace(settings, documents_dir=documents_dir.resolve())

    if not os.getenv("GROQ_API_KEY"):
        console.print(
            "[bold red]GROQ_API_KEY is not set.[/bold red] Add it to the project .env file "
            "or set it in your environment."
        )
        return 2

    console.print(
        Panel(
            f"[bold]Documents:[/bold] {settings.documents_dir}\n"
            f"[bold]Embedding model:[/bold] {settings.embedding_model}\n"
            f"[bold]Groq model:[/bold] {settings.groq_model}",
            title="Local RAG assistant",
            border_style="cyan",
        )
    )

    with console.status("Loading local embedding model and vector index...", spinner="dots"):
        store = create_vector_store(settings, rebuild=args.rebuild)
    with console.status("Checking for new or changed documents...", spinner="dots"):
        indexed_count, removed_count = sync_index(store, settings)
    console.print(
        f"[green]Index ready.[/green] Updated: {indexed_count} file(s); removed: {removed_count} file(s)."
    )

    llm = ChatGroq(
        model=settings.groq_model,
        temperature=0,
        api_key=os.environ["GROQ_API_KEY"],
    )
    assistant = RAGAssistant(store=store, llm=llm, settings=settings)

    if args.once:
        _ask(assistant, args.once)
        return 0

    console.print("[dim]Type a question; enter 'quit' or 'exit' to stop.[/dim]")
    try:
        while True:
            question = Prompt.ask("\n[bold cyan]Question[/bold cyan]")
            if question.strip().lower() in {"quit", "exit", "q"}:
                break
            if question.strip():
                _ask(assistant, question)
    except (EOFError, KeyboardInterrupt):
        console.print("\n[dim]Goodbye.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

