"""Command-line interface for the Astrophotography Assistant."""

import os
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from astro_assistant.llm.client import LMStudioClient, LMStudioConfig
from astro_assistant.llm.prompts import SYSTEM_PROMPT, WORKFLOW_PROMPT
from astro_assistant.rag.retriever import AstroRetriever
from astro_assistant.vision.analyzer import AstroImageAnalyzer
from astro_assistant.vision.sidecar import create_example_sidecar

# Default values from environment or fallback
DEFAULT_HOST = os.environ.get("ASTRO_LM_HOST", "localhost")
DEFAULT_PORT = int(os.environ.get("ASTRO_LM_PORT", "1234"))

app = typer.Typer(
    name="astro-assist",
    help="AI-powered astrophotography processing assistant",
    add_completion=False,
)
console = Console()


def get_client(host: str | None = None, port: int | None = None) -> LMStudioClient:
    """Get configured LM Studio client."""
    config = LMStudioConfig(
        host=host or DEFAULT_HOST,
        port=port or DEFAULT_PORT,
    )
    return LMStudioClient(config)


def get_analyzer(host: str | None = None, port: int | None = None, model: Optional[str] = None):
    """Get configured image analyzer."""
    config = LMStudioConfig(
        host=host or DEFAULT_HOST,
        port=port or DEFAULT_PORT,
    )
    return AstroImageAnalyzer(lm_config=config, vision_model=model)


@app.command()
def analyze(
    image: Path = typer.Argument(..., help="Path to the astrophotography image"),
    question: Optional[str] = typer.Option(None, "-q", "--question", help="Specific question"),
    host: str = typer.Option("localhost", "--host", help="LM Studio host"),
    port: int = typer.Option(1234, "--port", help="LM Studio port"),
    model: Optional[str] = typer.Option(None, "--model", help="Specific vision model to use"),
    sidecar: Optional[Path] = typer.Option(None, "-s", "--sidecar", help="Path to sidecar YAML file"),
    show_context: bool = typer.Option(False, "--show-context", help="Show context sent to model"),
):
    """Analyze an astrophotography image for processing suggestions."""
    if not image.exists():
        console.print(f"[red]Error: Image not found: {image}[/red]")
        raise typer.Exit(1)

    if sidecar and not sidecar.exists():
        console.print(f"[red]Error: Sidecar file not found: {sidecar}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Analyzing: {image.name}[/cyan]")

    with console.status("[bold green]Processing image..."):
        analyzer = get_analyzer(host, port, model)

        try:
            result = analyzer.analyze(image, question, sidecar_path=sidecar)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            console.print("[yellow]Is LM Studio running with a vision model loaded?[/yellow]")
            raise typer.Exit(1)

    # Show what context sources were found
    if result.metadata:
        console.print("[dim]  ✓ Loaded XISF/FITS metadata[/dim]")
    if result.sidecar:
        console.print("[dim]  ✓ Loaded sidecar context[/dim]")
    if not result.metadata and not result.sidecar:
        console.print("[dim]  (No metadata or sidecar found)[/dim]")

    # Show full context if requested
    if show_context and result.context_sent:
        console.print()
        console.print(Panel(result.context_sent, title="Context Sent to Model", border_style="dim"))

    console.print()
    console.print(Panel(Markdown(result.analysis), title="Analysis", border_style="green"))


@app.command()
def quick(
    image: Path = typer.Argument(..., help="Path to the astrophotography image"),
    host: str = typer.Option("localhost", "--host", help="LM Studio host"),
    port: int = typer.Option(1234, "--port", help="LM Studio port"),
):
    """Quick assessment of an image (main issues and quick wins)."""
    if not image.exists():
        console.print(f"[red]Error: Image not found: {image}[/red]")
        raise typer.Exit(1)

    with console.status("[bold green]Quick check..."):
        analyzer = get_analyzer(host, port)
        result = analyzer.quick_check(image)

    console.print()
    console.print(Panel(Markdown(result), title="Quick Check", border_style="blue"))


@app.command()
def workflow(
    image: Path = typer.Argument(..., help="Path to the astrophotography image"),
    host: str = typer.Option("localhost", "--host", help="LM Studio host"),
    port: int = typer.Option(1234, "--port", help="LM Studio port"),
):
    """Get a suggested processing workflow for an image."""
    if not image.exists():
        console.print(f"[red]Error: Image not found: {image}[/red]")
        raise typer.Exit(1)

    with console.status("[bold green]Generating workflow..."):
        analyzer = get_analyzer(host, port)
        result = analyzer.suggest_workflow(image)

    console.print()
    console.print(Panel(Markdown(result), title="Suggested Workflow", border_style="magenta"))


@app.command()
def identify(
    image: Path = typer.Argument(..., help="Path to the astrophotography image"),
    host: str = typer.Option("localhost", "--host", help="LM Studio host"),
    port: int = typer.Option(1234, "--port", help="LM Studio port"),
):
    """Identify the astronomical target in an image."""
    if not image.exists():
        console.print(f"[red]Error: Image not found: {image}[/red]")
        raise typer.Exit(1)

    with console.status("[bold green]Identifying target..."):
        analyzer = get_analyzer(host, port)
        result = analyzer.identify_target(image)

    console.print()
    console.print(Panel(Markdown(result), title="Target Identification", border_style="yellow"))


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your astrophotography processing question"),
    image: Optional[Path] = typer.Option(None, "-i", "--image", help="Optional image for context"),
    host: str = typer.Option("localhost", "--host", help="LM Studio host"),
    port: int = typer.Option(1234, "--port", help="LM Studio port"),
):
    """Ask a question about astrophotography processing."""
    with console.status("[bold green]Thinking..."):
        if image and image.exists():
            # Use vision model with image context
            analyzer = get_analyzer(host, port)
            result = analyzer.analyze(image, question, use_default_prompt=False)
            response = result.analysis
        else:
            # Text-only query
            client = get_client(host, port)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{WORKFLOW_PROMPT}\n\n{question}"},
            ]
            try:
                response = client.chat(messages)
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                console.print("[yellow]Is LM Studio running with a model loaded?[/yellow]")
                raise typer.Exit(1)

    console.print()
    console.print(Panel(Markdown(response), title="Answer", border_style="cyan"))


@app.command()
def chat(
    image: Optional[Path] = typer.Option(None, "-i", "--image", help="Image to discuss"),
    host: str = typer.Option("localhost", "--host", help="LM Studio host"),
    port: int = typer.Option(1234, "--port", help="LM Studio port"),
):
    """Start an interactive chat session."""
    console.print("[bold cyan]Astro Processing Assistant[/bold cyan]")
    console.print("Type 'quit' or 'exit' to end the session.")
    console.print("Type 'image <path>' to load an image for discussion.")
    console.print()

    client = get_client(host, port)
    analyzer = get_analyzer(host, port)
    current_image = image

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if current_image and current_image.exists():
        console.print(f"[green]Loaded image: {current_image.name}[/green]")
        # Do initial analysis
        with console.status("[bold green]Analyzing image..."):
            result = analyzer.analyze(current_image)
        console.print(Panel(Markdown(result.analysis), title="Initial Analysis", border_style="green"))
        messages.append({"role": "assistant", "content": f"Image analysis:\n{result.analysis}"})

    while True:
        try:
            user_input = console.input("[bold blue]You:[/bold blue] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Goodbye![/yellow]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            console.print("[yellow]Goodbye![/yellow]")
            break

        if user_input.lower().startswith("image "):
            new_image = Path(user_input[6:].strip())
            if new_image.exists():
                current_image = new_image
                console.print(f"[green]Loaded image: {current_image.name}[/green]")
                with console.status("[bold green]Analyzing..."):
                    result = analyzer.analyze(current_image)
                console.print(Panel(Markdown(result.analysis), title="Analysis", border_style="green"))
                messages.append({"role": "assistant", "content": f"New image analysis:\n{result.analysis}"})
            else:
                console.print(f"[red]Image not found: {new_image}[/red]")
            continue

        messages.append({"role": "user", "content": user_input})

        with console.status("[bold green]Thinking..."):
            try:
                response = client.chat(messages)
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                messages.pop()  # Remove failed message
                continue

        messages.append({"role": "assistant", "content": response})

        console.print()
        console.print(Panel(Markdown(response), title="Assistant", border_style="green"))
        console.print()


@app.command()
def models(
    host: str = typer.Option("localhost", "--host", help="LM Studio host"),
    port: int = typer.Option(1234, "--port", help="LM Studio port"),
):
    """List available models in LM Studio."""
    client = get_client(host, port)

    try:
        available_models = client.list_models()
    except Exception as e:
        console.print(f"[red]Error connecting to LM Studio: {e}[/red]")
        console.print("[yellow]Make sure LM Studio is running.[/yellow]")
        raise typer.Exit(1)

    if available_models:
        console.print("[bold]Available models:[/bold]")
        for model in available_models:
            console.print(f"  • {model}")
    else:
        console.print("[yellow]No models currently loaded in LM Studio[/yellow]")


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="Path to document or directory to ingest"),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", help="Scan subdirectories"),
):
    """Ingest documents into the knowledge base."""
    if not path.exists():
        console.print(f"[red]Error: Path not found: {path}[/red]")
        raise typer.Exit(1)

    retriever = AstroRetriever()

    with console.status("[bold green]Ingesting documents..."):
        if path.is_dir():
            results = retriever.ingest_directory(path, recursive=recursive)
            total_chunks = sum(v for v in results.values() if isinstance(v, int))
            console.print(f"[green]Ingested {len(results)} documents ({total_chunks} chunks)[/green]")
            for doc_path, count in results.items():
                status = f"{count} chunks" if isinstance(count, int) else count
                console.print(f"  • {Path(doc_path).name}: {status}")
        else:
            count = retriever.ingest_document(path)
            console.print(f"[green]Ingested {path.name}: {count} chunks[/green]")


@app.command()
def knowledge():
    """Show knowledge base statistics."""
    retriever = AstroRetriever()
    stats = retriever.stats()

    console.print(f"[bold]Knowledge Base Statistics[/bold]")
    console.print(f"  Total chunks: {stats['total_chunks']}")
    console.print(f"  Total documents: {stats['total_documents']}")

    if stats["documents"]:
        console.print("\n[bold]Indexed documents:[/bold]")
        for doc in stats["documents"]:
            console.print(f"  • {Path(doc).name}")


@app.command("search-kb")
def search_kb(
    query: str = typer.Argument(..., help="Search query"),
    n: int = typer.Option(5, "-n", "--results", help="Number of results"),
):
    """Search the knowledge base."""
    retriever = AstroRetriever()

    with console.status("[bold green]Searching..."):
        results = retriever.retrieve(query, n_results=n)

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    for i, result in enumerate(results, 1):
        source = result.source
        if result.page:
            source += f" (p. {result.page})"
        console.print(f"\n[bold cyan]Result {i}[/bold cyan] - {source}")
        console.print(f"[dim]Relevance: {result.relevance:.2%}[/dim]")
        console.print(result.text[:500] + "..." if len(result.text) > 500 else result.text)


@app.command("create-sidecar")
def create_sidecar_cmd(
    output: Path = typer.Argument(..., help="Output path for example sidecar file"),
):
    """Create an example sidecar YAML file."""
    create_example_sidecar(output)
    console.print(f"[green]Created example sidecar at: {output}[/green]")
    console.print("[dim]Edit this file and place next to your images as image.xisf.yaml[/dim]")


def main():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
