"""Command-line interface for the Astrophotography Assistant."""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from astro_assistant.llm.client import LMStudioClient, LMStudioConfig
from astro_assistant.llm.prompts import SYSTEM_PROMPT, WORKFLOW_PROMPT
from astro_assistant.vision.analyzer import AstroImageAnalyzer

app = typer.Typer(
    name="astro-assist",
    help="AI-powered astrophotography processing assistant",
    add_completion=False,
)
console = Console()


def get_client(host: str = "localhost", port: int = 1234) -> LMStudioClient:
    """Get configured LM Studio client."""
    config = LMStudioConfig(host=host, port=port)
    return LMStudioClient(config)


def get_analyzer(host: str = "localhost", port: int = 1234, model: Optional[str] = None):
    """Get configured image analyzer."""
    config = LMStudioConfig(host=host, port=port)
    return AstroImageAnalyzer(lm_config=config, vision_model=model)


@app.command()
def analyze(
    image: Path = typer.Argument(..., help="Path to the astrophotography image"),
    question: Optional[str] = typer.Option(None, "-q", "--question", help="Specific question"),
    host: str = typer.Option("localhost", "--host", help="LM Studio host"),
    port: int = typer.Option(1234, "--port", help="LM Studio port"),
    model: Optional[str] = typer.Option(None, "--model", help="Specific vision model to use"),
):
    """Analyze an astrophotography image for processing suggestions."""
    if not image.exists():
        console.print(f"[red]Error: Image not found: {image}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Analyzing: {image.name}[/cyan]")

    with console.status("[bold green]Processing image..."):
        analyzer = get_analyzer(host, port, model)

        try:
            result = analyzer.analyze(image, question)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            console.print("[yellow]Is LM Studio running with a vision model loaded?[/yellow]")
            raise typer.Exit(1)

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


def main():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
