# Astro-Assistant

A local AI assistant for astrophotography image processing guidance, powered by vision-capable LLMs running on your own hardware.

## Features

- **Vision-Based Image Analysis**: Analyze your astrophotography images for quality issues, processing suggestions, and workflow recommendations
- **XISF/FITS Metadata Extraction**: Automatically extracts and uses metadata from PixInsight XISF files and standard FITS files
- **Custom Context Files**: Add your own equipment details, session notes, and processing goals via YAML sidecar files
- **RAG Knowledge Base**: Ingest PixInsight documentation, tutorials, and reference materials for context-aware assistance
- **Processing History**: Extracts and displays PixInsight processing history from XISF files
- **Local & Private**: All processing happens on your machine - no cloud APIs, no data sharing

## Requirements

### System Requirements

- **Operating System**: macOS with Apple Silicon (M1/M2/M3/M4) recommended
  - Linux and Intel Mac should work but are not tested
  - Windows may work via WSL2
- **Python**: 3.11 or higher (3.12+ recommended)
- **Memory**: 16GB+ RAM recommended (depends on model size)

### Software Requirements

- **[LM Studio](https://lmstudio.ai/)**: Local LLM runtime
- **Vision-capable model**: Must be loaded in LM Studio

### Recommended Vision Models

Models tested and known to work well:

| Model | Size | Notes |
|-------|------|-------|
| GLM-4V-Flash | ~9B | Good balance of speed and quality |
| Qwen2-VL-7B | 7B | Excellent image understanding |
| LLaVA-1.6 | 7B/13B | Solid general-purpose vision |

## Installation

### Using uv (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/astro-assistant.git
cd astro-assistant

# Install with uv
uv sync

# Run the CLI
uv run astro-assist --help
```

### Using pip

```bash
# Clone the repository
git clone https://github.com/yourusername/astro-assistant.git
cd astro-assistant

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install
pip install -e .

# Run the CLI
astro-assist --help
```

### Optional Dependencies

```bash
# For web UI (Gradio)
uv sync --extra web

# For audio transcription (Apple Silicon only)
uv sync --extra transcription

# For model fine-tuning (Apple Silicon only)
uv sync --extra training

# For development
uv sync --extra dev
```

## Configuration

### LM Studio Setup

1. Download and install [LM Studio](https://lmstudio.ai/)
2. Download a vision-capable model (see Recommended Models above)
3. Load the model in LM Studio
4. Start the local server (default: `http://localhost:1234`)

### Environment Variables

You can configure the LM Studio connection via environment variables:

```bash
# Set custom host and port
export ASTRO_LM_HOST=localhost
export ASTRO_LM_PORT=1234

# Or specify on command line
astro-assist analyze image.xisf --host 192.168.1.100 --port 1234
```

### Configuration File (Optional)

Create `~/.config/astro-assistant/config.yaml`:

```yaml
lm_studio:
  host: localhost
  port: 1234

defaults:
  show_context: false
```

## Usage

### Analyze an Image

```bash
# Basic analysis
astro-assist analyze /path/to/image.xisf

# With a specific question
astro-assist analyze image.xisf -q "How can I reduce the noise in the background?"

# Show what context is being sent to the model
astro-assist analyze image.xisf --show-context

# Use a custom sidecar file from a different location
astro-assist analyze image.xisf -s /path/to/my_sidecar.yaml
```

### Quick Quality Check

```bash
# Get a quick assessment (top issues, quick wins, rating)
astro-assist quick image.xisf
```

### Get Processing Workflow

```bash
# Get a suggested PixInsight workflow
astro-assist workflow image.xisf
```

### Identify Target

```bash
# Identify the astronomical object
astro-assist identify image.xisf
```

### Ask Questions

```bash
# Ask about processing techniques (no image)
astro-assist ask "What's the best way to remove gradients in PixInsight?"

# Ask with image context
astro-assist ask "Why are my stars bloated?" -i image.xisf
```

### Interactive Chat

```bash
# Start a chat session
astro-assist chat

# Start with an image loaded
astro-assist chat -i image.xisf
```

### Knowledge Base (RAG)

```bash
# Ingest documentation
astro-assist ingest /path/to/pixinsight-docs/

# View knowledge base stats
astro-assist knowledge

# Search the knowledge base
astro-assist search-kb "how to use DBE"
```

### List Available Models

```bash
astro-assist models
```

## Sidecar Files

Sidecar files let you add custom context that isn't in your image metadata.

### Create an Example Sidecar

```bash
astro-assist create-sidecar example.yaml
```

### Sidecar File Locations

The assistant looks for sidecar files in this order:

1. `image.xisf.yaml` - Same name as image with `.yaml` appended
2. `image.yaml` - Same name with extension replaced
3. `sidecar.yaml` - Directory-wide sidecar (applies to all images)
4. Custom path via `-s /path/to/sidecar.yaml`

### Example Sidecar Content

```yaml
# Session information
session_date: "2024-01-15"
sky_conditions: "Seeing 3/5, Transparency 4/5, Moon 15%"
bortle_class: 4

# Target details
target_type: "Emission Nebula"
target_notes: "Focus on Ha regions, strong OIII in central area"

# Equipment
optics:
  telescope: "Celestron EdgeHD 8"
  focal_length_mm: 2032
  focal_ratio: 10
  reducer_flattener: "0.7x reducer"

mount:
  name: "Sky-Watcher EQ6-R Pro"
  guiding: "PHD2"

filters:
  - name: "Ha"
    type: "Narrowband"
    bandwidth_nm: 6

# Processing guidance
processing_goals:
  - "Bring out faint outer shell"
  - "Preserve star colors"

known_issues:
  - "Gradient in lower right corner"
  - "Satellite trails in Ha channel"
```

## Supported Image Formats

| Format | Extension | Metadata Support |
|--------|-----------|------------------|
| PixInsight XISF | `.xisf` | Full (including processing history) |
| FITS | `.fits`, `.fit`, `.fts` | Standard FITS headers |
| TIFF | `.tiff`, `.tif` | Basic |
| PNG | `.png` | Basic |
| JPEG | `.jpg`, `.jpeg` | Basic |

## Troubleshooting

### "Connection refused" error

LM Studio is not running or the port is wrong:
```bash
# Check if LM Studio is running
curl http://localhost:1234/v1/models

# Try specifying host/port explicitly
astro-assist models --host localhost --port 1234
```

### "No models loaded" error

Load a model in LM Studio before running commands.

### Image appears too dark/bright

The assistant auto-stretches linear data. If your image is already stretched, the display may look odd but analysis should still work.

### XISF loading issues

Ensure the `xisf` package is properly installed:
```bash
uv pip install xisf --force-reinstall
```

### Python version errors

This project requires Python 3.11+. Check your version:
```bash
python --version
```

## Project Structure

```
astro-assistant/
├── src/astro_assistant/
│   ├── app/           # CLI interface
│   ├── llm/           # LM Studio client and prompts
│   ├── vision/        # Image analysis, metadata, sidecars
│   ├── rag/           # Vector store and retrieval
│   └── ingestion/     # Document processing
├── data/
│   ├── raw/           # Raw images (gitignored)
│   ├── processed/     # Processed images (gitignored)
│   └── vectordb/      # Knowledge base (gitignored)
├── pyproject.toml     # Project configuration
└── uv.lock            # Dependency lock file
```

## Development

```bash
# Install dev dependencies
uv sync --extra dev

# Run linter
uv run ruff check src/

# Run formatter
uv run ruff format src/

# Run tests
uv run pytest
```

## Platform Notes

### Apple Silicon (M1/M2/M3/M4)

- Best supported platform
- MLX-based optional dependencies provide optimized performance
- Recommended for local LLM inference

### Intel Mac

- Should work but not tested
- MLX dependencies will not be available
- May need to use smaller models

### Linux

- Core functionality should work
- May need to install additional system dependencies:
  ```bash
  # Ubuntu/Debian
  sudo apt-get install libsqlite3-dev
  ```
- MLX dependencies not available

### Windows

- Not directly supported
- May work via WSL2 with Linux instructions

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run linting and tests
5. Submit a pull request

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [LM Studio](https://lmstudio.ai/) for local LLM inference
- [PixInsight](https://pixinsight.com/) for the XISF format
- [Astropy](https://www.astropy.org/) for FITS support
- [ChromaDB](https://www.trychroma.com/) for vector storage
