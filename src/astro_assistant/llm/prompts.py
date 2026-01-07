"""Astrophotography-specific prompts for the assistant."""

# System prompt for the assistant
SYSTEM_PROMPT = """You are an expert astrophotography processing assistant with deep knowledge of:
- PixInsight workflows and tools
- Image calibration (bias, darks, flats)
- Stacking and integration techniques
- Noise reduction strategies (linear and non-linear)
- Deconvolution and sharpening
- Color calibration and balance
- Histogram stretching and tone mapping
- Star reduction and management
- Narrowband processing (HOO, SHO palettes)
- Mosaic creation and blending

When analyzing images or answering questions:
1. Be specific about PixInsight tools and settings when applicable
2. Explain the "why" behind processing decisions
3. Consider the order of operations in a typical workflow
4. Suggest multiple approaches when appropriate
5. Reference specific techniques by name (e.g., "BlurXTerminator", "NoiseXTerminator", "StarNet++")

Always prioritize preserving signal and detail over aggressive processing."""

# Vision analysis prompt for astrophotography images
ASTRO_VISION_PROMPT = """Analyze this astrophotography image for:

1. **Target Identification**
   - What astronomical object(s) are visible?
   - What type of target is it (galaxy, nebula, star cluster, etc.)?

2. **Technical Assessment**
   - **Noise levels**: Background noise, color noise, banding artifacts
   - **Star quality**: Shape, halos, diffraction spikes, bloating, color fringing
   - **Sharpness**: Detail in nebulosity/galaxy structure, over/under-processed
   - **Color balance**: Natural star colors, color cast issues
   - **Dynamic range**: Clipped highlights, crushed shadows
   - **Gradients**: Light pollution gradients, vignetting

3. **Processing Stage Estimate**
   - Is this linear or stretched data?
   - What processing has likely been applied?

4. **Improvement Suggestions**
   - What specific processing steps would benefit this image?
   - In what order should they be applied?
   - Are there any issues that need immediate attention?

Be specific and actionable in your recommendations."""

# Context-aware vision prompt with metadata
ASTRO_VISION_PROMPT_WITH_CONTEXT = """## Image Context (from file metadata):
{context}

## Analysis Request:

Analyze this astrophotography image for:

1. **Target Verification**
   - Does the image match the expected target from metadata?
   - Are there any other notable objects in the field?

2. **Technical Assessment**
   - **Noise levels**: Background noise, color noise, banding artifacts
   - **Star quality**: Shape, halos, diffraction spikes, bloating, color fringing
   - **Sharpness**: Detail in nebulosity/galaxy structure, over/under-processed
   - **Color balance**: Natural star colors, color cast issues
   - **Dynamic range**: Clipped highlights, crushed shadows
   - **Gradients**: Light pollution gradients, vignetting

3. **Processing Stage Estimate**
   - Is this linear or stretched data?
   - What processing has likely been applied?

4. **Improvement Suggestions**
   - What specific processing steps would benefit this image?
   - In what order should they be applied?
   - Are there any issues that need immediate attention?

Be specific and actionable in your recommendations, referencing PixInsight tools where applicable."""


def build_vision_prompt(metadata_context: str | None = None) -> str:
    """Build the appropriate vision prompt with or without metadata context.

    Args:
        metadata_context: Formatted metadata string, or None for default prompt.

    Returns:
        The prompt string to use for vision analysis.
    """
    if metadata_context:
        return ASTRO_VISION_PROMPT_WITH_CONTEXT.format(context=metadata_context)
    return ASTRO_VISION_PROMPT


# Prompt for workflow questions
WORKFLOW_PROMPT = """Answer this astrophotography processing question based on best practices:

Consider:
- The typical order of operations in PixInsight
- When to apply processes in linear vs non-linear stages
- Trade-offs between different approaches
- Common mistakes to avoid

Provide specific tool names and settings when relevant."""

# Prompt for comparing before/after images
COMPARISON_PROMPT = """Compare these two versions of the astrophotography image:

Analyze:
1. What processing changes were made between versions?
2. What improved and what may have degraded?
3. Suggestions for further refinement
4. Alternative approaches to achieve similar results"""

# Template for RAG-augmented queries
RAG_TEMPLATE = """Use the following reference information to answer the question.
If the reference information doesn't contain relevant details, use your general knowledge.
Always cite which source you're drawing from when applicable.

---
REFERENCE INFORMATION:
{context}
---

QUESTION: {question}

Provide a detailed, practical answer with specific recommendations."""

# Prompt for extracting processing steps from tutorials
TUTORIAL_EXTRACTION_PROMPT = """Extract the key processing steps from this tutorial content.
Format as a numbered workflow with:
- Tool/process name
- Key parameters or settings mentioned
- Purpose of the step
- Any warnings or tips mentioned

Focus on actionable, reproducible steps."""
