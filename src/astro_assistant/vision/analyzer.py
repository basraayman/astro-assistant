"""Vision-based image analysis for astrophotography."""

from dataclasses import dataclass
from pathlib import Path

from astro_assistant.llm.client import LMStudioClient, LMStudioConfig
from astro_assistant.llm.prompts import ASTRO_VISION_PROMPT, COMPARISON_PROMPT
from astro_assistant.vision.image_handler import AstroImageHandler


@dataclass
class AnalysisResult:
    """Result of image analysis."""

    image_path: Path
    analysis: str
    model_used: str | None
    prepared_image_path: Path


class AstroImageAnalyzer:
    """Analyzer for astrophotography images using vision models."""

    def __init__(
        self,
        lm_config: LMStudioConfig | None = None,
        vision_model: str | None = None,
    ):
        """Initialize the analyzer.

        Args:
            lm_config: LM Studio connection configuration.
            vision_model: Specific vision model to use (e.g., "qwen2-vl-7b").
        """
        self.client = LMStudioClient(lm_config)
        self.image_handler = AstroImageHandler()
        self.vision_model = vision_model

    def analyze(
        self,
        image_path: str | Path,
        question: str | None = None,
        use_default_prompt: bool = True,
    ) -> AnalysisResult:
        """Analyze an astrophotography image.

        Args:
            image_path: Path to the image file.
            question: Optional specific question about the image.
            use_default_prompt: If True and no question provided, use standard analysis prompt.

        Returns:
            AnalysisResult with the analysis text and metadata.
        """
        image_path = Path(image_path)

        # Prepare image (stretch if needed, convert to PNG)
        prepared_path = self.image_handler.prepare_for_vision(image_path)

        # Build the prompt
        if question:
            if use_default_prompt:
                prompt = f"{ASTRO_VISION_PROMPT}\n\nAdditional question: {question}"
            else:
                prompt = question
        else:
            prompt = ASTRO_VISION_PROMPT

        # Send to vision model
        analysis = self.client.analyze_image(
            image_path=prepared_path,
            prompt=prompt,
            model=self.vision_model,
        )

        return AnalysisResult(
            image_path=image_path,
            analysis=analysis,
            model_used=self.vision_model,
            prepared_image_path=prepared_path,
        )

    def quick_check(self, image_path: str | Path) -> str:
        """Quick analysis focusing on immediate issues.

        Args:
            image_path: Path to the image file.

        Returns:
            Brief analysis of main issues and quick wins.
        """
        prompt = """Give a brief assessment of this astrophotography image:
1. Main issues (top 3)
2. Quick wins (what would help most)
3. Overall quality rating (1-10)

Be concise - 2-3 sentences per point."""

        prepared_path = self.image_handler.prepare_for_vision(image_path)
        return self.client.analyze_image(prepared_path, prompt, model=self.vision_model)

    def suggest_workflow(self, image_path: str | Path) -> str:
        """Suggest a processing workflow for the image.

        Args:
            image_path: Path to the image file.

        Returns:
            Detailed workflow suggestion.
        """
        prompt = """Based on this astrophotography image, suggest a complete processing workflow.

Format as numbered steps with:
- Tool/process name (PixInsight preferred)
- Key settings to consider
- Why this step is needed for THIS image

Focus on what this specific image needs, not a generic workflow."""

        prepared_path = self.image_handler.prepare_for_vision(image_path)
        return self.client.analyze_image(prepared_path, prompt, model=self.vision_model)

    def compare(self, before_path: str | Path, after_path: str | Path) -> str:
        """Compare two versions of an image.

        Args:
            before_path: Path to the original/before image.
            after_path: Path to the processed/after image.

        Returns:
            Comparison analysis.
        """
        # This requires sending two images - implementation depends on model support
        # For now, we'll analyze each separately and compare
        before_prepared = self.image_handler.prepare_for_vision(before_path)
        after_prepared = self.image_handler.prepare_for_vision(after_path)

        # Analyze the "after" image with comparison prompt
        prompt = f"""{COMPARISON_PROMPT}

Note: Analyze the current image, which is the "after" version.
Consider what processing steps were likely applied."""

        return self.client.analyze_image(after_prepared, prompt, model=self.vision_model)

    def identify_target(self, image_path: str | Path) -> str:
        """Identify the astronomical target in the image.

        Args:
            image_path: Path to the image file.

        Returns:
            Target identification.
        """
        prompt = """Identify the astronomical object(s) in this image:
1. Object name(s) and catalog designation(s) if recognizable
2. Object type (galaxy, nebula, star cluster, etc.)
3. Constellation location
4. Any notable features visible

If you cannot confidently identify the target, describe what type of object it appears to be."""

        prepared_path = self.image_handler.prepare_for_vision(image_path)
        return self.client.analyze_image(prepared_path, prompt, model=self.vision_model)


# Convenience function
def analyze_image(path: str | Path, question: str | None = None) -> str:
    """Analyze an astrophotography image.

    Args:
        path: Path to the image file.
        question: Optional specific question.

    Returns:
        Analysis text.
    """
    analyzer = AstroImageAnalyzer()
    result = analyzer.analyze(path, question)
    return result.analysis
