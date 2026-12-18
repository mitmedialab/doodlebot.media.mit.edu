"""Merge a trio of sketches into one drawing with an OpenAI image model (via Parley).

TEMPORARY: Parley can't take images as input to an image model yet (it has no
image edits endpoint, and it strips OpenAI's image_generation tool from Responses
API requests), so for now the combine ignores the sketches and draws
COMBINE_TEST_PROMPT from text alone. That lets the rest of the pipeline
(vectorize, admin review, robots) run for real. Every trio gets the same kind of
drawing: never deploy this to the live installation.
"""

from .config import COMBINE_QUALITY, COMBINE_TEST_PROMPT
from .llms import openai_client


class Combine:
    @classmethod
    def openai_s3(cls, model_id: str, images: list[bytes], prompt: str) -> str:
        """Combine a trio of sketch PNGs (bytes, e.g. pulled from S3) into one
        image; returns it base64-encoded.

        TEMPORARY (see the module docstring): ``images`` and ``prompt`` are
        accepted but unused; the drawing comes from COMBINE_TEST_PROMPT."""
        resp = openai_client().images.generate(
            model=model_id,
            prompt=COMBINE_TEST_PROMPT,
            size="1024x1024",
            quality=COMBINE_QUALITY,
        )
        if not resp.data or resp.data[0].b64_json is None:
            raise RuntimeError("The image model returned no image")
        return resp.data[0].b64_json
