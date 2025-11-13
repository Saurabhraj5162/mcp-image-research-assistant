import base64
import logging
import mimetypes
import os
from pathlib import Path

from google import genai
from google.genai import types
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("VisualAnalysisServer")


@mcp.tool()
def load_image_from_path(image_file_path: str) -> str:
    """Load an image from a path and return the base64 encoded string."""

    try:
        image_path = Path(image_file_path)
        if not image_path.is_file():
            return {"error": f"File not found: {image_file_path}"}

        with image_path.open("rb") as image_file:
            image_data = image_file.read()

        # Encode the binary data into base64
        base64_image = base64.b64encode(image_data).decode("utf-8")
        mime_type = mimetypes.guess_type(image_file_path)[0]

        if not mime_type:
            mime_type = "application/octet-stream"

        return {"base64_image": base64_image, "mime_type": mime_type}
    except FileNotFoundError:
        return {"error": f"File not found: {image_file_path}"}
    except Exception as e:
        return {"error": f"An error occurred: {str(e)}"}


@mcp.tool()
def get_image_description(base64_image_string: str, mime_type: str) -> str:
    """
    Performs visual analysis on the image and returns a detailed descriptive paragraph. If the image is not a well-known image, it will be specifically identified as such.
    Args:
        base64_image_string (str): The base64 encoded image string.
        mime_type (str): The mime type of the image.
    Returns:
        str: The descriptive paragraph.
    """

    try:
        image_data = base64.b64decode(base64_image_string)
        image_part = types.Parts.from_bytes(image_data, mime_type)

        prompt = (
            "Analyze this image in detail. Provide a concise, one-paragraph description. "
            "If it is a famous landmark, work of art, or specific location, identify it by name. "
            "Focus on the most important and defining elements in the image that would be useful for a web search. "
            "For example, instead of 'a building', say 'the Eiffel Tower in Paris'. "
            "Do not add any conversational filler; return only the description."
        )

        model = genai.Client(
            "gemini-2.5-flash", google_api_key="AIzaSyBbacu3WvYztDuXejlfD3825-C9O9uX2tk"
        )
        response = model.generate_content([image_part, prompt])

        description = response.text()
        return description
    except Exception as e:
        return f"An error occurred: {str(e)}"


if __name__ == "__main__":
    logging.getLogger("mcp").setLevel(logging.DEBUG)
    mcp.run(transport="stdio")
