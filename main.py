import os
import requests
import numpy as np
from fastapi import FastAPI, HTTPException, Header, Response
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
from dotenv import load_dotenv
import traceback

load_dotenv()

API_KEY = os.getenv("API_KEY")

app = FastAPI(title="Image Caption & Crop API")


class ImageRequest(BaseModel):
    image_url: str


def generate_caption():
    """Return a random 3-word caption."""
    captions = [
        "Confident Bald Man",
        "Desert Sunset Portrait",
        "Serious Man Outdoors",
        "Strong Man Standing",
        "Stylish Sunglasses Look"
    ]
    return np.random.choice(captions)


def download_image(url: str):
    """Download image from URL and convert to RGB."""
    try:
        response = requests.get(url, timeout=10)
        if response.status_code != 200:
            raise HTTPException(status_code=400, detail="Could not download image")
        return Image.open(BytesIO(response.content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to fetch or open image")


def center_crop(image: Image.Image):
    """Center crop the image to a square."""
    width, height = image.size
    min_dim = min(width, height)
    left = (width - min_dim) / 2
    top = (height - min_dim) / 2
    right = (width + min_dim) / 2
    bottom = (height + min_dim) / 2
    return image.crop((left, top, right, bottom))


def add_caption(image: Image.Image, caption: str):
    """Overlay a caption at the bottom center of the image."""
    draw = ImageDraw.Draw(image)
    width, height = image.size

    # Use default font (safe for Windows)
    font = ImageFont.load_default()

    # Use textbbox for width/height (Pillow 10+ compatible)
    bbox = draw.textbbox((0, 0), caption, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    # Bottom-center coordinates
    x = (width - text_width) / 2
    y = height - text_height - 20

    # Draw black rectangle behind text
    draw.rectangle(
        [(x - 10, y - 10), (x + text_width + 10, y + text_height + 10)],
        fill="black"
    )

    # Draw white text
    draw.text((x, y), caption, fill="white", font=font)

    return image


@app.post("/process-image")
def process_image(request: ImageRequest, x_api_key: str = Header(None)):
    """Process the image: download, crop, add caption, return image."""
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    try:
        # Download image
        image = download_image(request.image_url)

        # Center crop
        cropped = center_crop(image)

        # Generate caption
        caption = generate_caption()

        # Add caption to image
        final_image = add_caption(cropped, caption)

        # Convert to bytes
        img_bytes = BytesIO()
        final_image.save(img_bytes, format="JPEG")
        img_bytes.seek(0)

        # Return image + caption header
        return Response(
            content=img_bytes.read(),
            media_type="image/jpeg",
            headers={"X-Caption": caption}
        )

    except Exception as e:
        # Print full traceback in terminal for debugging
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
