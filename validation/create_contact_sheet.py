
from pathlib import Path
from PIL import Image, ImageDraw
import math

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "Image&Data" / "validation" / "candidates"
OUTPUT = ROOT / "Image&Data" / "validation" / "metadata" / "contact_sheet.jpg"

files = sorted(IMAGE_DIR.rglob("*.jpg"))

if not files:
    raise RuntimeError("No candidate images found.")

cell_width = 320
cell_height = 260
columns = 3
rows = math.ceil(len(files) / columns)

sheet = Image.new(
    "RGB",
    (columns * cell_width, rows * cell_height),
    "white",
)
draw = ImageDraw.Draw(sheet)

for index, path in enumerate(files):
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail((cell_width - 20, 200))

    x = (index % columns) * cell_width
    y = (index // columns) * cell_height

    sheet.paste(image, (x + 10, y + 10))
    label = f"{path.parent.name}/{path.name[:25]}"
    draw.text((x + 10, y + 215), label, fill="black")

sheet.save(OUTPUT, quality=90)

print(f"Created contact sheet: {OUTPUT}")
print(f"Images included: {len(files)}")
