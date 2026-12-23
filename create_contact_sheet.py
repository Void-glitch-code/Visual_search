from pathlib import Path
from PIL import Image, ImageDraw
import math

root = Path("Image&Data/validation/candidates/footwear")
files = [
    root / "worn/commons_61847241_8b31300779.jpg",
    root / "worn/commons_92327490_df5b885fce.jpg",
    root / "lifestyle/commons_147924776_f505d63180.jpg",
    root / "lifestyle/commons_147924781_16fe0613c5.jpg",
    root / "mixed/commons_233534_40a349442f.jpg",
    root / "mixed/commons_23337601_8d71041fef.jpg",
]

thumb_w, thumb_h = 400, 300
cell_w, cell_h = 430, 345
cols = 2
rows = math.ceil(len(files) / cols)

sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
draw = ImageDraw.Draw(sheet)

for i, path in enumerate(files):
    if not path.exists():
        print("Missing:", path)
        continue

    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((thumb_w, thumb_h))
        x = (i % cols) * cell_w
        y = (i // cols) * cell_h
        sheet.paste(img, (x + (thumb_w-img.width)//2, y))
        draw.text((x + 5, y + 305), f"{path.parent.name}: {path.name}", fill="black")

output = Path("Image&Data/validation/footwear_review.jpg")
sheet.save(output, quality=92)
print("Contact sheet saved:", output.resolve())
