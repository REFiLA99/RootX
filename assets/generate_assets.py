"""
ROOTX – SmartFarm AI
Brand & Visual Asset Generator

Generates high-resolution PNG assets in assets/:
- assets/logo.png
- assets/images/hero_farm.png
- assets/images/sample_healthy_leaf.png
- assets/images/sample_blight_leaf.png
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

ASSETS_DIR = Path(__file__).resolve().parent
IMAGES_DIR = ASSETS_DIR / "images"


def generate_logo(out_path: Path) -> None:
    """Create a crisp modern ROOTX emblem (emerald leaf + root network)."""
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark-forest badge
    draw.rounded_rectangle([24, 24, 488, 488], radius=110, fill=(20, 83, 45, 255))
    draw.rounded_rectangle([34, 34, 478, 478], radius=100, outline=(134, 239, 172, 95), width=4)

    # Stylized soil horizon arc
    draw.arc([96, 255, 416, 420], start=195, end=345, fill=(187, 247, 208, 170), width=6)

    # Root circuit branches extending downward
    cx, cy = 256, 280
    root_branches = [
        [(cx, cy), (cx, 365), (cx - 18, 410)],
        [(cx, cy + 16), (cx - 65, 340), (cx - 100, 392)],
        [(cx, cy + 16), (cx + 65, 340), (cx + 100, 392)],
        [(cx - 42, 322), (cx - 48, 375)],
        [(cx + 42, 322), (cx + 48, 375)],
    ]
    for pts in root_branches:
        draw.line(pts, fill=(110, 231, 183, 235), width=8, joint="curve")
        ex, ey = pts[-1]
        draw.ellipse([ex - 9, ey - 9, ex + 9, ey + 9], fill=(250, 204, 21, 245))

    # Central glowing green leaf rising upward
    leaf_poly = [
        (256, 275),
        (170, 225),
        (165, 138),
        (256, 82),
        (347, 138),
        (342, 225),
    ]
    draw.polygon(leaf_poly, fill=(34, 197, 94, 255))
    # Right half highlight
    right_poly = [(256, 275), (256, 82), (347, 138), (342, 225)]
    draw.polygon(right_poly, fill=(74, 222, 128, 255))
    # Leaf midrib & veins
    draw.line([(256, 278), (256, 108)], fill=(236, 253, 245, 245), width=7)
    draw.line([(256, 205), (206, 170)], fill=(236, 253, 245, 210), width=5)
    draw.line([(256, 175), (306, 145)], fill=(236, 253, 245, 210), width=5)
    draw.line([(256, 235), (305, 204)], fill=(236, 253, 245, 210), width=5)

    img.save(out_path, "PNG")


def generate_hero_banner(out_path: Path) -> None:
    """Create a serene terraced smart-agriculture editorial banner."""
    w, h = 1280, 620
    img = Image.new("RGB", (w, h), (236, 253, 245))
    draw = ImageDraw.Draw(img)

    # Warm sunrise sky gradient
    for y in range(h):
        t = y / h
        r = int(236 * (1 - t) + 216 * t)
        g = int(253 * (1 - t) + 243 * t)
        b = int(245 * (1 - t) + 220 * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    # Golden sun glow
    sun = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(sun)
    sdraw.ellipse([860, 45, 1140, 325], fill=(253, 224, 71, 130))
    sdraw.ellipse([915, 100, 1085, 270], fill=(254, 240, 138, 210))
    sun = sun.filter(ImageFilter.GaussianBlur(14))
    img = Image.alpha_composite(img.convert("RGBA"), sun).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Layered rolling green hills & crop terraces
    hills = [
        ((0, 360), (320, 290), (700, 340), (1050, 270), (1280, 330), (1280, 620), (0, 620)),
    ]
    draw.polygon(hills[0], fill=(116, 198, 157))
    draw.polygon(
        [(0, 410), (260, 355), (620, 415), (960, 350), (1280, 405), (1280, 620), (0, 620)],
        fill=(64, 145, 108),
    )
    draw.polygon(
        [(0, 475), (340, 430), (760, 480), (1120, 435), (1280, 465), (1280, 620), (0, 620)],
        fill=(27, 67, 50),
    )

    # Smart field contour lines
    for offset in range(0, 120, 24):
        draw.arc([-100, 440 + offset, 1380, 760 + offset], start=185, end=355, fill=(183, 228, 199), width=2)

    # Subtle smart-sensor nodes
    nodes = [(230, 390), (540, 430), (880, 375), (1080, 420)]
    for i, (nx, ny) in enumerate(nodes):
        if i + 1 < len(nodes):
            draw.line([nodes[i], nodes[i + 1]], fill=(216, 243, 220), width=2)
        draw.ellipse([nx - 14, ny - 14, nx + 14, ny + 14], outline=(216, 243, 220), width=2)
        draw.ellipse([nx - 6, ny - 6, nx + 6, ny + 6], fill=(250, 204, 21))

    img.save(out_path, "PNG")


def generate_sample_leaves(healthy_path: Path, blight_path: Path) -> None:
    """Create two crisp sample leaf images so users can immediately test Disease Detection."""
    for is_healthy, out_path in [(True, healthy_path), (False, blight_path)]:
        img = Image.new("RGB", (320, 320), (244, 247, 244))
        draw = ImageDraw.Draw(img)

        # Leaf blade
        leaf_color = (46, 139, 64) if is_healthy else (84, 130, 58)
        draw.polygon(
            [(160, 280), (75, 200), (82, 100), (160, 36), (238, 100), (245, 200)],
            fill=leaf_color,
        )
        # Stem and midrib
        draw.line([(160, 305), (160, 50)], fill=(144, 198, 118), width=5)
        for dy in (100, 145, 190):
            draw.line([(160, dy), (110, dy - 26)], fill=(144, 198, 118), width=3)
            draw.line([(160, dy + 12), (210, dy - 14)], fill=(144, 198, 118), width=3)

        if not is_healthy:
            # Add brown necrotic lesions with yellow chlorotic halos for demo testing
            spots = [(125, 130, 22), (190, 165, 26), (135, 205, 19), (185, 110, 16), (155, 172, 18)]
            for sx, sy, sr in spots:
                draw.ellipse([sx - sr - 6, sy - sr - 6, sx + sr + 6, sy + sr + 6], fill=(202, 178, 56))
                draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(102, 56, 32))
                draw.ellipse([sx - sr // 2, sy - sr // 2, sx + sr // 2, sy + sr // 2], fill=(72, 38, 22))

        img.save(out_path, "PNG")


if __name__ == "__main__":
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    generate_logo(ASSETS_DIR / "logo.png")
    generate_hero_banner(IMAGES_DIR / "hero_farm.png")
    generate_sample_leaves(
        IMAGES_DIR / "sample_healthy_leaf.png",
        IMAGES_DIR / "sample_blight_leaf.png",
    )
    print("Generated ROOTX brand and sample assets in assets/")
