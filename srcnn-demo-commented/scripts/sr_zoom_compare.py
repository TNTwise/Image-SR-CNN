#vibecoded slop
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_rgb_aligned(path: str | Path, target_size: Tuple[int, int] | None = None) -> Image.Image:
    """Load an image as RGB and optionally align its (width, height) to target_size."""
    img = Image.open(Path(path)).convert("RGB")
    if target_size is not None and img.size != target_size:
        img = img.resize(target_size, resample=Image.BICUBIC)
    return img


def get_font(size: int = 18) -> ImageFont.ImageFont:
    """Load a clean TrueType font if available, falling back to Pillow's default."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for font_path in candidates:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def auto_high_contrast_crop(gt_img: Image.Image, crop_w: int, crop_h: int) -> Tuple[int, int, int, int]:
    """Pick a crop box (x1, y1, x2, y2) with high edge/detail variance in Ground Truth."""
    w, h = gt_img.size
    crop_w = min(crop_w, w)
    crop_h = min(crop_h, h)
    if crop_w == w and crop_h == h:
        return (0, 0, w, h)

    gray = np.asarray(gt_img.convert("L"), dtype=np.float32)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy

    integral = grad.cumsum(axis=0).cumsum(axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant", constant_values=0)

    scores = (
        integral[crop_h : h + 1, crop_w : w + 1]
        - integral[0 : h + 1 - crop_h, crop_w : w + 1]
        - integral[crop_h : h + 1, 0 : w + 1 - crop_w]
        + integral[0 : h + 1 - crop_h, 0 : w + 1 - crop_w]
    )
    y1, x1 = np.unravel_index(np.argmax(scores), scores.shape)
    return (int(x1), int(y1), int(x1 + crop_w), int(y1 + crop_h))


def build_comparison(
    gt_path: str | Path,
    bicubic_path: str | Path,
    model_paths: Dict[str, str | Path],
    output_path: str | Path,
    crop_box: Tuple[int, int, int, int] | None = None,
    crop_size: Tuple[int, int] = (96, 96),
    zoom_scale: int = 4,
    zoom_resample: int = Image.NEAREST,
    box_color: Tuple[int, int, int] = (255, 50, 50),
    box_width: int = 3,
    padding: int = 16,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
    text_color: Tuple[int, int, int] = (20, 20, 20),
) -> None:
    """Create a zoomed comparison from direct file paths for GT, Bicubic, and SR models."""
    gt_img = load_rgb_aligned(gt_path)
    gt_size = gt_img.size
    bicubic_img = load_rgb_aligned(bicubic_path, target_size=gt_size)

    ordered_items = [("Ground Truth", gt_img), ("Bicubic", bicubic_img)]
    for name, m_path in model_paths.items():
        ordered_items.append((name, load_rgb_aligned(m_path, target_size=gt_size)))

    if crop_box is None:
        crop_box = auto_high_contrast_crop(gt_img, crop_size[0], crop_size[1])
    x1, y1, x2, y2 = crop_box
    patch_w, patch_h = x2 - x1, y2 - y1
    zoom_w, zoom_h = patch_w * zoom_scale, patch_h * zoom_scale

    zoomed_crops = []
    for label, img in ordered_items:
        patch = img.crop((x1, y1, x2, y2))
        zoomed = patch.resize((zoom_w, zoom_h), resample=zoom_resample)
        zoomed_crops.append((label, zoomed))

    gt_annotated = gt_img.copy()
    draw_gt = ImageDraw.Draw(gt_annotated)
    draw_gt.rectangle([x1, y1, x2, y2], outline=box_color, width=box_width)

    ref_scale = zoom_h / max(gt_size[1], 1)
    ref_w = max(1, int(round(gt_size[0] * ref_scale)))
    ref_h = zoom_h
    gt_ref_resized = gt_annotated.resize((ref_w, ref_h), resample=Image.BICUBIC)

    font = get_font(size=max(16, zoom_h // 14))
    label_h = max(28, int(zoom_h * 0.14))

    panels = [("Region (GT)", gt_ref_resized)] + zoomed_crops
    total_w = padding * (len(panels) + 1) + sum(p.width for _, p in panels)
    total_h = padding * 2 + label_h + zoom_h

    canvas = Image.new("RGB", (total_w, total_h), color=bg_color)
    draw = ImageDraw.Draw(canvas)

    cursor_x = padding
    for title, panel_img in panels:
        bbox = draw.textbbox((0, 0), title, font=font)
        text_w = bbox[2] - bbox[0]
        text_x = cursor_x + max(0, (panel_img.width - text_w) // 2)
        draw.text((text_x, padding), title, fill=text_color, font=font)

        panel_y = padding + label_h
        canvas.paste(panel_img, (cursor_x, panel_y))

        draw.rectangle(
            [cursor_x, panel_y, cursor_x + panel_img.width - 1, panel_y + panel_img.height - 1],
            outline=(180, 180, 180),
            width=1,
        )
        cursor_x += panel_img.width + padding

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved comparison to {out_path} (crop={crop_box}, zoom={zoom_scale}x)")


def run_multiple(entries: List[dict]) -> None:
    """Run build_comparison for a list of explicit path dictionaries."""
    for entry in entries:
        build_comparison(**entry)


if __name__ == "__main__":
    # Single comparison with direct paths
    build_comparison(
        gt_path="monarch.png",
        bicubic_path="monarch_2xbicubicdownscale.png",
        model_paths={
            "SRCNN 100 epochs": "out_srcnn_100.pth.png",
            "SRCNN 2200 epochs": "out_srcnn_2486.pth.png",
        },
        output_path="out/comparison_01.png",
        crop_box=None,       # Or pass (x1, y1, x2, y2)
        crop_size=(96, 96),
        zoom_scale=2,
    )

    # Or multiple image sets with arbitrary paths/names
    """run_multiple([
        {
            "gt_path": "data/a_hr.png",
            "bicubic_path": "data/a_lr_bicubic.png",
            "model_paths": {
                "Model A": "outputs/run1/a.png",
                "Model B": "outputs/run2/a_sr.png",
            },
            "output_path": "out/comp_a.png",
            "crop_box": (120, 80, 216, 176),
            "zoom_scale": 4,
        },
        {
            "gt_path": "data/b_hr.png",
            "bicubic_path": "data/b_lr_bicubic.png",
            "model_paths": {
                "Model A": "outputs/run1/b.png",
                "Model B": "outputs/run2/b_sr.png",
            },
            "output_path": "out/comp_b.png",
            "crop_box": None,
            "crop_size": (96, 96),
            "zoom_scale": 4,
        },
    ])"""