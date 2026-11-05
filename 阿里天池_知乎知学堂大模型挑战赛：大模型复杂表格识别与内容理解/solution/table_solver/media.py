"""Image conversion only; called after the cloud runtime gate."""
import base64
import hashlib
import io
import json
import threading
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

_CACHE_LOCK = threading.Lock()


def _write_atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="render-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _rgb(image):
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "P"):
        foreground = image.convert("RGBA")
        background = Image.new("RGBA", foreground.size, "white")
        background.alpha_composite(foreground)
        return background.convert("RGB")
    return image.convert("RGB")


def prepare_pages(file_path, cache_dir, dpi=200):
    # Identical documents under different filenames share a render cache.
    with _CACHE_LOCK:
        return _prepare_pages(file_path, cache_dir, dpi)


def _prepare_pages(file_path, cache_dir, dpi=200):
    path = Path(file_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    directory = Path(cache_dir) / f"{digest}-dpi{dpi}-v1"
    index = directory / "pages.json"
    if index.exists():
        cached = json.loads(index.read_text(encoding="utf-8"))
        if all((directory / name).is_file() for name in cached):
            return [directory / name for name in cached]
    directory.mkdir(parents=True, exist_ok=True)
    names = []
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as document:
            for number, page in enumerate(document, 1):
                name = f"page-{number:04d}.png"
                _write_atomic(directory / name, page.get_pixmap(dpi=dpi, alpha=False).tobytes("png"))
                names.append(name)
    else:
        with Image.open(path) as source:
            stream = io.BytesIO()
            _rgb(source).save(stream, format="PNG")
            _write_atomic(directory / "page-0001.png", stream.getvalue())
        names.append("page-0001.png")
    _write_atomic(index, json.dumps(names).encode("utf-8"))
    return [directory / name for name in names]


def image_item(image, max_pixels=16777216):
    image = _rgb(image)
    limit = min(max_pixels, 16777216)
    if image.width * image.height > limit:
        ratio = (limit / (image.width * image.height)) ** 0.5
        image = image.resize((max(1, int(image.width * ratio)), max(1, int(image.height * ratio))), Image.Resampling.LANCZOS)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    mime = "image/png"
    if len(stream.getvalue()) > 7_000_000:
        stream = io.BytesIO()
        image.save(stream, format="JPEG", quality=95, subsampling=0)
        mime = "image/jpeg"
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    if len(encoded) > 10_000_000:
        raise ValueError("Image exceeds the API base64 limit; use smaller page tiles.")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"},
            "min_pixels": 65536, "max_pixels": max(65536, min(limit, image.width * image.height))}


def page_messages(pages, max_pixels=16777216, detailed=False):
    items = []
    for number, path in enumerate(pages, 1):
        items.append({"type": "text", "text": f"原始文档第 {number} 页（整页）"})
        with Image.open(path) as opened:
            image = _rgb(opened)
            items.append(image_item(image, max_pixels))
            if detailed and max(image.size) >= 1800:
                w, h = image.size
                for tile, box in enumerate(((0, 0, int(w*.56), int(h*.56)),
                    (int(w*.44), 0, w, int(h*.56)),
                    (0, int(h*.44), int(w*.56), h), (int(w*.44), int(h*.44), w, h)), 1):
                    items.append({"type": "text", "text": f"第 {number} 页局部 {tile}/4；行列坐标仍以整张逻辑表为准，结合前面的整页读取表头。"})
                    items.append(image_item(image.crop(box), max_pixels))
    return items
