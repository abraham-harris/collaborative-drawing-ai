"""Expose the existing Flask app as one Vercel Python Function."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))


def _restore_skimage_stubs() -> None:
    """Vercel strips .pyi files, but scikit-image reads them at import time."""
    import lazy_loader

    original = lazy_loader.attach_stub
    bundled = Path(__file__).resolve().parent / "skimage_stubs"

    def attach_stub(package_name: str, filename: str):
        if package_name == "skimage" or package_name.startswith("skimage."):
            stub = Path(filename).with_suffix(".pyi")
            if not stub.is_file():
                fallback = bundled.joinpath(*package_name.split("."), "__init__.pyi")
                if fallback.is_file():
                    return original(package_name, str(fallback.with_suffix(".py")))
        return original(package_name, filename)

    lazy_loader.attach_stub = attach_stub


_restore_skimage_stubs()

from server import app  # noqa: E402
