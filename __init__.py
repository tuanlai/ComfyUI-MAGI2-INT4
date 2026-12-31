"""Local INT4-ConvRot full-residency fork of MAGI-2-ComfyUI (RTX PRO 6000 96GB / 192GB RAM, FP8 text encoder)."""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

try:
    from .backend.advisor import register_routes as _register_advisor_routes

    _register_advisor_routes()

    from .backend.times import register_routes as _register_times_routes

    _register_times_routes()
except Exception:
    pass

WEB_DIRECTORY = "./web"

print(
    f"[ComfyUI-MAGI2-INT4-Local] Loaded local fork ({len(NODE_CLASS_MAPPINGS)} nodes): "
    "INT4-ConvRot full VRAM+RAM residency across prompts + FP8->BF16 streaming text encoder.",
    flush=True,
)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
