"""Supported classes. The order here *is* the model output order."""
from __future__ import annotations

# Source folder name in PlantVillage -> display name. Order defines class indices.
SOURCE_TO_DISPLAY: dict[str, str] = {
    "Tomato___healthy": "Healthy",
    "Tomato___Early_blight": "Early blight",
    "Tomato___Late_blight": "Late blight",
    "Tomato___Leaf_Mold": "Leaf mold",
}
SOURCE_LABELS: tuple[str, ...] = tuple(SOURCE_TO_DISPLAY)
DISPLAY_LABELS: tuple[str, ...] = tuple(SOURCE_TO_DISPLAY.values())
HEALTHY_INDEX = 0
NUM_CLASSES = len(SOURCE_LABELS)


def index_of(source_label: str) -> int:
    try:
        return SOURCE_LABELS.index(source_label)
    except ValueError as exc:
        raise KeyError(f"Unsupported class folder: {source_label!r}") from exc


def display(source_label: str) -> str:
    return SOURCE_TO_DISPLAY[source_label]


def check_label_order(saved: list[str] | tuple[str, ...]) -> None:
    """Fail clearly if a checkpoint was trained with a different label order."""
    if tuple(saved) != SOURCE_LABELS:
        raise ValueError(
            "Checkpoint label order does not match this code: "
            f"checkpoint={list(saved)} expected={list(SOURCE_LABELS)}. Re-run prepare."
        )
