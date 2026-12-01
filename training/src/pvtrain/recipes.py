"""Training settings. A recipe is the number of epochs and the Ultralytics arguments that go with it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Recipe:
    epochs: int
    settings: dict[str, Any] = field(default_factory=dict)


# The training settings of the DM-PV paper (Wang et al., Remote Sensing 18(15):2607, 2026, Tables 1-2), as far as it
# states them. Not stated there and left at the Ultralytics default: mosaic, early stopping (patience 100).
PAPER_SETTINGS: dict[str, Any] = {
    "optimizer": "AdamW",
    "lr0": 0.002,
    "warmup_epochs": 5,
    "cos_lr": True,
    "amp": False,  # full precision, as in the paper
    "fliplr": 0.5,
    "flipud": 0.5,
    "degrees": 10.0,
    "translate": 0.1,
    "scale": 0.5,
}

# Hue and saturation jitter would scramble a false-colour temperature palette, so it is always off.
ALWAYS: dict[str, Any] = {"hsv_h": 0.0, "hsv_s": 0.0}

RECIPES: dict[str, Recipe] = {
    "quick": Recipe(30, {}),  # Ultralytics defaults, enough to compare architectures and to see that a run works
    "paper": Recipe(500, PAPER_SETTINGS),  # the paper's settings, up to 500 epochs (early stopping may end it sooner)
}


def get_recipe(name: str) -> Recipe:
    try:
        return RECIPES[name]
    except KeyError:
        raise ValueError(f"unknown recipe {name!r} (known: {', '.join(RECIPES)})") from None


def train_args(recipe: Recipe, epochs: int | None = None) -> dict[str, Any]:
    """The Ultralytics arguments of a recipe, with the number of epochs overridden when `epochs` is given."""
    return {"epochs": epochs if epochs is not None else recipe.epochs, **ALWAYS, **recipe.settings}
