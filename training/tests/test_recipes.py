import pytest

from pvtrain.recipes import ALWAYS, PAPER_SETTINGS, RECIPES, get_recipe, train_args


def test_known_recipes():
    assert set(RECIPES) == {"quick", "paper"}
    assert get_recipe("paper").epochs == 500
    assert get_recipe("quick").epochs == 30


def test_unknown_recipe_names_the_known_ones():
    with pytest.raises(ValueError, match="quick, paper"):
        get_recipe("nope")


def test_train_args_of_the_paper_recipe():
    args = train_args(get_recipe("paper"))
    assert args["epochs"] == 500
    assert args["optimizer"] == "AdamW"
    assert args["amp"] is False
    assert all(args[k] == v for k, v in PAPER_SETTINGS.items())


def test_hue_and_saturation_jitter_are_always_off():
    for name in RECIPES:
        args = train_args(get_recipe(name))
        assert args["hsv_h"] == 0.0 and args["hsv_s"] == 0.0
    assert ALWAYS == {"hsv_h": 0.0, "hsv_s": 0.0}


def test_epochs_can_be_overridden():
    assert train_args(get_recipe("paper"), 3)["epochs"] == 3
    assert train_args(get_recipe("quick"), 0)["epochs"] == 0  # zero is a value, not "unset"
