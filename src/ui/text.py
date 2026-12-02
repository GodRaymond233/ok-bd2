"""Translate project UI text using the configured ok-script catalog."""

from ok import og


def tr(text):
    translator = getattr(getattr(og, "app", None), "tr", None)
    return translator(text) if translator is not None else text
