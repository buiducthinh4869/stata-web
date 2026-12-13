"""Language of the engine's own messages ('vi' or 'en'). Set by worker.js; Stata output itself stays in English."""
LANG = 'vi'


def tr(vi, en):
    return en if LANG == 'en' else vi
