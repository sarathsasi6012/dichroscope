"""PyQt6 desktop application:  xmcdtools gui [project folder]   (needs: pip install PyQt6)."""


def main(project=None):
    from .app import run
    return run(project)
