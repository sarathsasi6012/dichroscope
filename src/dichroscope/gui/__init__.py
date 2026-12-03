"""PyQt6 desktop application:  dichroscope gui [project folder]   (needs: pip install PyQt6)."""


def main(project=None):
    from .app import run
    return run(project)
