"""fileio.py -- saving figures on a Windows / ownCloud folder.

Windows refuses to overwrite a file that another program holds open (image viewer, PowerPoint) or that the
ownCloud client is syncing at that moment: OSError [Errno 22] 'Invalid argument' or [Errno 13] 'Permission
denied'. save_figure() retries a few times and, if the file stays locked, writes '<name>__new.png' next to it
and prints a warning instead of stopping the whole run.
"""
import os
import time


def save_figure(fig, path, retries=3, wait=1.5, **kw):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    last = None
    for _ in range(retries):
        try:
            fig.savefig(path, **kw)
            return path
        except (OSError, PermissionError) as e:
            last = e
            time.sleep(wait)
    root, ext = os.path.splitext(path)
    alt = f"{root}__new{ext}"
    try:
        fig.savefig(alt, **kw)
        print(f"       WARNING: {os.path.basename(path)} is locked (open in another program or being synced: {last}); "
              f"saved as {os.path.basename(alt)} - close the file and rerun to update the original")
        return alt
    except (OSError, PermissionError) as e:
        print(f"       WARNING: could not save {os.path.basename(path)} ({e}) - figure skipped")
        return None


def new_figure(nrows=1, ncols=1, figsize=None, **kw):
    """(Figure, axes) without pyplot: no backend switch, safe inside a Qt application and in notebooks."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=figsize)
    return fig, fig.subplots(nrows, ncols, **kw)
