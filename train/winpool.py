"""multiprocessing pools whose workers open no console windows on Windows.

Workers run the base interpreter's pythonw.exe. A venv's own pythonw.exe is a
redirector that multiprocessing can't hand its pipe through (workers hang), so
we do what multiprocessing does for python.exe: launch the base pythonw and
point it at the venv with __PYVENV_LAUNCHER__."""
import multiprocessing as mp
import os
import sys


def hidden_context():
    """A spawn context with windowless workers (also for torch DataLoader's
    multiprocessing_context)."""
    ctx = mp.get_context("spawn")
    if sys.platform == "win32":
        base = getattr(sys, "_base_executable", sys.executable)
        pyw = os.path.join(os.path.dirname(base), "pythonw.exe")
        if os.path.exists(pyw):
            if os.path.normcase(base) != os.path.normcase(sys.executable):     # running in a venv
                os.environ["__PYVENV_LAUNCHER__"] = sys.executable
            ctx.set_executable(pyw)
    return ctx


def hidden_pool(workers, **kw):
    return hidden_context().Pool(workers, **kw)
