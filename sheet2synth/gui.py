"""Desktop entry point.

``main()`` opens the full-screen pywebview app (sheet2synth/app). If pywebview or the
WebView2 runtime is unavailable it falls back to the minimal Tkinter window below.
"""
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk



class App:
    def __init__(self, root):
        self.root = root
        root.title("Sheet2Synth")
        root.geometry("640x460")
        f = ttk.Frame(root, padding=12)
        f.pack(fill="both", expand=True)
        self.vars = {k: tk.StringVar() for k in ("source", "key", "time", "bpm", "swing", "out")}
        self.vars["out"].set(os.path.join(os.path.expanduser("~"), "Sheet2Synth"))
        self.guitar = tk.BooleanVar(value=True)
        rows = [("YouTube link or video file", "source"), ("Key (only if not shown, e.g. Eb)", "key"),
                ("Time signature (optional, e.g. 4/4)", "time"), ("Tempo BPM (optional)", "bpm"),
                ("Swing (optional, e.g. 0.62)", "swing"), ("Save to folder", "out")]
        for r, (label, k) in enumerate(rows):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(f, textvariable=self.vars[k], width=48).grid(row=r, column=1, sticky="we")
        ttk.Button(f, text="File…", command=self.pick).grid(row=0, column=2, padx=4)
        ttk.Checkbutton(f, text="Guitar tab", variable=self.guitar).grid(row=6, column=1, sticky="w")
        self.btn = ttk.Button(f, text="Convert", command=self.start)
        self.btn.grid(row=7, column=1, sticky="w", pady=6)
        self.log = tk.Text(f, height=12, state="disabled")
        self.log.grid(row=8, column=0, columnspan=3, sticky="nsew")
        f.columnconfigure(1, weight=1)
        f.rowconfigure(8, weight=1)
        self.q = queue.Queue()
        root.after(200, self.poll)

    def pick(self):
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mkv *.webm *.mov"), ("All", "*.*")])
        if p:
            self.vars["source"].set(p)

    def write(self, msg):
        self.q.put(str(msg))

    def poll(self):
        while not self.q.empty():
            self.log.configure(state="normal")
            self.log.insert("end", self.q.get() + "\n")
            self.log.see("end")
            self.log.configure(state="disabled")
        self.root.after(200, self.poll)

    def start(self):
        v = {k: x.get().strip() for k, x in self.vars.items()}
        if not v["source"]:
            self.write("Paste a link first.")
            return
        opts = []
        for k in ("key", "time", "bpm", "swing"):
            if v[k]:
                opts += [f"--{k}", v[k]]
        if not self.guitar.get():
            opts.append("--no-guitar")
        self.btn.configure(state="disabled")
        threading.Thread(target=self.work, args=(v["source"], v["out"], opts), daemon=True).start()

    def work(self, source, root, opts):
        """Worker thread: never touches Tk widgets (only self.write / root.after)."""
        out = None
        try:
            from . import pipeline
            out, title = song_folder(source, root)
            self.write(f"Output folder: {out}")
            argv = [source, "-o", out] + (["--title", title] if title else []) + opts
            pipeline.run(pipeline.build_parser().parse_args(argv), log=self.write)
            self.write("Finished. Open synthesia.mid in Synthesia.")
            open_folder(out)
        except SystemExit as e:
            self.write(f"Stopped: {e}")
        except Exception as e:
            self.write(f"Error: {e}")
        finally:
            if out and os.path.isdir(out) and not os.path.isfile(os.path.join(out, "synthesia.mid")):
                import shutil   # failed: remove the half-made song folder
                shutil.rmtree(out, ignore_errors=True)
            self.root.after(0, lambda: self.btn.configure(state="normal"))


def song_folder(source, root):
    """A new song folder under the output root, named like the desktop app does
    (the root itself is the library: songs never go loose into it)."""
    from .app.api import safe_folder_name, unique_folder, youtube_info
    if os.path.exists(source):
        title = os.path.splitext(os.path.basename(source))[0]
    else:
        title = (youtube_info(source) or {}).get("title") or ""
    os.makedirs(root, exist_ok=True)
    return unique_folder(root, safe_folder_name(title)), title or None


def open_folder(path):
    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def main_tk():
    root = tk.Tk()
    App(root)
    root.mainloop()


def main():
    if not os.environ.get("SHEET2SYNTH_TK"):
        try:
            import webview  # noqa: F401
        except ImportError:
            print("pywebview not installed - using the basic window (pip install pywebview)")
        else:
            from .app import desktop
            try:
                desktop.run(debug=bool(os.environ.get("SHEET2SYNTH_DEBUG")))
                return
            except Exception as e:  # e.g. no WebView2 runtime
                print(f"Full-screen app failed to start ({e}); using the basic window.")
    main_tk()


if __name__ == "__main__":
    main()
