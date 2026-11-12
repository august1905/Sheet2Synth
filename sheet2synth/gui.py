"""Minimal desktop window: paste a link, press Convert."""
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from . import pipeline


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
        argv = [v["source"], "-o", v["out"]]
        for k in ("key", "time", "bpm", "swing"):
            if v[k]:
                argv += [f"--{k}", v[k]]
        if not self.guitar.get():
            argv.append("--no-guitar")
        self.btn.configure(state="disabled")
        threading.Thread(target=self.work, args=(argv, v["out"]), daemon=True).start()

    def work(self, argv, out):
        try:
            ap_args = pipeline.build_parser().parse_args(argv)
            pipeline.run(ap_args, log=self.write)
            self.write("Finished. Open synthesia.mid in Synthesia.")
            open_folder(out)
        except SystemExit as e:
            self.write(f"Stopped: {e}")
        except Exception as e:
            self.write(f"Error: {e}")
        finally:
            self.btn.configure(state="normal")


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


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
