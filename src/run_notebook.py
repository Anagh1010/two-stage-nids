"""In-process Jupyter notebook executor (no ZMQ sockets required)."""

from __future__ import annotations

import argparse
import base64
import io
import os
from contextlib import redirect_stdout
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat


def execute_notebook_inplace(nb_path: str | Path) -> None:
    nb_file = Path(nb_path).resolve()
    nb = nbformat.read(nb_file, as_version=4)
    orig_cwd = os.getcwd()
    os.chdir(nb_file.parent)
    ns: dict = {}

    try:
        exec_count = 0
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            exec_count += 1
            cell.execution_count = exec_count
            outputs = []
            buf = io.StringIO()

            def _display(obj):
                data = {"text/plain": repr(obj)}
                if hasattr(obj, "_repr_html_"):
                    data["text/html"] = obj._repr_html_()
                outputs.append(nbformat.v4.new_output("display_data", data=data))

            def _show(*args, **kwargs):
                for num in plt.get_fignums():
                    fig = plt.figure(num)
                    img_buf = io.BytesIO()
                    fig.savefig(img_buf, format="png", bbox_inches="tight", dpi=150)
                    b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")
                    outputs.append(
                        nbformat.v4.new_output("display_data", data={"image/png": b64})
                    )
                plt.close("all")

            ns["display"] = _display
            orig_show = plt.show
            plt.show = _show
            try:
                with redirect_stdout(buf):
                    exec(compile(cell.source, f"<cell {exec_count}>", "exec"), ns)
            finally:
                plt.show = orig_show

            txt = buf.getvalue()
            if txt:
                outputs.insert(
                    0, nbformat.v4.new_output("stream", name="stdout", text=txt)
                )
            cell.outputs = outputs
            print(f"Executed cell {exec_count}/{sum(1 for c in nb.cells if c.cell_type == 'code')}")
    finally:
        os.chdir(orig_cwd)

    nbformat.write(nb, nb_file)
    print(f"Saved executed notebook: {nb_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a notebook in-process.")
    parser.add_argument("notebook", type=str)
    args = parser.parse_args()
    execute_notebook_inplace(args.notebook)


if __name__ == "__main__":
    main()
