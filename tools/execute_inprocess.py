"""Execute one notebook with a real IPython kernel in a fresh process."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import nbformat
from nbformat.v4 import output_from_msg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    path = args.notebook.resolve()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
    warnings.filterwarnings("ignore", message="Unexpected error discovering local network interfaces.*")
    from ipykernel.inprocess.manager import InProcessKernelManager

    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    manager = InProcessKernelManager()
    manager.start_kernel()
    client = manager.client()
    client.start_channels()
    try:
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            cell.outputs = []
            cell.execution_count = None
            message_id = client.execute(cell.source, store_history=True, allow_stdin=False)
            failed = False
            while True:
                message = client.get_iopub_msg(timeout=120)
                kind = message["header"]["msg_type"]
                if kind != "stream" and message.get("parent_header", {}).get("msg_id") != message_id:
                    continue
                content = message["content"]
                if kind == "execute_input":
                    cell.execution_count = content["execution_count"]
                elif kind in {"stream", "display_data", "execute_result", "error"}:
                    cell.outputs.append(output_from_msg(message))
                    failed = failed or kind == "error"
                elif kind == "clear_output":
                    if content.get("wait"):
                        raise RuntimeError("Deferred clear_output is unsupported in in-process execution.")
                    cell.outputs = []
                elif kind == "status" and content["execution_state"] == "idle":
                    break
            if failed:
                errors = [o for o in cell.outputs if o.output_type == "error"]
                raise RuntimeError(f"{path.name}, cell {index}: " + "\n".join("\n".join(o.traceback) for o in errors))
        notebook.metadata.language_info = {"name": "python", "version": sys.version.split()[0]}
        notebook.metadata.setdefault("engbayesopt", {})["execution_engine"] = "fresh-process IPython in-process kernel"
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
    finally:
        client.stop_channels()
        manager.shutdown_kernel()


if __name__ == "__main__":
    main()
