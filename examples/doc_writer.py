"""Doc writer (P2 dynamic tool). Drop this file into /workspace/tools/ and
POST /tools/sync on core — it becomes a tool every agent can use.

Assembles a markdown document from workspace text files.
"""
TOOL = {
    "name": "doc_writer",
    "desc": "concatenate workspace text files into one markdown document",
    "required": ["files", "output"],
}


def run(files, output):
    import os
    import pathlib
    ws = pathlib.Path(os.environ.get("WORKSPACE", "/workspace")).resolve()

    def confined(rel):
        p = (ws / rel).resolve()
        return p if p.is_relative_to(ws) else None   # startswith() passes ws_evil/x

    parts = []
    for f in files:
        p = confined(f)
        if p is None or not p.is_file():
            return {"rc": -6, "stderr": f"not a workspace file: {f}"}
        parts.append(p.read_text(errors="replace"))
    text = "\n\n".join(parts)
    if not text.strip():
        return {"rc": -6, "stderr": "all source files empty"}
    out = confined(output)                           # absolute output wrote anywhere
    if out is None:
        return {"rc": -6, "stderr": f"output must be inside the workspace: {output}"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return {"bytes": len(text), "sections": len(parts), "output": output}
