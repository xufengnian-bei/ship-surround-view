"""Bundle a local ship viewer, its calibrated imagery and runtime in one HTML file."""
import argparse
import base64
import json
import mimetypes
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "viewer"
OUT = {
    "pohang": ROOT / "results/pohang/浦项运河动态环视.html",
    "wsbev": ROOT / "results/phase2/船舶环视.html",
}


def data_url(raw, mime):
    return "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")


def asset(path):
    path = SRC / path
    return data_url(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")


def embed_icons(source):
    return re.sub(r"url\((ui/[A-Za-z0-9-]+\.svg)\)", lambda m: "url(" + asset(m[1]) + ")", source)


def module_source(path, dependencies):
    def named(m):
        resolved = ((SRC / path).parent / m["path"]).resolve().relative_to(SRC.resolve())
        dependencies.append(resolved.as_posix())
        return m["lead"] + m["q"] + "vessel/" + resolved.as_posix() + m["q"]

    raw = (SRC / path).read_text()
    return re.sub(r"""(?P<lead>\bfrom\s+|\bimport\(\s*)(?P<q>['"])(?P<path>\./[^'"]+\.js)(?P=q)""",
                  named, embed_icons(raw))


def pack(dataset, out):
    if dataset == "pohang":
        page, main, tag = "index.html", "pohang-player.js", "clip-manifest"
        manifest = json.loads((SRC / "assets/pohang/manifest.json").read_text())
        manifest["clip"]["src"] = asset(manifest["clip"]["src"])
        coverage = manifest["clip"].get("coverage", {})
        for surface in ("plane", "bowl"):
            if surface in coverage:
                coverage[surface] = asset(coverage[surface])
    else:
        page, main, tag = "wsbev.html", "app.js", "frame-manifest"
        manifest = json.loads((SRC / "assets/manifest.json").read_text())
        for frame in manifest["frames"]:
            for key in ("plane", "bowl"):
                frame[key] = asset(frame[key])
            frame["originals"] = {k: asset(v) for k, v in frame["originals"].items()}

    html = embed_icons((SRC / page).read_text())
    html = re.sub(r'<link rel="stylesheet" href="(?:\./)?([\w./-]+\.css)"\s*/?>',
                  lambda m: "<style>" + embed_icons((SRC / m[1]).read_text()) + "</style>", html)
    pending = [main]
    imports = {}
    while pending:
        entry = pending.pop()
        specifier = "vessel/" + entry
        if specifier not in imports:
            code = module_source(entry, pending)
            imports[specifier] = data_url(code.encode(), "text/javascript")
    insert = '\n'.join([
        '<script type="importmap">' + json.dumps({"imports": imports}) + '</script>',
        '<script type="application/json" id="' + tag + '">' + json.dumps(manifest).replace("</", "<\\/") + '</script>',
        '<script type="module">import "vessel/' + main + '";</script>'
    ])
    entry = '<script type="module" src="./' + main + '"></script>'
    if html.count(entry) != 1:
        raise ValueError("Could not identify the viewer's module entry in " + page)
    html = re.sub(r"<script>if\(location\.protocol.*?</script>", "", html, flags=re.S)
    html = html.replace(entry, insert)
    licenses = "\n\n".join((SRC / f).read_text() for f in
                           ("vendor/SOURCE.txt", "vendor/THREE-LICENSE.txt", "ui/LICENSE-lucide.txt"))
    if dataset == "pohang":
        licenses += ("\n\nPohang Canal Dataset — Dongha Chung, Jonghwi Kim, Changyu Lee, Jinwhan Kim (KAIST)."
                     "\nhttps://registry.opendata.aws/pohang-canal-dataset/ — CC BY-NC 4.0"
                     "\nhttps://creativecommons.org/licenses/by-nc/4.0/\n"
                     "This viewer includes resampled, projected, stitched, and video-encoded camera imagery.")
    html = html.replace("</body>", '<script type="text/plain" id="licenses">' + licenses + '</script></body>')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"{out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=OUT, default="pohang")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    pack(args.dataset, args.out or OUT[args.dataset])
