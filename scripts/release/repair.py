# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
"""Replace assets on the exact release approved by the preflight job."""
import json
import os
from pathlib import Path
import subprocess

from preflight import api, check_tag, context, pinned_id, repair_id, require


FILES = ("tkm-windows-x64.zip", "tkm-linux-x64.tar.gz",
         "tkm-sdk-windows-x64.zip", "tkm-sdk-linux-x64.tar.gz", "SHA256SUMS.txt")


def asset_id(asset):
    identifier = asset.get("id")
    require(type(identifier) is int and identifier > 0, "invalid asset ID")
    return identifier


def inventory(identifier, get):
    pages = get(f"releases/{identifier}/assets?per_page=100", pages=True)
    require(isinstance(pages, list) and pages and all(isinstance(p, list) for p in pages),
            "invalid asset listing")
    assets = {}
    for page in pages:
        for asset in page:
            name = asset["name"]
            if name in FILES:
                old_id = asset_id(asset)
                require(name not in assets and old_id not in assets.values(), "ambiguous release assets")
                assets[name] = old_id
    return assets


def upload_endpoint(identifier, tag, head, get):
    check_tag(tag, head, get)
    release = get(f"releases/{identifier}")
    repair_id(release, tag, identifier)
    # Only send the payload to GitHub's upload endpoint for this repository and ID.
    url = release["upload_url"].partition("{")[0]
    repo = os.environ["GITHUB_REPOSITORY"]
    require(url == f"https://uploads.github.com/repos/{repo}/releases/{identifier}/assets",
            "unexpected release upload URL")
    return url


def delete(old_id):
    route = f"repos/{os.environ['GITHUB_REPOSITORY']}/releases/assets/{old_id}"
    subprocess.run(["gh", "api", "--method", "DELETE", route], check=True)


def upload(endpoint, path):
    return json.loads(subprocess.check_output([
        "gh", "api", "--method", "POST", f"{endpoint}?name={path.name}",
        "-H", "Content-Type: application/octet-stream", "--input", str(path)]))


def replace_assets(folder, identifier, tag, head, *, get=api, remove=delete, send=upload):
    for name in FILES:
        path = folder / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size, f"missing {name}")
    expected = inventory(identifier, get)
    # The manifest goes last. Never look up an upload destination by tag.
    for name in FILES:
        path = folder / name
        endpoint = upload_endpoint(identifier, tag, head, get)
        require(inventory(identifier, get) == expected, "release assets changed during repair")
        if name in expected:
            remove(expected[name])
            endpoint = upload_endpoint(identifier, tag, head, get)
        receipt = send(endpoint, path)
        require(receipt["state"] == "uploaded" and receipt["name"] == name
                and receipt["size"] == path.stat().st_size, f"incomplete upload: {name}")
        expected[name] = asset_id(receipt)
    upload_endpoint(identifier, tag, head, get)
    require(inventory(identifier, get) == expected, "release assets changed during repair")


def main():
    mode, tag, head = context()
    require(mode == "repair" and tag == os.environ["TARGET_TAG"], "unconfirmed repair")
    replace_assets(Path.cwd(), pinned_id(os.environ), tag, head)


if __name__ == "__main__":
    main()
