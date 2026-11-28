"""Publish a tagged workspace, resuming from the crates.io sparse index."""

import json
import math
import os
import re
import subprocess
import sys
import time
import tomllib
from email.utils import parsedate_to_datetime
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def retry_delay(hint):
    if hint:
        if hint.isdecimal():
            return int(hint) + 2
        try:
            seconds = parsedate_to_datetime(hint).timestamp() - time.time()
            return max(2, math.ceil(seconds) + 2)
        except (ValueError, OverflowError):
            pass
    # The initial-publish limit can take ten minutes to replenish.
    return 610


def wait_for_rate_limit(hint, deadline):
    delay = retry_delay(hint)
    if time.monotonic() + delay >= deadline:
        raise RuntimeError("crates.io rate limit exceeds the two-hour retry budget")
    print(f"crates.io rate limit reached. Retrying in {delay}s.", flush=True)
    time.sleep(delay)


def published(name, version, deadline):
    lower = name.lower()
    if len(lower) <= 2:
        prefix = str(len(lower))
    elif len(lower) == 3:
        prefix = f"3/{lower[0]}"
    else:
        prefix = f"{lower[:2]}/{lower[2:4]}"
    request = Request(
        f"https://index.crates.io/{prefix}/{lower}",
        headers={"Cache-Control": "no-cache", "User-Agent": "splice-kernel-release"},
    )
    while True:
        try:
            with urlopen(request, timeout=30) as response:
                for line in response:
                    entry = json.loads(line)
                    if entry["vers"] == version:
                        if entry["yanked"]:
                            raise RuntimeError(f"{name}@{version} is yanked on crates.io")
                        return True
                return False
        except HTTPError as error:
            if error.code == 404:
                return False
            if error.code != 429:
                raise
            wait_for_rate_limit(error.headers.get("Retry-After"), deadline)


def release_order(version):
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version=1"]
    ))
    packages = {}
    for package in metadata["packages"]:
        registries = package["publish"]
        if registries is not None and "crates-io" not in registries:
            continue
        name = package["name"]
        if package["version"] != version:
            raise RuntimeError(f"{name}@{package['version']} must use workspace version {version}")
        packages[name] = package
    if not packages:
        raise RuntimeError("no workspace crates are configured for crates.io")

    # Cargo drops dev-dependencies that have a path and no version from its archives.
    dependencies = {
        name: [
            dep["name"] for dep in package["dependencies"]
            if dep.get("path") is not None and dep["name"] in packages
            and (dep["kind"] != "dev" or dep["req"] != "*")
        ]
        for name, package in packages.items()
    }
    return tuple(TopologicalSorter(dependencies).static_order())


def publish_crate(name, version, deadline):
    command = ["cargo", "publish", "--locked", "--registry", "crates-io", "-p", name]
    while not published(name, version, deadline):
        output = []
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        ) as cargo:
            for line in cargo.stdout:
                print(line, end="", flush=True)
                output.append(line)
            status = cargo.wait()
        if status == 0:
            index_deadline = time.monotonic() + 5 * 60
            while not published(name, version, deadline):
                if time.monotonic() >= index_deadline:
                    raise RuntimeError(f"{name}@{version} was uploaded but is not in the index yet")
                time.sleep(5)
            return 0

        log = "".join(output)
        if not re.search(r"\b(?:status|HTTP|got)\s+429\b", log, re.IGNORECASE):
            return status
        # Cargo reports the server's retry time in the error body.
        hint = re.search(
            r"try again after\s+([A-Za-z]{3},\s+\d{1,2}\s+[A-Za-z]{3}\s+\d{4}"
            r"\s+\d{2}:\d{2}:\d{2}\s+GMT)",
            log, re.IGNORECASE,
        )
        wait_for_rate_limit(" ".join(hint[1].split()) if hint else None, deadline)

    print(f"{name}@{version} is already on crates.io", flush=True)
    return 0


def publish(tag):
    with Path("Cargo.toml").open("rb") as manifest:
        version = tomllib.load(manifest)["workspace"]["package"]["version"]
    if tag != f"v{version}":
        raise RuntimeError(f"release tag {tag!r} must match workspace version v{version}")
    if not os.environ.get("CARGO_REGISTRY_TOKEN"):
        raise RuntimeError("set the CARGO_REGISTRY_TOKEN GitHub Actions secret")

    # Verify each crate against indexed dependencies to avoid Cargo's temporary workspace registry.
    deadline = time.monotonic() + 2 * 60 * 60
    for name in release_order(version):
        status = publish_crate(name, version, deadline)
        if status:
            return status
    return 0


if __name__ == "__main__":
    try:
        sys.exit(publish(sys.argv[1]))
    except (RuntimeError, OSError, CycleError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
