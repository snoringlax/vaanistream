# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Download the starter noise / impulse-response mix for neural VAD training."""

from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from neural_vad.config import (
    DEMAND_URL,
    LIBRIVAD_NOISE_URL,
    MUSAN_URL,
    RIRS_URL,
)


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"already present: {dest}")
        return dest
    print(f"downloading {url} -> {dest}")
    urlretrieve(url, dest)
    return dest


def _extract(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip" or archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(out_dir)
        return
    if archive.name.endswith(".tar.gz") or archive.suffixes[-2:] == [".tar", ".gz"]:
        with tarfile.open(archive, "r:gz") as handle:
            handle.extractall(out_dir)
        return
    raise ValueError(f"unsupported archive: {archive}")


def download_starter(out_dir: Path, include_musan: bool = False, include_demand: bool = False) -> None:
    """Fetch room impulse responses and a compact noise pack.

    MUSAN is about 11 GB and DEMAND is several gigabytes, so the starter mix
    downloads OpenSLR room impulse responses plus the LibriVAD noise archive.
    Pass ``include_musan`` or ``include_demand`` when disk and bandwidth allow.
    Speech corpora stay on Hugging Face and are streamed at train time.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    archives = out_dir / "archives"

    rir_zip = _download(RIRS_URL, archives / "rirs_noises.zip")
    _extract(rir_zip, out_dir / "rir")

    try:
        noise_zip = _download(LIBRIVAD_NOISE_URL, archives / "librivad_noises.zip")
        _extract(noise_zip, out_dir / "noise")
    except Exception as exc:
        print(f"LibriVAD noise download skipped: {exc}")

    if include_musan:
        musan = _download(MUSAN_URL, archives / "musan.tar.gz")
        _extract(musan, out_dir / "noise")
    if include_demand:
        try:
            demand = _download(DEMAND_URL, archives / "DEMAND.zip")
            _extract(demand, out_dir / "noise")
        except Exception as exc:
            print(f"DEMAND download skipped: {exc}")

    readme = out_dir / "README.txt"
    readme.write_text(
        "\n".join(
            [
                "Starter mix for neural_vad training.",
                "speech: stream Hugging Face datasets at train time",
                "  LibriVAD/LibriVAD",
                "  ARTPARK-IISc/Vaani",
                "  ai4bharat/kathbath",
                "  sorika-labs/vaani-v3-dataset",
                "noise: ./noise",
                "rir: ./rir",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"starter mix ready under {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download neural VAD starter data")
    parser.add_argument("--out", type=str, default="data/neural_vad")
    parser.add_argument("--starter", action="store_true", default=True)
    parser.add_argument("--musan", action="store_true", help="also download full MUSAN (~11 GB)")
    parser.add_argument("--demand", action="store_true", help="also download DEMAND")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    download_starter(Path(args.out), include_musan=args.musan, include_demand=args.demand)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
