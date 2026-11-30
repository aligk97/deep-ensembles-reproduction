"""Decode the checksum-pinned NotMNIST small archive without extracting its paths."""
from collections import Counter
from hashlib import md5, sha256
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import TensorDataset

URL = "https://zenodo.org/records/8274268/files/notMNIST_small.zip"
MD5 = "3de91fb69221d9c2d5c57387101ebc6c"
SHA256 = "998f1fcc5790cb4d2f577c7a93a7c192346b0d38e2310aae607a5e4a1d8fd019"
LETTERS = "ABCDEFGHIJ"


def load_small(path):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != SHA256 or md5(payload).hexdigest() != MD5:
        raise ValueError(f"Expected the Zenodo small archive, SHA-256 {SHA256}: {path}")
    samples, images, skipped = [], [], []
    with ZipFile(BytesIO(payload)) as archive:
        names = sorted(f.filename for f in archive.infolist() if not f.is_dir())
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive paths")
        for name in names:
            parts = PurePosixPath(name).parts
            if len(parts) != 3 or parts[0] != "notMNIST_small" or parts[1] not in tuple(LETTERS):
                raise ValueError(f"Unexpected small-archive entry: {name}")
            try:
                with Image.open(BytesIO(archive.read(name))) as im:
                    if im.size != (28, 28):
                        raise ValueError(f"Unexpected image dimensions {im.size}")
                    images.append(np.array(im.convert("L")))
            except (OSError, ValueError) as exc:
                skipped.append(dict(sample_id=name, reason=type(exc).__name__, detail=str(exc).split(" <")[0]))
                continue
            samples.append(dict(index=len(samples), sample_id=name, letter=parts[1]))
    pixels = torch.from_numpy(np.stack(images))
    # Index is used for alignment; letter annotations never enter the classification metric.
    dataset = TensorDataset(pixels[:, None].float().div_(255), torch.arange(len(pixels)))
    counts = Counter(r["letter"] for r in samples)
    if set(counts) != set(LETTERS):
        raise ValueError("Missing letter class")
    metadata = dict(url=URL, author="Yaroslav Bulatov", mirror="Zenodo 8274268",
                    md5=MD5, sha256=SHA256, archive_bytes=len(payload), files_discovered=len(names),
                    valid=len(samples), skipped=skipped, per_letter=dict(counts),
                    sampling="All successfully decoded 28x28 glyphs, sorted by archive path",
                    preprocessing="Pillow L, uint8 / 255, float32 [1,28,28], no inversion or normalization")
    return dataset, pixels, samples, metadata
