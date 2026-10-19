"""Checks of the Hugging Face Arrow reader on a tiny fake cache. Run: python tests/test_hf_data.py (or pytest)."""
import io
import os
import pickle
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import hf_data  # noqa: E402

SCHEMA = pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("label", pa.int64())])


def png(value, mode="L"):
    buf = io.BytesIO()
    Image.new(mode, (4, 4), value).save(buf, format="PNG")
    return buf.getvalue()


def write(path, values, labels):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    images = [{"bytes": png(v), "path": None} for v in values]
    table = pa.table({"image": images, "label": labels}, schema=SCHEMA)
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, SCHEMA) as writer:
        writer.write_table(table)


def fake_cache(root):
    """DTD in two test shards plus a train file that must be ignored; MNIST in one test file."""
    dtd = os.path.join(root, "tanganke___dtd", "default", "0.0.0", "abc")
    write(os.path.join(dtd, "dtd-test-00001-of-00002.arrow"), [30, 40], [3, 4])
    write(os.path.join(dtd, "dtd-test-00000-of-00002.arrow"), [10, 20], [1, 2])
    write(os.path.join(dtd, "dtd-train.arrow"), [99], [9])
    mnist = os.path.join(root, "ylecun___mnist", "mnist", "0.0.0", "def")
    write(os.path.join(mnist, "mnist-test.arrow"), [7], [7])


def test_shards_in_order_rgb_and_labels():
    with tempfile.TemporaryDirectory() as root:
        fake_cache(root)
        files = hf_data.find_test_files(root, "DTD")
        assert [os.path.basename(f) for f in files] == ["dtd-test-00000-of-00002.arrow", "dtd-test-00001-of-00002.arrow"]
        ds = hf_data.HFArrowDataset(files, lambda im: im)
        assert len(ds) == 4 and ds.labels.tolist() == [1, 2, 3, 4]
        for i, v in enumerate([10, 20, 30, 40]):
            image, label = ds[i]
            assert image.mode == "RGB" and np.asarray(image)[0, 0].tolist() == [v] * 3 and label == i + 1


def first_pixel(im):  # module level: a lambda transform cannot be pickled
    return np.asarray(im)[0, 0].tolist()


def test_pickled_dataset_reopens_files():
    with tempfile.TemporaryDirectory() as root:
        fake_cache(root)
        ds = hf_data.HFArrowDataset(hf_data.find_test_files(root, "MNIST"), first_pixel)
        copy = pickle.loads(pickle.dumps(ds))
        assert copy._table is None and copy[0] == ([7, 7, 7], 7)


def test_missing_task_and_wrong_size():
    with tempfile.TemporaryDirectory() as root:
        fake_cache(root)
        with pytest.raises(FileNotFoundError):
            hf_data.find_test_files(root, "SUN397")
        with pytest.raises(RuntimeError):  # 4 samples, not the 1880 of the real DTD test set
            hf_data.load_test_datasets(["DTD"], lambda im: im, root)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
