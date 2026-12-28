"""An open file, or its bytes, where the name of a file belongs: one clear error.

The messages were those of the inside: "'_io.BytesIO' object has no attribute 'lstrip'",
or "a bytes-like object is required, not 'str'" for somebody who had passed bytes.
"""

import io

import numpy as np
import pytest
import torch

import torchfits
import torchfits.data

T = torchfits.table
_ROWS = {"X": np.arange(2)}
_CALLS = {
    "open": torchfits.open,
    "read": torchfits.read,
    "read_tensor": torchfits.read_tensor,
    "read_hdus": lambda x: torchfits.read_hdus(x, [0]),
    "read_header": torchfits.read_header,
    "read_keys": lambda x: torchfits.read_keys(x, ["NAXIS"]),
    "read_shape": torchfits.read_shape,
    "read_nrows": torchfits.read_nrows,
    "read_colnames": torchfits.read_colnames,
    "read_extname": torchfits.read_extname,
    "read_hdu_type": torchfits.read_hdu_type,
    "read_num_hdus": torchfits.read_num_hdus,
    "read_table_info": torchfits.read_table_info,
    "read_subset": lambda x: torchfits.read_subset(x, 0, 0, 0, 2, 2),
    "read_cutouts": lambda x: torchfits.read_cutouts(x, 0, [(0, 0)], 2),
    "read_batch": lambda x: torchfits.read_batch([x]),
    "read_batch_info": lambda x: torchfits.read_batch_info([x]),
    "open_subset_reader": torchfits.open_subset_reader,
    "open_table_reader": torchfits.open_table_reader,
    "verify_checksums": torchfits.verify_checksums,
    "write_checksums": torchfits.write_checksums,
    "update_header": lambda x: torchfits.update_header(x, {"A": 1}),
    "write": lambda x: torchfits.write(x, torch.ones(2, 2)),
    "write_tensor": lambda x: torchfits.write_tensor(x, torch.ones(2, 2)),
    "write_subset": lambda x: torchfits.write_subset(x, torch.ones(1, 1), (0, 0)),
    "insert_hdu": lambda x: torchfits.insert_hdu(x, torch.ones(2, 2)),
    "replace_hdu": lambda x: torchfits.replace_hdu(x, 0, torch.ones(2, 2)),
    "delete_hdu": lambda x: torchfits.delete_hdu(x, 0),
    "table.read": T.read,
    "table.read_arrow": T.read_arrow,
    "table.read_torch": T.read_torch,
    "table.scan": lambda x: next(iter(T.scan(x))),
    "table.scan_torch": lambda x: next(iter(T.scan_torch(x))),
    "table.reader": T.reader,
    "table.schema": T.schema,
    "table.write": lambda x: T.write(x, _ROWS),
    "table.writer": T.writer,
    "table.append_rows": lambda x: T.append_rows(x, _ROWS),
    "table.insert_rows": lambda x: T.insert_rows(x, _ROWS, row=0),
    "table.update_rows": lambda x: T.update_rows(x, _ROWS, slice(0, 2)),
    "table.delete_rows": lambda x: T.delete_rows(x, slice(0, 1)),
    "table.insert_column": lambda x: T.insert_column(x, "Y", np.arange(2)),
    "table.replace_column": lambda x: T.replace_column(x, "X", np.arange(2)),
    "table.rename_columns": lambda x: T.rename_columns(x, {"X": "Y"}),
    "table.drop_columns": lambda x: T.drop_columns(x, ["X"]),
    "dataset": lambda x: torchfits.data.FitsImageDataset([x])[0],
}


@pytest.fixture(scope="module")
def content(tmp_path_factory):
    path = tmp_path_factory.mktemp("files") / "a.fits"
    torchfits.write(path, torch.ones(3, 3))
    return path.read_bytes()


@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview, io.BytesIO])
@pytest.mark.parametrize("name", _CALLS)
def test_the_error_names_what_was_given_and_what_works(content, name, kind):
    with pytest.raises(
        TypeError, match=f"name of a file, not {kind.__name__}.*open_image"
    ):
        _CALLS[name](kind(content))


def test_an_open_file_on_the_disk(tmp_path, content):
    path = tmp_path / "a.fits"
    path.write_bytes(content)
    with open(path, "rb") as file:
        with pytest.raises(TypeError, match="not BufferedReader"):
            torchfits.read(file)
        with torchfits.open_image(file) as image:
            assert np.asarray(image).shape == (3, 3)
    assert path.read_bytes() == content


def test_an_object_with_a_path_may_have_a_read_method(tmp_path, content):
    (tmp_path / "a.fits").write_bytes(content)

    class Local:
        def __fspath__(self):
            return str(tmp_path / "a.fits")

        def read(self):
            raise AssertionError

    assert torchfits.read(Local()).shape == (3, 3)
    assert torchfits.read_header(Local())["NAXIS1"] == 3
