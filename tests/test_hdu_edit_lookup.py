"""replace_hdu/delete_hdu find EXTNAMEs the way read() does.

They compared EXTNAME case-sensitively, so replace_hdu(p, "sci", ...) raised
KeyError on a file that read(p, hdu="sci") reads.
"""

import pytest
import torch

import torchfits


def _mef(path):
    torchfits.write(
        path,
        [
            torch.zeros(1, 1),
            {"data": torch.ones(2, 2), "header": {"EXTNAME": "SCI"}},
            {"data": torch.full((2, 2), 2.0), "header": {"EXTNAME": "ERR"}},
        ],
    )


def test_extname_lookup_is_case_insensitive(tmp_path):
    path = str(tmp_path / "en.fits")
    _mef(path)
    torchfits.replace_hdu(path, "sci", torch.full((2, 2), 9.0))
    assert torchfits.read(path, hdu="SCI")[0, 0].item() == 9.0
    torchfits.delete_hdu(path, " err ")
    with torchfits.open(path) as hdul:
        assert len(hdul) == 2


def _kinds(path):
    with torchfits.open(path) as hdul:
        return [type(h).__name__ for h in hdul]


def test_edits_that_would_renumber_hdus_raise(tmp_path):
    import pytest

    path = str(tmp_path / "idx.fits")
    torchfits.write(path, [torch.zeros(2, 2), torch.ones(2, 2)])
    before = open(path, "rb").read()
    table = {"x": torch.arange(3)}
    with pytest.raises(ValueError, match="primary"):
        torchfits.insert_hdu(path, table, index=0)
    with pytest.raises(ValueError, match="primary"):
        torchfits.replace_hdu(path, 0, table)
    with pytest.raises(ValueError, match="primary"):
        torchfits.insert_hdu(path, torch.zeros(2, 2), index=0, compress=True)
    with pytest.raises(ValueError, match="primary"):
        torchfits.replace_hdu(path, 0, torch.zeros(2, 2), compress=True)
    assert open(path, "rb").read() == before

    tab = str(tmp_path / "tab.fits")
    torchfits.write(tab, table)
    with pytest.raises(ValueError, match="primary"):
        torchfits.delete_hdu(tab, 0)
    assert _kinds(tab) == ["TensorHDU", "TableHDURef"]

    # Edits that land where asked still work.
    torchfits.insert_hdu(path, table, index=1)
    assert torchfits.read(path, hdu=1)["x"].tolist() == [0, 1, 2]
    comp = str(tmp_path / "comp.fits")
    torchfits.write(comp, [torch.ones(4, 4)], compress=True)
    torchfits.insert_hdu(comp, torch.zeros(4, 4), index=2, compress=True)
    assert torchfits.read(comp, hdu=2).shape == (4, 4)


def test_hdulist_name_lookup_matches_read(tmp_path):
    """open(p)["name"] resolves like read(p, hdu="name"): case-insensitive,
    first match, HDUNAME fallback; ``in`` reports the same."""
    path = str(tmp_path / "names.fits")
    torchfits.write(
        path,
        [
            torch.zeros(1, 1),
            {"data": torch.ones(2, 2), "header": {"EXTNAME": "Sci"}},
            {"data": torch.full((2, 2), 2.0), "header": {"EXTNAME": "sci"}},
            {"data": torch.full((3, 3), 3.0), "header": {"HDUNAME": "MASK"}},
        ],
    )
    with torchfits.open(path) as hdul:
        assert hdul["SCI"] is hdul[1]
        assert hdul["sci "] is hdul[1]
        with pytest.raises(KeyError):  # (blanks in front are part of a name)
            hdul[" sci"]
        assert hdul["mask"] is hdul[3]
        assert "SCI" in hdul
        assert "Mask" in hdul
        assert "NOPE" not in hdul
        assert hdul[2] in hdul
        with pytest.raises(KeyError):
            hdul["NOPE"]
    assert torchfits.read(path, hdu="SCI")[0, 0].item() == 1.0
    assert torchfits.read(path, hdu="sci ")[0, 0].item() == 1.0
    assert torchfits.read(path, hdu="mask").shape == (3, 3)
    with pytest.raises(KeyError):
        torchfits.read(path, hdu=" sci")


def test_table_hdu_ref_without_header_reads_its_own(tmp_path):
    """A ref built from source alone must not report an empty table."""
    import numpy as np

    from torchfits.hdu import TableHDURef

    path = tmp_path / "ref.fits"
    torchfits.table.write(
        str(path), {"ID": np.arange(5, dtype=np.int32)}, overwrite=True
    )
    ref = TableHDURef(source_path=str(path), source_hdu=1)
    assert len(ref) == 5
    assert ref.columns == ["ID"]
    assert len(ref.read()["ID"]) == 5


@pytest.mark.parametrize("window", [slice(0, 3, 2), slice(-1, 2), (0, 1, 2)])
def test_table_hdu_ref_num_rows_refuses_what_read_refuses(tmp_path, window):
    import numpy as np

    from torchfits.hdu import TableHDURef

    path = tmp_path / "ref.fits"
    torchfits.table.write(
        str(path), {"ID": np.arange(5, dtype=np.int32)}, overwrite=True
    )
    ref = TableHDURef(source_path=str(path), source_hdu=1, row_slice=window)
    with pytest.raises(ValueError) as from_read:
        ref.read()
    with pytest.raises(ValueError) as from_len:
        len(ref)
    assert str(from_len.value) == str(from_read.value)
    # An empty table refuses the same windows (it used to return 0 first).
    empty = TableHDURef(row_slice=window)
    with pytest.raises(ValueError):
        empty.num_rows


def _sci_err_mef(tmp_path):
    path = str(tmp_path / "mef.fits")
    torchfits.write(
        path,
        torchfits.HDUList(
            [
                torchfits.TensorHDU(torch.ones(2, 2)),
                torchfits.TensorHDU(torch.full((2, 2), 2.0), header={"EXTNAME": "SCI"}),
                torchfits.TensorHDU(torch.full((2, 2), 3.0), header={"EXTNAME": "ERR"}),
            ]
        ),
    )
    return path


def test_name_lookup_on_a_filtered_open_uses_the_filtered_numbering(tmp_path):
    # Opening mef.fits[1] numbers HDUs from SCI (index 0 reads the twos), but
    # resolve_hdu_name("SCI") answered 1, which read the ERR threes.
    import native_calls as cpp

    filtered = _sci_err_mef(tmp_path) + "[1]"
    assert torchfits.read(filtered, hdu=0).flatten()[0] == 2.0
    assert cpp.find_hdu(filtered, "SCI") == 0
    assert cpp.find_hdu(filtered, "ERR") == 1
    handle = cpp.FitsFile(filtered)
    try:
        assert handle.find("SCI") == 0
    finally:
        handle.close()
    assert torchfits.read(filtered, hdu="SCI").flatten()[0] == 2.0
    with pytest.raises(ValueError, match="another one"):
        torchfits.read(filtered, hdu="ERR")


def test_hdu_zero_of_a_filtered_name_is_the_hdu_it_opened(
    tmp_path, next_timestamp_tick
):
    # Header, checksum, datasum, verify and delete calls on mef.fits[1] with
    # hdu 0 acted on the primary HDU (PROBE and DATASUM landed there).
    import native_calls as cpp

    path = _sci_err_mef(tmp_path)
    filtered = path + "[1]"
    cpp.write_hdu_header_cards(filtered, 0, [("PROBE", "from-filter", "")])
    cpp.write_hdu_checksums(filtered, 0)
    assert cpp.verify_hdu_checksums(filtered, 0) == (1, 1)
    cpp.write_datasum(filtered, 0, "1")
    primary, sci = torchfits.read_header(path, 0), torchfits.read_header(path, 1)
    assert "PROBE" not in primary and "CHECKSUM" not in primary
    assert sci["PROBE"] == "from-filter" and sci["DATASUM"] == "1"
    # The native call skips the Python cache invalidation, so the read below
    # relies on the file's signature: let the timestamp clock tick first.
    next_timestamp_tick(path)
    cpp.delete_key(filtered, 0, "PROBE")
    assert "PROBE" not in torchfits.read_header(path, 1)
