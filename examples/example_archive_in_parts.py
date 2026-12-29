"""
Example: galaxies of Euclid and redshifts of DESI, from files of 1.5 GB and 22 GB that
stay on their servers.

A read of a URL fetches the header, and then the bytes of the pixels, rows and columns that
it needs. They stay in the cache, so a second run asks for nothing twice.

    python example_archive_in_parts.py

The data are public: the Euclid Quick Release Q1 (ESA/Euclid/Euclid Consortium/NASA, at
IRSA on S3) and Data Release 1 of DESI (at NERSC). With ``TORCHFITS_EXAMPLE_FAST=1`` the
program asks no server and ends with ``SKIP:``.
"""

import os
import time

import torch

import torchfits
from torchfits import table

EUCLID = "https://nasa-irsa-euclid-q1.s3.amazonaws.com/q1"
CATALOG = (
    f"{EUCLID}/catalogs/MER_FINAL_CATALOG/102018211/EUC_MER_FINAL-CAT_"
    "TILE102018211-CC66F6_20241018T214045.289017Z_00.00.fits"
)
MOSAIC = (
    f"{EUCLID}/MER/102018211/VIS/EUC_MER_BGSUB-MOSAIC-VIS_"
    "TILE102018211-ACBD03_20241018T142710.276838Z_00.00.fits"
)
REDSHIFTS = (
    "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/"
    "zall-pix-iron.fits"
)
SIDE = 64  # pixels of a cutout, so 6.4 arc seconds


def pixels_of(header, ra: torch.Tensor, dec: torch.Tensor) -> torch.Tensor:
    """The columns and rows, from 0, of positions in a gnomonic projection (``TAN``)
    whose axes are those of the sky."""
    a, d = torch.deg2rad(ra - header["CRVAL1"]), torch.deg2rad(dec)
    d0 = torch.deg2rad(torch.tensor(header["CRVAL2"], dtype=torch.float64))
    depth = d0.sin() * d.sin() + d0.cos() * d.cos() * a.cos()
    east = d.cos() * a.sin() / depth
    north = (d0.cos() * d.sin() - d0.sin() * d.cos() * a.cos()) / depth
    x = torch.rad2deg(east) / header["CD1_1"] + header["CRPIX1"] - 1
    y = torch.rad2deg(north) / header["CD2_2"] + header["CRPIX2"] - 1
    return torch.stack([x, y], 1)


def bytes_fetched() -> int:
    return torchfits.cache.get_cache_stats()["range_bytes_fetched"]


def galaxies() -> torch.Tensor:
    """The brightest galaxies of one field, in the middle of their cutouts."""
    rows = table.read_torch(
        CATALOG,
        columns=["RIGHT_ASCENSION", "DECLINATION", "FLUX_DETECTION_TOTAL"],
        where="VIS_DET == 1 AND POINT_LIKE_PROB < 0.1",
    )
    header = torchfits.read_header(MOSAIC, 0)
    where = pixels_of(header, rows["RIGHT_ASCENSION"], rows["DECLINATION"])
    corners = where.round().long() - SIDE // 2
    size = torch.tensor([header["NAXIS1"], header["NAXIS2"]])
    is_inside = ((corners >= 0) & (corners + SIDE <= size)).all(1)
    brightest = rows["FLUX_DETECTION_TOTAL"][is_inside].argsort(descending=True)[:32]
    # All of them in one call, so that they arrive at the same time.
    return torchfits.read_cutouts(MOSAIC, 0, corners[is_inside][brightest], SIDE)


def main() -> None:
    if os.environ.get("TORCHFITS_EXAMPLE_FAST", "").strip() in ("1", "true", "yes"):
        print("SKIP: TORCHFITS_EXAMPLE_FAST=1")
        return
    try:
        torchfits.read_header(MOSAIC, 0)
        torchfits.read_header(REDSHIFTS, 1)
    except OSError as exc:
        print(f"SKIP: the archives do not answer ({exc})")
        return

    begin, before = time.perf_counter(), bytes_fetched()
    stamps = galaxies()
    print(
        f"{tuple(stamps.shape)} from a mosaic of 1,475 MB: "
        f"{(bytes_fetched() - before) / 1e6:.0f} MB in {time.perf_counter() - begin:.1f} s"
    )
    middle = stamps[:, 24:40, 24:40].mean((1, 2))
    edge = stamps[:, :8].mean((1, 2))
    # A cutout at a wrong place would be empty in its middle.
    print(
        f"brighter in the middle than at the edge: {int((middle > edge).sum())} of 32"
    )

    begin, before = time.perf_counter(), bytes_fetched()
    rows = table.read_torch(
        REDSHIFTS,
        columns=["TARGETID", "Z", "ZWARN"],
        row_slice=slice(10_000_000, 10_001_000),
    )
    print(
        f"{len(rows['Z'])} of 28,425,963 redshifts from a table of 22 GB: "
        f"{(bytes_fetched() - before) / 1e6:.1f} MB in "
        f"{time.perf_counter() - begin:.1f} s, median {rows['Z'].median():.2f}"
    )


if __name__ == "__main__":
    main()
