import sys, tempfile, warnings
import torch, torchfits
from torchfits import table
from torchfits.data import FitsImageDataset, make_loader

dev = sys.argv[1]
print("torchfits", torchfits.__version__, "PyTorch", torch.__version__, dev, flush=True)
with tempfile.TemporaryDirectory() as d:
    for side in (64, 512, 1500):
        n = 120
        paths = [f"{d}/{side}-{i}.fits" for i in range(n)]
        for i, p in enumerate(paths):
            torchfits.write(p, torch.full((side, side), float(i + 1)))
        def wrong(tensors, values):
            return sum(not bool((t.cpu() == v).all()) for t, v in zip(tensors, values, strict=True))
        for size in (1, 8):
            loader = make_loader(FitsImageDataset(paths, return_label=False), batch_size=size, shuffle=False, device=dev)
            got = [x for b in loader for x in (b["flux"] if isinstance(b, dict) else b)]
            print("loader ", side, "batch", size, "wrong", wrong(got, range(1, n + 1)), "of", n, flush=True)
        if hasattr(torchfits, "read_batch"):
            got = [x for k in range(0, n, 8) for x in torchfits.read_batch(paths[k:k + 8], device=dev)]
            print("batches", side, "wrong", wrong(got, range(1, n + 1)), "of", n, flush=True)
        got = [torchfits.read(p, device=dev) for p in paths]
        print("read   ", side, "wrong", wrong(got, range(1, n + 1)), "of", n, flush=True)
    rows = 4_000_000
    x = torch.arange(rows, dtype=torch.int32)
    table.write(f"{d}/t.fits", {"A": x, "B": x.float()}, overwrite=True)
    for chunk in (10_000, 200_000):
        bad = seen = 0
        got = list(table.scan_torch(f"{d}/t.fits", batch_size=chunk, device=dev))
        at = 0
        for part in got:
            for name in ("A", "B"):
                c = part[name].cpu(); seen += 1
                bad += not bool((c == x[at:at + len(c)].to(c.dtype)).all())
            at += len(c)
        print("scan   ", chunk, "rows: wrong", bad, "of", seen, "rows", at, flush=True)
