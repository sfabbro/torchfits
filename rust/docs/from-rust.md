# FITS files from Rust

This page is for programs in Rust that read FITS files: headers, images and tables. The crate for that is `torchfits`,
in the folder [`fits/`](../fits/src/lib.rs). It stands on [bolide](https://github.com/astroai/bolide), which has arrays,
threads, files and compression for readers of any format.

None of the crates is on crates.io yet, so name a commit of this repository, and that commit of bolide which its
[`Cargo.toml`](../Cargo.toml) names. With another one, the arrays of the two would be of different types.

```toml
[dependencies]
bolide-base = { git = "https://github.com/astroai/bolide", rev = "…" }
torchfits = { git = "https://github.com/astroai/torchfits", rev = "…" }
```

This program lists the HDUs of a file, and reads a keyword, an image, and two columns of a table:

```rust,no_run
use bolide_base::steady::steady;
use torchfits::tables::{Choice, Values};
use torchfits::{Fits, images};

fn main() -> bolide_base::Result<()> {
    let threads = 4;
    let (hdus, count, pixels, columns) = steady(|| {
        let fits = Fits::open_path("cutouts.fits")?;
        fits.make(|fits| {
            let mut hdus = Vec::new();
            for number in 0..fits.count()? as i64 {
                let hdu = fits.hdu(number, "first")?; // the name of this program, for errors
                hdus.push((number, hdu.is_image(), hdu.axes.clone(), hdu.rows));
            }
            let count = fits.hdu(0, "first")?.integer(b"NAXIS3");

            let image = fits.image(0)?;
            let pixels = images::read_whole(&image, false, threads)?;

            let table = fits.table(1)?;
            let wanted = table.find(Some(&["x".to_owned(), "y".to_owned()]))?;
            let columns = fits.reader(&table, threads).read(Choice::Span(0, table.rows), &wanted)?;
            Ok((hdus, count, pixels, columns))
        })
    })?;

    for (number, is_image, axes, rows) in hdus {
        println!("{number}: {}", if is_image { format!("{axes:?}") } else { format!("{rows} rows") });
    }
    println!("NAXIS3 = {count:?}");
    println!("{} {:?}, the first pixel is {}", pixels.dtype().name(), pixels.shape(), pixels.numbers::<f32>()[0]);
    if let [Values::Same(x), Values::Same(y)] = &columns[..] {
        println!("the first object is at ({}, {})", y.numbers::<i64>()[0], x.numbers::<i64>()[0]);
    }
    Ok(())
}
```

`python examples/open_images/cutouts_for_a_catalog.py` makes the file `cutouts.fits`, for which it prints

```text
0: [64, 64, 915]
1: 915 rows
NAXIS3 = Some(915)
float32 [915, 64, 64], the first pixel is 102.731346
the first object is at (253, 380)
```

[`examples/look`](../examples/look/src/main.rs) does this for any file: it looks which HDUs have an image or a table,
reads a keyword that is a float, and asks for the types of the numbers. Copy the folder, or run it in `rust/` with
`cargo run --release -p look -- FILE`.

## What to decide

**`steady`, or not.** Another program can write to the file while you read it. `steady` then does the work again, until
all of it comes from one version of the file. So open the file inside of it, use `fits.make`, which looks at the file
once more at the end, and print nothing in there. What comes out needs `Hash`, which arrays, texts and integers have,
but floats do not: return their `to_bits()`, or take `steady_by`. If nobody writes to your files, leave both out.

**Which open.** `Fits::open_path` takes the name of a file as it is. `Fits::open` understands names as CFITSIO does,
such as `image.fits[2]`. After that, `fits.hdu(0, ..)` is HDU 2, and all numbers count from there, but `fits.count()`
still counts all HDUs of the file.

**Keywords.** `hdu.integer`, `hdu.real` and `hdu.string` give the value of the first card with a name, or None. If you
do not know the type before, `about::keywords` finds it out, and takes several names at once.

**Types.** An `Array` knows its type only when the program runs. `array.numbers::<f32>()` panics if the numbers are of
another type, so ask `array.dtype()` first, as `look` does. `false` in `read_whole` stands for values with BSCALE and
BZERO, in the type that can hold them, and `true` for the numbers in the file. [Types and missing
pixels](../../docs/pixel-types.md) has the table.

**Parts of an image.** `images::Cutouts` reads many boxes of one size. Its corners are columns and rows, (x, y), and not
rows and columns as in Python:

```rust,no_run
use bolide_base::{Array, Result, steady::steady};
use torchfits::{Fits, images::Cutouts};

/// Two cutouts of 64 x 64 pixels, as an array of shape [2, 64, 64].
fn two_cutouts(path: &str) -> Result<Array> {
    let corners = [2000, 3000, 4500, 10]; // x and y of the first one, and then of the second
    steady(|| {
        let fits = Fits::open_path(path)?.for_many_parts();
        let image = fits.image(1)?;
        fits.ask(&image, |_| Cutouts::new(image.clone(), &corners, 64, 64)?.read(4))
    })
}
```

For many images that stay open, there is `Image::read_many` in the crate `torchfits-tiles`: box `i` is from the image
`images[which[i]]`, and its corners are rows and columns. The first page of that crate shows how to open them.

**Threads.** One pool serves the whole process, and no call gets more threads than there are cores that it may use. So
4, or `bolide_base::pool::available()`, is fine also if several threads of your program read at the same time.

## More

- `cargo doc --no-deps --workspace --open` shows all functions. The first page of each crate says where to begin.
- [The first page](../README.md) says what each crate is for, and [bolide's page about its
  crates](https://github.com/astroai/bolide/blob/main/docs/crates.md) what files, threads and memory need.
- Writing files, checksums, filters for rows of a table and columns for Arrow are in the modules `writing`, `checksums`
  and `tables`. The Python package uses them, so they change when it does.
