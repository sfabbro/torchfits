//! Look at a FITS file: list its HDUs, read a keyword, an image, and three columns of a table.
//!
//!     cargo run --release -p look                       # a file that it makes itself
//!     cargo run --release -p look -- tractor.fits       # yours, with the first image and the first table in it

use std::env;
use std::process::ExitCode;

use bolide_base::steady::steady;
use bolide_base::{Array, DType, Element, Result};
use torchfits::tables::{self, Choice, Values};
use torchfits::{Fits, images};

const THREADS: usize = 4;

/// Columns of a table, each with its name.
type Columns = Vec<(String, Values)>;

/// Everything that this program wants from a file: a line for each HDU, the pixels and the columns.
type Found = (Vec<String>, Option<Array>, Option<Columns>);

/// `steady` does the work again if another program writes to the file meanwhile. So the file is opened in there, and
/// what comes out is from one version of it. Nothing is printed in there, because it could be printed twice.
fn look(path: &str) -> Result<Found> {
    steady(|| {
        let fits = Fits::open_path(path)?;
        // `make` ends with the question whether the file is still the same.
        fits.make(|fits| {
            let (mut lines, mut image, mut table) = (Vec::new(), None, None);
            for number in 0..fits.count()? as i64 {
                let hdu = fits.hdu(number, "look")?;
                let name = hdu.string(b"EXTNAME").unwrap_or_default();
                let name = String::from_utf8_lossy(&name).into_owned();
                let (axes, rows, columns) = (&hdu.axes, hdu.rows, hdu.columns.len());
                if hdu.is_image() {
                    lines.push(format!("{number} {name}: an image, NAXISn = {axes:?}"));
                    let has_pixels = !axes.is_empty() && !axes.contains(&0);
                    image = image.or(has_pixels.then_some(number));
                } else {
                    lines.push(format!(
                        "{number} {name}: a table with {rows} rows and {columns} columns"
                    ));
                    table = table.or(Some(number));
                }
                if let Some(seconds) = hdu.real(b"EXPTIME") {
                    lines.push(format!("  EXPTIME = {seconds}"));
                }
            }
            let pixels = image.map(|number| images::read_whole(&*fits.image(number)?, false, THREADS));
            let columns = table.map(|number| first_columns(fits, number));
            Ok((lines, pixels.transpose()?, columns.transpose()?))
        })
    })
}

/// All rows of the first three columns with numbers. `Choice::List` is for some of the rows, in any order.
fn first_columns(fits: &Fits, number: i64) -> Result<Columns> {
    let table = fits.table(number)?;
    let have_numbers = table
        .columns
        .iter()
        .filter(|column| column.element != tables::layout::Element::Character);
    let names: Vec<String> = have_numbers.take(3).map(|column| column.name.clone()).collect();
    let indexes = table.find(Some(&names))?;
    let values = fits
        .reader(&table, THREADS)
        .read(Choice::Span(0, table.rows), &indexes)?;
    Ok(names.into_iter().zip(values).collect())
}

/// The mean of all numbers that are not NaN, for the types that images and columns mostly have.
fn mean(array: &Array) -> Option<f64> {
    fn of<T: Element + Into<f64>>(array: &Array) -> f64 {
        let numbers = array.numbers::<T>().iter().map(|&number| number.into());
        let (sum, count) = (numbers.filter(|number| !number.is_nan())).fold((0.0, 0.0), |(s, n), x| (s + x, n + 1.0));
        sum / count
    }
    Some(match array.dtype() {
        DType::UInt8 => of::<u8>(array),
        DType::Int16 => of::<i16>(array),
        DType::UInt16 => of::<u16>(array),
        DType::Int32 => of::<i32>(array),
        DType::Float32 => of::<f32>(array),
        DType::Float64 => of::<f64>(array),
        _ => return None,
    })
}

fn describe(array: &Array) -> String {
    let mean = mean(array).map_or(String::new(), |mean| format!(", mean {mean:.6}"));
    format!("{} {:?}{mean}", array.dtype().name(), array.shape())
}

fn main() -> ExitCode {
    let path = env::args().nth(1).unwrap_or_else(|| {
        std::fs::write("made-up.fits", made_up()).expect("this folder can be written to");
        "made-up.fits".to_owned()
    });
    let (lines, image, columns) = match look(&path) {
        Ok(found) => found,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };
    lines.iter().for_each(|line| println!("{line}"));
    image.iter().for_each(|pixels| println!("pixels: {}", describe(pixels)));
    for (name, values) in columns.iter().flatten() {
        match values {
            Values::Same(array) => println!("column {name}: {}", describe(array)),
            // Every row has a number of values of its own.
            Values::Ragged { values, .. } => println!("column {name}: arrays, in all {}", describe(values)),
        }
    }
    ExitCode::SUCCESS
}

/// A file with an image of 20 x 30 pixels, and a table with four rows.
fn made_up() -> Vec<u8> {
    let image = [
        "SIMPLE  = T",
        "BITPIX  = 16",
        "NAXIS   = 2",
        "NAXIS1  = 30",
        "NAXIS2  = 20",
        "EXPTIME = 90.5",
    ];
    let table = [
        "XTENSION= 'BINTABLE'",
        "BITPIX  = 8",
        "NAXIS   = 2",
        "NAXIS1  = 20",
        "NAXIS2  = 4",
        "PCOUNT  = 0",
        "GCOUNT  = 1",
        "TFIELDS = 3",
        "TTYPE1  = 'ra'",
        "TFORM1  = '1D'",
        "TTYPE2  = 'dec'",
        "TFORM2  = '1D'",
        "TTYPE3  = 'label'",
        "TFORM3  = '1J'",
        "EXTNAME = 'CATALOG'",
    ];
    let pixels = (0..600i16).flat_map(i16::to_be_bytes);
    let row = |i: i32| {
        [
            &(150.0 + f64::from(i)).to_be_bytes()[..],
            &2.5f64.to_be_bytes(),
            &i.to_be_bytes(),
        ]
        .concat()
    };
    let mut file = Vec::new();
    for (cards, data) in [
        (&image[..], pixels.collect::<Vec<_>>()),
        (&table, (0..4).flat_map(row).collect()),
    ] {
        cards
            .iter()
            .chain(&["END"])
            .for_each(|card| file.extend(format!("{card:80}").bytes()));
        file.resize(file.len().next_multiple_of(2880), b' ');
        file.extend(data);
        file.resize(file.len().next_multiple_of(2880), 0);
    }
    file
}
