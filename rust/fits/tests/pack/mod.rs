//! Compress a table by the words of the FITS standard, and not with the code that is tested.

use bolide_base::DType;
use bolide_pack::deflate::{Packer, Wrapper};
use torchfits::Fits;
use torchfits::tables::layout::{Column, Element};
use torchfits_tiles::blocks;
use torchfits_tiles::encode::rice::Writer;

use super::common::hdu;

/// The file with its table in tiles of so many rows. A column that `codec` does not fit gets GZIP_1.
pub fn pack(file: &[u8], tile: usize, codec: &str) -> Vec<u8> {
    let fits = Fits::in_memory(file.to_vec());
    let (old, table) = (fits.hdu(1, "pack").unwrap(), fits.table(1).unwrap());
    let rows = &file[table.data.start as usize..table.data.end as usize];
    let old_heap = &file[table.heap.start as usize..table.heap.end as usize];
    let codecs: Vec<_> = table.columns.iter().map(|column| fitting(column, codec)).collect();

    let (mut places, mut heap) = (Vec::new(), Vec::new());
    let mut keep = |bytes: Vec<u8>| {
        let start = heap.len() as i64;
        heap.extend(&bytes);
        [bytes.len() as i64, start].map(i64::to_be_bytes).concat()
    };
    for rows in rows.chunks(tile * table.row) {
        for (column, codec) in table.columns.iter().zip(&codecs) {
            if column.cell.is_empty() {
                places.extend([0; 16]);
                continue;
            }
            let mut block: Vec<_> = rows
                .chunks(table.row)
                .flat_map(|row| &row[column.cell.clone()])
                .copied()
                .collect();
            let codec = if column.is_ragged() {
                let arrays: Vec<_> = block
                    .chunks(column.cell.len())
                    .map(|cell| {
                        let bytes = array(column, cell, old_heap);
                        let packed = compress(bytes, size(column), codec);
                        // What does not become smaller stays as it is.
                        let is_worth_it = packed.len() < bytes.len();
                        if is_worth_it { packed } else { bytes.to_vec() }
                    })
                    .collect();
                block.extend(arrays.into_iter().flat_map(&mut keep));
                "GZIP_1"
            } else {
                codec
            };
            places.extend(keep(compress(&block, size(column), codec)));
        }
    }

    let number = |name: &str, value: usize| format!("{name:8}= {value:20}");
    let row = 16 * table.columns.len();
    let mut cards = vec![
        "XTENSION= 'BINTABLE'".to_owned(),
        number("BITPIX", 8),
        number("NAXIS", 2),
        number("NAXIS1", row),
        number("NAXIS2", places.len() / row),
        number("PCOUNT", heap.len()),
        number("GCOUNT", 1),
        number("TFIELDS", table.columns.len()),
        "ZTABLE  =                    T".to_owned(),
        number("ZTILELEN", tile),
        number("ZNAXIS1", table.row),
        number("ZNAXIS2", table.rows),
        number("ZPCOUNT", old_heap.len()),
    ];
    for card in old.header.cards() {
        let card = std::str::from_utf8(card).unwrap().trim_end();
        match card.strip_prefix("TFORM") {
            Some(form) => {
                let column = form[..1].parse::<usize>().unwrap() - 1;
                cards.push(format!("ZFORM{form}"));
                cards.push(format!("TFORM{:<3}= '1QB'", column + 1));
                cards.push(format!("ZCTYP{:<3}= '{}'", column + 1, codecs[column]));
            }
            None if card.starts_with('T') && !card.starts_with("TFIELDS") => cards.push(card.to_owned()),
            None => {}
        }
    }
    let cards: Vec<_> = cards.iter().map(|card| &card[..]).collect();
    [&file[..old.start as usize], &hdu(&cards, &[places, heap].concat())].concat()
}

fn size(column: &Column) -> usize {
    match column.element {
        Element::Number(DType::Complex64) if column.is_ragged() => 8,
        Element::Number(dtype) if !matches!(dtype, DType::Complex64 | DType::Complex128) => dtype.size(),
        _ => 1,
    }
}

fn fitting<'a>(column: &Column, codec: &'a str) -> &'a str {
    let is_small = matches!(
        column.element,
        Element::Number(DType::UInt8 | DType::Int16 | DType::Int32)
    );
    if codec == "RICE_1" && !is_small {
        "GZIP_1"
    } else {
        codec
    }
}

/// The bytes of the array that a cell points to.
fn array<'a>(column: &Column, cell: &[u8], heap: &'a [u8]) -> &'a [u8] {
    let number = |bytes: &[u8]| bytes.iter().fold(0, |number, &byte| number << 8 | usize::from(byte));
    let (count, start) = cell.split_at(cell.len() / 2);
    &heap[number(start)..][..column.element.bytes(number(count)).unwrap()]
}

fn compress(bytes: &[u8], size: usize, codec: &str) -> Vec<u8> {
    if codec == "RICE_1" {
        return blocks::rice_encode(bytes, size, &mut Writer::default()).to_vec();
    }
    let mut bytes = bytes.to_vec();
    if codec == "GZIP_2" {
        bytes = (0..size)
            .flat_map(|byte| bytes.iter().skip(byte).step_by(size).copied())
            .collect();
    }
    let mut out = vec![0; Packer::most(bytes.len())];
    let length = Packer::default().pack(&bytes, Wrapper::Gzip, &mut out).unwrap();
    out.truncate(length);
    out
}
