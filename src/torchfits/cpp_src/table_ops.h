#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <fitsio.h>

// `cards` (a card list, or None) is written to the table HDU after its
// mapping `header`; `checksum` stamps DATASUM/CHECKSUM on both HDUs. Both run
// in the creating handle (no reopen).
void write_fits_table(const char* filename, nb::dict tensor_dict, nb::dict header,
                      bool overwrite, nb::object schema_obj, const std::string& table_type,
                      nb::object cards = nb::none(), bool checksum = false);
long infer_num_rows_from_payload(nb::dict tensor_dict);
// append/insert/update return false, leaving the file untouched, when the
// payload needs the table's 'P' descriptors widened to 'Q' and
// `widen_in_place` is false (see table_ops.cpp); true once written.
// `stored_columns` names payload columns that already hold stored codes:
// they are written with the column's TSCAL/TZERO switched off.
bool append_rows(const char* filename, int hdu_num, nb::dict tensor_dict,
                 bool widen_in_place = true,
                 const std::vector<std::string>& stored_columns = {});
bool insert_rows(const char* filename, int hdu_num, nb::dict tensor_dict, long start_row,
                 bool widen_in_place = true,
                 const std::vector<std::string>& stored_columns = {});
void delete_rows(const char* filename, int hdu_num, long start_row, long num_rows);
bool update_rows(const char* filename, int hdu_num, nb::dict tensor_dict,
                 long start_row, long num_rows, bool widen_in_place = true,
                 const std::vector<std::string>& stored_columns = {});
// The mutation writers below run their file IO without the GIL: append/insert/
// update convert the payload with the GIL held (callers must hold it) and
// release it around the CFITSIO calls; rename/drop take plain strings and must
// be called with the GIL already released.
void rename_columns(const char* filename, int hdu_num,
                    const std::vector<std::pair<std::string, std::string>>& mapping);
void drop_columns(const char* filename, int hdu_num, const std::vector<std::string>& columns);

// Incremental table writer: appends row batches to an existing table HDU on
// one open handle. Batches are planned with the GIL held and written without
// it; payloads are in stored form (TSCALn/TZEROn are not applied), the
// convention write_fits_table uses for the first batch. Not thread-safe: a
// concurrent call is refused.
class TableStreamWriter {
public:
    TableStreamWriter(const std::string& filename, int hdu_num);
    ~TableStreamWriter();
    TableStreamWriter(const TableStreamWriter&) = delete;
    TableStreamWriter& operator=(const TableStreamWriter&) = delete;

    // Marks the writer busy for one call, which comes with the GIL, so the
    // check-and-set is atomic. The IO then runs without the GIL, and a second
    // thread that reaches the same writer meanwhile is refused.
    class Call {
    public:
        explicit Call(TableStreamWriter& writer);
        ~Call() { busy_ = false; }
        Call(const Call&) = delete;
        Call& operator=(const Call&) = delete;

    private:
        bool& busy_;
    };

    void write_rows(nb::dict tensor_dict);
    // Both need a Call of their own around them.
    void write_raw_rows(const uint8_t* data, long nrows);
    void close();

    long num_rows() const { return num_rows_; }
    long row_bytes() const { return row_bytes_; }
    bool closed() const { return fptr_ == nullptr; }
    const std::string& filename() const { return filename_; }

private:
    std::string filename_;
    fitsfile* fptr_ = nullptr;
    long num_rows_ = 0;
    long row_bytes_ = 0;
    bool busy_ = false;
};
