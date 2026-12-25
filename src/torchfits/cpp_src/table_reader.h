#pragma once
// TableReader: decodes one FITS table HDU into native tensors.
//
// The class is declared here and implemented by concern, one translation unit
// each, so a change to one read path recompiles only that file:
//
//   table_reader_layout.cpp    open/close, TFORM/TTYPE column layout, lazy
//                              TSCAL/TZERO/TNULL resolution, extent checks
//   table_reader_read.cpp      read_columns, and the shared scale / null /
//                              unsigned-offset conventions
//   table_reader_ascii.cpp     ASCII tables: fields converted from their
//                              text, and the TNULLn rule for null fields
//   table_reader_rows.cpp      whole rows, and columns of fixed width
//   table_reader_filter.cpp    windowed WHERE scans over the mapped rows
//   table_reader_vla.cpp       variable-length array (P/Q) columns

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sys/stat.h>
#include <sys/types.h>
#include <nanobind/nanobind.h>
#include <fitsio.h>

#include "native_tensor.h"
#include "fits_handle.h"
#include "table_types.h"

namespace nb = nanobind;

namespace torchfits {

// The integer dtype a variable-length column reads in under an offset
// convention, or nullopt (table_reader_vla.cpp).
std::optional<native::ScalarType> vla_convention_dtype(const ColumnInfo& col);

class TableReader {
public:
    // Accepts the fstat of the descriptor a reader opens for its raw reads:
    // false when it is not the file the borrowed handle opened.
    using FileIdentityCheck = std::function<bool(const struct stat&)>;

    // Opens a private handle on filename (never shared across threads).
    TableReader(const std::string& filename, int hdu_num = 1);
    // Borrows fptr. The caller keeps it open (hold_fptr_owner) and serializes
    // every use of its CFITSIO cursor (set_io_guard). same_file, when given,
    // vets the descriptor the reader pins for its raw reads (open_data_fd).
    TableReader(fitsfile* fptr, int hdu_num = 1, const FileIdentityCheck& same_file = {});
    ~TableReader();

    TableReader(const TableReader&) = delete;
    TableReader& operator=(const TableReader&) = delete;

    // A reader built on a borrowed handle keeps that handle's owner alive, so
    // closing the Python FITSFile first cannot free the fitsfile under it.
    void hold_fptr_owner(std::shared_ptr<void> owner) { fptr_owner_ = std::move(owner); }

    // A reader built on a borrowed handle shares that handle's CFITSIO
    // cursor with every other borrower, so each read must run under the
    // handle's own guard: its I/O lock plus the replaced-file check (the
    // pinned data fd keeps raw reads on the handle's file, but a same-inode
    // rewrite changes the bytes behind both). Path readers own their
    // fitsfile and have none.
    using IoGuard = std::function<void(const std::function<void()>&)>;
    void set_io_guard(IoGuard guard) { io_guard_ = std::move(guard); }

    // Run one read of a persistent reader: under its own io_mutex_ and, for a
    // borrowed handle, under the handle's guard. A reader with a handle of its
    // own first looks whether the file changed. The GIL must be released.
    template <class F>
    void run_io(F&& fn) {
        std::lock_guard<std::mutex> io_lock(io_mutex_);
        if (io_guard_) {
            io_guard_(std::function<void()>(std::forward<F>(fn)));
        } else {
            follow_changes();
            fn();
        }
    }

    // True if the file at filename_ still matches the identity captured at
    // construction (see table_reader_layout.cpp).
    bool file_unchanged() const;

    // The values of a column. Those of a column with arrays of variable length
    // come one array after the other, and array i is
    // values[offsets[i]:offsets[i + 1]].
    struct ColumnData {
        native::Tensor values;
        native::Tensor offsets;

        bool is_vla() const { return offsets.defined(); }
    };

    // Read columns, in the order of the file, or in that of column_names. With
    // may_map, the file may be mapped instead of read.
    std::vector<std::pair<std::string, ColumnData>> read_columns(
        const std::vector<std::string>& column_names = {},
        long start_row = 1, long num_rows = -1, bool may_map = false);

    // Filtered reading over the row window [start_row, start_row + num_rows)
    // (1-based; num_rows = -1 means through the last row).
    std::vector<std::pair<std::string, ColumnData>> read_columns_mmap_filtered(
        const std::vector<std::string>& column_names,
        const std::vector<TableFilter>& filters,
        long start_row = 1, long num_rows = -1);

    std::vector<std::string> get_column_names() const;
    long get_num_rows() const { return nrows_; }
    int get_num_cols() const { return ncols_; }
    bool is_ascii_table() const { return is_ascii_; }

private:
    // --- layout (table_reader_layout.cpp) ---
    void open_file();
    void close_file() noexcept;
    void follow_changes();
    void analyze_table();
    void ensure_column_scale(int col_idx);
    void ensure_extent_within_file(off_t file_size, LONGLONG data_offset,
                                   long long rows_before, long long nrows) const;
    void validate_physical_table_extent() const;
    bool direct_io_ok() const;
    void open_data_fd(const FileIdentityCheck* same_file);
    void close_data_fd() noexcept;
    void ensure_table_hdu();

    // --- columns and their values (table_reader_read.cpp) ---
    std::vector<int> resolve_columns(const std::vector<std::string>& names) const;
    static void scale_complex_inplace(native::Tensor& tensor, double tscale, double tzero);
    native::Tensor apply_scale_and_nulls(const ColumnInfo& col, native::Tensor raw);
    native::Tensor apply_unsigned_offset(native::Tensor raw, native::ScalarType target);

    // --- rows (table_reader_rows.cpp) ---
    LONGLONG data_offset() const;
    void read_rows(long start_row, long num_rows, uint8_t* out);
    void read_fixed_columns(
        const std::vector<int>& col_indices,
        long start_row, long num_rows, bool may_map,
        std::unordered_map<int, ColumnData>& result);

    // --- ASCII-table reads (table_reader_ascii.cpp) ---
    // Fills every column of col_indices (an ASCII table's) from whole rows
    // read at once, and flags each column's null fields in *nulls* (by
    // column; a column without null fields has no entry). The null fields
    // already hold their value; nan_ascii_null_fields makes them NaN again
    // once TSCAL/TZERO made a column float.
    void read_ascii_columns(
        const std::vector<int>& col_indices,
        long start_row, long num_rows,
        std::unordered_map<int, ColumnData>& result,
        std::unordered_map<int, std::vector<char>>& nulls);
    static void nan_ascii_null_fields(native::Tensor& values,
                                      const std::vector<char>& nulls);

    // --- variable-length arrays (table_reader_vla.cpp) ---
    ColumnData read_vla_column(int col_idx, long start_row, long num_rows, const ColumnInfo& col);
    void decode_vla_heap(const ColumnInfo& col, LONGLONG heap_base,
                         const std::vector<LONGLONG>& repeats,
                         const std::vector<LONGLONG>& heap_offsets, size_t elem_bytes,
                         const std::vector<int64_t>& offsets, native::Tensor& values);

    // Several Python threads can share one reader, and its handle serves one
    // read at a time. run_io() takes it.
    std::mutex io_mutex_;
    fitsfile* fptr_ = nullptr;
    std::string filename_;
    int hdu_num_;
    int target_hdu_ = 1;
    bool owns_fptr_ = false;
    std::shared_ptr<void> fptr_owner_;
    IoGuard io_guard_;
    long nrows_;
    int ncols_;
    long row_width_bytes_ = 0;
    std::vector<ColumnInfo> columns_;
    bool is_ascii_ = false;
    // Read-only descriptor on the reader's file, opened once at construction
    // (open_data_fd) and used by every raw read; -1 when the input is not a
    // plain local file, and those reads go through rawlight instead.
    int data_fd_ = -1;
    // File identity captured at construction (fstat of data_fd_, else stat
    // of filename_) for the stale-reader check in file_unchanged().
    struct stat file_stat_ {};
    bool stat_valid_ = false;
    // The generation of the SharedReadMeta of filename_ when it was opened.
    uint64_t generation_ = 0;
};

} // namespace torchfits
