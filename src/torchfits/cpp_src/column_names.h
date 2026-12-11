#pragma once

#include <string>
#include <unordered_set>

namespace torchfits {

// The name every reader gives table column `index` (1-based) whose TTYPE is
// `ttype`: the TTYPE itself, or COL<index> when it is missing, empty or
// already taken by an earlier column, with _<k> appended while that name is
// taken too (TTYPE1 = 'COL2' and no TTYPE2 give COL2 and COL2_1). `seen`
// holds the earlier columns' names and is updated. Must agree with
// fits_schema._reader_column_name.
inline std::string reader_column_name(const std::string& ttype, int index,
                                      std::unordered_set<std::string>& seen) {
    std::string name = ttype;
    if (name.empty() || seen.count(name) != 0) {
        const std::string base = "COL" + std::to_string(index);
        name = base;
        for (int k = 1; seen.count(name) != 0; ++k) {
            name = base + "_" + std::to_string(k);
        }
    }
    seen.insert(name);
    return name;
}

}  // namespace torchfits
