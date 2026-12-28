//! Uses the vectors of the language, so one source serves every processor. The last pixels of a row are converted as a
//! full vector, which overlaps the one before. Zig never fuses a multiplication and an addition unless it is told to.

const std = @import("std");

/// A failed check only ends the program. The code that would say why makes 9 MB of C in the checked build.
pub const panic = std.debug.no_panic;

const Scaling = extern struct { scale: f64, zero: f64, dither: ?[*]const f32, blank: i32, flags: i32 };
const Kind = packed struct(u3) { has_blank: bool, exact_zero: bool, is_dithered: bool };
const nan = std.math.nan(f32);
const zero_code = -2147483646;

/// Two registers of results at a time.
const lanes = 2 * (std.simd.suggestVectorLength(f32) orelse 4);

inline fn convert(
    comptime n: usize,
    comptime kind: Kind,
    stored: @Vector(n, i32),
    dither: @Vector(n, f32),
    how: Scaling,
) @Vector(n, f32) {
    const Stored = @TypeOf(stored);
    const Exact = @Vector(n, f64);
    const Result = @Vector(n, f32);
    var exact: Exact = @floatFromInt(stored);
    if (kind.is_dithered)
        exact = exact - @as(Exact, @floatCast(dither)) + @as(Exact, @splat(0.5));
    exact = exact * @as(Exact, @splat(how.scale)) + @as(Exact, @splat(how.zero));
    var result: Result = @floatCast(exact);
    if (kind.exact_zero)
        result = @select(f32, stored == @as(Stored, @splat(zero_code)), @as(Result, @splat(0)), result);
    if (kind.has_blank)
        result = @select(f32, stored == @as(Stored, @splat(how.blank)), @as(Result, @splat(nan)), result);
    return result;
}

fn convertRow(comptime kind: Kind, in: []const i32, how: Scaling, out: []f32) void {
    inline for (.{ lanes, 1 }) |n| {
        if (in.len >= n) {
            var i: usize = 0;
            while (i < in.len) : (i += n) {
                const at = @min(i, in.len - n);
                const dither: @Vector(n, f32) = if (kind.is_dithered) how.dither.?[at..in.len][0..n].* else undefined;
                out[at..][0..n].* = convert(n, kind, in[at..][0..n].*, dither, how);
            }
            return;
        }
    }
}

export fn to_float32(in: [*]const i32, n: i64, how: *const Scaling, out: [*]f32) i32 {
    const size: usize = @intCast(n);
    const flags: u32 = @as(u32, @bitCast(how.flags)) & 3 | @as(u32, @intFromBool(how.dither != null)) << 2;
    switch (@as(u3, @intCast(flags))) {
        inline else => |kind| convertRow(@bitCast(kind), in[0..size], how.*, out[0..size]),
    }
    return 0;
}
