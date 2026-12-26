// Optional CPU primitives. Only validated, native-endian, contiguous numeric buffers
// cross this boundary. No model files or NumPy C API are used here.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Index = std::int32_t;
using Size = Py_ssize_t;
constexpr int max_features = 1024;

// Py_buffer keeps the exporter alive while we compute, including on other threads.
struct Buffer {
    Py_buffer view{};
    explicit Buffer(PyObject* obj) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
            throw std::runtime_error("Expected a contiguous numeric array");
    }
    ~Buffer() { PyBuffer_Release(&view); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    template<class T>
    const T* read(char format, Size rows, Size columns = -1) const {
        const Size width = columns < 0 ? 1 : columns;
        if (rows < 0 || width < 1 || rows > PY_SSIZE_T_MAX / width / Size(sizeof(T)) ||
            view.ndim != (columns < 0 ? 1 : 2) || !view.shape || view.shape[0] != rows ||
            (columns >= 0 && view.shape[1] != columns) || !view.format ||
            view.format[0] != format || view.format[1] != '\0' || view.itemsize != sizeof(T) ||
            view.len != rows * width * Size(sizeof(T)) ||
            (rows && (!view.buf || reinterpret_cast<std::uintptr_t>(view.buf) % alignof(T))))
            throw std::invalid_argument("Unexpected array shape, alignment or numeric type");
        return static_cast<const T*>(view.buf);
    }
};

// Ensure Python exception handling and buffer release always happen with the GIL.
struct Unlocked {
    PyThreadState* state = PyEval_SaveThread();
    ~Unlocked() { PyEval_RestoreThread(state); }
};

template<class F>
PyObject* checked(F fn) {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& e) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
        return nullptr;
    }
}

template<class T>
PyObject* as_bytes(const std::vector<T>& values) {
    if (values.size() > PY_SSIZE_T_MAX / sizeof(T)) return PyErr_NoMemory();
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(values.data()),
                                    Size(values.size() * sizeof(T)));
}

// The three destinations are the left, right and missing-value branches.
// Keep a leaf pointing to itself until the whole group has arrived.
struct Node {
    double value;
    std::uint32_t column;
    std::uint8_t next[3];
    bool active;
};

template<bool compact, class T>
inline const Node* step(const T* row, Size stride, const Node* root, const Node* p) {
    const Size offset = compact ? Size(p->column) : Size(p->column)*stride;
    const double x = row[offset];
    // An unordered comparison is false, so the only possible indices are 0, 1 and 2.
    const int branch = int(x > p->value) + 2*int(std::isnan(x));
    return root + p->next[branch];
}

template<bool compact, class T>
void walk(const T* data, Size stride, Size first, const std::vector<Node>& nodes,
          const std::vector<int>& depths, std::vector<double>& sums) {
    const Size rows = Size(sums.size());
    constexpr int width = 16;
    for (Size start = 0; start < rows; start += 256) {
        const Size stop = std::min(rows, start + 256);
        for (size_t t = 0; t < depths.size(); ++t) {
            const Node* root = nodes.data() + t * 64;
            Size i = start;
            for (; i+width <= stop; i += width) {
                const Node* at[width];
                std::fill(at, at+width, root);
                for (int d = 0; d < depths[t]; ++d) {
                    int active = 0;
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 16
#endif
                    for (int j = 0; j < width; ++j) {
                        at[j] = step<compact>(data+first+i+j, stride, root, at[j]);
                        active |= at[j]->active;
                    }
                    if (!active) break;
                }
                for (int j = 0; j < width; ++j) sums[i+j] += at[j]->value;
            }
            for (; i < stop; ++i) {
                const Node* p = root;
                for (int d = 0; d < depths[t] && p->active; ++d)
                    p = step<compact>(data+first+i, stride, root, p);
                sums[i] += p->value;
            }
        }
    }
}

PyObject* score(PyObject*, PyObject* args) {
    PyObject *x, *words, *cuts, *leaves, *levels;
    double baseline;
    Size first, last;
    if (!PyArg_ParseTuple(args, "OOOOOdnn", &x, &words, &cuts, &leaves, &levels, &baseline, &first, &last))
        return nullptr;
    return checked([&]() -> PyObject* {
        Buffer matrix(x), codes(words), thresholds(cuts), values(leaves), depths(levels);
        if (matrix.view.ndim != 2 || depths.view.ndim != 1)
            throw std::invalid_argument("Expected feature matrix and depth vector");
        Size features = matrix.view.shape[0], rows = matrix.view.shape[1], trees = depths.view.shape[0];
        if (features < 1 || features > max_features || trees < 1 || trees > 1024 ||
            first < 0 || first > last || last > rows || rows > PY_SSIZE_T_MAX / Size(sizeof(double)))
            throw std::invalid_argument("Invalid tree count, feature count or row range");
        const auto* word = codes.read<Index>('i', trees, 64);
        const auto* cut = thresholds.read<double>('d', trees, 64);
        const auto* value = values.read<double>('d', trees, 64);
        const auto* depth = depths.read<Index>('i', trees);
        std::vector<int> lengths(depth, depth + trees);
        for (int d : lengths)
            if (d < 0 || d > 63) throw std::invalid_argument("Invalid tree depth");
        // For large matrices use a feature index and multiply it by a full-width
        // stride during traversal. A precomputed column offset must never wrap.
        const bool compact = rows <= std::numeric_limits<std::uint32_t>::max() / features;
        std::vector<Node> forest(trees * 64);
        for (Size i = 0; i < trees * 64; ++i) {
            int w = word[i];
            if (w < 0 || w >= (1 << 23))
                throw std::invalid_argument("Invalid tree split");
            // Keep the low 20 bits compatible with the original CPU and CUDA format.
            int feature = ((w >> 12) & 127) | ((w >> 20) << 7);
            if (feature >= features)
                throw std::invalid_argument("Invalid tree split");
            int left = w & 63, right = (w >> 6) & 63;
            const std::uint32_t column = std::uint32_t(compact ? Size(feature)*rows : feature);
            const int missing = (w & (1 << 19)) ? left : right;
            forest[i] = {left == right ? value[i] : cut[i], column,
                         {std::uint8_t(left), std::uint8_t(right), std::uint8_t(missing)},
                         left != right || left != i%64};
        }
        std::vector<double> sums(last - first, baseline);
        if (matrix.view.itemsize == sizeof(float)) {
            const auto* data = matrix.read<float>('f', features, rows);
            Unlocked unlock;
            if (compact) walk<true>(data, rows, first, forest, lengths, sums);
            else walk<false>(data, rows, first, forest, lengths, sums);
        } else {
            const auto* data = matrix.read<double>('d', features, rows);
            Unlocked unlock;
            if (compact) walk<true>(data, rows, first, forest, lengths, sums);
            else walk<false>(data, rows, first, forest, lengths, sums);
        }
        return as_bytes(sums);
    });
}

// Visit each original trajectory row once. Even a droplet too small for the
// grid can interrupt a trajectory or change its diameter at a future lag.
PyObject* triplet_points(PyObject*, PyObject* args) {
    PyObject *frames, *groups, *diameter, *rows, *x, *y, *z;
    int lag[4];
    double time_scale, xy_scale, z_scale, jump;
    if (!PyArg_ParseTuple(args, "OOOOOOO(iiii)dddd", &frames, &groups, &diameter, &rows,
                          &x, &y, &z, &lag[0], &lag[1], &lag[2], &lag[3],
                          &time_scale, &xy_scale, &z_scale, &jump)) return nullptr;
    return checked([&]() -> PyObject* {
        Buffer f(frames), g(groups), d(diameter), r(rows), a(x), b(y), c(z);
        if (f.view.ndim != 1 || r.view.ndim != 1)
            throw std::invalid_argument("Expected one-dimensional frames and indices");
        const Size n = f.view.shape[0], count = r.view.shape[0];
        const auto* t = f.read<long long>('q', n);
        const auto* group = g.read<long long>('q', n);
        const auto* size = d.read<double>('d', n);
        const auto* valid = r.read<long long>('q', count);
        const auto* px = a.read<double>('d', n);
        const auto* py = b.read<double>('d', n);
        const auto* pz = c.read<double>('d', n);
        if (count > n || count > PY_SSIZE_T_MAX / (4 * Size(sizeof(double))) ||
            !(time_scale > 0 && xy_scale > 0 && z_scale > 0 && jump >= 0))
            throw std::invalid_argument("Invalid triplet grid dimensions or scales");
        for (int step : lag)
            if (step <= 0) throw std::invalid_argument("Expected positive frame lags");
        PyObject* coords = PyBytes_FromStringAndSize(nullptr, count * 4 * Size(sizeof(double)));
        if (!coords) return nullptr;
        PyObject* flags = PyBytes_FromStringAndSize(nullptr, n);
        if (!flags) { Py_DECREF(coords); return nullptr; }
        char* points = PyBytes_AS_STRING(coords);
        char* masks = PyBytes_AS_STRING(flags);
        Size j = 0;
        {
            Unlocked release;
            for (Size i = 0; i < n; ++i) {
                unsigned mask = 0;
                for (int bit = 0; bit < 4; ++bit) {
                    const Size step = lag[bit];
                    if (step >= n - i || group[i] != group[i + step] ||
                        std::uint64_t(t[i + step]) - std::uint64_t(t[i]) != std::uint64_t(step) ||
                        std::abs(size[i + step] - size[i]) > jump)
                        mask |= 1u << bit;
                }
                masks[i] = static_cast<char>(mask);
                if (j < count && i == valid[j]) {
                    const double row[] = {t[i] * time_scale, px[i] / xy_scale,
                                          py[i] / xy_scale, pz[i] / z_scale};
                    std::memcpy(points + j * sizeof(row), row, sizeof(row));
                    ++j;
                }
            }
        }
        if (j != count) {
            Py_DECREF(coords);
            Py_DECREF(flags);
            throw std::invalid_argument("Expected increasing triplet grid indices in range");
        }
        return Py_BuildValue("NN", coords, flags);
    });
}

// Compute the 115 triplet inputs in the same order as triplets._features.
// Keep all intermediate values in double precision until the final store.
namespace triplet_features {
constexpr Size columns = 115;
constexpr int tile = 64;

struct Point {
    double x, y, z;
    Point operator+(Point other) const { return {x + other.x, y + other.y, z + other.z}; }
    Point operator-(Point other) const { return {x - other.x, y - other.y, z - other.z}; }
    Point operator*(double scale) const { return {x * scale, y * scale, z * scale}; }
    double xy() const { return std::sqrt(x * x + y * y); }
    double norm() const { return std::sqrt(x * x + y * y + z * z); }
};

struct Row {
    float output[columns];
    int cursor = 0;
    void add(double value) {
        if (cursor >= columns) throw std::logic_error("Too many triplet inputs");
        output[cursor++] = static_cast<float>(value);
    }
    double vector(Point p) {
        const double xy = std::hypot(p.x, p.y);
        add(p.x); add(p.y); add(p.z); add(xy); add(std::abs(p.z));
        return xy;
    }
};

struct Observations {
    const long long *frames, *groups, *starts, *ends;
    const double *diameter, *x, *y, *z;
    Size n, tracks;

    Size require(long long i) const {
        if (i < 0 || i >= n) throw std::invalid_argument("Invalid triplet row");
        const auto g = groups[i];
        if (g < 0 || g >= tracks || starts[g] < 0 || starts[g] > i || ends[g] < i || ends[g] >= n)
            throw std::invalid_argument("Invalid triplet trajectory bounds");
        return Size(i);
    }
    Point at(Size i) const { return {x[i], y[i], z[i]}; }
    // Compare integer frames before converting small distances to double.
    double elapsed(Size last, Size first) const {
        const auto a = frames[last], b = frames[first];
        if (a >= b) return double(std::uint64_t(a) - std::uint64_t(b));
        return -double(std::uint64_t(b) - std::uint64_t(a));
    }
    bool next(Size i, Size j) const {
        return groups[i] == groups[j] && elapsed(j, i) == 1;
    }
    // One-sided velocity needs consecutive observations on the same track.
    Point velocity(Row& row, Size i, int direction) const {
        const auto g = groups[i];
        row.add(std::min(elapsed(i, starts[g]), 25.));
        row.add(std::min(elapsed(ends[g], i), 25.));
        const Size left = i ? i - 1 : 0, right = std::min(n - 1, i + 1);
        const bool before = next(left, i), after = next(i, right);
        const bool supported = direction > 0 ? after : before, other = direction > 0 ? before : after;
        const Size j = direction > 0 ? right : left, k = direction > 0 ? left : right;
        const double missing = std::numeric_limits<double>::quiet_NaN();
        Point v = supported ? (at(j) - at(i)) * direction : Point{missing, missing, missing};
        row.vector(v);
        row.add(supported ? std::abs(diameter[j] - diameter[i]) : missing);
        row.add(other);
        row.add(other ? std::abs(diameter[k] - diameter[i]) : missing);
        return v;
    }
    // Contrast the parent's diameter at the proposed lag with the last
    // measurement immediately before the child, even when the lag is long.
    void transition(Row& row, Size i, Size c, Size lag) const {
        const double missing = std::numeric_limits<double>::quiet_NaN();
        const auto g = groups[i];
        row.add(std::max(-20., std::min(elapsed(ends[g], c), 20.)));
        const Size p = i + std::min(lag - 1, n - 1 - i);
        const bool prior = groups[p] == g && elapsed(c, p) == 1;
        const Size j = std::min(p + 1, n - 1);
        const bool present = prior && groups[j] == g && frames[j] == frames[c];
        row.add(prior);
        row.add(prior ? diameter[p] - diameter[i] : missing);
        row.add(present);
        row.add(present ? diameter[j] - diameter[p] : missing);
        row.add(prior ? diameter[c] - diameter[p] : missing);
        row.add(prior ? (at(p) - at(c)).xy() : missing);
        row.add(prior ? z[p] - z[c] : missing);
    }
    void fill(Row& row, Size a, Size b, Size c, Size lag, double width,
              double expected, double weight) const {
        const double da = diameter[a], db = diameter[b], dc = diameter[c];
        const double radius = (da + db) * 0.5, relative = dc / expected - 1;
        const Point xa = at(a), xb = at(b), xc = at(c), delta = xa - xb;
        const Point center = xb + delta * weight, step = xc - center;
        const bool left = groups[a] == groups[c], right = groups[b] == groups[c];
        row.add(lag); row.add(da); row.add(db); row.add(dc);
        row.add(da / db); row.add(dc - db); row.add(dc / db - 1.);
        row.add(dc - expected); row.add(relative); row.add(std::abs(dc - expected)); row.add(std::abs(relative));
        row.add(left); row.add(right); row.add(!left && !right);
        const double sep = row.vector(delta);
        row.vector(xc - xa); row.vector(xc - xb);
        const double distance = row.vector(step);
        row.add(sep - radius); row.add(sep / radius); row.add(std::abs(delta.z) - radius); row.add(delta.norm() - radius);
        const Point va = velocity(row, a, -1);
        const Point vb = velocity(row, b, -1);
        const Point vc = velocity(row, c, 1);
        const Point parent = va * weight + vb * (1. - weight);
        row.vector(step - parent * lag); row.vector(step - vc * lag); row.vector(vc - parent); row.vector(va - vb);
        const Point future = (xa + va * lag) - (xb + vb * lag);
        row.add(future.xy() - radius); row.add(future.norm() - radius);
        const double border_x = std::min(xc.x, width - xc.x);
        const double border_y = std::min(xc.y, width - xc.y);
        row.add(border_x < border_y ? border_x : border_y);
        transition(row, a, c, lag); transition(row, b, c, lag);
        const double missing = std::numeric_limits<double>::quiet_NaN();
        const Size p = c ? c - 1 : 0;
        const bool prior = next(p, c);
        const double change = prior ? dc - diameter[p] : missing;
        row.add(change); row.add(prior ? (at(p) - xc).xy() : missing);
        row.add(prior ? std::min(std::abs(da - diameter[p]), std::abs(db - diameter[p])) : missing);
        row.add(change / dc); row.add(!left && !right && prior);
        row.add(distance / lag); row.add(std::abs(step.z) / lag); row.add((sep - radius) / lag);
        if (row.cursor != columns) throw std::logic_error("Missing triplet inputs");
    }
};

PyObject* calculate(PyObject*, PyObject* args) {
    PyObject *frames, *groups, *starts, *ends, *diameter, *x, *y, *z, *pa, *pb, *pc, *expected, *weights;
    int lag;
    double width;
    if (!PyArg_ParseTuple(args, "(OOOOOOOO)OOOOOid", &frames, &groups, &starts, &ends, &diameter, &x, &y, &z,
                          &pa, &pb, &pc, &expected, &weights, &lag, &width)) return nullptr;
    return checked([&]() -> PyObject* {
        Buffer f(frames), g(groups), s(starts), e(ends), d(diameter), px(x), py(y), pz(z);
        Buffer a(pa), b(pb), c(pc), h(expected), w(weights);
        if (f.view.ndim != 1 || s.view.ndim != 1 || a.view.ndim != 1 || lag < 1)
            throw std::invalid_argument("Invalid triplet columns or lag");
        const Size n = f.view.shape[0], tracks = s.view.shape[0], count = a.view.shape[0];
        if (count > PY_SSIZE_T_MAX / columns / Size(sizeof(float)))
            throw std::invalid_argument("Too many triplet rows");
        const Observations index{
            f.read<long long>('q', n), g.read<long long>('q', n),
            s.read<long long>('q', tracks), e.read<long long>('q', tracks),
            d.read<double>('d', n), px.read<double>('d', n), py.read<double>('d', n), pz.read<double>('d', n),
            n, tracks};
        const auto* small = a.read<long long>('q', count);
        const auto* large = b.read<long long>('q', count);
        const auto* child = c.read<long long>('q', count);
        const auto* target = h.read<double>('d', count);
        const auto* share = w.read<double>('d', count);
        PyObject* result = PyBytes_FromStringAndSize(nullptr, count * columns * Size(sizeof(float)));
        if (!result) return nullptr;
        char* data = PyBytes_AS_STRING(result);
        try {
            Unlocked unlock;
            // Transpose a small tile to keep stores to the feature columns contiguous.
            Row rows[tile];
            for (Size first = 0; first < count; first += tile) {
                const Size size = std::min<Size>(tile, count - first);
                for (Size j = 0; j < size; ++j) {
                    const Size i = first + j;
                    rows[j].cursor = 0;
                    index.fill(rows[j], index.require(small[i]), index.require(large[i]), index.require(child[i]),
                               lag, width, target[i], share[i]);
                }
                for (Size k = 0; k < columns; ++k) {
                    char* block = data + (k * count + first) * sizeof(float);
                    for (Size j = 0; j < size; ++j)
                        std::memcpy(block + j * sizeof(float), &rows[j].output[k], sizeof(float));
                }
            }
        } catch (...) {
            Py_DECREF(result);
            throw;
        }
        return result;
    });
}
}  // namespace triplet_features

// In triplet search the time coordinate is twice a nonnegative integer frame.
// The largest query radius is just above 1, so a hit must have the same frame.
// A cell wider than that radius limits the search to three depth cells.
constexpr double width = 1.01;
constexpr const char* grid_name = "ra3d.triplet_grid";
struct Point { double x, y, z; Index row; };
struct Grid {
    int frames, bins;
    double origin;
    std::vector<Index> offsets;
    std::unique_ptr<Point[]> points;
};

void destroy_grid(PyObject* capsule) {
    delete static_cast<Grid*>(PyCapsule_GetPointer(capsule, grid_name));
}

Size point_count(const Buffer& data) {
    if (data.view.ndim != 2 || data.view.shape[0] > std::numeric_limits<Index>::max())
        throw std::invalid_argument("Invalid point matrix");
    return data.view.shape[0];
}

PyObject* build_grid(PyObject*, PyObject* obj) {
    return checked([&]() -> PyObject* {
        Buffer input(obj);
        Size n = point_count(input);
        const double* data = input.read<double>('d', n, 4);
        if (!n) Py_RETURN_NONE;
        double high = data[3], low = high, last = 0;
        for (Size i = 0; i < n; ++i) {
            auto p = data + 4 * i;
            if (!(p[0] >= 0 && p[0] <= 4000000 && 2 * int(p[0] / 2) == p[0]) ||
                !std::isfinite(p[1]) || !std::isfinite(p[2]) || !std::isfinite(p[3])) Py_RETURN_NONE;
            last = std::max(last, p[0]);
            low = std::min(low, p[3]);
            high = std::max(high, p[3]);
        }
        // Very sparse ranges use the original SciPy search without allocating a large grid.
        if (high - low > 4000000) Py_RETURN_NONE;
        int frames = int(last / 2) + 1, bins = int((high - low) / width) + 1;
        if (static_cast<long long>(frames) * bins > 4000000) Py_RETURN_NONE;
        auto grid = std::make_unique<Grid>();
        grid->frames = frames;
        grid->bins = bins;
        grid->origin = low;
        grid->offsets.assign(frames * bins + 1, 0);
        // The prefix sums below assign each slot exactly once before publication.
        grid->points.reset(new Point[n]);
        std::vector<Index> cells(n);
        for (Size i = 0; i < n; ++i) {
            auto p = data + 4 * i;
            if (!(p[0] >= 0 && p[0] <= last && p[3] >= low && p[3] <= high))
                throw std::invalid_argument("Point outside grid");
            int cell = int(p[0] / 2) * bins + int((p[3] - low) / width);
            cells[i] = cell;
            ++grid->offsets[cell + 1];
        }
        for (size_t i = 1; i < grid->offsets.size(); ++i) grid->offsets[i] += grid->offsets[i - 1];
        std::vector<Index> cursor(grid->offsets);
        for (Index i = 0; i < n; ++i) {
            auto p = data + 4 * Size(i);
            grid->points[cursor[cells[i]]++] = {p[1], p[2], p[3], i};
        }
        PyObject* result = PyCapsule_New(grid.get(), grid_name, destroy_grid);
        if (result) grid.release();
        return result;
    });
}

template<bool parents>
PyObject* query_grid(PyObject*, PyObject* args) {
    PyObject *capsule, *queries, *flags = nullptr;
    double radius;
    Size first, last;
    if (parents) {
        if (!PyArg_ParseTuple(args, "OOdnnO", &capsule, &queries, &radius, &first, &last, &flags))
            return nullptr;
    } else if (!PyArg_ParseTuple(args, "OOdnn", &capsule, &queries, &radius, &first, &last)) {
        return nullptr;
    }
    auto grid = static_cast<const Grid*>(PyCapsule_GetPointer(capsule, grid_name));
    if (!grid) return nullptr;
    return checked([&]() -> PyObject* {
        Buffer input(queries);
        Size n = point_count(input);
        auto data = input.read<double>('d', n, 4);
        if (!(radius > 0 && radius < width) || first < 0 || first > last || last > n)
            throw std::invalid_argument("Invalid search radius or row range");
        std::unique_ptr<Buffer> marks;
        const std::uint8_t* active = nullptr;
        if (parents) {
            if (n != grid->offsets.back())
                throw std::invalid_argument("Parent flags and queries must cover the entire grid");
            marks = std::make_unique<Buffer>(flags);
            active = marks->read<std::uint8_t>('B', n);
        }
        std::vector<Index> matches;
        const double limit = radius * radius;
        const int bins = grid->bins;
        {
            Unlocked unlock;
            for (Size i = first; i < last; ++i) {
                if (parents && !active[i]) continue;
                auto q = data + 4 * i;
                const double t = q[0], z = (q[3] - grid->origin) / width;
                if (!std::isfinite(t) || 2 * std::trunc(t / 2) != t || !std::isfinite(z) ||
                    !std::isfinite(q[1]) || !std::isfinite(q[2]))
                    throw std::invalid_argument("Expected finite coordinates and twice the frame number");
                if (t < 0 || t >= 2 * grid->frames || z < -1 || z >= bins + 1) continue;
                int offset = int(t / 2) * bins, cell = int(std::floor(z));
                int begin = grid->offsets[offset + std::max(0, cell - 1)];
                int end = grid->offsets[offset + std::min(bins, cell + 2)];
                for (int j = begin; j < end; ++j) {
                    const auto& p = grid->points[j];
                    const double x0 = q[1] - p.x, x1 = q[2] - p.y, x2 = q[3] - p.z;
                    if (x0 * x0 + x1 * x1 + x2 * x2 <= limit) {
                        // Only the parent search queries the grid with its own rows.
                        // Emit an unordered pair once, even across worker boundaries.
                        if (parents) {
                            if (i == p.row || (i > p.row && active[p.row])) continue;
                            matches.push_back(std::min(Index(i), p.row));
                            matches.push_back(std::max(Index(i), p.row));
                        } else {
                            matches.push_back(Index(i));
                            matches.push_back(p.row);
                        }
                    }
                }
            }
        }
        return as_bytes(matches);
    });
}

// Compute [Phi.T W Phi | Phi.T W z] per track. Sum in observation order and
// apply the ridge only after the last row, as in the NumPy bincount path.
template<int P>
void accumulate_systems(const long long* lengths, Size tracks, Size rows, const double* phi,
                        const double* weight, const double* z, double* out) {
    Size position = 0;
    for (Size t = 0; t < tracks; ++t) {
        const long long length = lengths[t];
        if (length <= 0 || length > rows - position)
            throw std::invalid_argument("Invalid trajectory length");
        const Size end = position + Size(length);
        double terms[P][P + 1]{};
        for (; position < end; ++position) {
            for (int j = 0; j < P; ++j) {
                const double w = weight[position] * phi[j * rows + position];
                for (int k = j; k < P; ++k)
                    terms[j][k] += w * phi[k * rows + position];
                terms[j][P] += w * z[position];
            }
        }
        for (int j = 0; j < P; ++j) {
            for (int k = 0; k < j; ++k) *out++ = terms[k][j];
            for (int k = j; k <= P; ++k) *out++ = terms[j][k];
        }
    }
    if (position != rows) throw std::invalid_argument("Incomplete trajectory lengths");
}

PyObject* polynomial_systems(PyObject*, PyObject* args) {
    PyObject *lengths, *powers, *weights, *depths;
    if (!PyArg_ParseTuple(args, "OOOO", &lengths, &powers, &weights, &depths)) return nullptr;
    return checked([&]() -> PyObject* {
        Buffer sizes(lengths), design(powers), precision(weights), observations(depths);
        if (sizes.view.ndim != 1 || design.view.ndim != 2)
            throw std::invalid_argument("Expected track lengths and transposed polynomial design");
        Size tracks = sizes.view.shape[0], p = design.view.shape[0], rows = design.view.shape[1];
        if ((p != 2 && p != 3) || tracks <= 0 || tracks > rows ||
            tracks > PY_SSIZE_T_MAX / (p * (p + 1) * Size(sizeof(double))))
            throw std::invalid_argument("Invalid polynomial dimensions");
        const auto* n = sizes.read<long long>('q', tracks);
        const auto* phi = design.read<double>('d', p, rows);
        const auto* w = precision.read<double>('d', rows);
        const auto* z = observations.read<double>('d', rows);
        std::vector<double> result(tracks * p * (p + 1));
        {
            Unlocked release;
            if (p == 2) accumulate_systems<2>(n, tracks, rows, phi, w, z, result.data());
            else accumulate_systems<3>(n, tracks, rows, phi, w, z, result.data());
        }
        return as_bytes(result);
    });
}

// Robust motion estimates use short, gap-preserving windows, never a dense
// track-by-frame array. The two half-window medians define the initial slope.
constexpr int window_limit = 32;
// Position XYZ, velocity XYZ, diameter, diameter MAD, residual MAD XYZ,
// observation count and distance in frames to the nearest observation.
constexpr int fit_fields = 13;

double ordered_middle(const double* data, int n) {
    return (data[(n - 1) / 2] + data[n / 2]) * 0.5;
}

double middle(const double* data, int n) {
    double sorted[window_limit];
    // Insertion sort on at most 32 values keeps short, nearly linear paths inexpensive.
    for (int i = 0; i < n; ++i) {
        int j = i;
        while (j > 0 && data[i] < sorted[j - 1]) {
            sorted[j] = sorted[j - 1];
            --j;
        }
        sorted[j] = data[i];
    }
    return ordered_middle(sorted, n);
}

double motion_axis(const double* x, const double* t, int n, double floor,
                   double& position, double& slope) {
    int half = n / 2;
    double span = ordered_middle(t + n - half, half) - ordered_middle(t, half);
    double initial = (middle(x + n - half, half) - middle(x, half)) / span;
    double work[window_limit];
    for (int i = 0; i < n; ++i) work[i] = x[i] - initial * t[i];
    double origin = middle(work, n);
    for (int i = 0; i < n; ++i) work[i] = std::abs(x[i] - origin - t[i] * initial);
    double mad = middle(work, n), tolerance = 3.0 * mad + floor;
    double sum = 0, time_sum = 0, pos_sum = 0;
    for (int i = 0; i < n; ++i) {
        double normalized = work[i] / tolerance;
        double weight = 1.0 / (1.0 + normalized * normalized);
        work[i] = weight;
        sum += weight;
        time_sum += t[i] * weight;
        pos_sum += x[i] * weight;
    }
    double time = time_sum / std::max(1e-5, sum);
    double mean = pos_sum / std::max(1e-5, sum);
    double numerator = 0, denominator = 0;
    for (int i = 0; i < n; ++i) {
        double centered = t[i] - time;
        numerator += work[i] * centered * (x[i] - mean);
        denominator += work[i] * (centered * centered);
    }
    slope = numerator / std::max(1e-5, denominator);
    position = mean - time * slope;
    return mad;
}

PyObject* motion_lines(PyObject*, PyObject* args) {
    PyObject *frame_buf, *points_buf, *size_buf, *first_buf, *end_buf, *lower_buf;
    int lo, width;
    double pitch, step;
    if (!PyArg_ParseTuple(args, "OOOOOOiidd", &frame_buf, &points_buf, &size_buf,
                          &first_buf, &end_buf, &lower_buf, &lo, &width, &pitch, &step))
        return nullptr;
    return checked([&]() -> PyObject* {
        Buffer frames(frame_buf), points(points_buf), sizes(size_buf), first(first_buf),
               end(end_buf), lower(lower_buf);
        if (frames.view.ndim != 1 || first.view.ndim != 1 ||
            lo < -window_limit || lo > window_limit || width <= 0 || width > window_limit ||
            !std::isfinite(pitch) || !std::isfinite(step) || pitch <= 0 || step <= 0)
            throw std::invalid_argument("Invalid motion window or scale");
        Size rows = frames.view.shape[0], count = first.view.shape[0];
        if (count > PY_SSIZE_T_MAX / (fit_fields * Size(sizeof(double))))
            throw std::invalid_argument("Too many motion windows");
        const auto* f = frames.read<long long>('q', rows);
        const auto* xyz = points.read<double>('d', rows, 3);
        const auto* diameter = sizes.read<double>('d', rows);
        const auto* starts = first.read<long long>('q', count);
        const auto* stops = end.read<long long>('q', count);
        const auto* low = lower.read<long long>('q', count);
        std::vector<double> result(count * fit_fields, std::numeric_limits<double>::quiet_NaN());
        {
            Unlocked release;
            for (Size j = 0; j < count; ++j) {
                const auto begin = starts[j], end = stops[j];
                if (begin < 0 || end < begin || end > rows)
                    throw std::invalid_argument("Motion row range outside track data");
                double t[window_limit], d[window_limit], x[3][window_limit];
                double* out = result.data() + j * fit_fields;
                int n = 0;
                out[12] = 100;
                for (Size i = Size(begin); i < end; ++i) {
                    auto offset = std::uint64_t(f[i]) - std::uint64_t(low[j]);
                    if (offset >= unsigned(width)) break;
                    if (n >= width || (n > 0 && f[i] <= f[i - 1]))
                        throw std::invalid_argument("Expected strictly increasing frames per motion window");
                    t[n] = lo + int(offset);
                    out[12] = std::min(out[12], std::abs(t[n]));
                    d[n] = diameter[i] * pitch;
                    for (int k = 0; k < 3; ++k) x[k][n] = xyz[i * 3 + k] * (k == 2 ? step : pitch);
                    ++n;
                }
                out[11] = n;
                if (!n) continue;
                out[6] = middle(d, n);
                for (int i = 0; i < n; ++i) d[i] = std::abs(d[i] - out[6]);
                out[7] = middle(d, n);
                if (n < 2) continue;
                for (int k = 0; k < 3; ++k)
                    out[8 + k] = motion_axis(x[k], t, n, k == 2 ? 15.0 : 4.0, out[k], out[3 + k]);
            }
        }
        return as_bytes(result);
    });
}

// Scan frame-local ranges in SciPy traversal order. Points and extrapolated
// observations have already been divided by the three axis tolerances.
PyObject* frame_neighbors(PyObject*, PyObject* args) {
    PyObject *points, *queries, *ranges;
    Size first, last;
    if (!PyArg_ParseTuple(args, "OOOnn", &points, &queries, &ranges, &first, &last)) return nullptr;
    return checked([&]() -> PyObject* {
        Buffer p(points), q(queries), r(ranges);
        const Size rows = point_count(p), n = point_count(q);
        const double* xyz = p.read<double>('d', rows, 3);
        const double* query = q.read<double>('d', n, 3);
        const Index* bounds = r.read<Index>('i', n, 2);
        if (first < 0 || last > n || last < first)
            throw std::invalid_argument("Invalid frame search block");
        std::vector<Index> pairs;
        {
            Unlocked unlock;
            for (Size i = first; i < last; ++i) {
                const Index lo = bounds[2*i], hi = bounds[2*i+1];
                if (lo < 0 || hi < lo || hi > rows)
                    throw std::invalid_argument("Invalid frame search range");
                const auto* x = query + 3*i;
                for (Index j = lo; j < hi; ++j) {
                    const auto* y = xyz + 3*Size(j);
                    const double dx = x[0] - y[0], dy = x[1] - y[1], dz = x[2] - y[2];
                    if (dx*dx + dy*dy + dz*dz <= 1.) {
                        pairs.push_back(Index(i));
                        pairs.push_back(j);
                    }
                }
            }
        }
        return as_bytes(pairs);
    });
}

// Group observations and probes by frame. Each observed frame is normalized
// just once, without keeping a sorted copy of every measured particle.
PyObject* continuation(PyObject*, PyObject* args) {
    PyObject *points, *diameters, *frames, *groups, *queries, *targets, *scales;
    Size span;
    double pitch, spacing;
    if (!PyArg_ParseTuple(args, "OOOOOOOndd", &points, &diameters, &frames, &groups, &queries,
                          &targets, &scales, &span, &pitch, &spacing)) return nullptr;
    return checked([&]() -> PyObject* {
        Buffer p(points), d(diameters), f(frames), g(groups), q(queries), t(targets), s(scales);
        const Size rows = point_count(p), count = point_count(q);
        const auto* xyz = p.read<double>('d', rows, 3);
        const auto* size = d.read<double>('d', rows);
        const auto* frame = f.read<Index>('i', rows);
        const auto* group = g.read<Index>('i', rows);
        const auto* query = q.read<double>('d', count, 4);
        const auto* target = t.read<Index>('i', count, 3);
        const auto* scale = s.read<double>('d', 4);
        if (span < 1 || span > 2000000)
            throw std::invalid_argument("Invalid continuation frame range");
        if (!(pitch > 0) || !(spacing > 0) || !std::isfinite(pitch) || !std::isfinite(spacing))
            throw std::invalid_argument("Invalid continuation units");
        for (int i = 0; i < 4; ++i)
            if (!(scale[i] > 0) || !std::isfinite(scale[i]))
                throw std::invalid_argument("Invalid continuation scale");
        std::vector<double> values(count, std::numeric_limits<double>::quiet_NaN());
        bool suitable = true;
        {
            Unlocked unlock;
            // Two linked lists per frame. Store indices into the original buffers
            // so the output follows query order and track IDs need not be dense.
            std::vector<Index> first(span, -1), next(rows), head(span, -1), link(count);
            for (Size i = 0; i < rows; ++i) {
                const Index k = frame[i];
                if (k < 0 || k >= span)
                    throw std::invalid_argument("Observation outside continuation frame range");
                next[i] = first[k];
                first[k] = Index(i);
            }
            for (Size i = 0; i < count; ++i) {
                const Index k = target[3*i];
                if (k < 0 || k >= span) continue;
                link[i] = head[k];
                head[k] = Index(i);
            }
            struct Sample { double x, y, z, d; Index group; };
            constexpr int limit = 1024;
            Sample samples[limit];
            for (Size k = 0; k < span; ++k) {
                if (first[k] < 0 || head[k] < 0) continue;
                int n = 0;
                for (Size j = first[k]; j >= 0; j = next[j]) {
                    if (n == limit) {
                        suitable = false;
                        break;
                    }
                    const auto* b = xyz + 3*j;
                    samples[n++] = {b[0]*pitch/scale[0], b[1]*pitch/scale[1],
                                    b[2]*spacing/scale[2], size[j]*pitch/scale[3], group[j]};
                }
                if (!suitable) break;
                for (Size i = head[k]; i >= 0; i = link[i]) {
                    const auto* a = query + 4*i;
                    if (!std::isfinite(a[0]) || !std::isfinite(a[1]) ||
                        !std::isfinite(a[2]) || !std::isfinite(a[3])) continue;
                    const auto* key = target + 3*i;
                    // A frame containing only the two parents returns the cap.
                    // Absent frames and nonfinite extrapolations retain NaN.
                    double best = 10000.;
                    for (int j = 0; j < n; ++j) {
                        const auto& b = samples[j];
                        if (b.group == key[1] || b.group == key[2]) continue;
                        const double dx = a[0]-b.x, dy = a[1]-b.y;
                        const double dz = a[2]-b.z, dd = a[3]-b.d;
                        best = std::min(best, dx*dx + dy*dy + dz*dz + dd*dd);
                    }
                    values[i] = std::sqrt(best);
                }
            }
        }
        if (!suitable) Py_RETURN_NONE;
        return as_bytes(values);
    });
}

// Match the paper's temporal policy without materializing three sorted data frames.
// Use original row positions as the last key, including when scores are tied.
struct Mode {
    Index row, starts_mode, number, lineage;
};

bool select_modes(const long long* keys, const double* xyz, const double* scores,
                  Size count, int gap, int cap, int radius, double xy, double depth,
                  std::vector<Index>& kept, Size& modes, Size& capped) {
    auto frame = [keys](Index i) { return keys[3*Size(i)+2]; };
    auto same_pair = [keys](Index i, Index j) {
        return keys[3*Size(i)] == keys[3*Size(j)] && keys[3*Size(i)+1] == keys[3*Size(j)+1];
    };
    auto preferred = [&](Index i, Index j) {
        if (scores[i] != scores[j]) return scores[i] > scores[j];
        if (frame(i) != frame(j)) return frame(i) < frame(j);
        return i < j;
    };
    std::vector<Index> order(count);
    long long first = frame(0), last = first;
    for (Index i = 0; i < count; ++i) {
        if (!std::isfinite(scores[i])) return false;
        for (int j = 0; j < 3; ++j) if (!std::isfinite(xyz[3*Size(i)+j])) return false;
        order[i] = i;
        first = std::min(first, frame(i));
        last = std::max(last, frame(i));
    }
    // Outside this range the reference groupby.diff() can round frame numbers.
    if (first < -(1LL << 52) || last > (1LL << 52)) return false;
    const long long span = last-first+1;
    if (radius >= 0 && (span > 4000000 || span > 8LL*count+1024)) return false;
    std::sort(order.begin(), order.end(), [&](Index i, Index j) {
        for (int k = 0; k < 3; ++k) {
            const auto a = keys[3*Size(i)+k], b = keys[3*Size(j)+k];
            if (a != b) return a < b;
        }
        return preferred(i, j);
    });
    std::vector<Mode> winners;
    std::vector<Index> ranks;
    Index number = 0;
    for (Size begin = 0; begin < count;) {
        const Index start = order[begin];
        if (!begin || keys[3*Size(start)] != keys[3*Size(order[begin-1])]) ranks.push_back(0);
        if (!begin || !same_pair(start, order[begin-1])) number = 0;
        Index best = start;
        Size end = begin+1;
        while (end < count && same_pair(start, order[end]) &&
               frame(order[end])-frame(order[end-1]) <= gap) {
            if (scores[order[end]] > scores[best]) best = order[end];
            ++end;
        }
        winners.push_back({best, best == start, ++number, Index(ranks.size()-1)});
        begin = end;
    }
    modes = Size(winners.size());
    std::sort(winners.begin(), winners.end(), [&](const Mode& a, const Mode& b) {
        return preferred(a.row, b.row);
    });
    // Each observed frame indexes a linked list of accepted rows. Suppressed
    // winners still consume a lineage slot but cannot suppress a later row.
    std::vector<Index> head(radius >= 0 ? Size(span) : 0, -1);
    std::vector<Index> next(radius >= 0 ? count : 0);
    for (const Mode& winner : winners) {
        const Index rank = ranks[winner.lineage]++;
        if (rank >= cap) continue;
        ++capped;
        const Index i = winner.row;
        if (radius >= 0) {
            const auto f = frame(i)-first;
            const auto* p = xyz+3*Size(i);
            bool conflict = false;
            for (auto t = std::max(0LL, f-radius); !conflict && t <= std::min(span-1, f+radius); ++t) {
                for (Index j = head[t]; j >= 0; j = next[j]) {
                    const auto* q = xyz+3*Size(j);
                    const double dx = std::abs(p[0]-q[0]), dy = std::abs(p[1]-q[1]);
                    if (dx > xy || dy > xy || std::abs(p[2]-q[2]) > depth) continue;
                    const double r = std::hypot(dx, dy);
                    // Python math.hypot and libm need not round the last bit alike.
                    if (dx && dy && std::abs(r-xy) <= 1.e-12*std::max(1., xy)) return false;
                    if (r <= xy) {
                        conflict = true;
                        break;
                    }
                }
            }
            if (conflict) continue;
            next[i] = head[f];
            head[f] = i;
        }
        kept.insert(kept.end(), {i, winner.starts_mode, winner.number, rank});
    }
    return true;
}

PyObject* temporal_selection(PyObject*, PyObject* args) {
    PyObject *keys, *points, *scores;
    int gap, cap, radius;
    double xy, depth;
    if (!PyArg_ParseTuple(args, "OOOiiidd", &keys, &points, &scores, &gap, &cap,
                          &radius, &xy, &depth)) return nullptr;
    return checked([&]() -> PyObject* {
        Buffer k(keys), p(points), s(scores);
        if (s.view.ndim != 1) throw std::invalid_argument("Expected a vector of scores");
        const Size count = s.view.shape[0];
        const auto* ids = k.read<long long>('q', count, 3);
        const auto* xyz = p.read<double>('d', count, 3);
        const auto* score = s.read<double>('d', count);
        if (count < 1 || count >= std::numeric_limits<Index>::max() || gap < 0 ||
            cap < 0 || radius < -1 || radius > 128 || !std::isfinite(xy) || xy < 0 ||
            !std::isfinite(depth) || depth < 0) Py_RETURN_NONE;
        std::vector<Index> kept;
        Size modes = 0, capped = 0;
        bool ok;
        {
            Unlocked unlock;
            ok = select_modes(ids, xyz, score, count, gap, cap, radius, xy, depth, kept, modes, capped);
        }
        if (!ok) Py_RETURN_NONE;
        return Py_BuildValue("Nnn", as_bytes(kept), modes, capped);
    });
}

PyMethodDef methods[] = {
    {"continuation", continuation, METH_VARARGS, "Measure distance to other tracks in later frames."},
    {"temporal_selection", temporal_selection, METH_VARARGS, "Select temporal modes in order of score."},
    {"frame_neighbors", frame_neighbors, METH_VARARGS, "Find frame-local neighbors in traversal order."},
    {"motion_lines", motion_lines, METH_VARARGS, "Fit short, robust lines to observed track windows."},
    {"polynomial_systems", polynomial_systems, METH_VARARGS, "Accumulate weighted trajectory systems."},
    {"score", score, METH_VARARGS, "Sum ordered tree leaves for a block of observations."},
    {"triplet_features", triplet_features::calculate, METH_VARARGS, "Compute triplet features for a candidate block."},
    {"triplet_points", triplet_points, METH_VARARGS, "Mark trajectory changes and scale triplet points."},
    {"build_grid", build_grid, METH_O, "Index triplet points by frame and normalized depth."},
    {"query_grid", query_grid<false>, METH_VARARGS, "Return all query and neighbor row pairs."},
    {"parent_pairs", query_grid<true>, METH_VARARGS, "Return distinct pairs with a marked parent."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__native() {
    PyObject* result = PyModule_Create(&module);
    if (result && PyModule_AddIntConstant(result, "MAX_FEATURES", max_features) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
