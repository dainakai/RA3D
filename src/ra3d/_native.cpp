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

// Keep the two children at a leaf equal to the leaf's own index. Every row in
// a block can then take the same number of steps, even in an unbalanced tree.
struct Node {
    double value;
    int left, right, feature, missing;
};

template<class T>
void walk(const T* data, Size stride, Size first, const std::vector<Node>& nodes,
          const std::vector<int>& depths, std::vector<double>& sums) {
    const Size rows = Size(sums.size());
    for (Size start = 0; start < rows; start += 256) {
        const Size stop = std::min(rows, start + 256);
        for (size_t t = 0; t < depths.size(); ++t) {
            const Node* root = nodes.data() + t * 64;
            for (Size i = start; i < stop; i += 8) {
                int count = int(std::min<Size>(8, stop - i));
                const Node* at[8] = {root, root, root, root, root, root, root, root};
                for (int d = 0; d < depths[t]; ++d) {
                    for (int j = 0; j < count; ++j) {
                        const Node* p = at[j];
                        double x = data[p->feature * stride + first + i + j];
                        int next = p->left + int(x > p->value) * (p->right - p->left);
                        at[j] = root + (std::isnan(x) ? p->missing : next);
                    }
                }
                for (int j = 0; j < count; ++j) sums[i + j] += at[j]->value;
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
            forest[i] = {left == right ? value[i] : cut[i], left, right,
                         feature, (w & (1 << 19)) ? left : right};
        }
        std::vector<double> sums(last - first, baseline);
        if (matrix.view.itemsize == sizeof(float)) {
            const auto* data = matrix.read<float>('f', features, rows);
            Unlocked unlock;
            walk(data, rows, first, forest, lengths, sums);
        } else {
            const auto* data = matrix.read<double>('d', features, rows);
            Unlocked unlock;
            walk(data, rows, first, forest, lengths, sums);
        }
        return as_bytes(sums);
    });
}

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
    std::vector<Point> points;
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
            if (!(p[0] >= 0 && p[0] <= 4000000 && std::fmod(p[0], 2.) == 0) ||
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
        grid->points.resize(n);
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

PyObject* query_grid(PyObject*, PyObject* args) {
    PyObject *capsule, *queries;
    double radius;
    Size first, last;
    if (!PyArg_ParseTuple(args, "OOdnn", &capsule, &queries, &radius, &first, &last)) return nullptr;
    auto grid = static_cast<const Grid*>(PyCapsule_GetPointer(capsule, grid_name));
    if (!grid) return nullptr;
    return checked([&]() -> PyObject* {
        Buffer input(queries);
        Size n = point_count(input);
        auto data = input.read<double>('d', n, 4);
        if (!(radius > 0 && radius < width) || first < 0 || first > last || last > n)
            throw std::invalid_argument("Invalid search radius or row range");
        std::vector<Index> matches;
        const double limit = radius * radius;
        const int bins = grid->bins;
        {
            Unlocked unlock;
            for (Size i = first; i < last; ++i) {
                auto q = data + 4 * i;
                const double t = q[0], z = (q[3] - grid->origin) / width;
                if (!std::isfinite(t) || std::fmod(t, 2.) != 0 || !std::isfinite(z) ||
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
                        matches.push_back(Index(i));
                        matches.push_back(p.row);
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

PyMethodDef methods[] = {
    {"frame_neighbors", frame_neighbors, METH_VARARGS, "Find frame-local neighbors in traversal order."},
    {"motion_lines", motion_lines, METH_VARARGS, "Fit short, robust lines to observed track windows."},
    {"polynomial_systems", polynomial_systems, METH_VARARGS, "Accumulate weighted trajectory systems."},
    {"score", score, METH_VARARGS, "Sum ordered tree leaves for a block of observations."},
    {"build_grid", build_grid, METH_O, "Index triplet points by frame and normalized depth."},
    {"query_grid", query_grid, METH_VARARGS, "Return all query and neighbor row pairs."},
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
