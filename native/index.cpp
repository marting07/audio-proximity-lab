// Exact metric indexes over fixed-length, track-labelled windows.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <vector>
#include "kernels.hpp"
#include "workers.hpp"
#include "ann.hpp"
#include "mapped.hpp"
#include <cstring>
#include <memory>

namespace py = pybind11;
using std::vector;
using Rows = vector<int>;
using Hit = std::pair<double, int>;
constexpr double inf = std::numeric_limits<double>::infinity();

// The pruning radius is defined by k different tracks. A window can improve
// an existing track without changing the number of distinct neighbours.
struct TopK {
    const Rows& owners;
    int k;
    vector<Hit> best;
    std::set<Hit> leaders;
    size_t evaluations = 0;

    TopK(const Rows& o, int count, int k) : owners(o), k(k), best(count, {inf, -1}) {}

    double radius() const {
        return int(leaders.size()) < k ? inf : leaders.rbegin()->first;
    }

    void offer(int id, double d) {
        auto& old = best[owners[id]];
        Hit hit{d, id};
        if (hit >= old || (int(leaders.size()) == k && hit >= *leaders.rbegin())) return;
        leaders.erase(old);
        leaders.insert(hit);
        old = hit;
        if (int(leaders.size()) > k) leaders.erase(std::prev(leaders.end()));
    }
};

struct Node {
    int a = -1, b = -1;
    double split = 0;
    Rows rows;
    vector<Node> children;
    // Distance ranges to both pivots for MVP subtrees.
    double lo[2] = {inf, inf}, hi[2] = {0, 0};
};

struct BKNode {
    int pivot;
    Rows duplicates;
    std::map<int, int> edges;
};

template<class T>
class Index {
    using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;
    static constexpr bool binary = std::is_same_v<T, uint64_t>;
    Matrix data;
    bool neon;
    mutable Workers workers;
    Rows owners, starts;
    std::string method;
    int n, dim, tracks, stride;
    Node root;
    vector<BKNode> bk;
    Rows pivots;
    vector<double> table;
    std::mt19937 rng{42};

    const T* row(int i) const {
        // Each previous track contributes width - 1 extra frames, omitted
        // from the searchable row IDs so windows never cross boundaries.
        size_t offset = size_t(i) * stride;
        if constexpr (!binary) offset += size_t(owners[i]) * (dim - stride);
        return data.data() + offset;
    }

    double distance(const T* x, const T* y) const {
        if constexpr (binary) return kernels::bits(x, y, dim, neon);
        else return kernels::l2(x, y, dim, neon);
    }

    double check(int i, const T* q, TopK& top) const {
        ++top.evaluations;
        double d = distance(q, row(i));
        top.offer(i, d);
        return d;
    }

    static double coordinate(const T* x, int j) {
        if constexpr (binary) return (x[j / 64] >> (j % 64)) & 1;
        else return x[j];
    }

    // Use a different coordinate at each depth. For bits, split at 0.5 so
    // the far branch contributes one whole Hamming mismatch.
    void build_kd(Node& node, Rows ids, int depth) {
        int dims = binary ? dim * 64 : dim;
        if (ids.size() <= 128 || depth == dims) {
            node.rows = std::move(ids);
            return;
        }
        auto mid = ids.begin() + ids.size() / 2;
        if constexpr (binary) {
            for (; depth < dims; ++depth) {
                mid = std::partition(ids.begin(), ids.end(), [&](int i) {
                    return coordinate(row(i), depth) == 0;
                });
                if (mid != ids.begin() && mid != ids.end()) break;
            }
            if (depth == dims) {
                node.rows = std::move(ids);
                return;
            }
            node.split = 0.5;
        } else {
            std::nth_element(ids.begin(), mid, ids.end(), [&](int i, int j) {
                return row(i)[depth] < row(j)[depth];
            });
            node.split = row(*mid)[depth];
        }
        node.a = depth;
        node.children.resize(2);
        build_kd(node.children[0], Rows(ids.begin(), mid), depth + 1);
        build_kd(node.children[1], Rows(mid, ids.end()), depth + 1);
    }

    void visit_kd(const Node& node, const T* q, TopK& top, double bound) const {
        if (node.a < 0) {
            for (int i : node.rows) check(i, q, top);
            return;
        }
        double gap = coordinate(q, node.a) - node.split;
        int near = gap >= 0;
        visit_kd(node.children[near], q, top, bound);
        double next = bound + (binary ? 1 : gap * gap);
        if ((binary ? next : std::sqrt(next)) <= top.radius() + 1e-10)
            visit_kd(node.children[1 - near], q, top, next);
    }

    // VP uses two radial partitions. MVP splits each of three shells
    // into three more using a second shared pivot, storing tight bounds.
    void build_vp(Node& node, Rows ids, bool multi) {
        if (ids.size() <= 128) {
            node.rows = std::move(ids);
            return;
        }
        node.a = ids.back();
        ids.pop_back();
        if (multi) {
            node.b = ids.back();
            ids.pop_back();
        }
        struct Entry { int id; double a, b; };
        vector<Entry> items;
        items.reserve(ids.size());
        for (int i : ids)
            items.push_back({i, distance(row(i), row(node.a)),
                             multi ? distance(row(i), row(node.b)) : 0});
        std::sort(items.begin(), items.end(), [](auto x, auto y) { return x.a < y.a; });
        int shells = multi ? 3 : 2, sectors = multi ? 3 : 1;
        for (int s = 0; s < shells; ++s) {
            auto begin = items.begin() + items.size() * s / shells;
            auto end = items.begin() + items.size() * (s + 1) / shells;
            if (multi) std::sort(begin, end, [](auto x, auto y) { return x.b < y.b; });
            for (int t = 0; t < sectors; ++t) {
                Node& child = node.children.emplace_back();
                Rows members;
                auto last = begin + (end - begin) * (t + 1) / sectors;
                for (auto it = begin + (end - begin) * t / sectors; it < last; ++it) {
                    members.push_back(it->id);
                    child.lo[0] = std::min(child.lo[0], it->a);
                    child.hi[0] = std::max(child.hi[0], it->a);
                    child.lo[1] = std::min(child.lo[1], it->b);
                    child.hi[1] = std::max(child.hi[1], it->b);
                }
                build_vp(child, std::move(members), multi);
            }
        }
    }

    void visit_vp(const Node& node, const T* q, TopK& top) const {
        if (node.a < 0) {
            for (int i : node.rows) check(i, q, top);
            return;
        }
        double a = check(node.a, q, top);
        double b = node.b < 0 ? 0 : check(node.b, q, top);
        std::pair<double, const Node*> order[9];
        int count = 0;
        for (const auto& child : node.children) {
            double lower = std::max({child.lo[0] - a, a - child.hi[0],
                                     child.lo[1] - b, b - child.hi[1]});
            order[count++] = {lower, &child};
        }
        std::sort(order, order + count);
        for (int i = 0; i < count && order[i].first <= top.radius() + 1e-10; ++i)
            visit_vp(*order[i].second, q, top);
    }

    // ceil(c*d) is integer-valued and obeys the triangle inequality.
    // Only routing uses these shells. Ranking always uses the original metric.
    static int shell(double d) { return binary ? int(d) : int(std::ceil(16 * d)); }

    void build_bk() {
        bk.reserve(n);
        bk.push_back({0, {}, {}});
        for (int i = 1; i < n; ++i) {
            int pos = 0;
            while (true) {
                auto& node = bk[pos];
                int edge = shell(distance(row(i), row(node.pivot)));
                if (!edge) {
                    node.duplicates.push_back(i);
                    break;
                }
                auto result = node.edges.emplace(edge, int(bk.size()));
                if (result.second) {
                    bk.push_back({i, {}, {}});
                    break;
                }
                pos = result.first->second;
            }
        }
    }

    void visit_bk(const T* q, TopK& top) const {
        Rows stack{0};
        while (!stack.empty()) {
            const auto& node = bk[stack.back()];
            stack.pop_back();
            double d = check(node.pivot, q, top);
            for (int i : node.duplicates) top.offer(i, d);
            double r = top.radius();
            int delta = std::isfinite(r) ? shell(r + 1e-10) : INT_MAX / 2;
            for (auto it = node.edges.lower_bound(shell(d) - delta);
                 it != node.edges.end() && it->first <= shell(d) + delta; ++it)
                stack.push_back(it->second);
        }
    }

    void build_clusters(Rows ids) {
        // Remove the nearest block at each step. All later clusters are
        // outside this covering radius (up to ties on the boundary).
        while (!ids.empty()) {
            Node& cluster = root.children.emplace_back();
            cluster.a = ids.back();
            ids.pop_back();
            vector<Hit> order;
            order.reserve(ids.size());
            for (int i : ids) order.emplace_back(distance(row(i), row(cluster.a)), i);
            size_t count = std::min<size_t>(1024, ids.size());
            if (count < ids.size())
                std::nth_element(order.begin(), order.begin() + count, order.end());
            ids.clear();
            for (size_t j = 0; j < order.size(); ++j) {
                if (j < count) {
                    cluster.rows.push_back(order[j].second);
                    cluster.split = std::max(cluster.split, order[j].first);
                } else ids.push_back(order[j].second);
            }
        }
    }

    void visit_clusters(const T* q, TopK& top) const {
        for (const auto& cluster : root.children) {
            double d = check(cluster.a, q, top);
            if (d <= top.radius() + cluster.split + 1e-10)
                for (int i : cluster.rows) check(i, q, top);
            if (d + top.radius() + 1e-10 < cluster.split) break;
        }
    }

    // LAESA uses distances to random references. Permutation search
    // replaces distances by the inverse permutation of the same references.
    static void ranks(double* values, int m) {
        int order[32];
        std::iota(order, order + m, 0);
        std::sort(order, order + m, [&](int a, int b) {
            return values[a] == values[b] ? a < b : values[a] < values[b];
        });
        for (int j = 0; j < m; ++j) values[order[j]] = j;
    }

    void build_table(Rows ids, Rows refs) {
        int m = std::min(n, method == "laesa" ? 16 : 32);
        if (refs.empty()) {
            std::shuffle(ids.begin(), ids.end(), rng);
            refs.assign(ids.begin(), ids.begin() + m);
        }
        if (int(refs.size()) != m || *std::min_element(refs.begin(), refs.end()) < 0 ||
            *std::max_element(refs.begin(), refs.end()) >= n ||
            int(std::set<int>(refs.begin(), refs.end()).size()) != m)
            throw std::invalid_argument("Invalid reference IDs");
        pivots = std::move(refs);
        table.resize(size_t(m) * n);
        for (int i = 0; i < n; ++i) {
            double* values = table.data() + size_t(i) * m;
            for (int j = 0; j < m; ++j) values[j] = distance(row(i), row(pivots[j]));
            if (method == "perm") ranks(values, m);
        }
    }

    void visit_table(const T* q, TopK& top) const {
        int m = int(pivots.size());
        vector<double> values(m);
        vector<bool> seen(n);
        for (int j = 0; j < m; ++j) {
            values[j] = check(pivots[j], q, top);
            seen[pivots[j]] = true;
        }
        if (method == "laesa") {
            for (int i = 0; i < n; ++i) {
                if (seen[i]) continue;
                const double* ref = table.data() + size_t(i) * m;
                int j = 0;
                double radius = top.radius() + 1e-10;
                while (j < m && std::abs(ref[j] - values[j]) <= radius) ++j;
                if (j == m) check(i, q, top);
            }
            return;
        }
        ranks(values.data(), m);
        vector<std::pair<int, int>> scores;
        scores.reserve(n);
        for (int i = 0; i < n; ++i) {
            if (seen[i]) continue;
            const double* ref = table.data() + size_t(i) * m;
            int score = 0;
            for (int j = 0; j < m; ++j) score += int(std::abs(ref[j] - values[j]));
            scores.emplace_back(score, i);
        }
        size_t budget = std::min(scores.size(), size_t(std::max(256, (n + 19) / 20)));
        if (budget < scores.size())
            std::nth_element(scores.begin(), scores.begin() + budget, scores.end());
        for (size_t i = 0; i < budget; ++i) check(scores[i].second, q, top);
        if (int(top.leaders.size()) < top.k) {
            std::sort(scores.begin() + budget, scores.end());
            for (size_t i = budget; i < scores.size() && int(top.leaders.size()) < top.k; ++i)
                check(scores[i].second, q, top);
        }
    }

public:
    Index(Matrix x, Rows labels, std::string key, int width, Rows refs, const std::string& kernel, int threads)
        : data(std::move(x)), neon(kernels::select(kernel)), workers(threads),
          owners(std::move(labels)), method(std::move(key)) {
        if (data.ndim() != 2 || !data.size() || owners.empty() || owners.size() > INT_MAX
            || width <= 0 || (binary && width != 1)
            || data.shape(0) > INT_MAX || data.shape(1) > INT_MAX / 64 / width)
            throw std::invalid_argument("Invalid index dimensions");
        n = int(owners.size());
        stride = int(data.shape(1));
        dim = stride * width;
        if (*std::min_element(owners.begin(), owners.end()) < 0 ||
            *std::max_element(owners.begin(), owners.end()) >= n)
            throw std::invalid_argument("Invalid owner IDs");
        tracks = 1 + *std::max_element(owners.begin(), owners.end());
        if (n + size_t(tracks) * (width - 1) != size_t(data.shape(0)))
            throw std::invalid_argument("Invalid frame layout");
        if (!std::is_sorted(owners.begin(), owners.end()))
            throw std::invalid_argument("Expected contiguous tracks");
        for (int i = 0; i < n; ++i) {
            if (i == 0 || owners[i] != owners[i-1]) starts.push_back(i);
        }
        if (int(starts.size()) != tracks) throw std::invalid_argument("Missing track ID");
        starts.push_back(n);
        Rows ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        if (method == "linear") return;
        else if (method == "kd") build_kd(root, std::move(ids), 0);
        else if (method == "vp" || method == "mvp") build_vp(root, std::move(ids), method == "mvp");
        else if (method == "bk") build_bk();
        else if (method == "lc") build_clusters(std::move(ids));
        else if (method == "laesa" || method == "perm") build_table(std::move(ids), std::move(refs));
        else throw std::invalid_argument("Unknown index");
    }

    using Result = std::pair<vector<Hit>, size_t>;

    // One local minimum per track. Merge in a fixed order, with global row
    // as the secondary key, irrespective of worker completion order.
    Result scan(const T* q, int k, const Rows* ids, bool parallel) const {
        const size_t count = ids ? ids->size() : size_t(tracks);
        const T* base = data.data();
        vector<Hit> minima(count);
        auto fill = [&](size_t a, size_t b) {
            for (size_t j = a; j < b; ++j) {
                int t = ids ? (*ids)[j] : int(j);
                int start = starts[t];
                const T* x = base + size_t(start) * stride + size_t(t) * (dim - stride);
                Hit best{inf, start};
                for (int i = start; i < starts[t+1]; ++i, x += stride) {
                    double d = distance(x, q);
                    if (d < best.first) best = {d, i};
                }
                minima[j] = best;
            }
        };
        if (parallel) workers.ranges(count, fill);
        else fill(0, count);
        TopK top(owners, tracks, k);
        for (auto [d, i] : minima) {
            int t = owners[i];
            top.evaluations += starts[t+1] - starts[t];
            top.offer(i, d);
        }
        return {vector<Hit>(top.leaders.begin(), top.leaders.end()), top.evaluations};
    }

    Result one(const T* q, int k, bool parallel) const {
        if (method == "linear") return scan(q, k, nullptr, parallel);
        TopK top(owners, tracks, k);
        if (method == "kd") visit_kd(root, q, top, 0);
        else if (method == "vp" || method == "mvp") visit_vp(root, q, top);
        else if (method == "bk") visit_bk(q, top);
        else if (method == "lc") visit_clusters(q, top);
        else visit_table(q, top);
        return {vector<Hit>(top.leaders.begin(), top.leaders.end()), top.evaluations};
    }

    Result search(Matrix query, int k) const {
        if (query.size() != dim || k < 1) throw std::invalid_argument("Invalid query");
        return one(query.data(), k, true);
    }

    vector<Result> search_batch(Matrix queries, int k) const {
        if (queries.ndim() != 2 || queries.shape(1) != dim || k < 1)
            throw std::invalid_argument("Invalid batch");
        const T* q = queries.data();
        vector<Result> results(queries.shape(0));
        workers.ranges(results.size(), [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) results[i] = one(q + i * dim, k, false);
        });
        return results;
    }

    // The screen keeps one minimum per recording, independent of its length.
    // It never exposes a coarse offset to the exact verification step.
    using Code = std::conditional_t<binary, uint64_t, uint8_t>;
    using Codes = py::array_t<Code, py::array::c_style | py::array::forcecast>;

    Rows shortlist(Codes codes, Codes query, int budget) const {
        if (codes.ndim() != 2 || codes.shape(0) != n || codes.shape(1) <= 0 ||
            codes.shape(1) > 32768 || query.size() != codes.shape(1) || budget < 1)
            throw std::invalid_argument("Invalid screen dimensions or candidate count");
        const int width = int(codes.shape(1));
        const Code* x = codes.data();
        const Code* q = query.data();
        vector<std::pair<int, int>> ranks(tracks);
        workers.ranges(tracks, [&](size_t a, size_t b) {
            for (size_t t = a; t < b; ++t) {
                int best = INT_MAX;
                for (int i = starts[t]; i < starts[t + 1]; ++i) {
                    const Code* code = x + size_t(i) * width;
                    int d;
                    if constexpr (binary) d = kernels::bits(code, q, width, neon);
                    else d = kernels::quantized(code, q, width, neon);
                    best = std::min(best, d);
                }
                ranks[t] = {best, int(t)};
            }
        });
        if (budget < tracks) {
            std::nth_element(ranks.begin(), ranks.begin() + budget, ranks.end());
            ranks.resize(budget);
        }
        Rows ids;
        for (auto hit : ranks) ids.push_back(hit.second);
        return ids;
    }

    std::pair<vector<Hit>, size_t> verify(Matrix query, int k, const Rows& ids) const {
        if (query.size() != dim || k < 1 || ids.empty())
            throw std::invalid_argument("Invalid verification request");
        for (int t : ids)
            if (t < 0 || t >= tracks) throw std::invalid_argument("Invalid track ID");
        return scan(query.data(), k, &ids, true);
    }

    using Bytes = py::array_t<uint8_t, py::array::c_style>;
    std::unique_ptr<ann::Router> make_router(Bytes codes, Rows labels, const std::string& key) const {
        if (codes.ndim() != 2 || codes.shape(1) != 24 || labels.empty() ||
            codes.shape(0) != py::ssize_t(labels.size()) || labels.size() > INT_MAX ||
            labels.front() != 0 || labels.back() != tracks-1)
            throw std::invalid_argument("Invalid routing descriptors");
        for (size_t j = 1; j < labels.size(); ++j) {
            if (labels[j] < labels[j-1] || labels[j] > tracks-1 || labels[j]-labels[j-1] > 1)
                throw std::invalid_argument("Non-contiguous descriptor owners");
        }
        vector<ann::Code> data(labels.size());
        static_assert(sizeof(ann::Code) == 24);
        std::memcpy(data.data(), codes.data(), codes.size());
        return std::make_unique<ann::Router>(data.data(), std::move(labels), key, workers);
    }

    vector<Result> routed_batch(Matrix queries, Bytes codes, const ann::Router& router,
                                int k, int budget) const {
        if (queries.ndim() != 2 || queries.shape(1) != dim || k < 1 || budget < k ||
            router.tracks != tracks || codes.ndim() != 2 || codes.shape(1) != 24 ||
            codes.shape(0) != queries.shape(0))
            throw std::invalid_argument("Invalid routed batch");
        const T* q = queries.data();
        const uint8_t* bytes = codes.data();
        vector<Result> results(queries.shape(0));
        workers.ranges(results.size(), [&](size_t a, size_t b) {
            for (size_t i = a; i < b; ++i) {
                ann::Code code;
                std::memcpy(code.data(),bytes + 24*i,24);
                Rows selected = router.select(code,budget);
                results[i] = scan(q + i*dim,k,&selected,false);
            }
        });
        return results;
    }

    static void bind(py::module_& m, const char* name) {
        py::class_<Index>(m, name)
            .def(py::init<Matrix, Rows, std::string, int, Rows, const std::string&, int>(),
                 py::arg("matrix"), py::arg("owners"), py::arg("method"), py::arg("width"),
                 py::arg("pivots") = Rows{}, py::kw_only(), py::arg("kernel") = "auto",
                 py::arg("threads") = 1)
            .def_property_readonly("kernel", [](const Index& ix) { return ix.neon ? "neon" : "portable"; })
            .def_property_readonly("threads", [](const Index& ix) { return ix.workers.size(); })
            .def("search_batch", &Index::search_batch)
            .def("make_router", &Index::make_router)
            .def("routed_batch", &Index::routed_batch)
            .def("shortlist", &Index::shortlist)
            .def("verify", &Index::verify)
            .def("search", &Index::search);
    }
};

PYBIND11_MODULE(_native, m) {
    m.def("mapped_build", &mapped::build);
    m.def("mapped_select", &mapped::select);
    m.def("temporal_ses", &mapped::scan<uint8_t,true>);
    m.def("temporal_sfs", &mapped::scan<double,true>);
    m.def("mapped_ses", &mapped::scan<uint8_t>);
    m.def("mapped_sfs", &mapped::scan<double>);
    py::class_<ann::Router>(m, "Router");
    Index<uint64_t>::bind(m, "Binary");
    Index<double>::bind(m, "Euclidean");
}
