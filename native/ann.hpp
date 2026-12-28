#pragma once
#include "workers.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

// Independent of pybind11. A router only selects recordings. The index still
// evaluates the original, unquantized metric at every offset of each survivor.
namespace ann {
using std::vector;
using Code = std::array<uint8_t, 24>;
using Score = std::pair<int, int>;
using Scores = vector<Score>;

template<class A, class B>
inline int squared(const A& a, const B& b) {
    int sum = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        int d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

struct Hnsw {
    using Links = vector<vector<int>>;
    vector<Code> points;
    vector<Links> graph;
    int entry = 0;
    int base = 0;

    // Deterministic geometric heights with P(level >= l) = 8^-l.
    static int level(uint32_t i) {
        uint32_t z = (i+1) * 0x9e3779b9u;
        z ^= z >> 16;
        int h = 0;
        while (h < 8 && !(z & 7)) { ++h; z >>= 3; }
        return h;
    }
    int descend(const Code& q, int start, int layer) const {
        Score best{squared(q, points[start]), start};
        for (;;) {
            int node = best.second;
            for (int id : graph[node][layer])
                best = std::min(best, Score{squared(q, points[id]), id});
            if (node == best.second) return node;
        }
    }
    Scores beam(const Code& q, int start, int l, int ef, vector<uint32_t>& seen, uint32_t stamp) const {
        std::priority_queue<Score, Scores, std::greater<Score>> todo;
        std::priority_queue<Score> best;

        auto add = [&](int id) {
            if (seen[id] == stamp) return;
            seen[id] = stamp;
            Score s{squared(q, points[id]), id};
            if (int(best.size()) < ef || s < best.top()) {
                best.push(s);
                todo.push(s);
                if (int(best.size()) > ef) best.pop();
            }
        };
        add(start);
        while (!todo.empty() && todo.top() <= best.top()) {
            int i = todo.top().second;
            todo.pop();
            for (int j : graph[i][l]) add(j);
            // Keep the bottom layer connected even after reciprocal pruning.
            if (!l && i) add(i-1);
            if (!l && i+1 < int(graph.size())) add(i+1);
        }
        Scores out(best.size());
        while (!best.empty()) {
            out[best.size()-1] = best.top();
            best.pop();
        }
        return out;
    }
    void build(const Code* data, int offset, int n) {
        base = offset;
        points.assign(data+offset, data+offset+n);
        graph.reserve(n);
        vector<uint32_t> seen(n);
        uint32_t stamp = 0;
        for (int i = 0; i < n; ++i) {
            int h = level(base+i);
            Links links(h+1);
            int highest = i ? int(graph[entry].size()) - 1 : -1;
            int p = entry;
            for (int l = highest; l > h; --l) p = descend(points[i], p, l);
            for (int l = std::min(highest, h); l >= 0; --l) {
                // Reuse visitation marks instead of clearing O(n) bytes per insertion.
                if (++stamp == 0) { std::fill(seen.begin(), seen.end(), 0); ++stamp; }
                auto near = beam(points[i], p, l, 24, seen, stamp);
                p = near.front().second;
                for (size_t k = 0; k < std::min<size_t>(8, near.size()); ++k) {
                    int v = near[k].second;
                    links[l].push_back(v);
                    auto& back = graph[v][l];
                    back.push_back(i);
                    if (back.size() > (l ? 8u : 16u)) {
                        auto score = [&](int a) { return Score{squared(points[v], points[a]), a}; };
                        auto worst = std::max_element(back.begin(), back.end(),
                            [&](int a, int b) { return score(a) < score(b); });
                        *worst = back.back();
                        back.pop_back();
                    }
                }
            }
            graph.push_back(std::move(links));
            if (h > highest) entry = i;
        }
    }
    Scores search(const Code& q, int ef) const {
        int p = entry;
        for (int l = int(graph[p].size())-1; l > 0; --l) p = descend(q, p, l);
        vector<uint32_t> seen(graph.size());
        return beam(q, p, 0, ef, seen, 1);
    }
};

template<size_t D> using V = std::array<int,D>;
template<size_t D>
Score nearest(const V<D>& x, const vector<V<D>>& book) {
    Score best{std::numeric_limits<int>::max(),0};
    for (int j = 0; j < int(book.size()); ++j)
        best = std::min(best, Score{squared(x,book[j]),j});
    return best;
}
template<size_t D>
vector<V<D>> train(const vector<V<D>>& x, size_t k) {
    k = std::min(k, x.size());
    vector<V<D>> book(k);
    for (size_t j = 0; j < k; ++j) book[j] = x[j*x.size()/k];
    for (int pass = 0; pass < 5; ++pass) {
        vector<V<D>> sums(k);
        vector<int> counts(k);
        for (auto& row : x) {
            int id = nearest(row,book).second;
            ++counts[id];
            for (size_t d = 0; d < D; ++d) sums[id][d] += row[d];
        }
        for (size_t j = 0; j < k; ++j) if (counts[j])
            for (size_t d = 0; d < D; ++d) book[j][d] = sums[j][d]/counts[j];
    }
    return book;
}

struct IvfPq {
    struct Item { int row; std::array<uint8_t,6> codes; };
    vector<V<24>> coarse;
    std::array<vector<V<4>>,6> books;
    vector<vector<Item>> lists;
    static V<24> widen(const Code& x) {
        V<24> out;
        std::copy(x.begin(),x.end(),out.begin());
        return out;
    }
    static V<4> residual(const V<24>& x, const V<24>& c, int part) {
        V<4> r;
        for (int j = 0; j < 4; ++j) r[j] = x[4*part+j]-c[4*part+j];
        return r;
    }
    void build(const Code* data, int n, int cells = 32) {
        size_t m = std::min(32*cells,n);
        vector<V<24>> sample(m);
        for (size_t i = 0; i < m; ++i) sample[i] = widen(data[i*n/m]);
        coarse = train(sample,cells);
        lists.resize(coarse.size());
        std::array<vector<V<4>>,6> parts;
        for (auto& x : sample) {
            auto& c = coarse[nearest(x,coarse).second];
            for (int j = 0; j < 6; ++j) parts[j].push_back(residual(x,c,j));
        }
        for (int j = 0; j < 6; ++j) books[j] = train(parts[j],16);
        for (int i = 0; i < n; ++i) {
            auto x = widen(data[i]);
            int cell = nearest(x,coarse).second;
            Item item{i,{}};
            for (int j = 0; j < 6; ++j)
                item.codes[j] = uint8_t(nearest(residual(x,coarse[cell],j),books[j]).second);
            lists[cell].push_back(item);
        }
    }
    void search(const Code& q, const vector<int>& owners, vector<int>& costs, int budget) const {
        auto x = widen(q);
        Scores probes;
        for (int i = 0; i < int(coarse.size()); ++i)
            probes.emplace_back(squared(x,coarse[i]),i);
        std::sort(probes.begin(),probes.end());
        int found = 0, visited = 0;
        for (auto [distance,cell] : probes) {
            int lut[6][16];
            for (int j = 0; j < 6; ++j) {
                auto r = residual(x,coarse[cell],j);
                for (size_t c = 0; c < books[j].size(); ++c)
                    lut[j][c] = squared(r,books[j][c]);
            }
            for (auto& item : lists[cell]) {
                int d = 0;
                for (int j = 0; j < 6; ++j) d += lut[j][item.codes[j]];
                int& score = costs[owners[item.row]];
                found += score == std::numeric_limits<int>::max();
                score = std::min(score,d);
            }
            if (++visited >= 4 && found >= budget) break;
        }
    }
};

struct Router {
    vector<int> owners;
    int tracks;
    vector<Hnsw> graphs;
    IvfPq pq;
    vector<vector<int>> postings;

    Router(const Code* data, vector<int> ids, const std::string& method, Workers& workers)
        : owners(std::move(ids)), tracks(owners.back()+1) {
        int n = int(owners.size());
        if (method == "hnsw-native") {
            graphs.resize(std::min(4,n));
            workers.ranges(graphs.size(), [&](size_t begin, size_t end) {
                for (size_t g = begin; g < end; ++g) {
                    int offset = int(g*n/graphs.size());
                    graphs[g].build(data,offset,int((g+1)*n/graphs.size())-offset);
                }
            });
        } else if (method == "ivfpq") {
            pq.build(data,n);
        } else if (method == "segments") {
            postings.resize(24*256);
            workers.ranges(24,[&](size_t begin,size_t end) {
                for (size_t j = begin; j < end; ++j)
                    for (int i = 0; i < n; ++i)
                        postings[j*256+data[i][j]].push_back(i);
            });
        } else throw std::invalid_argument("Unknown router");
    }
    vector<int> select(const Code& q, int budget) const {
        budget = std::min(tracks,budget);
        vector<int> costs(tracks,std::numeric_limits<int>::max());
        if (!graphs.empty()) {
            for (auto& g : graphs) {
                auto result = g.search(q,std::max(96,budget));
                for (auto [d,i] : result) {
                    int& score = costs[owners[g.base+i]];
                    score = std::min(score,d);
                }
            }
        } else if (!postings.empty()) {
            vector<uint8_t> votes(owners.size());
            std::fill(costs.begin(),costs.end(),0);
            for (int j = 0; j < 24; ++j)
                for (int i : postings[j*256+q[j]]) {
                    int& score = costs[owners[i]];
                    score = std::min(score,-int(++votes[i]));
                }
        } else pq.search(q,owners,costs,budget);
        Scores ranked;
        ranked.reserve(tracks);
        for (int t = 0; t < tracks; ++t) ranked.emplace_back(costs[t],t);
        if (budget < tracks) std::nth_element(ranked.begin(),ranked.begin()+budget,ranked.end());
        vector<int> out(budget);
        for (int j = 0; j < budget; ++j) out[j] = ranked[j].second;
        return out;
    }
};
} // namespace ann
