#pragma once
#include "ann.hpp"
#include "kernels.hpp"
#include <cstring>
#include <pybind11/numpy.h>

namespace mapped {
namespace py = pybind11;
using std::vector;
template<typename T> using Array = py::array_t<T, py::array::c_style>;
inline void require(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid persistent index or query");
}

// Flat int32 layout shared with Rust. Offsets are absolute word indices.
inline py::array_t<int32_t> build(Array<uint8_t> codes, const std::string& method) {
    require(codes.ndim()==2 && codes.shape(1)==24 && codes.shape(0)>0 && codes.shape(0)<=20000000);
    int n = int(codes.shape(0));
    vector<ann::Code> data(n);
    static_assert(sizeof(ann::Code)==24);
    std::memcpy(data.data(), codes.data(), codes.size());
    vector<int32_t> words;
    if (method=="hnsw") {
        ann::Hnsw h;
        h.build(data.data(),0,n);
        words.reserve(19*n+2);
        words.resize(n+2);
        words[0] = h.entry;
        for (int i=0; i<n; ++i) {
            words[i+1] = int(words.size());
            int capacity = 16;
            for (const auto& layer : h.graph[i]) {
                size_t end = words.size()+capacity;
                words.insert(words.end(),layer.begin(),layer.end());
                words.resize(end,-1);
                capacity = 8;
            }
        }
        words[n+1] = int(words.size());
    } else if (method=="ivfpq") {
        ann::IvfPq pq;
        pq.build(data.data(),n,128);
        words.reserve(2*n+4096);
        words.push_back(int(pq.coarse.size()));
        words.push_back(int(pq.books[0].size()));
        for (auto& c : pq.coarse) words.insert(words.end(),c.begin(),c.end());
        for (auto& book : pq.books)
            for (auto& c : book) words.insert(words.end(),c.begin(),c.end());
        size_t offsets = words.size();
        words.resize(offsets+pq.lists.size()+1);
        for (size_t j=0; j<pq.lists.size(); ++j) {
            words[offsets+j] = int(words.size());
            for (auto& item : pq.lists[j]) {
                int packed = 0;
                for (int r=0;r<6;++r) packed |= int(item.codes[r]) << (4*r);
                words.push_back(item.row);
                words.push_back(packed);
            }
        }
        words[offsets+pq.lists.size()] = int(words.size());
    } else require(false);
    return py::array_t<int32_t>(words.size(),words.data());
}
} // namespace mapped

#include <unordered_set>
#include <tuple>
namespace mapped {
using namespace ann;

struct View {
    const int32_t* w;
    int length;
    const uint8_t* codes;
    int n;

    Score score(const Code& q, int i) const {
        require(i>=0 && i<n);
        return {squared(q,codes+size_t(i)*24),i};
    }
    int height(int i) const {
        require(i>=0 && i<n);
        int a=w[i+1], b=w[i+2];
        require(a>=n+2 && b<=length && b>=a && b-a>=16 && b-a<=80 && (b-a)%8==0);
        return (b-a-16)/8;
    }
    template<class F> void neighbors(int i, int l, F visit) const {
        require(height(i)>=l);
        int a=w[i+1]+(l ? 8+8*l : 0);
        for (int j=0; j<(l ? 8 : 16); ++j) {
            int v=w[a+j];
            if (v==-1) break;
            require(v>=0 && v<n);
            visit(v);
        }
        if (!l && i>0) visit(i-1);
        if (!l && i+1<n) visit(i+1);
    }
    Scores graph(const Code& q, int ef) const {
        require(length>=n+2 && w[1]==n+2 && w[n+1]==length);
        Score start=score(q,w[0]);
        for (int l=height(w[0]); l>0; --l) {
            int prev;
            do {
                prev=start.second;
                neighbors(prev,l,[&](int v){ start=std::min(start,score(q,v)); });
            } while (prev!=start.second);
        }
        std::unordered_set<int> seen;
        std::priority_queue<Score,Scores,std::greater<Score>> todo;
        std::priority_queue<Score> best;
        auto add=[&](int i) {
            if (!seen.insert(i).second) return;
            auto s=score(q,i);
            if (int(best.size())<ef || s<best.top()) {
                todo.push(s);
                best.push(s);
                if (int(best.size())>ef) best.pop();
            }
        };
        add(start.second);
        while (!todo.empty() && todo.top()<=best.top()) {
            int i=todo.top().second;
            todo.pop();
            neighbors(i,0,add);
        }
        Scores out(best.size());
        while (!best.empty()) { out[best.size()-1]=best.top(); best.pop(); }
        return out;
    }
    Scores pq(const Code& q, int need) const {
        require(length>=2 && w[0]==std::min(n,128) && w[1]==std::min(n,16));
        int k=w[0], b=w[1], books=2+24*k, off=books+24*b;
        require(length==off+k+1+2*n && w[off]==off+k+1 && w[off+k]==length);
        for (int i=2;i<off;++i) require(w[i]>=-255 && w[i]<=255);
        // At most anchors * limit rows are needed for limit distinct tracks.
        Scores probes, out;
        out.reserve(need);
        for (int i=0;i<k;++i) probes.emplace_back(squared(q,w+2+24*i),i);
        std::sort(probes.begin(),probes.end());
        int visited=0;
        for (auto [dist,c] : probes) {
            int lut[6][16];
            for (int j=0;j<6;++j) {
                V<4> r=IvfPq::residual(IvfPq::widen(q),center(c),j);
                for (int z=0;z<b;++z) lut[j][z]=squared(r,w+books+4*(j*b+z));
            }
            int a=w[off+c], end=w[off+c+1];
            require(a>=off+k+1 && end>=a && end<=length && (end-a)%2==0);
            for (int i=a;i<end;i+=2) {
                int id=w[i], packed=w[i+1], d=0;
                require(id>=0 && id<n && packed>=0 && packed<1<<24);
                for (int j=0;j<6;++j) {
                    int z=(packed>>(4*j))&15;
                    require(z<b);
                    d+=lut[j][z];
                }
                Score s{d,id};
                if (int(out.size())<need) {
                    out.push_back(s);
                    std::push_heap(out.begin(),out.end());
                } else if (s<out.front()) {
                    std::pop_heap(out.begin(),out.end());
                    out.back()=s;
                    std::push_heap(out.begin(),out.end());
                }
            }
            if (++visited>=4 && int(out.size())>=need) break;
        }
        std::sort_heap(out.begin(),out.end());
        return out;
    }
    V<24> center(int c) const {
        V<24> x;
        std::copy_n(w+2+c*24,24,x.begin());
        return x;
    }
};

template<class T> inline void aligned(const Array<T>& a) {
    require(reinterpret_cast<uintptr_t>(a.data())%alignof(T)==0);
}

inline vector<vector<int>> select(Array<int32_t> words, Array<uint8_t> codes,
        Array<uint8_t> queries, const std::string& method, int anchors, int limit, int threads) {
    aligned(words);
    require(words.ndim()==1 && words.size()<=INT_MAX && codes.ndim()==2 && codes.shape(1)==24 &&
        codes.shape(0)>0 && codes.shape(0)<=20000000 && queries.ndim()==2 && queries.shape(1)==24 &&
        (method=="hnsw" || method=="ivfpq") && anchors>=1 && anchors<=7 &&
        codes.shape(0)%anchors==0 && limit>=1 && limit<=codes.shape(0)/anchors);
    View ix{words.data(),int(words.size()),codes.data(),int(codes.shape(0))};
    const auto* query=queries.data();
    vector<vector<int>> rows(queries.shape(0));
    Workers pool(threads);
    pool.ranges(rows.size(),[&](size_t first,size_t last) {
        for (size_t i=first;i<last;++i) {
            Code q;
            std::memcpy(q.data(),query+i*24,24);
            int ef=std::max(96,2*limit);
            for (;;) {
                auto scores=method=="hnsw" ? ix.graph(q,ef) : ix.pq(q,limit*anchors);
                std::unordered_set<int> seen;
                rows[i].clear();
                for (auto [d,id] : scores) {
                    if (seen.insert(id/anchors).second) rows[i].push_back(id/anchors);
                    if (int(rows[i].size())==limit) break;
                }
                if (int(rows[i].size())==limit) break;
                require(method=="hnsw" && ef<ix.n);
                ef*=2;
            }
        }
    });
    return rows;
}

using Match = std::tuple<double,int,int>;
using Hits = vector<Match>;
inline void offer(Hits& hits, Match hit, size_t k) {
    if (hits.size()==k && hits.back()<=hit) return;
    hits.insert(std::lower_bound(hits.begin(),hits.end(),hit),hit);
    if (hits.size()>k) hits.pop_back();
}

// Read each track once for the entire exhaustive batch. A sparse shortlist
// instead distributes queries and visits candidate IDs in physical order.
template<class T>
vector<Hits> scan(Array<T> data, Array<T> queries, Array<int32_t> ids, int k, int threads) {
    constexpr bool binary=std::is_same_v<T,uint8_t>;
    constexpr int width=binary ? 72 : 600, step=binary ? 3 : 24;
    aligned(data); aligned(queries); aligned(ids);
    require(data.ndim()==2 && data.shape(0)<=20000000 && data.shape(1)>=width &&
        data.shape(1)<=INT_MAX && data.shape(1)%step==0 && queries.ndim()==2 &&
        queries.shape(1)==width && ids.ndim()==2 && ids.shape(0)==queries.shape(0) &&
        k>0 && k<=data.shape(0) && (ids.shape(1)==0 || ids.shape(1)>=k));
    size_t count=queries.shape(0), stride=data.shape(1), tracks=data.shape(0), m=ids.shape(1);
    auto db=data.data(), qs=queries.data();
    auto selected=ids.data();
    auto evaluate=[&](size_t i,int t) {
        require(t>=0 && size_t(t)<tracks);
        double best=std::numeric_limits<double>::infinity();
        int start=0;
        uint64_t query[9];
        if constexpr (binary) std::memcpy(query,qs+i*width,width);
        for (size_t a=0;a<=stride-width;a+=step) {
            auto row=db+t*stride+a;
            double d;
            if constexpr (binary) {
                uint64_t bits[9];
                std::memcpy(bits,row,72);
                d=kernels::bits(bits,query,9,kernels::available);
            } else d=kernels::l2(row,qs+i*width,width,kernels::available);
            if (d<best) { best=d; start=int(a/step); }
        }
        return Match{binary ? best/576 : best,t,start};
    };
    Workers pool(threads);
    vector<Hits> out(count);
    if (m) {
        pool.ranges(count,[&](size_t a,size_t b) {
            for (size_t i=a;i<b;++i)
                for (size_t j=0;j<m;++j) offer(out[i],evaluate(i,selected[i*m+j]),k);
        });
    } else {
        vector<vector<Hits>> parts(threads,vector<Hits>(count));
        pool.ranges(threads,[&](size_t a,size_t b) {
            for (size_t s=a;s<b;++s)
                for (size_t t=tracks*s/threads;t<tracks*(s+1)/threads;++t)
                    for (size_t i=0;i<count;++i) offer(parts[s][i],evaluate(i,int(t)),k);
        });
        for (auto& part : parts)
            for (size_t i=0;i<count;++i)
                for (auto hit : part[i]) offer(out[i],hit,k);
    }
    return out;
}
} // namespace mapped
