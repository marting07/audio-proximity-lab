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
constexpr int buckets = 12 * 65536;
inline int key(const ann::Code& x,int j) {
    return (j<<16) + (int(x[2*j])<<8) + x[2*j+1];
}
inline py::array_t<int32_t> build(Array<uint8_t> codes, const std::string& method) {
    require(codes.ndim()==2 && codes.shape(1)==24 && codes.shape(0)>0 && codes.shape(0)<=20000000);
    int n = int(codes.shape(0));
    vector<ann::Code> data(n);
    static_assert(sizeof(ann::Code)==24);
    std::memcpy(data.data(), codes.data(), codes.size());
    vector<int32_t> words;
    if (method=="hnsw" || method=="binary-hnsw") {
        ann::Hnsw h;
        h.binary = method=="binary-hnsw";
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
    } else if (method=="mih") {
        words.resize(buckets+1+12*n);
        words[0]=buckets+1;
        for (auto& x:data) for (int j=0;j<12;++j) ++words[key(x,j)+1];
        for (int i=1;i<=buckets;++i) words[i]+=words[i-1];
        vector<int> cursor(words.begin(),words.begin()+buckets);
        for (int i=0;i<n;++i) for (int j=0;j<12;++j)
            words[cursor[key(data[i],j)]++]=i;
    } else if (method=="ivfpq" || method=="opq") {
        ann::IvfPq pq;
        pq.build(data.data(),n,128,method=="opq");
        if (method=="opq") for (auto& row:pq.rotation)
            words.insert(words.end(),row.begin(),row.end());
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
    bool binary;

    Score score(const Code& q, int i) const {
        require(i>=0 && i<n);
        auto p = codes+size_t(i)*24;
        return {binary ? hamming(q.data(),p) : squared(q,p),i};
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
    Scores mih(const Code& q, int limit, int anchors) const {
        int need=limit*anchors;
        require(length==buckets+1+12*n && w[0]==buckets+1 && w[buckets]==length);
        vector<uint64_t> seen((n+63)/64);
        Scores best;
        best.reserve(need);
        auto visit=[&](int id) {
            require(id>=0 && id<n);
            auto& word=seen[id/64];
            uint64_t mask=uint64_t(1)<<(id%64);
            if (word&mask) return;
            word |= mask;
            auto s=score(q,id);
            if (int(best.size())<need) {
                best.push_back(s);
                std::push_heap(best.begin(),best.end());
            } else if (s<best.front()) {
                std::pop_heap(best.begin(),best.end());
                best.back()=s;
                std::push_heap(best.begin(),best.end());
            }
        };
        // Probe each exact substring and all one-bit neighbors.
        for (int j=0;j<12;++j) for (int bit=0;bit<=16;++bit) {
            int b=key(q,j) ^ (bit==16 ? 0 : (1<<bit));
            int a=w[b], end=w[b+1];
            require(a>=buckets+1 && a<=end && end<=length);
            for (int i=a;i<end;++i) visit(w[i]);
        }
        if (int(best.size())<need) {
            std::unordered_set<int> tracks;
            for (auto [d,id]:best) tracks.insert(id/anchors);
            if (int(tracks.size())<limit) for (int i=0;i<n;++i) visit(i);
        }
        std::sort_heap(best.begin(),best.end());
        return best;
    }
    Scores pq(const Code& q, int need, const Rotation* rotation) const {
        require(length>=2 && w[0]==std::min(n,128) && w[1]==std::min(n,16));
        int k=w[0], b=w[1], books=2+24*k, off=books+24*b;
        int prefix=rotation ? 576 : 0;
        require(length==off+k+1+2*n && w[off]==prefix+off+k+1 && w[off+k]==prefix+length);
        for (int i=2;i<off;++i) {
            int bound=rotation && i>=books ? 1300 : 255;
            require(w[i]>=(i<books ? 0 : -bound) && w[i]<=bound);
        }
        // At most anchors * limit rows are needed for limit distinct tracks.
        Scores probes, out;
        out.reserve(need);
        for (int i=0;i<k;++i) probes.emplace_back(squared(q,w+2+24*i),i);
        std::sort(probes.begin(),probes.end());
        int visited=0;
        for (auto [dist,c] : probes) {
            int lut[6][16];
            auto diff=difference(IvfPq::widen(q),center(c));
            if (rotation) diff=project(diff,*rotation);
            for (int j=0;j<6;++j) {
                V<4> r=part(diff,j);
                for (int z=0;z<b;++z) lut[j][z]=squared(r,w+books+4*(j*b+z));
            }
            require(w[off+c]>=prefix && w[off+c+1]>=prefix);
            int a=w[off+c]-prefix, end=w[off+c+1]-prefix;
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
        (method=="hnsw" || method=="binary-hnsw" || method=="ivfpq" || method=="opq" || method=="mih") && anchors>=1 && anchors<=64 &&
        codes.shape(0)%anchors==0 && limit>=1 && limit<=codes.shape(0)/anchors);
    View ix{words.data(),int(words.size()),codes.data(),int(codes.shape(0)),method=="binary-hnsw" || method=="mih"};
    Rotation rotation{};
    if (method=="opq") {
        require(ix.length>=576);
        for (auto& row:rotation) for (auto& value:row) {
            value=*ix.w++;
            require(value>=-32780 && value<=32780);
        }
        ix.length-=576;
    }
    const auto* query=queries.data();
    vector<vector<int>> rows(queries.shape(0));
    Workers pool(threads);
    pool.ranges(rows.size(),[&](size_t first,size_t last) {
        for (size_t i=first;i<last;++i) {
            Code q;
            std::memcpy(q.data(),query+i*24,24);
            int ef=std::max(96,2*limit);
            for (;;) {
                bool graph=method=="hnsw" || method=="binary-hnsw";
                auto scores=graph ? ix.graph(q,ef) : method=="mih" ? ix.mih(q,limit,anchors)
                    : ix.pq(q,limit*anchors,method=="opq" ? &rotation : nullptr);
                std::unordered_set<int> seen;
                rows[i].clear();
                for (auto [d,id] : scores) {
                    if (seen.insert(id/anchors).second) rows[i].push_back(id/anchors);
                    if (int(rows[i].size())==limit) break;
                }
                if (int(rows[i].size())==limit) break;
                require(graph && ef<ix.n);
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

// Each fragment votes for offsets whose local error is close to its minimum.
// Ties prefer smaller total local error, then the earlier offset.
template<class T>
vector<int> offsets(const T* track, const T* q, int windows) {
    constexpr bool binary=std::is_same_v<T,uint8_t>;
    constexpr int step=binary ? 3 : 24;
    vector<int> errors(windows);
    vector<std::tuple<int,int,int>> ranks(windows);
    for (int i=0;i<windows;++i) std::get<2>(ranks[i])=i;
    for (int j=0;j<(binary ? 6 : 5);++j) {
        int pos=binary ? 12*j : (5*j+2)*24;
        int low=INT_MAX;
        int64_t sum=0;
        for (int i=0;i<windows;++i) {
            const auto* row=track+size_t(i)*step+pos;
            int e=0;
            if constexpr (binary) {
                for (int d=0;d<12;++d) e+=__builtin_popcount(row[d]^q[pos+d]);
            } else {
                double d=kernels::l2(row,q+pos,24,kernels::available);
                e=int(std::min(1000000.,std::round(d*4096)));
            }
            errors[i]=e;
            sum+=e;
            low=std::min(low,e);
            std::get<1>(ranks[i])+=e;
        }
        for (int i=0;i<windows;++i)
            if (int64_t(errors[i]-low)*5*windows<=2*(sum-int64_t(low)*windows))
                --std::get<0>(ranks[i]);
    }
    int keep=std::min(windows,8);
    std::partial_sort(ranks.begin(),ranks.begin()+keep,ranks.end());
    vector<int> chosen;
    for (int i=0;i<keep;++i) chosen.push_back(std::get<2>(ranks[i]));
    std::sort(chosen.begin(),chosen.end());
    return chosen;
}

// Read each track once for the entire exhaustive batch. A sparse shortlist
// instead distributes queries and visits candidate IDs in physical order.
template<class T,bool Temporal=false>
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
    require(!Temporal || m>0);
    auto evaluate=[&](size_t i,int t,bool vote=false) {
        require(t>=0 && size_t(t)<tracks);
        double best=std::numeric_limits<double>::infinity();
        int start=0;
        uint64_t query[9];
        if constexpr (binary) std::memcpy(query,qs+i*width,width);
        auto check=[&](size_t a) {
            auto row=db+t*stride+a;
            double d;
            if constexpr (binary) {
                uint64_t bits[9];
                std::memcpy(bits,row,72);
                d=kernels::bits(bits,query,9,kernels::available);
            } else d=kernels::l2(row,qs+i*width,width,kernels::available);
            if (d<best) { best=d; start=int(a/step); }
        };
        if (vote) {
            auto selected=offsets(db+t*stride,qs+i*width,int((stride-width)/step)+1);
            for (int start:selected) check(size_t(start)*step);
        } else {
            for (size_t a=0;a<=stride-width;a+=step) check(a);
        }
        return Match{binary ? best/576 : best,t,start};
    };
    Workers pool(threads);
    vector<Hits> out(count);
    if (m) {
        pool.ranges(count,[&](size_t a,size_t b) {
            for (size_t i=a;i<b;++i) {
                for (size_t j=0;j<m;++j) offer(out[i],evaluate(i,selected[i*m+j],Temporal),k);
                if constexpr (Temporal) {
                    // Re-establish the true best start on the surviving tracks.
                    Hits finalists=std::move(out[i]);
                    out[i].clear();
                    for (auto hit:finalists) offer(out[i],evaluate(i,std::get<1>(hit)),k);
                }
            }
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
