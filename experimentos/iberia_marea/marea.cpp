// Iberia Marea, FranciscoAndreo, Apache-2.0.
// Build a prefix-only concordance AND the sufficient statistics of a chronological
// replay. Sorting groups lookups but does not permute the training stream. Features
// for row r are computed before inserting ANY transition from that row.
// In repeat mode all input rows have already been visited once. Exclude the
// query's entire block before taking the most recent K occurrences.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
namespace fs = std::filesystem;
constexpr int V = 16384, T = 1000, K = 128, H = 6;
constexpr u32 POS = (1u << 29) - 1;
constexpr int shifts[H] = {64, 50, 36, 27, 20, 14};
constexpr int orders[H] = {3, 4, 5, 6, 8, 12};
using Clock = std::chrono::steady_clock;

struct Features {
    u8 n[H], support[H], hits[H], best_lo, best_hi;
};
static_assert(sizeof(Features) == 20, "Unexpected padding");

template<class U>
void write_vec(std::ofstream& f, const std::vector<U>& v) {
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(U)));
    if (!f) throw std::runtime_error("Write error");
}

// Within a group the last 3 tokens are identical. Upper bits keep two more
// exact tokens, then three short non-zero tags. A zero always means unavailable.
// The low 14 bits contain the continuation, never used to choose a context.
inline u64 pack(const u16* x, int j) {
    u64 p = x[j + 1];
    if (j < 3 || x[j - 3] <= 1) return p;
    p |= u64(x[j - 3]) << 50;
    if (j < 4 || x[j - 4] <= 1) return p;
    p |= u64(x[j - 4]) << 36;
    if (j < 5 || x[j - 5] <= 1) return p;
    p |= u64(1 + x[j - 5] % 511) << 27;
    if (j < 7 || x[j - 6] <= 1 || x[j - 7] <= 1) return p;
    p |= u64(1 + (u32(x[j - 6]) * 257 + x[j - 7]) % 127) << 20;
    if (j < 11 || x[j - 8] <= 1 || x[j - 9] <= 1 || x[j - 10] <= 1 || x[j - 11] <= 1) return p;
    u64 tag = ((u64(x[j - 8]) * 263 + x[j - 9]) * 263 + x[j - 10]) * 263 + x[j - 11];
    return p | ((1 + tag % 63) << 14);
}

// The newest matching observation is a proposal, not necessarily the mode.
// Count its support and the true token's numerator separately. Only the latter
// is a label, used in the likelihood and NEVER as an input to the current gate.
inline Features query(const u64* records, u32 count, u64 q) {
    Features f{};
    int newest[H] = {};
    int best = 0;
    const int y = int(q & (V - 1));
    int max_h = 1;
    while (max_h < H && ((q >> shifts[max_h]) & ((u64(1) << (shifts[max_h-1] - shifts[max_h])) - 1))) ++max_h;
    const u32 keep = std::min<u32>(K, count);
    for (u32 b = 0; b < keep; ++b) {
        const u64 r = records[(count - 1 - b) & (K - 1)];
        const int cand = int(r & (V - 1));
        u64 diff = q ^ r;
        for (int h = 0; h < max_h; ++h) {
            if (h && (diff >> shifts[h]) != 0) break;
            if (f.n[h] == 0) {
                newest[h] = cand;
                best = cand;
            }
            ++f.n[h];
            f.support[h] += u8(cand == newest[h]);
            f.hits[h] += u8(cand == y);
        }
    }
    f.best_lo = u8(best & 255);
    f.best_hi = u8(best >> 8);
    return f;
}

int main(int argc, char** argv) try {
    if (argc != 5 && argc != 7)
        throw std::runtime_error("marea TOKENS.u16 ROWS OUT features|index|both|repeat [REPEATED BLOCK]");
    const auto t0 = Clock::now();
    auto log = [t0](const std::string& tag) {
        std::cerr << std::chrono::duration<double>(Clock::now()-t0).count() << " s  " << tag << std::endl;
    };
    const int rows = std::stoi(argv[2]);
    const fs::path out(argv[3]);
    const std::string mode(argv[4]);
    const bool features = mode == "features" || mode == "both";
    const bool index = mode == "index" || mode == "both";
    const bool repeat = mode == "repeat";
    if ((!features && !index && !repeat) || rows < 1 || rows > 500000 || (argc == 7) != repeat)
        throw std::runtime_error("Bad mode or prefix");
    const int requested = repeat ? std::stoi(argv[5]) : rows;
    const int block = repeat ? std::stoi(argv[6]) : 1;
    if (requested < 1 || requested > rows || block < 1 || block > rows)
        throw std::runtime_error("Invalid replay geometry");
    const u16 one = 1;
    if (*reinterpret_cast<const u8*>(&one) != 1) throw std::runtime_error("Little-endian required");
    fs::create_directories(out);
    const auto meta = out / (mode + ".json");
    if (fs::exists(meta) || (repeat && fs::exists(out/"repeat.bin")) || (features && fs::exists(out/"train.bin")) ||
        (index && fs::exists(out/"keys.i64"))) throw std::runtime_error("Use an empty output directory");
    std::vector<u16> tokens(size_t(rows) * (T+1));
    std::ifstream in(argv[1], std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(tokens.data()), std::streamsize(tokens.size()*2)))
        throw std::runtime_error("Cannot read requested prefix of tokenizer cache");
    if (*std::max_element(tokens.begin(), tokens.end()) >= V) throw std::runtime_error("Token out of range");
    // Stable order within (last, previous, second previous) follows from adding
    // the original flat position to the low 29 bits before sorting each bucket.
    std::vector<u32> first(V+1);
    auto visit = [&](auto fn) {
        for (int i = 0; i < rows; ++i) {
            const u16* x = tokens.data() + size_t(i)*(T+1);
            for (int j = 2; j < T; ++j) {
                if (x[j] > 1 && x[j-1] > 1 && x[j-2] > 1) fn(x, i, j);
            }
        }
    };
    visit([&](const u16* x, int, int j) { ++first[x[j]+1]; });
    for (int a=1; a<=V; ++a) first[a] += first[a-1];
    auto write_pos = first;
    std::vector<u64> order(first[V]);
    visit([&](const u16* x, int i, int j) {
        order[write_pos[x[j]]++] = (u64(x[j-1]) << 43) | (u64(x[j-2]) << 29) | u32(i*T+j);
    });
    log("grouped " + std::to_string(order.size()) + " observations");
    std::vector<Features> train((features || repeat) ? size_t(requested)*T : 0);
    // Keep at most one block of the exported dictionary per worker in memory.
    std::ofstream keys, ends, values;
    if (index) {
        keys.open(out/"keys.i64", std::ios::binary);
        ends.open(out/"ends.i32", std::ios::binary);
        values.open(out/"values.i64", std::ios::binary);
    }
    u32 groups=0, stored=0;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int a=0; a<V; ++a) {
        std::sort(order.begin()+first[a], order.begin()+first[a+1]);
    }
    log("sorted trigrams");
    for (int base=0; base<V; base+=256) {
        std::array<std::vector<u64>,256> kk, vv;
        std::array<std::vector<u32>,256> ee;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int b=0; b<256; ++b) {
            const int a = base + b;
            u32 lo=first[a], stop=first[a+1];
            while (lo < stop) {
                u32 hi=lo+1;
                const u64 tail = order[lo]>>29;
                while (hi < stop && (order[hi]>>29)==tail) ++hi;
                u64 ring[K];
                u32 used=0;
                if (repeat) {
                    u32 i=lo;
                    auto row_at = [&](u32 z) -> u32 { return u32(order[z]&POS)/T; };
                    auto record_at = [&](u32 z) -> u64 {
                        const u32 pos=u32(order[z]&POS);
                        return pack(tokens.data()+size_t(pos/T)*(T+1), int(pos%T));
                    };
                    bool latest=false;
                    while (i<hi && row_at(i)<u32(requested)) {
                        const u32 group=row_at(i)/u32(block);
                        u32 end=i+1;
                        while (end<hi && row_at(end)/u32(block)==group) ++end;
                        // The occurrences of this block are contiguous in a
                        // trigram group. Read from both sides of that gap.
                        if (hi-end>=K) {
                            if (!latest) {
                                for (u32 z=hi-K; z<hi; ++z) ring[used++]=record_at(z);
                                latest=true;
                            }
                        } else {
                            used=0;
                            const u32 prev=std::min<u32>(i-lo,K-(hi-end));
                            for (u32 z=i-prev; z<i; ++z) ring[used++]=record_at(z);
                            for (u32 z=end; z<hi; ++z) ring[used++]=record_at(z);
                        }
                        if (used) {
                            for (u32 z=i; z<end && row_at(z)<u32(requested); ++z) {
                                train[order[z]&POS]=query(ring,used,record_at(z));
                            }
                        }
                        i=end;
                    }
                    lo=hi;
                    continue;
                }
                // With no training cache, only the retained suffix needs packing.
                u32 i = features || hi-lo<=K ? lo : hi-K;
                while (i<hi) {
                    const u32 row = (order[i]&POS)/T;
                    const u16* x = tokens.data()+size_t(row)*(T+1);
                    u32 end=i+1;
                    while (end<hi && ((order[end]&POS)/T)==row) ++end;
                    if (features && used) {
                        for (u32 z=i; z<end; ++z) {
                            const u32 pos=u32(order[z]&POS);
                            train[pos] = query(ring,used,pack(x,pos%T));
                        }
                    }
                    for (u32 z=i; z<end; ++z) {
                        ring[used&(K-1)] = pack(x,int((order[z]&POS)%T));
                        ++used;
                    }
                    i=end;
                }
                if (index) {
                    kk[b].push_back((u64(a)<<28)|tail);
                    for (u32 z=used-std::min<u32>(K,used); z<used; ++z) vv[b].push_back(ring[z&(K-1)]);
                    ee[b].push_back(u32(vv[b].size()));
                }
                lo=hi;
            }
        }
        if (index) for (int b=0; b<256; ++b) {
            for (auto& end:ee[b]) end+=stored;
            write_vec(keys,kk[b]); write_vec(ends,ee[b]); write_vec(values,vv[b]);
            groups+=u32(kk[b].size()); stored+=u32(vv[b].size());
        }
        if ((base%2048)==0) log("read " + std::to_string(first[base+256]) + " items");
    }
    if (index) {
        keys.close(); ends.close(); values.close();
        if (!keys || !ends || !values) throw std::runtime_error("Could not close index");
    }
    if (features || repeat) {
        std::ofstream f(out/(repeat ? "repeat.bin" : "train.bin"), std::ios::binary);
        write_vec(f,train); f.close();
        if (!f) throw std::runtime_error("Could not close training data");
    }
    std::ofstream m(meta);
    m << "{\"version\":1,\"rows\":" << rows << ",\"groups\":" << groups << ",\"stored\":" << stored
      << ",\"cap\":" << K << ",\"orders\":[3,4,5,6,8,12],\"features\":" << (features?"true":"false");
    if (repeat) m << ",\"repeated\":" << requested << ",\"block\":" << block;
    m << "}\n";
    m.close();
    if (!m) throw std::runtime_error("Could not write metadata");
    log("complete");
    return 0;
} catch(const std::exception& e) {
    std::cerr << "marea: " << e.what() << '\n'; return 1;
}
