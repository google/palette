// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// amora-harness: Amora (github.com/meander-wqh/Amora) fit / plaintext search / TCP server / TCP client.
//
//   -mode fit    -input X.npy -index out.hnsw_q8 [-clusters C] [-m M] [-ef-construction E] [-normalize 0|1] [-threads T]
//   -mode search -index idx.hnsw_q8 -query Q.npy -out ranks.npy [-k K] [-ef EF] [-threads T] [-normalize 0|1]
//                [-bv Bv] [-bn Bn] [-iterations T | -t T]
//   -mode server -listen host:port -out server.jsonl -index idx.hnsw_q8 -warmups W -repeats R [-threads T] [-online-cpu c]
//                [-hint-cache DIR|none]
//   -mode client -connect host:port -out client.jsonl -index idx.hnsw_q8 -query Q.npy -warmups W -repeats R
//                [-k K] [-ef EF] [-online-cpu c] [-bv Bv] [-bn Bn] [-iterations T]
//
// Schedule: Bv clusters (VecPIR) and Bn subgroups (NbrPIR) per round over T iterations, i.e. 1 + 2T online rounds
// (upstream defaults Bv = Bn = 2, T = 5). The server is schedule-agnostic; it caches the DB*A hints (which depend only
// on the index and the public A seeds) under -hint-cache, keyed by the canonical index path, size and mtime.
//
// fit follows examples/build_index_quantized.cpp (hnswlib L2 graph over normalized vectors, MT-METIS graph partition,
// cluster renumbering, subgroups). client runs the upstream PrivateHNSWClientV2::searchWithStats verbatim against a
// RemoteServer whose four answer methods forward each PIR round over TCP; server answers them with the upstream
// PrivateHNSWServerV2. search replays the same routing in plaintext: cluster inner products and neighbor lists are
// read straight from the index, i.e. the values the client decrypts minus LWE noise, so ranks track the client's top100.
#include "private_hnsw_v2.h"
#include "graph_partitioner.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace hnsw;

namespace {

constexpr int kTopK = 100;
// Public seeds for the LWE matrices A (SimplePIR derives A from a public seed); both endpoints regenerate them.
constexpr uint64_t kEmbSeed = 0xA302A001ULL;
constexpr uint64_t kNbrSeed = 0xA302A002ULL;
constexpr uint64_t kHelloMagic = 0x31414d4f524148ULL;  // "HAROMA1"
enum Kind : uint8_t { kBye = 0, kEmbSingle = 1, kEmbBatch = 2, kNbrSingle = 3, kNbrBatch = 4, kQueryEnd = 0xFE };

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "amora-harness: %s\n", msg.c_str());
    std::exit(2);
}

// ---------------------------------------------------------------- flags

struct Flags {
    std::map<std::string, std::string> kv;
    Flags(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string k = argv[i];
            if (k.size() < 2 || k[0] != '-' || i + 1 >= argc) die("expected '-flag value' pairs, got " + k);
            kv[k.substr(1)] = argv[++i];
        }
    }
    bool has(const std::string& k) const { return kv.count(k) > 0; }
    std::string str(const std::string& k) const {
        auto it = kv.find(k);
        if (it == kv.end()) die("missing required flag -" + k);
        return it->second;
    }
    long num(const std::string& k, long def) const { return has(k) ? std::stol(str(k)) : def; }
    void allow(std::initializer_list<const char*> names) const {
        std::set<std::string> ok(names.begin(), names.end());
        for (const auto& [k, v] : kv)
            if (!ok.count(k)) die("unknown flag -" + k + " for this mode");
    }
};

// ---------------------------------------------------------------- npy

struct Npy {
    size_t rows = 0, cols = 0;
    std::vector<float> data;
};

Npy readNpyF32(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    unsigned char pre[10];
    if (std::fread(pre, 1, 10, f) != 10 || std::memcmp(pre, "\x93NUMPY", 6) != 0) die(path + ": not a .npy file");
    size_t hlen;
    if (pre[6] == 1) {
        hlen = pre[8] | (pre[9] << 8);
    } else {
        unsigned char ext[2];
        if (std::fread(ext, 1, 2, f) != 2) die(path + ": truncated header");
        hlen = pre[8] | (pre[9] << 8) | (ext[0] << 16) | ((size_t)ext[1] << 24);
    }
    std::string h(hlen, '\0');
    if (std::fread(h.data(), 1, hlen, f) != hlen) die(path + ": truncated header");
    if (h.find("'descr': '<f4'") == std::string::npos) die(path + ": dtype must be little-endian float32");
    if (h.find("'fortran_order': False") == std::string::npos) die(path + ": fortran_order arrays unsupported");
    size_t s = h.find("'shape': (");
    if (s == std::string::npos) die(path + ": missing shape");
    Npy out;
    if (std::sscanf(h.c_str() + s + 10, "%zu, %zu)", &out.rows, &out.cols) != 2) die(path + ": shape must be 2-D");
    out.data.resize(out.rows * out.cols);
    size_t total = out.data.size(), done = 0;
    while (done < total) {
        size_t got = std::fread(out.data.data() + done, sizeof(float), std::min<size_t>(total - done, 1 << 26), f);
        if (got == 0) die(path + ": truncated payload");
        done += got;
    }
    std::fclose(f);
    return out;
}

void writeNpyI32(const std::string& path, const std::vector<int32_t>& v, size_t rows, size_t cols) {
    std::string h = "{'descr': '<i4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                    std::to_string(cols) + "), }";
    while ((10 + h.size() + 1) % 64) h += ' ';
    h += '\n';
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write " + path);
    unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)(h.size() & 0xff),
                             (unsigned char)(h.size() >> 8)};
    std::fwrite(pre, 1, 10, f);
    std::fwrite(h.data(), 1, h.size(), f);
    std::fwrite(v.data(), sizeof(int32_t), v.size(), f);
    if (std::fclose(f) != 0) die("failed writing " + path);
}

// ---------------------------------------------------------------- JSON lines

class Json {
public:
    Json& kv(const char* k, double v) { char b[64]; std::snprintf(b, sizeof b, "%.9g", v); return raw(k, b); }
    Json& kv(const char* k, long long v) { return raw(k, std::to_string(v)); }
    Json& kv(const char* k, int v) { return raw(k, std::to_string(v)); }
    Json& kv(const char* k, uint64_t v) { return raw(k, std::to_string(v)); }
    Json& kv(const char* k, bool v) { return raw(k, v ? "true" : "false"); }
    Json& kv(const char* k, const std::string& v) { return raw(k, "\"" + v + "\""); }
    Json& kv(const char* k, const char* v) { return kv(k, std::string(v)); }
    template <typename T>
    Json& list(const char* k, const std::vector<T>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
        return raw(k, s + "]");
    }
    void write(FILE* f) const { std::fprintf(f, "{%s}\n", body_.c_str()); std::fflush(f); }

private:
    Json& raw(const char* k, const std::string& v) {
        body_ += (body_.empty() ? "\"" : ",\"") + std::string(k) + "\":" + v;
        return *this;
    }
    std::string body_;
};

FILE* openOut(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) die("cannot write " + path);
    return f;
}

// ---------------------------------------------------------------- shared PIR state

void setThreads(long t) {
#ifdef _OPENMP
    if (t > 0) omp_set_num_threads((int)t);
#endif
}

void pinCurrentThread(long cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET((int)cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) die("cannot pin to cpu " + std::to_string(cpu));
}

template <typename ElemType>
std::shared_ptr<simplepir::MatrixT<ElemType>> seededMatrix(uint64_t rows, uint64_t cols, uint64_t logq, uint64_t seed) {
    auto m = std::make_shared<simplepir::MatrixT<ElemType>>(rows, cols);
    std::mt19937_64 rng(seed);
    uint64_t mask = logq >= 64 ? ~0ULL : ((1ULL << logq) - 1);
    for (auto& v : m->data) v = static_cast<ElemType>(rng() & mask);
    return m;
}

std::shared_ptr<EmbMatrix> embMatrixA(const simplepir::EmbeddingPIRParams& p) {
    return seededMatrix<EmbElem>(p.config.queryDim(), p.pirParams.N, p.pirParams.Logq, kEmbSeed);
}
std::shared_ptr<NbrMatrix> nbrMatrixA(const simplepir::NeighborPIRParams& p) {
    return seededMatrix<NbrElem>(p.pirParams.M, p.pirParams.N, p.pirParams.Logq, kNbrSeed);
}

void loadIndex(HNSWQuantizedIndex& index, const std::string& path) {
    index.load(path);
    if (!index.hasClusteringData() || !index.hasSubgrouping) die(path + ": index lacks clustering/subgroup data");
}

std::vector<std::vector<uint8_t>> quantizeQueries(const HNSWQuantizedIndex& index, const Npy& q) {
    if ((int)q.cols != index.d) die("query dim " + std::to_string(q.cols) + " != index dim " + std::to_string(index.d));
    std::vector<std::vector<uint8_t>> out(q.rows, std::vector<uint8_t>(q.cols));
    for (size_t i = 0; i < q.rows; ++i) index.quantizer.quantize(q.data.data() + i * q.cols, out[i].data(), 1);
    return out;
}

void checkNormalize(const Flags& fl, const HNSWQuantizedIndex& index) {
    if (fl.has("normalize") && (fl.num("normalize", 1) != 0) != index.quantizer.config.normalize)
        die("-normalize disagrees with the index (built with normalize=" +
            std::to_string(index.quantizer.config.normalize) + ")");
}

// -bv / -bn / -iterations override the clusters per round, subgroups per round and iteration count.
PrivateHNSWConfigV2 scheduleConfig(const Flags& fl, PrivateHNSWConfigV2 cfg) {
    long bv = fl.num("bv", 0), bn = fl.num("bn", 0), t = fl.num("iterations", fl.num("t", 0));
    if (bv < 0 || bn < 0 || t < 0) die("-bv, -bn and -iterations must be positive");
    if (bv > 0) cfg.maxClustersPerRound = (int)bv;
    if (bn > 0) cfg.maxCandidatesPerRound = (int)bn;
    if (t > 0) cfg.fixedSearchIterations = (int)t;
    return cfg;
}

// ---------------------------------------------------------------- fit

void runFit(const Flags& fl) {
    fl.allow({"mode", "input", "index", "clusters", "m", "ef-construction", "normalize", "threads"});
    int M = (int)fl.num("m", 16), efC = (int)fl.num("ef-construction", 200), threads = (int)fl.num("threads", 0);
    bool normalize = fl.num("normalize", 1) != 0;
    setThreads(threads);
    Npy x = readNpyF32(fl.str("input"));
    int n = (int)x.rows, d = (int)x.cols;
    if (n < 2 || d < 1) die("fit needs at least 2 vectors");
    int C = (int)fl.num("clusters", 0);
    if (C <= 0) C = std::max(1, (int)std::sqrt((double)n / d));
    C = std::min(C, n);

    // examples/build_index_quantized.cpp: unsigned iff the (sampled) data has no negative entries.
    bool hasNegative = false;
    int step = std::max(1, n / std::min(n, 10000));
    for (int i = 0; i < n && !hasNegative; i += step)
        for (int j = 0; j < d; ++j)
            if (x.data[(size_t)i * d + j] < 0) { hasNegative = true; break; }
    QuantizerConfig cfg;
    cfg.bits = 8;
    cfg.isUnsigned = !hasNegative;
    cfg.normalize = normalize;

    // Upstream feeds hnswlib unit vectors (prepare_msmarco.py normalizes) and builds an L2 graph; without
    // normalization the graph uses the inner product the quantized search scores with.
    if (normalize) {
#pragma omp parallel for schedule(static)
        for (long long i = 0; i < (long long)n; ++i) ScalarQuantizer::normalizeVector(x.data.data() + (size_t)i * d, d);
    }
    HNSWQuantizedIndex index(d, M, efC, cfg, normalize ? DistanceType::L2 : DistanceType::InnerProduct);
    auto t0 = Clock::now();
    index.buildWithHnswlibMove(std::move(x.data), n, threads);
    std::printf("[fit] hnswlib graph + quantization: %.2fs\n", since(t0));

    std::vector<int> assign(n, 0);
    if (C > 1) {
        try {
            index.buildGraphPartitionClustering(C, 0.05);
            assign = index.clusterAssignment;
        } catch (const std::exception& e) {  // MT-METIS rejects some tiny graphs; use the built-in partitioner.
            std::printf("[fit] MT-METIS failed (%s); falling back to MultilevelPartitioner\n", e.what());
            std::vector<std::vector<int>> nbrs(n);
            for (int i = 0; i < n; ++i)
                if (!index.neighbors[i].empty()) nbrs[i].assign(index.neighbors[i][0].begin(), index.neighbors[i][0].end());
            PartitionConfig pc;
            pc.numParts = C;
            pc.imbalance = 0.05;
            assign = HNSWGraphPartitioner(pc).partition(n, nbrs).partition;
        }
    }
    // Drop empty parts (tiny graphs) so every cluster has a centroid and at least one row.
    std::vector<int> remap(C, -1);
    for (int a : assign) {
        if (a < 0 || a >= C) die("partitioner returned an out-of-range cluster");
        remap[a] = 0;
    }
    int used = 0;
    for (int& r : remap) if (r == 0) r = used++;
    for (int& a : assign) a = remap[a];
    index.clusterAssignment = std::move(assign);
    index.numClusters = used;
    index.hasClustering = true;

    index.renumberNodesByCluster();
    std::vector<int> sizes(used, 0);
    for (int a : index.clusterAssignment) sizes[a]++;
    int maxCluster = *std::max_element(sizes.begin(), sizes.end());
    int totalBits = (int)std::ceil(std::log2(used + 1)) + (int)std::ceil(std::log2(maxCluster + 1));
    int numParts = (totalBits + 6) / 7;
    int target = std::max(120, (int)std::sqrt((double)n / (index.M0 * numParts)));
    index.buildSubgroups(target);
    index.buildNeighborInfo();
    index.save(fl.str("index"));
    std::printf("[fit] n=%d d=%d clusters=%d max_cluster=%d subgroup_size=%d unsigned=%d total=%.2fs\n", n, d, used,
                maxCluster, target, (int)cfg.isUnsigned, since(t0));
}

// ---------------------------------------------------------------- plaintext search

// Mirrors PrivateHNSWClientV2::searchWithStats (patched fixed-shape schedule) without LWE: every cluster/subgroup
// fetch yields exactly the values the client recovers from a PIR answer.
class PlainSearcher {
public:
    PlainSearcher(const HNSWQuantizedIndex& index, const PrivateHNSWServerV2& srv, const PrivateHNSWConfigV2& cfg)
        : index_(index), md_(srv.getMetadata()), cfg_(cfg), delta_(srv.getEmbeddingPIRParams().delta()) {}

    std::vector<std::pair<int, int64_t>> search(const uint8_t* query, int k, int ef) {
        const int N = md_.numNodes, C = md_.numClusters, d = md_.embeddingDim;
        dist_.assign(N, INT64_MAX);
        decoded_.assign(N, false);
        visited_.assign(N, false);
        inResults_.assign(N, false);
        cachedClusters_.assign(C, false);
        cachedSG_.clear();
        nbrIds_.clear();
        rng_.seed(0x5EED);
        bool signedQ = !cfg_.isUnsigned;

        auto computeCentroidDist = [&](int cid) -> int64_t {
            int64_t ip = 0;
            const auto& c = md_.clusterCentroids[cid];
            if (signedQ) {
                for (int i = 0; i < d; ++i) ip += (int64_t)static_cast<int8_t>(query[i]) * (int64_t)static_cast<int8_t>(c[i]);
            } else {
                for (int i = 0; i < d; ++i) ip += (int64_t)query[i] * (int64_t)c[i];
            }
            return -ip;
        };
        std::vector<std::pair<int64_t, int>> centroidDists;
        for (int c = 0; c < C; ++c) centroidDists.push_back({computeCentroidDist(c), c});
        int K = std::min(std::max(1, cfg_.centroidEntryK), C);
        std::partial_sort(centroidDists.begin(), centroidDists.begin() + K, centroidDists.end());
        std::vector<int> entryClusters;
        for (int i = 0; i < K; ++i) entryClusters.push_back(centroidDists[i].second);
        int entryCluster = entryClusters[0];

        using Candidate = std::pair<int64_t, int>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> candidates;
        std::priority_queue<Candidate> results;
        auto pushResult = [&](int64_t dd, int id) {
            if (!inResults_[id]) results.push({dd, id});
            inResults_[id] = true;
        };
        const int topCand = cfg_.topCand;
        const int maxClusterRes = std::max(cfg_.maxResultsPerCluster, k);
        int avgClusterSize = N / std::max(1, C);
        double pruneFactor = cfg_.isUnsigned ? (avgClusterSize > 20000 ? 0.78 : avgClusterSize > 5000 ? 0.82 : 0.85)
                                             : (avgClusterSize > 20000 ? 0.65 : avgClusterSize > 5000 ? 0.50 : 0.80);
        auto clusterOf = [&](int newId) {
            auto it = std::upper_bound(md_.clusterOffset.begin(), md_.clusterOffset.end(), newId);
            return (int)(it - md_.clusterOffset.begin()) - 1;
        };
        auto sgColOf = [&](int newId) {
            int c = clusterOf(newId);
            return c * cfg_.maxSGPerCluster + (newId - md_.clusterOffset[c]) / cfg_.targetSubgroupSize;
        };

        for (int c : entryClusters) fetchCluster(c, query);
        for (int ec : entryClusters) {
            std::vector<Candidate> best;
            for (int id = md_.clusterOffset[ec]; id < md_.clusterOffset[ec + 1]; ++id)
                if (dist_[id] != INT64_MAX) best.push_back({dist_[id], id});
            if ((int)best.size() > maxClusterRes) {
                std::partial_sort(best.begin(), best.begin() + maxClusterRes, best.end());
                best.resize(maxClusterRes);
            }
            int count = 0;
            for (auto& [dd, id] : best) {
                if (count < std::max(topCand, 1)) {
                    visited_[id] = true;
                    candidates.push({dd, id});
                }
                pushResult(dd, id);
                if ((int)results.size() > ef) results.pop();
                count++;
            }
        }

        int64_t globalBestCentDist = computeCentroidDist(entryCluster);
        std::set<std::pair<int64_t, int>> pending;
        const int dummyCluster = entryClusters[0];
        const int totalSubgroups = cfg_.numClusters * cfg_.maxSGPerCluster;
        auto pickUncachedSubgroup = [&]() -> int {
            int start = static_cast<int>(rng_() % static_cast<uint32_t>(totalSubgroups));
            for (int i = 0; i < totalSubgroups; i++) {
                int col = (start + i) % totalSubgroups;
                if (!cachedSG_.count(col)) return col;
            }
            return 0;
        };

        for (int iter = 0; iter < cfg_.fixedSearchIterations; iter++) {
            std::vector<Candidate> batch;
            std::set<int> needed;
            while (!candidates.empty()) {
                auto [dd, node] = candidates.top();
                if ((int)results.size() >= ef && dd > results.top().first) break;
                int sg = sgColOf(node);
                bool cached = cachedSG_.count(sg) || needed.count(sg);
                if (!cached && (int)needed.size() >= cfg_.maxCandidatesPerRound) break;
                candidates.pop();
                batch.push_back({dd, node});
                if (!cached) needed.insert(sg);
            }
            std::vector<int> neededSG(needed.begin(), needed.end());
            while ((int)neededSG.size() < cfg_.maxCandidatesPerRound) neededSG.push_back(pickUncachedSubgroup());
            neededSG.resize(cfg_.maxCandidatesPerRound);
            for (int col : neededSG) cachedSG_.insert(col);

            std::unordered_map<int, std::vector<int>> uncachedNbrs;
            for (auto& [dd, cur] : batch) {
                if (cachedSG_.count(sgColOf(cur))) decodeNeighbors(cur);
                auto it = nbrIds_.find(cur);
                if (it == nbrIds_.end()) continue;
                for (int nb : it->second) {
                    if (visited_[nb]) continue;
                    int nc = clusterOf(nb);
                    if (cachedClusters_[nc]) {
                        visited_[nb] = true;
                        int64_t d2 = dist_[nb];
                        if (d2 != INT64_MAX && ((int)results.size() < ef || d2 < results.top().first)) {
                            candidates.push({d2, nb});
                            pushResult(d2, nb);
                            if ((int)results.size() > ef) results.pop();
                        }
                    } else {
                        uncachedNbrs[nc].push_back(nb);
                    }
                }
            }
            for (auto& [cid, ids] : uncachedNbrs) {
                if (cachedClusters_[cid]) continue;
                int64_t cd = computeCentroidDist(cid);
                if (globalBestCentDist == 0 || cd < globalBestCentDist) globalBestCentDist = cd;
                pending.insert({cd, cid});
            }
            if (globalBestCentDist < 0) {
                int64_t threshold = static_cast<int64_t>(globalBestCentDist * pruneFactor);
                for (auto pit = pending.begin(); pit != pending.end();)
                    pit = pit->first > threshold ? pending.erase(pit) : std::next(pit);
            }
            std::vector<int> batchClusters;
            for (auto pit = pending.begin(); pit != pending.end() && (int)batchClusters.size() < cfg_.maxClustersPerRound;) {
                if (!cachedClusters_[pit->second]) batchClusters.push_back(pit->second);
                pit = pending.erase(pit);
            }
            int real = (int)batchClusters.size();
            while ((int)batchClusters.size() < cfg_.maxClustersPerRound) batchClusters.push_back(dummyCluster);
            for (int c : batchClusters) fetchCluster(c, query);

            for (int i = 0; i < real; i++) {
                int cid = batchClusters[i];
                for (int nb : uncachedNbrs[cid]) {
                    if (visited_[nb]) continue;
                    visited_[nb] = true;
                    int64_t d2 = dist_[nb];
                    if (d2 == INT64_MAX) continue;
                    if ((int)results.size() < ef || d2 < results.top().first) {
                        candidates.push({d2, nb});
                        pushResult(d2, nb);
                        if ((int)results.size() > ef) results.pop();
                    }
                }
                std::vector<Candidate> best;
                for (int id = md_.clusterOffset[cid]; id < md_.clusterOffset[cid + 1]; ++id)
                    if (!visited_[id] && dist_[id] != INT64_MAX) best.push_back({dist_[id], id});
                if ((int)best.size() > maxClusterRes) {
                    std::partial_sort(best.begin(), best.begin() + maxClusterRes, best.end());
                    best.resize(maxClusterRes);
                }
                int count = 0;
                for (auto& [d2, id] : best) {
                    if (topCand > 0 && count < topCand) {
                        visited_[id] = true;
                        candidates.push({d2, id});
                    }
                    if ((int)results.size() < ef || d2 < results.top().first) {
                        pushResult(d2, id);
                        if ((int)results.size() > ef) results.pop();
                    }
                    count++;
                }
            }
        }

        std::vector<std::pair<int, int64_t>> topK;
        while (!results.empty()) {
            topK.push_back({md_.newIdToNode[results.top().second], results.top().first});
            results.pop();
        }
        std::reverse(topK.begin(), topK.end());
        if ((int)topK.size() > k) topK.resize(k);
        return topK;
    }

private:
    // EmbeddingPIR answer row i of cluster c, decrypted: <db_row, q> mod 2^32 scaled by delta, then rounded back.
    void fetchCluster(int c, const uint8_t* q) {
        if (cachedClusters_[c]) return;
        cachedClusters_[c] = true;
        const int d = md_.embeddingDim;
        bool signedQ = !cfg_.isUnsigned;
        for (int id = md_.clusterOffset[c]; id < md_.clusterOffset[c + 1]; ++id) {
            const uint8_t* v = index_.quantizedVectors.data() + (size_t)md_.newIdToNode[id] * d;
            EmbElem acc = 0;
            if (signedQ) {
                for (int i = 0; i < d; ++i)
                    acc += (EmbElem)((int32_t)static_cast<int8_t>(v[i]) * (int32_t)static_cast<int8_t>(q[i]));
            } else {
                for (int i = 0; i < d; ++i) acc += (EmbElem)v[i] * (EmbElem)q[i];
            }
            EmbElem scaled = static_cast<EmbElem>(acc * static_cast<EmbElem>(delta_));
            int64_t signedDiff = (int64_t)(int32_t)scaled;
            dist_[id] = -((signedDiff + (int64_t)(delta_ / 2)) / (int64_t)delta_);
        }
    }

    // NeighborPIR row block of node newId: the split-encoded level-0 neighbor slots built by the server.
    void decodeNeighbors(int newId) {
        if (decoded_[newId]) return;
        decoded_[newId] = true;
        const int M0 = md_.maxNeighbors, parts = cfg_.numParts, partBits = cfg_.partBits, localBits = cfg_.localBits;
        const uint32_t partMask = (1u << partBits) - 1, invalid = partMask;
        int node = md_.newIdToNode[newId];
        std::vector<uint32_t> slots((size_t)M0 * parts, invalid);
        if (node < (int)index_.neighbors.size() && !index_.neighbors[node].empty()) {
            const auto& nb = index_.neighbors[node][0];
            for (int j = 0; j < std::min((int)nb.size(), M0); ++j) {
                int32_t v = nb[j];
                if (v < 0 || v >= md_.numNodes || md_.nodeToNewId[v] < 0) continue;
                int vc = md_.nodeToCluster[v];
                if (vc < 0 || vc >= md_.numClusters) continue;
                uint32_t enc = ((uint32_t)vc << localBits) | (uint32_t)(md_.nodeToNewId[v] - md_.clusterOffset[vc]);
                for (int p = 0; p < parts; ++p) slots[(size_t)j * parts + p] = (enc >> (p * partBits)) & partMask;
            }
        }
        for (int j = 0; j < M0; ++j) {
            uint32_t enc = 0;
            bool isInvalid = true;
            for (int p = 0; p < parts; ++p) {
                uint32_t part = slots[(size_t)j * parts + p];
                if (part != invalid) isInvalid = false;
                enc |= (part & partMask) << (p * partBits);
            }
            if (isInvalid) continue;
            int local = enc & ((1u << localBits) - 1), cl = enc >> localBits;
            if (cl < 0 || cl >= md_.numClusters || cl >= (int)md_.clusterOffset.size() - 1) continue;
            int nbNew = md_.clusterOffset[cl] + local;
            if (nbNew < 0 || nbNew >= (int)md_.newIdToNode.size()) continue;
            nbrIds_[newId].push_back(nbNew);
        }
    }

    const HNSWQuantizedIndex& index_;
    const PrivateHNSWMetadataV2& md_;
    const PrivateHNSWConfigV2 cfg_;
    uint64_t delta_;
    std::vector<int64_t> dist_;
    std::vector<bool> decoded_, visited_, inResults_, cachedClusters_;
    std::set<int> cachedSG_;
    std::unordered_map<int, std::vector<int>> nbrIds_;
    std::mt19937 rng_;
};

void runSearch(const Flags& fl) {
    fl.allow({"mode", "index", "query", "out", "k", "ef", "threads", "normalize", "bv", "bn", "iterations", "t"});
    setThreads(fl.num("threads", 0));
    // k: results requested from the search (upstream paper default 10); ranks are written padded to kTopK columns.
    int k = (int)fl.num("k", kTopK);
    if (k < 1 || k > kTopK) throw std::runtime_error("-k must be in [1, 100]");
    int ef = (int)fl.num("ef", kTopK);
    HNSWQuantizedIndex index(0, 16, 200, QuantizerConfig::uint8Default(), DistanceType::L2);
    loadIndex(index, fl.str("index"));
    checkNormalize(fl, index);
    PrivateHNSWServerV2 meta;
    meta.buildMetadataOnly(index);
    const PrivateHNSWConfigV2 cfg = scheduleConfig(fl, meta.getConfig());
    auto queries = quantizeQueries(index, readNpyF32(fl.str("query")));
    size_t nq = queries.size();
    std::vector<int32_t> ranks(nq * kTopK, -1);
    auto t0 = Clock::now();
#pragma omp parallel
    {
        PlainSearcher searcher(index, meta, cfg);
#pragma omp for schedule(dynamic, 4)
        for (long long i = 0; i < (long long)nq; ++i) {
            auto top = searcher.search(queries[i].data(), k, ef);
            for (size_t r = 0; r < top.size(); ++r) ranks[i * kTopK + r] = top[r].first;
        }
    }
    writeNpyI32(fl.str("out"), ranks, nq, kTopK);
    std::printf("[search] %zu queries in %.2fs (Bv=%d Bn=%d T=%d)\n", nq, since(t0), cfg.maxClustersPerRound,
                cfg.maxCandidatesPerRound, cfg.fixedSearchIterations);
}

// ---------------------------------------------------------------- TCP plumbing

int parseHostPort(const std::string& hp, sockaddr_in& addr) {
    size_t c = hp.rfind(':');
    if (c == std::string::npos) die("expected host:port, got " + hp);
    std::string host = hp.substr(0, c);
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.empty() ? "0.0.0.0" : host.c_str(), hp.substr(c + 1).c_str(), &hints, &res) != 0 || !res)
        die("cannot resolve " + hp);
    std::memcpy(&addr, res->ai_addr, sizeof(addr));
    freeaddrinfo(res);
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) die("socket() failed");
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    return fd;
}

void setNoDelay(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

void sendAll(int fd, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) die("socket send failed");
        p += k;
        n -= (size_t)k;
    }
}

bool recvAll(int fd, void* buf, size_t n, bool eofOk = false) {
    char* p = static_cast<char*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t k = recv(fd, p + got, n - got, 0);
        if (k == 0 && eofOk && got == 0) return false;
        if (k <= 0) die("socket recv failed");
        got += (size_t)k;
    }
    return true;
}

template <typename T>
void put(std::vector<char>& b, T v) {
    const char* p = reinterpret_cast<const char*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}

// Frame: [u32 rows][u32 cols][rows*cols u32].
template <typename ElemType>
void appendMatrix(std::vector<char>& b, const simplepir::MatrixT<ElemType>& m) {
    static_assert(sizeof(ElemType) == 4, "harness frames carry 32-bit elements");
    put<uint32_t>(b, (uint32_t)m.rows);
    put<uint32_t>(b, (uint32_t)m.cols);
    const char* p = reinterpret_cast<const char*>(m.data.data());
    b.insert(b.end(), p, p + m.data.size() * sizeof(ElemType));
}

template <typename ElemType>
std::shared_ptr<simplepir::MatrixT<ElemType>> matrixFrom(const char* payload, uint32_t rows, uint32_t cols) {
    auto m = std::make_shared<simplepir::MatrixT<ElemType>>(rows, cols, false);
    m->data.resize((size_t)rows * cols);
    std::memcpy(m->data.data(), payload, m->data.size() * sizeof(ElemType));
    return m;
}

template <typename ElemType>
std::shared_ptr<simplepir::MatrixT<ElemType>> recvMatrix(int fd, uint64_t* bytes = nullptr) {
    uint32_t hdr[2];
    recvAll(fd, hdr, sizeof hdr);
    std::vector<char> payload((size_t)hdr[0] * hdr[1] * sizeof(ElemType));
    recvAll(fd, payload.data(), payload.size());
    if (bytes) *bytes += sizeof hdr + payload.size();
    return matrixFrom<ElemType>(payload.data(), hdr[0], hdr[1]);
}

// ---------------------------------------------------------------- server

uint64_t databaseBytes(const PrivateHNSWServerV2& s) {
    const auto& e = s.getEmbeddingPIRParams();
    const auto& n = s.getNeighborPIRParams();
    return e.K() * e.C() * e.d() + n.pirParams.L * n.pirParams.M;
}

// DB*A hint cache: <dir>/<key>.{emb_hint,nbr_hint} ([u64 rows][u64 cols][u32 data]) plus <key>.meta, which records
// the hint shapes and the measured DB*A seconds per setup thread count (a hit needs a timing for this thread count).
class HintCache {
public:
    HintCache(const Flags& fl, const std::string& indexPath) {
        const char* env = std::getenv("AMORA_HINT_CACHE");
        const char* user = std::getenv("USER");
        std::string dir = fl.has("hint-cache") ? fl.str("hint-cache")
                          : env              ? std::string(env)
                                             : "/tmp/" + std::string(user ? user : "amora") + "-amora-hint-cache";
        if (dir == "none") return;
        std::string canon = std::filesystem::weakly_canonical(indexPath).string();
        struct stat st {};
        if (stat(canon.c_str(), &st) != 0) die("cannot stat " + canon);
        char id[64];
        std::snprintf(id, sizeof id, "|%lld|%lld|%llx|%llx|v1", (long long)st.st_size,
                      (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec, (unsigned long long)kEmbSeed,
                      (unsigned long long)kNbrSeed);
        uint64_t h = 1469598103934665603ULL;  // FNV-1a over canonical path + size + mtime + seeds
        for (char c : canon + id) h = (h ^ (unsigned char)c) * 1099511628211ULL;
        std::filesystem::create_directories(dir);
        char key[32];
        std::snprintf(key, sizeof key, "/%016llx", (unsigned long long)h);
        base_ = dir + key;
        index_ = canon;
    }
    bool enabled() const { return !base_.empty(); }

    // Hints and the recorded DB*A seconds for `threads`, or false on any miss.
    bool load(const PrivateHNSWServerV2& s, int threads, std::shared_ptr<EmbMatrix>& emb,
              std::shared_ptr<NbrMatrix>& nbr, double& seconds) const {
        if (!enabled() || !readMeta(s)) return false;
        auto it = seconds_.find(threads);
        if (it == seconds_.end()) return false;
        emb = readMatrix<EmbElem>(base_ + ".emb_hint");
        nbr = readMatrix<NbrElem>(base_ + ".nbr_hint");
        if (!emb || !nbr || !shapesMatch(s, emb->rows, emb->cols, nbr->rows, nbr->cols)) return false;
        seconds = it->second;
        return true;
    }

    void save(const PrivateHNSWServerV2& s, int threads, const EmbMatrix& emb, const NbrMatrix& nbr, double seconds) {
        if (!enabled()) return;
        if (!readMeta(s)) seconds_.clear();
        seconds_[threads] = seconds;
        writeMatrix(base_ + ".emb_hint", emb);
        writeMatrix(base_ + ".nbr_hint", nbr);
        std::ostringstream m;
        m << "amora-hint-cache v1\nindex " << index_ << "\nemb " << emb.rows << " " << emb.cols << "\nnbr " << nbr.rows
          << " " << nbr.cols << "\n";
        for (const auto& [t, sec] : seconds_) m << "seconds " << t << " " << sec << "\n";
        atomicWrite(base_ + ".meta", m.str());
    }

private:
    static bool shapesMatch(const PrivateHNSWServerV2& s, uint64_t er, uint64_t ec, uint64_t nr, uint64_t nc) {
        const auto& e = s.getEmbeddingPIRParams().pirParams;
        const auto& n = s.getNeighborPIRParams().pirParams;
        return er == e.L && ec == e.N && nr == n.L && nc == n.N;
    }
    bool readMeta(const PrivateHNSWServerV2& s) const {
        seconds_.clear();
        std::ifstream in(base_ + ".meta");
        std::string magic, ver, tag, path;
        uint64_t er = 0, ec = 0, nr = 0, nc = 0;
        if (!(in >> magic >> ver) || magic != "amora-hint-cache" || ver != "v1") return false;
        if (!(in >> tag >> path) || tag != "index" || path != index_) return false;
        if (!(in >> tag >> er >> ec) || tag != "emb" || !(in >> tag >> nr >> nc) || tag != "nbr") return false;
        if (!shapesMatch(s, er, ec, nr, nc)) return false;
        int t;
        double sec;
        while (in >> tag >> t >> sec && tag == "seconds") seconds_[t] = sec;
        return true;
    }
    static void atomicWrite(const std::string& path, const std::string& bytes) {
        std::string tmp = path + ".tmp" + std::to_string(getpid());
        std::ofstream o(tmp, std::ios::binary);
        o.write(bytes.data(), (std::streamsize)bytes.size());
        o.close();
        if (!o || std::rename(tmp.c_str(), path.c_str()) != 0) die("cannot write hint cache " + path);
    }
    template <typename ElemType>
    static void writeMatrix(const std::string& path, const simplepir::MatrixT<ElemType>& m) {
        std::string bytes(16 + m.data.size() * sizeof(ElemType), '\0');
        uint64_t hdr[2] = {m.rows, m.cols};
        std::memcpy(bytes.data(), hdr, 16);
        std::memcpy(bytes.data() + 16, m.data.data(), m.data.size() * sizeof(ElemType));
        atomicWrite(path, bytes);
    }
    template <typename ElemType>
    static std::shared_ptr<simplepir::MatrixT<ElemType>> readMatrix(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        uint64_t hdr[2];
        if (!in.read(reinterpret_cast<char*>(hdr), 16)) return nullptr;
        auto m = std::make_shared<simplepir::MatrixT<ElemType>>(hdr[0], hdr[1]);
        if (!in.read(reinterpret_cast<char*>(m->data.data()), (std::streamsize)(m->data.size() * sizeof(ElemType))))
            return nullptr;
        return m;
    }
    std::string base_, index_;
    mutable std::map<int, double> seconds_;
};

void runServer(const Flags& fl) {
    fl.allow({"mode", "listen", "out", "index", "warmups", "repeats", "threads", "online-cpu", "hint-cache"});
    long warmups = fl.num("warmups", 0), total = warmups + fl.num("repeats", 0);
    long threads = fl.num("threads", 0), cpu = fl.num("online-cpu", -1);
    FILE* out = openOut(fl.str("out"));
    PrivateHNSWServerV2 server;
    std::shared_ptr<EmbMatrix> embHint;
    std::shared_ptr<NbrMatrix> nbrHint;
    double buildSeconds, hintSeconds = 0;
    const char* cacheState = "off";
    {
        HNSWQuantizedIndex index(0, 16, 200, QuantizerConfig::uint8Default(), DistanceType::L2);
        loadIndex(index, fl.str("index"));
        auto t0 = Clock::now();
        server.build(index);
        buildSeconds = since(t0);
    }
#ifdef _OPENMP
    int setupThreads = omp_get_max_threads();
#else
    int setupThreads = 1;
#endif
    HintCache cache(fl, fl.str("index"));
    if (cache.load(server, setupThreads, embHint, nbrHint, hintSeconds)) {
        // Only DB compression runs here; server_setup_seconds reports the DB*A time measured when the hints were built.
        server.setupEmbeddingPIR(nullptr, embHint);
        server.setupNeighborPIR(nullptr, nbrHint);
        cacheState = "hit";
    } else {
        auto t1 = Clock::now();
        embHint = server.setupEmbeddingPIR(embMatrixA(server.getEmbeddingPIRParams()));
        nbrHint = server.setupNeighborPIR(nbrMatrixA(server.getNeighborPIRParams()));
        hintSeconds = since(t1);
        if (cache.enabled()) {
            cache.save(server, setupThreads, *embHint, *nbrHint, hintSeconds);
            cacheState = "miss";
        }
    }
    double setupSeconds = buildSeconds + hintSeconds;
    setThreads(threads);
    if (threads == 1) pinCurrentThread(cpu);
#ifdef _OPENMP
    threads = omp_get_max_threads();
#else
    threads = 1;
#endif
    const auto& cfg = server.getConfig();
    const auto& nbr = server.getNeighborPIRParams();
    Json()
        .kv("type", "setup")
        .kv("server_setup_seconds", setupSeconds)
        .kv("server_hint_seconds", hintSeconds)
        .kv("pir_hint_cache", cacheState)
        .kv("database_bytes", databaseBytes(server))
        .kv("online_threads", (long long)threads)
        .kv("clusters", cfg.numClusters)
        .kv("subgroups", server.getMetadata().totalSubgroups)
        .kv("k_max", cfg.maxClusterSize)
        .kv("l_nbr", (uint64_t)nbr.pirParams.L)
        .kv("m_nbr", (uint64_t)nbr.pirParams.M)
        .write(out);

    sockaddr_in addr{};
    std::string listenAt = fl.str("listen");
    int lfd = parseHostPort(listenAt, addr);
    if (bind(lfd, (sockaddr*)&addr, sizeof addr) != 0 || listen(lfd, 1) != 0) die("cannot listen on " + listenAt);
    Json().kv("type", "ready").kv("listen", listenAt).write(out);
    int fd = accept(lfd, nullptr, nullptr);
    if (fd < 0) die("accept failed");
    setNoDelay(fd);

    std::vector<char> hello;
    put<uint64_t>(hello, kHelloMagic);
    appendMatrix(hello, *embHint);
    appendMatrix(hello, *nbrHint);
    sendAll(fd, hello.data(), hello.size());
    embHint.reset();
    nbrHint.reset();

    double dec = 0, srv = 0, enc = 0, residence = 0;
    int rounds = 0;
    std::vector<char> payload, resp;
    for (;;) {
        uint8_t kind;
        if (!recvAll(fd, &kind, 1, true) || kind == kBye) break;
        auto t0 = Clock::now();
        if (kind == kQueryEnd) {
            uint32_t qi;
            recvAll(fd, &qi, sizeof qi);
            Json()
                .kv("type", "query")
                .kv("query_index", (long long)qi)
                .kv("warmup", (long)qi < warmups)
                .kv("request_decode_seconds", dec)
                .kv("server_seconds", srv)
                .kv("response_encode_seconds", enc)
                .kv("server_residence_ms", residence * 1e3)
                .kv("online_rounds", rounds)
                .write(out);
            dec = srv = enc = residence = 0;
            rounds = 0;
            if ((long)qi + 1 >= total) break;
            continue;
        }
        uint32_t hdr[2];
        recvAll(fd, hdr, sizeof hdr);
        payload.resize((size_t)hdr[0] * hdr[1] * 4);
        recvAll(fd, payload.data(), payload.size());
        auto td = Clock::now();
        resp.clear();
        if (kind == kEmbSingle || kind == kEmbBatch) {
            auto q = matrixFrom<EmbElem>(payload.data(), hdr[0], hdr[1]);
            auto ts = Clock::now();
            dec += std::chrono::duration<double>(ts - td).count();
            std::shared_ptr<EmbMatrix> a;
            if (kind == kEmbSingle) {
                EmbQueryMsg msg;
                msg.queryVector = q;
                a = server.answerEmbeddingPIR(msg).answer;
            } else {
                a = server.batchAnswerEmbeddingPIR(q);
            }
            auto te = Clock::now();
            srv += std::chrono::duration<double>(te - ts).count();
            appendMatrix(resp, *a);
            enc += since(te);
        } else if (kind == kNbrSingle || kind == kNbrBatch) {
            auto q = matrixFrom<NbrElem>(payload.data(), hdr[0], hdr[1]);
            auto ts = Clock::now();
            dec += std::chrono::duration<double>(ts - td).count();
            std::shared_ptr<NbrMatrix> a;
            if (kind == kNbrSingle) {
                NbrQueryMsg msg;
                msg.queryVector = q;
                a = server.answerNeighborPIR(msg).answer;
            } else {
                a = server.batchAnswerNeighborPIR(q);
            }
            auto te = Clock::now();
            srv += std::chrono::duration<double>(te - ts).count();
            appendMatrix(resp, *a);
            enc += since(te);
        } else {
            die("unknown request kind " + std::to_string(kind));
        }
        sendAll(fd, resp.data(), resp.size());
        residence += since(t0);
        rounds++;
    }
    close(fd);
    close(lfd);
    std::fclose(out);
}

// ---------------------------------------------------------------- client

// PrivateHNSWServerV2 stand-in for the client: each answer call is one TCP round trip.
class RemoteServer : public PrivateHNSWServerV2 {
public:
    explicit RemoteServer(int fd) : fd_(fd) {}
    mutable double encodeSeconds = 0, waitSeconds = 0;
    mutable uint64_t upBytes = 0, downBytes = 0;
    mutable int rounds = 0;

    EmbAnswerMsg answerEmbeddingPIR(const EmbQueryMsg& q) const override {
        EmbAnswerMsg a;
        a.answer = roundTrip<EmbElem>(kEmbSingle, *q.queryVector);
        return a;
    }
    NbrAnswerMsg answerNeighborPIR(const NbrQueryMsg& q) const override {
        NbrAnswerMsg a;
        a.answer = roundTrip<NbrElem>(kNbrSingle, *q.queryVector);
        return a;
    }
    std::shared_ptr<EmbMatrix> batchAnswerEmbeddingPIR(const std::shared_ptr<EmbMatrix>& q) const override {
        return roundTrip<EmbElem>(kEmbBatch, *q);
    }
    std::shared_ptr<NbrMatrix> batchAnswerNeighborPIR(const std::shared_ptr<NbrMatrix>& q) const override {
        return roundTrip<NbrElem>(kNbrBatch, *q);
    }
    void resetCounters() const {
        encodeSeconds = waitSeconds = 0;
        upBytes = downBytes = 0;
        rounds = 0;
    }

private:
    template <typename ElemType>
    std::shared_ptr<simplepir::MatrixT<ElemType>> roundTrip(uint8_t kind, const simplepir::MatrixT<ElemType>& q) const {
        auto t0 = Clock::now();
        buf_.clear();
        buf_.push_back((char)kind);
        appendMatrix(buf_, q);
        auto t1 = Clock::now();
        encodeSeconds += std::chrono::duration<double>(t1 - t0).count();
        sendAll(fd_, buf_.data(), buf_.size());
        uint32_t hdr[2];
        recvAll(fd_, hdr, sizeof hdr);
        resp_.resize((size_t)hdr[0] * hdr[1] * sizeof(ElemType));
        recvAll(fd_, resp_.data(), resp_.size());
        waitSeconds += since(t1);
        upBytes += buf_.size();
        downBytes += sizeof hdr + resp_.size();
        rounds++;
        return matrixFrom<ElemType>(resp_.data(), hdr[0], hdr[1]);  // decode time lands in client_post_seconds
    }
    int fd_;
    mutable std::vector<char> buf_, resp_;
};

void runClient(const Flags& fl) {
    fl.allow({"mode", "connect", "out", "index", "query", "warmups", "repeats", "k", "ef", "online-cpu", "bv", "bn",
              "iterations"});
    long warmups = fl.num("warmups", 0), repeats = fl.num("repeats", 0), total = warmups + repeats;
    // k: results requested from the search (upstream paper default 10), as in -mode search; top100 lists k ids.
    int k = (int)fl.num("k", kTopK);
    if (k < 1 || k > kTopK) throw std::runtime_error("-k must be in [1, 100]");
    int ef = (int)fl.num("ef", kTopK);
    FILE* out = openOut(fl.str("out"));
    HNSWQuantizedIndex index(0, 16, 200, QuantizerConfig::uint8Default(), DistanceType::L2);
    loadIndex(index, fl.str("index"));
    Npy q = readNpyF32(fl.str("query"));
    if ((long)q.rows < total) die("query file has " + std::to_string(q.rows) + " rows < warmups+repeats");
    if ((int)q.cols != index.d) die("query dim mismatch");

    auto t0 = Clock::now();
    PrivateHNSWServerV2 meta;
    meta.buildMetadataOnly(index);
    std::vector<uint8_t>().swap(index.quantizedVectors);  // the client keeps only the quantizer and metadata
    decltype(index.neighbors)().swap(index.neighbors);
    auto embA = embMatrixA(meta.getEmbeddingPIRParams());
    auto nbrA = nbrMatrixA(meta.getNeighborPIRParams());
    double setupSeconds = since(t0);

    sockaddr_in addr{};
    int fd = parseHostPort(fl.str("connect"), addr);
    if (connect(fd, (sockaddr*)&addr, sizeof addr) != 0) die("cannot connect to " + fl.str("connect"));
    setNoDelay(fd);
    uint64_t magic;
    recvAll(fd, &magic, sizeof magic);
    if (magic != kHelloMagic) die("bad server hello");
    auto embHint = recvMatrix<EmbElem>(fd);
    auto nbrHint = recvMatrix<NbrElem>(fd);
    const auto& md = meta.getMetadata();
    const PrivateHNSWConfigV2 cfg = scheduleConfig(fl, meta.getConfig());
    if (embHint->rows != (uint64_t)cfg.maxClusterSize || nbrHint->rows != meta.getNeighborPIRParams().pirParams.L)
        die("server hints do not match the local index");

    t0 = Clock::now();
    PrivateHNSWClientV2 client;
    client.init(md, cfg);
    client.initEmbeddingPIR(meta.getEmbeddingPIRParams(), embA, embHint);
    client.initNeighborPIR(meta.getNeighborPIRParams(), nbrA, nbrHint);
    setupSeconds += since(t0);

    uint64_t C = md.numClusters, D = md.embeddingDim, N = md.numNodes, SG = md.totalSubgroups;
    Json()
        .kv("type", "setup")
        .kv("client_setup_seconds", setupSeconds)
        .kv("client_hint_bytes", (uint64_t)(embHint->sizeBytes() + nbrHint->sizeBytes()))
        .kv("client_metadata_bytes", C * D * 4 + (C + 1) * 4 + (SG + 1) * 4 + N * 4 + 2 * D * 4)
        .kv("database_bytes", databaseBytes(meta))
        .kv("warmups", (long long)warmups)
        .kv("repeats", (long long)repeats)
        .kv("queries", (long long)total)
        .kv("bv", cfg.maxClustersPerRound)
        .kv("bn", cfg.maxCandidatesPerRound)
        .kv("iterations", cfg.fixedSearchIterations)
        .kv("k", (long long)k)
        .kv("ef", (long long)ef)
        .write(out);
    embHint.reset();
    nbrHint.reset();
    pinCurrentThread(fl.num("online-cpu", -1));

    RemoteServer remote(fd);
    std::vector<uint8_t> qq(D);
    for (long i = 0; i < total; ++i) {
        remote.resetCounters();
        auto tq = Clock::now();
        index.quantizer.quantize(q.data.data() + (size_t)i * D, qq.data(), 1);
        double quantSeconds = since(tq);
        PrivateSearchStatsV2 stats;
        auto top = client.searchWithStats(qq.data(), k, ef, remote, stats);
        double e2e = quantSeconds + stats.totalSearchTimeMs / 1e3;
        double query = quantSeconds + remote.encodeSeconds +
                       (stats.upperLayerSearchTimeMs + stats.embQueryGenTimeMs + stats.nbrQueryGenTimeMs) / 1e3;
        double post = std::max(0.0, e2e - query - remote.waitSeconds);
        std::vector<long long> ids, scores;
        for (auto& [id, dist] : top) {
            ids.push_back(id);
            scores.push_back(-dist);
        }
        std::vector<char> end{(char)kQueryEnd};
        put<uint32_t>(end, (uint32_t)i);
        sendAll(fd, end.data(), end.size());
        Json()
            .kv("type", "query")
            .kv("query_index", (long long)i)
            .kv("warmup", i < warmups)
            .kv("offline_per_query_seconds", stats.precomputeHsTimeMs / 1e3)
            .kv("client_query_seconds", query)
            .kv("client_send_to_receive_ms", remote.waitSeconds * 1e3)
            .kv("client_post_seconds", post)
            .kv("client_e2e_seconds", e2e)
            .kv("upload_bytes", remote.upBytes)
            .kv("download_bytes", remote.downBytes)
            .kv("online_rounds", remote.rounds)
            .list("top100", ids)
            .list("top100_scores", scores)
            .write(out);
    }
    uint8_t bye = kBye;
    sendAll(fd, &bye, 1);
    close(fd);
    std::fclose(out);
}

}  // namespace

int main(int argc, char** argv) {
    Flags fl(argc, argv);
    std::string mode = fl.str("mode");
    try {
        if (mode == "fit") runFit(fl);
        else if (mode == "search") runSearch(fl);
        else if (mode == "server") runServer(fl);
        else if (mode == "client") runClient(fl);
        else die("-mode must be fit, search, server or client");
    } catch (const std::exception& e) {
        die(e.what());
    }
    return 0;
}
