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

// Accuracy transport for the original Pacmann graph builder and SearchKNN.
// This replaces crypto with array reads and its deterministic partition quota.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"graphann"
)

type accuracyGraph struct {
	graphann.BasicGraphInfo
	drops             bool
	requested, missed int
}

func (g *accuracyGraph) GetStartVertex() ([]graphann.Vertex, error) {
	// private-search.go:PIRGraphInfo.GetStartVertex, including its random cache.
	added := make(map[int]bool)
	ret := make([]graphann.Vertex, int(math.Sqrt(float64(g.N))))
	for i := range ret {
		x := rand.Intn(g.N)
		for added[x] {
			x = rand.Intn(g.N)
		}
		added[x] = true
		ret[i] = graphann.Vertex{Id: x, Vector: g.Vectors[x], Neighbors: g.Graph[x]}
	}
	return ret, nil
}

func (g *accuracyGraph) GetVertexInfo(ids []int) ([]graphann.Vertex, error) {
	// batch-pir.go: partitionNum=M/2, first len(ids)/partitionNum requests
	// per partition. Duplicate requests consume quota but share returned data.
	g.requested += len(ids)
	if !g.drops {
		return g.BasicGraphInfo.GetVertexInfo(ids)
	}
	partitions := g.M / 2
	partitionSize := (g.N + partitions - 1) / partitions
	quota := len(ids) / partitions
	counts := make([]int, partitions)
	success := make(map[int]bool)
	for _, id := range ids {
		p := id / partitionSize
		if counts[p] < quota {
			success[id] = true
		}
		counts[p]++
	}
	ret := make([]graphann.Vertex, len(ids))
	for i, id := range ids {
		if success[id] {
			ret[i] = graphann.Vertex{Id: id, Vector: g.Vectors[id], Neighbors: g.Graph[id]}
		} else {
			g.missed++
			ret[i] = graphann.Vertex{Id: id, Vector: make([]float32, g.Dim), Neighbors: make([]int, g.M)}
		}
	}
	return ret, nil
}

// loadOrBuildGraph returns the degree-m graph cached at graphFile, building it with upstream
// graphann.BuildGraph (NGT index + robust prune, scratch files next to graphFile) and saving
// it there when the file does not exist yet.
func loadOrBuildGraph(graphFile string, n, d, m int, vectors [][]float32) ([][]int, error) {
	if _, err := os.Stat(graphFile); err == nil {
		return graphann.LoadGraphFromNpyFile(graphFile, n, m)
	} else if !os.IsNotExist(err) {
		return nil, err
	}
	graph := graphann.BuildGraph(n, d, m, vectors, filepath.Dir(graphFile), "pacmann")
	return graph, graphann.SaveGraphToNpyFile(graphFile, graph)
}

func main() {
	n := flag.Int("n", 0, "documents")
	q := flag.Int("q", 0, "queries (0: graph-only, build or load -graph and exit without searching)")
	input := flag.String("input", "", "float64 numpy document matrix")
	query := flag.String("query", "", "float64 numpy query matrix")
	graphFile := flag.String("graph", "", "native graph cache")
	out := flag.String("out", "", "output directory")
	dim := flag.Int("d", 192, "vector dimension of -input/-query (projected)")
	metric := flag.String("metric", "l2", "distance metric: l2 or ip")
	namePrefix := flag.String("name", "", "output name prefix (default: pacmann for l2, pacmann_uncentered_ip for ip)")
	maxHops := flag.Int("steps", 20, "max hops H of the beam search (upstream default 20; Pacmann tunes H per corpus size)")
	flag.Parse()
	const m, parallel = 32, 3
	steps := *maxHops
	d := *dim
	if d <= 0 {
		fmt.Fprintf(os.Stderr, "-d %d must be positive\n", d)
		os.Exit(2)
	}
	rand.Seed(0)
	vectors, err := graphann.LoadFloat32MatrixFromNpy(*input, *n, d)
	if err != nil {
		panic(err)
	}
	graph, err := loadOrBuildGraph(*graphFile, *n, d, m, vectors)
	if err != nil {
		panic(err)
	}
	if *q == 0 {
		fmt.Printf("graph-only: %s (n=%d, d=%d, degree=%d, metric=%s)\n", *graphFile, *n, d, m, *metric)
		return
	}
	queries, err := graphann.LoadFloat32MatrixFromNpy(*query, *q, d)
	if err != nil {
		panic(err)
	}
	baseName := *namePrefix
	if baseName == "" {
		if *metric == "ip" {
			baseName = "pacmann_uncentered_ip"
		} else {
			baseName = "pacmann"
		}
	}
	for _, drops := range []bool{true, false} {
		rand.Seed(0) // same random starting cache for the paired transports
		provider := accuracyGraph{BasicGraphInfo: graphann.BasicGraphInfo{N: *n, Dim: d, M: m, Graph: graph, Vectors: vectors}, drops: drops}
		frontend := graphann.GraphANNFrontend{Graph: &provider, Metric: *metric}
		frontend.Preprocess()
		// Every discovered vertex, not only k=100, is retained to measure full RR.
		ranks := make([][]int, *q)
		for i, v := range queries {
			ranks[i], _ = frontend.SearchKNN(v, parallel+steps*parallel*m, steps, parallel, false)
			if i%250 == 0 {
				fmt.Printf("search drops=%v query=%d/%d\n", drops, i, *q)
			}
		}
		name := baseName
		if !drops {
			name = baseName + "_no_partition_drops"
		}
		if err := graphann.SaveGraphToNpyFile(filepath.Join(*out, name+"_ranks.npy"), ranks); err != nil {
			panic(err)
		}
		stats := map[string]interface{}{"requested": provider.requested, "missed": provider.missed, "partition_drops": drops, "seed": 0, "steps": steps, "parallel": parallel, "degree": m, "dimensions": d, "crypto": false, "metric": *metric}
		encoded, err := json.MarshalIndent(stats, "", "  ")
		if err != nil {
			panic(err)
		}
		if err := os.WriteFile(filepath.Join(*out, name+"_transport.json"), encoded, 0644); err != nil {
			panic(err)
		}
	}
}
