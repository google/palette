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

package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"graphann"
)

func fixture() *accuracyGraph {
	g := &accuracyGraph{BasicGraphInfo: graphann.BasicGraphInfo{N: 64, M: 4, Dim: 8}, drops: true}
	g.Graph = make([][]int, g.N)
	g.Vectors = make([][]float32, g.N)
	for i := 0; i < g.N; i++ {
		g.Graph[i] = []int{1, 2, 3, 4}
		g.Vectors[i] = make([]float32, 8)
	}
	return g
}

func TestPartitionQuotaAndRepeatedIDs(t *testing.T) {
	g := fixture()
	// Two partitions, quota=4. Fifth request in partition 0 repeats a success;
	// sixth is new and fails. Two requests to partition 1 both succeed.
	ids := []int{1, 2, 3, 4, 1, 5, 33, 34}
	got, err := g.GetVertexInfo(ids)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if v.Id != ids[i] {
			t.Fatal("response order changed")
		}
		if (v.Neighbors[0] == 0) != (i == 5) {
			t.Fatalf("wrong drop at %d", i)
		}
	}
	if g.missed != 1 {
		t.Fatal(g.missed)
	}
}

func TestRandomStartsMatchPrivateArtifact(t *testing.T) {
	g := fixture()
	rand.Seed(0)
	starts, _ := g.GetStartVertex()
	rand.Seed(0)
	seen := map[int]bool{}
	for _, v := range starts {
		want := rand.Intn(g.N)
		for seen[want] {
			want = rand.Intn(g.N)
		}
		seen[want] = true
		if v.Id != want {
			t.Fatal("random starting cache differs")
		}
	}
	if len(starts) != 8 {
		t.Fatal(len(starts))
	}
}

func TestNoDropsAgreesWithArtifactTransport(t *testing.T) {
	g := fixture()
	g.drops = false
	ids := []int{1, 2, 3, 4, 5, 6, 7, 8}
	got, _ := g.GetVertexInfo(ids)
	want, _ := g.BasicGraphInfo.GetVertexInfo(ids)
	if !reflect.DeepEqual(got, want) {
		t.Fatal("plaintext transport differs")
	}
}

// writeFloat64Npy writes rows as a little-endian float64 .npy file (format 1.0).
func writeFloat64Npy(t *testing.T, path string, rows [][]float64) {
	t.Helper()
	header := fmt.Sprintf("{'descr': '<f8', 'fortran_order': False, 'shape': (%d, %d), }", len(rows), len(rows[0]))
	for (10+len(header)+1)%64 != 0 {
		header += " "
	}
	header += "\n"
	buf := append([]byte("\x93NUMPY\x01\x00"), byte(len(header)), byte(len(header)>>8))
	buf = append(buf, header...)
	for _, row := range rows {
		for _, v := range row {
			buf = binary.LittleEndian.AppendUint64(buf, math.Float64bits(v))
		}
	}
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

func runMain(args ...string) {
	flag.CommandLine = flag.NewFlagSet("pacmann-accuracy", flag.PanicOnError)
	os.Args = append([]string{"pacmann-accuracy"}, args...)
	main()
}

func TestGraphOnlyModeBuildsGraphWithoutSearching(t *testing.T) {
	const n, d = 1024, 8 // upstream BuildGraph self-checks the NGT index on the first 1000 vectors
	dir := t.TempDir()
	rng := rand.New(rand.NewSource(1))
	docs := make([][]float64, n)
	for i := range docs {
		docs[i] = make([]float64, d)
		for j := range docs[i] {
			docs[i][j] = rng.NormFloat64()
		}
	}
	input, graphFile, out := filepath.Join(dir, "docs.npy"), filepath.Join(dir, "graph.npy"), filepath.Join(dir, "out")
	writeFloat64Npy(t, input, docs)
	if err := os.Mkdir(out, 0o755); err != nil {
		t.Fatal(err)
	}
	args := []string{"-n", fmt.Sprint(n), "-d", fmt.Sprint(d), "-q", "0", "-input", input, "-graph", graphFile, "-out", out}
	runMain(args...) // builds and saves the graph, no -query needed
	graph, err := graphann.LoadGraphFromNpyFile(graphFile, n, 32)
	if err != nil || len(graph) != n {
		t.Fatalf("graph not saved: %v", err)
	}
	for _, row := range graph {
		for _, v := range row {
			if v < 0 || v >= n {
				t.Fatalf("neighbor %d out of range", v)
			}
		}
	}
	runMain(args...) // reuses the cached graph
	if entries, _ := os.ReadDir(out); len(entries) != 0 {
		t.Fatalf("graph-only mode wrote search outputs: %v", entries)
	}
}

func TestInnerProductMetricSearch(t *testing.T) {
	g := fixture()
	query := []float32{1, 0, 0, 0, 0, 0, 0, 0}
	g.Vectors[0] = []float32{0.1, 0, 0, 0, 0, 0, 0, 0}
	g.Vectors[1] = []float32{0.5, 0, 0, 0, 0, 0, 0, 0}
	g.Vectors[2] = []float32{0.9, 0, 0, 0, 0, 0, 0, 0}
	g.Vectors[3] = []float32{0.2, 0, 0, 0, 0, 0, 0, 0}
	frontend := graphann.GraphANNFrontend{Graph: g, Metric: "ip"}
	frontend.Preprocess()
	ranks, _ := frontend.SearchKNN(query, 4, 1, 1, false)
	if ranks[0] != 2 {
		t.Fatalf("expected top vertex 2 for IP, got %d", ranks[0])
	}
}
