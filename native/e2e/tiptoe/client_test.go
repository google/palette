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
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/ahenzinger/tiptoe/search/embeddings"
	"github.com/ahenzinger/tiptoe/search/utils"
)

func TestQuantizeRoutesAndProjectsLikeTheAccuracyAdapter(t *testing.T) {
	// round(32 q) rounds half to even, as numpy does.
	v := make([]float64, 3)
	quantizeQuery([]float32{0.015625, 0.046875, -0.5}, v) // 0.5, 1.5, -16
	if !reflect.DeepEqual(v, []float64{0, 2, -16}) {
		t.Fatalf("quantized %v", v)
	}
	centroids := []float32{1, 0, 0, 0, 1, 0, 0, 1, 0} // clusters 1 and 2 tie
	scores := make([]float64, 3)
	if got := routeCluster(v, centroids, scores); got != 1 || scores[1] != 2 {
		t.Fatalf("route %d %v", got, scores)
	}
	if !routeNearTie(scores, 1, 2) || routeNearTie(scores, 1, 0) {
		t.Fatal("near-tie rule")
	}
	// Components 3 x 2: column 0 = v0 + v1 = 2; column 1 = -v2/4 = 4 (divisor 2 -> 1, 2).
	components := []float32{1, 0, 1, 0, 0, -0.25}
	out, boundary := make([]int8, 2), make([]float64, 2)
	projectQuery(v, components, 2, out, boundary)
	if !reflect.DeepEqual(out, []int8{1, 2}) || boundary[0] != 0.5 {
		t.Fatalf("project %v %v", out, boundary)
	}
	projectQuery([]float64{100, 0, 0}, components, 1, out, boundary)
	if out[0] != 15 {
		t.Fatalf("clip %v", out)
	}
	projectQuery([]float64{2.5, 0, 0}, components, 1, out, boundary)
	if out[0] != 2 || boundary[0] != 0 {
		t.Fatalf("half-even %v %v", out, boundary)
	}
}

func TestSortKeepsUpstreamOrderInsideTheCluster(t *testing.T) {
	p := uint64(1 << 17)
	// Decrypted values -3, 7, 7 for a 3-row cluster, then a zero padding row.
	decrypted := []uint64{p - 3, 7, 7, 0}
	scores := embeddings.SmoothResults(decrypted, p)
	order := utils.SortByScores(scores)
	if !reflect.DeepEqual(order, []uint64{1, 2, 3, 0}) {
		t.Fatalf("order %v", order)
	}
	if got := topWithinCluster(order, 3, 2); !reflect.DeepEqual(got, []uint64{1, 2}) {
		t.Fatalf("top %v", got)
	}
	if got := topWithinCluster(order, 3, 10); !reflect.DeepEqual(got, []uint64{1, 2, 0}) {
		t.Fatalf("all %v", got)
	}
}

func TestTiptoeLoopbackTCPRoundtripMatchesUpstreamProtocol(t *testing.T) {
	exp := &exportedInput{
		d:          4,
		k:          2,
		q:          2,
		rawDim:     4,
		divisor:    1.0,
		offsets:    []uint64{0, 4, 8},
		targets:    []uint64{0, 1},
		queries:    []int8{2, -1, 3, 1, -2, 4, 1, -3},
		rawQueries: []float32{2.0 / 32, -1.0 / 32, 3.0 / 32, 1.0 / 32, -2.0 / 32, 4.0 / 32, 1.0 / 32, -3.0 / 32},
		centroids:  []float32{1, 0, 1, 0, 0, 1, 0, -1},
		components: []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
		docs: []int8{
			1, 2, 3, 4, 4, 3, 2, 1, -1, -2, 1, 2, 0, 1, 0, 1,
			2, 2, 2, 2, -3, 4, 1, -2, 1, -1, 1, -1, 0, 2, 0, -2,
		},
	}

	tmp := t.TempDir()
	srvLog := filepath.Join(tmp, "server.jsonl")
	cliLog := filepath.Join(tmp, "client.jsonl")
	pl, err := newPlacement(-1, 1, "")
	if err != nil {
		t.Fatal(err)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		runServer(exp, 1, 1, -1, 1, pl, "127.0.0.1:0", srvLog)
	}()

	var listenAddr string
	for listenAddr == "" {
		data, err := os.ReadFile(srvLog)
		if err != nil {
			continue
		}
		for _, line := range strings.Split(string(data), "\n") {
			var rec map[string]any
			if json.Unmarshal([]byte(line), &rec) == nil && rec["kind"] == "ready" {
				listenAddr, _ = rec["listen"].(string)
			}
		}
	}

	runClient(exp, 1, 1, -1, pl, listenAddr, cliLog)
	<-done

	readRecs := func(p string) (out []map[string]any) {
		data, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
			var r map[string]any
			if err := json.Unmarshal([]byte(line), &r); err != nil {
				t.Fatal(err)
			}
			out = append(out, r)
		}
		return out
	}

	srvRecs, cliRecs := readRecs(srvLog), readRecs(cliLog)
	if len(srvRecs) != 4 || len(cliRecs) != 3 {
		t.Fatalf("unexpected record counts: server=%d client=%d", len(srvRecs), len(cliRecs))
	}
	for qIdx := 0; qIdx < 2; qIdx++ {
		sRec, cRec := srvRecs[qIdx+2], cliRecs[qIdx+1]
		sRecvStart, sRecvEnd := int64(sRec["recv_start_ns"].(float64)), int64(sRec["recv_end_ns"].(float64))
		sSendStart, sSendEnd := int64(sRec["send_start_ns"].(float64)), int64(sRec["send_end_ns"].(float64))
		if !(sRecvStart <= sRecvEnd && sRecvEnd <= sSendStart && sSendStart <= sSendEnd) {
			t.Fatalf("server timestamps out of order: %d %d %d %d", sRecvStart, sRecvEnd, sSendStart, sSendEnd)
		}
		cSendStart, cSendEnd := int64(cRec["send_start_ns"].(float64)), int64(cRec["send_end_ns"].(float64))
		cRecvStart, cRecvEnd := int64(cRec["recv_start_ns"].(float64)), int64(cRec["recv_end_ns"].(float64))
		if !(cSendStart <= cSendEnd && cSendStart <= cRecvStart && cRecvStart <= cRecvEnd) {
			t.Fatalf("client timestamps out of order: %d %d %d %d", cSendStart, cSendEnd, cRecvStart, cRecvEnd)
		}
		if sRec["wire_upload_bytes"] != cRec["wire_upload_bytes"] || sRec["wire_download_bytes"] != cRec["wire_download_bytes"] {
			t.Fatalf("wire byte mismatch: srv=%v/%v cli=%v/%v", sRec["wire_upload_bytes"], sRec["wire_download_bytes"], cRec["wire_upload_bytes"], cRec["wire_download_bytes"])
		}
		if int(cRec["verified_scores"].(float64)) != 4 {
			t.Fatalf("verified_scores=%v", cRec["verified_scores"])
		}
	}
}

func TestExportDimensionBounds(t *testing.T) {
	for _, d := range []uint64{1, 64, 128, 192, 256} {
		if err := validateExportDimension(d); err != nil {
			t.Fatalf("d=%d rejected: %v", d, err)
		}
	}
	for _, d := range []uint64{0, 257, 320} {
		if validateExportDimension(d) == nil {
			t.Fatalf("d=%d accepted", d)
		}
	}
	// loadExport rejects an oversized export from its header, before reading the corpus.
	path := filepath.Join(t.TempDir(), "tiptoe.bin")
	header := append([]byte(exportMagic), make([]byte, 5*8)...)
	for i, v := range []uint64{320, 1, 1, 4} {
		binary.LittleEndian.PutUint64(header[8+8*i:], v)
	}
	if err := os.WriteFile(path, header, 0o644); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if r := recover(); r == nil || !strings.Contains(r.(error).Error(), "d=320") {
			t.Fatalf("loadExport did not reject d=320: %v", r)
		}
	}()
	loadExport(path)
}
