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
	"bytes"
	"encoding/binary"
	"encoding/gob"
	"encoding/json"
	"flag"
	"fmt"
	"maps"
	"math"
	"net"
	"net/rpc"
	"os"
	"runtime"
	"time"

	"github.com/ahenzinger/tiptoe/search/config"
	"github.com/ahenzinger/tiptoe/search/corpus"
	"github.com/ahenzinger/tiptoe/search/embeddings"
	"github.com/ahenzinger/tiptoe/search/protocol"
	"github.com/ahenzinger/tiptoe/search/utils"
	"github.com/ahenzinger/underhood/underhood"
	"github.com/henrycg/simplepir/matrix"
	"github.com/henrycg/simplepir/pir"
)

// Same gob representation as the artifact's RPC payload accounting. No TCP/TLS
// headers or propagation delay. Every exchange is deserialized at the receiver.
// Returns the decoded copy, its size, and the encode (sender) and decode
// (receiver) seconds.
func transfer[T any](v *T) (*T, int, float64, float64) {
	start := time.Now()
	var b bytes.Buffer
	if err := gob.NewEncoder(&b).Encode(v); err != nil {
		panic(err)
	}
	encode := time.Since(start).Seconds()
	size := b.Len()
	start = time.Now()
	out := new(T)
	if err := gob.NewDecoder(&b).Decode(out); err != nil {
		panic(err)
	}
	return out, size, encode, time.Since(start).Seconds()
}

// Tiptoe export (bench/systems/tiptoe.py:export_tiptoe) starts with this 8-byte
// magic and stores raw queries, centroids, PCA components, and divisor for the client phases.
const exportMagic = "TIPTOE\x00\x00"

// maxEmbeddingSlots is the largest dimension upstream accepts: protocol/server.go panics unless
// the SimplePIR plaintext modulus P = 2^17 (SIMPLEPIR_EMBEDDINGS_RECORD_LENGTH) covers the
// largest 5-bit inner product, 2 * 4^(SlotBits-1) * d = 512 * d.
const maxEmbeddingSlots = 256

func validateExportDimension(d uint64) error {
	if d < 1 || d > maxEmbeddingSlots {
		return fmt.Errorf("export dimension d=%d unsupported: Tiptoe needs 1 <= d <= %d (P=2^17 >= 512*d)", d, maxEmbeddingSlots)
	}
	return nil
}

type exportedInput struct {
	d, k, q    uint64
	rawDim     uint64
	divisor    float64
	offsets    []uint64
	targets    []uint64
	queries    []int8
	rawQueries []float32
	centroids  []float32
	components []float32
	docs       []int8
}

func loadExport(path string) *exportedInput {
	f, err := os.Open(path)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	read := func(v any) {
		if err := binary.Read(f, binary.LittleEndian, v); err != nil {
			panic(err)
		}
	}
	var first [8]byte
	read(&first)
	if string(first[:]) != exportMagic {
		panic("not a Tiptoe export file")
	}
	var header [4]uint64
	read(&header)
	exp := &exportedInput{
		d: header[0], k: header[1], q: header[2], rawDim: header[3],
	}
	read(&exp.divisor)
	if err := validateExportDimension(exp.d); err != nil {
		panic(err)
	}
	exp.offsets = make([]uint64, exp.k+1)
	read(exp.offsets)
	exp.targets = make([]uint64, exp.q)
	read(exp.targets)
	exp.queries = make([]int8, exp.q*exp.d)
	read(exp.queries)
	exp.rawQueries = make([]float32, exp.q*exp.rawDim)
	read(exp.rawQueries)
	exp.centroids = make([]float32, exp.k*exp.rawDim)
	read(exp.centroids)
	exp.components = make([]float32, exp.rawDim*exp.d)
	read(exp.components)
	exp.docs = make([]int8, exp.offsets[exp.k]*exp.d)
	read(exp.docs)
	return exp
}

func openEmitter(path string) (func(any), func()) {
	out, err := os.Create(path)
	if err != nil {
		panic(err)
	}
	enc := json.NewEncoder(out)
	emit := func(v any) {
		if err := enc.Encode(v); err != nil {
			panic(err)
		}
		_ = out.Sync()
	}
	return emit, func() { _ = out.Close() }
}

func preprocessServer(exp *exportedInput, hintMB uint64, pl *placement) (*protocol.Server, protocol.TiptoeHint, *config.Config, time.Time, float64) {
	corp := corpus.BenchmarkCorpus(exp.d, exp.offsets, exp.docs)
	s := new(protocol.Server)
	if err := pl.toPrep(); err != nil {
		panic(err)
	}
	conf := config.MakeConfig("", false)
	start := time.Now()
	s.PreprocessEmbeddingsFromCorpus(corp, hintMB, conf)
	var h protocol.TiptoeHint
	if err := s.GetHint(true, &h); err != nil {
		panic(err)
	}
	return s, h, conf, start, time.Since(start).Seconds()
}

func baseSetupRecord(exp *exportedInput, hintMB uint64, warmups, onlineCPU, pinned int, h *protocol.TiptoeHint, wireFormat string) map[string]any {
	info := h.EmbeddingsHint.Info
	return map[string]any{
		"kind": "setup", "protocol": "tiptoe",
		"assignment_rows": exp.offsets[exp.k], "clusters": exp.k, "dimensions": exp.d,
		"hint_mb_setting": hintMB, "matrix_rows": info.L, "matrix_columns": info.M,
		"plaintext_modulus": info.P(), "warmups": warmups, "queries": exp.q,
		"online_cpu": onlineCPU, "pinned_threads": pinned,
		"raw_dimensions": exp.rawDim, "divisor": exp.divisor,
		"client_phases": true, "url_bundle": false, "wire_format": wireFormat,
	}
}

func serverSetupRecord(exp *exportedInput, hintMB uint64, warmups, onlineCPU, prepThreads int, pl *placement, h *protocol.TiptoeHint, setup, serverPreprocess, hintServerSetup float64, wireFormat string) map[string]any {
	// The coordinator drops the hint rows before sending the hint to clients
	// (coordinator.go DropLastrows); the client keeps only parameters and maps.
	clientHint := *h
	clientHint.EmbeddingsHint.Hint = *matrix.New[matrix.Elem64](0, h.EmbeddingsHint.Hint.Cols())
	_, clientHintBytes, _, _ := transfer(&clientHint)
	// In-memory SimplePIR database (Elem64 words after squishing) and its hint.
	info := h.EmbeddingsHint.Info
	squished := info.M
	if info.Squishing > 0 {
		squished = (info.M + info.Squishing - 1) / info.Squishing
	}
	rec := baseSetupRecord(exp, hintMB, warmups, onlineCPU, pl.pinned, h, wireFormat)
	maps.Copy(rec, map[string]any{
		"setup_seconds":             setup,
		"server_preprocess_seconds": serverPreprocess,
		"hint_server_setup_seconds": hintServerSetup,
		"client_hint_bytes":         clientHintBytes,
		"hint_matrix_rows":          h.EmbeddingsHint.Hint.Rows(),
		"hint_matrix_columns":       h.EmbeddingsHint.Hint.Cols(),
		"hint_bytes":                h.EmbeddingsHint.Hint.Rows() * h.EmbeddingsHint.Hint.Cols() * 8,
		"database_memory_bytes":     info.L * squished * 8,
		"database_packed_bytes":     float64(info.L*info.M) * math.Log2(float64(info.P())) / 8,
		"matrix_squishing":          info.Squishing,
		"prep_threads":              prepThreads,
		"prep_cpus":                 pl.prep,
		"offline_threads":           prepThreads,
	})
	return rec
}

func runOnPrepCPUs(pl *placement, fn func()) (wallSec, cpuSec, switchSec float64) {
	pStart := time.Now()
	if err := pl.toPrep(); err != nil {
		panic(err)
	}
	widen := time.Since(pStart).Seconds()
	cpuStart := processCPUSeconds()
	srvStart := time.Now()
	fn()
	wallSec = time.Since(srvStart).Seconds()
	cpuSec = processCPUSeconds() - cpuStart
	pStart = time.Now()
	if err := pl.toOnline(); err != nil {
		panic(err)
	}
	return wallSec, cpuSec, widen + time.Since(pStart).Seconds()
}

func runServer(exp *exportedInput, hintMB uint64, warmups, onlineCPU, prepThreads int, pl *placement, listenAddr, outPath string) {
	embServer, fullHint, conf, start, serverPreprocess := preprocessServer(exp, hintMB, pl)

	embListener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		panic(err)
	}
	defer embListener.Close()
	go embServer.ServeListener(embListener)

	phase := time.Now()
	coord := new(protocol.Coordinator)
	defer coord.Free()
	coord.Setup(1, 0, []string{embListener.Addr().String()}, false, conf)
	hintServerSetup := time.Since(phase).Seconds()

	if err := pl.toOnline(); err != nil {
		panic(err)
	}
	setup := time.Since(start).Seconds()

	emit, closeOut := openEmitter(outPath)
	defer closeOut()

	clientListener, err := net.Listen("tcp", listenAddr)
	if err != nil {
		panic(err)
	}
	defer clientListener.Close()

	setupRec := serverSetupRecord(exp, hintMB, warmups, onlineCPU, prepThreads, pl, &fullHint, setup, serverPreprocess, hintServerSetup, "gob over net/rpc TCP")
	setupRec["role"], setupRec["transport"] = "server", "tcp"
	emit(setupRec)

	actualAddr := clientListener.Addr().String()
	readyRecord := map[string]any{
		"type": "ready", "kind": "ready", "protocol": "tiptoe",
		"listen": actualAddr, "listen_addr": actualAddr,
	}
	emit(readyRecord)
	if readyBytes, err := json.Marshal(readyRecord); err == nil {
		fmt.Println(string(readyBytes))
	}

	conn, err := clientListener.Accept()
	if err != nil {
		panic(err)
	}
	defer conn.Close()
	if tcpConn, ok := conn.(*net.TCPConn); ok {
		_ = tcpConn.SetNoDelay(true)
	}

	var lastEmbServerSec, lastTokenServerSec, lastTokenServerCPUSec, lastTokenSwitchSec float64
	protocol.BenchmarkOnEmbAnswer = func(d time.Duration) { lastEmbServerSec = d.Seconds() }
	protocol.BenchmarkWrapApplyHint = func(fn func()) {
		lastTokenServerSec, lastTokenServerCPUSec, lastTokenSwitchSec = runOnPrepCPUs(pl, fn)
	}
	defer func() {
		protocol.BenchmarkOnEmbAnswer = nil
		protocol.BenchmarkWrapApplyHint = nil
	}()

	var tokCall rpcCallMetrics
	qIdx := 0
	serverCodec := newTimedServerCodec(conn, func(call rpcCallMetrics) {
		switch call.Method {
		case "Coordinator.ApplyHint":
			tokCall = call
		case "Coordinator.GetEmbeddingsAnswer":
			resNS := call.SendEndNS - call.RecvStartNS
			emit(map[string]any{
				"kind": "query", "role": "server", "transport": "tcp",
				"query_index": qIdx, "warmup": qIdx < warmups,
				"recv_start_ns": call.RecvStartNS, "recv_end_ns": call.RecvEndNS,
				"send_start_ns": call.SendStartNS, "send_end_ns": call.SendEndNS,
				"server_residence_ms":      float64(resNS) / 1e6,
				"server_residence_seconds": float64(resNS) / 1e9,
				"request_decode_seconds":   call.DecodeSeconds,
				"server_seconds":           lastEmbServerSec,
				"response_encode_seconds":  call.EncodeSeconds,
				"wire_upload_bytes":        call.WireUpBytes, "wire_download_bytes": call.WireDownBytes,
				"logical_upload_bytes": call.LogicalUpBytes, "logical_download_bytes": call.LogicalDownBytes,
				"upload_bytes": call.LogicalUpBytes, "download_bytes": call.LogicalDownBytes,
				"token_recv_start_ns": tokCall.RecvStartNS, "token_recv_end_ns": tokCall.RecvEndNS,
				"token_send_start_ns": tokCall.SendStartNS, "token_send_end_ns": tokCall.SendEndNS,
				"token_request_decode_seconds":   tokCall.DecodeSeconds,
				"token_server_seconds":           lastTokenServerSec,
				"token_server_cpu_seconds":       lastTokenServerCPUSec,
				"token_placement_switch_seconds": lastTokenSwitchSec,
				"token_response_encode_seconds":  tokCall.EncodeSeconds,
				"token_wire_upload_bytes":        tokCall.WireUpBytes, "token_wire_download_bytes": tokCall.WireDownBytes,
				"token_upload_bytes": tokCall.LogicalUpBytes, "token_download_bytes": tokCall.LogicalDownBytes,
				"pinned_threads": pl.pinned,
			})
			qIdx++
		}
	})

	rs := rpc.NewServer()
	if err := rs.Register(coord); err != nil {
		panic(err)
	}
	rs.ServeCodec(serverCodec)
}

func runQueryLoop(exp *exportedInput, c *protocol.Client, p uint64, warmups int, pl *placement, emit func(any), connectAddr string, codec *timedClientCodec, s *protocol.Server, hs *underhood.Server[matrix.Elem64]) {
	v := make([]float64, exp.rawDim)
	centroidScores := make([]float64, exp.k)
	emb, boundary := make([]int8, exp.d), make([]float64, exp.d)
	for i, target := range exp.targets {
		query := exp.queries[uint64(i)*exp.d : uint64(i+1)*exp.d]
		// Client-local phases before the token and the online round, on the
		// online CPU and outside every protocol timer (embed_text.py: round(32q),
		// IndexFlatIP routing, PCA projection with 5-bit clipping).
		raw := exp.rawQueries[uint64(i)*exp.rawDim : uint64(i+1)*exp.rawDim]
		phase := time.Now()
		quantizeQuery(raw, v)
		routed := routeCluster(v, exp.centroids, centroidScores)
		clientRoute := time.Since(phase).Seconds()
		phase = time.Now()
		projectQuery(v, exp.components, exp.divisor, emb, boundary)
		clientProject := time.Since(phase).Seconds()
		// Agreement with the accuracy run's float32 choices (outside timers);
		// near-ties keep the accuracy run's cluster and query for the round.
		nearTie := false
		if uint64(routed) != target {
			if !routeNearTie(centroidScores, routed, int(target)) {
				panic(fmt.Sprintf("routing mismatch query=%d native=%d export=%d", i, routed, target))
			}
			nearTie = true
		}
		projectTies := 0
		for j := range emb {
			if emb[j] != query[j] {
				if boundary[j] > projectTieAbsolute || emb[j]-query[j] > 1 || query[j]-emb[j] > 1 {
					panic(fmt.Sprintf("projection mismatch query=%d coordinate=%d native=%d export=%d", i, j, emb[j], query[j]))
				}
				projectTies++
			}
		}
		record := map[string]any{
			"client_route_seconds":   clientRoute,
			"client_project_seconds": clientProject,
			"route_cluster":          routed,
			"route_matches_export":   uint64(routed) == target,
			"route_near_tie":         nearTie,
			"project_near_ties":      projectTies,
		}

		// Per-query offline token (underhood hint compression), timed by phase.
		start := time.Now()
		phase = time.Now()
		hintQuery := c.PreprocessQuery()
		tokenClientQuery := time.Since(phase).Seconds()
		var (
			ha                                                *protocol.UnderhoodAnswer
			tokCall                                           rpcCallMetrics
			offUp, offDown                                    int
			offUpEncode, offUpDecode, offServer, offServerCPU float64
			offDownEncode, offDownDecode, offSwitch           float64
		)
		if s == nil {
			ha = c.ApplyHintRPC(hintQuery, connectAddr)
			tokCall = codec.lastCall
		} else {
			var hq *underhood.HintQuery
			hq, offUp, offUpEncode, offUpDecode = transfer(hintQuery)
			offServer, offServerCPU, offSwitch = runOnPrepCPUs(pl, func() {
				ha = &protocol.UnderhoodAnswer{EmbAnswer: *hs.HintAnswer(hq)}
			})
			ha, offDown, offDownEncode, offDownDecode = transfer(ha)
		}
		phase = time.Now()
		c.ProcessHintApply(ha)
		tokenClientApply := time.Since(phase).Seconds()
		offline := time.Since(start).Seconds()

		// Online ranking round.
		start = time.Now()
		phase = time.Now()
		encryptedQuery := c.QueryEmbeddings(query, target)
		clientQuery := time.Since(phase).Seconds()
		var (
			reply                                              *pir.Answer[matrix.Elem64]
			embCall                                            rpcCallMetrics
			up, down                                           int
			upEncode, upDecode, server, downEncode, downDecode float64
		)
		if s == nil {
			reply = c.GetEmbeddingsAnswerRPC(encryptedQuery, connectAddr)
			embCall = codec.lastCall
		} else {
			encrypted, u, ue, ud := transfer(encryptedQuery)
			up, upEncode, upDecode = u, ue, ud
			srvStart := time.Now()
			var answer pir.Answer[matrix.Elem64]
			if err := s.GetEmbeddingsAnswer(encrypted, &answer); err != nil {
				panic(err)
			}
			server = time.Since(srvStart).Seconds()
			reply, down, downEncode, downDecode = transfer(&answer)
		}
		phase = time.Now()
		decrypted := c.ReconstructEmbeddingsWithinCluster(reply, target)
		clientReconstruct := time.Since(phase).Seconds()
		elapsed := time.Since(start).Seconds()

		count := exp.offsets[target+1] - exp.offsets[target]
		// Client-local score sort after decryption (client.go: SmoothResults +
		// SortByScores), keeping the top 100 rows of the cluster.
		phase = time.Now()
		order := utils.SortByScores(embeddings.SmoothResults(decrypted, p))
		top := topWithinCluster(order, count, 100)
		clientSort := time.Since(phase).Seconds()
		record["client_sort_seconds"], record["top100"] = clientSort, top
		topScores := make([]int, len(top))
		for j, row := range top {
			topScores[j] = embeddings.SmoothResult(decrypted[row], p)
		}
		record["top100_scores"] = topScores
		record["client_e2e_seconds"] = clientRoute + clientProject + elapsed + clientSort

		// Verify every score in the selected cluster, outside the measured path.
		if uint64(len(decrypted)) < count {
			panic("truncated cluster reply")
		}
		for j := uint64(0); j < count; j++ {
			expected := 0
			for z := uint64(0); z < exp.d; z++ {
				expected += int(query[z]) * int(exp.docs[(exp.offsets[target]+j)*exp.d+z])
			}
			got := embeddings.SmoothResult(decrypted[j], p)
			if got != expected {
				panic(fmt.Sprintf("decryption mismatch query=%d row=%d got=%d expected=%d", i, j, got, expected))
			}
		}

		maps.Copy(record, map[string]any{
			"kind": "query", "query_index": i, "warmup": i < warmups, "cluster": target,
			"roundtrip_seconds": elapsed, "client_query_seconds": clientQuery,
			"client_reconstruct_seconds": clientReconstruct, "token_seconds": offline,
			"token_client_query_seconds": tokenClientQuery, "token_client_apply_seconds": tokenClientApply,
			"pinned_threads": pl.pinned, "verified_scores": count,
		})
		if s == nil {
			clientSRNS := embCall.RecvEndNS - embCall.SendStartNS
			maps.Copy(record, map[string]any{
				"role": "client", "transport": "tcp",
				"upload_bytes": embCall.LogicalUpBytes, "download_bytes": embCall.LogicalDownBytes,
				"logical_upload_bytes": embCall.LogicalUpBytes, "logical_download_bytes": embCall.LogicalDownBytes,
				"wire_upload_bytes": embCall.WireUpBytes, "wire_download_bytes": embCall.WireDownBytes,
				"send_start_ns": embCall.SendStartNS, "send_end_ns": embCall.SendEndNS,
				"recv_start_ns": embCall.RecvStartNS, "recv_end_ns": embCall.RecvEndNS,
				"client_send_to_receive_ms":      float64(clientSRNS) / 1e6,
				"client_send_to_receive_seconds": float64(clientSRNS) / 1e9,
				"request_encode_seconds":         embCall.EncodeSeconds,
				"response_decode_seconds":        embCall.DecodeSeconds,
				"token_upload_bytes":             tokCall.LogicalUpBytes, "token_download_bytes": tokCall.LogicalDownBytes,
				"token_wire_upload_bytes": tokCall.WireUpBytes, "token_wire_download_bytes": tokCall.WireDownBytes,
				"token_send_start_ns": tokCall.SendStartNS, "token_send_end_ns": tokCall.SendEndNS,
				"token_recv_start_ns": tokCall.RecvStartNS, "token_recv_end_ns": tokCall.RecvEndNS,
				"token_request_encode_seconds":  tokCall.EncodeSeconds,
				"token_response_decode_seconds": tokCall.DecodeSeconds,
			})
		} else {
			maps.Copy(record, map[string]any{
				"server_seconds": server, "upload_bytes": up, "download_bytes": down,
				"request_encode_seconds": upEncode, "request_decode_seconds": upDecode,
				"response_encode_seconds": downEncode, "response_decode_seconds": downDecode,
				"token_server_seconds": offServer, "token_upload_bytes": offUp, "token_download_bytes": offDown,
				"token_request_encode_seconds": offUpEncode, "token_request_decode_seconds": offUpDecode,
				"token_response_encode_seconds": offDownEncode, "token_response_decode_seconds": offDownDecode,
				"token_server_cpu_seconds": offServerCPU, "token_placement_switch_seconds": offSwitch,
			})
		}
		emit(record)
		fmt.Printf("tiptoe query=%d warmup=%v online=%.6fs token=%.6fs verified=%d\n", i, i < warmups, elapsed, offline, count)
	}
}

func runClient(exp *exportedInput, hintMB uint64, warmups, onlineCPU int, pl *placement, connectAddr, outPath string) {
	if err := pl.toOnline(); err != nil {
		panic(err)
	}
	conn, err := net.Dial("tcp", connectAddr)
	if err != nil {
		panic(err)
	}
	if tcpConn, ok := conn.(*net.TCPConn); ok {
		_ = tcpConn.SetNoDelay(true)
	}
	codec := newTimedClientCodec(conn)
	rc := rpc.NewClientWithCodec(codec)

	c := protocol.NewClient(true)
	defer c.Free()
	c.SetRPCClient(rc)
	defer c.CloseRPC()

	phase := time.Now()
	h := c.FetchHint(connectAddr)
	c.Setup(h)
	clientSetup := time.Since(phase).Seconds()
	hintCall := codec.lastCall

	emit, closeOut := openEmitter(outPath)
	defer closeOut()

	setupRec := baseSetupRecord(exp, hintMB, warmups, onlineCPU, pl.pinned, h, "gob over net/rpc TCP")
	maps.Copy(setupRec, map[string]any{
		"role": "client", "transport": "tcp",
		"client_setup_seconds":   clientSetup,
		"client_hint_bytes":      hintCall.LogicalDownBytes,
		"client_hint_wire_bytes": hintCall.WireDownBytes,
	})
	emit(setupRec)

	runQueryLoop(exp, c, h.EmbeddingsHint.Info.P(), warmups, pl, emit, connectAddr, codec, nil, nil)
}

func main() {
	input := flag.String("input", "", "exported corpus and queries")
	output := flag.String("out", "", "JSONL output")
	logFlag := flag.String("log", "", "JSONL output (alias for -out)")
	hintMB := flag.Uint64("hint-mb", 500, "upstream text default hint size")
	warmups := flag.Int("warmups", 3, "warmup queries")
	onlineCPU := flag.Int("online-cpu", -1, "pin every thread here before online timers (-1: inherit affinity)")
	prepThreads := flag.Int("prep-threads", 1, "threads for offline server work (preprocessing, token server)")
	prepCPUs := flag.String("prep-cpus", "", "CPU list for offline server work; exactly -prep-threads CPUs")
	mode := flag.String("mode", "in-process", "execution mode: in-process, server, or client")
	listenAddr := flag.String("listen", "", "TCP listen address for -mode server")
	connectAddr := flag.String("connect", "", "TCP connect address for -mode client")
	flag.Parse()

	if *output == "" && *logFlag != "" {
		*output = *logFlag
	}
	pl, err := newPlacement(*onlineCPU, *prepThreads, *prepCPUs)
	if err != nil {
		panic(err)
	}
	runtime.GOMAXPROCS(1)
	exp := loadExport(*input)

	switch *mode {
	case "server":
		runServer(exp, *hintMB, *warmups, *onlineCPU, *prepThreads, pl, *listenAddr, *output)
		return
	case "client":
		runClient(exp, *hintMB, *warmups, *onlineCPU, pl, *connectAddr, *output)
		return
	}

	s, h, _, start, serverPreprocess := preprocessServer(exp, *hintMB, pl)
	phase := time.Now()
	hs := underhood.NewServerHintOnly(&h.EmbeddingsHint.Hint)
	defer hs.Free()
	hintServerSetup := time.Since(phase).Seconds()
	if err := pl.toOnline(); err != nil {
		panic(err)
	}
	phase = time.Now()
	c := protocol.NewClient(false)
	c.Setup(&h)
	defer c.Free()
	clientSetup := time.Since(phase).Seconds()
	setup := time.Since(start).Seconds()

	emit, closeOut := openEmitter(*output)
	defer closeOut()

	setupRec := serverSetupRecord(exp, *hintMB, *warmups, *onlineCPU, *prepThreads, pl, &h, setup, serverPreprocess, hintServerSetup, "gob payloads; excludes RPC/TCP/TLS framing")
	setupRec["client_setup_seconds"] = clientSetup
	emit(setupRec)

	runQueryLoop(exp, c, h.EmbeddingsHint.Info.P(), *warmups, pl, emit, "", nil, s, hs)
}
