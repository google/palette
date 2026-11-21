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
	"bufio"
	"bytes"
	"encoding/gob"
	"io"
	"net/rpc"
	"time"
)

var processEpoch = time.Now()

func monotonicNS() int64 {
	return time.Since(processEpoch).Nanoseconds()
}

func maxInt64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}

type connReadTracker struct {
	r         io.Reader
	firstNS   int64
	lastNS    int64
	wireBytes int
}

func (t *connReadTracker) Read(p []byte) (int, error) {
	n, err := t.r.Read(p)
	if n > 0 {
		now := monotonicNS()
		if t.firstNS == 0 {
			t.firstNS = now
		}
		t.lastNS = now
		t.wireBytes += n
	}
	return n, err
}

func (t *connReadTracker) reset() {
	t.firstNS, t.lastNS, t.wireBytes = 0, 0, 0
}

type byteCountingReader struct {
	br       *bufio.Reader
	consumed int
}

func newByteCountingReader(r io.Reader) *byteCountingReader {
	return &byteCountingReader{br: bufio.NewReaderSize(r, 65536)}
}

func (b *byteCountingReader) Read(p []byte) (int, error) {
	n, err := b.br.Read(p)
	b.consumed += n
	return n, err
}

func (b *byteCountingReader) ReadByte() (byte, error) {
	c, err := b.br.ReadByte()
	if err == nil {
		b.consumed++
	}
	return c, err
}

type rpcCallMetrics struct {
	Method           string
	SendStartNS      int64
	SendEndNS        int64
	RecvStartNS      int64
	RecvEndNS        int64
	EncodeSeconds    float64
	DecodeSeconds    float64
	WireUpBytes      int
	WireDownBytes    int
	LogicalUpBytes   int
	LogicalDownBytes int
}

type timedGobStream struct {
	rwc      io.ReadWriteCloser
	tracker  *connReadTracker
	counter  *byteCountingReader
	dec      *gob.Decoder
	stageBuf bytes.Buffer
	enc      *gob.Encoder
}

func (s *timedGobStream) init(rwc io.ReadWriteCloser) {
	s.rwc = rwc
	s.tracker = &connReadTracker{r: rwc}
	s.counter = newByteCountingReader(s.tracker)
	s.dec = gob.NewDecoder(s.counter)
	s.enc = gob.NewEncoder(&s.stageBuf)
}

func (s *timedGobStream) resetRead() {
	s.tracker.reset()
	s.counter.consumed = 0
}

func (s *timedGobStream) writeMessage(hdr, body any) (sendStart, sendEnd int64, encodeSec float64, wireBytes, logicalBytes int, err error) {
	s.stageBuf.Reset()
	if err := s.enc.Encode(hdr); err != nil {
		return 0, 0, 0, 0, 0, err
	}
	hdrLen := s.stageBuf.Len()
	tEnc := time.Now()
	if err := s.enc.Encode(body); err != nil {
		return 0, 0, 0, 0, 0, err
	}
	encodeSec = time.Since(tEnc).Seconds()
	logicalBytes = s.stageBuf.Len() - hdrLen
	sendStart = monotonicNS()
	wireBytes, err = s.rwc.Write(s.stageBuf.Bytes())
	sendEnd = monotonicNS()
	return sendStart, sendEnd, encodeSec, wireBytes, logicalBytes, err
}

func (s *timedGobStream) readBody(body any, hdrBytes int) (recvStart, recvEnd int64, decodeSec float64, wireBytes, logicalBytes int, err error) {
	bodyStart := monotonicNS()
	err = s.dec.Decode(body)
	decodeEnd := monotonicNS()
	recvStart, recvEnd = s.tracker.firstNS, s.tracker.lastNS
	if recvStart == 0 {
		recvStart, recvEnd = bodyStart, bodyStart
	}
	decodeStart := maxInt64(recvEnd, bodyStart)
	decodeSec = float64(maxInt64(decodeEnd-decodeStart, 0)) / 1e9
	wireBytes = s.tracker.wireBytes
	logicalBytes = s.counter.consumed - hdrBytes
	s.resetRead()
	return recvStart, recvEnd, decodeSec, wireBytes, logicalBytes, err
}

func (s *timedGobStream) Close() error { return s.rwc.Close() }

type timedClientCodec struct {
	timedGobStream
	active   rpcCallMetrics
	hdrDown  int
	lastCall rpcCallMetrics
}

func newTimedClientCodec(rwc io.ReadWriteCloser) *timedClientCodec {
	c := new(timedClientCodec)
	c.init(rwc)
	return c
}

func (c *timedClientCodec) WriteRequest(r *rpc.Request, body any) error {
	c.resetRead()
	sendStart, sendEnd, encodeSec, wireUp, bodyLen, err := c.writeMessage(r, body)
	c.active = rpcCallMetrics{
		Method:         r.ServiceMethod,
		SendStartNS:    sendStart,
		SendEndNS:      sendEnd,
		EncodeSeconds:  encodeSec,
		WireUpBytes:    wireUp,
		LogicalUpBytes: bodyLen,
	}
	return err
}

func (c *timedClientCodec) ReadResponseHeader(r *rpc.Response) error {
	err := c.dec.Decode(r)
	c.hdrDown = c.counter.consumed
	return err
}

func (c *timedClientCodec) ReadResponseBody(body any) error {
	recvStart, recvEnd, decodeSec, wireDown, logicalDown, err := c.readBody(body, c.hdrDown)
	c.active.RecvStartNS, c.active.RecvEndNS = recvStart, recvEnd
	c.active.DecodeSeconds = decodeSec
	c.active.WireDownBytes, c.active.LogicalDownBytes = wireDown, logicalDown
	c.lastCall = c.active
	return err
}

type timedServerCodec struct {
	timedGobStream
	turnCh     chan struct{}
	curMethod  string
	hdrUp      int
	activeReq  rpcCallMetrics
	onComplete func(rpcCallMetrics)
}

func newTimedServerCodec(rwc io.ReadWriteCloser, onComplete func(rpcCallMetrics)) *timedServerCodec {
	turnCh := make(chan struct{}, 1)
	turnCh <- struct{}{}
	s := &timedServerCodec{turnCh: turnCh, onComplete: onComplete}
	s.init(rwc)
	return s
}

func (s *timedServerCodec) ReadRequestHeader(r *rpc.Request) error {
	<-s.turnCh
	s.resetRead()
	if err := s.dec.Decode(r); err != nil {
		s.turnCh <- struct{}{}
		return err
	}
	s.curMethod, s.hdrUp = r.ServiceMethod, s.counter.consumed
	return nil
}

func (s *timedServerCodec) ReadRequestBody(body any) error {
	recvStart, recvEnd, decodeSec, wireUp, logicalUp, err := s.readBody(body, s.hdrUp)
	s.activeReq = rpcCallMetrics{
		Method:         s.curMethod,
		RecvStartNS:    recvStart,
		RecvEndNS:      recvEnd,
		DecodeSeconds:  decodeSec,
		WireUpBytes:    wireUp,
		LogicalUpBytes: logicalUp,
	}
	return err
}

func (s *timedServerCodec) WriteResponse(r *rpc.Response, body any) error {
	defer func() { s.turnCh <- struct{}{} }()
	call := s.activeReq
	sendStart, sendEnd, encodeSec, wireDown, bodyDown, err := s.writeMessage(r, body)
	call.EncodeSeconds = encodeSec
	call.SendStartNS, call.SendEndNS = sendStart, sendEnd
	call.WireDownBytes, call.LogicalDownBytes = wireDown, bodyDown
	if err == nil && s.onComplete != nil {
		s.onComplete(call)
	}
	return err
}
