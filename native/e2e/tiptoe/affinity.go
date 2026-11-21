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

// CPU placement for the timing harness: offline server work (one-time
// preprocessing and the per-query token server) may use preparation CPUs, while
// every online timer runs with GOMAXPROCS(1) and all OS threads of the process
// pinned to the single online CPU. The two phases never overlap, so the online
// CPU may also be a preparation CPU. Threads are pinned individually
// (sched_setaffinity per TID) because cgo calls and the Go runtime run on OS
// threads that GOMAXPROCS does not bound.

import (
    "fmt"
    "os"
    "runtime"
    "sort"
    "strconv"
    "strings"
    "syscall"
    "unsafe"
)

const maxCPUs = 1024

type cpuMask [maxCPUs / 64]uint64

// parseCPUs reads a Linux CPU list such as "1,3-5"; empty means none.
func parseCPUs(s string) ([]int, error) {
    var cpus []int
    seen := map[int]bool{}
    for _, part := range strings.Split(s, ",") {
        part = strings.TrimSpace(part)
        if part == "" { continue }
        first, last, isRange := strings.Cut(part, "-")
        lo, err := strconv.Atoi(first); if err != nil { return nil, fmt.Errorf("invalid CPU list %q", s) }
        hi := lo
        if isRange { if hi, err = strconv.Atoi(last); err != nil { return nil, fmt.Errorf("invalid CPU list %q", s) } }
        if lo < 0 || hi < lo || hi >= maxCPUs { return nil, fmt.Errorf("invalid CPU range %q", part) }
        for c := lo; c <= hi; c++ {
            if seen[c] { return nil, fmt.Errorf("repeated CPU %d", c) }
            seen[c] = true
            cpus = append(cpus, c)
        }
    }
    return cpus, nil
}

func maskOf(cpus []int) (cpuMask, error) {
    var m cpuMask
    if len(cpus) == 0 { return m, fmt.Errorf("empty CPU set") }
    for _, c := range cpus {
        if c < 0 || c >= maxCPUs { return m, fmt.Errorf("CPU %d out of range", c) }
        m[c/64] |= 1 << (uint(c) % 64)
    }
    return m, nil
}

func (m cpuMask) cpus() []int {
    var out []int
    for c := 0; c < maxCPUs; c++ { if m[c/64]&(1<<(uint(c)%64)) != 0 { out = append(out, c) } }
    return out
}

// tid 0 means the calling thread.
func setThreadAffinity(tid int, m *cpuMask) error {
    _, _, errno := syscall.RawSyscall(syscall.SYS_SCHED_SETAFFINITY, uintptr(tid), unsafe.Sizeof(*m), uintptr(unsafe.Pointer(m)))
    if errno != 0 { return errno }
    return nil
}

func threadAffinity(tid int) (cpuMask, error) {
    var m cpuMask
    _, _, errno := syscall.RawSyscall(syscall.SYS_SCHED_GETAFFINITY, uintptr(tid), unsafe.Sizeof(m), uintptr(unsafe.Pointer(&m)))
    if errno != 0 { return m, errno }
    return m, nil
}

func threadIDs() ([]int, error) {
    entries, err := os.ReadDir("/proc/self/task")
    if err != nil { return nil, err }
    tids := make([]int, 0, len(entries))
    for _, e := range entries {
        if tid, err := strconv.Atoi(e.Name()); err == nil { tids = append(tids, tid) }
    }
    sort.Ints(tids)
    return tids, nil
}

func cpusAllowedList() string {
    data, err := os.ReadFile("/proc/self/status")
    if err != nil {
        return "unknown"
    }
    for _, line := range strings.Split(string(data), "\n") {
        if rest, ok := strings.CutPrefix(line, "Cpus_allowed_list:"); ok {
            return strings.TrimSpace(rest)
        }
    }
    return "unknown"
}

// pinProcess pins every OS thread of the process to cpus and returns the number
// of threads pinned. A thread created during a pass inherits its creator's old
// mask, so passes repeat until one finds no thread it had not already pinned.
func pinProcess(cpus []int) (int, error) {
    m, err := maskOf(cpus)
    if err != nil { return 0, err }
    pinned := map[int]bool{}
    for pass := 0; pass < 16; pass++ {
        tids, err := threadIDs()
        if err != nil { return 0, err }
        fresh := false
        for _, tid := range tids {
            if err := setThreadAffinity(tid, &m); err != nil {
                if err == syscall.ESRCH { continue } // thread exited meanwhile
                return 0, fmt.Errorf("sched_setaffinity(%d): %w (cpus=%v, Cpus_allowed_list=%s)", tid, err, cpus, cpusAllowedList())
            }
            if !pinned[tid] { pinned[tid] = true; fresh = true }
        }
        if !fresh { return len(tids), nil }
    }
    return 0, fmt.Errorf("threads kept appearing while pinning")
}

// processCPUSeconds is the CPU time of all threads of the process.
func processCPUSeconds() float64 {
    var ts syscall.Timespec
    const clockProcessCPUTimeID = 2
    if _, _, errno := syscall.RawSyscall(syscall.SYS_CLOCK_GETTIME, clockProcessCPUTimeID, uintptr(unsafe.Pointer(&ts)), 0); errno != 0 {
        panic(errno)
    }
    return float64(ts.Sec) + float64(ts.Nsec)/1e9
}

// placement switches between the online CPU and the preparation CPUs. With
// online < 0 nothing is pinned (the caller's affinity applies) and only
// GOMAXPROCS(1) is set, as before -prep-threads existed. Without preparation
// CPUs, offline work stays on the online CPU with GOMAXPROCS(1).
type placement struct {
    online  int
    prep    []int
    threads int
    pinned  int // threads pinned by the last switch
}

func newPlacement(online, threads int, prepList string) (*placement, error) {
    prep, err := parseCPUs(prepList)
    if err != nil { return nil, err }
    switch {
    case threads < 1:
        return nil, fmt.Errorf("-prep-threads must be positive")
    case threads == 1 && len(prep) > 0:
        return nil, fmt.Errorf("-prep-cpus requires -prep-threads > 1")
    case threads > 1 && (online < 0 || len(prep) != threads):
        return nil, fmt.Errorf("-prep-threads %d needs -online-cpu and exactly %d -prep-cpus", threads, threads)
    }
    return &placement{online: online, prep: prep, threads: threads}, nil
}

// toOnline must precede every online timer.
func (p *placement) toOnline() error {
    runtime.GOMAXPROCS(1)
    if p.online < 0 { return nil }
    n, err := pinProcess([]int{p.online})
    p.pinned = n
    return err
}

// toPrep widens the process to the preparation CPUs for offline server work.
func (p *placement) toPrep() error {
    if len(p.prep) == 0 { return p.toOnline() }
    n, err := pinProcess(p.prep)
    p.pinned = n
    runtime.GOMAXPROCS(p.threads)
    return err
}
