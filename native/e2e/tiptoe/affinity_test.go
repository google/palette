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
    "reflect"
    "testing"
)

func TestParseCPUs(t *testing.T) {
    got, err := parseCPUs("1,3-5, 9")
    if err != nil || !reflect.DeepEqual(got, []int{1, 3, 4, 5, 9}) { t.Fatalf("got %v %v", got, err) }
    if got, err := parseCPUs(""); err != nil || got != nil { t.Fatalf("empty: %v %v", got, err) }
    for _, bad := range []string{"a", "5-3", "1,1", "-1", "2000"} {
        if _, err := parseCPUs(bad); err == nil { t.Fatalf("accepted %q", bad) }
    }
}

func TestPlacementValidation(t *testing.T) {
    if p, err := newPlacement(-1, 1, ""); err != nil || p.online != -1 { t.Fatalf("default: %v", err) }
    // Preparation and online phases are sequential, so the online CPU may also prepare.
    if p, err := newPlacement(1, 2, "1,3"); err != nil || p.online != 1 || !reflect.DeepEqual(p.prep, []int{1, 3}) { t.Fatalf("shared online CPU: %v", err) }
    for _, c := range []struct{ online, threads int; prep string }{
        {-1, 2, "3,4"}, {1, 2, "3"}, {1, 1, "3"}, {1, 0, ""},
    } {
        if _, err := newPlacement(c.online, c.threads, c.prep); err == nil { t.Fatalf("accepted %+v", c) }
    }
}

// Pin every thread to one allowed CPU, check each thread's mask, then widen back.
func TestPinProcessCoversEveryThread(t *testing.T) {
    original, err := threadAffinity(0)
    if err != nil { t.Fatal(err) }
    allowed := original.cpus()
    defer func() { if _, err := pinProcess(allowed); err != nil { t.Fatal(err) } }()
    target := allowed[len(allowed)-1]
    n, err := pinProcess([]int{target})
    if err != nil || n < 1 { t.Fatalf("pin: %d %v", n, err) }
    tids, err := threadIDs()
    if err != nil { t.Fatal(err) }
    for _, tid := range tids {
        m, err := threadAffinity(tid)
        if err != nil { continue } // exited
        if !reflect.DeepEqual(m.cpus(), []int{target}) { t.Fatalf("thread %d allowed on %v", tid, m.cpus()) }
    }
    start := processCPUSeconds()
    x := 0
    for i := 0; i < 20000000; i++ { x += i % 7 }
    if processCPUSeconds() <= start || x < 0 { t.Fatal("process CPU clock did not advance") }
}
