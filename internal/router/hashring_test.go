package router

import (
	"errors"
	"fmt"
	"math"
	"testing"
)

func TestHashRingDistributionAndConsistency(t *testing.T) {
	nodes := []RingNode{
		{ID: "vllm-1", Weight: 1},
		{ID: "vllm-2", Weight: 1},
		{ID: "vllm-3", Weight: 1},
	}
	ring := NewHashRing(150, 1.25, nodes)

	healthyState := func(id string) NodeState {
		return NodeState{Healthy: true, Load: 0, MaxInFlight: 100}
	}

	const totalKeys = 3000
	counts := map[string]int{}
	before := make([]string, totalKeys)

	for i := 0; i < totalKeys; i++ {
		key := []byte(fmt.Sprintf("prompt-prefix-key-%06d", i))
		id, err := ring.Pick(key, healthyState)
		if err != nil {
			t.Fatalf("Pick failed: %v", err)
		}
		counts[id]++
		before[i] = id
	}

	// Each of 3 equal-weight nodes should get roughly 1000 keys (within ±20%).
	for _, n := range nodes {
		if counts[n.ID] < 800 || counts[n.ID] > 1200 {
			t.Fatalf("skewed distribution for %s: %d / %d", n.ID, counts[n.ID], totalKeys)
		}
	}

	// Add a 4th node: consistent hashing should move roughly ~25% of keys,
	// leaving the vast majority pinned to their original node.
	ring.Add(RingNode{ID: "vllm-4", Weight: 1})
	moved := 0
	for i := 0; i < totalKeys; i++ {
		key := []byte(fmt.Sprintf("prompt-prefix-key-%06d", i))
		id, err := ring.Pick(key, healthyState)
		if err != nil {
			t.Fatalf("Pick after Add failed: %v", err)
		}
		if id != before[i] {
			moved++
		}
	}
	moveRatio := float64(moved) / float64(totalKeys)
	if moveRatio < 0.15 || moveRatio > 0.38 {
		t.Fatalf("unexpected key movement ratio after adding 4th node: %.3f (want ~0.25)", moveRatio)
	}
}

func TestHashRingBoundedLoadsHotKeySpillover(t *testing.T) {
	nodes := []RingNode{
		{ID: "n1", Weight: 1},
		{ID: "n2", Weight: 1},
		{ID: "n3", Weight: 1},
	}
	const loadFactor = 1.25
	ring := NewHashRing(150, loadFactor, nodes)

	loads := map[string]int64{"n1": 0, "n2": 0, "n3": 0}
	hotKey := []byte("identical-hot-system-prompt-key")

	// Send 30 concurrent requests for the exact same key!
	// Without bounded loads all 30 would pile onto one node.
	// With bounded loads c=1.25, no node may exceed ceil(1.25 * (30/3)) = 13.
	const totalReqs = 30
	for i := 0; i < totalReqs; i++ {
		id, err := ring.Pick(hotKey, func(nodeID string) NodeState {
			return NodeState{
				Healthy:     true,
				Load:        loads[nodeID],
				MaxInFlight: 100,
			}
		})
		if err != nil {
			t.Fatalf("Pick[%d] failed: %v", i, err)
		}
		loads[id]++
	}

	maxAllowed := int64(math.Ceil(loadFactor * (float64(totalReqs) / 3.0)))
	for id, l := range loads {
		if l == 0 {
			t.Fatalf("expected bounded loads to spill hot key across all nodes, got %+v", loads)
		}
		if l > maxAllowed {
			t.Fatalf("node %s load=%d exceeded bounded load cap %d (loads=%+v)", id, l, maxAllowed, loads)
		}
	}
}

func TestHashRingUnhealthyAndSaturatedErrors(t *testing.T) {
	ring := NewHashRing(50, 1.25, []RingNode{
		{ID: "a", Weight: 1},
		{ID: "b", Weight: 1},
	})

	// All unhealthy -> ErrNoHealthyBackend
	_, err := ring.Pick([]byte("k"), func(id string) NodeState {
		return NodeState{Healthy: false, Load: 0, MaxInFlight: 10}
	})
	if !errors.Is(err, ErrNoHealthyBackend) {
		t.Fatalf("err = %v, want ErrNoHealthyBackend", err)
	}

	// Healthy but all saturated -> ErrAllBackendsSaturated
	_, err = ring.Pick([]byte("k"), func(id string) NodeState {
		return NodeState{Healthy: true, Load: 10, MaxInFlight: 10}
	})
	if !errors.Is(err, ErrAllBackendsSaturated) {
		t.Fatalf("err = %v, want ErrAllBackendsSaturated", err)
	}

	// One healthy & unsaturated -> always picks it
	id, err := ring.Pick([]byte("k"), func(id string) NodeState {
		if id == "b" {
			return NodeState{Healthy: true, Load: 2, MaxInFlight: 10}
		}
		return NodeState{Healthy: false, Load: 0, MaxInFlight: 10}
	})
	if err != nil || id != "b" {
		t.Fatalf("got (%q, %v), want (\"b\", nil)", id, err)
	}
}
