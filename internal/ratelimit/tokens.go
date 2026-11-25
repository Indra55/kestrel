package ratelimit

import (
	"bytes"
	"encoding/json"
)

// EstimateTokens performs a fast, allocation-free BPE-style token count
// approximation on ingress without invoking a full tokenizer.
//
// Heuristic:
//   - ASCII alphanumeric runs are counted in ~4-char subword pieces (matching
//     typical cl100k_base / o200k_base English & identifier fertility).
//   - Non-whitespace ASCII punctuation/symbols each contribute ~1 token
//     (collapsed in pairs for common multi-char operators/JSON tokens).
//   - Multi-byte UTF-8 runes (CJK, emoji, etc.) contribute 1 token per rune.
func EstimateTokens(prompt []byte) int64 {
	if len(prompt) == 0 {
		return 0
	}

	var tokens int64
	var wordRun int
	var punctRun int

	flushWord := func() {
		if wordRun > 0 {
			tokens += int64((wordRun + 3) / 4)
			wordRun = 0
		}
	}
	flushPunct := func() {
		if punctRun > 0 {
			tokens += int64((punctRun + 1) / 2)
			punctRun = 0
		}
	}

	for i := 0; i < len(prompt); i++ {
		b := prompt[i]
		if b < 0x80 {
			switch {
			case (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_':
				flushPunct()
				wordRun++
			case b == ' ' || b == '\t' || b == '\n' || b == '\r':
				flushWord()
				flushPunct()
			default:
				flushWord()
				punctRun++
			}
			continue
		}

		// UTF-8 leading byte (not a continuation byte 10xxxxxx).
		if b&0xC0 != 0x80 {
			flushWord()
			flushPunct()
			tokens++
		}
	}

	flushWord()
	flushPunct()

	if tokens == 0 {
		return 1
	}
	return tokens
}

type usageEnvelope struct {
	Usage *struct {
		PromptTokens     int64 `json:"prompt_tokens"`
		CompletionTokens int64 `json:"completion_tokens"`
		TotalTokens      int64 `json:"total_tokens"`
	} `json:"usage"`
}

// ExtractUsageTotalTokens inspects a JSON response or SSE data payload for an
// OpenAI-compatible usage.total_tokens field (falling back to prompt+completion
// tokens if total_tokens is omitted).
func ExtractUsageTotalTokens(payload []byte) (int64, bool) {
	if len(payload) == 0 || !bytes.Contains(payload, []byte(`"usage"`)) {
		return 0, false
	}

	var env usageEnvelope
	if err := json.Unmarshal(payload, &env); err != nil || env.Usage == nil {
		return 0, false
	}
	if env.Usage.TotalTokens > 0 {
		return env.Usage.TotalTokens, true
	}
	sum := env.Usage.PromptTokens + env.Usage.CompletionTokens
	if sum > 0 {
		return sum, true
	}
	return 0, false
}
