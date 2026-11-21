package router

import (
	"bytes"
	"encoding/json"
)

// RequestInfo holds lightweight metadata parsed from an OpenAI-compatible
// /v1/chat/completions or /v1/completions JSON body without modifying the raw body.
type RequestInfo struct {
	Prompt    []byte
	Stream    bool
	Model     string
	MaxTokens int
}

type openAIRequest struct {
	Model               string          `json:"model"`
	Stream              bool            `json:"stream"`
	MaxTokens           int             `json:"max_tokens"`
	MaxCompletionTokens int             `json:"max_completion_tokens"`
	Prompt              json.RawMessage `json:"prompt"`
	Messages            []chatMessage   `json:"messages"`
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type contentPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// ExtractRequestInfo parses the prompt text (messages[].content for chat
// completions, or prompt for text completions) along with stream/model hints,
// leaving rawBody untouched for upstream forwarding.
func ExtractRequestInfo(rawBody []byte) RequestInfo {
	if len(rawBody) == 0 {
		return RequestInfo{}
	}

	var req openAIRequest
	if err := json.Unmarshal(rawBody, &req); err != nil {
		return RequestInfo{}
	}

	maxTok := req.MaxTokens
	if req.MaxCompletionTokens > maxTok {
		maxTok = req.MaxCompletionTokens
	}

	info := RequestInfo{
		Stream:    req.Stream,
		Model:     req.Model,
		MaxTokens: maxTok,
	}

	var buf bytes.Buffer
	// Pre-size conservatively based on rawBody length to avoid repeated growth.
	buf.Grow(len(rawBody))

	if len(req.Messages) > 0 {
		for i, m := range req.Messages {
			if i > 0 {
				buf.WriteByte('\n')
			}
			if m.Role != "" {
				buf.WriteString(m.Role)
				buf.WriteString(": ")
			}
			appendMessageContent(&buf, m.Content)
		}
		info.Prompt = buf.Bytes()
		return info
	}

	if len(req.Prompt) > 0 {
		appendPromptField(&buf, req.Prompt)
		info.Prompt = buf.Bytes()
	}
	return info
}

// ExtractPrompt returns only the extracted prompt bytes from rawBody without
// modifying rawBody.
func ExtractPrompt(rawBody []byte) []byte {
	return ExtractRequestInfo(rawBody).Prompt
}

func appendMessageContent(buf *bytes.Buffer, raw json.RawMessage) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return
	}
	switch trimmed[0] {
	case '"':
		var s string
		if err := json.Unmarshal(trimmed, &s); err == nil {
			buf.WriteString(s)
		}
	case '[':
		var parts []contentPart
		if err := json.Unmarshal(trimmed, &parts); err == nil {
			for _, p := range parts {
				if p.Text != "" {
					buf.WriteString(p.Text)
				}
			}
		}
	}
}

func appendPromptField(buf *bytes.Buffer, raw json.RawMessage) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return
	}
	switch trimmed[0] {
	case '"':
		var s string
		if err := json.Unmarshal(trimmed, &s); err == nil {
			buf.WriteString(s)
		}
	case '[':
		var list []string
		if err := json.Unmarshal(trimmed, &list); err == nil {
			for i, s := range list {
				if i > 0 {
					buf.WriteByte('\n')
				}
				buf.WriteString(s)
			}
		}
	}
}
