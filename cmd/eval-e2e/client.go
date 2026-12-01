// Command eval-e2e runs a complete end-to-end evaluation against a live
// wombatd: real model, real Postgres-backed store, real HTTP service,
// real tools, approvals, timers, a pod restart, and an LLM judge.
//
// It is intentionally a standalone stdlib-only program: it talks to
// wombatd over HTTP, to Ollama over its OpenAI-compatible API, and to
// the Kubernetes API over HTTPS with the in-cluster ServiceAccount. It
// never imports the wombat harness itself, so the thing under test and
// the thing doing the testing cannot share a bug by construction.
//
// Usage (in cluster; env comes from the CronJob):
//
//	WOMBATD_TOKEN=... ./eval-e2e --models gemma4:31b,qwen3:32b
//
// Usage (local, against a wombatd on localhost):
//
//	./eval-e2e --base-url http://localhost:8080 \
//	  --ollama-base-url http://localhost:11434/v1 \
//	  --models gemma4:31b --tasks file-compile --restart=false
//
// Exit code: 1 only when a phase itself fails (health, session creation,
// judge unavailable, restart check). An episode that fails its rules or
// the judge is data, not a failure: it is reported and the run exits 0.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Config is everything the runner needs, from flags and environment.
type Config struct {
	BaseURL        string
	Token          string
	OllamaBaseURL  string
	Models         []string
	JudgeModel     string
	Tasks          []string
	RunID          string
	Output         string
	SessionTimeout time.Duration
	TimerSeconds   int
	DoRestart      bool
	// FullAccess, when true, asks for permission "full" when a session
	// is created, so no call waits for a human decision. It is opt-in:
	// the default (false) leaves the server default in place, and a
	// server that does not offer Full Access refuses the request.
	FullAccess   bool
	Namespace    string
	JudgeTimeout time.Duration
	HTTPClient   *http.Client
}

func (c *Config) httpClient() *http.Client {
	if c.HTTPClient != nil {
		return c.HTTPClient
	}
	return &http.Client{Timeout: 60 * time.Second}
}

// sessionInfo is the subset of GET /api/sessions/{id} the runner needs.
type sessionInfo struct {
	ID      string `json:"id"`
	State   string `json:"state"`
	Turns   int    `json:"turns"`
	Outcome string `json:"outcome"`
	Answer  string `json:"answer"`
	Spend   struct {
		InputTokens  int     `json:"input_tokens"`
		OutputTokens int     `json:"output_tokens"`
		Calls        int     `json:"calls"`
		ElapsedSec   float64 `json:"elapsed_sec"`
	} `json:"spend"`
}

type outboxMessage struct {
	ID        int64  `json:"id"`
	SessionID string `json:"session_id"`
	Kind      string `json:"kind"`
	Text      string `json:"text"`
	Status    string `json:"status"`
}

type approval struct {
	UseID  string          `json:"use_id"`
	Tool   string          `json:"tool"`
	Reason string          `json:"reason"`
	Input  json.RawMessage `json:"input"`
}

// wombatClient talks to wombatd's HTTP API.
type wombatClient struct {
	cfg *Config
}

func (w *wombatClient) do(ctx context.Context, method, path string, body any) (int, []byte, error) {
	var rdr io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return 0, nil, err
		}
		rdr = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimSuffix(w.cfg.BaseURL, "/")+path, rdr)
	if err != nil {
		return 0, nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if w.cfg.Token != "" {
		req.Header.Set("Authorization", "Bearer "+w.cfg.Token)
	}
	resp, err := w.cfg.httpClient().Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return resp.StatusCode, nil, err
	}
	return resp.StatusCode, b, nil
}

func (w *wombatClient) health(ctx context.Context) error {
	code, body, err := w.do(ctx, http.MethodGet, "/api/health", nil)
	if err != nil {
		return err
	}
	if code != http.StatusOK {
		return fmt.Errorf("health: status %d: %s", code, strings.TrimSpace(string(body)))
	}
	var h struct {
		Status string `json:"status"`
	}
	if err := json.Unmarshal(body, &h); err != nil {
		return err
	}
	if h.Status != "ok" {
		return fmt.Errorf("health: status %q", h.Status)
	}
	return nil
}

func (w *wombatClient) createSession(ctx context.Context, prompt, model string) (string, error) {
	req := map[string]any{
		"prompt": prompt,
		"model":  model,
	}
	if w.cfg.FullAccess {
		req["permission"] = "full"
	}
	code, body, err := w.do(ctx, http.MethodPost, "/api/sessions", req)
	if err != nil {
		return "", err
	}
	if code != http.StatusCreated && code != http.StatusOK {
		return "", fmt.Errorf("create session: status %d: %s", code, strings.TrimSpace(string(body)))
	}
	var s sessionInfo
	if err := json.Unmarshal(body, &s); err != nil {
		return "", err
	}
	if s.ID == "" {
		return "", fmt.Errorf("create session: no id in %s", strings.TrimSpace(string(body)))
	}
	return s.ID, nil
}

func (w *wombatClient) getSession(ctx context.Context, id string) (sessionInfo, error) {
	var s sessionInfo
	code, body, err := w.do(ctx, http.MethodGet, "/api/sessions/"+id, nil)
	if err != nil {
		return s, err
	}
	if code != http.StatusOK {
		return s, fmt.Errorf("get session: status %d: %s", code, strings.TrimSpace(string(body)))
	}
	if err := json.Unmarshal(body, &s); err != nil {
		return s, err
	}
	return s, nil
}

// pollOutbox long-polls until a reply message with new text arrives, the
// deadline passes, or ctx ends. It returns all reply texts seen.
func (w *wombatClient) pollOutbox(ctx context.Context, sessionID string, after int64, timeout time.Duration) ([]outboxMessage, error) {
	deadline := time.Now().Add(timeout)
	var seen []outboxMessage
	for time.Now().Before(deadline) {
		remaining := time.Until(deadline)
		wait := 30 * time.Second
		if remaining < wait {
			wait = remaining
		}
		if wait <= 0 {
			break
		}
		path := fmt.Sprintf("/api/outbox?after=%d&wait=%ds&session=%s", after, int(wait.Seconds()), sessionID)
		code, body, err := w.do(ctx, http.MethodGet, path, nil)
		if err != nil {
			return seen, err
		}
		if code != http.StatusOK {
			return seen, fmt.Errorf("outbox: status %d: %s", code, strings.TrimSpace(string(body)))
		}
		var out struct {
			Messages []outboxMessage `json:"messages"`
		}
		if err := json.Unmarshal(body, &out); err != nil {
			return seen, err
		}
		for _, m := range out.Messages {
			// Replies are kind "reply"; send_message posts kind
			// "message". Filtering to "reply" alone made the timer
			// task's follow-up invisible: the timer turn sends it
			// with send_message, not as a turn reply.
			if (m.Kind == "reply" || m.Kind == "message") && m.Text != "" {
				seen = append(seen, m)
			}
			if m.ID > after {
				after = m.ID
			}
		}
		if len(seen) > 0 {
			return seen, nil
		}
	}
	return seen, nil
}

func (w *wombatClient) listApprovals(ctx context.Context, sessionID string) ([]approval, error) {
	code, body, err := w.do(ctx, http.MethodGet, "/api/sessions/"+sessionID+"/approvals", nil)
	if err != nil {
		return nil, err
	}
	if code != http.StatusOK {
		return nil, fmt.Errorf("approvals: status %d: %s", code, strings.TrimSpace(string(body)))
	}
	var out struct {
		Approvals []approval `json:"approvals"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	return out.Approvals, nil
}

func (w *wombatClient) allowApproval(ctx context.Context, sessionID, useID string) error {
	code, body, err := w.do(ctx, http.MethodPost, "/api/sessions/"+sessionID+"/approvals/"+useID, map[string]any{
		"allow": true,
		"from":  "eval-e2e",
	})
	if err != nil {
		return err
	}
	if code != http.StatusOK && code != http.StatusAccepted && code != http.StatusNoContent {
		return fmt.Errorf("allow approval: status %d: %s", code, strings.TrimSpace(string(body)))
	}
	return nil
}

// getMessages flattens a session transcript to plain text per message,
// tolerating both string and block-array content shapes.
func (w *wombatClient) getMessages(ctx context.Context, sessionID string) ([]string, error) {
	code, body, err := w.do(ctx, http.MethodGet, "/api/sessions/"+sessionID+"/messages", nil)
	if err != nil {
		return nil, err
	}
	if code != http.StatusOK {
		return nil, fmt.Errorf("messages: status %d: %s", code, strings.TrimSpace(string(body)))
	}
	var out struct {
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	var texts []string
	for _, m := range out.Messages {
		texts = append(texts, m.Role+": "+flattenContent(m.Content))
	}
	return texts, nil
}

func flattenContent(raw json.RawMessage) string {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 {
		return ""
	}
	if raw[0] == '"' {
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			return s
		}
		return string(raw)
	}
	var blocks []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &blocks); err == nil {
		var parts []string
		for _, b := range blocks {
			if b.Text != "" {
				parts = append(parts, b.Text)
			}
		}
		return strings.Join(parts, "\n")
	}
	return string(raw)
}

// getFile reports the HTTP status and size for a workspace file.
func (w *wombatClient) getFile(ctx context.Context, sessionID, path string) (int, int64, error) {
	code, body, err := w.do(ctx, http.MethodGet, "/api/sessions/"+sessionID+"/file?path="+path, nil)
	if err != nil {
		return 0, 0, err
	}
	if code != http.StatusOK {
		return code, 0, nil
	}
	var info struct {
		Size int64 `json:"size"`
	}
	if err := json.Unmarshal(body, &info); err != nil {
		return code, 0, nil
	}
	return code, info.Size, nil
}

// listToolCalls returns the number of ledger calls and their tool names,
// best-effort: unknown fields are ignored rather than failing the run.
func (w *wombatClient) listToolCalls(ctx context.Context, sessionID string) (int, []string, error) {
	code, body, err := w.do(ctx, http.MethodGet, "/api/tool-calls?session="+sessionID+"&limit=100", nil)
	if err != nil {
		return 0, nil, err
	}
	if code != http.StatusOK {
		return 0, nil, fmt.Errorf("tool-calls: status %d: %s", code, strings.TrimSpace(string(body)))
	}
	var out struct {
		Calls []map[string]any `json:"calls"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return 0, nil, err
	}
	var names []string
	seen := map[string]bool{}
	for _, c := range out.Calls {
		for _, k := range []string{"tool", "name"} {
			if v, ok := c[k].(string); ok && v != "" && !seen[v] {
				seen[v] = true
				names = append(names, v)
			}
		}
	}
	return len(out.Calls), names, nil
}
