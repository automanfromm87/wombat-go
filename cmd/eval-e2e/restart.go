package main

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

// restartCheck proves the store is Postgres, not memory: it deletes one
// wombatd pod through the Kubernetes API, waits for the Service to
// answer again, and verifies the same session is still there with the
// same answer. It runs only inside a cluster (ServiceAccount token and
// CA present); anywhere else it reports skipped, which is not a failure.
func restartCheck(ctx context.Context, wc *wombatClient, cfg *Config, sessionID, answer string) RestartReport {
	rep := RestartReport{Attempted: true}
	host := os.Getenv("KUBERNETES_SERVICE_HOST")
	port := os.Getenv("KUBERNETES_SERVICE_PORT")
	if host == "" || port == "" {
		rep.Attempted = false
		rep.Reason = "not in a cluster: restart check skipped"
		return rep
	}
	tokenBytes, err := os.ReadFile("/var/run/secrets/kubernetes.io/serviceaccount/token")
	if err != nil {
		rep.Reason = "no ServiceAccount token: " + err.Error()
		return rep
	}
	caBytes, err := os.ReadFile("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")
	if err != nil {
		rep.Reason = "no ServiceAccount CA: " + err.Error()
		return rep
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(caBytes) {
		rep.Reason = "could not parse ServiceAccount CA"
		return rep
	}
	client := &http.Client{
		Timeout:   30 * time.Second,
		Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}},
	}
	base := "https://" + host + ":" + port
	api := func(method, path string, body io.Reader) (int, []byte, error) {
		req, err := http.NewRequestWithContext(ctx, method, base+path, body)
		if err != nil {
			return 0, nil, err
		}
		req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(tokenBytes)))
		req.Header.Set("Accept", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			return 0, nil, err
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return resp.StatusCode, b, nil
	}

	// Find a Running wombatd pod.
	pods, err := listPods(ctx, api, cfg.Namespace)
	if err != nil {
		rep.Reason = "list pods: " + err.Error()
		return rep
	}
	if len(pods) == 0 {
		rep.Reason = "no Running wombatd pods found"
		return rep
	}
	rep.OldPod = pods[0]

	code, _, err := api(http.MethodDelete, "/api/v1/namespaces/"+cfg.Namespace+"/pods/"+pods[0], nil)
	if err != nil || (code != 200 && code != 202) {
		rep.Reason = fmt.Sprintf("delete pod: status %d: %v", code, err)
		return rep
	}

	// Wait until a pod with a different name is Running: listing
	// immediately can catch the deleted pod still in Terminating, which
	// mis-records the old name as the new pod.
	newDeadline := time.Now().Add(180 * time.Second)
	for time.Now().Before(newDeadline) {
		names, err := listPods(ctx, api, cfg.Namespace)
		if err == nil {
			for _, n := range names {
				if n != rep.OldPod {
					rep.NewPod = n
					break
				}
			}
			if rep.NewPod != "" {
				break
			}
		}
		select {
		case <-ctx.Done():
			rep.Reason = "context done while waiting for a new pod"
			return rep
		case <-time.After(5 * time.Second):
		}
	}

	// Wait for the Service to answer again, then verify the session.
	deadline := time.Now().Add(180 * time.Second)
	for time.Now().Before(deadline) {
		if err := wc.health(ctx); err == nil {
			break
		}
		select {
		case <-ctx.Done():
			rep.Reason = "context done while waiting for wombatd to return"
			return rep
		case <-time.After(5 * time.Second):
		}
	}
	if err := wc.health(ctx); err != nil {
		rep.Reason = "wombatd did not return after pod deletion: " + err.Error()
		return rep
	}
	s, err := wc.getSession(ctx, sessionID)
	if err != nil {
		rep.Reason = "session fetch after restart: " + err.Error()
		return rep
	}
	if s.ID != sessionID || s.Answer == "" {
		rep.Reason = fmt.Sprintf("session did not survive restart: id=%q answer-empty=%v turns=%d", s.ID, s.Answer == "", s.Turns)
		return rep
	}
	if answer != "" && s.Answer != answer && !strings.Contains(s.Answer, answer) {
		// The stored answer may be the full transcript answer; only
		// require it to be present, not byte-identical.
		rep.Reason = "session survived but stored answer differs"
		return rep
	}
	rep.Survived = true
	rep.Reason = "session present with answer after pod deletion"
	return rep
}

func listPods(ctx context.Context, api func(string, string, io.Reader) (int, []byte, error), namespace string) ([]string, error) {
	path := "/api/v1/namespaces/" + namespace + "/pods?labelSelector=" + url.QueryEscape("app=wombatd")
	code, body, err := api(http.MethodGet, path, nil)
	if err != nil {
		return nil, err
	}
	if code != 200 {
		return nil, fmt.Errorf("list pods: status %d: %s", code, strings.TrimSpace(string(body)))
	}
	var out struct {
		Items []struct {
			Metadata struct {
				Name string `json:"name"`
			} `json:"metadata"`
			Status struct {
				Phase string `json:"phase"`
			} `json:"status"`
		} `json:"items"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	var names []string
	for _, it := range out.Items {
		if it.Status.Phase == "Running" {
			names = append(names, it.Metadata.Name)
		}
	}
	return names, nil
}
