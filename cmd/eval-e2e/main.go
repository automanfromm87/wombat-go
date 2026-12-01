package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// EpisodeReport is one model running one task.
type EpisodeReport struct {
	Model        string       `json:"model"`
	Task         string       `json:"task"`
	SessionID    string       `json:"session_id"`
	RulePass     bool         `json:"rule_pass"`
	RuleDetails  string       `json:"rule_details"`
	Approvals    int          `json:"approvals"`
	ToolCalls    int          `json:"tool_calls"`
	ToolNames    []string     `json:"tool_names"`
	Turns        int          `json:"turns"`
	InputTokens  int          `json:"input_tokens"`
	OutputTokens int          `json:"output_tokens"`
	Calls        int          `json:"calls"`
	ElapsedSec   float64      `json:"elapsed_sec"`
	Answer       string       `json:"answer"`
	FileStatus   int          `json:"file_status,omitempty"`
	FileSize     int64        `json:"file_size,omitempty"`
	Judge        *JudgeResult `json:"judge,omitempty"`
	JudgeError   string       `json:"judge_error,omitempty"`
	Error        string       `json:"error,omitempty"`
}

// RestartReport records the pod-deletion persistence check.
type RestartReport struct {
	Attempted bool   `json:"attempted"`
	Survived  bool   `json:"survived"`
	Reason    string `json:"reason"`
	OldPod    string `json:"old_pod,omitempty"`
	NewPod    string `json:"new_pod,omitempty"`
}

// ModelSummary aggregates one model across tasks.
type ModelSummary struct {
	Episodes  int     `json:"episodes"`
	RulePass  int     `json:"rule_pass"`
	JudgePass int     `json:"judge_pass"`
	AvgJudge  float64 `json:"avg_judge"`
}

// RunReport is the whole run, printed as JSON.
type RunReport struct {
	RunID      string                  `json:"run_id"`
	StartedAt  string                  `json:"started_at"`
	FinishedAt string                  `json:"finished_at"`
	Models     []string                `json:"models"`
	JudgeModel string                  `json:"judge_model"`
	Episodes   []EpisodeReport         `json:"episodes"`
	Restart    RestartReport           `json:"restart"`
	Summary    map[string]ModelSummary `json:"summary"`
	JudgeNote  string                  `json:"judge_note"`
}

func envOr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func splitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		p = strings.TrimSpace(p)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

func main() {
	var (
		baseURL        = flag.String("base-url", envOr("WOMBATD_BASE_URL", "http://wombatd.wombat.svc.cluster.local:8080"), "wombatd HTTP base URL")
		token          = flag.String("token", os.Getenv("WOMBATD_TOKEN"), "wombatd bearer token (empty for no auth)")
		ollamaBaseURL  = flag.String("ollama-base-url", envOr("OLLAMA_BASE_URL", "http://host.docker.internal:11434/v1"), "Ollama OpenAI-compatible base URL for the judge")
		modelsFlag     = flag.String("models", envOr("EVAL_MODELS", "gemma4:31b,qwen3:32b"), "comma-separated models under test")
		judgeModel     = flag.String("judge-model", envOr("EVAL_JUDGE_MODEL", "gemma4:31b"), "model used as LLM judge for every arm")
		tasksFlag      = flag.String("tasks", "file-compile,approval,timer", "comma-separated task ids")
		runID          = flag.String("run-id", "", "run id (default eval-<unix>)")
		output         = flag.String("output", "", "also write the JSON report to this file")
		sessionTimeout = flag.Duration("session-timeout", 300*time.Second, "per-task wait for an answer")
		timerSeconds   = flag.Int("timer-seconds", 60, "timer delay for the timer task")
		doRestart      = flag.Bool("restart", true, "run the pod-deletion persistence check (skipped outside a cluster)")
		namespace      = flag.String("namespace", envOr("EVAL_NAMESPACE", "wombat"), "Kubernetes namespace for the restart check")
		judgeTimeout   = flag.Duration("judge-timeout", 120*time.Second, "per-judge-call timeout")
		fullAccess     = flag.Bool("full-access", false, "request permission=full on session creation (no approvals; server must offer Full Access)")
	)
	flag.Parse()

	if *runID == "" {
		*runID = fmt.Sprintf("eval-%d", time.Now().Unix())
	}
	cfg := &Config{
		BaseURL:        *baseURL,
		Token:          *token,
		OllamaBaseURL:  *ollamaBaseURL,
		Models:         splitList(*modelsFlag),
		JudgeModel:     *judgeModel,
		RunID:          *runID,
		Output:         *output,
		SessionTimeout: *sessionTimeout,
		TimerSeconds:   *timerSeconds,
		DoRestart:      *doRestart,
		FullAccess:     *fullAccess,
		Namespace:      *namespace,
		JudgeTimeout:   *judgeTimeout,
	}
	if len(cfg.Models) == 0 {
		fmt.Fprintln(os.Stderr, "no models given")
		os.Exit(2)
	}
	allTasks := taskDefs()
	var tasks []Task
	for _, id := range splitList(*tasksFlag) {
		t, ok := findTask(allTasks, id)
		if !ok {
			fmt.Fprintf(os.Stderr, "unknown task %q\n", id)
			os.Exit(2)
		}
		tasks = append(tasks, t)
	}
	if len(tasks) == 0 {
		fmt.Fprintln(os.Stderr, "no tasks given")
		os.Exit(2)
	}

	started := time.Now()
	rep := RunReport{
		RunID:      cfg.RunID,
		StartedAt:  started.UTC().Format(time.RFC3339),
		Models:     cfg.Models,
		JudgeModel: cfg.JudgeModel,
		JudgeNote:  "One judge model scores every arm. The judge is also one of the models under test; treat cross-model gaps as relative, not absolute.",
		Summary:    map[string]ModelSummary{},
	}
	ctx := context.Background()
	wc := &wombatClient{cfg: cfg}
	infraFailed := false

	if err := wc.health(ctx); err != nil {
		fmt.Fprintf(os.Stderr, "health check failed: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "run %s: health ok, models=%v judge=%s tasks=%v full_access=%v\n", cfg.RunID, cfg.Models, cfg.JudgeModel, splitList(*tasksFlag), cfg.FullAccess)

	var restartSession, restartAnswer string
	for _, model := range cfg.Models {
		for _, task := range tasks {
			fmt.Fprintf(os.Stderr, "task %s model %s ...\n", task.ID, model)
			ep, err := runTask(ctx, wc, cfg, model, task)
			if err != nil {
				// An episode that ran but failed its own checks is
				// data, not an infrastructure failure. Only a
				// session that never got created fails the run:
				// counting timeouts as infra failures made the
				// first full run exit 1 with a complete report.
				if ep.SessionID == "" {
					infraFailed = true
				}
				fmt.Fprintf(os.Stderr, "task %s model %s error: %v\n", task.ID, model, err)
			}
			if ep.SessionID != "" && restartSession == "" {
				restartSession, restartAnswer = ep.SessionID, ep.Answer
			}
			// Judge every episode that produced an answer.
			if ep.Answer != "" {
				transcript, terr := wc.getMessages(ctx, ep.SessionID)
				if terr != nil {
					ep.JudgeError = terr.Error()
				} else {
					evidence := fmt.Sprintf("tool calls: %d (%s); turns: %d; approvals granted: %d; file check: HTTP %d, %d bytes; model calls: %d.",
						ep.ToolCalls, strings.Join(ep.ToolNames, ", "), ep.Turns, ep.Approvals, ep.FileStatus, ep.FileSize, ep.Calls)
					jr, jerr := judgeEpisode(ctx, cfg, task, model, ep.Answer, evidence, transcript)
					if jerr != nil {
						ep.JudgeError = jerr.Error()
					} else {
						ep.Judge = &jr
					}
				}
			}
			rep.Episodes = append(rep.Episodes, ep)
		}
	}

	if cfg.DoRestart && restartSession != "" {
		fmt.Fprintln(os.Stderr, "restart check: deleting a wombatd pod ...")
		rep.Restart = restartCheck(ctx, wc, cfg, restartSession, restartAnswer)
		fmt.Fprintf(os.Stderr, "restart check: survived=%v reason=%s\n", rep.Restart.Survived, rep.Restart.Reason)
		if rep.Restart.Attempted && !rep.Restart.Survived {
			infraFailed = true
		}
	} else if cfg.DoRestart {
		rep.Restart = RestartReport{Reason: "no session to verify after restart"}
		infraFailed = true
	} else {
		rep.Restart = RestartReport{Reason: "restart check disabled by flag"}
	}

	// Summaries, in stable model order.
	for _, model := range cfg.Models {
		sum := ModelSummary{}
		var total float64
		var judged int
		for _, ep := range rep.Episodes {
			if ep.Model != model {
				continue
			}
			sum.Episodes++
			if ep.RulePass {
				sum.RulePass++
			}
			if ep.Judge != nil {
				judged++
				total += ep.Judge.Overall
				if ep.Judge.Verdict == "pass" {
					sum.JudgePass++
				}
			}
		}
		if judged > 0 {
			sum.AvgJudge = total / float64(judged)
		}
		rep.Summary[model] = sum
	}
	sort.Slice(rep.Episodes, func(i, j int) bool {
		if rep.Episodes[i].Model != rep.Episodes[j].Model {
			return rep.Episodes[i].Model < rep.Episodes[j].Model
		}
		return rep.Episodes[i].Task < rep.Episodes[j].Task
	})
	rep.FinishedAt = time.Now().UTC().Format(time.RFC3339)

	out, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "marshal report: %v\n", err)
		os.Exit(1)
	}
	if cfg.Output != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.Output), 0o755); err == nil {
			_ = os.WriteFile(cfg.Output, out, 0o644)
		}
	}
	fmt.Println(string(out))
	for model, sum := range rep.Summary {
		fmt.Fprintf(os.Stderr, "summary %s: %d/%d rule-pass, %d/%d judge-pass, avg judge %.2f\n",
			model, sum.RulePass, sum.Episodes, sum.JudgePass, sum.Episodes, sum.AvgJudge)
	}
	fmt.Fprintf(os.Stderr, "restart: attempted=%v survived=%v (%s)\n", rep.Restart.Attempted, rep.Restart.Survived, rep.Restart.Reason)
	if infraFailed {
		os.Exit(1)
	}
}
