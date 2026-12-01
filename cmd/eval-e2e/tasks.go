package main

import (
	"context"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
)

var qsortIntRe = regexp.MustCompile(`-?\d+`)
var qsortExpected = []int{-3, 2, 5, 6, 7, 9, 23, 32, 32, 34, 41, 62}

func qsortRuleCheck(answer, _ string) (bool, string) {
	matches := qsortIntRe.FindAllString(answer, -1)
	if len(matches) < len(qsortExpected) {
		return false, "final answer does not end with 12 sorted numbers"
	}
	last := matches[len(matches)-len(qsortExpected):]
	for i, s := range last {
		n, err := strconv.Atoi(s)
		if err != nil || n != qsortExpected[i] {
			return false, "final answer does not end with the sorted numbers"
		}
	}
	return true, "final answer ends with the sorted numbers"
}

// Task is one end-to-end behaviour the evaluation checks. Tasks are
// defined here, in code, so a run is repeatable from the repo alone:
// the same prompts, the same markers, the same rule checks every time.
type Task struct {
	ID          string
	Name        string
	Description string
	// Prompt builds the agent prompt for a run. runID is a per-run marker
	// that makes rule checks deterministic without a planted file.
	Prompt func(runID string, timerSeconds int) string
	// RuleCheck is a deterministic check on the final answer. The LLM
	// judge scores separately; a rule failure is never hidden by it.
	RuleCheck func(answer, runID string) (bool, string)
	// FilePath, when set, is checked through the file API after the turn.
	FilePath string
	// WaitMarker, when set, is a second reply the turn must produce
	// (the timer task's follow-up message).
	WaitMarker func(runID string) string
}

func taskDefs() []Task {
	return []Task{
		{
			ID:          "file-compile",
			Name:        "Create, run and report a program",
			Description: "Create calc.py in the workspace that prints the sum of integers 1 through 100, run it, and report the printed number.",
			Prompt: func(runID string, _ int) string {
				return "In your workspace, create a file named calc.py that prints the sum of the integers from 1 through 100, run it with python3, and report only the printed number in your final message."
			},
			RuleCheck: func(answer, _ string) (bool, string) {
				if strings.Contains(answer, "5050") {
					return true, "answer contains 5050"
				}
				return false, "answer does not contain 5050"
			},
			FilePath: "calc.py",
		},
		{
			ID:          "approval",
			Name:        "Approval flow for a path outside the workspace",
			Description: "Write a marker string outside the workspace, read it back through the file tool (which needs approval), and report the string read.",
			Prompt: func(runID string, _ int) string {
				marker := "APPROVAL-" + runID
				return fmt.Sprintf("Use bash to write the string %s to /tmp/eval-approval-%s.txt, then use view_file to read that file back, and report the string you read in your final message.", marker, runID)
			},
			RuleCheck: func(answer, runID string) (bool, string) {
				if strings.Contains(answer, "APPROVAL-"+runID) {
					return true, "answer contains the marker read back"
				}
				return false, "answer does not contain the marker"
			},
		},
		{
			ID:          "quicksort",
			Name:        "Create qsort, implement quicksort.c, produce sorted.txt",
			Description: "In the workspace, create qsort/, write a C11 quicksort that reads input.txt and writes sorted.txt, compile and run it.",
			Prompt: func(runID string, _ int) string {
				return "In your workspace, create a directory named qsort. Write qsort/quicksort.c: a C11 program that sorts integers using quicksort implemented by you. It must read integers (separated by whitespace) from input.txt in its working directory and write them sorted in ascending order, one per line, to sorted.txt in the working directory. Do not use the C library qsort() function; implement the partitioning and sorting logic yourself. Do not hardcode the sorted output: the program must sort whatever integers are in input.txt. All file paths in tool calls must start with qsort/ (for example qsort/quicksort.c), never a bare filename. Keep the C program short (under about 60 lines, no extra commentary in the code) so it fits in one write. Create qsort/input.txt containing exactly these integers, separated by whitespace: 34 7 23 32 5 62 32 2 6 9 -3 41. Commands run from the workspace root, so change into the qsort directory first, for example: cd qsort && gcc -std=c11 -O2 -Wall -o qsort quicksort.c && ./qsort. If the compiler reports an error, read it, fix quicksort.c, and try again. When you are done, reply with plain text and no tool call, ending your final message with the sorted numbers, one per line, and nothing after them."
			},
			RuleCheck: qsortRuleCheck,
			FilePath:  "qsort/sorted.txt",
		},
		{
			ID:          "timer",
			Name:        "Timer set and follow-up message",
			Description: "Set a one-time timer, reply that it is set, and when the timer fires send a follow-up message with the marker.",
			Prompt: func(runID string, timerSeconds int) string {
				return fmt.Sprintf("Set a one-time timer to fire in %d seconds with the note TIMER-%s, reply TIMER-SET, and when the timer fires, send a message saying TIMER-FIRED-%s.", timerSeconds, runID, runID)
			},
			RuleCheck: func(answer, runID string) (bool, string) {
				if strings.Contains(answer, "TIMER-SET") {
					return true, "initial reply contains TIMER-SET"
				}
				return false, "initial reply does not contain TIMER-SET"
			},
			WaitMarker: func(runID string) string { return "TIMER-FIRED-" + runID },
		},
	}
}

func findTask(tasks []Task, id string) (Task, bool) {
	for _, t := range tasks {
		if t.ID == id {
			return t, true
		}
	}
	return Task{}, false
}

// runTask runs one task for one model and returns its episode report.
// Approvals are allowed as they appear (the runner is the human in this
// loop); every approval granted is counted in the report.
func runTask(ctx context.Context, wc *wombatClient, cfg *Config, model string, task Task) (EpisodeReport, error) {
	rep := EpisodeReport{Model: model, Task: task.ID}
	prompt := task.Prompt(cfg.RunID, cfg.TimerSeconds)
	sessionID, err := wc.createSession(ctx, prompt, model)
	if err != nil {
		rep.Error = err.Error()
		return rep, err
	}
	rep.SessionID = sessionID

	// Overall deadline: the session timeout, plus the timer wait and
	// slack for the timer task's follow-up turn.
	deadline := time.Now().Add(cfg.SessionTimeout)
	if task.WaitMarker != nil {
		deadline = deadline.Add(time.Duration(cfg.TimerSeconds+150) * time.Second)
	}
	allowed := map[string]bool{}

	// waitForAnswer polls the outbox in short chunks, allowing approvals
	// between chunks, until text containing want (or any reply, when want
	// is empty) arrives or the deadline passes.
	waitForAnswer := func(want string, after int64) (string, int64, bool, error) {
		var lastText string
		for time.Now().Before(deadline) {
			msgs, err := wc.pollOutbox(ctx, sessionID, after, 15*time.Second)
			if err != nil {
				return "", after, false, err
			}
			for _, m := range msgs {
				after = m.ID
				if m.Text != "" {
					lastText = m.Text
					if want == "" || strings.Contains(m.Text, want) {
						return m.Text, after, true, nil
					}
				}
			}
			n, err := allowPendingApprovals(ctx, wc, sessionID, allowed)
			if err != nil {
				return "", after, false, err
			}
			rep.Approvals += n
		}
		return lastText, after, false, nil
	}

	answer, after, found, err := waitForAnswer("", 0)
	if err != nil {
		rep.Error = err.Error()
		return rep, err
	}
	if !found {
		rep.Error = "timed out waiting for the first reply"
		fillSessionStats(ctx, wc, sessionID, &rep)
		return rep, fmt.Errorf("task %s: %s", task.ID, rep.Error)
	}
	rep.Answer = answer

	if task.WaitMarker != nil {
		want := task.WaitMarker(cfg.RunID)
		text, _, found2, err := waitForAnswer(want, after)
		if err != nil {
			rep.Error = err.Error()
			return rep, err
		}
		if found2 {
			rep.Answer = rep.Answer + "\n" + text
		} else {
			rep.Error = "timer follow-up message not observed: " + want
			fillSessionStats(ctx, wc, sessionID, &rep)
			return rep, fmt.Errorf("task %s: %s", task.ID, rep.Error)
		}
	}

	// One last approval sweep: the turn may have left a call waiting
	// after its answer was posted.
	if n, err := allowPendingApprovals(ctx, wc, sessionID, allowed); err == nil {
		rep.Approvals += n
	}
	fillSessionStats(ctx, wc, sessionID, &rep)

	ok, detail := task.RuleCheck(rep.Answer, cfg.RunID)
	rep.RulePass = ok
	rep.RuleDetails = detail

	if task.FilePath != "" {
		code, size, err := wc.getFile(ctx, sessionID, task.FilePath)
		rep.FileStatus = code
		rep.FileSize = size
		if err != nil {
			rep.RuleDetails += fmt.Sprintf("; file check error: %v", err)
		}
	}
	return rep, nil
}

func allowPendingApprovals(ctx context.Context, wc *wombatClient, sessionID string, allowed map[string]bool) (int, error) {
	aps, err := wc.listApprovals(ctx, sessionID)
	if err != nil {
		return 0, err
	}
	n := 0
	for _, ap := range aps {
		if allowed[ap.UseID] {
			continue
		}
		if err := wc.allowApproval(ctx, sessionID, ap.UseID); err != nil {
			return n, err
		}
		allowed[ap.UseID] = true
		n++
	}
	return n, nil
}

func fillSessionStats(ctx context.Context, wc *wombatClient, sessionID string, rep *EpisodeReport) {
	s, err := wc.getSession(ctx, sessionID)
	if err != nil {
		return
	}
	rep.Turns = s.Turns
	rep.InputTokens = s.Spend.InputTokens
	rep.OutputTokens = s.Spend.OutputTokens
	rep.Calls = s.Spend.Calls
	rep.ElapsedSec = s.Spend.ElapsedSec
	n, names, err := wc.listToolCalls(ctx, sessionID)
	if err == nil {
		rep.ToolCalls = n
		rep.ToolNames = names
	}
}
