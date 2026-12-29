package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestSaltAndContentTiming(t *testing.T) {
	for _, endpoint := range []string{"/v1/chat/completions", "/v1/completions"} {
		for _, salt := range []string{"", "rr", "prefix"} {
			t.Run(endpoint+"/"+salt, func(t *testing.T) {
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					var req struct {
						Salt     *string                    `json:"cache_salt"`
						Prompt   string                     `json:"prompt"`
						Messages []struct{ Content string } `json:"messages"`
					}
					if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
						t.Error(err)
					}
					if (salt == "") != (req.Salt == nil) || req.Salt != nil && *req.Salt != salt {
						t.Error("wrong cache_salt")
					}
					if len(req.Messages) > 0 {
						req.Prompt = req.Messages[0].Content
					}
					if req.Prompt != "same" {
						t.Errorf("changed prompt: %q", req.Prompt)
					}
					fmt.Fprint(w, `data: {"choices":[{"delta":{"role":"assistant","content":""}}]}

data: {"choices":[{"delta":{"content":"a"}}]}

data: {"choices":[{"text":"bc"}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: {"choices":[],"usage":{"prompt_tokens":128,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":64}}}

data: [DONE]

`)
				}))
				defer server.Close()
				got := sendStreamingRequest(server.Client(), server.URL+endpoint, endpoint, "test", TraceItem{Prompt: "same", CacheSalt: salt})
				if got.Err != nil || len(got.ITLs) != 1 || got.OutputTokens != 3 || got.PromptTokens != 128 || got.CachedTokens != 64 {
					t.Fatalf("incorrect stream accounting: %+v", got)
				}
			})
		}
	}
}
