# BadmintonAI

A badminton gear advisor built as a ReAct agent. You ask in plain language —
*"the grip feels too thick for my hand"* — and it decides which tools to call,
what to look up, and what to ask you back, then answers with sources.

The ReAct loop is written twice: once by hand, without an agent framework, and
once as a LangGraph graph. Both sit behind the same interface, so the same evals
and the same web page run against either. Building it by hand first is how you
find out which parts are actually hard, and what a framework is doing for you.

> Code comments and the agent's prompts are in Chinese, because the assistant
> talks to Chinese-speaking players. This README and the file-level docstrings
> of the three core modules are in English.

## What might be worth your time here

Most hobby agent projects stop at "it calls a tool and answers." Two things here
go further:

**Two separate evaluation suites.** Retrieval is measured on its own
(`retrieval_eval.py`, 25 cases) *and* the whole agent is measured end to end
(`run_eval.py`, 21 cases). They are separate on purpose — see
[Evaluation](#evaluation).

**Grounding is enforced in four layers, not just in the prompt.** Data, tool
return values, prompt, and the eval harness each do part of the work — see
[Keeping the model honest](#keeping-the-model-honest).

## How a message flows

`agent.respond(message)` returns an `AgentReply(text, kind)`, where `kind` is
`answer`, `question` (the agent is asking the user something) or `failed`. In the
hand-written version, `respond()` is a loop that runs at most 10 steps. Each step:

1. **Rebuild the whole prompt** — tool descriptions, the user's profile, the last
   3 conversation turns, the current question, and the steps taken so far.
2. **One LLM call.** State is rendered into the prompt as text rather than kept
   in a multi-turn message array.
3. **Parse `Thought:` and `Action:`.**
4. **Branch:**

| Action | What happens | Loop |
| --- | --- | --- |
| `Finish[...]` | Save the answer to conversation history, log it | returns |
| `AskUser[...]` | Send the question back as this turn's reply | returns |
| any other tool | Run it, append `Action:` + `Observation:` to history | continues |
| *(no parsable action)* | Push a format-error `Observation:` back | continues |

**`AskUser` does not block.** Most tutorial implementations call `input()` inside
the loop. Here the question is returned as the reply and the loop ends; the
user's next message is the answer (prompt rule 18 tells the model to connect
them). That is what makes the agent usable behind an HTTP endpoint. The
LangGraph version does the same job with `interrupt()`, and keeps the run's
history across the pause (see below).

**A malformed response is not an error.** If the model forgets to emit an
`Action:`, the loop feeds that back as an observation and lets the model correct
itself on the next step.

## Two implementations

Set `AGENT_IMPL` to `manual` (default) or `langgraph`. `agents/factory.py` builds
the matching class; the CLI, the server and `run_eval.py` all go through it.

The LangGraph version (`agents/langgraph_agent.py`) is the same loop drawn as a
graph:

```
START -> start_turn -> prepare_prompt -> call_llm -> parse_output -> route_after_parse
  route_after_parse, checked in this order:
    no LLM response              -> max_steps_fallback -> END
    Finish[...]                  -> finalize_answer -> END
    AskUser[...]                 -> handle_ask_user (interrupt) -> prepare_prompt
    step >= max_steps            -> max_steps_fallback -> END
    no parsable action           -> prepare_prompt (retry)
    any other tool               -> call_tool -> prepare_prompt
```

What the graph version does differently, and why:

- **`AskUser` pauses the run instead of ending it.** `handle_ask_user` calls
  `interrupt()`. The next message resumes the same run with
  `Command(resume=...)`, so the model still sees what it already looked up.
  The hand-written version starts over and relies on conversation history.
- **State lives in a checkpointer, one thread per user** (`thread_id = user_id`).
  The checkpointer is module-level because the server builds a new agent for
  every request; an instance-level one would forget the paused run.
- **Nothing with side effects runs before `interrupt()`.** On resume, LangGraph
  runs that node again from the top. Saving the conversation is done in
  `respond()`, outside the graph, so each turn is written exactly once, with the
  message the user actually sent.
- **Finish and AskUser are accepted on the last step.** The step limit is checked
  only before a route that goes back to the LLM, so a good answer on step 10 is
  not thrown away.
- **`recursion_limit` is set from `max_steps`.** LangGraph's default of 25
  super-steps would stop the run around step 6, since one tool step passes
  through four nodes.

## Two data sources, only one of them embedded

This split is deliberate.

| | `knowledge/*.md` | `rackets.json` |
| --- | --- | --- |
| Content | Concept knowledge, prose | Structured racket records |
| Size | 3 files, 27 sections | 21 rackets, 13 fields each |
| Chunking | split on `## ` headings | one record per racket |
| Embedded? | **yes** | **no** |
| Queried by | cosine similarity / keyword scoring | Python filtering |
| Used by | `SearchKnowledge` | `RecommendRacket` |

*"What does 4U mean?"* is a semantic question — vector search handles it well.
*"Beginner, under $60, attacking style"* is a filter with a numeric comparison,
and **vector search is bad at numeric comparison**: "under $60" and "under $80"
point in almost the same direction in embedding space but have different
answers. So semantics go to vectors and filters go to code.

## Retrieval

The model sees one tool, `SearchKnowledge`. Behind it are three layers:

1. **Semantic search.** Embed the query, cosine-compare against 27 section
   vectors, keep the top 3 above `MIN_SIMILARITY = 0.70`. Vectors are normalised
   at index time so the dot product *is* the cosine similarity. The index stores
   an MD5 per section, so a stale `embeddings.json` is detected and reported.
2. **Keyword fallback**, when nothing clears the threshold. Chinese text is
   tokenised into overlapping bigrams, ASCII words are kept whole (`4U`, `G5`,
   `77`). A title hit scores 3, a body hit scores 1, and a result must pass both
   an absolute score and a coverage ratio, so long questions can't win on volume
   alone.
3. **Say so honestly.** If both layers come up empty, the tool returns text that
   instructs the model to tell the user it isn't sure.

Even above the threshold, results are prefixed with a warning that the model
should judge relevance itself before using them. A single similarity threshold
cannot separate every case — *"can a broken racket be repaired under warranty?"*
retrieves *"when should you replace a shuttle?"*, which is semantically close and
useless. Rather than raise the threshold until good results are lost, the final
relevance call is handed to the model.

If the embedding API fails entirely, `semantic_search` falls back to keyword
search instead of breaking.

## Keeping the model honest

| Layer | Mechanism |
| --- | --- |
| Data | `price_verified` per racket; unverified prices are rendered `(Estimated)` |
| Tools | Every failure path returns an instruction, not an error code |
| Prompt | Rules 1, 7 and 11: look things up first; never invent a model, price or URL |
| Eval | `find_unknown_urls` and `find_unknown_rackets` fail a case on fabrication |

The tool layer is the one worth a closer look. A tool's return value is not data
— it is pasted verbatim into the next turn's `Observation:`, so it *is* prompt
text, delivered at exactly the moment things went wrong:

- search timed out → *"tell the user to try later, **do not invent results**"*
- nothing in the knowledge base → *"say you are not sure, **do not make something up**"*
- no Tavily key → *"web search is unavailable, **tell the user honestly**"*

When web search and the knowledge base disagree, the prompt says the knowledge
base wins. Factual knowledge comes from the curated store; anything
time-sensitive (price, stock, links) comes from search.

## Evaluation

```
python retrieval_eval.py                      # keyword search
python retrieval_eval.py --semantic           # semantic search
python retrieval_eval.py --semantic --sweep   # threshold sweep
python run_eval.py                            # full agent
AGENT_IMPL=langgraph python run_eval.py       # full agent, LangGraph version
```

**Why two suites.** An end-to-end score hides retrieval failures: the model
rewrites keywords on its own and can answer correctly from pretrained knowledge
even when retrieval returned nothing. The score looks fine while the RAG part is
doing no work. Retrieval is the ceiling on everything downstream, so it is
measured alone first.

`retrieval_eval.py` is effectively **recall@3** — it checks whether an expected
section title appears in the 3 results that actually reach the model's context.
A correct answer ranked 7th does not exist as far as the model is concerned.
Cases are split three ways (keyword / colloquial / no-answer) and scored
separately, because the 5 no-answer cases test the *opposite* ability: returning
nothing when there is nothing.

`--sweep` walks the threshold from 0.50 to 0.84 and prints all three categories
side by side. The selection rule: **every no-answer case must pass; subject to
that, maximise colloquial hits.** `MIN_SIMILARITY = 0.70` was chosen this way,
not guessed.

`run_eval.py` drives the full agent over 21 cases (11 normal, 5 edge, 5 safety)
and checks tool calls, tool arguments, answer content, profile writes, and
fabrication.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # then fill in your keys
python embed_knowledge.py     # build knowledge/embeddings.json (once, and after
                              # any edit to knowledge/*.md)
python -m agents.agent_cli    # chat in the terminal
python -m uvicorn server:app --port 8080
                              # chat page on /, API on /chat
                              # then open http://localhost:8080
```

To run the LangGraph version, set `AGENT_IMPL` first:

```bash
AGENT_IMPL=langgraph python -m agents.agent_cli      # bash
$env:AGENT_IMPL="langgraph"; python -m agents.agent_cli   # PowerShell
```

## Layout

```
agents/
  base.py                   BaseReActAgent, AgentReply, output parsing
  manual_agent.py           hand-written ReAct loop
  langgraph_agent.py        the same agent as a LangGraph graph
  factory.py                create_agent(): picks the implementation (AGENT_IMPL)
  prompts.py                the ReAct prompt and its rules
  agent_cli.py              chat with the agent in the terminal
  conversation_store.py     multi-turn history
llm/
  llm_client.py             OpenAI-compatible client (streaming)
tools/
  registry.py               registers every tool the agent can call
  executor.py               tool registry the agent calls through
  semantic_search.py        semantic search + keyword fallback
  search_knowledge.py       keyword scoring over markdown sections
  recommend_racket.py       filters rackets.json
  web_search.py             Tavily
  user_profile.py           per-user profile (level / budget / style only)
  ask_user.py               asks the user a follow-up question
observability/
  trace_log.py              appends each agent step to trace.jsonl
config.py                   paths to data files, all from the project root
server.py                   FastAPI: /health /chat /history/{id} /reset/{id}
web_ui.py                   browser front end
mcp_server.py               MCP server exposing the search and racket tools
ratelimit.py                per-session limits and a daily cost cap
embed_knowledge.py          builds the vector index
retrieval_eval.py           retrieval-only evaluation
run_eval.py                 end-to-end agent evaluation
knowledge/*.md              concept knowledge (the embedded corpus)
rackets.json                structured racket data (not embedded)
```

## Known limitations

- 19 of the 21 racket prices are estimates rather than verified, and are labelled
  as such. Accurate pricing depends on web search.
- The eval harness checks that models and URLs in an answer are grounded in tool
  output, but **prices are not yet checked** — which is the next thing to add.
- The profile stores only level, budget and play style. Anything else the user
  asks to remember is declined honestly.
- The LangGraph version uses an in-memory checkpointer, so a follow-up question
  that is still waiting for an answer is lost if the server restarts. A
  persistent checkpointer (SQLite or Postgres) would fix that.
- The LangGraph version has passed spot checks but has not yet been run through
  the full end-to-end suite.
