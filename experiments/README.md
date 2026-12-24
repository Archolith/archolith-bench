# Experiment registry

What has been tried on Menhir recall and memory, what it showed, and what is still open.
**Look here before testing an idea, and add a row when a test ends**, above all when it failed.

These are internal development results, mostly single runs on LongMemEval (LME). They are not
headline claims: see [`HEADLINE-NUMBERS.md`](../HEADLINE-NUMBERS.md).

## Look something up

```bash
python -m archolith_bench.core.experiment_registry find rerank
```

Or search this page. [`registry.csv`](registry.csv) also holds the cost and where the evidence is.

## Add a result

1. Add a row to `registry.csv`, or change the open idea's row if it was listed.
2. Run `python -m archolith_bench.core.experiment_registry render`.
3. Commit both files. A test fails if a row is malformed or this page is out of date.

A row needs a result, an outcome, and where the evidence is. In `lesson`, say why it came out that
way. In `next`, say what would have to be different to justify another try.

| Outcome | Meaning |
|---|---|
| win | Better on answers, or on the measure it targeted |
| no-gain | Level, inside noise |
| loss | Worse, or failed its own test |
| unclear | Too small or confounded to say |
| invalid | The mechanism did not run, or the setup was wrong |
| offline-only | Promising without answer scoring. Not a win yet |
| diagnostic | A measurement, not a change |
| open | Not tried yet |

The second word says where it ended up: `on` (in use), `off` (built, switched off by default),
`removed`, or `not-built`.

## Before you run something

- **Check recall for free first.** Run `capture`, then `compare` and `changed`, and pay to score only the
  questions whose recalled text changed. Large LongMemEval runs refuse to start without this:
  [how](../archolith_bench/memory_qa/longmemeval/README.md#free-recall-checks).
- **Check it fired.** Two results here are invalid because the mechanism never ran.
- **Expect noise of about 3 points.** Two identical runs of 414 questions flipped 32 answers and
  differed by 2.9 points. A 30-question pilot
  cannot show a gain.
- **Better retrieval is not better answers.** Several ideas found more evidence and answered no better.
- **Say which data.** The LME oracle split holds only answer sessions and flatters most ideas. Do
  not compare its scores with LME-S or with the pools.
- **Do not tune to a few questions.** A fix needs the same cause in several unrelated questions, a
  general rule, and a gain on questions it was not designed on.

## Data names

| Name | What it is |
|---|---|
| LME-S | LongMemEval-S, full haystacks; 423 of the 500 questions (offline tests may use the subset they can check) |
| LME oracle | LongMemEval with evidence sessions only |
| LME pools | 10 oracle namespaces merged, so each question has distractors |
| KU78 | The 78 knowledge-update questions of the oracle split |
| AMA | AMA-Bench |

<!-- BEGIN GENERATED REGISTRY -- edit registry.csv, then render -->

## Open ideas

| Idea | What is known | First step | See |
| --- | --- | --- | --- |
| `open-closest-first-10` Closest-first with 10 messages | The 7-message run changed two things at once | Free conversation-coverage check, then paid scoring. | closest-first-7 |
| `open-session-window` A session window that actually runs | The December score is invalid | Fix the Cypher and confirm it fires. | session-window-s500 |
| `open-keyword-messages` Keyword search over source messages | Past BM25 work was on entities only | Offline coverage on LME-S. | menhir #515; menhir .agent/reference/menhir-recall-experiment-record.md (Not tested yet) |
| `open-top-30` Always read the top 30 | 25 lost on LME-S (source-messages-25); 30 on a flag won on pools | Only as a check on confident wrong answers. | menhir #515; menhir .agent/reference/menhir-recall-experiment-record.md (Not tested yet) |
| `open-topic-by-id` Let the reader open a topic by ID | A printed list alone did not pay | Offline: how often would the right topic be listed? | contents-list |
| `rerank-recency` Add recency to the reranked order | 3 real cases in 500, far below the run-to-run noise | Free ordering check on the 78 knowledge-update questions. | workspace .agent/reviews/menhir-recall-rerank-ranking-stats-2026-11-08.md |
| `open-graph-value-pools` Entity value on merged pools | The oracle split favoured messages | Repeat graph-value on pools. | menhir #516; menhir .agent/reference/menhir-recall-experiment-record.md (Not tested yet) |
| `open-relative-words` Stop copying words like previous into derived facts | Seen in one traced wrong answer | Count how many stored facts hold relative words. | December miss review |
| `open-span-fragmentation` Reduce scalar span fragmentation | The only extraction lever that measured | Offline replay on stored votes. | scalar-vote-threshold |

## Tried

### Choosing source messages

| Experiment | Date | Data | Result | Outcome | Lesson | Try again only if |
| --- | --- | --- | --- | --- | --- | --- |
| `closest-first-7` Pick source messages closest-first, no one-per-conversation rule, 7 instead of 10 | 2026-12-22 | LME-S, 423 questions | 363 vs 369; 10 gained, 16 lost, p=0.33; prompt tokens -5.1%; quality -1.24 [-3.81, +1.13] | **no-gain**, off | It showed the labelled answer message more often (277 to 299) but every answer conversation less often (401 to 352 of 408). Message coverage did not predict answers. | Only with 10 messages, or with something that keeps every conversation represented. |
| `open-conversation` Second step: the reader opens a whole conversation it thinks is relevant | 2026-12-22 | LME-S, 50 questions (25 wrong, 25 right) | Tie: 3 and 24 right in both arms; input tokens 3,592 to 5,925; opened on 13 of 50 | **no-gain**, not-built | The reader rarely opens anything on the questions it gets wrong, because it does not know it is wrong. | Only with a trigger other than the reader's own doubt. |
| `day-rule` When a question names a day, prefer messages from that day | 2026-12-22 | LME-S, 26 questions that name a day, offline | 3 reserved slots: 0 gained, 0 lost. 4 slots: 1 gained, 1 lost | **no-gain**, not-built | The day filter worked, but inside the day the needed message ranked 4th to 8th in 5 of 6 misses and 65th in the other. |  |
| `query-type-rules` Classify the question, then stack rules per type | 2026-12-22 | LME-S, 408 questions, offline, split in half | Questions with every answer conversation shown: design half 146 to 155 (fixed setting 145); unseen half 131 to 135 (fixed setting 136, same text) | **loss**, not-built | The gain on the design half was over-tuning. It vanished against a plain setting at equal text size. | Only with rules fixed in advance and scored on unseen questions. |
| `adaptive-count` Choose how many messages to return from the score shape | 2026-12-22 | LME-S, 408 questions, offline | Not better than a fixed number at equal text | **no-gain**, not-built | Cosine gaps do not show where the evidence ends. |  |
| `rerank-source-messages` Rerank source messages with the local MiniLM cross-encoder | 2026-12-22 | LME-S, 408 questions, offline | Answer message shown, equal text: today 277, rerank 294, spread off 305, spread off + rerank 314; about 2.3 s CPU per question | **offline-only**, not-built | Better coverage, never scored on answers. closest-first-7 and topic-boost had the same kind of coverage gain and no answer gain. | Paid scoring that keeps every conversation represented, and a faster model path. |
| `user-messages-first` Inside today's 30 candidates, give each conversation's slot to its closest user message before any assistant message | 2026-12-22 | LME-S, 408 scored questions plus the 56 assistant-answer ones, offline | Every answer message shown on 304 vs 261 of 408 (45 gained, 2 lost), source text 2,980 vs 5,950 characters. On the 56 assistant-answer questions it fell from 30 to 5 (1 gained, 26 lost) | **loss**, not-built | Long assistant replies take 2.6 of 10 slots and about half the text, but the assistant-answer questions need them, so assistant messages cannot simply go last. A set without those questions flattered the idea. | See user-first-keep-one. |
| `user-first-keep-one` User messages first, but the closest assistant message in today's 30 candidates always keeps a slot | 2026-12-22 | LME-S, 423 questions (367 with changed recall scored twice); the 56 assistant-answer questions offline only | 314 and 319 right of 367 vs 320 and 322 for two runs of current recall: -1.1 points of 423 [-2.8, +0.6]. 357 fewer input tokens per question, quality -0.7 [-2.5, +0.9], so it misses the ADR 0029 pass mark. All evidence recalled on 334 vs 325 of 399. Offline on the 56: 41 vs 30 fully shown | **no-gain**, not-built | Second message-ranking change, after topic-boost, that recalled more evidence without more right answers. Do not pay to score another re-pick of the 10 messages on a coverage gain of this size (about 10 questions). | None on the 423. Its real case is the assistant-answer section, which needs those 56 ingested first. |
| `topic-boost` Raise messages linked to the derived facts the question matches | 2026-12-22 | LME-S, 423 questions; the 150 whose recalled text changed scored twice | 130 and 123 right of 150 vs 130 and 130 for today's recall; about -3.5 of 423 [-8.5, +1.5]. Labelled answer turns all shown on 325 to 337 of 399 (17 gained, 3 lost); prompt tokens about -1.5% | **no-gain**, off | It found more evidence, mostly where it was not needed: 13 to 14 of the 17 questions that gained evidence were already right. Of the 16 changed questions wrong in both earlier runs, only 3 gained any. | Not another reordering of the same pool. Start from questions that are wrong now and gain evidence. |
| `linked-messages-added` Add derived-linked messages from outside the similarity pool | 2026-12-21 | LME-S, 807 answer messages, offline | 572 to 523 shown with spread on | **loss**, not-built | Reordering the pool helps. Adding to it pushes evidence out. |  |
| `contents-list` Print a table of contents of derived topics above the messages | 2026-12-21 | LME-S, 408 questions, offline | 12 lines cost more text than they gained; 3 lines neutral | **no-gain**, not-built | Use derived links to rank, not to print. | Opening a listed topic by ID was not tested. |
| `source-messages-25` Return 25 source messages instead of 10 | 2026-12-19 | LME-S, 423 questions | 363 vs 369; 11 gained, 17 lost; tokens +77%; quality -4.17 [-6.54, -1.80] | **loss**, off | Helped some missing-fact questions, hurt preference questions (24 to 19 of 30). | Only when targeted at a kind of question, never as a default. |
| `drill-down-s500` Let the reader ask for more on a question (drill-down) | 2026-12-19 | LME-S, 423 questions | 368 vs 369; 9 gained, 10 lost; abstention 20/24 | **no-gain**, off | Pilots of 30 pointed both ways (25 vs 24, 25 vs 27) and could not have settled it. |  |
| `session-window-s500` Add the 2 messages either side of the top source message | 2026-12-19 | LME-S, 423 questions | Recorded as 370 vs 369, but the window query failed with a Cypher syntax error on all 423 questions, so it never ran | **invalid**, off | Check that a mechanism fired before reading its score. The server log had 423 skip warnings. | Fix the Cypher that commit 48a6f551 added, confirm it fires, check coverage free, then score. |
| `session-window-pilot` Same idea, first prototype (#1057) | 2026-11-27 | LME-S pilot, 30 questions | 26 vs 24 of 30 | **unclear**, off | Too small to mean anything. Whether the prototype hit the same query failure was not checked. | See session-window-s500. |
| `widen-on-flag` When the reader says the text does not answer, re-read with the top 30 | 2026-11-06 | LME 10-namespace pools, 414 questions | 0.720 to 0.843 (+12.3, CI +9.2 to +15.5); 54 gained, 3 lost. Top 50: 0.850 | **win**, not-built | The largest untaken gain on record, though on pools and not on full haystacks. Confident wrong answers did not move (54 to 55). | Repeat on LME-S, where drill-down-s500 showed nothing. |
| `source-text-length` Cut source messages at 600 or 2,000 characters | 2026-10-27 | LME oracle, 30 questions per arm | 600: 19 to 30 of 30 across arms; 2,000: 29 to 30 | **win**, on | Longer is safer. Arms differ in more than length. |  |
| `conversation-spread` Give each conversation's best message a slot before filling by similarity | 2026-10-24 | LME oracle, 500 questions | 0.810 vs 0.804; 3 fixed, 0 broke | **win**, on | Tiny on the oracle split, but closest-first-7 suggests it matters more with real haystacks. |  |
| `source-message-lane` Add raw source messages to recall | 2026-09-30 | AMA-Bench, 205 questions x 2 | 41 fixed, 19 broke, p=0.006 | **win**, on | The largest recall gain measured: raw messages carry what extraction drops. |  |
| `source-message-lane-lme` Same lane on LongMemEval | 2026-09-30 | LME oracle, 500 questions, 2 repeats | 0.340 to 0.711; in both repeats, 183 fixed and 4 broke | **win**, on | Inflated, because the oracle split holds only answer sessions. |  |
| `anchor-pools` Retrieve through anchor pools on top of source messages | 2026-09-30 | AMA-Bench | 43 fixed, 20 broke; 15 vs 14 head to head with the plain lane | **no-gain**, removed | Pools inherit recall's misses. |  |

### Finding and ranking entities

| Experiment | Date | Data | Result | Outcome | Lesson | Try again only if |
| --- | --- | --- | --- | --- | --- | --- |
| `person-identity-match` Type people at ingest and match mentions by name and stated relation | 2026-12-23 | o500-people30, 30 questions, each side built once and scored twice | 29 of 30 in all four runs, same miss; 87 people typed vs 0; 3 suggested merges; ingest $0.248 vs $0.242; 33 splits undone with the graph unchanged | **unclear**, off | No harm seen, but too small to show a gain or a small loss. 9 of 42 people could not be split while a possible contradiction on them awaited review. | Test on a set where telling people apart decides the answer |
| `rerank-cap-7` Keep only the top 7 after reranking | 2026-11-09 | LME 10-namespace pools, 414 questions | 361 vs 352 (+0.022, CI -0.005 to +0.048); tokens +7.2% | **unclear**, on | Kept most of the gain for less than half the extra text. Shipped with the cap on. |  |
| `rerank-blend` Blend the oracle order into the reranked order | 2026-11-09 | LME 10-namespace pools, 414 questions | 362 vs 349 (p=0.019), but only +1 against a replicate of rerank alone (361) | **no-gain**, not-built | The significant p value came from a low baseline run. Replicate the baseline. |  |
| `rerank-rrf-fusion` Fuse the reranker with the original order | 2026-11-09 | LME 10-namespace pools, 414 questions, offline | No gain at any weight; equal weight costs 0.046 to 0.066 Recall@5 | **loss**, not-built |  |  |
| `rerank-name-dedupe` Drop near-duplicate names from the top 7 | 2026-11-09 | LME 10-namespace pools, 414 questions, offline | Recall of kept results -0.021 | **loss**, not-built | Similar names often carry different facts. | A test that labels which duplicates cover the same fact. |
| `hub-demotion` Demote memories that turn up for every question | 2026-11-09 | LME pools, offline, perfect labels | Best case about +0.012 Recall@5 for a rule that ignores the question | **loss**, not-built | Only a quarter of the irrelevant top-7 slots are hubs. The existing is_hub flag marks memories that are relevant more often. |  |
| `rerank-oracle` Rerank entities with a MiniLM-L6 cross-encoder | 2026-11-08 | LME oracle, 500 questions | Hit@3 0.250 to 0.410, but answers 407 vs 409 of 500 (17 up, 19 down) | **no-gain**, on | A large ranking gain bought no answers. Knowledge-update went 0 up, 5 down: the reranker ignores recency. |  |
| `rerank-pools` Same reranker with distractors | 2026-11-08 | LME 10-namespace pools, 414 questions | 363 vs 353 (+0.024, CI -0.002 to +0.053); tokens +17.5% | **unclear**, on | Leans positive with distractors; the interval includes zero. |  |
| `rerank-floor` Drop reranked results under a fixed score | 2026-11-08 | LME 10-namespace pools, 414 questions, offline | Hit@5 down 8 to 24 points | **loss**, not-built | Evidence and noise share the same low scores. Cap by count instead. |  |
| `rerank-weak-reader` Does reranking help a weak local reader more | 2026-11-08 | LME, 25 questions | 24 vs 24 | **unclear**, not-built | Too small, and at the ceiling. |  |
| `rerank-learned-head` Train a small head on the reranker | 2026-11-08 | LME pools, offline | Failed its registered measure, Recall@5 (CI -0.008 to +0.102); MRR@10 +0.200 | **loss**, not-built |  |  |
| `rerank-depth-100` Rerank 100 candidates instead of 50 | 2026-11-08 | LME pools, offline | +0.009 | **no-gain**, not-built | Keep 50. |  |
| `rerank-bge` Use bge-reranker-base instead of MiniLM-L6 | 2026-11-08 | LME pools, offline | Recall@5 0.881 vs 0.870 at about 4x the time | **no-gain**, not-built | MiniLM is the better trade. An int8 build was not useful either. |  |
| `name-cosine` Rank by name cosine instead of RRF | 2026-11-06 | LME oracle and pools | AUC -0.288/-0.302 oracle, -0.225/-0.264 pools | **loss**, not-built | RRF stays. |  |
| `summary-cosine` Rank by summary cosine | 2026-11-06 | LME oracle and pools | +0.083/+0.177 oracle, +0.099/+0.133 pools; mostly gone without user-like entities | **unclear**, not-built | The headline came from the user entity and summary length. | Repeat with those two controlled. |
| `rank-floor` Is the 0.15 rank floor losing answers | 2026-11-06 | LME 10-namespace pools, 414 questions | 4 of 414 questions lost their last positive | **no-gain**, on | Not a main cause by heuristic labels, though it drops about a third of the candidates a judge calls relevant. |  |
| `verb-facets` Facets built from verbs | 2026-10-28 | LME oracle, 500 questions | Changed recall on 9 questions, no answer flipped | **no-gain**, removed |  |  |
| `fact-relevance` Filter facts by relevance to the question | 2026-10-28 | LME oracle, 500 questions | Changed recall without a measurable gain | **no-gain**, removed |  |  |
| `bm25-depth-50` BM25 at candidate depth 50 | 2026-10-20 | #171 ablation, LME and AMA | +6/-0 LME, +11/-0 AMA, but a tiny top-10 gain for 3x the results | **unclear**, removed |  | Held-out test of depth alone. |
| `content-vector-171` Same lane in the #171 ablation | 2026-10-20 | LME and AMA | Top 10 -0.123 and -0.086, but the lane was empty | **invalid**, removed | Nothing wrote the embeddings. It measured losing fused search, not content similarity. |  |
| `facet-lane` Facets as a candidate or rerank lane (R2) | 2026-10-20 | #171 ablation, LME and AMA | Neutral on LME, MRR loss on AMA | **loss**, off | Anchor noise was not the blocker; there was no gain to protect. |  |
| `recall-lab-lanes` Facets, oracle and intent ranking in every combination | 2026-08-08 | KU78 | Canonical 68; facets 68; oracle + intent 65; facets + oracle + intent 68; with the warden gate 67 | **no-gain**, off | No combination beat the plain setup. |  |
| `content-vector-lane` Search entities by content embedding instead of name | 2026-07-14 | Human anchors | Tied | **no-gain**, removed |  |  |
| `bm25-hybrid` Attributed BM25 + vector candidate generation (R1) | 2026-07-05 | 155 queries on a graph copy | 0.700 vs 0.710; wrong scope 0.034 to 0.081 | **loss**, removed | Graphiti already fuses BM25 and vectors. |  |
| `normalized-similarity` Normalize the similarity scale | 2026-07-04 | LME oracle, 500 questions | 143 of 500 both ways, same questions | **no-gain**, removed |  |  |
| `fact-edge-lane` Retrieve fact edges as their own lane | 2026-07-02 | LME, 30 questions | Off 9, alone 1, pointer 8 of 30 | **loss**, removed | A lane of its own crowds out good results. |  |
| `oracle-stack` Stack scoring oracles over the candidates (R4 to R7) | 2026-07-02 | LME temporal and knowledge-update | Node only 0.400, semantic + temporal 0.367, full stack 0.333 | **loss**, on | Rules cannot rank in evidence that was never retrieved. Small demo fixtures said the opposite. Today it only orders results when no reranker is available; the subset experiment was removed. |  |
| `evidence-warden` Drop results with no evidence anchor | 2026-07-02 | LME | Zeroed anecdotal questions | **loss**, removed | Most personal facts have no anchor: 3 of 33,861 entities passed. |  |
| `intent-oracle` Rank by the question's intent | 2026-06-29 | Controlled fixture | Passed on the fixture; oracle + intent on KU78 scored 65 vs 68 | **loss**, on | A fixture win did not carry over. Like oracle-stack, it only orders results when no reranker is available. |  |
| `belief-currentness` Filter stale beliefs at recall (R3) | 2026-06-28 | Demo fixture, then the #399 review | Demo: stale answers 0.600 to 0.000. Later: quality change 0, p95 latency +12.6% | **no-gain**, removed | The 5-item demo win did not carry over. |  |

### What the reader is given

| Experiment | Date | Data | Result | Outcome | Lesson | Try again only if |
| --- | --- | --- | --- | --- | --- | --- |
| `split-layout` Return messages and derived answers as two result types | 2026-12-21 | LME, 157 current-value and counting questions | 137 vs 134 (7 gained, 4 lost); 2,023 vs 1,933 tokens. Today's layout at a 2,500 limit also 137, 2,147 tokens | **no-gain**, off | Level with today, so it is safe but not a gain. |  |
| `entity-profile` Add a computed profile of the people named in the question | 2026-12-21 | Typed graph, 30 questions | 28 vs 29 and 28 of 30 without; about 120 ms added per recall | **unclear**, off | No answer gain, too small to call a loss. Meant for other needs than LongMemEval. |  |
| `graph-value` What do typed values and entities add over messages alone | 2026-11-06 | LME oracle, 444 questions | Messages 0.921, + typed values 0.903, everything 0.890 (-0.032, CI -0.059 to -0.002) | **loss**, on | Extra derived text can cost answers. The oracle split favours messages. | Repeat on full haystacks or pools before any claim about the graph. |
| `anchored-time` Show dates relative to the question | 2026-10-28 | LME, 211 questions | 198 vs 198 of 211; 4 gained, 4 lost | **no-gain**, removed | Only the rendering was removed. Resolving dates at ingest is still on. |  |
| `diversity-gate` Diversity gate variants | 2026-10-28 | LME, 100 questions x 5 | 86 to 95 of 100, no clear winner | **no-gain**, removed | Changed recall without a measurable gain, also on the 500-question run. |  |
| `freshness-gate` Do not let a stored value lead when a newer observation exists | 2026-10-25 | LME oracle, 500 questions | 0.712 to 0.746 together with said-dates on facts; 0.738 after narrowing the gate, which then fired once in 500 and won it | **unclear**, on | The first version demoted a coin count because of a book count. Same subject and kind is not the same thing. Most of the gain is not from this gate. |  |
| `brief-builder` Build a written brief instead of raw results | 2026-07 | LME slices | Timeline first -0.10; appended +0.03, inside noise | **no-gain**, removed | Replaced by the on-demand recall_timeline tool. |  |

### Telling that memory has no answer

| Experiment | Date | Data | Result | Outcome | Lesson | Try again only if |
| --- | --- | --- | --- | --- | --- | --- |
| `score-shape` Predict a failed recall from the shape of the scores | 2026-11-09 | LME oracle and pools, offline | No better than question type and length; did not transfer between graphs | **loss**, not-built | Direction closed. |  |
| `relevance-label` Use the high relevance label to tell if memory holds an answer | 2026-11-06 | LME oracle, null queries | 99 to 100% of null queries get high | **loss**, on | It is a rank label. It says nothing about the answer. |  |
| `episode-cosine-signal` Use message cosine for the same | 2026-11-06 | LME oracle, null queries | AUC 0.958 on a different subject, 0.594 when the topic is right but the answer is absent | **loss**, not-built | It detects topic, not answers. |  |
| `rare-word-coverage` Use rare-word coverage for the same | 2026-11-06 | LME oracle, null queries | AUC 0.352 on absent answers | **loss**, not-built | Half the unanswerable questions use only words memory holds. |  |
| `reader-flag` Ask the reader whether the text answers the question | 2026-11-06 | LME oracle and pools | Flags 96.3% of absent and 3.1% of real questions (11.4% on pools) | **win**, not-built | The only signal that works. It means the text does not answer, not that memory lacks the answer. |  |

### Extracting values at write time

| Experiment | Date | Data | Result | Outcome | Lesson | Try again only if |
| --- | --- | --- | --- | --- | --- | --- |
| `missed-update-detector` Find values that were updated but never extracted, by slot name | 2026-11-09 | LME, 5 misses | Ranked 3 of 5 first (AUC 0.93, in-sample) | **unclear**, not-built | Embed the slot name, not the old value's wording. | A held-out set with more than 5 misses. |
| `scalar-lanes-o500` Scalar lanes across all question types | 2026-10-26 | LME oracle, 500 questions | 309 to 338 vs 343 without; 347 and 348 once gated | **no-gain**, on | Values that help knowledge-update cost other types until they were gated. |  |
| `scalar-view-collapse` Hide the quotes behind a counted view | 2026-10-16 | LME, 5 questions | 4 of 5 both ways; 3 of 5 with counting | **unclear**, removed | Five questions cannot show a tie. Hiding counted quotes looked harmful. |  |
| `canonical-scalars` Write-time scalar state with a 2-of-3 vote and event history | 2026-08-09 | KU78 | 0.872, 0.885, then 0.910 (71 of 78) | **win**, on | Oracle split, one question type. The event-history part was archived 2026-10-28 after a neutral A/B. |  |
| `deterministic-scalars` Extract scalars with rules instead of a model | 2026-08-06 | 78 items, offline | Zero compositional identities; failed the no-miss gate | **loss**, removed |  |  |
| `scalar-canonical-self` Bind first-person scalars to one canonical self | 2026-07-27 | KU replay | No effect in any configuration | **no-gain**, removed |  |  |
| `scalar-vote-threshold` Lower the vote threshold to get more scalars | 2026-07-26 | KU | 72% of vetoes are samples that emitted nothing | **loss**, not-built | The samples miss the value; they do not disagree about it. | Reduce span fragmentation, the one lever that measured. |
| `value-supersession` Drop superseded values at recall (v2 to v5) | 2026-07-18 | KU78 | v2 no lift, v3 0.641/0.679 vs 0.705, v4 fires 0 of 78, v5 fires 1 of 78 | **loss**, not-built | Check offline how often a rule fires before paying to score it. |  |
| `sentence-split` Split sessions into sentences before extraction | 2026-07-17 | KU, 15 and 78 items | Killed: 8x the episodes | **loss**, removed |  |  |
| `adaptive-segmentation` Split only long or dense messages | 2026-07-17 | KU, 15 then 78 items | 0.467 vs 0.333 on 15; 0.346 on all 78 | **win**, on | The 15-item gain did not hold its size on 78. |  |
| `typed-value-arm` Add typed values to recall | 2026-07-17 | KU78 | 0.679 vs 0.333 | **win**, on | Storing the value at write time beat every read-time ranking idea of that month. |  |

### Spotting contradictions

| Experiment | Date | Data | Result | Outcome | Lesson | Try again only if |
| --- | --- | --- | --- | --- | --- | --- |
| `conflict-weight-edit` Edit or adapt a tiny model to spot contradictions (experiments 001 to 005) | 2026-11 | Synthetic pairs | 001 fail, 002 unclear, 003 invalid, 004 LoRA fail, 005 lens negative | **loss**, not-built |  |  |
| `conflict-nli` Use an NLI model with a trained head (experiments 006, 007) | 2026-11 | Synthetic pairs | Passed; recall 0.777 to 0.909 | **offline-only**, not-built | Synthetic data only. | A test on real memory pairs. |
| `conflict-three-way` Three-way contradiction head, ANLI data | 2026-11 | Synthetic pairs and ANLI | Negative, ANLI unclear | **loss**, not-built |  |  |

### How we measure

| Experiment | Date | Data | Result | Outcome | Lesson | Try again only if |
| --- | --- | --- | --- | --- | --- | --- |
| `counting-misses` Find one shared cause for the counting, ordering and total questions | 2026-12-22 | LME-S, 115 such questions, saved runs at 10 and 25 messages | All 9 real misses lacked at least one answer message (16 of 45 shown). 25 messages showed every answer message on 83 instead of 52 of 107, but 94 vs 95 right (4 gained, 5 lost) | **diagnostic**, on | Missing evidence is shared by all 9, but also by about half of the ones answered right. For 100 of the 108 answer messages missing, recall showed another message of the same conversation, or one with the same time. |  |
| `coverage-vs-answers` Does showing the labelled message predict a right answer | 2026-12-22 | LME-S, 423 questions | Message coverage rose 22 and answers fell 6 | **diagnostic**, on | Use coverage to pick candidates, never to declare a win. |  |
| `free-rule-answerer` Answer LME with fixed rules and no model, as a free baseline | 2026-12-22 | LME-S, 423 questions, saved contexts of 4 runs | Word-overlap answerer 46 right (model 369, no memory 29): 42 of 121 single-fact and knowledge-update questions, 4 of the other 302. A checker that sees the gold found it on one line for 222; the model was right on 200 of 222 with it and 169 of 201 without | **loss**, not-built | Too weak to stand in for the model, and its changes between runs did not track answer changes. The paid runs had no real gap to detect, so sensitivity is untested. A repeat paid run with 417 of 423 identical contexts still flipped 23 answers. | See free-recall-alarm. |
| `free-recall-alarm` Free alarm: is the known answer still on one line of recalled text, 121 fact questions, sign test | 2026-12-22 | LME-S, 121 single-fact and knowledge-update questions, saved contexts, deliberate damage | Found in 109 of 121. Wrong recall on 10 questions: alarm in 99.5% of 200 draws; 7: 78.5%; 5: 28.5%. Half of all topics and messages dropped: 100%; a quarter: 26%. No alarm on 4 saved runs without a proven answer loss (0 lost each) | **offline-only**, not-built | Catches broken recall, not small losses: 99 answers sit in both the derived facts and the messages, so removing all source messages lost only 3 and raised no alarm. No saved run has a real answer drop to confirm it against. | Replaced by labelled-turn-recall-alarm. |
| `labelled-turn-recall-alarm` Free alarm, second version: are the dataset's labelled answer turns still covered by recalled items from the same conversation, all question types, sign test | 2026-12-22 | LME-S, 399 questions with labelled turns, saved contexts of 5 runs, deliberate damage | Model right on 294 of 325 when every labelled turn was covered, 53 of 74 otherwise. Wrong recall on 8 questions always alarmed, on 4 never; dropping 5% of items, all messages or all derived facts alarmed. Real runs: spread off at 7 messages lost 26, gained 16 (one-sided p=0.082, no alarm); 25 messages lost 0, gained 52, yet scored 363 against 369 | **offline-only**, not-built | Better than free-recall-alarm: 399 questions instead of 121, and it sees missing source messages. It warns of lost evidence only; coverage gains say nothing about answers. No saved run has a proven answer loss to confirm it against. | Run it before paid scoring of a recall change; confirm on the first change that really lowers answers. |
| `reuse-unchanged-answers` Pay only for questions whose recalled text changed and keep the old answers of the rest | 2026-12-22 | LME-S, 423 questions, saved contexts of 5 runs | Two near-repeat runs recalled identical text for 417 and 418 of 423 questions and still flipped 23 and 19 answers. Two runs that changed the layout or message count had 0 identical | **offline-only**, not-built | Removes cost and answer noise for narrow recall changes; saves nothing when every context changes. | Use recall_check changed --reuse-into on the next narrow recall change. |
| `distraction-measures` Predict wrong answers from distraction when all labelled evidence was recalled: length, evidence share, evidence position, other topics, rival items | 2026-12-22 | LME-S, 325 fully covered questions (31 wrong), saved contexts of 5 runs, design and unseen halves | Best on the design half: how late the evidence comes, AUC 0.69 unseen (95% 0.54 to 0.82) within question type. Between runs it failed: with 25 messages, evidence moved earlier in the 10 answers that got worse (-0.087) more than in the 5 that improved (-0.044). Length, share and rivals showed no clear signal | **loss**, not-built | Late evidence marks harder questions; moving it does not explain changed answers. Few flips, so a small effect cannot be ruled out. |  |
| `miss-grouping` Group the December misses by cause | 2026-12-21 | LME-S, 21 misses | Counting or ordering 9, names a day 6, age 2, one-offs 2, not really recall misses 2 | **diagnostic**, on | No single cause covers most misses. |  |
| `answer-noise` How much do scores move with identical context | 2026-11-09 | LME 10-namespace pools, 414 questions | 32 of 414 answers flipped between identical runs, about 0.03 | **diagnostic**, on | One run per arm cannot show an effect under about 3 points. Replicate the baseline. |  |

<!-- END GENERATED REGISTRY -->

## Longer records

- Menhir `.agent/reference/menhir-recall-experiment-record.md`: recall tests to November 2026, with
  their limits.
- Menhir `.agent/archive/removed-features-2026-10-27.md`: removed features and how to restore one.
- [`.agent/benchmark-notes/`](../.agent/benchmark-notes/): notes on single bench runs.
- `archolith-fixtures` (private) `results/ku/LEDGER.md`: every scored LongMemEval run.
- [`menhir-selective-forgetting/`](menhir-selective-forgetting/): a full experiment kept as code.
