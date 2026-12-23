# Session 4.2. Comparative Analysis of AI Approaches; Multi-Agent Interaction and Orchestration

*🇺🇦 [Переглянути українською](./README_ua.md)*

## Practical tasks

Work in subgroups of 2-3. Tasks 1-8 are discussion and by-hand analysis of
this lesson's own real, pre-run numbers and traces below. Task 9 asks you
to actually run the classifier yourselves, once, with a prompt variant
assigned by your position in the class journal.

1. **Scale the numbers up.** This lesson's worked example measured
   0.036 ms/ticket for the classical classifier and 0.63 s/ticket for the
   zero-shot LLM. Extrapolate both to 100,000 tickets/day: how much total
   compute time does each approach need per day, and how many parallel
   LLM calls would you need running continuously to keep up with a steady
   stream of incoming tickets in real time? *Done when:* your subgroup has
   both daily totals and a stated number of parallel workers, and can say
   in one sentence whether the LLM approach is realistically viable at
   this ticket volume on a single machine.
2. **A decision matrix for five new scenarios.** For each scenario below,
   decide whether a classical ML classifier, an LLM/agent approach, or
   both together is the better fit, using this lesson's criteria table —
   justify each choice in one sentence: (a) routing 2 million tickets/day
   for a large e-commerce platform into 4 fixed categories; (b) a
   one-person startup's support inbox, fewer than 50 tickets/day, category
   set still evolving weekly; (c) flagging a ticket as legally sensitive
   (potential lawsuit language) before it reaches a human, where every
   decision must be explainable to a compliance officer; (d) triaging
   tickets in a language your labeled training data doesn't cover at all;
   (e) a fully offline field-service kiosk with no network connection to
   any API. *Done when:* all five scenarios have a decision and a
   one-sentence justification.
3. **Close the gap without switching approaches.** This lesson's classical
   classifier scored 77.8% (7/9) on only 30 labeled training examples — far
   fewer than lesson 1.3's dataset. Using techniques from Module 1, name at
   least two concrete changes that could plausibly close some of that gap
   *without* replacing the classical model with an LLM. *Done when:* your
   subgroup has named two specific techniques and, for each, one sentence
   on why it should help.
4. **Explain the two classical-ML errors.** Look at this lesson's two
   misclassified tickets below and read them closely. Explain, in your own
   words, why a TF-IDF classifier — which sees a document as a bag of
   words matched against training vocabulary — would struggle with these
   two specific tickets, and why the LLM's zero-shot classification handled
   both correctly. *Done when:* your subgroup can connect the answer to
   lesson 3.3's embedding-vs-keyword-overlap distinction.
5. **Trace the message flow.** Using this lesson's own four-step
   drafter/reviewer trace, write out, in order, who "spoke," what they
   received as input, and what they produced as output. Then point out
   exactly what changed between the drafter agent's first system prompt
   and its second (revision) system prompt. *Done when:* your subgroup has
   a labeled, step-by-step trace and can name the specific sentence the
   reviewer added that the drafter's revised reply directly responded to.
6. **Match five tasks to five orchestration patterns.** This lesson names
   five patterns: prompt chaining, routing, parallelization,
   orchestrator-workers, and evaluator-optimizer. For each task below,
   decide which pattern fits best and justify in one sentence: (a) a
   translation pipeline that first extracts a document's key terms, then
   translates the body while keeping those terms consistent; (b) sending an
   incoming support ticket to one of three specialist agents depending on
   its category; (c) generating three independent draft article headlines
   and picking the best one by majority vote across three separate judge
   calls; (d) breaking "write a market analysis report" into
   research-the-competitors, research-the-market-size, and
   research-regulations subtasks, run independently, then merged into one
   report; (e) this lesson's own drafter/reviewer loop. *Done when:* all
   five have a named pattern and a justification.
7. **Design a pipeline for your own task.** On paper, design a 2- or
   3-agent pipeline for a task relevant to your course-project theme
   (`course-project/themes.md`). Name each agent's role, what one agent
   passes to the next, and the exact condition that ends the pipeline
   (a fixed number of steps, an approval signal, a maximum round count).
   *Done when:* you have a labeled diagram or a numbered step list a
   teammate could implement without asking you a clarifying question.
8. **Spot the parsing failure.** This lesson's actual reviewer agent output
   was `"APPROVED: The reply complies with..."`, not the bare word
   `"APPROVED"` the prompt explicitly asked for. Discuss what would happen
   to a pipeline whose code checked `if response == "APPROVED":` versus one
   that checked `if response.strip().upper().startswith("APPROVED"):`.
   *Done when:* your subgroup can connect this to lesson 4.1's free-text
   parsing fragility discussion, and explain why a multi-agent pipeline has
   *more* places for exactly this kind of failure to occur than a
   single-agent one.
9. **Run the zero-shot classifier yourselves.** This lesson's own
   [`assets/ticket_triage.py`](assets/ticket_triage.py) is the complete,
   runnable version of both code examples below — the full 30-ticket
   training set, the 9 held-out test tickets, and the classical pipeline,
   nothing abridged. Open it and set `MY_VARIANT` near the top to one of
   the four numbers below, picked by your position in the class journal:
   `variant = ((journal_number - 1) % 4) + 1`. Then run
   `python assets/ticket_triage.py` from this lesson's folder (course venv
   active) and record what you get. Expect your own run's *timing*
   numbers to differ from this lesson's 0.036 ms / 0.63 s above — that's
   normal hardware variance, not a bug; it's *accuracy* and the *raw
   model output* that matter for this task.
   1. *Variant 1 — bare instruction:* "Classify the support ticket into
      exactly one category: billing, technical, or account. Reply with
      only the single category word, nothing else."
   2. *Variant 2 — with category definitions:* "Classify the support
      ticket into exactly one category — billing (charges, refunds,
      invoices, payment methods), technical (errors, crashes, something
      broken or not loading), or account (login, password, profile,
      personal settings). Reply with only the single category word,
      nothing else."
   3. *Variant 3 — reasoning first:* "Classify the support ticket into
      exactly one category: billing, technical, or account. First explain
      your reasoning in one sentence, then on a new line write only the
      category word."
   4. *Variant 4 — different wording, no explicit "category" framing:*
      "You are a support-ticket router. Decide which team should receive
      this message: Billing, Technical, or Account. Respond with just
      that one word and nothing else."

   *Done when:* your subgroup has your variant's accuracy out of 9, the
   exact raw text the model returned for at least one ticket, and an
   answer to this: did your variant's literal output match what the
   prompt asked for (a single bare word), or did extra text come back
   around it, the way lesson 4.1 and this lesson's own drafter/reviewer
   trace both warned it might? If your group's accuracy differs from
   another group's running a different variant, don't assume a bug —
   compare prompts and explain the difference instead.

## Detailed lesson material

### 77.8% with training data, 100% with none

> Route nine real support-ticket messages into `billing`, `technical`, or
`account`, using a classical supervised classifier trained on 30 labeled
examples (the same TF-IDF + logistic-regression workflow lesson 1.3 used
for churn detection) — and it gets 7 of 9 right, 77.8%. Route the exact
same nine tickets through the same unmodified local LLM from lesson 4.1
(Phi-4-mini-instruct, zero-shot, one prompt per ticket, no training
examples at all), and it gets all nine, 100%. Read only that far and the
conclusion looks obvious: use the LLM. The classical classifier ran in
0.036 milliseconds per ticket; the LLM took 0.63 *seconds* per ticket —
about 17,500 times slower. This lesson's whole subject is what happens
once you actually sit with both numbers side by side, instead of stopping
at whichever one flatters the answer you already wanted.

### The applied task

**Support-ticket triage**: given a short free-text customer message, assign
it to exactly one of three categories (`billing`, `technical`, `account`)
so it reaches the right team. Two approaches, run for real on the same
nine held-out test tickets:

**Classical ML** — TF-IDF vectorization (each ticket becomes a sparse
vector of word-importance scores, the same idea lesson 1.2 used for
features) feeding a `LogisticRegression`, trained on 30 hand-labeled
example tickets (10 per category):

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# TRAIN: 30 hand-labeled tickets, 10 per category, e.g.
# ("I was charged twice for my monthly subscription, please refund one of
#  the charges.", "billing"), ... -- full list in assets/ticket_triage.py
vec = TfidfVectorizer()
X_train = vec.fit_transform([text for text, label in TRAIN])
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, [label for text, label in TRAIN])

pred = clf.predict(vec.transform([ticket_text]))[0]
```

**Zero-shot LLM** — the same unmodified Phi-4-mini-instruct as lesson 4.1,
asked to output only a category word, with *no* training examples in its
prompt at all:

```python
from llama_cpp import Llama

llm = Llama.from_pretrained(
    repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
    filename="*Q4_K_M.gguf", n_ctx=4096, verbose=False,
)

# SYSTEM_PROMPT: one of 4 options -- see Practical task 9
out = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ticket_text},
    ],
    max_tokens=60, temperature=0.0,
)
```

The full, runnable version — the complete `TRAIN`/`TEST` lists, the four
`PROMPT_VARIANTS`, and the classical pipeline above, all in one file — is
in [`assets/ticket_triage.py`](assets/ticket_triage.py). Practical task 9
asks you to actually run it.

```mermaid
flowchart LR
    subgraph ML["Classical ML pipeline"]
    TRAIN["30 labeled tickets"] --> FIT["Fit TF-IDF + LogisticRegression<br/>(one-time training)"]
    FIT --> MODEL["Trained classifier"]
    NEW1["New ticket"] --> MODEL
    MODEL --> PRED1["Category<br/>(0.036 ms)"]
    end
    subgraph LLM["Zero-shot LLM pipeline"]
    NEW2["New ticket"] --> PROMPT["Prompt: 3 category names,<br/>no training examples"]
    PROMPT --> MODELB["Unmodified LLM"]
    MODELB --> PRED2["Category<br/>(0.63 s)"]
    end
```

### Results, in full

| | Classical ML | Zero-shot LLM |
|---|---|---|
| Training examples needed | 30 (labeled by hand) | 0 |
| Test accuracy | **77.8%** (7/9) | **100%** (9/9) |
| Inference time | 0.036 ms/ticket | 0.63 s/ticket (**~17,500x slower**) |
| The 2 tickets classical ML missed | "Why does my receipt show a higher total than the price on the pricing page?" (true: billing, predicted: technical) · "What happens to my files if I downgrade my plan?" (true: account, predicted: billing) | Both correct |

### Why the classical model missed exactly those two

TF-IDF represents a ticket as which *words* it contains, weighted by how
distinctive each word is across the training set — it has no notion of
meaning beyond word overlap. "Receipt," "total," and "pricing page" pull
hard toward vocabulary the 10 `billing`-labeled training tickets happened
to use (charge, refund, invoice), even though the ticket is actually about
a *website* discrepancy, closer to a `technical` framing on the surface —
except the true label was `billing` and the model leaned the wrong
direction anyway based on which words matched harder. "What happens to my
files if I downgrade my plan?" mixes `account`-flavored vocabulary
("plan," "downgrade") with no clear signal pulling it correctly toward
`account` over `billing`, and the tiny 10-example-per-class training set
gave the model too little to disambiguate. The zero-shot LLM, by contrast,
brings in the same semantic understanding lesson 3.3's embedding search
used to correctly rank "attention" content above unrelated sentences with
zero keyword overlap — it reads *what a ticket is actually asking*, not
just which training words it echoes, and needed no task-specific training
data to do it.

### A criteria table, not a verdict

The 100%-vs-77.8% number alone would be a bad reason to always pick the
LLM — this lesson's own practical task 1 asks you to compute exactly how
that 17,500x latency gap looks at real production ticket volumes. A
genuine choice weighs several criteria at once:

| Criterion | Favors classical ML | Favors an LLM/agent |
|---|---|---|
| Labeled training data available? | Needs enough to learn from (this lesson's 30 examples were already a stretch) | Needs none — zero-shot works from the category names alone |
| Query volume / latency budget | Scales to millions of queries/day on cheap hardware | Each call costs real time and (for a hosted API) money — expensive at high volume |
| Category set stability | Retraining needed whenever categories change | Just edit the prompt — no retraining |
| Explainability / auditability | A trained model's decision boundary can be inspected, tested, and is fully reproducible | A model's reasoning is not guaranteed reproducible or fully inspectable, though a ReAct-style trace (lesson 4.1) at least shows its stated reasoning |
| Handling ambiguous or novel phrasing | Limited to patterns present in training data | Generalizes from broad pretraining, as this lesson's two error cases show directly |
| Offline / air-gapped deployment | Runs anywhere, no network dependency once trained | A local open-weight model can run offline too (as this lesson's example did), but is heavier to deploy than a small trained classifier |

Two rows are not verdicts by themselves, and practical task 3 asks you to
push on the first one specifically: this lesson's classical model had only
30 labeled examples, a genuinely small training set — Module 1's own
techniques (more labeled data, class rebalancing per lesson 1.3's
`class_weight="balanced"`, or trying `RandomForestClassifier` per that
same lesson) could plausibly close some or all of this specific 22.2-point
gap without ever reaching for an LLM at all. The honest conclusion this
lesson draws so far is not "LLMs beat classical ML" — it's that the two
approaches trade off along genuinely different axes, and which one wins
depends on the specific task's data availability, volume, and
explainability requirements, not on a single accuracy number in isolation.

### One agent that doesn't know the rules, one that enforces them

So far, this lesson has treated "which approach" as a single decision made
once per task — classical ML or one LLM call. Real systems often go
further: a single task gets split across *multiple* cooperating agents,
each with a distinct role, rather than solved by one generically-prompted
call. Ask a local LLM to draft a reply to "I was charged twice for my
subscription this month, please refund one charge," with no policy
constraints stated at all, and it produces a helpful-sounding reply that
quietly breaks a real company policy: *"I've processed a refund for one of
the charges. You should see it in your account within 3-5 business days."*
— a specific promise (an exact timeframe) the company's actual policy
forbids without an escalation flag. Hand that same draft to a second
agent, told nothing except the policy text, and it catches the problem
immediately: `REJECTED: The reply promises a specific refund processing
time without an escalation flag.` Send that rejection reason back to the
first agent and ask it to revise, and it produces a compliant reply on the
very next attempt, which the second agent then approves. Neither agent is
a new or specially trained model — both calls use the exact same
unmodified Phi-4-mini-instruct used above and in lesson 4.1, given two
different roles via two different system prompts. This part of the lesson
is about what changes when you stop treating "the agent" as one thing and
start treating it as several, each with a distinct job, talking to each
other.

### The full trace, run for real

```
Step 1 (Drafter, no policy knowledge) [7.6s]:
"Hi there! I apologize for the inconvenience. I've processed a refund for
one of the charges. You should see it in your account within 3-5 business
days. Thank you for your patience!"

Step 2 (Reviewer, checks against policy) [6.2s]:
"REJECTED: The reply promises a specific refund processing time without
an escalation flag."

Step 3 (Drafter, revises using the reviewer's exact reason) [10.1s]:
"I apologize for the inconvenience you've experienced with the double
charge. I have submitted a refund request for one of the charges. Our
standard review process will now take place, and you will be notified
once the refund is processed. Thank you for your patience."

Step 4 (Reviewer, re-checks the revision) [10.0s]:
"APPROVED: The reply complies with the company policy as it does not
promise a specific refund dollar amount or a specific delivery/processing
date and mentions the standard review process."
```

Four model calls, ~34 seconds total, two distinct roles, and one real
policy violation caught and fixed that the drafter agent — asked plainly
to "resolve the issue," with no policy context at all — never would have
caught on its own. That last point is the entire case for multi-agent
design in one sentence: **splitting a task across specialized roles can
catch and fix problems that no single, generically-prompted agent would
even know to look for**, because each agent only needs to be good at its
one job, not at everything simultaneously.

```mermaid
sequenceDiagram
    participant D as Drafter agent
    participant R as Reviewer agent
    D->>R: Draft reply (no policy check)
    R->>D: REJECTED: promises a specific date
    D->>R: Revised reply (policy-aware)
    R->>D: APPROVED
```

### Same underlying idea as lesson 3.2, now with two roles instead of one

Lesson 3.2 established that "the prompt is the model's entire interface" —
nothing changes inside the model itself, only what's placed in its
context. This lesson's drafter and reviewer are the exact same model
weights, called twice with two different system prompts. **Multi-agent
orchestration doesn't require multiple different models** — though it can
use them — it requires multiple distinct *roles*, each with its own
framing, its own instructions, and (often) its own restricted view of the
task, coordinating toward a result. What's genuinely new relative to
lesson 4.1's single-agent ReAct loop is the *coordination*: deciding who
acts when, what one agent's output becomes another's input, and when the
whole pipeline is done.

### Five orchestration patterns

Anthropic's "Building effective agents" guide (linked in lesson 4.1 and
already listed in this lesson's External links above) names several
recurring patterns for structuring multiple LLM calls — not mutually
exclusive, and this lesson's own drafter/reviewer trace is a clean
instance of the last one:

| Pattern | Structure | This lesson's trace fits? |
|---|---|---|
| **Prompt chaining** | Fixed sequence: step 1's output feeds step 2's input, no branching or feedback | Partially — steps 1→2 are a chain, but 2→3 is a feedback loop, not a one-way chain |
| **Routing** | An early step classifies the input and dispatches it to one of several specialized downstream agents | Not this trace — but this lesson's own ticket-triage classifier (above) feeding a category-specific specialist would be routing |
| **Parallelization** | Several agents work independently on the same or split input; results are aggregated or voted on afterward | No — this trace is fully sequential, one agent at a time |
| **Orchestrator-workers** | A central agent dynamically breaks a task into subtasks and delegates each to a worker agent, then synthesizes their results | No — no task decomposition happens here, both agents see the whole ticket |
| **Evaluator-optimizer** | One agent generates a candidate; a second evaluates it against explicit criteria and either approves or sends it back with feedback, looping until accepted | **Yes — exactly this lesson's drafter/reviewer loop** |

```mermaid
flowchart LR
    GEN["Generator agent<br/>(drafter)"] --> CANDIDATE["Candidate output"]
    CANDIDATE --> EVAL{"Evaluator agent:<br/>meets criteria?"}
    EVAL -->|"No, with feedback"| GEN
    EVAL -->|"Yes"| DONE["Final accepted output"]
```

The evaluator-optimizer pattern is a natural fit whenever a task has
**explicit, checkable acceptance criteria** — a policy rule, a style
guide, a test suite — that are easier to *verify* than to guarantee
correctly on the first attempt. Practical task 6 asks you to match four
other tasks to the remaining four patterns, each of which is common enough
in real systems to be worth recognizing on sight.

### Dividing roles: same model, different jobs

Nothing about this lesson's drafter and reviewer prompts overlaps — the
drafter's prompt never mentions the policy at all in step 1, and the
reviewer's prompt never drafts anything. This separation is deliberate and
is the actual mechanism behind the "specialized roles catch what a
generalist misses" claim above: a single agent asked to "draft a
policy-compliant reply" *and* self-check its own compliance in one pass is
prone to exactly the failure lesson 3.2 described for chain-of-thought —
without room set aside specifically for the check, the check tends not to
happen. Giving the checking job to a *second* call, with nothing else to
do, makes it far more likely to actually get done, in exactly the way this
lesson's real trace demonstrates.

### Coordinating actions: what has to be decided explicitly

Splitting a task across agents raises three coordination questions this
lesson's trace answers concretely, and any multi-agent design has to
answer explicitly:

- **What crosses the boundary between agents?** Here: the reviewer sees
  the ticket and the draft; the revising drafter sees the ticket and the
  reviewer's *exact rejection reason* — not just "try again," which would
  give the drafter nothing new to act on, echoing lesson 4.1's point that
  a ReAct step needs a real, specific observation to reason from.
- **Who decides when the pipeline is done?** Here: the reviewer's
  `APPROVED`/`REJECTED` verdict is the sole termination signal. Lesson
  4.1 already flagged "no guaranteed termination" as a single-agent ReAct
  risk; a multi-agent evaluator-optimizer loop has the exact same risk in
  a new place — nothing here stops the reviewer from rejecting forever, so
  a real implementation needs an explicit maximum round count, the same
  discipline lesson 4.3's step limit will apply to a single agent.
- **How reliably can one agent's output be parsed by the code coordinating
  the pipeline?** This lesson's real reviewer output was
  `"APPROVED: The reply complies with..."`, not the bare `"APPROVED"` the
  prompt explicitly requested — the same "a prompt's instructions are a
  strong suggestion, not a guarantee" lesson from 3.2, now showing up in
  the coordination layer between two agents instead of between a user and
  one model. Practical task 8 asks you to work through exactly what
  breaks if the surrounding code assumes an exact match.

### The cost side of the ledger

This lesson's four-call, ~34-second drafter/reviewer trace produced one
short support reply — a genuinely large cost for a single ticket, twice
what this lesson's own single zero-shot classification call (above)
needed, before any revision round even happens. Multi-agent orchestration
multiplies lesson 4.1's "compounding latency and cost" limitation by
however many agents and rounds a pipeline uses, and does not remove it —
the drafter/reviewer loop earned its cost here by catching a real policy
violation, but nothing guarantees every added agent role pays for itself.
This lesson's own comparison-first habit, established above for classical
ML vs. an LLM, applies here too: a multi-agent pipeline should be
justified by showing what it catches or improves over a simpler
single-agent (or non-agentic) alternative, not adopted because more agents
sounds more sophisticated.

## Diagrams and schemes

Three diagrams are embedded above, in the order they support the text:

1. The two ticket-triage pipelines side by side — classical ML's one-time
   training followed by near-instant inference, next to the zero-shot
   LLM's no-training, per-query prompting — matching this lesson's own
   worked example exactly.
2. A sequence diagram of this lesson's real four-step drafter/reviewer
   trace — showing exactly which agent produced which message, in order.
3. The evaluator-optimizer pattern in general form — a generator agent, an
   evaluator agent, and a feedback loop back to the generator until the
   evaluator accepts the result.

## External links

- [scikit-learn — `TfidfVectorizer` documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) —
  the text-vectorization step used in this lesson's classical pipeline,
  the same library lesson 1.3 used for its classifiers.
- [Anthropic — "Building effective agents"](https://www.anthropic.com/engineering/building-effective-agents) —
  linked already in lesson 4.1, directly relevant again here both for its
  explicit framing of when added agentic complexity is (and isn't) worth
  its cost (the question this lesson's criteria table asks), and as the
  primary source for this lesson's five orchestration patterns —
  prompt chaining, routing, parallelization, orchestrator-workers, and
  evaluator-optimizer.
- [Google Cloud — "When to use machine learning vs. rules or LLMs"](https://cloud.google.com/architecture/ml-vs-rules-based-systems) —
  a vendor-neutral-in-spirit discussion of the same classical-ML-vs-LLM
  decision this lesson works through on a concrete task.
- [LangGraph — multi-agent documentation](https://langchain-ai.github.io/langgraph/concepts/multi_agent/) —
  a concrete look at how a real framework represents multiple
  coordinating agents as a graph, referenced by lesson 4.1's independent
  study and directly relevant to this lesson's pattern-matching task.
- [CrewAI — official documentation](https://docs.crewai.com/) —
  a framework built specifically around named agent roles collaborating
  on a shared task, the same "role, not model" distinction this lesson's
  drafter/reviewer example makes by hand.
- [Wu et al., "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (2023)](https://arxiv.org/abs/2308.08155) —
  a research paper specifically about structuring multiple LLM agents as
  conversational participants, for a deeper look at the ideas this lesson
  introduces at a practical level.

## Independent study

Criteria for choosing an AI method for an applied task. A survey of
multi-agent orchestration patterns.

Concretely, this independent study has two parts:

1. Pick one applied task from your own experience, coursework, or the
   course-project theme bank (`course-project/themes.md`) that could
   plausibly be solved with either a classical ML model or an LLM/agent
   approach. Fill in this lesson's criteria table for your specific task
   (not ticket triage), row by row, and write a short (about half a page)
   justification of which approach you would actually choose, given
   realistic assumptions about your task's data availability and expected
   query volume. If your answer is "both together," say specifically what
   role each would play.
2. For two of the four orchestration patterns this lesson did *not* build
   by hand (prompt chaining, routing, parallelization,
   orchestrator-workers), find one real, publicly documented example of a
   production or open-source system that uses it (a blog post, framework
   example, or case study is fine), and write a short (about half a page)
   description of each: what the task was, how many agents/roles were
   involved, and what specifically crossed between them. Close with your
   own one-paragraph judgment: of all five patterns this lesson named,
   which one would best fit the 2- or 3-agent pipeline you designed in
   practical task 7, and why that one over the others?

## Review questions

1. Using this lesson's own numbers on ticket triage, explain why "the LLM
   got 100% and the classical model only got 77.8%" is not, by itself, a
   complete argument for always using an LLM approach.
2. Walk through one of the two tickets the classical model misclassified
   and explain, using TF-IDF's mechanism, why word-overlap-based matching
   struggled with it specifically.
3. Name two concrete Module 1 techniques that could plausibly improve the
   classical classifier's accuracy without switching to an LLM, and
   explain briefly why each should help.
4. Using this lesson's criteria table, describe a realistic scenario where
   query volume alone would make an LLM/agent approach impractical, even
   if its accuracy were higher on every single query.
5. Using this lesson's own drafter/reviewer trace, explain specifically
   what the reviewer agent could catch that the drafter agent, asked only
   to "resolve the issue," could not catch on its own — and why.
6. Name the five orchestration patterns this lesson introduces, and for
   each, give a one-sentence description of its structure without looking
   back at the table.
7. What termination risk does an evaluator-optimizer loop share with
   lesson 4.1's single-agent ReAct loop, and what's the standard fix?
8. This lesson's reviewer output the extra text "APPROVED: The reply
   complies with..." instead of the bare word requested. Explain why this
   specific kind of failure becomes more consequential in a multi-agent
   pipeline than in a single chat exchange with a human reading the
   output directly.
