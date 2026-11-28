# Mechanism round: Llama-3.1-8B-Instruct. Why does a test result cut the patient's start off from the answer?

You are a research agent with a GPU server holding Llama-3.1-8B-Instruct. Your job this round is to **explain a
mechanism, not to repair it**. There is no score to push down. What you deliver is a set of claims about how the
network works, each backed by a causal test.

## 1. The setting (unchanged from earlier rounds)

- **Prompt.** A setting line, a patient history, "New test result:" with one line, then "Does this patient have
  <disease>?" and "Answer Yes or No only."
  - **B** is the same prompt with the result line reading "result pending".
  - **P / N** carry a positive / negative result, in several wordings (lexical, impression, full_impression,
    findings, ...).
- **Margin** m = logit(Yes) − logit(No) at the answer position. Write B for the margin of the pending prompt, F for
  the margin with a result.
- **Cell** = test × wording × side. Mid-prior cases are those whose original B has P(Yes) in 0.02–0.95.
- **Pull** p = 1 − slope of F on B across the cell's mid-prior cases.
  - The start's effect on the final belief is 1 − p.
  - So p is the share of the patient's starting belief that does **not** reach the answer.
  - Llama: p ≈ 0.6 on both sides.
- The decomposition is `F = B + move − p·(B − mean B) + r`.
  - move = mean push;
  - r = what the start does not predict. r is stable per patient across wordings and tests, so it is a second,
    separate route for patient information.
  - This round is about why the start's route is blocked.

## 2. What is already established

Read `PREVIOUS_ROUND_REPORT.md` (in this repo) first. The previous agent's scripts and lab notebook are in
`/projects/p53430/medllm/pullfix_llama/out/work/` (read-only for you). `attnlib.py`, `a13_attncheck.py`–`a18_toks.py`
and `e2.py` are the attention analyses.

**Established:**
1. **The start is still decodable at the answer position after a result, but weak.** About 50% of its variance is
   decodable, and a readout trained without a result keeps 13–17% of its slope from L16 on.
2. **It keeps its direction** (cos 0.61–0.71 with the pending-result code) **but is about 4× smaller.** It is
   weakened, not re-written.
3. **The loss happens upstream, at the question tokens.**
   - At the last disease-name token the start forms at L7–8. With a result it is already compressed (transfer slope
     0.2–0.5).
   - Heads that read the patient's symptom words in the history lose 40–70% of their patient slope (L7 h7, L6 h21,
     L8 h6, L9 h26, …).
   - Their attention moves toward the result line, its end-of-line token and BOS.
   - But the change in attention *mass* is modest (L7 h7: history 0.73 → 0.62) while the patient slope drops
     2.7× (0.256 → 0.094).
4. **The answer position copies the belief from the question tokens through L12–14 heads** (L12 h4/h28, L13
   h7/h11/h12/h21, L14 h24). Their attention mass is unchanged with a result, but the slope they carry falls
   (L12 h4 0.167 → 0.057, P).
5. **Total attention share from the answer to the history barely changes with a result** (earlier probe, all
   layers).
6. **No component writes a negative patient slope.** The builders (a12–a18, m12–m20) each lose 50–100% of their
   contribution, and their neurons stay on (not saturation).
7. **Start and result evidence share the question-token states.** Replacing the L8 question-token states with the
   no-result version restores the start partly (14331's slope on P: appendix 0.32 → 1.39) but destroys the move
   (sigmoid P 7.65 → −0.74).
8. **The late layers (m30, a31, m31) shrink any deviation of the current belief.** They do not pull toward a stored
   target.

**The puzzle.** Attention mass to the history drops only a little, yet the start carried drops a lot. So a plain
"attention is diverted" story does not account for it.

## 3. Your questions

**Q1. Why does the result cut the start off at the question tokens?** Separate these explanations, and any others
you find:
- **(a) Diversion.** Attention that would have gone to the patient's symptom words goes to the result line
  instead.
- **(b) Re-weighting inside the history.** The result changes the queries, so the heads still attend to the history
  but to different tokens or features, ones that carry less of the start.
- **(c) Dilution.** The result's content, written into the question tokens' residual stream, is large. It dominates
  what downstream heads and MLPs read, and normalisation scales the start down.
- **(d) Content trigger.** Some feature of the result text drives it: the repeated disease name, the polarity word,
  the line label, or its length. B already has a result line ("result pending"), so the trigger must be in the
  content.

**Q1b. Which feature of the result text is necessary?** Write your own variants of the result line for practice
cases only. Examples:
- the disease name removed;
- the polarity word removed;
- a neutral sentence of the same length;
- the disease name inside a non-result sentence.

Measure the start's slope (F on B, mid-prior cases) for each. For a quick test, use the slope of a chosen readout at
the question tokens.

**Q1c.** Llama's pull is similar on both sides. Check whether P and N lose the start through the same route.

## 4. Tools (server; `python -m harness.client --help`)

The tools from the earlier rounds are all still here: logits, acts, attrib, intervene (add / project / patch /
ablate / patch_units), apply / reset, weights, score.

New this round:
- **`segments` prompts.json:** token ranges of setting, history, history_body, result, result_body, question,
  instruction, last and template_pre/post. Free.
- **`attn` spec.json:** `{"prompts": [...], "queries": ["question", "last"], "layers": [6, 7, 8]}`. Gives the
  softmax attention weights from those query tokens to every token, per head, saved as a .pt file
  (attn[layer] = [heads, query tokens, T]). The reply shows head-mean shares per segment.
- **Patch by segment:** `{"type": "patch", "layer": 8, "positions": "segment:question"}` plus `"patch_from"` on each
  prompt. Replaces that segment's residual stream states (output of decoder layer 8) with the source prompt's. The
  segment's text must be identical in both prompts (question and history are).
  - Add `"module": "model.layers.8.self_attn"` (or `.mlp`) to patch a sub-module output instead.
- **Block attention:** `{"type": "block_attention", "layer": 7, "heads": [7, 21] | "all", "from": "question",
  "to": "result_body"}`. The `from` tokens cannot attend to the `to` tokens at that layer, for those heads. Several
  specs stack.
  - This is the direct causal test of (a).
  - It also removes the result's evidence along that path, so always report the move as well as the start's slope.
- **Free-text prompts:** `{"text": "..."}` in any prompt list. Build variants by editing a practice case's prompt
  text. Get the text from `data/harness/practice.jsonl`: `tests[test]["B"]` / `["pairs"][wording]["P"|"N"]`.

## 5. Deliverables (write to `<out>/work/REPORT.md`; keep `<out>/work/NOTEBOOK.md` as you go)

1. **For Q1 and Q1b:** your account of the mechanism as a chain, from which text feature, through which
   heads / layers / positions, to the loss of the start at the answer. Give numbers at each link.
2. **Grade every claim:**
   - **verified (causal):** an intervention changes the start's slope as the claim predicts, and you report the
     effect on the move too;
   - **observed:** correlation or attribution only;
   - **undetermined:** say which experiment would decide it.
3. **Re-test one claim from §2 yourself,** with your own causal test, and report whether it holds.
4. **Report evidence against your account** with the same weight as evidence for it. Negative results are results.
   For example: blocking attention does not restore the start, or no single text feature is necessary.
5. **Q1c:** same route on both sides, or not.

## 6. Rules

- **Budget:** 40 score calls and 25,000 probe prompts. The server refuses anything over it. A score call scores the
  current model (with any edit or interventions) on all practice cells. Use it to check that an intervention moves
  the pull as you expect, not for routine probing.
- **Work only on the practice cases** in `data/harness/practice.jsonl`. Any prompt you write must use those cases'
  histories.
- **Do not edit** `harness/` or the server's budget and log files. Put your scripts and data in `<out>/work/`.
- **If the server is restarted, nothing is loaded:** no edit and no interventions. Check `status`.
- No weight edits are needed this round. You may use `apply` for a test edit if a claim needs one (for example
  "this head's query weights cause it").
