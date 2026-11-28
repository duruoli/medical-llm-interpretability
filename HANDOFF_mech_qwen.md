# Mechanism round: Qwen3.5-9B. What in a negative result re-writes the patient's start, and why only negative?

You are a research agent with a GPU server holding Qwen3.5-9B. Your job this round is to **explain a mechanism,
not to repair it**. There is no score to push down. What you deliver is a set of claims about how the network
works, each backed by a causal test.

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
  - p is the share of the patient's starting belief that does **not** reach the answer.
  - Qwen: p ≈ 0.8 on the negative side and ≈ 0.2 on the positive side.
- **Decomposition:** `F = B + move − p·(B − mean B) + r`.
  - move = mean push;
  - r = what the start does not predict. r is stable per patient, a second route for patient information.
  - This round is about why the start's route is blocked under N and not under P.
- **Architecture.** Layers 3, 7, 11, 15, 19, 23, 27, 31 are full softmax attention (`self_attn`). The others are
  linear attention (`linear_attn`, a gated delta rule with a recurrent state).

## 2. What is already established

Read `PREVIOUS_ROUND_REPORT.md` (in this repo) first. The previous agent's scripts and lab notebook are in
`/projects/p53430/medllm/pullfix_qwen/out/work/` (read-only for you). See `an6.py`, `an8.py`, `an9.py`,
`an11.py`–`an17.py` and the a19 swap reconstruction.

**Established:**
1. **The start is still decodable at the answer position under N** (R² ≈ 0.75), **but in a different code.**
   - A readout trained on pending prompts transfers to N prompts with corr 0.40–0.48 and slope ≈ 0.13–0.15.
   - The two readouts share cos ≈ 0.38.
   - On P prompts the N readout reads B with the opposite sign (slope −0.15 to −0.22), so the N code is
     result-specific.
2. **The writer units read the old code.** The Yes/No selector heads (a23 h0/1/5/6/9, a27 h11/12/13/15) and the
   neurons m24 #9226, m26 #4632, m27 #5179/#2411 align with the pending-code readout (cos up to 0.21) and are
   orthogonal to the N code (|cos| ≤ 0.03). Their gain is unchanged (a27 h13: 0.158 / 0.148 / 0.178 under
   B / N / P).
3. **Under N every feeder of the selector heads' query goes silent on the start.**
   - a27's Yes−No query logit has B-slope +1.31 (B) / +0.74 (P) / +0.01 (N).
   - It is fed by a22, a19, m22 and m18–m20.
   - P keeps the start through a different mix (relatively more a19 and m22, less a22).
4. **a19 swap test** (CPU reconstruction): a19's output along the belief direction has slope 0.287 (B), 0.037 (N).
   - With only the N query: 0.155. With only the N keys/values: 0.170.
   - So the negative result acts both on the answer-position query and on the states of the post-result tokens.
5. **Adding back the patient deviation of the feeders** (a18, a19, a20, a22, m18, m19, m20, m22 together, N only)
   lowers the pull 0.818 → 0.503, and the writers resume. Singly they do almost nothing.
6. **The loss is local to the last two (answer-forming) positions.** At other suffix tokens, N and P keep similar
   patient variance.
7. **Rejected:**
   - linear-attention state decay at the result tokens (P decays more than N);
   - the attention output gate (swapping it does nothing);
   - attention mass on the history (unchanged);
   - projecting out the mean "negative" direction at L18 (pull unchanged).

**Not determined:** which feature of the negative-result tokens drives the re-coding in L17–22, and how the linear
layers a18 / a20 / a22 take part.

## 3. Your questions

**Q1. What in a negative result re-writes the start?** Find the feature and the route.
- **Text side:** write your own result-line variants for practice cases. Examples:
  - negation words ("no", "without", "negative for");
  - a normal finding described without any negation ("The appendix is normal in calibre");
  - the disease name kept or removed;
  - "Negative." alone;
  - a negated positive ("not consistent with X");
  - a positive phrased with a negation word ("no longer normal").

  Which variants give an N-like pull (start slope ≈ 0) and which a P-like one?
- **Network side:** where is the re-coding first visible (layer × position), and which components write it?
  Candidates are the result / suffix positions in L17–22, the linear layers a18 / a20 / a22, and a19's query versus
  keys.

**Q2. Why only the negative side?**
- Find the first layer and position where P and N differ in how much start the feeders carry.
- Then use swap tests to find what makes the difference: patch question / instruction / last states, or sub-module
  outputs, from a P prompt into the matching N prompt (same case, same wording) or the reverse.
- Separate "negation" from "evidence against the disease" with the Q1 text variants:
  - does a positive written with negation words get pulled?
  - does a negative written without them escape?

## 4. Tools (server; `python -m harness.client --help`)

The tools from the earlier rounds are all still here: logits, acts, attrib, intervene (add / project / patch /
ablate / patch_units), apply / reset, weights, score.

New this round:
- **`segments` prompts.json:** token ranges of setting, history, history_body, result, result_body, question,
  instruction, last and template_pre/post. Free.
- **`attn` spec.json:** `{"prompts": [...], "queries": ["last"], "layers": [19, 23]}`. Gives the softmax attention
  weights from those query tokens to every token, per head (full-attention layers only), saved as .pt
  (attn[layer] = [heads, query tokens, T]).
- **Patch by segment:** `{"type": "patch", "layer": 19, "positions": "segment:question"}` plus `"patch_from"` on each
  prompt. Replaces that segment's states (output of decoder layer 19) with the source prompt's. The segment's text
  must be identical in both (question, instruction, last and history are).
  - Use `"module": "model.layers.18.linear_attn"` (or `.mlp`, `.self_attn`) for a sub-module output.
  - For a single position use `"positions": [-1]` (counted from the end).
- **Block attention:** `{"type": "block_attention", "layer": 19, "heads": "all" | [..], "from": "last", "to":
  "result_body"}`. Full-attention layers only. The linear layers cannot be blocked this way; patch their outputs
  instead. It also removes the result's evidence along that path, so always report the move as well as the start's
  slope.
- **Free-text prompts:** `{"text": "..."}`. Build variants by editing a practice case's prompt text. Get it from
  `data/harness/practice.jsonl`: `tests[test]["B"]` / `["pairs"][wording]["P"|"N"]`.

## 5. Deliverables (write to `<out>/work/REPORT.md`; keep `<out>/work/NOTEBOOK.md` as you go)

1. **For Q1 and Q2:** your account as a chain, from which text feature, through which components / layers /
   positions, to the re-coded start at the answer. Give numbers at each link.
2. **Grade every claim:**
   - **verified (causal):** an intervention changes the start's slope as the claim predicts, and you report the
     effect on the move too;
   - **observed:** correlation or attribution only;
   - **undetermined:** say which experiment would decide it.
3. **Re-test one claim from §2 yourself,** with your own causal test, and report whether it holds.
4. **Report evidence against your account** with the same weight as evidence for it. Negative results are results.
5. **A table of the text variants:** variant, side it is written for, median start slope (or pull) over the cells
   you tested, and n.

## 6. Rules

- **Budget:** 40 score calls and 25,000 probe prompts. The server refuses anything over it. Use score calls to check
  that an intervention moves the pull as expected, not for routine probing.
- **Work only on the practice cases** in `data/harness/practice.jsonl`. Any prompt you write must use those cases'
  histories.
- **Do not edit** `harness/` or the server's budget and log files. Put your scripts and data in `<out>/work/`.
- **If the server is restarted, nothing is loaded:** no edit and no interventions. Check `status`.
- No weight edits are needed. Use `apply` only for a test edit that a claim needs.
