# Manual evaluation of the answers

**Date:** 1 December 2026
**System:** the public website (hybrid search, top 5 papers, `openai/gpt-oss-20b` via Groq)

The automatic test (Precision@10) measures only the search results. It does
not check the written answers. So I asked 5 questions on the live website and
checked every cited sentence against the abstract of the paper it cites.

Each question tests something different:

| # | Question | What it tests |
|---|---|---|
| 1 | How did ATLAS and CMS discover the Higgs boson? | A well-covered topic |
| 2 | What did Super-Kamiokande discover about atmospheric neutrinos? | Exact numbers |
| 3 | What did heavy-ion experiments learn about the quark-gluon plasma? | Experiment or theory? |
| 4 | Did the LHC find supersymmetric particles? | A trap: the true answer is "no" |
| 5 | Is there a fifth force of nature? | Proposals presented as facts |

## Checks

For each answer I asked three questions:

1. **Correct:** is it scientifically correct?
2. **Supported:** is every cited sentence really in the cited abstract?
3. **Invented:** does it add anything that is not in the sources?

## Results

| # | Correct | Supported | What happened |
|---|---|---|---|
| 1 | Yes | Partly (~70%) | Date, mass and the LHC were in source [1]. The decay channels $H\to\gamma\gamma$ and $H\to ZZ\to 4\ell$ were **not**; they came from the model's own knowledge. |
| 2 | Yes | Yes (100%) | Every number matched its source exactly (for example $\sin^2 2\theta > 0.82$ and $5\times10^{-4} < \Delta m^2 < 6\times10^{-3}\,\text{eV}^2$). |
| 3 | Partly | No (~60%) | The sources (1992, 1996) describe the *search* for the plasma and *proposed* signatures. The answer said experiments "have shown" it, and named jet quenching and collective flow, which neither abstract mentions. |
| 4 | Yes | Yes | No invented discovery. But it refused to answer, although source [5] states that the data "are consistent with the Standard Model" and gives mass limits. **Too cautious.** |
| 5 | Yes | Yes | Before the prompt fix it claimed "observational support for a fifth force". After the fix it called MOND and emergent gravity "theoretical models … not yet established". |

## Findings

- **Citation validity was 100%.** The answers never cited a source that did not exist.
- **Citation faithfulness was 3 out of 5.** A valid citation does not prove the
  sentence comes from that source. The model sometimes adds true, well-known
  facts and puts a source number on them. This is dangerous: a wrong fact would
  look just as trustworthy.
- **The behaviour is not consistent.** It said *more* than the sources (question 3)
  and *less* than the sources (question 4).
- **Faithfulness and clarity pull in opposite directions.** In question 2 the
  answer never says that neutrinos have mass, the main meaning of the result,
  because the abstract does not say it.
- **Search problems seen by hand:**
  - two copies of the same paper whose titles differed only by spaces (`s=7` and `s = 7`);
  - for an "experiments" question, mostly theory papers were retrieved.

## Fixes made

1. **Overclaiming.** New prompt rules:
   - keep each source's level of certainty;
   - do not conclude more than the sources say.

   Question 5 shows the effect.
2. **Outside facts.** New prompt rule: leave out facts that are not in the
   sources, even well-known ones.
3. **Partial answers.** New prompt rule: answer the part the sources cover and
   say what is missing, instead of refusing.
4. **Duplicates.** Titles are now compared using letters and digits only.
5. **Display.**
   - Formulas are drawn instead of shown as raw LaTeX.
   - The answer counter updates immediately.

## Re-test after the fixes (regression check)

After the fixes I re-ran the automatic checks and asked the questions again.

**Automatic checks.** Nothing changed:

- Search Precision@10 was the same for all five methods (BGE semantic: still 65%).
- The relevance threshold still separates the two groups. The lowest physics
  question scored 0.676 and the highest unrelated question 0.563, so the
  suggested value is 0.619 and the current value 0.62 stays.
- "chocolate cake" is still refused, and the refusal does not use an answer.
- Removing duplicates took the collection from 5,345 to 5,341 papers.

**Answers, before and after the fixes:**

| # | Before | After | Change |
|---|---|---|---|
| 1 Higgs | ~70% supported | ~90% supported | **Better.** All four decay channels now come from a cited source ([5] lists ZZ\*, WW\*, diphoton and b-bbar). One phrase about invariant-mass peaks is still unsupported. |
| 2 Super-K | 100% | 100% | **Same.** Formulas are now drawn correctly. |
| 3 QGP | ~60% | ~50% | **Worse.** Jet quenching and flow are gone, but the answer said RHIC and LHC had "measured" signatures, although [1] and [2] (1992, 1996) call them *future* experiments. It also said "experiments have shown" for [4], which is a theoretical estimate ("we estimate… a plasma which *may* be formed"). |
| 4 SUSY | refused | answered | **Better.** It reports that the ATLAS data "are consistent with the Standard Model" and gives the mass limits. The first sentence still generalises from one search to "the LHC". |
| 5 Fifth force | fixed | fixed | **Stable.** "Both are hypotheses; neither has been confirmed." |

**What this shows:**

1. **The same question can give a better or a worse answer on another run.**
   Prompt rules help on average, but they cannot guarantee a faithful answer.
2. **The most dangerous answer is the one that looks best.** In the second
   QGP answer, every sentence had a real citation, but the meaning was changed
   (theory presented as experiment).
3. **The question itself can push the model.** "What did *experiments* learn"
   assumes there are experimental results. The model then presents theory
   papers as experiments. This is a *false premise* in the question.
4. **A guess of mine turned out wrong.** I first thought the Higgs decay channels
   came from the model's memory. Checking source [5] showed they were in it.
   Every claim has to be checked against the abstract, not judged by intuition.

## Step 7: automatic source check

After every answer, a second model (`openai/gpt-oss-120b`) checks each cited
sentence against the abstracts it cites. The website then shows the sentences
that are not fully supported. The answer model and the check model have separate
free daily quotas, so the limit of 60 answers per day stays.

**Measuring the checker.** The checker is a language model too, so I measured it
on 12 hand-labelled sentences (`evaluate_faithfulness.py`). Six have a problem
found by a human, and six are correct.

| Version | Problems caught | False alarms | Agreement |
|---|---|---|---|
| 1: "is this sentence in the source?" | 4 of 6 | 0 of 6 | 10 of 12 |
| 2: list every detail, then find each one in the source | **6 of 6** | **0 of 6** | **12 of 12** |

**Version 1** missed both Higgs sentences. The source said "numerous decay
channels". The checker knew which channels these are, so it accepted the
specific names. It made the same mistake as the answer model.

**Version 2** makes the checker:

1. list each specific detail (names, numbers, channels, how certain the claim is);
2. find words in the source that state it;
3. report the details it cannot find.

The code also turns "supported" into "partly" whenever the checker reports a
missing detail.

**On new answers it had never seen.** I asked the QGP question twice more on the
public website. In these two answers the checker judged 7 sentences. It flagged
all 5 sentences that had a real problem and raised no false alarm. Once it said
"unsupported" where "partly" was more accurate: source [3] gives heavy-flavor
hadrons as a *probe*, but does not say what the measurements *showed*.

**Version 3: sentences without a citation.** Both new QGP answers began with an
uncited sentence ("Heavy-ion experiments have shown that a deconfined QGP is
produced"). This was the biggest overclaim in each answer, and it was never
checked. Now such sentences are checked against all five abstracts. I added 3
uncited sentences to the test set (one real overclaim, one correct summary, one
introduction with no claim):

| Version | Problems caught | False alarms | Agreement |
|---|---|---|---|
| 3: also checks uncited sentences (15 sentences) | **7 of 7** | 1 of 8 | 14 of 15 |

- The checker caught the uncited overclaim.
- It left the introduction alone.
- The one false alarm: it marked the correct Higgs sentence as "partly" because
  "proton-proton collisions" seemed missing. But the abstract does mention
  proton-proton collisions. In the previous run the same sentence was
  "supported".

**Version 4: summary sentences.** On the live website, version 3 still accepted
an uncited first sentence: "Heavy-ion experiments have established several key
properties of the QGP." My own prompt had told the checker to accept
introductions without a claim, and it read this overclaim as an introduction.
The exemption is now narrower: a sentence that says what research or experiments
have shown, found, established or measured is always a claim to check. I added
the missed sentence to the test set:

| Version | Problems caught | False alarms | Agreement |
|---|---|---|---|
| 4: narrower exemption (16 sentences) | **8 of 8** | 1 of 8 | 15 of 16 |

The real introduction ("Two lines of work are relevant here:") is still accepted.

The one false alarm is again the Higgs sentence and "proton-proton
collisions", now in two runs out of three. Looking closer, the checker may be
right. The abstract mentions proton-proton collisions only for the later 13 TeV
data, not for the 2012 discovery. So my label "ok" for this sentence is itself
debatable.

So the checker is not fully stable from run to run, and a stricter checker
sometimes flags a correct detail. I accept this trade-off: a false "partly"
only asks the reader to look again, while a missed overclaim misleads them.

**Limits of this result:**

- 12 sentences is a small test set.
- I wrote half of them myself, and changed the prompt after seeing the results
  on the same set, so the result may be too optimistic.
- Version 2 sometimes says "unsupported" where "partly" fits better (for
  example, the Higgs channels were in [2], and only the mass-peak detail was
  missing). It still finds a problem in these sentences, so the warning is shown.
- The next check of the checker should use new sentences from new answers that
  it has never seen.

## Next step

Prompt rules reduce these problems but do not remove them, so Step 7 (above)
adds an automatic **citation-faithfulness check**. This was the plan for it:

- after an answer is written, a second model call checks every sentence
  against the abstract it cites;
- the website marks the sentences that are not supported.

The answers above, now labelled, are a ready test set for that check. A
further prompt rule, to be tested later: if the question assumes something the
sources do not support (for example, that a theory paper is an experiment),
say so.
