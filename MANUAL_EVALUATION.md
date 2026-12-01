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
   sources, even well-known ones. *To be re-tested.*
3. **Partial answers.** New prompt rule: answer the part the sources cover and
   say what is missing, instead of refusing. *To be re-tested.*
4. **Duplicates.** Titles are now compared using letters and digits only.
5. **Display.**
   - Formulas are drawn instead of shown as raw LaTeX.
   - The answer counter updates immediately.

## Next step

Prompt rules reduce these problems but do not remove them. The next step is an
automatic **citation-faithfulness check**: after an answer is written, a second
model call checks every sentence against the abstract it cites, and the website
marks the unsupported sentences.
