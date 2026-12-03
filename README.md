# Sentinel Spike-Recovery Verification for Offline Voice Answer Systems in Oral Languages

> **Note:** This README is an ultra-condensed summary of the research reports published by Unpatentable.org. To view the full innovation documentation and explore the complete research, use the links at the bottom of this document.

**Domain:** [Human-Centered Technologies](https://unpatentable.org/innovation/?domain=human-centered-technologies)
**Subdomain:** [Shared Intelligence](https://unpatentable.org/innovation/?domain=human-centered-technologies&subdomain=shared-intelligence)

---

### Why We Invented This Technology
People who speak low-resource and mainly oral languages, many of them unable to read, cannot ask a question in their own language and get a trustworthy spoken answer on health, farming or legal matters. One 2026 Gerontologist paper puts older adults alone who speak non-English, low-resource languages at more than 1 billion; my search found no total speaker count, so the full size is uncertain. The harm is moderate per person but broad: missed danger signs, late diagnoses and crop losses, and it weakens every health, agricultural and disaster programme that depends on informing people. If nothing changes, the gap widens as services move to AI interfaces built on a few dozen languages. It is newly addressable because open models such as Meta's Omnilingual ASR (1,600+ languages) now make transcription feasible from small data, leaving the open gaps as accuracy on domain terms, error detection without labelled test data, and offline use on cheap phones.

### The Innovation
## Abstract
Sentinel Spike Recovery (SSR) lets a community build and continuously verify a textless, offline voice answer system from about four hours of local speech. It borrows matrix-spike quality control and dilution-to-threshold olfactometry from odour analysis, treating every live question as an unknown sample. The phone digitally re-mixes consented community recordings of known meaning ("sentinels") into the caller's own background noise and level, then re-runs retrieval on them. Sentinels come from speakers whose voices resemble the caller's and from the concepts most confusable with the retrieved answer. The counted recoveries form a measured, per-query local confusion matrix. It gates answering, selects the remedy, and supports field accuracy audits without storing or transcribing user speech.

## Background & Prior Work
Voice services for oral-language communities (Avaaj Otalo, CGNet Swara, IVR hotlines) depend on human moderators or keypad menus. Textless research systems show retrieval without transcripts: DUAL, SpeechDPR, and query-by-example search with self-supervised features for endangered languages. None measures correctness at deployment. Existing reliability methods are model-internal: confidence classifiers on recogniser features (US 7,003,456), calibration under noise (arXiv 2509.07195), test-time augmentation and conformal prediction. Noise-aware methods use a live noise estimate to select or adapt models (US 6,631,348; parallel model combination), not to measure accuracy. FADE (Schädler et al., 2016) simulates speech-reception thresholds with a recogniser, but offline.

SSR differs in what it measures. Per query, it tests how labelled, known-truth speech from similar voices fares in the caller's actual acoustic conditions, around the specific hypothesis returned. The result is a count, not a self-reported score.

## Competitive Landscape & Strategic Edge
Large multilingual models (Meta MMS, Whisper, Google USM) and deployers (Viamo, Digital Green's Farmer.Chat) evaluate with word error rate, which presupposes an orthography, transcribers and a central laboratory. Their runtime confidence is a self-report from the same model that fails on elderly or dialect voices. The blind spot is that in-the-wild error for unwritten languages goes unmeasured unless user audio is harvested and labelled. SSR's edge is that the few hours used to build the system double as its verification instrument. It needs no text, no connectivity, and no user audio leaving the phone. Its outputs are counts and decibels of headroom that a non-literate committee can audit by listening.

## Core Concept
**Corpus and retriever.** A qualified health or extension worker records C = 150–400 vetted answers (15–60 s each) and one canonical question per answer (a "concept"). S = 20–40 consenting speakers, stratified to include at least five aged 60+, both sexes and every local dialect, each ask every question once in their own words (2–4 s). At 200 concepts × 24 speakers × 3 s this is about 4 h. A frozen self-supervised encoder sized for 1–2 GB-RAM Android phones produces features at 16 kHz; DistilHuBERT (~23.5 M parameters, int8-quantised) or the Whisper-tiny encoder are candidates. A mean-pooled intermediate layer passes through one trained linear projection (768→128, ~98 k weights, prototypical loss, speaker-disjoint folds) and is matched by cosine similarity to concept prototypes. Only the projection is trained, on a laptop CPU. Sentinels stored as Opus at 24 kbit/s occupy about 43 MB.

**Offline certification (the "anosmia map").** Olfactometry expresses odour strength as dilutions-to-threshold, not as chemistry. SSR likewise expresses reliability as the decibels of dilution a concept survives. In leave-one-speaker-out rotation, each held-out utterance is mixed with 10–20 min of locally recorded ambient noise (market babble, rain on metal roofing, engines, livestock) at SNR rungs {clean, 21, 15, 9, 3 dB}. A logistic psychometric function is fitted per concept c and voice stratum v. It yields:
- T50(c,v), the SNR at 50 % correct retrieval;
- the clean recovery rate r_off(c,v);
- false-capture rates q_off(B→c);
- a rival list R(c) of the three concepts absorbing most errors.

Cells with poor clean recovery are "specific anosmias": term–voice combinations the model cannot hear. They are repaired by recording more speakers of that stratum, by merging c with its rival into a disambiguation node, or by routing to a human. Each cell holds few trials. Eight correct of eight gives a one-sided 90 % Clopper–Pearson lower bound of only 0.75, so certification alone is coarse and runtime evidence is required.

**Runtime spike construction.** For each query the phone performs five steps:
1. It keeps 0.8 s pre-roll and 0.5 s post-roll of non-speech audio (energy VAD on a ring buffer) as noise sample n. It estimates noise power P_n, active speech level L, and SNR_q = 10·log10((P_s+n − P_n)/P_n).
2. It retrieves the top-1 concept A.
3. It computes a voice descriptor: median F0 (autocorrelation, 60–400 Hz), F0 variability, syllable rate from envelope peaks, spectral tilt, and a pooled first-layer encoder vector. It selects the k = 4 nearest bank speakers by standardised distance.
4. It draws sentinels: n_A = 4 recordings of A (one per neighbour) and n_B = 2 recordings each of two rivals, taken from R(A) and the live second-best.
5. It forms each spike y_i = clip(g_i·(e ∗ x_i) + ñ). Here e is a 1/3-octave equaliser matching the sentinel's long-term spectrum to the query's (bounded ±10 dB), g_i sets active level to L, and ñ is n tiled with random circular shifts and 20 ms cross-fades. The clip step reproduces converter saturation.

Mixing is purely digital; nothing is played aloud. The eight spikes (~24 s of audio) are encoded while the canonical question for A is echoed back to the caller for confirmation.

**Counting and gating.** Let h be the number of A-sentinels returned as A, and f_B the number of rival-B sentinels returned as A. Offline rates at the rung nearest SNR_q enter as Beta priors worth w = 4 pseudo-trials:
- s ~ Beta(w·r_off + h, w·(1−r_off) + n_A − h)
- q_B ~ Beta(w·q_off + f_B, w·(1−q_off) + n_B − f_B)

A conservative positive predictive value uses the 10th percentile of s and the 90th of each q_B:

PPV_low = π_A·s_0.1 / (π_A·s_0.1 + Σ_B π_B·q_B,0.9 + π_rest·ρ_A)

The priors π come from smoothed local usage counts (uniform initially). ρ_A is the offline residual false-capture rate from unlisted concepts. The answer plays only if PPV_low ≥ τ. Default τ is 0.85 for informational concepts. For action-critical ones (dosing, pesticide dilution, danger signs) it is 0.95 plus mandatory echo-back confirmation. τ is tuned on leave-one-speaker-out data. For critical concepts, a second rung re-mixes the A-sentinels with noise raised 6 dB; surviving it demonstrates at least 6 dB of headroom.

**Diagnosis-specific remedies.** The failure pattern selects a pre-recorded prompt:
- **Noise failure** (low h with SNR_q < T50 + 6 dB): "move somewhere quieter, hold the phone closer, ask again."
- **Confusion failure** (high f_B): the canonical questions of A and B are played and a keypress or yes/no is accepted.
- **Voice failure**: menu fallback, human referral, and an invitation to donate recordings. This triggers on an uncertified cell, or when the caller's nearest-speaker distance exceeds the bank's 95th-percentile leave-one-out distance ("out of panel"). The analogy is to EN 13725 panellists who fall outside the n-butanol sensitivity range.

**Field audit without user audio.** The phone logs only {concept, stratum, SNR bin, h, f, PPV_low, outcome, echo-back yes/no}, synchronised by SD card or Bluetooth. Comparing PPV_low bins with echo-back confirmation rates validates the proxy itself. A gap above 0.10 in any bin of ≥50 queries flags an unrepresentative bank and triggers a recording drive.

**Optional embodiments.** An acoustic-loopback variant plays sentinels through the loudspeaker to capture room reverberation; its risks are loudspeaker non-linearity and disturbance. A three-listener triangle test (ISO 4120 style) can validate sentinel labels before certification.

## Physics & Logical Feasibility
Additive ambient noise superposes linearly at a microphone below clipping, so digital re-mixing reproduces the additive component of the caller's conditions. Sentinels carry their own recording noise, which makes the spiked SNR slightly worse than the live one; the estimate is biased conservatively. Three effects are not reproduced: Lombard changes in speech produced in noise, reverberation, and non-linear handset processing. The last is mitigated by using Android's UNPROCESSED or VOICE_RECOGNITION audio sources. The echo-back comparison loop exists to detect the residual mismatch.

Compute is 24 s of audio through a ~23.5 M-parameter int8 encoder. At an estimated real-time factor of 0.2–0.3 on quad-core Cortex-A53 hardware this takes roughly 5–7 s, inside the echo-back window. This figure is an estimate requiring benchmarking; slower phones use fewer spikes. Eight trials cannot establish high accuracy alone, hence the explicit prior fusion.

## Implementation Readiness & Key Constraints
The work divides into three phases.
- **Months 0–6:** open-source laptop builder and Android reference app using existing open encoders, with simulation on public multi-speaker corpora using held-out speakers and real recorded noise.
- **Months 6–18:** pilots in two languages with health and agricultural extension partners. The measurements are the agreement of PPV_low with echo-back confirmations and with newly recruited speakers.
- **Months 18–36:** a server-side variant for IVR lines serving feature phones over the 8 kHz telephone channel.

Constraints are answer vetting under existing ministry or NGO content-approval processes, informed consent and community governance for sentinel voices, encoder coverage of the language family, and the closed answer set. Out-of-scope questions must fall through to referral. No new hardware or components are required.

## Utility & Purpose
SSR addresses silent failure. A system that confidently plays the wrong dosing or pesticide answer is worse than none. Communities get three things: a way to know before launch which terms and whose voices the system cannot hear; a per-question measured basis for answering, clarifying or declining; and continuing evidence of field accuracy without surveillance of users. Immediate beneficiaries are community health workers, agricultural extension services, disaster-preparedness programmes and language communities without a standard orthography. Elderly and dialect speakers benefit most, because their under-representation becomes a visible, repairable entry in the anosmia map.

## Potential Applications & Impact
Near-term uses include maternal and child health danger-sign lines, livestock and crop-pest advisories, safe water and pesticide handling instructions, and early-warning information in local languages. The same mechanism generalises to any closed-set recogniser lacking ground truth in deployment. Examples are voice interfaces for people with atypical speech, wake-word and command systems in factories, and auditing of commercial voice assistants for demographic disparity.

As an enabling technology, SSR supplies a transcript-free evaluation unit: recovery counts and decibels of headroom per term and voice stratum. Funders, ministries and communities can require it of any voice system. This could shift low-resource speech work from leaderboard error rates toward locally certified reliability, and it gives recording drives a precise target, the uncertified cells.

## Market/Adoption Feasibility (If Applicable)
Costs are a laptop, existing low-cost Android phones, and roughly 30–50 person-hours of recording and content vetting per language-domain pack (estimate). Distribution fits current practice: APK and data packs shared by SD card, Bluetooth or occasional connectivity. Enabling factors are openly licensed self-supervised encoders, on-device int8 inference runtimes, and existing NGO extension networks. Barriers are the closed answer set, encoder speed on the oldest handsets, and the organisational effort of stratified recruitment. Commercial voice-AI vendors would plausibly seek protection for runtime reliability gating of this kind, which is the reason for open publication.

## Risk & Counterarguments
Sentinels are proxies. A caller's own articulation, Lombard speech or reverberation may fail where similar voices pass, as in chemistry, where added spikes imperfectly mimic native analyte. The echo-back loop detects this but does not prevent it. Small per-query counts make the gate prior-dependent, and mis-set priors could over-admit. The extra compute lengthens interactions. Voice banks raise consent, re-identification and voice-cloning concerns; governance and revocation procedures are essential. Health content carries liability, so the system must present vetted information and referrals, not diagnosis. Finally, an adversarial or careless builder could record unrepresentative speakers, yielding an optimistic map for the wrong population.

## Open Questions & Future Research Directions
- How closely does PPV_low track true accuracy across languages, tonal systems and handset families?
- What are the minimal sentinel counts and the best voice-descriptor metric for selecting neighbours?
- Can blind reverberation estimates or recorded Lombard sentinels narrow the gap between spiked and native speech?
- Can sequential testing stop early when evidence is decisive, reducing compute?
- How should sentinel banks be shared across neighbouring dialects, and how do human-panel thresholds on the same dilution ladder compare with machine thresholds?
- Does the approach extend to open-ended generative answers, where "recovery" needs a semantic definition?
- Can the certification map become a procurement criterion for voice systems?

## Novelty Threshold Justification
**Medium Novelty** (cross-domain synthesis). The closest art found either estimates confidence from recogniser-internal predictors ([US 7,003,456](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7003456)), calibrates confidence offline under synthetic noise ([arXiv 2509.07195](https://arxiv.org/pdf/2509.07195)), or uses measured ambient noise to select models ([US 6,631,348](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6631348)). None of the three searches returned a disclosure of the central mechanism. That mechanism is per-query digital replay of known-truth sentinels, voice-matched to the caller and targeted at the hypothesis and its rivals, inside the caller's captured acoustic conditions, to count a local confusion matrix that gates answering. The audio-free field audit built on it was likewise not found. Three searches cannot prove absence.

## References & Prior Art Checks
From recall:
- EN 13725 (dynamic olfactometry); ASTM E679; ISO 4120 (triangle test)
- Schädler et al., FADE, JASA 2016
- Gales & Young, parallel model combination, 1996
- Patel et al., Avaaj Otalo, CHI 2010
- Chang et al., DistilHuBERT, ICASSP 2022

Found by search:
- [DUAL](https://arxiv.org/html/2203.04911v1)
- [SpeechDPR](https://arxiv.org/pdf/2401.13463)
- [Query-by-example search for endangered languages](https://arxiv.org/html/2103.14583)
- [Calibrating overconfidence in noisy ASR](https://arxiv.org/pdf/2509.07195)
- [US 7,003,456](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7003456)
- [US 6,631,348](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6631348)
- [US 7,165,028](https://patents.google.com/patent/US7165028)
- [Matrix-spike QC explainer](https://owlsoil.eu/blogs/news/matrix-spikes-recovery-laboratory-quality-controls)

**Prior art searched:**
1. Query: "predict speech recognition accuracy at runtime by mixing known reference utterances with live estimated ambient noise, probe utterances confidence estimation". Used: arXiv 2509.07195, US 7,003,456, US 6,631,348. No direct hit.
2. Query: "\"matrix spike\" OR \"standard addition\" OR \"spike recovery\" analogy speech recognition confidence in-situ known sentinel utterances injected background noise patent". Used: US 7,165,028 and the matrix-spike explainer. No direct hit.
3. Query: "textless speech-to-speech retrieval spoken question answering unwritten low-resource language offline phone few hours speech self-supervised query-by-example health agriculture". Used: DUAL, SpeechDPR, arXiv 2103.14583. Retrieval components exist; no verification mechanism found.

---

### About the Reports
Each innovation on Unpatentable.org is published as a three-part open documentation set:
- **Innovation Report** – the master blueprint describing the first principals concept, mechanism, and rationale behind the invention.
- **Implementation Guide** – a step-by-step, practical manual detailing how to build or prototype the innovation. Includes estimated cost breakdown.
- **Industry Impact Report** – an analytical overview exploring the potential economic, industrial, and societal effects of the innovation.

Together, these documents form a complete public disclosure package — enabling researchers, developers, and policymakers to understand, replicate, and build upon each invention.

---

### Explore this Innovation
- [Innovation Report](https://unpatentable.org/innovation/sentinel-spike-recovery-verification-for-offline-voice-answer-systems-in-oral-languages)
- [Implementation Guide](https://unpatentable.org/innovation/implementation-guide-sentinel-spike-recovery-verification-for-offline-voice-answer-systems-in-oral-languages)
- [Industry Impact Report](https://unpatentable.org/innovation/industry-impact-report-sentinel-spike-recovery-verification-for-offline-voice-answer-systems-in-oral-languages)

### Download PDFs
- [Innovation Report (PDF)](https://unpatentable.org/wp-content/uploads/2026/12/Sentinel-Spike-Recovery-Verification-for-Offline-Voice-Answer-Systems-in-Oral-Languages.pdf)
- [Implementation Guide (PDF)](https://unpatentable.org/wp-content/uploads/2026/12/Implementation-Guide-Sentinel-Spike-Recovery-Verification-for-Offline-Voice-Answer-Systems-.pdf)
- [Industry Impact Report (PDF)](https://unpatentable.org/wp-content/uploads/2026/12/Industry-Impact-Report-Sentinel-Spike-Recovery-Verification-for-Offline-Voice-Answer-System.pdf)

---

**Timestamps:**
- [View Main Innovation Report on Arweave](https://arweave.net/CI8r-n3II8VRGGFuryec85iFGz1f0ZXy91_EHpr_ORk)
- [View Implementation Guide on Arweave](https://arweave.net/60GP7D5PxVJkjg0KQUZrusUqJ9ZzfpKujGVqnu5VoVs)

**Suggested Citation:**
> Unpatentable.org (2026). *Sentinel Spike-Recovery Verification for Offline Voice Answer Systems in Oral Languages.* Defensive Publication Series.
> https://unpatentable.org/innovation/sentinel-spike-recovery-verification-for-offline-voice-answer-systems-in-oral-languages

---

```json
{
  "domain": "Human-Centered Technologies",
  "subdomain": "Shared Intelligence",
  "published": "2026-12-03",
  "arweave_main_tx": "CI8r-n3II8VRGGFuryec85iFGz1f0ZXy91_EHpr_ORk",
  "license": "CC BY 4.0",
  "arweave_implementation_tx": "60GP7D5PxVJkjg0KQUZrusUqJ9ZzfpKujGVqnu5VoVs",
  "value_unlocked": "$41B"
}
```

Unpatentable.org is a public library of timestamped defensive publications —
open innovations released into the commons to prevent monopolization, democratize knowledge, and accelerate human progress.

License: CC BY 4.0
