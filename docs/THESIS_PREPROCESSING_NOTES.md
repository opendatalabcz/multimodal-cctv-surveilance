# Thesis Notes: Photometric Preprocessing & 3-Condition Evaluation Design

These notes capture the methodological rationale for the photometric preprocessing feature and its evaluation protocol, intended for integration into **Chapter 6 (`Latex/text/6_implementation.tex`)** and **Chapter 7 (`Latex/text/7_evaluation.tex`)** once the benchmark runs complete.

---

## 1. Interactive Pipeline Design (Chapter 6 — Implementation)

- **Three independently toggleable stages (`configs/agent.yaml` and Config panel UI):**

  1. **Bilateral denoising (`denoise`):** $5\times5$ edge-preserving bilateral filter ($\sigma_s = 2.0$, $\sigma_r = 18.0$) applied strictly to the luminance channel ($Y$ in $\text{YCbCr}$). Suppresses sensor noise and flat-region $8\times8$ JPEG macroblock mosquitoes while keeping sharp intensity transitions across vehicle silhouettes and architectural contours intact.
  2. **Contrast Limited Adaptive Histogram Equalization (`clahe`):** $8\times8$ tile grid with clip limit $2.0$ and bilinear inter-tile interpolation on the luminance channel ($Y$), leaving chrominance ($C_b, C_r$) unmodified. Expands local dynamic range in dark underpasses, night aprons, and shadowy waterhole treelines without shifting scene hue/saturation or turning uniform pure-black night sky grey.
  3. **Unsharp masking (`sharpen`):** Reconstructed RGB unsharp mask ($r = 1.2\text{ px}$, $\text{strength} = 110\%$, $\text{threshold} = 3$) to accentuate soft edges on H.264/HLS video livestreams while ignoring low-amplitude flat-region variations below the threshold.
- **Canonical execution order (`Denoise -> CLAHE -> Sharpen`):**
  Regardless of the order in which switches are toggled in the UI, enabled stages always execute in this fixed order so that local contrast expansion (CLAHE) and high-frequency edge boosting (unsharp mask) do not amplify upstream compression or sensor noise.
- **Artifact fidelity & caching isolation:**

  - Preprocessed frames are written as sibling JPEGs (e.g. `*_denoise_clahe.jpg`) and passed *both* to the VLM and to the chat UI / `cctv-eval` archive (`images/`). Human graders therefore score factual correctness against the exact pixel representation inspected by the model while retaining the raw frame on disk.
  - Offline catalog scene analysis (`Analyze missing` / `Re-analyze all`) continues to inspect raw camera stills so cached descriptions and scene tags in `configs/cameras.yaml` remain invariant to runtime UI toggles.

### Places to update in `6_implementation.tex`

- **Table 6.1 (`tab:design-decisions`, row "Input representation"):** Update from *"omits classical enhancement (CLAHE, denoising)"* to note that raw JPEG stills (`detail: high`) remain the default baseline while an optional luminance-space photometric chain (`Denoise -> CLAHE -> Sharpen`) is exposed in `configs/agent.yaml`, the Config panel, and `cctv-eval`.
- **Listing 6.2 (`lst:agent-yaml`) & Section 6.3:** Mention the `preprocessing` configuration block (`denoise`, `clahe`, `sharpen`).

---

## 2. Why `Denoise + CLAHE` (Without Unsharp Mask) Was Selected for `preproc-on` (Chapters 6 & 7)

When choosing the preset for the automated `preproc-on` benchmark condition across the 27-camera catalogue, **Bilateral Denoise + CLAHE** (`denoise: true, clahe: true, sharpen: false`) was selected over the full three-stage chain for three empirical reasons grounded in the dataset's actual camera feeds:

1. **Pre-existing ISP oversharpening and $8\times8$ JPEG macroblocking on Prague municipal stills (22 of 27 cameras):**
   Inspecting the $720\times576$ Prague road stills (e.g., Nuselský most `camera_404033`) shows strong hardware/ISP edge halos around 5–10 px distant vehicles combined with coarse JPEG block boundaries. Applying bilateral denoising before CLAHE smooths block mosquitoes while preserving vehicle boundaries, whereas appending unsharp masking after CLAHE compounds existing ringing halos around crowded traffic queues (`d1-traffic`, `prague-incidents`).
2. **Foreground IR spotlight texture on night wildlife feeds:**
   On infrared-illuminated night scenes (e.g., Namibia Safarihoek waterhole `qwvk5hbEJnY`), `Denoise + CLAHE` lifts distant tree lines and far-shore silhouettes cleanly without blowing out bright foreground rocks. Adding unsharp masking exaggerates high-frequency pebble and mud-ripple contrast in the IR spotlight, adding visual clutter without aiding animal detection.
3. **Clean hypothesis isolation (Section 5.2.1):**
   The central research question from Section 5.2.1 is whether local dynamic-range expansion (CLAHE) improves or degrades modern VLM scene understanding compared with raw stills. Pairing CLAHE only with light edge-preserving denoising prevents naive noise amplification while avoiding confounding edge-ringing artifacts from sharpening. (`Unsharp Mask` remains available in the interactive UI for soft 720p H.264/HLS livestream frames such as hazy airport views.)

---

## 3. Why a 3-Condition Single-Factor Ablation Was Chosen for `make eval` (Chapter 7)

Rather than bundling `tools-on` and `preproc-on` into a single combined run (2 runs / 100 cases) or running a full $2\times2$ factorial grid (4 runs / 200 cases), `make eval` (`cctv-eval --compare-conditions`) executes **three isolated 50-case runs (150 cases total)**:

| Condition ID | External Tools (`internet`, `weather`) | Preprocessing (`denoise`, `clahe`, `sharpen`) | Analytical Purpose |
| :--- | :--- | :--- | :--- |
| `tools-off` | `false, false` | `false, false, false` (raw JPEG) | Control baseline (camera-only, unmodified frames) |
| `tools-on` | `true, true` | `false, false, false` (raw JPEG) | Isolates external tool augmentation (`web_search`, `get_weather`) against baseline |
| `preproc-on` | `false, false` | `true, true, false` (Denoise + CLAHE) | Isolates photometric enhancement on pure visual perception without external weather/web hints confounding answers |

- **Avoids confounding:** Bundling external tools and image preprocessing into one "enhanced" run would make it impossible to tell whether answer changes stem from Open-Meteo/web context or from pixel-level contrast enhancement. Keeping external tools disabled in `preproc-on` forces every model to rely strictly on visual evidence.
- **Controls live evaluation cost and manual grading effort:** Compared with a $2\times2$ factorial matrix (200 turns), the 3-arm star ablation against the shared `tools-off` baseline saves 25% of API cost, wall-clock drift across live feeds, and manual 1–5 rubric grading workload while answering both independent research questions cleanly.
