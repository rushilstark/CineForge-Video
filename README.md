# CineForge: Composable Multi-Agent AI Video Editing Engine

CineForge is a state-of-the-art, **decentralized multi-agent AI video editing engine** designed to automatically edit, style, and synchronize raw video footage to a target soundtrack. 

Moving away from legacy rule-based templates or unstable monolithic end-to-end models, CineForge decomposes the complex creative task of video editing into a collaborative ecosystem of specialized algorithmic agents combined with rigorous mathematical optimizations.

---

## Architecture & Core Pipeline

```mermaid
graph TD
    A[Raw Video + Music Upload] --> B[Scene Detection & Feature Extraction]
    A --> C[Music Beat & Energy Analysis]
    B --> D[Tripartite Agent Orchestrator]
    C --> D
    
    subgraph D [Tripartite Agent Ecosystem]
        D1[Playwriter Agent <br/> Macro Planning & Disjoint Set Allocation] -->|Structural Blueprint & Constraints| D2[Editor Agent <br/> TOPSIS, DTW & Viterbi Optimization]
        D2 -->|Proposed Sequence| D3[Reviewer Agent <br/> Smoothness & Constraint QA Check]
        D3 -->|Fails Metric| D1
    end
    
    D3 -->|Approved| E[FFmpeg Kinematic & Render Layer <br/> MCFI, Split-Toning, VFX & Text]
    E --> F[Final Stylized Video]
```

---

## 1. Tripartite Agent Ecosystem
The heart of the engine is decentralized into three primary agents in `core/orchestrator.py`:

*   **The Playwriter (Macro-Planner):** Establishes the temporal framework. It segments the soundtrack into macro-musical blocks (Intro, Verse, Chorus, etc.) based on audio energy. To guarantee progression and prevent repetition, it uses **Disjoint Set Allocation** to assign mutually exclusive scene pools to each musical block.
*   **The Editor (Micro-Executor):** Receives the Playwriter's constraints. It optimizes the selection and arrangement of clips within each block using a combination of **TOPSIS** multi-criteria selection and **Viterbi sequence optimization** (VSO) to find the globally optimal chronological sequence of shots.
*   **The Reviewer (QA Assessor):** Evaluates the Editor's proposed cut. It checks if disjoint constraints are violated and calculates the mathematical **Smoothness Metric**:
    $$\text{Smoothness} = \frac{\text{Duration}(\mathcal{V})}{1 + \text{Interruptions}(\mathcal{V})}$$
    If the sequence fails the thresholds (due to bad chronological flows or abrupt micro-cuts), the Reviewer rejects the sequence, injects negative constraints, and triggers a feedback loop forcing the Editor to regenerate the scene block.

---

## 2. Advanced Mathematical Optimization
CineForge replaces arbitrary heuristic scores with formal mathematical models:
*   **TOPSIS (Pareto-Optimal Selection):** Evaluates clips geometrically across four dimensions: Face Presence, VLM Semantic Match, Visual Aesthetics, and Motion Match. It ranks clips by their proximity to the theoretical "Ideal" choice and distance from the "Anti-Ideal."
*   **Dynamic Time Warping (DTW):** Dynamically warps the pacing grid of the video to align perfectly with the music's irregular `BeatGrid` using `librosa.sequence.dtw`. This prevents pacing drift even if the song's BPM varies.
*   **Viterbi Sequence Optimization:** Solves the sequence ordering problem globally. It builds a transition probability matrix modeling chronological progression and temporal diversity, and maps the best chronological path of clips.
*   **VLM Semantic Prompting:** Leverages `open_clip_torch` text features to match frame visual embeddings against style-specific descriptions (e.g. *"Professional cinematography, 35mm film, dramatic lighting"*) in a zero-shot fashion.

---

## 3. Kinematic & Render Layer (`core/effects.py` & `core/editor.py`)
To avoid heavy generative neural network models, CineForge offloads frame interpolation and rendering directly to FFmpeg:
*   **Motion-Compensated Frame Interpolation (MCFI):** For style profiles that demand smooth, fluid cuts (e.g., *Dreamy*), the engine uses FFmpeg's `minterpolate` filter with:
    *   `me_mode=bidir` (bidirectional motion estimation)
    *   `mc_mode=aobmc` (Adaptive Overlapped Block Motion Compensation) to drastically reduce edge warping artifacts
    *   `scd=none` to bypass scene-change checks and force organic, dream-like visual morphs between clips.
*   **Dynamic Effects & Grading:** Applies split-toning color LUTs, film grain, vignetting, halation (glow), and camera shake matched to beat thresholds. It also supports automated smart subtitle/text overlay rendering.

---

## 4. UI Layer (`app.py`)
The system is wrapped in a Gradio web application that lets users:
1.  Upload source video, background music, and an optional character photo.
2.  Pre-analyze and extract key candidates.
3.  Choose a preset Style Profile (*Hype*, *Cinematic*, *Dreamy*, *Chaotic*) to drive the agents.
4.  Generate and compare output cuts side-by-side.
