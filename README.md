<p align="center">
  <img src="assets/md_nodes_header_animated.svg" alt="ComfyUI_MD_Nodes - 71 Custom Nodes for Diffusion, Audio Mastering &amp; Workflow Ops" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Release-v1.6.0-00c8ff?style=flat-square" alt="Release v1.6.0" />
  <img src="https://img.shields.io/badge/Nodes-71%20Registered-38bdf8?style=flat-square" alt="71 Registered Nodes" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-10b981?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/License-GPL--3.0-f59e0b?style=flat-square" alt="GPL-3.0" />
  <a href="https://mdmachine.audio"><img src="https://img.shields.io/badge/Ecosystem-MDMAchine%20Audio-1d4ed8?style=flat-square" alt="MDMAchine Audio" /></a>
</p>

# ComfyUI_MD_Nodes

**71 open-source ComfyUI custom nodes** built by Alexander Allan (**MDMAchine Audio** / A&amp;E Concepts) for audio, image, and video diffusion workflows. Everything in this repository ships as readable GPL-3.0 Python source with no compiled binaries.

Originally built around **ACE-Step** audio generation pipelines, the pack covers custom ODE/SDE samplers, adaptive sigma schedulers, projected guidance, broadcast-grade audio mastering and LUFS normalization, tensor NaN/outlier guardians, hardware safety monitors, and batch workflow automation.

---

## Suite At a Glance

| Domain | Nodes | Key Capabilities |
| :--- | :---: | :--- |
| **Diffusion Samplers, Schedulers &amp; Guidance** | 14 | PingPong FBG/Lite/Basic, AMED solver, Hybrid Adaptive &amp; GITS Boomerang schedulers, Noise Decay, APG Guider, FSampler, TPG |
| **Audio Mastering, Broadcast LUFS &amp; Editing** | 13 | Auto Master Pro, Adaptive AutoEQ, modular Gain/EQ/Comp/Limiter chain, LUFS Normalizer, Stereo Width, Spectrum Analyzer, AAPS export |
| **ACE-Step XL Engine &amp; Inpainting** | 4 | ACE-Step XL loader &amp; latent processor, audio-to-audio sigma denoise slicing, generative audio fill inpainting |
| **Guardians &amp; System Safety** | 8 | NaN/Image/Audio tensor repair guardians, Universal Latent Sanitizer, Model State Reset, VRAM Canary, LLM VRAM Manager, GPU Thermal Guard |
| **Prompting, Wildcards, Text &amp; LoRA** | 6 | Nested wildcard prompt builders, Scene Genius LLM orchestrator, dynamic LoRA stacker, text file loader &amp; context bus |
| **Saving, Filenames, Seeds, Cache &amp; YAML** | 12 | Smart token filename builder &amp; counter, metadata-embedded media save, seed archival, conditioning disk cache, YAML config nodes |
| **Logic, Math, Masking, Noise &amp; Maintenance** | 14 | Boolean/5-way/string switches, int/float math, timeline latent masking, LFO modulation, 5-layer noise blending, latent visualizer, repo tools |
| **Total Registered (`__init__.py`)** | **71** | **100% pure Python source (GPL-3.0), ComfyUI Nodes 2.0 compatible** |

---

## Complete Node Catalog (71 Registered Nodes)

Every node class below is verified directly against `__init__.py` and `comfyui.json`. Click any section to expand its full table.

<details>
<summary><strong>1. Diffusion Samplers, Schedulers, Guidance &amp; Optimization (14 nodes)</strong></summary>

| Node Class | Display Name | Role |
| :--- | :--- | :--- |
| `PingPongSamplerNodeFBG` | MD: PingPong FBG (Full Control) | Ancestral sampler with Feedback Guidance, YAML config support, and step-level steering |
| `PingPongSamplerNodeBasic` | MD: PingPong Basic (Presets) | Preset-driven PingPong sampler for quick setup |
| `PingPongSamplerNodeLite` | MD: PingPong Lite (Classic) | Lightweight classic PingPong sampler variant |
| `MD_AMED_Sampler` | MD: AMED Solver (Corrected Euler) | Second-order corrected Euler ODE solver balancing render speed and fidelity |
| `HybridAdaptiveSigmas` | MD: Hybrid Scheduler (Advanced) | Multi-zone adaptive sigma schedule splitting macro structure and fine detail allocation |
| `HybridAdaptiveSigmas_Basic` | MD: Hybrid Scheduler (Basic) | Streamlined Hybrid Adaptive sigma scheduler |
| `HybridAdaptiveSigmas_Lite` | MD: Hybrid Scheduler (Lite) | Minimal Hybrid Adaptive sigma scheduler |
| `MD_GITS_Scheduler` | MD: GITS Scheduler (Boomerang) | Curvature-weighted boomerang schedule concentrating steps where the latent moves fastest |
| `NoiseDecayScheduler_Custom` | MD: Noise Decay Scheduler (Advanced) | Custom parameterized noise decay curve scheduler |
| `SigmaConcatenate` | MD: Sigma Concatenate | Joins two sigma schedules sequentially for multi-stage sampling |
| `SigmaSmooth` | MD: Sigma Smooth | Applies smoothing across sigma transitions to prevent step discontinuities |
| `APGGuiderForked` | MD: APG Guider | Adaptive Projected Guidance with sigma-scheduled CFG, momentum, and scale control |
| `FSampler` | MD: FSampler (Speed Patcher) | Model patcher enabling conservative or aggressive step-skipping acceleration |
| `MD_ApplyTPG` | MD: Apply TPG (Token Perturbation) | Attention-level token perturbation to break repetitive structural artifacts |

</details>

<details>
<summary><strong>2. Audio Mastering, Broadcast LUFS &amp; Editing (13 nodes)</strong></summary>

| Node Class | Display Name | Role |
| :--- | :--- | :--- |
| `MD_AutoMasterNode` | MD: Audio Auto Master Pro | One-node mastering processor with 3-band dynamics, stereo imaging, and automatic gain staging |
| `MD_AudioAutoEQ_Adaptive` | MD: Audio Auto EQ (Adaptive) | Spectral analysis and corrective EQ to clear mud, boxiness, or upper-mid harshness |
| `MasteringChainNode` | MD: Mastering Chain (Full) | Complete modular mastering strip in a single pass |
| `MD_Mastering_Gain` | MD: Mastering Gain | Precision input/output gain staging stage |
| `MD_Mastering_EQ` | MD: Mastering EQ | Dedicated mastering equalizer stage |
| `MD_Mastering_Compressor` | MD: Mastering Compressor | Glue and dynamic control compressor stage |
| `MD_Mastering_Limiter` | MD: Mastering Limiter | Final peak ceiling limiter stage |
| `MD_LUFS_Normalizer` | MD: LUFS Normalizer | Integrated loudness normalization targeting Spotify, YouTube, and EBU R128 specs |
| `MD_Stereo_Width_Controller` | MD: Stereo Width Controller | Mid/side stereo field narrowing and widening control |
| `MD_Audio_Spectrum_Analyzer_Enhanced` | MD: Audio Analyzer (Report + LUFS) | Quantitative audio diagnostics report including integrated LUFS and spectral balance |
| `MD_Audio_Spectrum_Visualizer` | MD: Audio Spectrum Visualizer (Plot) | Renders spectrum plots directly to ComfyUI image tensors |
| `AdvancedAudioPreviewAndSave` | MD: Advanced Audio Preview &amp; Save | Final audio output node with WAV/FLAC/MP3/OPUS export, LUFS presets, waveform plot, and workflow JSON embedding |
| `MD_AudioSimpleEditor` | MD: Audio Simple Editor | Trims, slices, and applies linear or exponential fades to audio tensors |

</details>

<details>
<summary><strong>3. ACE-Step XL Engine &amp; Audio Inpainting (4 nodes)</strong></summary>

| Node Class | Display Name | Role |
| :--- | :--- | :--- |
| `MD_ACE_XLLoader` | MD: ACE-Step XL Loader | Loads ACE-Step base, SFT, and turbo UNet variants with architecture detection, adapter support, and AuraFlow shift |
| `MD_ACE_XLLatentProcessor` | MD: ACE-Step XL Latent Processor | Pre- and post-processes ACE-Step XL audio latents inside custom pipelines |
| `MD_ACE_SigmaDenoisePatcher` | MD: ACE Sigma Denoise Patcher | Slices any existing sigma schedule for audio-to-audio restyling while preserving timing structure |
| `MD_ACE_LatentInpaintMask` | MD: AceStep Audio Generative Fill | Masks a chosen timeline window in an audio latent to regenerate only that segment |

</details>

<details>
<summary><strong>4. Guardians, Sanitization &amp; Hardware Safety (8 nodes)</strong></summary>

| Node Class | Display Name | Role |
| :--- | :--- | :--- |
| `MD_NaN_Guardian` | MD: NaN Guardian | Detects and repairs NaN/Inf values in latent tensors before downstream nodes fail |
| `MD_Image_Guardian` | MD: Image Guardian | Sanitizes image tensors against NaN/Inf corruption and extreme spikes |
| `MD_Audio_Guardian` | MD: Audio Guardian | Protects audio output chains from non-finite samples and digital full-scale bursts |
| `MD_LatentSanitizer` | MD: Universal Latent Sanitizer (Audio/Video/Image) | Clamps extreme latent outliers before VAE decode to prevent static pops and decode artifacts |
| `MD_ModelStateReset` | MD: Model State Reset (Anti-Static) | Clears stale model internal state between runs to prevent residual static buildup |
| `MD_VRAMCanary` | MD: VRAM Canary (Memory Guardian) | Monitors available VRAM headroom and warns or intervenes before OOM crashes |
| `LLMVRAMManager` | MD: LLM VRAM Manager | Unloads or coordinates local LLM VRAM usage around diffusion generation passes |
| `GPUTemperatureProtectionEnhanced` | MD: GPU Temp Protect | Tracks GPU thermals via NVML and pauses queue execution when temperatures exceed limits |

</details>

<details>
<summary><strong>5. Prompting, Wildcards, Text &amp; LoRA (6 nodes)</strong></summary>

| Node Class | Display Name | Role |
| :--- | :--- | :--- |
| `WildcardPromptBuilder` | MD: Wildcard Prompt Builder | Builds structured prompts with nested wildcard expansion |
| `UniversalWildcardOrchestrator` | MD: Universal Wildcard Orchestrator | Multi-slot wildcard orchestration for repeatable batch variations |
| `SceneGeniusAutocreator` | MD: Scene Genius Autocreator | Automated scene and prompt builder with optional local Ollama / LM Studio routing |
| `AdvancedTextNode` | MD: Advanced Text Input | Multi-line text input node with workflow formatting utilities |
| `TextFileLoader` | MD: Text File Loader | Loads prompt banks or notes directly from local text files |
| `MD_DynamicLoRAStacker` | MD: Dynamic LoRA Stacker (Style Butler) | Dynamically stacks and weights multiple LoRA adapters from one clean interface |

</details>

<details>
<summary><strong>6. Saving, Filenames, Seeds, Conditioning &amp; YAML (12 nodes)</strong></summary>

| Node Class | Display Name | Role |
| :--- | :--- | :--- |
| `AdvancedMediaSave` | MD: Advanced Media Save | Saves image and media outputs with structured paths and embedded metadata |
| `EnhancedSeedSaver` | MD: Enhanced Seed Saver | Logs and archives successful seeds alongside run parameters |
| `MD_AdvancedSeedGenerator` | MD: Advanced Seed Generator | Deterministic, incremental, and randomized seed control |
| `SmartFilenameBuilder` | MD: Smart Filename Builder | Composes clean token-based output paths and filenames |
| `FilenameCounterNode` | MD: Filename Counter | Sequential counter helper for batch output naming |
| `FilenameTokenReplacer` | MD: Filename Token Replacer | Substitutes dynamic metadata tokens into file path templates |
| `MD_SaveConditioning` | MD: Save Conditioning | Caches encoded conditioning tensors to disk to skip repeated text encoding |
| `MD_LoadConditioning` | MD: Load Conditioning | Loads cached conditioning tensors directly back into workflows |
| `MD_YAML_Generator` | MD: YAML Configuration Tool | Generates and validates human-readable YAML node configs |
| `MD_YAML_Utils` | MD: YAML Utils (Architect) | Parses, merges, and extracts fields from YAML configuration files |
| `MD_WorkflowContextBus` | MD: Universal Context Bus | Carries shared workflow state cleanly across complex graphs |
| `MD_EmptyLatentRatioSelector` | MD: Empty Latent Ratio Select | Creates empty latents from preset aspect ratios and resolution targets |

</details>

<details>
<summary><strong>7. Logic, Math, Masking, Noise, Modulation, Visualization &amp; Maintenance (14 nodes)</strong></summary>

| Node Class | Display Name | Role |
| :--- | :--- | :--- |
| `MD_AnySwitch` | MD: Any Switch (Boolean) | Universal boolean-controlled 2-way type-agnostic router |
| `MD_MultiSwitch` | MD: Multi-Way Switch (5-Path) | 5-input index-selected workflow signal switch |
| `MD_String_Logic` | MD: String Logic (Router) | Conditional string comparison and text routing |
| `MD_Math_Add` | MD: Math Add (Int/Float) | Dual int/float addition node |
| `MD_Math_Subtract` | MD: Math Subtract (Int/Float) | Dual int/float subtraction node |
| `MD_Math_Multiply` | MD: Math Multiply (Int/Float) | Dual int/float multiplication node |
| `MD_Math_Divide` | MD: Math Divide (Int/Float) | Dual int/float division node with zero-division guard |
| `MD_Latent_Time_Mask` | MD: Latent Time Mask (Timeline Director) | Generates temporal masks along audio or video latent timelines |
| `MD_LFO_Generator` | MD: LFO Generator (Automator) | Low-frequency oscillator waveforms for automated parameter sweeps |
| `MD_CustomNoiseGenerator` | MD: Custom Noise Generator | Structured noise tensor synthesis beyond standard Gaussian noise |
| `MD_MultiNoiseBlender` | MD: Noise Blender (5-Layer) | Weighted 5-layer noise blending for fine texture and cadence steering |
| `ACE_LatentVisualizer` | MD: Latent Visualizer | Visualizes multi-channel audio/diffusion latents as diagnostic plots |
| `MD_RepoMaintenance` | MD: Repo Fortress | Repository inspection and safe rollback helpers for custom node setups |
| `MD_GlobalUpdateManager` | MD: Global Update Architect | Coordinated update management across installed custom node packs |

</details>

---

## Standalone Companion Repositories

Several specialized diffusion solvers, schedulers, and audio VAE decoders originally prototyped alongside MD_Nodes now ship as dedicated standalone repositories (all GPL-3.0):

| Repository | Focus |
| :--- | :--- |
| [MDMAchine/MD-Diffusion-Suite](https://github.com/MDMAchine/MD-Diffusion-Suite) | 65 unified diffusion algorithms (20 guiders, 19 schedulers, 25 solvers + commons) in Lua, plus 3-runtime C++20 / Python / ComfyUI flagships |
| [MDMAchine/STORM-Sampler](https://github.com/MDMAchine/STORM-Sampler) | STORM adaptive hybrid ODE solver (STORK4 + DPM++3M) with LookBack SNR smoother |
| [MDMAchine/MD-Trajectory-Anchor](https://github.com/MDMAchine/MD-Trajectory-Anchor) | Stateful latent path stabilizer preventing drift, tonal shift, and mid-schedule oscillation |
| [MDMAchine/MD-Wave-Suite](https://github.com/MDMAchine/MD-Wave-Suite) | Psychoacoustic scheduler (v1.2) and Phase Inversion guider (v1.2) for flow-matching audio diffusion |
| [MDMAchine/MD-Causal-Scheduler](https://github.com/MDMAchine/MD-Causal-Scheduler) | 14-mode causal sigma scheduler with LINA time-axis warp |
| [MDMAchine/MD-HAP-Scheduler](https://github.com/MDMAchine/MD-HAP-Scheduler) | Hamiltonian action-principle potential-well sigma scheduler |
| [MDMAchine/MD-Audio-VAE-Tiled](https://github.com/MDMAchine/MD-Audio-VAE-Tiled) | Tiled VAE decoder for long-form audio with LSS, HPC, and SCE |

---

## HOT-Step-CPP Upstream Integration

Many of the core audio diffusion algorithms here have also been contributed upstream to [HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP), a native C++ inference runtime with a Lua plugin system maintained by [scragnog](https://github.com/scragnog). Upstream contributions include the PingPong solver, Causal and HAP schedulers, STORM Guidance V2, the STORM sampler core, Seed Manager UI, and tiled audio decoder DSP improvements. If you run HOT-Step-CPP, those plugins ship natively with the runtime.

---

## Installation

### ComfyUI Manager (Recommended)

Search for **MD_Nodes** inside ComfyUI Manager, click **Install**, and restart ComfyUI.

### Manual Install

```bash
cd path/to/ComfyUI/custom_nodes
git clone https://github.com/MDMAchine/ComfyUI_MD_Nodes.git
cd ComfyUI_MD_Nodes
pip install -r requirements.txt
```

Restart ComfyUI after installation.

### Requirements

- **Python:** 3.10+
- **ComfyUI:** Current release (Nodes 2.0 compatible)
- **PyTorch:** 2.0+ with CUDA
- **Audio &amp; DSP:** `soundfile`, `librosa`, `pyloudnorm`, `pedalboard`
- **Visualization:** `matplotlib`
- **Optional acceleration:** `flashinfer` (install the wheel matching your local CUDA/PyTorch version; see [`requirements.txt`](requirements.txt))

---

## License

**GPL-3.0-or-later** - full readable Python source, no compiled binaries in this release.

- Free to use in personal and commercial workflows.
- Free to audit, modify, and redistribute under GPL-3.0 terms.
- Your generated outputs (audio, images, video) are always 100% yours.

See [`LICENSE.md`](LICENSE.md) for full details.

---

## Credits &amp; Support

| Contributor | Role |
| :--- | :--- |
| **MDMAchine (Alexander Allan)** | Architecture, node suite, DSP &amp; HOT-Step-CPP plugins |
| **scragnog** | HOT-Step-CPP maintainer and upstream collaboration |
| **blepping** | Original PingPong and APG concepts |
| **c0ffymachyne** | Audio I/O and signal processing research |
| **Community** | Testing, bug reports, and workflow feedback |

- **Bug reports &amp; feature requests:** [GitHub Issues](https://github.com/MDMAchine/ComfyUI_MD_Nodes/issues)
- **Workflow help &amp; discussion:** [GitHub Discussions](https://github.com/MDMAchine/ComfyUI_MD_Nodes/discussions)
- **Website:** [https://mdmachine.audio](https://mdmachine.audio)

---

## MDMAchine Audio Ecosystem

Part of the broader [MDMAchine Audio](https://mdmachine.audio) DSP and local audio generation ecosystem:

- **[MDMAchine Audio](https://mdmachine.audio)** - Native C++ physics-modeled VST3/AU/CLAP mastering and synthesis suite (THERMION, FRACTURE, DIAMOND, EQUILIBRIUM, FIDELITY X, POTENTIAL).
- **[BALANCE](https://github.com/MDMAchine/BALANCE)** - Free loudness, true-peak, stereo, and spectrum reference meter.
- **[BOUNCE](https://github.com/MDMAchine/BOUNCE)** - Open-source (MPL-2.0) Rust DSP + Flutter BS.1770-4 offline audio converter and analyzer.
- **[HOT-STEP LINK](https://github.com/MDMAchine/hs-link)** - Open-source (AGPL-3.0) DAW plugin and standalone bridge for local AI music generation.
- **Open Diffusion &amp; Audio Math (GPL-3.0):** [MD-Diffusion-Suite](https://github.com/MDMAchine/MD-Diffusion-Suite), [MD-Trajectory-Anchor](https://github.com/MDMAchine/MD-Trajectory-Anchor), [MD-Wave-Suite](https://github.com/MDMAchine/MD-Wave-Suite), [STORM-Sampler](https://github.com/MDMAchine/STORM-Sampler), [MD-HAP-Scheduler](https://github.com/MDMAchine/MD-HAP-Scheduler), [MD-Causal-Scheduler](https://github.com/MDMAchine/MD-Causal-Scheduler), and [MD-Audio-VAE-Tiled](https://github.com/MDMAchine/MD-Audio-VAE-Tiled).
