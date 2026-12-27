# NEQR Quantum Image Watermarking with Reversible Quantum Logic

[![CI](https://github.com/chauhansachin13/neqr-quantum-watermarking/actions/workflows/ci.yml/badge.svg)](https://github.com/chauhansachin13/neqr-quantum-watermarking/actions/workflows/ci.yml)
[![Live demo](https://github.com/chauhansachin13/neqr-quantum-watermarking/actions/workflows/pages.yml/badge.svg)](https://chauhansachin13.github.io/neqr-quantum-watermarking/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Qiskit](https://img.shields.io/badge/qiskit-%E2%89%A51.0-6929c4.svg)](https://qiskit.org/)
[![Version](https://img.shields.io/badge/version-3.3-black.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Try it now, nothing to install: [open PhotoShield in your browser](https://chauhansachin13.github.io/neqr-quantum-watermarking/).**
Protect a photo, edit it like an attacker, and watch the edit being found and
repaired. Python runs inside the page; your photo is not uploaded anywhere.

A complete, tested implementation of a **simulation-level quantum image
watermarking framework** built on the **Novel Enhanced Quantum Representation
(NEQR)** and **reversible quantum arithmetic**: the Reverse Parallel Adder (RPA),
Reverse Parallel Subtractor (RPS), Dividing-4 (D4) and Quantum Equal (QE)
modules. It includes an **AI-assisted attack classifier** that identifies which
image-processing attack a watermarked image suffered.

**v1** reproduces the design published in *AI-assisted simulation-based quantum
image watermarking using NEQR and reversible quantum logic* (Array 31, 2026,
101035) as faithfully as the paper allows. **v2** and **v3** extend the paper's
limitations and future-work list:

* a keyed, **blind**, forgery-resistant watermark (`46.37 dB` with `keyed-opt`, `2⁻¹⁶` MAC in 8×8 `recovery-dual`);
* **dual-partner tamper localisation with companded-Haar self-recovery**;
* **hardware-efficient & log-depth CLA circuits** (`44` qubits lean Cuccaro, `69` qubits shallow Brent-Kung CLA) plus **true NEQR superposition & Grover tamper oracle circuits**;
* a **NISQ feasibility study** including **ALAP-scheduled T1/T2 thermal relaxation + idle decoherence** on IBM-style lattices;
* a **162-d multi-domain forensic classifier**, and (new in 3.7) a **cover-conditioned open-set detector** evaluated with disjoint fit / calibrate / test cover groups;
* consistency checks of reported numbers;
* **PhotoShield**, an upload-first web app: protect a photo, edit it, and see the edit found and repaired;
* a **semi-fragile** scheme (new in 3.3) that survives an innocent JPEG save and still locates a real edit.

Everything runs on classical hardware. No quantum advantage is claimed.

<p align="center">
  <img src="docs/images/app_1_choose.jpg" width="100%" alt="PhotoShield first page: an upload box and a row of sample photos">
  <br><em><code>qwm ui</code> opens PhotoShield. The first page is one upload box.</em>
</p>

| The photo is protected | Edit it like an attacker | The edit is found and repaired |
|---|---|---|
| ![Original and protected photo side by side](docs/images/app_2_protected.jpg) | ![Edit tools next to the photo](docs/images/app_3_edit.jpg) | ![Edited photo, edit map and repaired photo](docs/images/app_4_result.jpg) |

## Highlights of v2

| | Reference design | This repository (v2) |
|---|---|---|
| Verification | needs the stored reference watermark (131,072 bits per 256×256 image) | **blind**: key + nonce only, **0 false alarms** |
| Content edits that keep the LSBs | **0 %** detected | **99.6 %** (2×2 blocks), **99.97 %** (4×4 blocks) |
| Forgery without the key | possible (the watermark is a public function) | passes with probability **2⁻⁸** / **2⁻¹²** per block (measured 0.39 % / 0.023 %) |
| Repair of tampered regions | – | **self-recovery**: edited region 6–12 dB → **28–29 dB**, whole image → **≈ 40 dB** |
| Image quality at 2 bpp | 59.97 dB reported (above the 48.4 dB sphere-packing limit) | **44.2 dB** measured, SSIM 0.985, for the LSB, keyed and self-recovery schemes (literal rule: 41.2 dB) |
| Qubits per 2×2 block | 354 / 400 / 400 | **44 / 40 / 41** (keyed: 44 / 45), garbage-free, exact |
| Behaviour under hardware noise | not studied | Aer noisy simulation on heavy-hex: a block is right in **25 %** of runs at today's p2 ≈ 1e-3; **99 % needs p2 < 1e-5** (error correction) |
| Attack-type accuracy | 96.56 % (random split, raw pixels) | 99.1 % random split, **86.5 % / 88.9 % on unseen covers**; raw pixels 56 % |
| Unknown attacks | not studied | **51.6 %** flagged as unknown (AUROC 0.92) — fitted on a random split with every cover in training; under the disjoint-cover protocol of [section 4b](#4b-open-set-detection-measured-honestly-qwm-openset-benchmark) a max-probability gate reaches `0.42 ± 0.29` and a cover-conditioned background class `0.74 ± 0.23` |

The derivations, security argument and full tables are in
[docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md). The v1 module-by-module
description is in [docs/algorithm.md](docs/algorithm.md).

## Run it

There are three ways, from the easiest to the most complete.

**1. In the browser (nothing to install).** Open the
[live demo](https://chauhansachin13.github.io/neqr-quantum-watermarking/). It is the same app with the same Python code, running
inside the page. Protecting, editing, checking and repairing a photo, the AI
guess and the assistant all work there. Only the research tab needs the
installed app, because it runs real Qiskit circuits.

**2. On your computer with a double-click.** You need
[Python 3.10 or newer](https://www.python.org/downloads/) (on Windows, tick
*Add python.exe to PATH* in the installer).

1. On this page press **Code → Download ZIP** and unpack the ZIP.
2. Double-click the start file in the unpacked folder:
   **Windows:** `run_photoshield.bat` &nbsp;·&nbsp; **macOS:** `run_photoshield.command` &nbsp;·&nbsp; **Linux:** `./run_photoshield.sh`
3. The first run sets everything up (a few minutes). Then the browser opens
   with PhotoShield. Later runs start at once.

On macOS the first double-click may be refused because the file was
downloaded: right-click the file and choose *Open*.

**3. With pip (any system).**

```bash
pip install https://github.com/chauhansachin13/neqr-quantum-watermarking/archive/refs/heads/main.zip
qwm ui
```

On Windows it is cleanest inside its own environment:

```bat
py -m venv photoshield
photoshield\Scripts\python -m pip install https://github.com/chauhansachin13/neqr-quantum-watermarking/archive/refs/heads/main.zip
photoshield\Scripts\qwm ui
```

Every push is tested on Windows, macOS and Linux, and the start files are
run on all three (see [CI](.github/workflows/ci.yml)).

## Installation for development

```bash
git clone https://github.com/chauhansachin13/neqr-quantum-watermarking.git
cd neqr-quantum-watermarking
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Python ≥ 3.10. Tested with Qiskit 2.5 and qiskit-aer 0.17 (any Qiskit ≥ 1.0
works). The standard grayscale test images (Baboon, Peppers, Boat, House,
Airplane, ...) are downloaded on first use into `data/images/`
(`qwm download-images` fetches them all). The scikit-image samples and
synthetic images work offline (`--offline`).

## Quick start

```bash
qwm ui                        # PhotoShield web app on http://127.0.0.1:8765 (same as `qwm serve`)
qwm run                       # one-command complete paper + v2/v3 showcase (worked block, PSNR, NISQ, superposition)
qwm demo                      # worked 2x2 example + Sec. 3.5 inverse U^dagger|W>=|C>(x)|Wb> + 13q superposition
qwm superposition             # full NEQR superposition PPB, Grover tamper search, & 47q MPS verification
```

Blind, keyed watermarking (v2 / v3):

```bash
qwm embed peppers --mode keyed-opt --key "my secret" --nonce img-001 -o wm_opt.png
qwm verify wm_opt.png --mode keyed --key "my secret" --nonce img-001 --overlay map.png

qwm embed peppers --mode recovery-dual --key "my secret" --nonce img-001 -o wm_dual.png
qwm verify wm_dual.png --mode recovery-dual --key "my secret" --nonce img-001 --overlay map.png --recovered fixed.png
```

Base scheme and experiments:

```bash
qwm embed boat -o wm.png --mode opap --save-watermark wb.npy   # base scheme + OPAP (~46.4 dB)
qwm extract wm.png --reference wb.npy
qwm evaluate | attacks | quantum-metrics | classify | resources | draw     # v1 reproduction
qwm tamper-study | nisq --shallow --thermal | classifier-benchmark | paper-checks
bash scripts/reproduce_all.sh                                             # everything
```

### PhotoShield web app

`qwm ui` starts a small web app for a desktop browser. It needs nothing but
Python: the server is the standard library's HTTP server and the page is plain
HTML, CSS and JavaScript.

The [live demo](https://chauhansachin13.github.io/neqr-quantum-watermarking/) is the same page without a server. The Python package
is loaded into the page with [Pyodide](https://pyodide.org) and answers the
same requests through one shared dispatcher (`handle_api` in
[`qwm/web/server.py`](qwm/web/server.py), called by the HTTP handler and by
[`qwm/web/browser.py`](qwm/web/browser.py)), so the two builds cannot drift
apart. Protecting and checking a photo needs only numpy and OpenCV; a test
runs these flows with Qiskit, scikit-learn, scipy, scikit-image, matplotlib
and pandas blocked. The classifier of the demo is trained when the site is
built, inside the same Pyodide version the page uses
([`scripts/browser_check.mjs`](scripts/browser_check.mjs)).

| Page | What you do there |
|---|---|
| **Protect a photo** | Upload a photo or pick a sample. It is protected at once and can be downloaded. Then edit it (erase a part, paste an object, write text, draw with the mouse, add noise, save as JPEG) and press *Check this photo*: the edit is marked in red, the photo is repaired from its hidden backups and a Random Forest names the kind of change. |
| **Check a photo** | Upload a protected photo that was saved earlier and type its password. Nothing else is needed. |
| **How it works** | The six steps in plain words, and a short animation. |
| **Ask a question** | A local assistant that answers from the project's documents. |
| **For researchers** | All seven embedding modes, one 2×2 block through every circuit, the noise test and the checks of the base paper. |

A protected photo is a 256 × 256 grey PNG. It carries its *photo ID* (the
nonce, which is not secret) and its mode in a PNG text chunk, and the ID is
also part of the file name (`photoshield_<id>.png`). This is why a saved photo
can be checked with the password alone, also after it went through an editor
that drops the text chunk.

<p align="center">
  <img src="docs/images/app_5_check.jpg" width="80%" alt="Check a photo: a saved protected photo passes the check">
</p>

### Python API

```python
from qwm.data import load_image
from qwm.secure import SecureWatermark, SelfRecoveringWatermark

cover = load_image("peppers", 256)
srw = SelfRecoveringWatermark(key="my secret", nonce="img-001")
wm = srw.embed(cover)                       # 2 bpp, ~44.3 dB
edited = wm.copy(); edited[60:120, 80:140] = 0
res = srw.recover(edited)                   # blind: key + nonce only
res.tamper_map                              # (64, 64) bool, failed 4x4 blocks
res.recovered                               # repaired image
SecureWatermark("my secret", "img-001")     # 2x2 localisation, 8-bit tags

# the same operations as Qiskit circuits, one 2x2 block at a time
from qwm.circuits.lean import LeanGenerationCircuit
from qwm.circuits.secure import BlindVerificationCircuit
LeanGenerationCircuit([[50, 60], [48, 32]]).run()["watermark"]   # [1,1,0,0,1,1,0,1] with 44 qubits
BlindVerificationCircuit(wm[:2, :2], "k", "n", wm.shape, 0, 0).circuit.num_qubits  # 45
```

The base-scheme API (`qwm.watermark`, `qwm.circuits`, `qwm.metrics`,
`qwm.attacks`, `qwm.classifier`) is unchanged from v1.

## How it works

**Base design (v1, reproduced).**

1. Each 2×2 block is encoded as an NEQR state (8 intensity qubits and 2
   position qubits).
2. The watermark is generated from the block itself: pixel position bits (an
   RPA over each pixel's nibbles plus CNOT parities) XOR the rounded arithmetic
   average (RPA + D4).
3. The watermark is embedded into the two LSBs of every pixel (RPA / QE /
   Pauli-X) and extracted with RPS / QE / Pauli-X.
4. A Random Forest classifies which of nine attacks hit an image.

**Keyed blind authentication (v2).** The block's tag is
`Wb = g(MSB) ⊕ T_b·m ⊕ c_b`: the base content code of the 6 MSBs, XOR-ed with
a one-time Toeplitz MAC whose keyed matrix and mask come from SHAKE-256. The
MSBs are never modified, so the receiver recomputes the tag with the key and
compares it with the LSBs. Any edit fails the block; an attacker without the
key passes with probability 2⁻⁸.

**Self-recovery (v2).** Each 4×4 block stores 20 recovery bits for a keyed
partner block (the 5-bit RPA + D4 average of each 2×2 sub-block) and a 12-bit
MAC. A failed block is rebuilt from its partner's copy and interpolated on the
sub-block grid.

**Lean circuits (v2).** The lean circuits use:

* Cuccaro in-place adders;
* pixel position bits from half an adder
  (`PPB₁ = ⊕cᵢ`, `PPB₂ = parity(pixel) ⊕ c₃`);
* rounding as a carry-in and D4 as a relabelling of wires;
* Bennett uncomputation;
* relative-phase Toffolis whose phases cancel exactly.

## Results

All numbers come from the code in this repository (256×256 grayscale images,
Apple M4). Each subsection names the command that regenerates it.

### 1. Keyed blind authentication and self-recovery (`qwm tamper-study`)

20 images × 7 manipulations × 3 random edits (side = 20 % of the image side).
The table shows the block-level detection rate. The false-positive rate is
**0** for every scheme in all 1,320 runs.

| Manipulation | Base (needs reference) | Keyed 2×2 (blind) | Self-recovery 4×4 (blind) |
|---|---|---|---|
| Text overlay | 96.7 % | 99.5 % | 99.97 % |
| Blackout / object removal | 99.1 % | 99.6 % | 99.97 % |
| Copy-move | 99.1 % | 99.6 % | 99.96 % |
| Splice from another image | 99.1 % | 99.6 % | 99.97 % |
| **LSB-preserving splice** | **0.0 %** | **99.6 %** | **99.97 %** |
| Local blur | 99.3 % | 99.7 % | 99.96 % |
| Splice + re-embedded base watermark | 99.98 % | 99.99 % | 99.98 % |

| Self-recovery | Edited region: attacked → repaired | Whole image | Rebuilt from codes |
|---|---|---|---|
| Text overlay | 7.0 → 28.1 dB | 24.1 → 40.4 dB | 97 % |
| Blackout | 5.7 → 28.2 dB | 19.7 → 39.3 dB | 95 % |
| Copy-move | 12.4 → 29.0 dB | 26.4 → 39.8 dB | 96 % |
| Splice | 11.2 → 28.3 dB | 25.2 → 39.6 dB | 95 % |
| LSB-preserving splice | 11.2 → 28.9 dB | 25.3 → 39.8 dB | 96 % |

Quality at 2 bpp on the 20 images: base literal rule 41.17 dB, base LSB
44.17 dB, keyed 2×2 **44.16 dB**, self-recovery 4×4 **44.29 dB** (SSIM ≈ 0.985).
If the base scheme is checked blindly (recomputing its content code from the
received image), it flags 98.3 % of *untouched* blocks.

<p align="center"><img src="results/tamper/tamper_gallery.jpg" width="100%" alt="tamper localisation and self-recovery gallery"></p>

### 1b. Surviving an innocent JPEG save (`qwm robust-study`)

Every scheme above is fragile on purpose, so re-saving the photo as JPEG destroys the mark
everywhere: the keyed scheme loses **31.5 %** of its blocks at quality 100 and **98.9 %** at
quality 95, and the photo can no longer be checked at all. The report calls this out as the
reason the watermark cannot prove ownership after compression.

`--mode semifragile` (new in 3.3) closes that gap. Each 16 x 16 cell carries a keyed tag of
its own coarse content, written into mid-frequency DCT coefficients by dithered quantisation
index modulation. The tag is the same `ToeplitzMAC` the fragile schemes use, and the cell's
four blocks share it, so eight carriers per block give a 32-bit tag. Six 256 x 256 photographs:

| carrier bits per block | cell tag | quality | innocent JPEG Q95 | Q90 | Q85 | Q75 | a spliced cell caught |
|---|---|---|---|---|---|---|---|
| 2 | `2^-8`  | 40.57 dB | 0.00 % | 0.00 % | 0.26 % | 0.59 % | 100 % |
| 4 | `2^-16` | 38.95 dB | 0.00 % | 0.07 % | 0.20 % | 0.85 % | 100 % |
| 8 | `2^-32` | 34.77 dB | 0.20 % | 0.59 % | 1.24 % | 2.73 % | 100 % |

Written text is caught in 94 % of the cells it touches and an erased region in 100 %.

```bash
qwm embed camera --mode semifragile --key "my secret" --nonce img-001 -o wm.png
qwm verify wm.png --mode semifragile --key "my secret" --nonce img-001 --overlay map.png
qwm robust-study                      # reproduces the table above
```

The price of surviving compression is coarser localisation (16 x 16 cells instead of the
fragile scheme's 2 x 2 blocks) and one documented opening: the verifier reads 18 of each
block's 64 coefficients, so an attacker without the key can edit a block and restore those
18, which only 3 % of cells report. Because those 18 are the low frequencies, such a forgery
stays 24.0 dB from the protected image where a free splice reaches 12.8 dB. One limitation is documented and reported: a block of pure
black or pure white cannot hold a coefficient, so it is given headroom first, and anything
that still cannot be settled is counted in `unsettled_blocks`.

### 1c. How much is left to gain in self-recovery (`qwm recovery-limit --count 8`)

The dual-partner scheme spends 112 of each block's 128 payload bits on two compressed copies
of other blocks, so coding those copies better is the obvious next improvement. This study
bounds what that is worth, by running the ordinary repair twice: once for real, and once with
every tampered block repaired from the cover itself -- a payload of unlimited rate.

| spliced side | left alone | repaired | perfect payload | a better code could add at most | a backup survived |
|---|---|---|---|---|---|
| 20 % | 12.47 dB | 29.47 dB | 30.66 dB | **1.19 dB** | 99.7 % |
| 35 % | 11.30 dB | 25.97 dB | 28.04 dB | **2.07 dB** | 97.2 % |
| 50 % | 10.74 dB | 25.73 dB | 28.82 dB | **3.10 dB** | 91.8 % |

The repair is worth about 17 dB over leaving the edit alone, and at a fifth of the image a
perfect payload would add only 1.19 dB more. The headroom grows with the size of the edit
because more blocks lose *both* their partners and fall through to inpainting, not because
the code gets worse -- so the remaining gain is in coverage, not in code rate.

A three-level Haar code was built and measured against the shipped quadrant-wise one, and
**reverted**: at equal bits it is no better (27.79 dB against 27.96 dB at 68 bits), and the
split recommended for it loses at every tamper size tried. The negative result is recorded in
[CHANGELOG.md](CHANGELOG.md) rather than dropped.

### 1d. Where the recovery loss really was (`qwm recovery-limit --count 8`)

[1c](#1c-how-much-is-left-to-gain-in-self-recovery-qwm-recovery-limit---count-8) bounded what a better
recovery *code* could buy and found little. The loss was in **placement**: a uniform keyed
derangement puts a block's backup anywhere, including beside it, so an edit covering a
fraction `a` of the image orphans about `a ** 2` of the blocks it touches. Spreading the two
copies half a block-grid away -- in rows for the primary, columns for the secondary -- removes
that term for contiguous edits, and costs no payload bits.

| edited side | repaired, uniform partners | repaired, spread | gain | a backup survived, uniform | spread | headroom left |
|---|---|---|---|---|---|---|
| 20 % | 29.47 dB | **30.07 dB** | **+0.60 dB** | 99.7 % | **100.0 %** | 1.19 -> **0.59 dB** |
| 35 % | 25.97 dB | **27.59 dB** | **+1.62 dB** | 97.2 % | **100.0 %** | 2.07 -> **0.45 dB** |
| 50 % | 25.73 dB | **28.11 dB** | **+2.39 dB** | 91.8 % | **99.9 %** | 3.10 -> **0.71 dB** |
| 65 % | 24.24 dB | **25.40 dB** | **+1.15 dB** | 78.3 % | **88.2 %** | 5.11 -> **3.96 dB** |

Coverage reaches 100 % for edits up to a third of the image side. Two costs, both measured:

| edit shape, all a quarter of the area | spread | uniform partners |
|---|---|---|
| one square | **0.0 %** | 6.3 % |
| one 8-row band | **0.0 %** | 6.5 % |
| two 4-row bands exactly 16 rows apart | 23.9 % | **5.9 %** |

The offset is public, so spreading wins outright against any ordinary edit and loses by a factor
of four against one shaped around the offset, where every block of the first band keeps its
primary copy in the second. What it does *not* change is a targeted attacker's bill: the map is
readable from the published file -- embedding leaves the top six bits of every pixel alone, so
re-encoding the image and matching the carried codes pins the carriers -- so denying recovery of
one chosen block costs three blocks under either layout. Detection is unaffected either way, a
block's tag being recomputed from its own bits without consulting the map, though the tag
*value* depends on the layout, which is why the layout is part of the MAC domain. Scattered
edits are unchanged. Pass `layout="random"` for the previous behaviour; a photo protected before
v3.5.0 is read correctly by PhotoShield and by `qwm verify --layout random`.

### 2. Hardware-efficient circuits (`qwm resources`, `qwm nisq`)

| Circuit (one 2×2 block) | Qubits | CNOTs, all-to-all | CNOTs, heavy-hex (Sabre) |
|---|---|---|---|
| Reported: generation / embedding / extraction | 354 / 400 / 400 | – | – |
| v1 module-faithful: generation / embedding / extraction | 146 / 64 / 88 | 557 / 96 / 112 | 3,185 / 201 / 344 |
| **Lean: generation / embedding / extraction** | **44 / 40 / 41** | 724 / 0 / 50 | **2,838** / 0 / 144 |
| **Keyed: embedding / blind verification** | **44 / 45** | 603 / 669 | 2,544 / 2,961 |

The lean generation circuit needs 8× fewer qubits than reported and 3.3× fewer
than v1. It returns every ancilla to |0⟩ and is *exactly* the same unitary
with 3-CNOT relative-phase Toffolis (checked with `Operator`). Routed on
heavy-hex it also uses fewer CNOTs than v1. Lean embedding compiles to
nothing: its SWAPs become a relabelling of wires.

### 3. NISQ feasibility (`qwm nisq`)

**Method.** Each block circuit is compiled to `{rz, sx, x, cx}` twice: once
with all-to-all connectivity, and once on an IBM-style heavy-hex lattice with
Sabre layout and routing. Each CNOT is followed by two-qubit depolarising
noise p2, and each single-qubit gate by noise p1 = p2/10. The circuits are
simulated with Qiskit Aer's matrix-product-state method. *Success* means the
whole output register is exactly right.

| Circuit (one 2×2 block) | Qubits / lattice | P(right) at p2 = 1e-4, heavy-hex | P(right) at p2 = 1e-3, all-to-all / heavy-hex | p2 for 50 %, heavy-hex |
|---|---|---|---|---|
| v1 generation | 146 / 193 | 82.8 % | 66.8 % / 16.8 % | 3.6e-4 |
| **Lean generation** | **44 / 57** | **87.5 %** | 69.0 % / **24.9 %** | **4.9e-4** |
| Keyed embedding / blind verification | 44–45 / 57 | 82.5 % / 80.4 % | 60.0 % / 14.3 %, 59.1 % / 15.2 % | 3.4e-4 |
| v1 extraction / lean extraction (need reference) | 88 / 41 | 99.9 % / 99.6 % | 98.6 % / 95.5 %, 97.8 % / 94.3 % | > 1e-2 |

<p align="center"><img src="results/nisq/nisq_success.png" width="100%" alt="success probability versus two-qubit error"></p>

* **Not runnable on today's hardware.** At two-qubit errors of about 1e-3, a
  block's watermark is right in only 15–25 % of runs on heavy-hex. A 256×256
  image has 16,384 blocks.
* **99 % per block needs error correction.** It requires p2 ≈ 2–4·10⁻⁵ with
  all-to-all connectivity and below 10⁻⁵ on heavy-hex.
* **Fewer qubits also wins under noise.** The 44-qubit lean circuit beats the
  146-qubit v1 circuit at every error rate on heavy-hex.
* **The arithmetic is the bottleneck.** Embedding and extraction alone stay
  above 93 % at 1e-3.

Details and caveats (for example, single-bit verdict outputs) are in
[docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md#5-nisq-feasibility-qwm-nisq).

### 3b. What it would take with error correction (`qwm ft`)

Section 3 says these circuits need two-qubit errors 40–60× below today's
hardware. The obvious follow-up is what an error-corrected machine would cost,
and the answer is smaller than that gap suggests — error correction is what
closes it.

**Method.** Each block circuit is flattened to its reversible leaves and priced
in T gates, because in the surface code Clifford gates are nearly free and every
T needs a distilled magic state. A logical patch costs 2*d*² physical qubits;
the logical error per patch per round is modelled as 0.1·(p/p_th)^((d+1)/2) with
p_th = 10⁻², one T is consumed per *d* rounds of error correction, and a round
takes 1 µs. The code distance is the smallest odd *d* keeping the **whole job**
inside a 1 % failure budget — for an image that means every block's
patch-rounds, since one failed block is a failed image.

| Protecting one 256×256 photo (keyed embedding) | p = 10⁻³ | p = 10⁻⁴ | p = 10⁻⁵ |
|---|---|---|---|
| Code distance | 21 | 11 | 7 |
| Physical qubits (one machine, blocks in sequence) | **38,808** | 10,648 | 4,312 |
| Time | **127 s** | 66 s | 42 s |
| Physical qubits (one machine per block, all at once) | 636 M | 174 M | 70.6 M |

* **Tens of thousands of qubits, not billions.** At today's 10⁻³ a single
  distance-21 machine of about 39,000 physical data qubits would protect a photo
  in roughly two minutes. For scale, Gidney and Ekerå's RSA-2048 estimate is 20
  million physical qubits for 8 hours, on a job some 2,000× larger in Toffolis.
* **These are floors, in two ways.** No magic state factory is laid out, so
  published overheads of 1.5–10× put the real qubit count between about 58,000
  and 390,000; and the model consumes one magic state every *d* rounds, the
  fastest rate it allows, which leaves no rounds for distilling them.
* **It still would not be worth running.** The classical path in this repository
  watermarks the same photo in **9.5 ms**, measured. The estimate quantifies the
  distance to a quantum machine; it does not argue for making the trip.
* **Lean embedding needs no magic states at all** — it is pure Clifford, 0 T.
* **Expansion matters less than it looks.** Multi-controlled X is 5 % of the
  2,144 T across all eight circuits; relative-phase Toffolis are 59 %. Qiskit's
  default reaches 2,191 T against this module's 2,144 — within 2 %. The famous
  1905-T blowup for a 3-controlled X needs a *bare* gate with no free qubits:
  given the `n − 2` ancillas the ladder uses, the transpiler finds the same
  `8n − 9`, checked here for 3 through 8 controls.

### 4. AI-assisted attack classification: a stricter evaluation (`qwm classifier-benchmark`)

| Features | Model | Random split (paper protocol) | Unseen cover images |
|---|---|---|---|
| 137-d descriptors | Random Forest (Table 18) | 99.11 % | 86.54 % |
| 137-d descriptors | Hist. gradient boosting | 99.33 % | **88.93 %** (McNemar p = 0.003 vs RF) |
| 137-d descriptors | Extra Trees / Logistic reg. / SVM / MLP | 99.2 / 98.0 / 97.2 / 97.1 % | 85.1 / 79.2 / 79.4 / 79.0 % |
| 65,536-d pixels (Table 17) | Random Forest (Table 18) | 66.11 % | 56.13 % |

* The random split overstates accuracy by 12–13 points because augmented copies
  of every cover image sit on both sides of it.
* The paper's raw-pixel representation does not come close to the reported
  96.56 %.
* **Open set:** 8 attacks never seen in training are applied. With a threshold
  that keeps 95 % of known attacks, **51.6 %** of the unseen ones are flagged
  as unknown (AUROC 0.922). *That figure takes its threshold from the test fold,
  draws the unseen attacks from every cover, and is fitted on a random split in
  which every cover appears in training;
  [section 4b](#4b-open-set-detection-measured-honestly-qwm-openset-benchmark)
  measures a max-probability gate under disjoint cover groups and gets
  `0.424 ± 0.288`.*
* Look-alikes fool the classifier: Gaussian blur is called *median filter*
  99 % of the time.

<p align="center"><img src="results/classifier/benchmark/benchmark.png" width="100%" alt="classifier benchmark"></p>

### 4b. Open-set detection, measured honestly (`qwm openset-benchmark`)

The `51.6 %` above is not a figure anybody could deploy. Two things were wrong
with how it was produced, both confirmed in the code it came from:

1. the unseen-attack images were built from **every** cover
   (`unseen_attack_samples(covers, ...)`) and scored against a forest fitted on
   `splits["random"]` — a stratified 80:20 split in which all 20 covers appear
   in training. So that figure had **no held-out cover at all**, which is worse
   than the "mostly training cover" an earlier version of this section called
   it. (`splits["cover_disjoint"]` is a *separate* arm of the same command,
   published at `24.9 %` / AUROC `0.789`.)
2. the threshold was read off the **test fold** — a number that does not exist
   at deployment time. It pins the false-flag rate to its nominal value by
   construction, which is exactly what hides how calibration transfers. Which
   way it then moves the *rejection* rate is not systematic: the oracle
   threshold sits below the honestly calibrated one in 16 of 25 arm-folds
   (flagging more there) and far above it on fold 0 (`+0.46`), so the average
   difference is a wash (`+0.004`) that hides a sign flip. An earlier version
   of this section read a direction off one run and stated it as the defect;
   the defect is the pinning, not the direction.

An earlier version of this section listed a third defect — that it rested on one
fold of five. That is true of the cover-disjoint arm, which takes
`next(sgkf.split(...))`, and not of the `51.6 %`, which has no fold structure at
all.

The `51.6 %` is also not like-for-like on features: it was produced with the
137-d `descriptors`, while the baseline arm below uses the 162-d
`descriptors_v2`. `qwm classifier-benchmark` now measures both gates on both
feature sets, which separates the two effects — holding the features at 162-d
and changing only the protocol:

| 162-d `descriptors_v2`, max-probability gate | Flagged unknown |
|---|---|
| random split, all 20 covers in training | `88.4 %` |
| held-out cover group, mean of all 5 folds | `51.1 % ± 30.2` |
| 5 rotating folds, unknowns only from held-out covers (`maxprob_v2` below) | `42.4 % ± 28.8` |

**All three take their threshold from the test knowns**, so the column is not
measuring calibration transfer; an earlier version of this table labelled the
third row "threshold from held-out calibration covers", which is the *other*
metric (`flagged_at_tau`, `49.1 %` at a realised `11.0 %` rather than a nominal
`5 %`). **And the first two rows build their unknown images from every cover**:
in fold 0, `644` of the `800` unknowns come from covers that fold trained on.
Only the third row draws its unknowns solely from the covers being held out.

**Read the table as three protocols, not as a decomposition.** Rows 1 and 2
come from `qwm classifier-benchmark`; row 3 from `qwm openset-benchmark`, and
at least five things change between rows 2 and 3 at once — the cover pool
(`20 → 27`, and the seven added covers include the three most disruptive in this
project's own leave-one-cover-out control), the known images (`4,500 → 2,916`),
the share of covers each fold trains on, the number of disjoint groups per fold
(`2 → 3`), and the unknown pool (`800` from every cover `→ 240–288` from that
fold's test covers only). So the `51.1 % → 42.4 %` step cannot be attributed to
the unknown-pool restriction alone, and an earlier version of this paragraph did
exactly that while `docs/IMPROVEMENTS.md` ruled the same delta "not a
like-for-like delta" ten lines away. What the table does show is that the
`88.4 %` of a random split does not survive any of the stricter protocols. The
spread is as wide as the gap, which is the point of quoting it.

**The middle row is a mean over five folds, and quoting one fold would have
inverted the comparison.** `benchmark_splits` returns `next(sgkf.split(...))` —
one cover-disjoint fold — and on this corpus that fold is the *only* one of the
five where the 162-d vector flags fewer unknowns than the 137-d one (`19.4 %`
against `24.9 %`). Over all five it flags **more** in 4 of 5 (`51.1 %` against
`32.8 %`) and scores a higher AUROC in 5 of 5. `cover_disjoint_folds()` now
measures all five and the command prints the mean; the single-fold figures are
still written out, labelled as fold 0.

The new command fixes the protocol first and only then changes the method. Each
fold splits the 27 covers into three **disjoint** groups: one trains the model,
a second sets the threshold, a third is scored. The calibration group is a
contiguous quarter of the remainder rotated by the fold, so 21 of the 27 covers
take a turn at setting the threshold and none does it more than twice — under
the obvious fixed stride, one cover set it in four folds of five and eleven
covers never did. Five folds, so every number has a spread. `6,156` images
(`2,916` known, `1,944` surrogate, `1,296` reserved-unknown), `106 s` end to end
on a 10-core laptop — about twice the `54 s` it took before the
leave-one-cover-out sweep replaced a two-cover control and the overlap metric
went from 3 draws to 6.

Two changes are then measured separately, on identical folds. **Cover-conditioned
features** drop the 110 coordinates of the 162-d vector that describe the
*picture* (histogram bins, thumbnail, moments) and add a comparison against a
pseudo-cover plus two 8×8 grids — 232-d in all. An **explicit background class**
adds a tenth "none of these" label trained on 12 surrogate attack families whose
*names* are disjoint from the nine known classes and the eight reserved ones.

| Method | Unknown AUROC | Flagged at a matched 5 % false-flag rate † | Deployed: flagged @ realised false-flag rate | Closed-set accuracy |
|---|---|---|---|---|
| max-probability, 162-d (the published gate, honestly calibrated) | 0.888 ± 0.064 | 0.424 ± 0.288 | 0.491 @ 0.110 | 0.960 |
| max-probability, cover-conditioned | 0.917 ± 0.071 | 0.580 ± 0.333 | 0.514 @ 0.080 | 0.978 |
| background class, 162-d | 0.920 ± 0.047 | 0.570 ± 0.211 | 0.637 @ 0.097 | 0.956 |
| **background class, cover-conditioned** | **0.957 ± 0.043** | **0.740 ± 0.235** | **0.684 @ 0.062** | 0.974 |
| background class, cover-conditioned, pruned pool | 0.947 ± 0.051 | 0.727 ± 0.266 | 0.747 @ 0.091 | 0.977 |

† **This column is an oracle number, kept only for comparing arms.** Its
threshold is read off the *test* knowns — defect 2 above. As a point on the ROC
curve that is the standard way to put two score distributions at one operating
point, but nobody could choose it in advance. The column to its right is what a
deployment gets. `±` is the spread between folds, not a confidence interval.

Against the published arm on the same folds, paired at the cover fold, with
**all five folds favouring it on every one of the three**: AUROC `+0.070`,
flagged share at the matched operating point `+0.315`, and — the one that
matters for deployment — flagged share at the calibrated threshold `+0.193`.

* **No p-value below `0.0625` is reachable here, so none is claimed.** Inside one
  fold the eight reserved families share a model, a threshold and a known test
  set — only the unknown set changes — so 5 × 8 is five trials, not forty. With
  five paired folds the smallest exact two-sided signed-rank p is `0.0625`, which
  all three headline comparisons hit and which is still above `0.05`. **Earlier
  versions of this section quoted a 95 % bootstrap CI instead.** That was wrong:
  a percentile bootstrap of a mean over five values is a convex combination of
  those five, so it cannot contain zero once they agree in sign — its realised
  coverage at n = 5 is about `0.84`, and reading its exclusion of zero as a
  rejection at `α = 0.05` would claim exactly the significance the sentence
  beside it says is unreachable. The command now prints every per-fold
  difference, both sign counts and an exact p.
* **Much of the gain is near-duplicate transfer, and the study measures how
  much.** `check_disjoint()` compares *names*; `surrogate_overlap()` compares
  pictures, and reports for each reserved family the surrogate that comes
  closest to reproducing it, sweeping the same parameter ranges the corpus
  itself draws from. Exactly three of the eight land closer to the attack than
  doing nothing does, and they do it on **every one of the 27 covers**:
  `gaussian_blur` by `box_blur` (`+9.69 dB` on average, `+7.12` on its worst
  cover), `rescale` by `box_blur` (`+8.02`, worst `+4.93`) and `motion_blur` by
  `box_blur` (`+5.43`, worst `+3.69`). The other five sit at or below zero
  (`brightness` `−0.01`, `contrast_stretch` `−0.03`, `gamma_correction` `−0.05`,
  `speckle_noise` `−0.06`, `sharpen` `−0.24`).
  **The split is exact.** The three families a surrogate reproduces on every
  cover are precisely the three best detected (`0.922`, `0.938`, `0.939`), and
  the five it does not are precisely the five least detected (`0.411` to
  `0.858`) — two sets with no overlap in between. The rank correlation across
  the eight is `0.67` on the mean margin and `0.60` on the worst cover. Dropping
  the three smoothing surrogates takes the flagged share from `0.740` to
  `0.536`. **So this detector largely recognises distortions it has
  seen something like, and the headline should not be read as evidence about a
  genuinely new kind of attack** — a learned inpainting or a diffusion re-render
  would likely be missed.
  *This metric was wrong three times, and all three versions' numbers are
  withdrawn. Each fix reproduced the same defect one level down:*

  1. *A max PSNR over covers minus the **mean** over covers — which hands a
     transform that does nothing about `+6 dB`, purely because the best cover
     beats the average one.*
  2. *Subtraction moved inside the cover, but the surrogate side became a max
     over `draws × draws` surrogate-reserved pairs against a baseline that was a
     max over `draws`.*
  3. *The pairing removed that, leaving a max over `draws` surrogate draws
     against a baseline with **no pool at all** — the same `draws`-to-one ratio
     as the version it replaced. Margins still climbed with `draws`: on a blur
     fixture the best margin ran `+5.72 dB` at one draw to `+23.34` at eight.*

  *The lesson, which took three rounds to learn: **a "best over N tries" means
  nothing measured against a baseline given no tries**, and doing nothing admits
  none. Both sides are now plain means over their own draws, so the attacker is
  credited with no parameter search.*

  *It takes **two** guards, and each catches what the other cannot. The identity
  case — a surrogate that reproduces the cover exactly must score `0.00` — is
  the only one that catches version 1, whose floor does not depend on the draws
  at all. But an identity surrogate's draws are byte-identical, so every max
  over them collapses, and it passes versions 2 and 3 verbatim. Those need a
  surrogate whose draws genuinely vary. Both are in the suite, and the second
  took two attempts: a noise surrogate does not work either, because its best
  draw is the identity, so the max saturates at `0.00` and the climb stays
  invisible.*

  *Removing the search advantage lowered all eight **mean** margins —
  `+13.19/+10.87/+6.74` became `+9.69/+8.02/+5.43` — but not every published
  figure: `brightness`'s worst-cover margin went **up**, `−0.57 → −0.05`,
  because each row reports a max over the twelve surrogate families and that
  argmax changed. The fall is forced only for a fixed surrogate, not for the
  reported row.*

  *The finding itself survived unchanged: the same three families, the same
  closest surrogate (`box_blur` for all three), the same exact partition against
  detection rate. The rank correlation moved in **two separate steps, in
  opposite directions**, and quoting only the endpoints hides that. Making the
  metric fair *raised* the mean-margin correlation, `0.70 → 0.76`, while barely
  touching the worst-cover one, `0.71 → 0.69`. The `contrast_stretch` fix below
  then lowered both, `0.76 → 0.67` and `0.69 → 0.60` — and that fix accounts for
  **all** of the second move, not part of it: `contrast_stretch` is the only row
  whose numbers changed, and correcting it alone reproduces `0.667` and `0.595`
  exactly. So the fair metric tracks detection *better* than the biased one did;
  what lowered the published figure was removing an artefact that had been
  holding it up.*

  *One floor is still there, in a different statistic.* `margin_db` is
  draws-independent, but `margin_db_worst_cover` is a **minimum over 27 noisy
  per-cover estimates**, so it rises as those estimates sharpen: across
  `draws` ∈ {1, 2, 3, 6, 12} `gaussian_blur`'s worst cover runs
  `+0.56 → +4.24 → +4.01 → +7.12 → +6.84` while its mean margin holds at
  `+9.5 ± 0.3`. That is the statistic "on every one of the 27 covers" rests on,
  and the claim is **not** draws-free: at `draws = 2`, `motion_blur`'s worst
  cover is `−0.50` and only two families clear zero everywhere, against three at
  `draws` of 1, 3, 6 and 12. So read that headline as a statement at the
  published `draws = 6`. The command now publishes `margin_db_cover_spread` and
  `n_covers_above_zero` beside the minimum so the reader can see it is an
  estimate, and the docstring says plainly that `draws` sharpens the mean but
  not the minimum.*

  *A separate defect in the same measurement: `contrast_stretch` is the
  identity on the `horse` cover — its 1st and 99th percentiles are already `0`
  and `255`, so the stretch is `x → x` — and PSNR between identical images
  returns a `99 dB` cap, about `80 dB` above a typical value. That one cover
  supplied `98 %` of the published `contrast_stretch` margin and the whole of
  its `−40.89 dB` worst cover. An attack that leaves a cover untouched has
  reproduced nothing, so those draws are now dropped and the affected cover is
  named in the command's own output (`contrast_stretch` is now scored on `26`
  covers, not `27`). Its margin went `−1.54 → −0.03` and its worst cover
  `−40.89 → −0.12`.*

  *Two smaller faults in the same place, found by mutation-testing the fix
  rather than by reading it. Recording only an **all-draws** no-op hid the
  partial case, where a cover's margin quietly rested on one or two surviving
  draws while the row still reported the full cover count — the command now
  publishes `draws_dropped_as_no_ops` per cover. And `n_covers_above_zero`
  compared the **unrounded** per-cover margin against zero where every other
  field rounds to 2 dp; because the surrogate term means over a 2-D array while
  the baseline means over a 1-D one, the identity case lands 1 to 3 ULP either
  side of zero instead of on it, and `42` of `213` exactly tied margins were
  counted as wins. No published figure moved — the three blur families sit far
  above the rounding and the other five are negative — but it is the field the
  every-cover claim rests on, and it was wrong in exactly the degenerate case
  the guard test exists to police. Four mutations of this code — removing the
  no-op filter outright, keeping it but dropping its bookkeeping, filtering the
  surrogate side while leaving the baseline over all draws, and counting ties as
  wins — all passed the full suite before a test was written that inserts a
  no-op draw deliberately. The third is this project's recurring sampling
  asymmetry one level further down.*
* **Both halves of the operating point are published**, because a flagged share
  means nothing without the false-flag rate it was bought at. Transfer to test
  covers is good in four folds of five — 16 of the 25 arm-folds come in at or
  below the nominal `5 %`, median `0.022` — and fails in the fifth: fold 0
  realises `0.27`–`0.38` for **every** arm, which is what pulls the mean to
  `0.088`. The same fold pulls the *flagged* half of the deployed pair up, so
  the bolded `0.684 @ 0.062` averages two regimes: `0.628 @ 0.011` over the four
  in-control folds, and `0.906 @ 0.265` on fold 0.
* **Where the feature gain comes from, decomposed on the same folds.** Dropping
  the 110 content coordinates is worth `+0.015` AUROC (5/5 folds) and adding the
  ratio and grid blocks `+0.023` (5/5), for `+0.038` together. So the grids are
  the larger half but not the whole story. The η² of cover identity is `0.291`
  for the two grids against `0.666` for the 52 distortion coordinates that were
  *kept* — higher than the `0.578` of the content coordinates that were dropped —
  measured against a chance floor of `0.081` (the same statistic with cover
  labels shuffled within class, which matches the analytic `(k−1)/(n−1)`). So
  dropping the content coordinates helps for a reason other than per-coordinate
  cover-invariance, which it does not deliver.
* **Pruning the duplicate surrogates makes things worse, not better.** Five of
  the twelve families reproduce a known class in effect (CLAHE is adaptive
  histogram equalisation, a bright grid looks like added text, a shear leaves
  rotation's black wedges). Dropping them was expected to cut false alarms on
  known attacks; measured, the mean false-flag rate rises from `0.062` to
  `0.091` and AUROC falls `0.957 → 0.947`. The full pool is kept and both arms
  are published.
* **The five weakest families are exactly the five no surrogate reproduces on
  every cover**: speckle noise `0.411`, contrast stretch `0.484`, brightness
  `0.542`, gamma correction `0.823` and sharpen `0.858`. The three a surrogate
  does reproduce everywhere sit at `0.922`–`0.939`, with nothing in between —
  the two sets partition the eight families with no overlap at all. An earlier
  version of this bullet said "the four weakest are the four no surrogate comes
  close to" and then had to except gamma correction as "breaking the pattern";
  it was counting four against a list of five, from the superseded metric. No
  per-family pass mark is claimed either way: the spread between folds runs from
  `0.000` to `1.000` on some families, so only the range is meaningful.
* **Clean images get *less* suspicious — and it is the features that do it, not
  the background class.** The shipped arm flags `15.6 %` of un-attacked images
  from an unseen cover against the published gate's `24.3 %`, and its mean over
  the nine known classes is `0.062` against `0.110`. But the two arms differ in
  *two* ways, and the study contains the controlled isolation. On the identical
  162-d vector the background class alone makes clean images **more** suspicious
  (`0.243 → 0.258`); the cover-conditioned features alone take them to `0.191`.
  On the mean over all nine classes the background class does help a little
  (`0.110 → 0.097`) but still less than the features do (`→ 0.080`). *An earlier
  version of this bullet credited the clean-image improvement to the background
  class, which is the opposite of what its own controlled comparison shows.*
  `no_attack` remains the worst of the nine for every arm (lowest closed-set
  accuracy, `0.917` for the shipped arm against `0.864` for the gate) and still
  fold-0 heavy (`0.556, 0.125, 0.000, 0.000, 0.100`).
* **It is not wired into PhotoShield, and "it breaks on fold 0" is not the
  reason.** Calibration transfer fails on one cover group in five for *every*
  arm, and the kept gate fails worse there than the arm being withheld: on fold 0
  `maxprob_v2` realises a `0.380` false-flag rate against the new arm's `0.265`.
  (It is not the worst of the five — `background_conditioned_pruned` realises
  `0.381` — so "the kept gate fails hardest", which an earlier version of this
  sentence claimed, is a superlative the data does not carry.) So that evidence does
  not discriminate between the two gates and, as far as it goes, favours the arm
  being withheld — an earlier version of this section offered it as a reason to
  keep the gate, which it is not. What does hold back a release is narrower: the
  measured advantage is concentrated on the three families a surrogate nearly
  reproduces, and nothing here establishes a threshold rule that survives a
  cover group like fold 0 for *either* gate. The app keeps the max-probability
  gate because this item is a report and changing a shipped gate needs that
  question settled, not because the measurement prefers it.
* **Disjoint cover *indices* are not disjoint pictures, so the pool is checked,
  and the twin is not an unremarkable cover.** `cover_similarity()` runs with
  every study; the top pair is `cameraman` / `camera` at `r = +0.549`, two frames
  of the same photograph arriving from two different image sets, against
  `|r| ≤ 0.401` for every other pair. `drop_cover_control()` then drops **each of
  the 27 covers in turn** and re-runs the headline comparison, which is the only
  way to say whether the twin is unusual. It is somewhat unusual: on all three
  headline metrics it sits above the median of that distribution — AUROC shifts
  by `0.0042` against a median `0.0016`, with 18 of the 25 ordinary covers
  shifting it less; the matched flagged share by `0.0383` against `0.0378`
  (13 of 25 less); the deployed flagged share by `0.0347` against `0.0322`
  (13 of 25 less). It is never the worst, though: the largest shift any ordinary
  cover produces is `0.0119`, `0.1428` and `0.0818` on the three metrics, two to
  four times what the twin does. Those are three *different* covers
  (`immunohistochemistry`, `clock` and `chelsea`) - no single ordinary cover
  moves all three by that much, and an earlier version of this sentence read as
  though one did. The *other* half of the pair, `cameraman`, is quiet by
  comparison (`0.0027`, `0.0089`, `0.0061`), so the pair is not symmetric and
  neither half stands in for the other — both are excluded from the "ordinary"
  set above, which is why it holds 25 covers and not 26. An earlier version
  counted `cameraman` among the ordinary covers whose ordinariness this control
  exists to measure. **So the headline does not rest on the twin, but neither is
  the twin an ordinary cover, and an earlier version of this bullet claimed the
  stronger of the two.** That version compared it against a single control cover
  chosen by a fixed index — which happened to be among the more disruptive of the
  26 — and quoted only two of the three headline metrics, omitting the deployed
  one on which the twin's margin is widest.
* **Which view to ship is not something five folds can decide.** Against the
  232-d vector on the same folds, the 180-d `keep_grid` differs by `−0.005`
  AUROC (3 of 5 folds favour it, exact p = `0.8125`) and `ratio_grid` by
  `−0.0002` (3 of 5, p = `1.0`): indistinguishable. Only the grid-free views are
  clearly behind (`keep` `−0.023`, 0/5, p = `0.0625`). The full vector ships
  because it is the superset, not because the measurement chose it — and
  `ratio_grid` matching it means the 52 raw distortion coordinates are not
  measurably earning their place either.

<p align="center"><img src="results/classifier/openset/openset.png" width="100%" alt="open-set detection"></p>

### 5. Consistency checks of reported numbers (`qwm paper-checks`)

* **Table 9 is physically impossible in 6 of 16 rows.** The Fuchs–van de Graaf
  inequalities `1 − √F ≤ T ≤ √(1 − F)` fail for Bird, Man, Boat, House1, House2
  and Aerial. For example, House1 has F = 1 with T = 0.4378, and Man has
  T = 0 with F = 0.5142.
* **59.97 dB at 2 bpp exceeds the sphere-packing limit.** Embedding 8 checkable
  bits per 2×2 block needs an MSE of at least 2²ᴿ/(2πe) = 0.94 (48.4 dB). The
  reported value implies an MSE of 0.066. LSB replacement gives 44.15 dB and
  optimal pixel adjustment 46.37 dB.

### 6. Reproduction of the reference design (v1)

<details>
<summary><b>Imperceptibility (Tables 5 / 12)</b>: mean 41.17 dB with the literal rule and 44.17 dB with LSB replacement, BER 0 (click to expand)</summary>

| Image | PSNR (dB), paper rule | SSIM, paper rule | PSNR (dB), LSB rule | SSIM, LSB rule | BER after blind extraction (LSB rule) |
|---|---|---|---|---|---|
| lena | 41.16 | 0.9717 | 44.14 | 0.9854 | 0.000 |
| baboon | 41.16 | 0.9893 | 44.12 | 0.9944 | 0.000 |
| peppers | 41.12 | 0.9730 | 43.97 | 0.9853 | 0.000 |
| barbara | 41.04 | 0.9837 | 44.08 | 0.9908 | 0.000 |
| boat | 41.11 | 0.9781 | 44.14 | 0.9889 | 0.000 |
| house | 42.16 | 0.9779 | 44.33 | 0.9819 | 0.000 |
| airplane | 41.16 | 0.9661 | 44.13 | 0.9822 | 0.000 |
| man | 41.14 | 0.9809 | 44.21 | 0.9906 | 0.000 |
| cameraman | 41.15 | 0.9593 | 44.20 | 0.9795 | 0.000 |
| lake | 41.12 | 0.9774 | 44.19 | 0.9886 | 0.000 |
| livingroom | 41.15 | 0.9825 | 44.09 | 0.9910 | 0.000 |
| walkbridge | 41.14 | 0.9914 | 44.13 | 0.9957 | 0.000 |
| woman_blonde | 41.15 | 0.9751 | 44.09 | 0.9869 | 0.000 |
| woman_darkhair | 41.12 | 0.9635 | 44.26 | 0.9818 | 0.000 |
| flowers | 41.20 | 0.9889 | 44.19 | 0.9943 | 0.000 |
| fruits | 41.16 | 0.9690 | 44.11 | 0.9837 | 0.000 |
| camera | 41.14 | 0.9644 | 44.17 | 0.9803 | 0.000 |
| moon | 41.01 | 0.9407 | 43.99 | 0.9689 | 0.000 |
| coins | 41.14 | 0.9696 | 44.19 | 0.9846 | 0.000 |
| astronaut | 40.86 | 0.9348 | 44.64 | 0.9901 | 0.000 |
| **mean** | **41.17** | **0.9719** | **44.17** | **0.9862** | **0.000** |

<p align="center"><img src="results/histograms.png" width="90%" alt="histograms"></p>
</details>

<details>
<summary><b>Robustness against the eight attacks (Tables 7 / 8 / 15)</b> (click to expand)</summary>

PSNR / SSIM compare the cover with the attacked watermarked image; BER / NC
compare the blindly extracted bits with the reference bits (`lsb` mode).

| Attack | Parameters | PSNR (dB) | SSIM | BER | NC |
|---|---|---|---|---|---|
| no_attack | - | 44.17 | 0.986 | 0.000 | 1.000 |
| gaussian_noise | sigma=0.01 | 38.48 | 0.952 | 0.501 | -0.001 |
| gaussian_noise | sigma=0.05 | 26.01 | 0.629 | 0.496 | 0.007 |
| gaussian_noise | sigma=0.25 | 13.01 | 0.166 | 0.496 | 0.007 |
| salt_pepper_noise | density=0.01 | 25.36 | 0.807 | 0.005 | 0.990 |
| salt_pepper_noise | density=0.05 | 18.28 | 0.429 | 0.025 | 0.951 |
| salt_pepper_noise | density=0.25 | 11.29 | 0.122 | 0.124 | 0.751 |
| median_filter | kernel=3 | 31.02 | 0.898 | 0.399 | 0.201 |
| median_filter | kernel=5 | 27.41 | 0.808 | 0.446 | 0.108 |
| histogram_equalization | - | 18.24 | 0.743 | 0.488 | 0.023 |
| jpeg_compression | quality=90 | 39.00 | 0.971 | 0.492 | 0.016 |
| jpeg_compression | quality=70 | 34.68 | 0.944 | 0.501 | -0.002 |
| jpeg_compression | quality=50 | 32.89 | 0.924 | 0.499 | 0.003 |
| cropping | fraction=0.1 | 25.57 | 0.976 | 0.005 | 0.990 |
| cropping | fraction=0.25 | 17.56 | 0.923 | 0.032 | 0.936 |
| rotation | angle=5.0 | 14.63 | 0.352 | 0.498 | 0.004 |
| rotation | angle=45.0 | 9.87 | 0.181 | 0.500 | 0.000 |
| text_addition | text=Confidential | 21.24 | 0.933 | 0.017 | 0.967 |

As expected for an LSB scheme, the watermark survives impulse noise, cropping
and text addition. Gaussian noise, filtering, JPEG, histogram equalisation and
rotation randomise the bit-planes (BER about 50 %). This is fragile behaviour,
which is what an authentication watermark wants.

<p align="center"><img src="results/attacks.png" width="90%" alt="attacked images"></p>
</details>

<details>
<summary><b>Quantum noise and decoherence (Table 9)</b> (click to expand)</summary>

The table compares the NEQR states of the cover block (ρ) and of the
watermarked block (σ) after every qubit passes through a noise channel of
strength p (Lena, 8 sampled blocks per setting).

| Noise channel | p | Fidelity F(ρ,σ) | Trace distance | Purity (cover) | Purity (watermarked) | Purity ratio | F(cover ideal, cover noisy) |
|---|---|---|---|---|---|---|---|
| none | 0.00 | 0.1048 | 0.9414 | 1.0000 | 1.0000 | 1.0000 | - |
| depolarizing | 0.01 | 0.0407 | 0.9723 | 0.8795 | 0.8799 | 0.9995 | 0.9376 |
| depolarizing | 0.05 | 0.0916 | 0.9220 | 0.5262 | 0.5273 | 0.9981 | 0.7223 |
| depolarizing | 0.10 | 0.1736 | 0.8541 | 0.2777 | 0.2787 | 0.9975 | 0.5174 |
| amplitude_damping | 0.01 | 0.0362 | 0.9795 | 0.9053 | 0.9047 | 1.0007 | 0.9512 |
| amplitude_damping | 0.05 | 0.0601 | 0.9587 | 0.6100 | 0.6085 | 1.0057 | 0.7758 |
| amplitude_damping | 0.10 | 0.0961 | 0.9276 | 0.3762 | 0.3745 | 1.0168 | 0.5961 |
| phase_damping | 0.01 | 0.0313 | 0.9819 | 0.9718 | 0.9722 | 0.9995 | 0.9857 |
| phase_damping | 0.05 | 0.0313 | 0.9735 | 0.8683 | 0.8702 | 0.9979 | 0.9304 |
| phase_damping | 0.10 | 0.0313 | 0.9633 | 0.7583 | 0.7612 | 0.9966 | 0.8652 |

Every row satisfies the Fuchs–van de Graaf inequalities (tested).
</details>

<details>
<summary><b>Attack classification with the paper's protocol (Sec. 4.8)</b> (click to expand)</summary>

The dataset has 9 balanced classes × 500 samples = 4,500 attacked watermarked
images, made from 20 cover images with random flips, rotations and crops
before embedding. The protocol is an 80:20 stratified split (3,600 / 900),
stratified 5-fold CV on the training set, and the Random Forest of Table 18
(100 trees, Gini, unlimited depth, sqrt features, bootstrap,
`random_state=42`).

| Features | Attack strengths | Test accuracy | Precision | Recall | F1 | 5-fold CV | 95 % CI (Wald) |
|---|---|---|---|---|---|---|---|
| normalised pixels (65,536-d, Table 17) | randomised | 66.44 % (598/900) | 65.89 % | 66.44 % | 65.30 % | 64.17 ± 1.29 % | 63.36 – 69.53 % |
| normalised pixels (65,536-d, Table 17) | fixed (Table 7) | 72.78 % (655/900) | 72.06 % | 72.78 % | 72.20 % | 70.33 ± 0.23 % | 69.87 – 75.69 % |
| distortion descriptors (137-d) | randomised | **99.11 %** (892/900) | 99.13 % | 99.11 % | 99.11 % | 98.92 ± 0.10 % | 98.50 – 99.72 % |
| distortion descriptors (137-d) | fixed (Table 7) | **100.00 %** (900/900) | 100.00 % | 100.00 % | 100.00 % | 99.86 ± 0.18 % | 100.00 – 100.00 % |

All four models are far above the 11.11 % chance level (one-sided binomial
test, p < 1e-300). Section 4 shows how much of this survives on unseen cover
images.

<p align="center"><img src="results/classifier/descriptors_random/confusion_matrix.png" width="60%" alt="confusion matrix"></p>
</details>

<details>
<summary><b>Circuits of the base design</b> (click to expand)</summary>

<p align="center">
  <img src="results/figures/watermark_generation.png" width="95%" alt="Watermark generation circuit">
  <br><em>Watermark generation for one 2×2 block (146 qubits): four RPA(4) for the pixel position bits, RPA(8)+RPA(8)+RPA(9)+RPA(10)+D4 for the rounded arithmetic average, eight CNOTs for the final XOR.</em>
</p>

Closed-form budget of the design (n = 8):

* RPA / RPS: `9n − 4 = 68` CNOT-equivalents, 32 qubits;
* D4: `6n + 3 = 51` CNOT-equivalents, 10 qubits;
* QE: `16n − 11 = 117` CNOT-equivalents, 17 qubits;
* **354** qubits for generation and **400** each for embedding and extraction
  (Table 21).

Image preparation cost (Table 11): FRQI `O(2^(4n))` = 4,294,967,296 operations
versus NEQR `O(q n 2^(2n))` = 4,194,304 for a 256×256 image.
</details>

## Implementation notes

* **Worked example reproduced exactly.** Block `[[50,60],[48,32]]` gives
  PPB `(1,1),(0,0),(0,0),(0,1)`, AA = 48, `Wb = 11001101`, watermarked pixels
  `49, 63, 51, 35` and the same eight bits after extraction. This holds for the
  classical reference code, for the module-faithful Qiskit circuits and for
  the 44-qubit lean circuit.
* **PPB definition.** `PPB_1 = parity(carry register)` and
  `PPB_2 = parity(sum register) xor PPB_1`. This is the reading that reproduces
  every value in Fig. 9, and it simplifies to `PPB_2 = parity(pixel) xor c_3`.
* **Embedding rule.** Read literally, "apply Pauli-X when the QE finds the XOR
  result equal to C^k, otherwise keep it" maps every input to `not C^k`. So the
  `paper` rule inverts the two LSBs regardless of the watermark (41.2 dB), and
  extraction then forces every bit to the reference value. That is why it can
  never detect tampering. The `lsb` mode implements the LSB replacement of
  Step 1, and the keyed modes build on it.
* **NEQR position selection.** Algorithm 2 toggles only `idx[1]` for all four
  pixels. The circuit here selects each coordinate with X gates on the
  zero-valued position qubits (standard NEQR, Fig. 8 semantics).
* **Thread stacks.** The web demo raises the thread stack size before serving.
  Qiskit's Rust core overflows the 512 KiB default stack of secondary threads
  on macOS.

## Project structure

```
qwm/
  neqr.py              NEQR circuits, closed-form states, decoding
  simulation.py        exact permutation-circuit simulator, Aer helpers
  gates/               RHA/RFA/RPA, RHS/RFS/RPS, D4, QE (module-faithful)
  watermark/           base scheme: generation, embedding, extraction (vectorised)
  circuits/            base-scheme circuits; lean.py (Cuccaro, 44q); shallow.py (BK CLA, 69q); secure.py (keyed); superposition.py (NEQR/Grover)
  secure/              v2/v3: keys.py, authentication.py (81-coset optimal), recovery.py (4x4 & dual 8x8 Haar)
  tamper.py            v2: local manipulations and localisation metrics
  nisq.py              v2/v3: heavy-hex compilation, depolarising + ALAP T1/T2 thermal relaxation noise
  paper_checks.py      v2: Fuchs-van de Graaf check of Table 9, PSNR bounds at 2 bpp
  studies.py           v2/v3: tamper / NISQ / thermal / classifier / consistency study runners
  arith.py             integer reference of the adder and subtractor (no Qiskit; used by watermark/ and gates/)
  robust.py            v3.3: semi-fragile keyed scheme that survives an innocent JPEG save (NumPy only)
  metrics/ attacks.py classifier/ resources.py experiments.py cli.py
  web/                 PhotoShield: stdlib HTTP server + static single-page app (qwm ui / qwm serve);
                       browser.py is the server-free bridge of the live demo
site/                  the two files only the live demo needs: backend.js (page side) and worker.js (Python in a web worker)
docs/                  IMPROVEMENTS.md (v2/v3), algorithm.md (v1), images/
scripts/               reproduce_all.sh, worked_example.py, train_classifier.py,
                       build_site.py and browser_check.mjs (build and test the live demo)
run_photoshield.*      start files for Windows (.bat), macOS (.command) and Linux (.sh)
tests/                 pytest suite (376 tests)
results/               generated tables and figures
```

## Testing

```bash
pytest -q
ruff check qwm tests scripts
```

What the tests cover:

* **Gates and adders:** checked exhaustively; the lean circuits are proved
  equal to their Toffoli versions with `Operator`.
* **Worked example:** NEQR round trips, and the example through every circuit
  family.
* **v2 schemes:** forgery and universality properties of the MAC,
  localisation, recovery and colour images.
* **Keyed circuits:** compared with the classical scheme.
* **Studies and tools:** NISQ helpers, tamper metrics, classifier benchmark,
  CLI, and web-server endpoints.
* **Live demo:** the server-free bridge, the main flows with every heavy
  library blocked, and the SSIM against scikit-image's.
* **Semi-fragile scheme:** innocent JPEG tolerated, local edits still located,
  the wrong key rejected, colour images, and the NumPy-only import path.

CI runs all of this on Linux (Python 3.10, 3.12, 3.13), Windows and macOS,
runs the start files on the three systems, and builds the live demo and runs
it under Node with the same Pyodide the page uses:

```bash
python scripts/build_site.py _site
npm install --no-save pyodide@0.28.3
node scripts/browser_check.mjs _site --train
```

## Reference

Sahu, A. K., Dhar, S., Deb, S., Khaldi, A., Sahu, M., Setiadi, D. R. I. M.
*AI-assisted simulation-based quantum image watermarking using NEQR and
reversible quantum logic.* Array 31 (2026) 101035.
https://doi.org/10.1016/j.array.2026.101035

This repository is an independent implementation of the published method and
its extensions. It is not affiliated with the authors.

## License

[MIT](LICENSE)
