# Autonomous Driving Trajectory Byte Pair Encoding (BPE) Tokenizer

## 📌 Project Overview
The goal of this assignment is to **build a Byte Pair Encoding (BPE) tokenizer** for a dataset that is *not text-based*, such as time-series, trajectory data, or sensor logs.  
The tokenizer must satisfy:

- **Vocabulary size > 5000 tokens**  
- **Compression Ratio ≥ 3×**  
- **Upload to GitHub + HuggingFace**

This project uses the **NGSIM US-101 Freeway Trajectory Dataset**, a real-world dataset collected by the U.S. Department of Transportation. It contains **vehicle trajectories sampled at 10Hz**, including speed, acceleration, lane, positions, and interactions.

---

# 🚗 Dataset Description — NGSIM US-101
We selected the **US-101 (7:50AM–8:05AM)** trajectory dataset. It contains:

- **1,180,598 rows**
- **~2000+ vehicles**
- **22,593 trajectory segments (“sentences”) generated after grouping**

Fields include:
- Vehicle ID  
- Frame ID  
- Global time  
- Local / global positions  
- Speed (v_Vel)  
- Acceleration (v_Acc)  
- Lane ID  
- Preceding / Following vehicles  
- Spacing & headway  

You can download the dataset from Kaggle:

🔗 **NGSIM Vehicle Trajectory Data (US-101)**  
https://www.kaggle.com/datasets/nigelwilliams/ngsim-vehicle-trajectory-data-us-101

After download:

1. Extract the dataset  
2. Select the required `.txt` file (7:50–8:05 AM time window)  
3. Place it in:      
-- data/us101.txt

### 🧠 What can this dataset be used for?
- Driver behaviour modeling  
- Lane-change prediction  
- Traffic-flow forecasting  
- Reinforcement learning for AVs  
- Trajectory prediction models  
- Rare event detection  
- Behavior cloning  

This dataset is **time-series trajectory data**, not natural language — making BPE a *creative and powerful* approach.

---

# 🔧 Step 1 — Converting Raw Data → Atomic Tokens
Each row represents **one timestamp** of one vehicle.  
We convert each row into **3 atomic driving tokens**:

- `SPD_x_y` → Speed bucket (5 ft/s)
- `ACC_a_b` → Acceleration bucket
- `LANE_k` → Lane number

Example:

Raw row:
```
v_Vel = 52.00, v_Acc = -4.34, Lane_ID = 2
```

Atomic tokens:
```
SPD_50_55 ACC_-6_-3 LANE_2
```

---

# 🔢 Step 2 — Building Sentences (50 Frames Per Sentence)
Each vehicle trajectory is sorted by time and split into windows:

- **1 sentence = 50 frames**
- **Each frame = 3 atomic tokens**
- **150 tokens per sentence**

This generated:
```
22,593 sentences  
Each ≈ 150 atomic tokens
```

These sentences are used for BPE training.

---

# 🧠 Step 3 — Byte Pair Encoding Training
We trained using:

```python
tokenizer.train(sentences, vocab_size=12000, min_freq=3)
```

Meaning:

- Up to **12,000 merge operations**
- Only merge patterns with frequency ≥ 3
- Learn **macro-level driving behaviors**, such as:

```
SPD_30_35▁ACC_-3_0▁LANE_2  → DECEL_L2
SPD_55_60▁ACC_0_3▁LANE_4   → CRUISE_L4
SPD_50_55▁ACC_9_12▁LANE_2  → STRONG_ACCEL_L2
```

These are **emergent behavior tokens learned directly from data**.

---

# 📁 Folder Structure
```
week10_ERAV4_BPE_AutonomousDriving/
│
├── data/
│   └── us101.txt
│
├── prepare_dataset.py
├── driving_bpe_tokenizer.py
├── train_bpe.py
│
├── driving_bpe.json       ← Final trained BPE tokenizer (vocab + merges)
├── bpe_training_log.txt   ← Full 12k merge operations (clickable on GitHub)
└── README.md
```

---

# ▶️ How to Run
Install requirements:
```
pip install -r requirements.txt
```

Run tokenizer training:
```
python train_bpe.py
```

This:
- Loads dataset  
- Converts to atomic tokens  
- Builds 22k sentences  
- Trains BPE for 12k merges  
- Saves tokenizer + log  
- Computes compression ratio  

---

# 📄 BPE Merging Log (Excerpt)
```
Merge 100/12000: ('SPD_5_10', 'ACC_0_3▁LANE_1') freq=6156
Merge 200/12000: ('SPD_45_50', 'ACC_9_12▁LANE_5') freq=2508
Merge 300/12000: ('SPD_30_35', 'ACC_6_9▁LANE_2') freq=1847
...
Merge 12000/12000: (...)
```

**Full log available in:** [bpe_training_log.txt](./bpe_training_log.txt)

---
📦 driving_bpe.json — Tokenizer Output  [driving_bpe.json — Tokenizer Output](./driving_bpe.json)

This file contains:

- Full vocabulary (12,019 tokens)
- Merge rules learned from the dataset
- Special tokens
- Atomic + merged driving behavior tokens
- All BPE operations in HF-compatible JSON

This is the file we will upload to HuggingFace.
---

# 📊 Final Results

### ✔ Total Sentences  
```
22,593
```

### ✔ Final Vocabulary Size  
```
12,019 tokens
```

### ✔ Average Tokens Before BPE  
```
150 tokens/sentence
```

### ✔ Average Tokens After BPE  
```
15.09 tokens/sentence
```

### ✔ Compression Ratio  
```
9.94×
```

---

# 🧩 Why BPE Helps Autonomous-Driving Models
Raw atomic trajectory data:

```
SPD_45_50 ACC_0_3 LANE_2
SPD_45_50 ACC_-3_0 LANE_2
SPD_40_45 ACC_-6_-3 LANE_2
...
(150 tokens long)
```

Challenges:
- high-frequency noise  
- long dependency chains  
- no natural grouping  
- harder for models to learn behavior transitions  

---

# 🚀 After BPE — Behavior-Level Representation
The same sequence may become:

```
CRUISE_L2
LIGHT_DECEL_L2
HEAVY_DECEL_L2
LANE_CHANGE_L2_1
ACCEL_PHASE
```

Now:

- sequences are **10× shorter**  
- tokens are **semantically meaningful**  
- behavior transitions become explicit  
- extremely **efficient for transformers/RNNs**  
- reduces noise and redundancy  

---

# 🔮 Why this helps prediction
With atomic tokens, the model must process:
- tiny micro-steps  
- noisy acceleration fluctuations  
- long patterns buried inside 150+ tokens  

After BPE, the model sees the *behavior itself*:

### Example 1
```
CRUISE_L2 → LIGHT_DECEL_L2 → HEAVY_DECEL_L2
```

The model can infer:
👉 **A lane change is likely next**, because strong decel often precedes merges.

### Example 2
```
CRUISE_L3 → CRUISE_L3 → SPEED_DROP_L3
```

Next probable macro-action:
👉 **LIGHT_DECEL_L3 or lane-change preparation**

BPE compresses micro-signals into macro-patterns, improving:

- next-action forecasting  
- trajectory prediction  
- decision-making models  
- driving behavior clustering  

It exposes transitions like:
```
hold → brake → shift → accelerate
```

---

# 🎉 Conclusion
We successfully built a:

- **12,000-token driving behavior vocabulary**  
- **10× compression BPE tokenizer**  
- Fully reproducible, real-world trajectory tokenizer  
- HuggingFace-ready JSON tokenizer  

This tokenizer can now be used for:

- Driving-behavior modeling  
- Trajectory forecasting  
- Lane-change prediction  
- Reinforcement learning  
- Transformer-based AV models  

