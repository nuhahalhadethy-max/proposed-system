# Ordered notebook outputs

## Cell 00 — markdown
Execution count: None

```text
[No cell output]
```

## Cell 01 — code
Execution count: 1

```text
===== OUTPUT 000 [stream] [stdout] =====
Python: 3.11.9
Platform: Windows-10-10.0.26200-SP0
Project: C:\Users\This-PC\Desktop\std\nuhat\tttttttt\kodet
Data: C:\Users\This-PC\Desktop\std\nuhat\tttttttt\kodet\data\BindingDB_Kd.csv
Artifacts: C:\Users\This-PC\Desktop\std\nuhat\tttttttt\kodet\artifacts
```

## Cell 02 — code
Execution count: 2

```text
===== OUTPUT 000 [stream] [stderr] =====
C:\Users\This-PC\Desktop\std\nuhat\tttttttt\kodet\.venv\Lib\site-packages\tqdm\auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
  from .autonotebook import tqdm as notebook_tqdm

===== OUTPUT 001 [stream] [stdout] =====
Torch: 2.11.0+cu130
CUDA available: True
CUDA runtime: 13.0
GPU: NVIDIA GeForce RTX 4070 Ti SUPER
```

## Cell 03 — code
Execution count: 3

```text
===== OUTPUT 000 [stream] [stdout] =====
Dataset schema validated: (5, 3) ['Drug', 'Target', 'Y']

===== OUTPUT 001 [display_data] =====
                                                Drug  \
0                                         O=C1CCCCN1   
1  COc1ccc(Cl)cc1Nc1nc(cs1)-c1sc(NC(=O)C(C)(C)C)nc1C   

                                              Target          Y  
0  MTTDEGAKNNEESPTATVAEQGEDITSKKDRGVLKIVKRVGNGEET...  2800000.0  
1  MQRSPLEKASVVSKLFFSWTRPILRKGYRQRLELSDIYQIPSVDSA...      700.0
```

## Cell 04 — markdown
Execution count: None

```text
[No cell output]
```

## Cell 05 — code
Execution count: 4

```text
===== OUTPUT 000 [stream] [stdout] =====
Device: cuda
Float32 matmul precision: high

===== OUTPUT 001 [stream] [stdout] =====
After read/range check: 56883 (-119 outside [2.0, 12.0])

===== OUTPUT 002 [stream] [stdout] =====
After cleaning: 56876
After length filter: 55956 (-920)
After pair aggregation: 55916 (-40 repeated rows)

Samples: 55916 | Drugs: 17546 | Proteins: 1475 | Replicates represented: 55956

===== OUTPUT 003 [stream] [stdout] =====
ESM2 t30 loaded
Pre-computing protein embeddings (saved to disk)...

===== OUTPUT 004 [stream] [stderr] =====

  0%|                                                                                         | 0/1475 [00:00<?, ?it/s]

===== OUTPUT 005 [stream] [stderr] =====

 92%|████████████████████████████████████████████████████████████████████▉      | 1356/1475 [00:00<00:00, 13549.87it/s]

===== OUTPUT 006 [stream] [stderr] =====

100%|███████████████████████████████████████████████████████████████████████████| 1475/1475 [00:00<00:00, 13875.99it/s]

===== OUTPUT 007 [stream] [stderr] =====


===== OUTPUT 008 [stream] [stdout] =====
Done. Files: 1475
LRU embedding loader ready (1475 proteins; maxsize=2048)
ESM2 freed
Building drug graph cache...

===== OUTPUT 009 [stream] [stderr] =====

  0%|                                                                                        | 0/17546 [00:00<?, ?it/s]

===== OUTPUT 010 [stream] [stderr] =====

  1%|▊                                                                           | 193/17546 [00:00<00:09, 1915.39it/s]

===== OUTPUT 011 [stream] [stderr] =====

  2%|█▋                                                                          | 392/17546 [00:00<00:08, 1953.33it/s]

===== OUTPUT 012 [stream] [stderr] =====

  3%|██▌                                                                         | 593/17546 [00:00<00:08, 1974.56it/s]

===== OUTPUT 013 [stream] [stderr] =====

  5%|███▌                                                                        | 833/17546 [00:00<00:07, 2137.68it/s]

===== OUTPUT 014 [stream] [stderr] =====

  6%|████▍                                                                      | 1047/17546 [00:00<00:08, 2042.96it/s]

===== OUTPUT 015 [stream] [stderr] =====

  7%|█████▌                                                                     | 1296/17546 [00:00<00:07, 2186.42it/s]

===== OUTPUT 016 [stream] [stderr] =====

  9%|██████▍                                                                    | 1516/17546 [00:00<00:08, 1950.83it/s]

===== OUTPUT 017 [stream] [stderr] =====

 10%|███████▎                                                                   | 1716/17546 [00:00<00:08, 1822.78it/s]

===== OUTPUT 018 [stream] [stderr] =====

 11%|████████▎                                                                  | 1934/17546 [00:00<00:08, 1918.98it/s]

===== OUTPUT 019 [stream] [stderr] =====

 12%|█████████▏                                                                 | 2145/17546 [00:01<00:07, 1970.25it/s]

===== OUTPUT 020 [stream] [stderr] =====

 13%|██████████                                                                 | 2346/17546 [00:01<00:08, 1886.65it/s]

===== OUTPUT 021 [stream] [stderr] =====

 14%|██████████▊                                                                | 2539/17546 [00:01<00:07, 1896.14it/s]

===== OUTPUT 022 [stream] [stderr] =====

 16%|███████████▋                                                               | 2742/17546 [00:01<00:07, 1931.65it/s]

===== OUTPUT 023 [stream] [stderr] =====

 17%|████████████▌                                                              | 2937/17546 [00:01<00:07, 1895.08it/s]

===== OUTPUT 024 [stream] [stderr] =====

 18%|█████████████▍                                                             | 3150/17546 [00:01<00:07, 1959.96it/s]

===== OUTPUT 025 [stream] [stderr] =====

 19%|██████████████▍                                                            | 3366/17546 [00:01<00:07, 2015.29it/s]

===== OUTPUT 026 [stream] [stderr] =====

 20%|███████████████▎                                                           | 3574/17546 [00:01<00:06, 2031.27it/s]

===== OUTPUT 027 [stream] [stderr] =====

 22%|████████████████▏                                                          | 3797/17546 [00:01<00:06, 2086.81it/s]

===== OUTPUT 028 [stream] [stderr] =====

 23%|█████████████████▏                                                         | 4007/17546 [00:02<00:06, 1965.45it/s]

===== OUTPUT 029 [stream] [stderr] =====

 24%|█████████████████▉                                                         | 4206/17546 [00:02<00:06, 1964.01it/s]

===== OUTPUT 030 [stream] [stderr] =====

 25%|██████████████████▊                                                        | 4404/17546 [00:02<00:08, 1528.10it/s]

===== OUTPUT 031 [stream] [stderr] =====

 26%|███████████████████▋                                                       | 4598/17546 [00:02<00:07, 1625.86it/s]

===== OUTPUT 032 [stream] [stderr] =====

 27%|████████████████████▍                                                      | 4774/17546 [00:02<00:08, 1592.03it/s]

===== OUTPUT 033 [stream] [stderr] =====

 28%|█████████████████████▏                                                     | 4943/17546 [00:02<00:08, 1471.90it/s]

===== OUTPUT 034 [stream] [stderr] =====

 29%|██████████████████████                                                     | 5159/17546 [00:02<00:07, 1643.75it/s]

===== OUTPUT 035 [stream] [stderr] =====

 30%|██████████████████████▊                                                    | 5344/17546 [00:02<00:07, 1696.13it/s]

===== OUTPUT 036 [stream] [stderr] =====

 31%|███████████████████████▌                                                   | 5524/17546 [00:02<00:06, 1722.23it/s]

===== OUTPUT 037 [stream] [stderr] =====

 32%|████████████████████████▎                                                  | 5701/17546 [00:03<00:06, 1713.92it/s]

===== OUTPUT 038 [stream] [stderr] =====

 33%|█████████████████████████                                                  | 5876/17546 [00:03<00:07, 1660.46it/s]

===== OUTPUT 039 [stream] [stderr] =====

 35%|█████████████████████████▉                                                 | 6075/17546 [00:03<00:06, 1750.57it/s]

===== OUTPUT 040 [stream] [stderr] =====

 36%|██████████████████████████▊                                                | 6286/17546 [00:03<00:06, 1850.74it/s]

===== OUTPUT 041 [stream] [stderr] =====

 37%|███████████████████████████▋                                               | 6477/17546 [00:03<00:05, 1864.63it/s]

===== OUTPUT 042 [stream] [stderr] =====

 38%|████████████████████████████▍                                              | 6665/17546 [00:03<00:07, 1551.42it/s]

===== OUTPUT 043 [stream] [stderr] =====

 39%|█████████████████████████████▏                                             | 6835/17546 [00:03<00:06, 1587.62it/s]

===== OUTPUT 044 [stream] [stderr] =====

 40%|██████████████████████████████▏                                            | 7073/17546 [00:03<00:05, 1798.07it/s]

===== OUTPUT 045 [stream] [stderr] =====

 41%|███████████████████████████████                                            | 7264/17546 [00:03<00:05, 1826.51it/s]

===== OUTPUT 046 [stream] [stderr] =====

 43%|███████████████████████████████▉                                           | 7478/17546 [00:04<00:05, 1912.52it/s]

===== OUTPUT 047 [stream] [stderr] =====

 44%|████████████████████████████████▉                                          | 7702/17546 [00:04<00:04, 2003.87it/s]

===== OUTPUT 048 [stream] [stderr] =====

 45%|█████████████████████████████████▊                                         | 7921/17546 [00:04<00:04, 2055.02it/s]

===== OUTPUT 049 [stream] [stderr] =====

 46%|██████████████████████████████████▋                                        | 8129/17546 [00:04<00:04, 2035.44it/s]

===== OUTPUT 050 [stream] [stderr] =====

 48%|███████████████████████████████████▊                                       | 8366/17546 [00:04<00:04, 2133.28it/s]

===== OUTPUT 051 [stream] [stderr] =====

 49%|████████████████████████████████████▊                                      | 8598/17546 [00:04<00:04, 2185.07it/s]

===== OUTPUT 052 [stream] [stderr] =====

 50%|█████████████████████████████████████▋                                     | 8818/17546 [00:04<00:04, 2002.71it/s]

===== OUTPUT 053 [stream] [stderr] =====

 51%|██████████████████████████████████████▌                                    | 9022/17546 [00:04<00:04, 1869.67it/s]

===== OUTPUT 054 [stream] [stderr] =====

 53%|███████████████████████████████████████▍                                   | 9218/17546 [00:04<00:04, 1891.49it/s]

===== OUTPUT 055 [stream] [stderr] =====

 54%|████████████████████████████████████████▏                                  | 9411/17546 [00:05<00:05, 1370.39it/s]

===== OUTPUT 056 [stream] [stderr] =====

 55%|████████████████████████████████████████▉                                  | 9584/17546 [00:05<00:05, 1448.79it/s]

===== OUTPUT 057 [stream] [stderr] =====

 56%|█████████████████████████████████████████▋                                 | 9755/17546 [00:05<00:05, 1509.90it/s]

===== OUTPUT 058 [stream] [stderr] =====

 57%|██████████████████████████████████████████▋                                | 9976/17546 [00:05<00:04, 1684.71it/s]

===== OUTPUT 059 [stream] [stderr] =====

 58%|██████████████████████████████████████████▊                               | 10158/17546 [00:05<00:04, 1669.52it/s]

===== OUTPUT 060 [stream] [stderr] =====

 59%|███████████████████████████████████████████▌                              | 10334/17546 [00:05<00:04, 1617.45it/s]

===== OUTPUT 061 [stream] [stderr] =====

 60%|████████████████████████████████████████████▍                             | 10548/17546 [00:05<00:03, 1755.81it/s]

===== OUTPUT 062 [stream] [stderr] =====

 61%|█████████████████████████████████████████████▎                            | 10730/17546 [00:05<00:04, 1578.60it/s]

===== OUTPUT 063 [stream] [stderr] =====

 62%|██████████████████████████████████████████████▏                           | 10948/17546 [00:06<00:03, 1733.20it/s]

===== OUTPUT 064 [stream] [stderr] =====

 63%|██████████████████████████████████████████████▉                           | 11129/17546 [00:06<00:03, 1728.22it/s]

===== OUTPUT 065 [stream] [stderr] =====

 65%|███████████████████████████████████████████████▊                          | 11339/17546 [00:06<00:03, 1828.39it/s]

===== OUTPUT 066 [stream] [stderr] =====

 66%|████████████████████████████████████████████████▌                         | 11527/17546 [00:06<00:03, 1777.60it/s]

===== OUTPUT 067 [stream] [stderr] =====

 67%|█████████████████████████████████████████████████▍                        | 11731/17546 [00:06<00:03, 1851.08it/s]

===== OUTPUT 068 [stream] [stderr] =====

 69%|██████████████████████████████████████████████████▊                       | 12035/17546 [00:06<00:02, 2187.90it/s]

===== OUTPUT 069 [stream] [stderr] =====

 70%|███████████████████████████████████████████████████▋                      | 12258/17546 [00:06<00:02, 2016.07it/s]

===== OUTPUT 070 [stream] [stderr] =====

 71%|████████████████████████████████████████████████████▌                     | 12465/17546 [00:06<00:02, 1922.44it/s]

===== OUTPUT 071 [stream] [stderr] =====

 72%|█████████████████████████████████████████████████████▌                    | 12686/17546 [00:06<00:02, 1997.66it/s]

===== OUTPUT 072 [stream] [stderr] =====

 73%|██████████████████████████████████████████████████████▎                   | 12890/17546 [00:07<00:02, 1926.18it/s]

===== OUTPUT 073 [stream] [stderr] =====

 75%|███████████████████████████████████████████████████████▏                  | 13096/17546 [00:07<00:02, 1960.39it/s]

===== OUTPUT 074 [stream] [stderr] =====

 76%|████████████████████████████████████████████████████████▏                 | 13318/17546 [00:07<00:02, 2030.84it/s]

===== OUTPUT 075 [stream] [stderr] =====

 77%|█████████████████████████████████████████████████████████                 | 13530/17546 [00:07<00:01, 2053.48it/s]

===== OUTPUT 076 [stream] [stderr] =====

 78%|█████████████████████████████████████████████████████████▉                | 13751/17546 [00:07<00:01, 2095.90it/s]

===== OUTPUT 077 [stream] [stderr] =====

 80%|██████████████████████████████████████████████████████████▉               | 13962/17546 [00:07<00:01, 2000.26it/s]

===== OUTPUT 078 [stream] [stderr] =====

 81%|███████████████████████████████████████████████████████████▊              | 14183/17546 [00:07<00:01, 2057.08it/s]

===== OUTPUT 079 [stream] [stderr] =====

 82%|████████████████████████████████████████████████████████████▋             | 14391/17546 [00:07<00:01, 1844.91it/s]

===== OUTPUT 080 [stream] [stderr] =====

 83%|█████████████████████████████████████████████████████████████▍            | 14581/17546 [00:07<00:01, 1827.70it/s]

===== OUTPUT 081 [stream] [stderr] =====

 84%|██████████████████████████████████████████████████████████████▎           | 14786/17546 [00:08<00:01, 1886.13it/s]

===== OUTPUT 082 [stream] [stderr] =====

 85%|███████████████████████████████████████████████████████████████▏          | 14978/17546 [00:08<00:01, 1676.21it/s]

===== OUTPUT 083 [stream] [stderr] =====

 87%|████████████████████████████████████████████████████████████████          | 15203/17546 [00:08<00:01, 1824.30it/s]

===== OUTPUT 084 [stream] [stderr] =====

 88%|█████████████████████████████████████████████████████████████████         | 15427/17546 [00:08<00:01, 1934.83it/s]

===== OUTPUT 085 [stream] [stderr] =====

 89%|█████████████████████████████████████████████████████████████████▉        | 15626/17546 [00:08<00:01, 1912.73it/s]

===== OUTPUT 086 [stream] [stderr] =====

 90%|██████████████████████████████████████████████████████████████████▋       | 15821/17546 [00:08<00:00, 1728.46it/s]

===== OUTPUT 087 [stream] [stderr] =====

 91%|███████████████████████████████████████████████████████████████████▍      | 16000/17546 [00:08<00:01, 1481.20it/s]

===== OUTPUT 088 [stream] [stderr] =====

 92%|████████████████████████████████████████████████████████████████████▏     | 16176/17546 [00:08<00:00, 1547.20it/s]

===== OUTPUT 089 [stream] [stderr] =====

 93%|█████████████████████████████████████████████████████████████████████▏    | 16394/17546 [00:08<00:00, 1708.14it/s]

===== OUTPUT 090 [stream] [stderr] =====

 94%|█████████████████████████████████████████████████████████████████████▉    | 16578/17546 [00:09<00:00, 1741.21it/s]

===== OUTPUT 091 [stream] [stderr] =====

 96%|██████████████████████████████████████████████████████████████████████▋   | 16759/17546 [00:09<00:00, 1719.74it/s]

===== OUTPUT 092 [stream] [stderr] =====

 97%|███████████████████████████████████████████████████████████████████████▌  | 16962/17546 [00:09<00:00, 1803.77it/s]

===== OUTPUT 093 [stream] [stderr] =====

 98%|████████████████████████████████████████████████████████████████████████▍ | 17173/17546 [00:09<00:00, 1888.24it/s]

===== OUTPUT 094 [stream] [stderr] =====

 99%|█████████████████████████████████████████████████████████████████████████▍| 17410/17546 [00:09<00:00, 2027.34it/s]

===== OUTPUT 095 [stream] [stderr] =====

100%|██████████████████████████████████████████████████████████████████████████| 17546/17546 [00:09<00:00, 1836.05it/s]

===== OUTPUT 096 [stream] [stderr] =====


===== OUTPUT 097 [stream] [stdout] =====
Cached 17546 drugs
Caching atom interaction types...

===== OUTPUT 098 [stream] [stdout] =====
Atom types cached for 17546 drugs
Train: 44732 | Valid: 5592 | Test: 5592
pKd means: {'train': 6.0543, 'valid': 6.0587, 'test': 6.051}
Warm-split overlap audit: {'valid_drugs_seen': 0.7563, 'valid_targets_seen': 0.9955, 'test_drugs_seen': 0.7418, 'test_targets_seen': 0.992}

===== OUTPUT 099 [stream] [stdout] =====
Length-bucketed training batches: enabled
torch.compile: disabled (set DTI_COMPILE=1 to opt in)
No optimizer resume state found; warm-started from surviving best-RMSE weights

===== OUTPUT 100 [stream] [stdout] =====
Surviving rmse checkpoint validation: RMSE=0.6815 CI=0.8789 r=0.8973

===== OUTPUT 101 [stream] [stdout] =====
Surviving ci checkpoint validation: RMSE=0.6815 CI=0.8789 r=0.8973

===== OUTPUT 102 [stream] [stdout] =====
Surviving pearson checkpoint validation: RMSE=0.6815 CI=0.8789 r=0.8973

============================================================
v18.2 GCN + BindingDB Kd + LOGIT_SHIFT=+0.0 — loss = MSE + NCI
  LAMBDA_GATE=0.0 (off) | LAMBDA_NCI=0.0005 (on)
============================================================
Steps per epoch: 5592

===== OUTPUT 103 [stream] [stdout] =====


===== OUTPUT 104 [stream] [stdout] =====
  ep  1 step    0/5592 | CPU=3.5GB GPU=0.1/0.6GB

===== OUTPUT 105 [stream] [stdout] =====
  ep  1 step  200/5592 | CPU=4.4GB GPU=0.1/0.7GB

===== OUTPUT 106 [stream] [stdout] =====
  ep  1 step  400/5592 | CPU=4.7GB GPU=0.1/0.7GB

===== OUTPUT 107 [stream] [stdout] =====
  ep  1 step  600/5592 | CPU=4.9GB GPU=0.1/0.7GB

===== OUTPUT 108 [stream] [stdout] =====
  ep  1 step  800/5592 | CPU=5.1GB GPU=0.1/0.7GB

===== OUTPUT 109 [stream] [stdout] =====
  ep  1 step 1000/5592 | CPU=5.2GB GPU=0.1/0.7GB

===== OUTPUT 110 [stream] [stdout] =====
  ep  1 step 1200/5592 | CPU=5.4GB GPU=0.1/0.7GB

===== OUTPUT 111 [stream] [stdout] =====
  ep  1 step 1400/5592 | CPU=5.4GB GPU=0.1/0.7GB

===== OUTPUT 112 [stream] [stdout] =====
  ep  1 step 1600/5592 | CPU=5.5GB GPU=0.1/0.7GB

===== OUTPUT 113 [stream] [stdout] =====
  ep  1 step 1800/5592 | CPU=5.6GB GPU=0.1/0.7GB

===== OUTPUT 114 [stream] [stdout] =====
  ep  1 step 2000/5592 | CPU=5.6GB GPU=0.1/0.7GB

===== OUTPUT 115 [stream] [stdout] =====
  ep  1 step 2200/5592 | CPU=5.7GB GPU=0.1/0.7GB

===== OUTPUT 116 [stream] [stdout] =====
  ep  1 step 2400/5592 | CPU=5.7GB GPU=0.1/0.7GB

===== OUTPUT 117 [stream] [stdout] =====
  ep  1 step 2600/5592 | CPU=5.8GB GPU=0.1/0.7GB

===== OUTPUT 118 [stream] [stdout] =====
  ep  1 step 2800/5592 | CPU=5.8GB GPU=0.1/0.7GB

===== OUTPUT 119 [stream] [stdout] =====
  ep  1 step 3000/5592 | CPU=5.8GB GPU=0.1/0.7GB

===== OUTPUT 120 [stream] [stdout] =====
  ep  1 step 3200/5592 | CPU=5.9GB GPU=0.1/0.7GB

===== OUTPUT 121 [stream] [stdout] =====
  ep  1 step 3400/5592 | CPU=5.9GB GPU=0.1/0.7GB

===== OUTPUT 122 [stream] [stdout] =====
  ep  1 step 3600/5592 | CPU=6.0GB GPU=0.1/0.7GB

===== OUTPUT 123 [stream] [stdout] =====
  ep  1 step 3800/5592 | CPU=6.0GB GPU=0.1/0.7GB

===== OUTPUT 124 [stream] [stdout] =====
  ep  1 step 4000/5592 | CPU=6.0GB GPU=0.1/0.7GB

===== OUTPUT 125 [stream] [stdout] =====
  ep  1 step 4200/5592 | CPU=6.0GB GPU=0.1/0.7GB

===== OUTPUT 126 [stream] [stdout] =====
  ep  1 step 4400/5592 | CPU=6.1GB GPU=0.1/0.7GB

===== OUTPUT 127 [stream] [stdout] =====
  ep  1 step 4600/5592 | CPU=6.1GB GPU=0.1/0.7GB

===== OUTPUT 128 [stream] [stdout] =====
  ep  1 step 4800/5592 | CPU=6.1GB GPU=0.1/0.7GB

===== OUTPUT 129 [stream] [stdout] =====
  ep  1 step 5000/5592 | CPU=6.1GB GPU=0.1/0.7GB

===== OUTPUT 130 [stream] [stdout] =====
  ep  1 step 5200/5592 | CPU=6.2GB GPU=0.1/0.7GB

===== OUTPUT 131 [stream] [stdout] =====
  ep  1 step 5400/5592 | CPU=6.2GB GPU=0.1/0.7GB

===== OUTPUT 132 [stream] [stdout] =====
  → epoch 1 training done, starting validation...

===== OUTPUT 133 [stream] [stdout] =====
Ep   1 | Train=0.3270 | Val=0.6913 CI=0.8798 r=0.8956 G=0.242 A=110 Ne=238 | lr=4.0e-05 | 309s  * CI

===== OUTPUT 134 [stream] [stdout] =====
  resume state saved -> training_resume_v18_2_gcn_bdb.pt

===== OUTPUT 135 [stream] [stdout] =====
  ep  2 step    0/5592 | CPU=6.2GB GPU=0.1/0.3GB

===== OUTPUT 136 [stream] [stdout] =====
  ep  2 step  200/5592 | CPU=6.2GB GPU=0.1/1.0GB

===== OUTPUT 137 [stream] [stdout] =====
  ep  2 step  400/5592 | CPU=6.2GB GPU=0.1/1.2GB

===== OUTPUT 138 [stream] [stdout] =====
  ep  2 step  600/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 139 [stream] [stdout] =====
  ep  2 step  800/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 140 [stream] [stdout] =====
  ep  2 step 1000/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 141 [stream] [stdout] =====
  ep  2 step 1200/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 142 [stream] [stdout] =====
  ep  2 step 1400/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 143 [stream] [stdout] =====
  ep  2 step 1600/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 144 [stream] [stdout] =====
  ep  2 step 1800/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 145 [stream] [stdout] =====
  ep  2 step 2000/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 146 [stream] [stdout] =====
  ep  2 step 2200/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 147 [stream] [stdout] =====
  ep  2 step 2400/5592 | CPU=6.3GB GPU=0.1/1.2GB

===== OUTPUT 148 [stream] [stdout] =====
  ep  2 step 2600/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 149 [stream] [stdout] =====
  ep  2 step 2800/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 150 [stream] [stdout] =====
  ep  2 step 3000/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 151 [stream] [stdout] =====
  ep  2 step 3200/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 152 [stream] [stdout] =====
  ep  2 step 3400/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 153 [stream] [stdout] =====
  ep  2 step 3600/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 154 [stream] [stdout] =====
  ep  2 step 3800/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 155 [stream] [stdout] =====
  ep  2 step 4000/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 156 [stream] [stdout] =====
  ep  2 step 4200/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 157 [stream] [stdout] =====
  ep  2 step 4400/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 158 [stream] [stdout] =====
  ep  2 step 4600/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 159 [stream] [stdout] =====
  ep  2 step 4800/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 160 [stream] [stdout] =====
  ep  2 step 5000/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 161 [stream] [stdout] =====
  ep  2 step 5200/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 162 [stream] [stdout] =====
  ep  2 step 5400/5592 | CPU=6.4GB GPU=0.1/1.2GB

===== OUTPUT 163 [stream] [stdout] =====
  → epoch 2 training done, starting validation...

===== OUTPUT 164 [stream] [stdout] =====
Ep   2 | Train=0.3528 | Val=0.7025 CI=0.8763 r=0.8934 G=0.240 A=106 Ne=244 | lr=4.0e-05 | 250s

===== OUTPUT 165 [stream] [stdout] =====
  resume state saved -> training_resume_v18_2_gcn_bdb.pt

===== OUTPUT 166 [stream] [stdout] =====
  ep  3 step    0/5592 | CPU=6.4GB GPU=0.1/0.5GB

===== OUTPUT 167 [stream] [stdout] =====
  ep  3 step  200/5592 | CPU=6.4GB GPU=0.1/0.7GB

===== OUTPUT 168 [stream] [stdout] =====
  ep  3 step  400/5592 | CPU=6.4GB GPU=0.1/0.7GB

===== OUTPUT 169 [stream] [stdout] =====
  ep  3 step  600/5592 | CPU=6.4GB GPU=0.1/0.7GB

===== OUTPUT 170 [stream] [stdout] =====
  ep  3 step  800/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 171 [stream] [stdout] =====
  ep  3 step 1000/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 172 [stream] [stdout] =====
  ep  3 step 1200/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 173 [stream] [stdout] =====
  ep  3 step 1400/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 174 [stream] [stdout] =====
  ep  3 step 1600/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 175 [stream] [stdout] =====
  ep  3 step 1800/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 176 [stream] [stdout] =====
  ep  3 step 2000/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 177 [stream] [stdout] =====
  ep  3 step 2200/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 178 [stream] [stdout] =====
  ep  3 step 2400/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 179 [stream] [stdout] =====
  ep  3 step 2600/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 180 [stream] [stdout] =====
  ep  3 step 2800/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 181 [stream] [stdout] =====
  ep  3 step 3000/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 182 [stream] [stdout] =====
  ep  3 step 3200/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 183 [stream] [stdout] =====
  ep  3 step 3400/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 184 [stream] [stdout] =====
  ep  3 step 3600/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 185 [stream] [stdout] =====
  ep  3 step 3800/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 186 [stream] [stdout] =====
  ep  3 step 4000/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 187 [stream] [stdout] =====
  ep  3 step 4200/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 188 [stream] [stdout] =====
  ep  3 step 4400/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 189 [stream] [stdout] =====
  ep  3 step 4600/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 190 [stream] [stdout] =====
  ep  3 step 4800/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 191 [stream] [stdout] =====
  ep  3 step 5000/5592 | CPU=6.6GB GPU=0.1/0.7GB

===== OUTPUT 192 [stream] [stdout] =====
  ep  3 step 5200/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 193 [stream] [stdout] =====
  ep  3 step 5400/5592 | CPU=6.5GB GPU=0.1/0.7GB

===== OUTPUT 194 [stream] [stdout] =====
  → epoch 3 training done, starting validation...

===== OUTPUT 195 [stream] [stdout] =====
Ep   3 | Train=0.3624 | Val=0.6982 CI=0.8750 r=0.8910 G=0.242 A=108 Ne=240 | lr=4.0e-05 | 248s

===== OUTPUT 196 [stream] [stdout] =====
  resume state saved -> training_resume_v18_2_gcn_bdb.pt

===== OUTPUT 197 [stream] [stdout] =====
  ep  4 step    0/5592 | CPU=6.5GB GPU=0.1/0.3GB

===== OUTPUT 198 [stream] [stdout] =====
  ep  4 step  200/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 199 [stream] [stdout] =====
  ep  4 step  400/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 200 [stream] [stdout] =====
  ep  4 step  600/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 201 [stream] [stdout] =====
  ep  4 step  800/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 202 [stream] [stdout] =====
  ep  4 step 1000/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 203 [stream] [stdout] =====
  ep  4 step 1200/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 204 [stream] [stdout] =====
  ep  4 step 1400/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 205 [stream] [stdout] =====
  ep  4 step 1600/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 206 [stream] [stdout] =====
  ep  4 step 1800/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 207 [stream] [stdout] =====
  ep  4 step 2000/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 208 [stream] [stdout] =====
  ep  4 step 2200/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 209 [stream] [stdout] =====
  ep  4 step 2400/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 210 [stream] [stdout] =====
  ep  4 step 2600/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 211 [stream] [stdout] =====
  ep  4 step 2800/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 212 [stream] [stdout] =====
  ep  4 step 3000/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 213 [stream] [stdout] =====
  ep  4 step 3200/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 214 [stream] [stdout] =====
  ep  4 step 3400/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 215 [stream] [stdout] =====
  ep  4 step 3600/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 216 [stream] [stdout] =====
  ep  4 step 3800/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 217 [stream] [stdout] =====
  ep  4 step 4000/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 218 [stream] [stdout] =====
  ep  4 step 4200/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 219 [stream] [stdout] =====
  ep  4 step 4400/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 220 [stream] [stdout] =====
  ep  4 step 4600/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 221 [stream] [stdout] =====
  ep  4 step 4800/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 222 [stream] [stdout] =====
  ep  4 step 5000/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 223 [stream] [stdout] =====
  ep  4 step 5200/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 224 [stream] [stdout] =====
  ep  4 step 5400/5592 | CPU=6.6GB GPU=0.1/0.9GB

===== OUTPUT 225 [stream] [stdout] =====
  → epoch 4 training done, starting validation...

===== OUTPUT 226 [stream] [stdout] =====
Ep   4 | Train=0.3569 | Val=0.6947 CI=0.8748 r=0.8929 G=0.241 A=108 Ne=240 | lr=3.9e-05 | 246s

===== OUTPUT 227 [stream] [stdout] =====
  resume state saved -> training_resume_v18_2_gcn_bdb.pt

===== OUTPUT 228 [stream] [stdout] =====
  ep  5 step    0/5592 | CPU=6.6GB GPU=0.1/0.4GB

===== OUTPUT 229 [stream] [stdout] =====
  ep  5 step  200/5592 | CPU=6.6GB GPU=0.1/0.6GB

===== OUTPUT 230 [stream] [stdout] =====
  ep  5 step  400/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 231 [stream] [stdout] =====
  ep  5 step  600/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 232 [stream] [stdout] =====
  ep  5 step  800/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 233 [stream] [stdout] =====
  ep  5 step 1000/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 234 [stream] [stdout] =====
  ep  5 step 1200/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 235 [stream] [stdout] =====
  ep  5 step 1400/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 236 [stream] [stdout] =====
  ep  5 step 1600/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 237 [stream] [stdout] =====
  ep  5 step 1800/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 238 [stream] [stdout] =====
  ep  5 step 2000/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 239 [stream] [stdout] =====
  ep  5 step 2200/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 240 [stream] [stdout] =====
  ep  5 step 2400/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 241 [stream] [stdout] =====
  ep  5 step 2600/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 242 [stream] [stdout] =====
  ep  5 step 2800/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 243 [stream] [stdout] =====
  ep  5 step 3000/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 244 [stream] [stdout] =====
  ep  5 step 3200/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 245 [stream] [stdout] =====
  ep  5 step 3400/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 246 [stream] [stdout] =====
  ep  5 step 3600/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 247 [stream] [stdout] =====
  ep  5 step 3800/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 248 [stream] [stdout] =====
  ep  5 step 4000/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 249 [stream] [stdout] =====
  ep  5 step 4200/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 250 [stream] [stdout] =====
  ep  5 step 4400/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 251 [stream] [stdout] =====
  ep  5 step 4600/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 252 [stream] [stdout] =====
  ep  5 step 4800/5592 | CPU=6.6GB GPU=0.1/0.8GB

===== OUTPUT 253 [stream] [stdout] =====
  ep  5 step 5000/5592 | CPU=6.7GB GPU=0.1/0.8GB

===== OUTPUT 254 [stream] [stdout] =====
  ep  5 step 5200/5592 | CPU=6.7GB GPU=0.1/0.8GB

===== OUTPUT 255 [stream] [stdout] =====
  ep  5 step 5400/5592 | CPU=6.7GB GPU=0.1/0.8GB

===== OUTPUT 256 [stream] [stdout] =====
  → epoch 5 training done, starting validation...

===== OUTPUT 257 [stream] [stdout] =====
Ep   5 | Train=0.3514 | Val=0.6879 CI=0.8756 r=0.8941 G=0.239 A=108 Ne=237 | lr=3.9e-05 | 245s

===== OUTPUT 258 [stream] [stdout] =====
  resume state saved -> training_resume_v18_2_gcn_bdb.pt

===== OUTPUT 259 [stream] [stdout] =====
  ep  6 step    0/5592 | CPU=6.7GB GPU=0.1/0.4GB

===== OUTPUT 260 [stream] [stdout] =====
  ep  6 step  200/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 261 [stream] [stdout] =====
  ep  6 step  400/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 262 [stream] [stdout] =====
  ep  6 step  600/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 263 [stream] [stdout] =====
  ep  6 step  800/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 264 [stream] [stdout] =====
  ep  6 step 1000/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 265 [stream] [stdout] =====
  ep  6 step 1200/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 266 [stream] [stdout] =====
  ep  6 step 1400/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 267 [stream] [stdout] =====
  ep  6 step 1600/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 268 [stream] [stdout] =====
  ep  6 step 1800/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 269 [stream] [stdout] =====
  ep  6 step 2000/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 270 [stream] [stdout] =====
  ep  6 step 2200/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 271 [stream] [stdout] =====
  ep  6 step 2400/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 272 [stream] [stdout] =====
  ep  6 step 2600/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 273 [stream] [stdout] =====
  ep  6 step 2800/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 274 [stream] [stdout] =====
  ep  6 step 3000/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 275 [stream] [stdout] =====
  ep  6 step 3200/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 276 [stream] [stdout] =====
  ep  6 step 3400/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 277 [stream] [stdout] =====
  ep  6 step 3600/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 278 [stream] [stdout] =====
  ep  6 step 3800/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 279 [stream] [stdout] =====
  ep  6 step 4000/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 280 [stream] [stdout] =====
  ep  6 step 4200/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 281 [stream] [stdout] =====
  ep  6 step 4400/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 282 [stream] [stdout] =====
  ep  6 step 4600/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 283 [stream] [stdout] =====
  ep  6 step 4800/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 284 [stream] [stdout] =====
  ep  6 step 5000/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 285 [stream] [stdout] =====
  ep  6 step 5200/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 286 [stream] [stdout] =====
  ep  6 step 5400/5592 | CPU=6.7GB GPU=0.1/0.7GB

===== OUTPUT 287 [stream] [stdout] =====
  → epoch 6 training done, starting validation...

===== OUTPUT 288 [stream] [stdout] =====
Ep   6 | Train=0.3497 | Val=0.6947 CI=0.8764 r=0.8941 G=0.246 A=112 Ne=239 | lr=3.8e-05 | 244s

===== OUTPUT 289 [stream] [stdout] =====
  resume state saved -> training_resume_v18_2_gcn_bdb.pt

===== OUTPUT 290 [stream] [stdout] =====
  ep  7 step    0/5592 | CPU=6.7GB GPU=0.1/0.5GB

===== OUTPUT 291 [stream] [stdout] =====
  ep  7 step  200/5592 | CPU=6.7GB GPU=0.1/0.6GB

===== OUTPUT 292 [stream] [stdout] =====
  ep  7 step  400/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 293 [stream] [stdout] =====
  ep  7 step  600/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 294 [stream] [stdout] =====
  ep  7 step  800/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 295 [stream] [stdout] =====
  ep  7 step 1000/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 296 [stream] [stdout] =====
  ep  7 step 1200/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 297 [stream] [stdout] =====
  ep  7 step 1400/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 298 [stream] [stdout] =====
  ep  7 step 1600/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 299 [stream] [stdout] =====
  ep  7 step 1800/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 300 [stream] [stdout] =====
  ep  7 step 2000/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 301 [stream] [stdout] =====
  ep  7 step 2200/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 302 [stream] [stdout] =====
  ep  7 step 2400/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 303 [stream] [stdout] =====
  ep  7 step 2600/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 304 [stream] [stdout] =====
  ep  7 step 2800/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 305 [stream] [stdout] =====
  ep  7 step 3000/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 306 [stream] [stdout] =====
  ep  7 step 3200/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 307 [stream] [stdout] =====
  ep  7 step 3400/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 308 [stream] [stdout] =====
  ep  7 step 3600/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 309 [stream] [stdout] =====
  ep  7 step 3800/5592 | CPU=6.7GB GPU=0.1/0.9GB

===== OUTPUT 310 [stream] [stdout] =====
  ep  7 step 4000/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 311 [stream] [stdout] =====
  ep  7 step 4200/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 312 [stream] [stdout] =====
  ep  7 step 4400/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 313 [stream] [stdout] =====
  ep  7 step 4600/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 314 [stream] [stdout] =====
  ep  7 step 4800/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 315 [stream] [stdout] =====
  ep  7 step 5000/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 316 [stream] [stdout] =====
  ep  7 step 5200/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 317 [stream] [stdout] =====
  ep  7 step 5400/5592 | CPU=6.8GB GPU=0.1/0.9GB

===== OUTPUT 318 [stream] [stdout] =====
  → epoch 7 training done, starting validation...

===== OUTPUT 319 [stream] [stdout] =====
Ep   7 | Train=0.3459 | Val=0.6912 CI=0.8763 r=0.8936 G=0.243 A=110 Ne=237 | lr=3.7e-05 | 245s

===== OUTPUT 320 [stream] [stdout] =====
  resume state saved -> training_resume_v18_2_gcn_bdb.pt

===== OUTPUT 321 [stream] [stdout] =====
Early stopping: no RMSE improvement for 7 epochs

============================================================
Training: 1787s (29.8 min)
Best RMSE: 0.6815 @ep0 | CI: 0.8798 @ep1 | Pearson: 0.8973 @ep0
============================================================

Test Results:
====================================================================

===== OUTPUT 322 [stream] [stdout] =====
Best RMSE    -> RMSE=0.6929 | MSE=0.4800 | CI=0.8821 | Pearson=0.8973

===== OUTPUT 323 [stream] [stdout] =====
Best CI      -> RMSE=0.6941 | MSE=0.4817 | CI=0.8822 | Pearson=0.8980

===== OUTPUT 324 [stream] [stdout] =====
Best Pearson -> RMSE=0.6929 | MSE=0.4801 | CI=0.8821 | Pearson=0.8973
====================================================================

===== OUTPUT 325 [stream] [stdout] =====
Curves and machine-readable history saved

======================================================================
v18.2 GCN + BindingDB Kd + LOGIT_SHIFT — TRAINING + EXPLAINABILITY READY
======================================================================
  Dataset                    : BindingDB Kd
  Drug encoder               : DrugGCN (GCNConv x 3)
  Auxiliary losses kept (1)  : nci_guided_loss
  LAMBDA_GATE                : 0.0  (معطّلة)
  LAMBDA_NCI                 : 0.0005  (شغالة)
  LOGIT_SHIFT (diagnostic)   : +0.00
  LAMBDA_GATE_LOCALITY       : 0.0  (removed)
  LAMBDA_MOTIF               : 0.0  (removed)
  LAMBDA_DIVERSITY           : 0.0  (removed)
  LAMBDA_ALIGN               : 0.0  (removed)
  Atom-type cache (drugs)    : 17546
  Locality sigma=26.0 scale=2.0
  BATCH=8 | EPOCHS=30 | WARMUP=2
  MAX_TRAIN_LEN=1024 | LRU embedding cache: CacheInfo(hits=384345, misses=1475, maxsize=2048, currsize=1475)
======================================================================
```

## Cell 06 — markdown
Execution count: None

```text
[No cell output]
```

## Cell 07 — code
Execution count: 5

```text
===== OUTPUT 000 [stream] [stdout] =====

======================================================================
EXPLAINER SAMPLE A (v18.2 NCI, BindingDB Kd) — IG-Centered Analysis
======================================================================

===== OUTPUT 001 [stream] [stdout] =====
Sample index   : 2
Protein length : 645
Drug atoms     : 23

===== OUTPUT 002 [stream] [stdout] =====
Predicted pKd  : 4.9872

======================================================================
TOP ATTRIBUTED RESIDUES
======================================================================
 1. Residue  192 T | score=1.0000 IG=0.9866 sG×I=0.4872 ★
 2. Residue   42 V | score=0.8956 IG=1.0000 sG×I=0.0870
 3. Residue  212 S | score=0.7824 IG=0.8306 sG×I=0.2049 ★
 4. Residue  219 C | score=0.7285 IG=0.8043 sG×I=0.0983 ★
 5. Residue  194 T | score=0.7167 IG=0.7333 sG×I=0.2706 ★
 6. Residue   41 T | score=0.6638 IG=0.6885 sG×I=0.2225 ★
 7. Residue  179 R | score=0.6586 IG=0.4234 sG×I=1.0000 ★
 8. Residue  218 A | score=0.6336 IG=0.4354 sG×I=0.8775
 9. Residue  164 F | score=0.6257 IG=0.4563 sG×I=0.7878
10. Residue   60 K | score=0.6256 IG=0.5871 sG×I=0.3949 ★
11. Residue  197 Y | score=0.4213 IG=0.4257 sG×I=0.1753 ★
12. Residue  198 M | score=0.4198 IG=0.3465 sG×I=0.4075
13. Residue  107 T | score=0.3868 IG=0.2294 sG×I=0.6452 ★
14. Residue   37 G | score=0.3860 IG=0.4406 sG×I=0.0090
15. Residue  141 L | score=0.3425 IG=0.2795 sG×I=0.3421
16. Residue   38 S | score=0.2653 IG=0.2597 sG×I=0.1355 ★
17. Residue  277 A | score=0.2635 IG=0.0696 sG×I=0.6993
18. Residue  196 H | score=0.2617 IG=0.1926 sG×I=0.3243 ★
19. Residue  161 K | score=0.1911 IG=0.2061 sG×I=0.0406 ★
20. Residue   39 F | score=0.1790 IG=0.2029 sG×I=0.0083
21. Residue   40 G | score=0.1780 IG=0.2010 sG×I=0.0104
22. Residue  148 M | score=0.1748 IG=0.1017 sG×I=0.2975
23. Residue  343 R | score=0.1746 IG=0.0896 sG×I=0.3332 ★
24. Residue  159 K | score=0.1742 IG=0.1961 sG×I=0.0123 ★
25. Residue  215 W | score=0.1702 IG=0.1707 sG×I=0.0745 ★

======================================================================
TOP GATE-LOCALIZED RESIDUES
======================================================================
 1. Residue  219 C | gate=1.0000 ★
 2. Residue  212 S | gate=0.9964 ★
 3. Residue  194 T | gate=0.9917 ★
 4. Residue  196 H | gate=0.9820 ★
 5. Residue  214 I | gate=0.9784
 6. Residue  160 S | gate=0.9783 ★
 7. Residue  218 A | gate=0.9757
 8. Residue  220 I | gate=0.9696
 9. Residue  198 M | gate=0.9683
10. Residue  192 T | gate=0.9680 ★
11. Residue  213 D | gate=0.9660 ★
12. Residue  159 K | gate=0.9592 ★
13. Residue  217 L | gate=0.9589
14. Residue  211 K | gate=0.9530 ★
15. Residue  162 N | gate=0.9504 ★
16. Residue  197 Y | gate=0.9458 ★
17. Residue  161 K | gate=0.9400 ★
18. Residue   41 T | gate=0.9327 ★
19. Residue   38 S | gate=0.9242 ★
20. Residue   39 F | gate=0.9232
21. Residue   40 G | gate=0.9210
22. Residue  195 P | gate=0.9198
23. Residue  179 R | gate=0.9181 ★
24. Residue  200 P | gate=0.9128
25. Residue  158 L | gate=0.9122

======================================================================
TOP DRUG ATOMS
======================================================================
 1. Atom   1 (C) | fused=1.0000 grad=0.8005 mask=1.0000
 2. Atom  10 (C) | fused=0.7884 grad=1.0000 mask=0.6040
 3. Atom   9 (C) | fused=0.7187 grad=0.6627 mask=0.6751
 4. Atom  14 (C) | fused=0.3775 grad=0.3443 mask=0.3565
 5. Atom  15 (N) | fused=0.3723 grad=0.1520 mask=0.4453
 6. Atom  12 (C) | fused=0.3663 grad=0.5368 mask=0.2445
 7. Atom   7 (C) | fused=0.3385 grad=0.2140 mask=0.3670
 8. Atom   8 (C) | fused=0.3289 grad=0.3519 mask=0.2846
 9. Atom   6 (C) | fused=0.2912 grad=0.2613 mask=0.2771
10. Atom  18 (N) | fused=0.2894 grad=0.0201 mask=0.3951
11. Atom  20 (C) | fused=0.2757 grad=0.5486 mask=0.1118
12. Atom  22 (C) | fused=0.2450 grad=0.2090 mask=0.2385
13. Atom  21 (N) | fused=0.2354 grad=0.2999 mask=0.1796
14. Atom  19 (N) | fused=0.2247 grad=0.2516 mask=0.1888
15. Atom  13 (C) | fused=0.1901 grad=0.2911 mask=0.1206
16. Atom  11 (O) | fused=0.1305 grad=0.0469 mask=0.1593
17. Atom   2 (C) | fused=0.1141 grad=0.0275 mask=0.1460
18. Atom   0 (C) | fused=0.1141 grad=0.0275 mask=0.1460
19. Atom  17 (C) | fused=0.0820 grad=0.0738 mask=0.0779
20. Atom   5 (C) | fused=0.0819 grad=0.0152 mask=0.1071
21. Atom  16 (C) | fused=0.0616 grad=0.0756 mask=0.0485
22. Atom   4 (N) | fused=0.0578 grad=0.1116 mask=0.0251
23. Atom   3 (N) | fused=0.0567 grad=0.0955 mask=0.0317

======================================================================
FUNCTIONAL GROUPS
======================================================================
 1. Aromatic ring      atoms=[8, 9, 10, 12, 13, 14] score=0.4617
 2. Amine              atoms=[18] score=0.2894
 3. Aromatic ring      atoms=[16, 17, 19, 20, 21, 22] score=0.1874
 4. Hydroxyl           atoms=[11] score=0.1305

======================================================================
KINASE MOTIF ANALYSIS
======================================================================
HRD        at residues 155-157
DFG        at residues 174-176

Anchor positions
  DFG     : 174
  HRD     : 155
  VAIK    : not found
  LGQGAFG : not found
  Kinase  : YES (2 anchor(s))

======================================================================
MOTIF OVERLAP
======================================================================
No motif overlap with top residues

======================================================================
DOMINANT REGIONS
======================================================================
By attribution:
  1. Hinge (HRD<->DFG)        attr=0.1361 a_hits=3
  2. Pre-DFG / b5             attr=0.0848 a_hits=4
  3. Catalytic loop (HRD)     attr=0.0828 a_hits=2
  4. Activation loop          attr=0.0760 a_hits=1
  5. aC-helix (est<-HRD)      attr=0.0670 a_hits=3
By gate:
  1. Catalytic loop (HRD)     gate=0.8263 g_hits=5
  2. Pre-DFG / b5             gate=0.6226 g_hits=5
  3. Hinge (HRD<->DFG)        gate=0.5959 g_hits=4
  4. Activation loop          gate=0.4458 g_hits=1
  5. aC-helix (est<-HRD)      gate=0.2896 g_hits=2

======================================================================
FINAL SUMMARY
======================================================================
Causal ratio           : 31.78x [EXCELLENT]
Attribution-gate corr  : 0.6520
Active gate residues   : 69

======================================================================
INTERPRETATION
======================================================================
Weak motif alignment — expected if gate sparsity and
residue-type compatibility alone are insufficient to
re-discover kinase motifs without region_overlap_loss.
======================================================================

======================================================================
CROSS-ATTENTION  GROUP <-> MOTIF/REGION  (exploratory associations)
======================================================================
A (atoms x residues): (23, 645) | row-sum~1.000
Note: A is a POST-GATED association map, not an interaction/contact map.

GROUP x REGION  (ENRICHMENT = observed / uniform-expected)
                 aC-helix (est<-    Pre-DFG / b5 Hinge (HRD<->DF Catalytic loop  Activation loop
Hydroxyl                    0.04            7.28           15.87            0.08            0.02   (n_atoms=1)
Amine                       0.13            1.81            3.39            0.12            1.19   (n_atoms=1)
Aromatic ring               0.29            6.23           10.73            1.55            3.60   (n_atoms=12)

TOP GROUP -> REGION ASSOCIATIONS (enrichment)
   1. Hydroxyl         -> Hinge (HRD<->DFG)    15.87x expected
   2. Aromatic ring    -> Hinge (HRD<->DFG)    10.73x expected
   3. Hydroxyl         -> Pre-DFG / b5         7.28x expected
   4. Aromatic ring    -> Pre-DFG / b5         6.23x expected
   5. Aromatic ring    -> Activation loop      3.60x expected
   6. Amine            -> Hinge (HRD<->DFG)    3.39x expected
   7. Amine            -> Pre-DFG / b5         1.81x expected
   8. Aromatic ring    -> Catalytic loop (HRD) 1.55x expected
   9. Amine            -> Activation loop      1.19x expected
  10. Aromatic ring    -> aC-helix (est<-HRD)  0.29x expected
  11. Amine            -> aC-helix (est<-HRD)  0.13x expected
  12. Amine            -> Catalytic loop (HRD) 0.12x expected

----------------------------------------------------------------------
CONTROL — UNTRAINED model (fresh weights). High enrichment
here = length/architecture artifact, NOT learned signal:
  1. Aromatic ring    -> Catalytic loop (HRD) 1.36x  (untrained)
  2. Aromatic ring    -> Pre-DFG / b5         1.32x  (untrained)
  3. Aromatic ring    -> Hinge (HRD<->DFG)    1.32x  (untrained)
  4. Hydroxyl         -> Catalytic loop (HRD) 1.25x  (untrained)
  5. Amine            -> Catalytic loop (HRD) 1.24x  (untrained)

======================================================================
EXPLAINABILITY TEST COMPLETE
======================================================================
```

## Cell 08 — code
Execution count: 6

```text
===== OUTPUT 000 [stream] [stdout] =====

======================================================================
EXPLAINER SAMPLE B (v18.2 NCI, BindingDB Kd) — IG-Centered Analysis
======================================================================

===== OUTPUT 001 [stream] [stdout] =====
Sample index   : 3
Protein length : 648
Drug atoms     : 41

===== OUTPUT 002 [stream] [stdout] =====
Predicted pKd  : 6.1234

======================================================================
TOP ATTRIBUTED RESIDUES
======================================================================
 1. Residue  170 K | score=1.0000 IG=1.0000 sG×I=0.7127 ★
 2. Residue  474 F | score=0.9135 IG=0.9198 sG×I=0.6321
 3. Residue  163 R | score=0.7867 IG=0.8053 sG×I=0.5048 ★
 4. Residue  154 C | score=0.7631 IG=0.8709 sG×I=0.2203 ★
 5. Residue  258 S | score=0.6778 IG=0.5054 sG×I=1.0000 ★
 6. Residue  167 C | score=0.6068 IG=0.7248 sG×I=0.0786 ★
 7. Residue  530 V | score=0.6059 IG=0.6874 sG×I=0.1874
 8. Residue  451 T | score=0.6045 IG=0.5488 sG×I=0.5979 ★
 9. Residue  374 K | score=0.5041 IG=0.5453 sG×I=0.2355 ★
10. Residue  255 R | score=0.4887 IG=0.4833 sG×I=0.3646 ★
11. Residue  468 M | score=0.4529 IG=0.4174 sG×I=0.4296
12. Residue   68 V | score=0.4447 IG=0.3102 sG×I=0.7203
13. Residue  146 L | score=0.3962 IG=0.2793 sG×I=0.6331
14. Residue  470 S | score=0.3923 IG=0.3364 sG×I=0.4474 ★
15. Residue  598 F | score=0.3777 IG=0.3473 sG×I=0.3603
16. Residue  356 S | score=0.3591 IG=0.2302 sG×I=0.6424 ★
17. Residue  257 T | score=0.3412 IG=0.2480 sG×I=0.5227 ★
18. Residue  165 Q | score=0.3202 IG=0.3668 sG×I=0.0882 ★
19. Residue  142 R | score=0.3050 IG=0.3561 sG×I=0.0642 ★
20. Residue  536 V | score=0.3013 IG=0.2663 sG×I=0.3199
21. Residue  155 Q | score=0.2716 IG=0.1724 sG×I=0.4912 ★
22. Residue  532 S | score=0.2667 IG=0.2796 sG×I=0.1516 ★
23. Residue  469 K | score=0.2641 IG=0.2220 sG×I=0.3145 ★
24. Residue  162 F | score=0.2617 IG=0.2544 sG×I=0.2084
25. Residue  420 T | score=0.2540 IG=0.2228 sG×I=0.2746 ★

======================================================================
TOP GATE-LOCALIZED RESIDUES
======================================================================
 1. Residue  530 V | gate=1.0000
 2. Residue  451 T | gate=0.9857 ★
 3. Residue  468 M | gate=0.9778
 4. Residue  450 Q | gate=0.9687 ★
 5. Residue  170 K | gate=0.9678 ★
 6. Residue  469 K | gate=0.9577 ★
 7. Residue  154 C | gate=0.9571 ★
 8. Residue  528 S | gate=0.9542 ★
 9. Residue  532 S | gate=0.9467 ★
10. Residue  470 S | gate=0.9397 ★
11. Residue  163 R | gate=0.9304 ★
12. Residue  534 G | gate=0.9261
13. Residue  529 D | gate=0.9206 ★
14. Residue  168 G | gate=0.9066
15. Residue  531 Y | gate=0.8908 ★
16. Residue  467 D | gate=0.8904 ★
17. Residue  536 V | gate=0.8893
18. Residue  535 I | gate=0.8878
19. Residue  449 R | gate=0.8795 ★
20. Residue  474 F | gate=0.8726
21. Residue  374 K | gate=0.8690 ★
22. Residue  533 Y | gate=0.8668 ★
23. Residue  165 Q | gate=0.8645 ★
24. Residue  169 Y | gate=0.8602 ★
25. Residue  472 N | gate=0.8464 ★

======================================================================
TOP DRUG ATOMS
======================================================================
 1. Atom  22 (C) | fused=1.0000 grad=1.0000 mask=1.0000
 2. Atom  27 (N) | fused=0.6529 grad=0.5425 mask=0.7082
 3. Atom  21 (C) | fused=0.5280 grad=0.5605 mask=0.5117
 4. Atom  19 (C) | fused=0.4889 grad=0.4580 mask=0.5044
 5. Atom  28 (C) | fused=0.4832 grad=0.3704 mask=0.5396
 6. Atom  15 (N) | fused=0.4130 grad=0.3281 mask=0.4554
 7. Atom   6 (C) | fused=0.3859 grad=0.7345 mask=0.2115
 8. Atom  24 (C) | fused=0.3594 grad=0.4093 mask=0.3345
 9. Atom  23 (C) | fused=0.3594 grad=0.4093 mask=0.3344
10. Atom  25 (C) | fused=0.3594 grad=0.4093 mask=0.3344
11. Atom  18 (N) | fused=0.3288 grad=0.2511 mask=0.3676
12. Atom  31 (N) | fused=0.3125 grad=0.5190 mask=0.2093
13. Atom  26 (N) | fused=0.2598 grad=0.5666 mask=0.1063
14. Atom  32 (C) | fused=0.2557 grad=0.7327 mask=0.0172
15. Atom  30 (C) | fused=0.2171 grad=0.3642 mask=0.1436
16. Atom  38 (C) | fused=0.2148 grad=0.1066 mask=0.2689
17. Atom  33 (O) | fused=0.2120 grad=0.1806 mask=0.2277
18. Atom   2 (C) | fused=0.2103 grad=0.0950 mask=0.2679
19. Atom   7 (N) | fused=0.2088 grad=0.2218 mask=0.2023
20. Atom  20 (C) | fused=0.1979 grad=0.2870 mask=0.1533
21. Atom   5 (N) | fused=0.1735 grad=0.1663 mask=0.1771
22. Atom  35 (C) | fused=0.1599 grad=0.1158 mask=0.1819
23. Atom   4 (C) | fused=0.1581 grad=0.0547 mask=0.2099
24. Atom  34 (C) | fused=0.1511 grad=0.1524 mask=0.1504
25. Atom  10 (C) | fused=0.1446 grad=0.1797 mask=0.1270

======================================================================
FUNCTIONAL GROUPS
======================================================================
 1. Pyridine           atoms=[31, 30, 29, 28, 34, 32] score=0.2443
 2. Aromatic ring      atoms=[28, 29, 30, 31, 32, 34] score=0.2443
 3. Amide              atoms=[15, 16, 17] score=0.1839
 4. Aromatic ring      atoms=[4, 5, 6, 7, 8, 36] score=0.1815
 5. Amide              atoms=[18, 16, 17] score=0.1558
 6. Ether              atoms=[39, 38, 40] score=0.1545
 7. Ether              atoms=[1, 0, 2] score=0.1535
 8. Ether              atoms=[9, 8, 10] score=0.1272
 9. Aromatic ring      atoms=[2, 3, 4, 36, 37, 38] score=0.1197
10. Aromatic ring      atoms=[10, 11, 12, 13, 14, 35] score=0.0844

======================================================================
KINASE MOTIF ANALYSIS
======================================================================
HRD        at residues 465-467
DFG        at residues 485-487

Anchor positions
  DFG     : 485
  HRD     : 465
  VAIK    : not found
  LGQGAFG : not found
  Kinase  : YES (2 anchor(s))

======================================================================
MOTIF OVERLAP
======================================================================
HRD       
  Gate hits        : [467]

======================================================================
DOMINANT REGIONS
======================================================================
By attribution:
  1. Hinge (HRD<->DFG)        attr=0.1678 a_hits=2
  2. Catalytic loop (HRD)     attr=0.1422 a_hits=3
  3. Pre-DFG / b5             attr=0.1178 a_hits=4
  4. P-loop (est<-DFG)        attr=0.0988 a_hits=3
  5. Activation loop          attr=0.0201 a_hits=0
  6. aC-helix (est<-HRD)      attr=0.0036 a_hits=0
By gate:
  1. Catalytic loop (HRD)     gate=0.7611 g_hits=5
  2. Pre-DFG / b5             gate=0.5546 g_hits=6
  3. Hinge (HRD<->DFG)        gate=0.4967 g_hits=3
  4. Activation loop          gate=0.2183 g_hits=0
  5. P-loop (est<-DFG)        gate=0.1246 g_hits=0
  6. aC-helix (est<-HRD)      gate=0.0126 g_hits=0

======================================================================
FINAL SUMMARY
======================================================================
Causal ratio           : 7.24x [STRONG]
Attribution-gate corr  : 0.5981
Active gate residues   : 91

======================================================================
INTERPRETATION
======================================================================
Gate localization aligns with kinase motifs while IG
attribution highlights affinity-relevant residues outside
the canonical motifs. In this file the gate is NOT trained
on motif positions (no region_overlap_loss), so the gate-
motif overlap is EMERGENT, not enforced.
======================================================================

======================================================================
CROSS-ATTENTION  GROUP <-> MOTIF/REGION  (exploratory associations)
======================================================================
A (atoms x residues): (41, 648) | row-sum~1.000
Note: A is a POST-GATED association map, not an interaction/contact map.

GROUP x REGION  (ENRICHMENT = observed / uniform-expected)
                 P-loop (est<-DF aC-helix (est<-    Pre-DFG / b5 Hinge (HRD<->DF Catalytic loop  Activation loop
Carbonyl                    1.21            0.00            2.03            2.70            2.16            0.90   (n_atoms=2)
Amide                       1.65            0.00            1.07            1.44            1.10            2.51   (n_atoms=4)
Ether                       0.02            0.01            3.31            6.78            2.13            3.12   (n_atoms=9)
Aromatic ring               0.12            0.01            6.66           12.37            2.65            0.77   (n_atoms=22)
Pyridine                    0.06            0.01            7.71           13.55            3.83            1.25   (n_atoms=6)

TOP GROUP -> REGION ASSOCIATIONS (enrichment)
   1. Pyridine         -> Hinge (HRD<->DFG)    13.55x expected
   2. Aromatic ring    -> Hinge (HRD<->DFG)    12.37x expected
   3. Pyridine         -> Pre-DFG / b5         7.71x expected
   4. Ether            -> Hinge (HRD<->DFG)    6.78x expected
   5. Aromatic ring    -> Pre-DFG / b5         6.66x expected
   6. Pyridine         -> Catalytic loop (HRD) 3.83x expected
   7. Ether            -> Pre-DFG / b5         3.31x expected
   8. Ether            -> Activation loop      3.12x expected
   9. Carbonyl         -> Hinge (HRD<->DFG)    2.70x expected
  10. Aromatic ring    -> Catalytic loop (HRD) 2.65x expected
  11. Amide            -> Activation loop      2.51x expected
  12. Carbonyl         -> Catalytic loop (HRD) 2.16x expected

----------------------------------------------------------------------
CONTROL — UNTRAINED model (fresh weights). High enrichment
here = length/architecture artifact, NOT learned signal:
  1. Aromatic ring    -> Catalytic loop (HRD) 1.34x  (untrained)
  2. Pyridine         -> Catalytic loop (HRD) 1.33x  (untrained)
  3. Pyridine         -> Pre-DFG / b5         1.29x  (untrained)
  4. Aromatic ring    -> Pre-DFG / b5         1.29x  (untrained)
  5. Ether            -> Catalytic loop (HRD) 1.28x  (untrained)

======================================================================
EXPLAINABILITY TEST COMPLETE
======================================================================
```

## Cell 09 — code
Execution count: 7

```text
===== OUTPUT 000 [stream] [stdout] =====
barq iam finished back to codex and i will do the rest
```
