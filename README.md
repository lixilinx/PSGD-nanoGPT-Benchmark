# PSGD nanoGPT Benchmark
Benchmarking AdamW, Muon and PSGD on nanoGPT training. AI generated code. 

## Preparing work
* You need to download the FineWeb-10B shards from Hugging Face. 
* You need to copy [this PSGD optimizer](https://github.com/lixilinx/psgd_torch/blob/master/simplest_standalone_psgd.py) and save it as psgd.py.

## How each optimizer is tuned

* AdamW: beta (0.9, 0.95); grad norm clip 1.0; lr x wd searched {1e-3, 2e-3, 4e-3, 8e-3} x {0.05, 0.1}.
* Muon: Nesterov momentum 0.95; 5 NS steps; AdamW on embeddings and LN; lr x wd searched {0.01, 0.02, 0.04} x {0.05, 0.1, 0.2}.
* PSGD: Nesterov momentum 0.95; max_skew = 1; lr * wd approximately matches Muon's; lr x grad_clip searched {5e-4, 7e-4, 1e-3} x {(1, 2.5), (1, 5), (2, 10)}.

PSGD's default grad_clip thresholds, (2, 10), are too loose and the training is unstable. For its other settings, we try to match them with that of Muon. 
  
## Benchmarking results

PSGD leads Muon by about 0.05. AdamW's results are not shown here (lagging Muon by roughly 0.05 too). PSGD is surprisingly stable: its four convergence curves almost overlap. 

All the optimizers are compiled and their walltimes per step are comparable (on my hardware: AdamW 313 ms; Muon 318 ms; PSGD 324 ms). PSGD's walltime can be further reduced without hurting performance by updating Q less frequently (now updated every step). Its performance can be slightly improved by setting a larger max_skew.    

![](https://github.com/lixilinx/PSGD-nanoGPT-Benchmark/blob/main/nanogpt_convergence_curves.png)

