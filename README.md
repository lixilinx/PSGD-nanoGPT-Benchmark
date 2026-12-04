# PSGD nanoGPT Benchmark
Benchmarking AdamW, Muon and PSGD on nanoGPT training.\
AI generated code. 

## Preparing work
* Download the FineWeb-10B shards from Hugging Face. 
* Copy [this PSGD optimizer](https://github.com/lixilinx/psgd_torch/blob/master/simplest_standalone_psgd.py) and save it as psgd.py.

## How each optimizer is tuned

* **AdamW**: ```lr``` 4e-3; ```beta``` (0.9, 0.95); ```wd``` 0.1; grad-norm clip 1.0.\
  Searched {```lr```: 1e-3, 2e-3, 4e-3, 8e-3} x {```wd```: 0.05, 0.1}.
* **Muon**: ```lr``` 0.02; ```wd``` 0.1; Nesterov momentum 0.95; 5 NS steps; torch.optim.Muon defaults.\
  AdamW on embeddings and LN: ```lr``` 2e-3; ```beta``` (0.9, 0.95), grad-norm clip 1.0.\
  Searched {```lr```: 0.01, 0.02, 0.04} x {```wd```: 0.05, 0.1, 0.2}.
* **PSGD**: ```lr``` 7e-4; Nesterov momentum 0.95; ```preconditioner_max_skew``` = 1; ```wd``` 0.3.\
  Searched {```lr```: 5e-4, 7e-4, 1e-3} x {```grad_clip_max_amps```: (1, 2.5), (1, 5), (2, 10)}; ```wd``` ~ 2e-4/```lr```, matching Muon's ```lr*wd```.

  We try to match PSGD's settings with Muon's. Its other unique settings are not fully explored:\
  (```lr_preconditioner```, ```betaL```): fixed to (0.5, 0.9); seems no gain by annealing to a small ```lr_preconditioner```; significantly faster initial convergence by increasing ```lr_preconditioner``` and decreasing ```betaL```.\
  ```grad_clip_max_amps```: default (2, 10) is too loose, unstable training; (1, 2.5) clamps 1% numbers from N(0, 1) distribution.\
  ```preconditioner_update_probability```: fixed to 1.0; seems no performance loss by annealing to ```1 - beta```.\
  ```preconditioner_max_skew```: fixed to 1.0 to match Muon; slightly better performance with value > 1.0. 
  
## Benchmarking results

PSGD leads Muon by about 0.06. AdamW's results are not shown here (lagging Muon by roughly 0.05). 

All the optimizers are compiled and their walltimes per step are comparable (on my hardware: AdamW 313 ms; Muon 318 ms; PSGD 324 ms). PSGD's walltime can be further reduced without hurting performance by reducing ```preconditioner_update_probability```. 

![](https://github.com/lixilinx/PSGD-nanoGPT-Benchmark/blob/main/nanogpt_convergence_curves.png)

